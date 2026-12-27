"""Vectorized 30 Hz Recurrent PPO trainer with auto-curriculum and speed ramp."""

from __future__ import annotations

import json
import math
import multiprocessing
import queue
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn as nn

from ..config import CHECKPOINTS_DIR, METRICS_PATH, OFFICIAL_LEVEL_PATH, STATUS_PATH, VAL_SUITE_PATH, ensure_dirs
from ..eval.sim_eval import eval_official_multiseed_sim, eval_val_suite
from ..model.network import IMPALAGRUActorCritic, load_checkpoint, save_checkpoint
from ..procgen.generator import TIER_TARGET_HEIGHTS, ProceduralTowerGenerator, make_seed_sequence
from ..sim.constants import BIT_JUMP, FRAME_SKIP, NUM_ACTIONS, OBS_CHANNELS, OBS_WINDOW, PHYSICS_HZ, PROP_DIM, TILE_SIZE
from ..sim.domain_rand import DomainRandConfig
from ..sim.env_batch import ALTTCOBatchEnv
from ..sim.level_batch import LevelSpec, compute_horizon_steps, spec_climb_tiles
from .curriculum import CurriculumController
from .plr import PrioritizedLevelReplay
from .telemetry import CpuMonitor, StatusTracker, collect_gpu_stats, collect_memory_stats
from .value_norm import PopArtNormalizer


def _procgen_worker_batch(
    seed: int | np.random.SeedSequence,
    tier: int,
    count: int,
    mid_tower: bool = False,
    full_tower_prob: float = 0.15,
    min_chunks: int = 2,
    max_chunks: int = 4,
    randomize_width: bool = False,
) -> list[LevelSpec]:
    """Top-level picklable worker generating a batch of verified training episodes on a spare CPU core."""
    g = ProceduralTowerGenerator(seed=seed, randomize_width=randomize_width)
    return [
        g.generate_training_episode(
            tier=tier,
            mid_tower=mid_tower,
            full_tower_prob=full_tower_prob,
            min_chunks=min_chunks,
            max_chunks=max_chunks,
        )
        for _ in range(count)
    ]


@dataclass
class TrainConfig:
    device: str = "auto"
    num_envs: int = 128
    rollout_len: int = 64
    total_updates: int = 100
    minibatches: int = 4
    max_frames_per_mb: int = 4096
    ppo_epochs: int = 3
    lr: float = 3e-4
    gamma: float = 0.997
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    potential_shaping_coef: float = 0.015
    use_popart: bool = True
    popart_beta: float = 0.01
    action_diversity_coef: float = 0.0
    use_plr: bool = True
    plr_capacity: int = 512
    plr_replay_prob: float = 0.50
    plr_staleness_coef: float = 0.30
    randomize_tower_width: bool = True
    ent_coef_start: float = 0.015
    ent_coef_end: float = 0.005
    ent_anneal_updates: int = 5000
    ent_hold_enabled: bool = True
    ent_hold_floor: float = 0.01
    ent_hold_until_t2_wr: float = 0.50
    target_kl: float = 0.015
    max_grad_norm: float = 0.5
    eval_every: int = 10
    val_eval_every: int = 0
    eval_official_max_seconds: float = 180.0
    eval_official_rollouts: int = 16
    eval_stall_patience_s: float = 0.0
    save_official_pb_ckpt: bool = False
    save_every: int = 10
    sync_every: int = 0
    sync_interval_minutes: float = 10.0
    refresh_on_done: bool = True
    async_procgen: bool = True
    compile_mode: str = ""
    sp_buf_dtype: str = "auto"
    chunk_milestone_bonus: float = 1.0
    fall_threshold_tiles: float = 6.0
    curriculum_mode: str = "mid_tower"
    mid_tower_tiers: tuple[int, ...] = (1, 2, 3, 4)
    full_tower_prob: float = 0.15
    mid_tower_min_chunks: int = 2
    mid_tower_max_chunks: int = 4
    start_tier: int = 1
    seed: int = 42
    domain_rand: bool = True
    use_amp: bool = True
    channels_last: bool = True
    cnn_widths: tuple[int, int, int] = (32, 64, 64)
    gru_hidden: int = 256
    frame_skip: int = FRAME_SKIP
    wide_view: bool = False
    stride2_stem: bool = False
    enable_aux_heads: bool = False
    aux_loss_coef: float = 0.05
    aux_dist_bins: int = 16
    compile_resblocks: bool = False
    resume_path: str | None = None
    checkpoints_dir: str = str(CHECKPOINTS_DIR)
    metrics_path: str = str(METRICS_PATH)
    status_path: str = str(STATUS_PATH)
    max_episode_steps_mult: float = 1.0
    stagger_initial_timeouts: bool = True
    episode_timeout_jitter: float = 0.15
    timeout_stagger_buckets: int = 16
    init_tower_pool_size: int = 256
    procgen_workers: int = 0
    procgen_buffer_per_tier: int = 0
    max_duration_seconds: float = 0.0
    checkpoint_generation: str = "v5.1"


def _resolve_sp_buf_dtype(pref: str, amp_enabled: bool, amp_dtype: torch.dtype) -> torch.dtype:
    key = (pref or "auto").strip().lower()
    if key == "auto":
        return amp_dtype if amp_enabled else torch.float32
    if key in ("bfloat16", "bf16"):
        return torch.bfloat16
    if key in ("float16", "fp16", "half"):
        return torch.float16
    if key in ("float32", "fp32"):
        return torch.float32
    raise ValueError(f"Unsupported sp_buf_dtype: {pref!r}")


def _build_chunk_ys_tensor(
    specs: Sequence[LevelSpec],
    device: torch.device,
    min_cols: int = 16,
) -> torch.Tensor:
    """Build padded (B, cols) tensor of non-summit chunk top y coordinates (-1e9 for unused slots)."""
    max_c = max(min_cols, *(max(0, len(s.chunk_ys) - 1) for s in specs)) if specs else min_cols
    t = torch.full((len(specs), max_c), -1e9, dtype=torch.float32)
    for i, s in enumerate(specs):
        if len(s.chunk_ys) > 1:
            ys = s.chunk_ys[:-1]
            t[i, : len(ys)] = torch.tensor(ys, dtype=torch.float32)
    return t.to(device)


def _update_chunk_ys_rows(
    chunk_ys_tensor: torch.Tensor,
    done_ids: torch.Tensor,
    new_specs: Sequence[LevelSpec],
) -> torch.Tensor:
    """Replace chunk_ys rows for reset envs via a single CPU->GPU transfer (padding if wider)."""
    needed_cols = max((max(0, len(s.chunk_ys) - 1) for s in new_specs), default=0)
    cur_cols = int(chunk_ys_tensor.shape[1])
    if needed_cols > cur_cols:
        pad = torch.full(
            (chunk_ys_tensor.shape[0], needed_cols - cur_cols),
            -1e9,
            dtype=chunk_ys_tensor.dtype,
            device=chunk_ys_tensor.device,
        )
        chunk_ys_tensor = torch.cat([chunk_ys_tensor, pad], dim=1)
        cur_cols = needed_cols
    patch = torch.full((len(new_specs), cur_cols), -1e9, dtype=torch.float32)
    for i, s in enumerate(new_specs):
        if len(s.chunk_ys) > 1:
            ys = s.chunk_ys[:-1]
            patch[i, : len(ys)] = torch.tensor(ys, dtype=torch.float32)
    chunk_ys_tensor[done_ids] = patch.to(chunk_ys_tensor.device, dtype=chunk_ys_tensor.dtype)
    return chunk_ys_tensor


def compute_chunk_milestone_update(
    y: torch.Tensor,
    chunk_ys_tensor: torch.Tensor,
    ep_max_chunk: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized GPU chunk milestone crossing count & updated high-water mark (zero CPU sync)."""
    crossed = (y[:, None] < chunk_ys_tensor).sum(dim=1)
    gain = torch.clamp_min(crossed - ep_max_chunk, 0)
    new_max = torch.maximum(ep_max_chunk, crossed)
    return gain, new_max


class AsyncTowerProducer:
    """Background daemon (+ optional spawn ProcessPoolExecutor) pre-generating verified towers per tier."""

    def __init__(
        self,
        seed: int,
        frontier_tier: int = 1,
        max_tier: int = 4,
        buffer_per_tier: int = 64,
        rng_state: dict | None = None,
        num_workers: int = 0,
        active_tiers: Sequence[int] | None = None,
        mid_tower_mode: bool = False,
        full_tower_prob: float = 0.15,
        mid_tower_min_chunks: int = 2,
        mid_tower_max_chunks: int = 4,
        randomize_width: bool = False,
    ) -> None:
        self.max_tier = int(max_tier)
        self.num_workers = max(0, int(num_workers))
        self.mid_tower_mode = bool(mid_tower_mode)
        self.full_tower_prob = float(full_tower_prob)
        self.mid_tower_min_chunks = int(mid_tower_min_chunks)
        self.mid_tower_max_chunks = int(mid_tower_max_chunks)
        self.randomize_width = bool(randomize_width)
        self._frontier_tier = max(1, min(self.max_tier, int(frontier_tier)))
        self._active_tiers: list[int] | None = (
            [max(1, min(self.max_tier, int(t))) for t in active_tiers] if active_tiers else None
        )
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._base_seed = int(seed)
        self._root_ss = make_seed_sequence(self._base_seed, "train", 1)
        self._gen = ProceduralTowerGenerator(seed=self._root_ss.spawn(1)[0], randomize_width=self.randomize_width)
        if rng_state is not None:
            try:
                self._gen.rng.bit_generator.state = rng_state
            except Exception:
                pass
        self._fallback_gen = ProceduralTowerGenerator(
            seed=make_seed_sequence(self._base_seed, "train", 2),
            randomize_width=self.randomize_width,
        )
        self._seq_counter = 0
        self._queues: dict[int, queue.Queue[LevelSpec]] = {
            t: queue.Queue(maxsize=max(8, int(buffer_per_tier))) for t in range(1, self.max_tier + 1)
        }
        self._pool: ProcessPoolExecutor | None = None
        if self.num_workers >= 2:
            try:
                self._pool = ProcessPoolExecutor(
                    max_workers=self.num_workers,
                    mp_context=multiprocessing.get_context("spawn"),
                )
            except Exception:
                self._pool = None
        self._thread = threading.Thread(target=self._run, name="alttco-zs-procgen", daemon=True)
        self._thread.start()

    def set_frontier_tier(self, tier: int) -> None:
        with self._lock:
            self._frontier_tier = max(1, min(self.max_tier, int(tier)))

    def set_active_tiers(self, tiers: Sequence[int]) -> None:
        with self._lock:
            cleaned = [max(1, min(self.max_tier, int(t))) for t in tiers]
            self._active_tiers = cleaned or None

    def _next_tier_to_fill(self) -> int | None:
        with self._lock:
            ft = self._frontier_tier
            active = list(self._active_tiers) if self._active_tiers else None
        if active is not None:
            order = active
        else:
            order = [ft] + list(range(1, ft))
        # Prefer the least-full active queue so multi-tier modes stay balanced
        best_t: int | None = None
        best_sz: int | None = None
        for t in order:
            q = self._queues[t]
            if not q.full():
                sz = q.qsize()
                if best_sz is None or sz < best_sz:
                    best_sz = sz
                    best_t = t
        return best_t

    def _next_seed(self) -> np.random.SeedSequence:
        with self._lock:
            self._seq_counter += 1
            return make_seed_sequence(self._base_seed, "train", 10, self._seq_counter)

    def _run(self) -> None:
        if self._pool is not None:
            in_flight: list[tuple[int, object]] = []
            batch_sz = 8
            while not self._stop.is_set():
                # Submit new batches up to num_workers + 2 in flight
                while len(in_flight) < (self.num_workers + 2) and not self._stop.is_set():
                    tier = self._next_tier_to_fill()
                    if tier is None:
                        break
                    try:
                        fut = self._pool.submit(
                            _procgen_worker_batch,
                            self._next_seed(),
                            tier,
                            batch_sz,
                            self.mid_tower_mode,
                            self.full_tower_prob,
                            self.mid_tower_min_chunks,
                            self.mid_tower_max_chunks,
                            self.randomize_width,
                        )
                        in_flight.append((tier, fut))
                    except Exception:
                        break
                if not in_flight:
                    self._stop.wait(0.02)
                    continue
                still: list[tuple[int, object]] = []
                for tier, fut in in_flight:
                    if fut.done():  # type: ignore[attr-defined]
                        try:
                            specs = fut.result()  # type: ignore[attr-defined]
                        except Exception:
                            specs = []
                        for spec in specs:
                            if self._stop.is_set():
                                return
                            try:
                                self._queues[tier].put(spec, timeout=0.05)
                            except queue.Full:
                                break
                    else:
                        still.append((tier, fut))
                in_flight = still
                if in_flight:
                    self._stop.wait(0.01)
            return

        while not self._stop.is_set():
            tier = self._next_tier_to_fill()
            if tier is None:
                self._stop.wait(0.01)
                continue
            with self._lock:
                spec = self._gen.generate_training_episode(
                    tier=tier,
                    mid_tower=self.mid_tower_mode,
                    full_tower_prob=self.full_tower_prob,
                    min_chunks=self.mid_tower_min_chunks,
                    max_chunks=self.mid_tower_max_chunks,
                )
            if self._stop.is_set():
                return
            try:
                self._queues[tier].put(spec, timeout=0.05)
            except queue.Full:
                continue

    def get(self, tier: int) -> LevelSpec:
        t = max(1, min(self.max_tier, int(tier)))
        try:
            return self._queues[t].get_nowait()
        except queue.Empty:
            return self._fallback_gen.generate_training_episode(
                tier=t,
                mid_tower=self.mid_tower_mode,
                full_tower_prob=self.full_tower_prob,
                min_chunks=self.mid_tower_min_chunks,
                max_chunks=self.mid_tower_max_chunks,
            )

    def get_batch(self, tiers: list[int]) -> list[LevelSpec]:
        return [self.get(t) for t in tiers]

    def rng_state(self) -> dict:
        with self._lock:
            return self._gen.rng.bit_generator.state

    def is_alive(self) -> bool:
        return self._thread.is_alive()

    def close(self, timeout: float = 2.0) -> None:
        self._stop.set()
        self._thread.join(timeout=timeout)
        if self._pool is not None:
            try:
                self._pool.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass


def resolve_device(pref: str = "auto") -> torch.device:
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(pref)


def _max_steps_for_tier(tier: int, mult: float = 1.0) -> int:
    climb_tiles = float(TIER_TARGET_HEIGHTS.get(int(tier), 80))
    return compute_horizon_steps(climb_tiles, mult=mult)


def _bases_from_specs_or_tiers(items: Sequence[LevelSpec] | Sequence[int], mult: float) -> torch.Tensor:
    vals: list[float] = []
    for item in items:
        if isinstance(item, LevelSpec):
            vals.append(float(compute_horizon_steps(spec_climb_tiles(item), mult=mult)))
        else:
            vals.append(float(_max_steps_for_tier(int(item), mult)))
    return torch.tensor(vals, dtype=torch.float32)


def _sample_episode_max_steps(
    specs_or_tiers: Sequence[LevelSpec] | Sequence[int],
    mult: float,
    jitter: float,
    rng: torch.Generator,
    device: torch.device,
    step_quantum: int = 16,
) -> torch.Tensor:
    bases = _bases_from_specs_or_tiers(specs_or_tiers, mult)
    if jitter > 0.0 and len(specs_or_tiers) > 0:
        scales = (1.0 - jitter) + (2.0 * jitter) * torch.rand(len(specs_or_tiers), generator=rng)
        bases = bases * scales
    if step_quantum > 1 and len(specs_or_tiers) > 0:
        # Quantize reset horizons into clean step buckets so done.any() fires in batches instead of every tick
        lo_vals = torch.full_like(bases, 30.0)
        bases = torch.maximum(lo_vals, (bases / float(step_quantum)).round() * float(step_quantum))
    return torch.clamp_min(bases.round().long(), 30).to(device)


def _initial_staggered_max_steps(
    specs_or_tiers: Sequence[LevelSpec] | Sequence[int],
    mult: float,
    stagger: bool,
    jitter: float,
    rng: torch.Generator,
    device: torch.device,
    buckets: int = 16,
) -> torch.Tensor:
    if not stagger or len(specs_or_tiers) <= 1:
        return _sample_episode_max_steps(specs_or_tiers, mult, jitter, rng, device, step_quantum=1)
    bases = _bases_from_specs_or_tiers(specs_or_tiers, mult)
    j = max(0.0, float(jitter))
    lo = max(0.85, 1.0 - j)
    hi = 1.0 + j
    n = len(specs_or_tiers)
    if buckets > 0 and buckets < n:
        b_scales = torch.linspace(lo, hi, buckets)
        b_idx = torch.arange(n) % buckets
        perm = torch.randperm(n, generator=rng)
        staggered = bases * b_scales[b_idx[perm]]
    else:
        ramp = torch.linspace(lo, hi, n)
        perm = torch.randperm(n, generator=rng)
        staggered = bases * ramp[perm]
    return torch.clamp_min(staggered.round().long(), 30).to(device)


def _append_metric(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _count_chunks_crossed(y_val: float, chunk_ys: list[float]) -> int:
    """chunk_ys are world y tops of chunks (going more negative as player climbs)."""
    if len(chunk_ys) <= 1:
        return 0
    # Ignore the top summit boundary (already rewarded by completion bonus)
    crossed = 0
    for cy in chunk_ys[:-1]:
        if y_val < cy:
            crossed += 1
    return crossed


def _compute_minibatch_count(B: int, T: int, min_mb: int, max_frames_per_mb: int) -> int:
    if max_frames_per_mb <= 0:
        return max(1, min(min_mb, B))
    needed = math.ceil((B * T) / float(max_frames_per_mb))
    return max(1, min(B, max(min_mb, needed)))


def _generate_initial_tower_pool(
    gen: ProceduralTowerGenerator,
    curriculum: CurriculumController,
    num_envs: int,
    pool_size: int,
    num_workers: int,
    status_tracker: StatusTracker | None = None,
    seed: int = 0,
    mid_tower_mode: bool = False,
    full_tower_prob: float = 0.15,
    mid_tower_min_chunks: int = 2,
    mid_tower_max_chunks: int = 4,
    randomize_width: bool = False,
) -> list[LevelSpec]:
    """Generate a fast pool of verified episodes and tile across B slots (unique episodes refill on reset)."""
    eff_pool = min(num_envs, max(1, int(pool_size)))
    if status_tracker is not None:
        status_tracker.set_state(
            "generating_levels",
            "Generating Levels",
            detail=f"Seeding {eff_pool}/{num_envs} initial towers...",
            progress_pct=0.0,
        )

    pool_specs: list[LevelSpec] = []
    if num_workers >= 2 and eff_pool >= 16:
        try:
            tiers = [curriculum.sample_tier() for _ in range(eff_pool)]
            tier_counts: dict[int, int] = {}
            for t in tiers:
                tier_counts[t] = tier_counts.get(t, 0) + 1
            with ProcessPoolExecutor(
                max_workers=num_workers,
                mp_context=multiprocessing.get_context("spawn"),
            ) as pool:
                futs = []
                seq = 0
                for t, cnt in tier_counts.items():
                    rem = cnt
                    while rem > 0:
                        chunk = min(16, rem)
                        ss = make_seed_sequence(seed, "train", 9, t, seq)
                        futs.append(
                            pool.submit(
                                _procgen_worker_batch,
                                ss,
                                t,
                                chunk,
                                mid_tower_mode,
                                full_tower_prob,
                                mid_tower_min_chunks,
                                mid_tower_max_chunks,
                                randomize_width,
                            )
                        )
                        seq += 1
                        rem -= chunk
                for fut in futs:
                    pool_specs.extend(fut.result())
                    if status_tracker is not None and len(pool_specs) % 32 == 0:
                        status_tracker.set_state(
                            "generating_levels",
                            "Generating Levels",
                            detail=f"Seeded {len(pool_specs)}/{eff_pool} towers",
                            progress_pct=100.0 * len(pool_specs) / float(eff_pool),
                        )
        except Exception:
            pool_specs = []

    while len(pool_specs) < eff_pool:
        pool_specs.append(
            gen.generate_training_episode(
                tier=curriculum.sample_tier(),
                mid_tower=mid_tower_mode,
                full_tower_prob=full_tower_prob,
                min_chunks=mid_tower_min_chunks,
                max_chunks=mid_tower_max_chunks,
            )
        )
        if status_tracker is not None and (len(pool_specs) % 32 == 0 or len(pool_specs) == eff_pool):
            status_tracker.set_state(
                "generating_levels",
                "Generating Levels",
                detail=f"Seeded {len(pool_specs)}/{eff_pool} towers",
                progress_pct=100.0 * len(pool_specs) / float(eff_pool),
            )

    return [pool_specs[i % eff_pool] for i in range(num_envs)]


def train_ppo(
    cfg: TrainConfig,
    sync_callback: Callable[[Path], None] | None = None,
    status_tracker: StatusTracker | None = None,
) -> dict:
    """Run vectorized 30 Hz Recurrent PPO training on procedural towers."""
    ensure_dirs()
    device = resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)
    ckpt_dir = Path(cfg.checkpoints_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = Path(cfg.metrics_path)
    owns_tracker = status_tracker is None
    tracker = status_tracker or StatusTracker(status_path=Path(cfg.status_path), device=device)

    gen = ProceduralTowerGenerator(
        seed=make_seed_sequence(cfg.seed, "train", 0),
        randomize_width=cfg.randomize_tower_width,
    )
    value_norm = PopArtNormalizer(beta=cfg.popart_beta) if cfg.use_popart else None
    plr = (
        PrioritizedLevelReplay(
            capacity=cfg.plr_capacity,
            replay_prob=cfg.plr_replay_prob,
            staleness_coef=cfg.plr_staleness_coef,
            seed=cfg.seed + 777,
        )
        if (cfg.use_plr and cfg.refresh_on_done)
        else None
    )
    curriculum = CurriculumController(
        start_tier=cfg.start_tier,
        seed=cfg.seed,
        mode=cfg.curriculum_mode,
        mid_tower_tiers=cfg.mid_tower_tiers,
        full_tower_prob=cfg.full_tower_prob,
    )

    # Model & optimizer (or resume)
    start_update = 0
    total_env_steps = 0
    best_val_score: tuple[float, float] = (-1.0, -1.0)
    best_val_wr = -1.0
    best_off_prog = -1.0
    best_off_time = 1e9
    last_val_t2_wr = 0.0
    # Never let stale resume metadata silently pin a short entropy schedule (C4)
    ent_anneal_updates = max(1, int(cfg.ent_anneal_updates))

    def _make_optimizer(m: IMPALAGRUActorCritic) -> torch.optim.Adam:
        if device.type == "cuda":
            try:
                return torch.optim.Adam(m.parameters(), lr=cfg.lr, eps=1e-5, fused=True)
            except (TypeError, RuntimeError):
                pass
        return torch.optim.Adam(m.parameters(), lr=cfg.lr, eps=1e-5)

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.benchmark = True

    if cfg.resume_path and Path(cfg.resume_path).exists():
        model, payload = load_checkpoint(Path(cfg.resume_path), device=device)
        if cfg.channels_last and device.type == "cuda":
            model.enable_channels_last(True)
        optimizer = _make_optimizer(model)
        if "optimizer_state" in payload:
            optimizer.load_state_dict(payload["optimizer_state"])
        if "curriculum_state" in payload:
            curriculum.load_state_dict(payload["curriculum_state"])
        meta = payload.get("meta", {})
        start_update = int(meta.get("update", 0))
        total_env_steps = int(meta.get("total_env_steps", 0))
        best_val_wr = float(meta.get("best_val_wr", -1.0))
        best_val_score = (best_val_wr, float(meta.get("best_val_prog", -1.0)))
        best_off_prog = float(meta.get("best_off_prog", -1.0))
        best_off_time = float(meta.get("best_off_time", 1e9))
        last_val_t2_wr = float(meta.get("last_val_t2_wr", 0.0))
        if value_norm is not None and "value_norm_state" in meta:
            value_norm.load_state_dict(meta["value_norm_state"])
        # Restore procedural generator RNG state so resumes keep generating unseen towers
        gen_rng_state = meta.get("gen_rng_state")
        if gen_rng_state is not None:
            try:
                gen.rng.bit_generator.state = gen_rng_state
            except Exception:
                pass
    else:
        obs_ch = OBS_CHANNELS + (1 if cfg.wide_view else 0)
        model = IMPALAGRUActorCritic(
            in_channels=obs_ch,
            gru_hidden=cfg.gru_hidden,
            cnn_widths=cfg.cnn_widths,
            stride2_stem=cfg.stride2_stem,
            enable_aux_heads=cfg.enable_aux_heads,
            aux_dist_bins=cfg.aux_dist_bins,
        ).to(device)
        if cfg.channels_last and device.type == "cuda":
            model.enable_channels_last(True)
        optimizer = _make_optimizer(model)

    B = cfg.num_envs
    T = cfg.rollout_len
    dr = DomainRandConfig(enabled=cfg.domain_rand)
    mid_tower_mode = cfg.curriculum_mode == "mid_tower"
    init_levels = _generate_initial_tower_pool(
        gen=gen,
        curriculum=curriculum,
        num_envs=B,
        pool_size=cfg.init_tower_pool_size,
        num_workers=cfg.procgen_workers,
        status_tracker=tracker,
        seed=cfg.seed + start_update * 101,
        mid_tower_mode=mid_tower_mode,
        full_tower_prob=cfg.full_tower_prob,
        mid_tower_min_chunks=cfg.mid_tower_min_chunks,
        mid_tower_max_chunks=cfg.mid_tower_max_chunks,
        randomize_width=cfg.randomize_tower_width,
    )
    env = ALTTCOBatchEnv(
        init_levels,
        device=device,
        domain_rand=dr,
        seed=cfg.seed + start_update * 10007,
        wide_view=cfg.wide_view,
    )
    eff_frame_skip = max(1, int(cfg.frame_skip))
    eff_decision_hz = max(1, PHYSICS_HZ // eff_frame_skip)
    obs_ch_env = env.obs_channels

    best_y = env.y.clone()
    prev_phi = torch.clamp_min((env.levels.spawn_xy[:, 1] - env.y) / float(TILE_SIZE), 0.0) * float(cfg.potential_shaping_coef)
    slot_plr_ids: list[int | None] = [None] * B
    ep_steps = torch.zeros(B, dtype=torch.long, device=device)
    ep_raw_return = torch.zeros(B, dtype=torch.float32, device=device)
    ep_return = torch.zeros(B, dtype=torch.float32, device=device)
    ep_max_drop_tiles = torch.zeros(B, dtype=torch.float32, device=device)
    ep_max_chunk = torch.zeros(B, dtype=torch.long, device=device)
    ep_rng = torch.Generator(device="cpu").manual_seed(cfg.seed + 31337)
    ep_tiers = torch.tensor([s.tier for s in env.levels.specs], dtype=torch.long, device=device)
    ep_max_steps = _initial_staggered_max_steps(
        env.levels.specs,
        cfg.max_episode_steps_mult,
        cfg.stagger_initial_timeouts,
        cfg.episode_timeout_jitter,
        ep_rng,
        device,
        buckets=cfg.timeout_stagger_buckets,
    )
    ep_par_steps = torch.tensor(
        [
            float(s.par_steps) if (s.par_steps is not None and s.par_steps > 0.0) else max(60.0, float(int(ep_max_steps[i].item())) * 0.45)
            for i, s in enumerate(env.levels.specs)
        ],
        dtype=torch.float32,
        device=device,
    )

    sp, pr = env.build_obs()
    h = model.initial_hidden(B, device=device)
    done_prev = torch.zeros(B, dtype=torch.bool, device=device)

    amp_enabled = bool(cfg.use_amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if (amp_enabled and torch.cuda.is_bf16_supported()) else torch.float16
    buf_dtype = _resolve_sp_buf_dtype(cfg.sp_buf_dtype, amp_enabled, amp_dtype)

    if cfg.compile_mode and device.type == "cuda" and hasattr(torch, "compile"):
        try:
            tracker.set_state("compiling", "Compiling Kernels", detail=f"torch.compile(mode={cfg.compile_mode}, dynamic=True)")
            if cfg.compile_resblocks:
                model.compile_resblocks(cfg.compile_mode)
            model.encode_obs = torch.compile(model.encode_obs, mode=cfg.compile_mode, dynamic=True)  # type: ignore[method-assign]
        except Exception as e:
            print(f"[v3] torch.compile skipped ({e}); continuing eager", flush=True)

    last_summary: dict = {}
    t_start = time.perf_counter()
    last_sync_t = t_start
    cpu_mon = CpuMonitor()
    run_id = f"{int(time.time()) % 1000000:06d}"
    last_completed_upd = start_update

    sp_buf = torch.zeros((T, B, obs_ch_env, OBS_WINDOW, OBS_WINDOW), dtype=buf_dtype, device=device)
    pr_buf = torch.zeros((T, B, PROP_DIM), dtype=torch.float32, device=device)
    act_buf = torch.zeros((T, B), dtype=torch.long, device=device)
    lp_buf = torch.zeros((T, B), dtype=torch.float32, device=device)
    rew_buf = torch.zeros((T, B), dtype=torch.float32, device=device)
    val_buf = torch.zeros((T, B), dtype=torch.float32, device=device)
    done_prev_buf = torch.zeros((T, B), dtype=torch.float32, device=device)
    done_buf = torch.zeros((T, B), dtype=torch.float32, device=device)
    use_aux = bool(cfg.enable_aux_heads and model.enable_aux_heads and cfg.aux_loss_coef > 0.0)
    aux_dyn_buf = torch.zeros((T, B, 3), dtype=torch.float32, device=device) if use_aux else None
    aux_frz_buf = torch.zeros((T, B), dtype=torch.float32, device=device) if use_aux else None
    aux_rtg_buf = torch.zeros((T, B), dtype=torch.long, device=device) if use_aux else None

    chunk_ys_tensor = _build_chunk_ys_tensor(env.levels.specs, device=device)
    producer: AsyncTowerProducer | None = None
    if cfg.async_procgen and cfg.refresh_on_done:
        buf_per_tier = (
            int(cfg.procgen_buffer_per_tier)
            if cfg.procgen_buffer_per_tier > 0
            else max(64, min(1024, max(1, B // 2)))
        )
        producer = AsyncTowerProducer(
            seed=cfg.seed + start_update * 31,
            frontier_tier=curriculum.frontier_tier,
            buffer_per_tier=buf_per_tier,
            rng_state=gen.rng.bit_generator.state,
            num_workers=cfg.procgen_workers,
            active_tiers=curriculum.active_tiers(),
            mid_tower_mode=mid_tower_mode,
            full_tower_prob=cfg.full_tower_prob,
            mid_tower_min_chunks=cfg.mid_tower_min_chunks,
            mid_tower_max_chunks=cfg.mid_tower_max_chunks,
            randomize_width=cfg.randomize_tower_width,
        )

    def _build_meta(extra: dict | None = None) -> dict:
        m = {
            "update": upd,
            "total_env_steps": total_env_steps,
            "best_val_wr": best_val_wr,
            "best_val_prog": best_val_score[1],
            "best_off_prog": best_off_prog,
            "best_off_time": best_off_time,
            "last_val_t2_wr": last_val_t2_wr,
            "ent_anneal_updates": ent_anneal_updates,
            "gen_rng_state": producer.rng_state() if producer is not None else gen.rng.bit_generator.state,
            "checkpoint_generation": cfg.checkpoint_generation,
            "config": asdict(cfg),
        }
        if value_norm is not None:
            m["value_norm_state"] = value_norm.state_dict()
        if extra:
            m.update(extra)
        return m

    try:
        for upd in range(start_update + 1, start_update + cfg.total_updates + 1):
            t_upd = time.perf_counter()
            t_replace_s = 0.0
            # Entropy schedule driven by TrainConfig & held at >= ent_hold_floor until T2 mastery (C4)
            frac = min(1.0, upd / float(max(1, ent_anneal_updates)))
            ent_coef = cfg.ent_coef_start + frac * (cfg.ent_coef_end - cfg.ent_coef_start)
            t2_mastered = (
                (curriculum.frontier_tier > 2)
                or (last_val_t2_wr >= cfg.ent_hold_until_t2_wr)
                or (mid_tower_mode and curriculum.win_rate(3) >= cfg.ent_hold_until_t2_wr)
            )
            if cfg.ent_hold_enabled and not t2_mastered:
                ent_coef = max(ent_coef, float(cfg.ent_hold_floor))
            time_pen = curriculum.time_penalty_per_step()

            h0 = h.detach().clone()
            model.eval()
            completed_ep_raw_returns: list[float] = []
            completed_ep_boot_returns: list[float] = []
            completed_ep_wins: list[int] = []
            completed_ep_lens: list[int] = []
            completed_ep_falls: list[int] = []
            tier_ep_lens: dict[int, list[int]] = {}
            tier_ep_falls: dict[int, list[int]] = {}
            chunk_milestones_tensor = torch.zeros((), dtype=torch.long, device=device)

            t_rollout0 = time.perf_counter()
            with torch.no_grad():
                for t in range(T):
                    sp_buf[t] = sp.to(buf_dtype)
                    pr_buf[t] = pr
                    done_prev_buf[t] = done_prev.float()

                    if amp_enabled:
                        with torch.autocast("cuda", dtype=amp_dtype):
                            a, lp, v, h = model.act(sp, pr, h, done_prev=done_prev)
                    else:
                        a, lp, v, h = model.act(sp, pr, h, done_prev=done_prev)

                    x_before = env.x.clone()
                    y_before = env.y.clone()
                    sp_next, pr_next, comp = env.step(a, frame_skip=eff_frame_skip)
                    ep_steps += 1
                    total_env_steps += B
                    if use_aux and aux_dyn_buf is not None and aux_frz_buf is not None and aux_rtg_buf is not None:
                        dx_t = (env.x - x_before) / float(TILE_SIZE)
                        dy_t = (env.y - y_before) / float(TILE_SIZE)
                        nf = env.on_floor.float()
                        aux_dyn_buf[t, :, 0] = dx_t
                        aux_dyn_buf[t, :, 1] = dy_t
                        aux_dyn_buf[t, :, 2] = nf
                        aux_frz_buf[t] = nf
                        goal_cy = 0.5 * (env.levels.goal_rect[:, 1] + env.levels.goal_rect[:, 3])
                        rem_tiles = torch.clamp_min((env.y - goal_cy) / float(TILE_SIZE), 0.0)
                        aux_rtg_buf[t] = torch.clamp((rem_tiles / 20.0).long(), 0, cfg.aux_dist_bins - 1)

                    # High-water vertical progress reward (novelty) + policy-invariant potential shaping (R1)
                    drop_now = torch.clamp_min((env.y - best_y) / float(TILE_SIZE), 0.0)
                    ep_max_drop_tiles = torch.maximum(ep_max_drop_tiles, drop_now)
                    delta_tiles = torch.clamp_min((best_y - env.y) / float(TILE_SIZE), 0.0)
                    best_y = torch.minimum(best_y, env.y)
                    # Per-tier time penalty (C5 / §4.5 speedrun curriculum)
                    tier_pen = torch.tensor(
                        [curriculum.time_penalty_for_tier(int(ti)) for ti in range(1, curriculum.max_tier + 1)],
                        dtype=torch.float32,
                        device=device,
                    )
                    step_pen = tier_pen[torch.clamp(ep_tiers - 1, 0, curriculum.max_tier - 1)]
                    rew = 0.25 * delta_tiles + step_pen
                    if cfg.potential_shaping_coef > 0.0:
                        new_phi = torch.clamp_min((env.levels.spawn_xy[:, 1] - env.y) / float(TILE_SIZE), 0.0) * float(cfg.potential_shaping_coef)
                        phi_next = torch.where(comp, torch.zeros_like(new_phi), cfg.gamma * new_phi)
                        rew = rew + (phi_next - prev_phi)
                        prev_phi = new_phi

                    # Vectorized GPU chunk milestone bonus (zero CPU sync!)
                    if cfg.chunk_milestone_bonus > 0.0:
                        gain, ep_max_chunk = compute_chunk_milestone_update(env.y, chunk_ys_tensor, ep_max_chunk)
                        rew = rew + cfg.chunk_milestone_bonus * gain.float()
                        chunk_milestones_tensor = chunk_milestones_tensor + gain.sum()

                    # Vectorized summit completion bonus using oracle par_steps when available (§4.5)
                    tier_sr = torch.tensor(
                        [max(curriculum.speed_ramp, curriculum.tier_speed_ramps.get(ti, 0.0)) for ti in range(1, curriculum.max_tier + 1)],
                        dtype=torch.float32,
                        device=device,
                    )
                    sr_slot = tier_sr[torch.clamp(ep_tiers - 1, 0, curriculum.max_tier - 1)]
                    ratio = torch.clamp(ep_par_steps / torch.clamp_min(ep_steps.float(), 1.0), 0.0, 2.0)
                    summit_rew = 20.0 + sr_slot * 15.0 * ratio
                    rew = rew + torch.where(comp, summit_rew, 0.0)

                    timeout = ep_steps >= ep_max_steps
                    trunc = timeout & (~comp)
                    done = comp | timeout

                    act_buf[t] = a
                    lp_buf[t] = lp.float()
                    v_raw = value_norm.denormalize(v.float()) if value_norm is not None else v.float()
                    val_buf[t] = v_raw
                    done_buf[t] = done.float()

                    # Accumulate uncontaminated raw return BEFORE truncation bootstrap (R4)
                    ep_raw_return += rew

                    if done.any():
                        t_rep0 = time.perf_counter()
                        # Eager timeout truncation bootstrap (zero torch.compile recompiles on variable len(t_ids)!)
                        if trunc.any():
                            t_ids = torch.nonzero(trunc, as_tuple=False).reshape(-1)
                            if amp_enabled:
                                with torch.autocast("cuda", dtype=amp_dtype):
                                    _, _, v_boot, _ = model.act_eager(sp_next[t_ids], pr_next[t_ids], h[:, t_ids])
                            else:
                                _, _, v_boot, _ = model.act_eager(sp_next[t_ids], pr_next[t_ids], h[:, t_ids])
                            v_boot_raw = value_norm.denormalize(v_boot.float()) if value_norm is not None else v_boot.float()
                            rew[t_ids] += cfg.gamma * v_boot_raw

                        rew_buf[t] = rew
                        ep_return += rew

                        done_ids = torch.nonzero(done, as_tuple=False).reshape(-1)
                        done_id_list = done_ids.tolist()
                        for idx in done_id_list:
                            t_ep = int(ep_tiers[idx].item())
                            w_ep = bool(comp[idx].item())
                            len_ep = int(ep_steps[idx].item())
                            fell_ep = 1 if float(ep_max_drop_tiles[idx].item()) >= float(cfg.fall_threshold_tiles) else 0
                            curriculum.record_episode(t_ep, w_ep)
                            completed_ep_raw_returns.append(float(ep_raw_return[idx].item()))
                            completed_ep_boot_returns.append(float(ep_return[idx].item()))
                            completed_ep_wins.append(1 if w_ep else 0)
                            completed_ep_lens.append(len_ep)
                            completed_ep_falls.append(fell_ep)
                            tier_ep_lens.setdefault(t_ep, []).append(len_ep)
                            tier_ep_falls.setdefault(t_ep, []).append(fell_ep)

                        # Slot-only replacement & obs build (never touches active environments!)
                        if cfg.refresh_on_done:
                            new_specs: list[LevelSpec] = []
                            new_lids: list[int | None] = []
                            fresh_tiers: list[int] = []
                            fresh_positions: list[int] = []
                            for pos, _idx in enumerate(done_id_list):
                                if plr is not None and plr.should_replay():
                                    lid, spec_r = plr.sample(upd)
                                    new_specs.append(spec_r)
                                    new_lids.append(lid)
                                else:
                                    t_f = curriculum.sample_tier()
                                    fresh_tiers.append(t_f)
                                    fresh_positions.append(pos)
                                    new_specs.append(env.levels.specs[0])  # placeholder
                                    new_lids.append(None)
                            if fresh_tiers:
                                if producer is not None:
                                    fetched = producer.get_batch(fresh_tiers)
                                else:
                                    fetched = [
                                        gen.generate_training_episode(
                                            tier=tier_i,
                                            mid_tower=mid_tower_mode,
                                            full_tower_prob=cfg.full_tower_prob,
                                            min_chunks=cfg.mid_tower_min_chunks,
                                            max_chunks=cfg.mid_tower_max_chunks,
                                        )
                                        for tier_i in fresh_tiers
                                    ]
                                for pos, spec_f in zip(fresh_positions, fetched):
                                    new_specs[pos] = spec_f
                            for idx_slot, lid in zip(done_id_list, new_lids):
                                slot_plr_ids[idx_slot] = lid
                            sp_reset, pr_reset = env.replace_levels(
                                new_specs, env_mask=done, return_only_masked=True
                            )
                            chunk_ys_tensor = _update_chunk_ys_rows(chunk_ys_tensor, done_ids, new_specs)
                            new_tiers_t = torch.tensor([s.tier for s in new_specs], dtype=torch.long, device=device)
                            new_max_list = []
                            new_par_list = []
                            for s in new_specs:
                                h_scale = cfg.max_episode_steps_mult * curriculum.horizon_scale_for_tier(int(s.tier))
                                m_t = int(_sample_episode_max_steps([s], h_scale, cfg.episode_timeout_jitter, ep_rng, torch.device("cpu"))[0].item())
                                new_max_list.append(m_t)
                                new_par_list.append(
                                    float(s.par_steps) if (s.par_steps is not None and s.par_steps > 0.0) else max(60.0, m_t * 0.45)
                                )
                            ep_tiers[done_ids] = new_tiers_t
                            ep_max_steps[done_ids] = torch.tensor(new_max_list, dtype=torch.long, device=device)
                            ep_par_steps[done_ids] = torch.tensor(new_par_list, dtype=torch.float32, device=device)
                        else:
                            sp_reset, pr_reset = env.reset(env_mask=done, return_only_masked=True)
                            cur_specs = [env.levels.specs[i] for i in done_id_list]
                            ep_max_steps[done_ids] = _sample_episode_max_steps(
                                cur_specs,
                                cfg.max_episode_steps_mult,
                                cfg.episode_timeout_jitter,
                                ep_rng,
                                device,
                            )
                            ep_par_steps[done_ids] = torch.clamp_min(ep_max_steps[done_ids].float() * 0.45, 60.0)

                        best_y[done_ids] = env.y[done_ids]
                        if cfg.potential_shaping_coef > 0.0:
                            prev_phi[done_ids] = torch.clamp_min(
                                (env.levels.spawn_xy[done_ids, 1] - env.y[done_ids]) / float(TILE_SIZE),
                                0.0,
                            ) * float(cfg.potential_shaping_coef)
                        ep_steps[done_ids] = 0
                        ep_raw_return[done_ids] = 0.0
                        ep_return[done_ids] = 0.0
                        ep_max_drop_tiles[done_ids] = 0.0
                        ep_max_chunk[done_ids] = 0
                        sp = sp_next
                        pr = pr_next
                        sp[done_ids] = sp_reset
                        pr[done_ids] = pr_reset
                        t_replace_s += time.perf_counter() - t_rep0
                    else:
                        rew_buf[t] = rew
                        ep_return += rew
                        sp = sp_next
                        pr = pr_next
                    done_prev = done

                # Bootstrap value for GAE end-of-rollout
                _, _, last_val, _ = model.act(sp, pr, h, done_prev=done_prev)
                last_val = value_norm.denormalize(last_val.float()) if value_norm is not None else last_val.float()

            chunk_milestones_hit = int(chunk_milestones_tensor.item())
            t_rollout_s = (time.perf_counter() - t_rollout0) - t_replace_s

            # GAE(lambda) — done_buf zeroes nxt_val across episode resets while truncs already received V(s_final)
            adv_buf = torch.zeros_like(rew_buf)
            last_gae = torch.zeros(B, dtype=torch.float32, device=device)
            for t in reversed(range(T)):
                nxt_non_term = 1.0 - done_buf[t]
                nxt_val = last_val if t == T - 1 else val_buf[t + 1]
                delta = rew_buf[t] + cfg.gamma * nxt_val * nxt_non_term - val_buf[t]
                last_gae = delta + cfg.gamma * cfg.gae_lambda * nxt_non_term * last_gae
                adv_buf[t] = last_gae
            ret_buf = adv_buf + val_buf

            # PLR regret scoring (positive value loss per slot)
            if plr is not None:
                with torch.no_grad():
                    slot_pv_loss = torch.clamp_min(ret_buf - val_buf, 0.0).mean(dim=0).detach().cpu().tolist()
                added = 0
                for si, sc in enumerate(slot_pv_loss):
                    lid = slot_plr_ids[si]
                    if lid is not None and lid in plr:
                        plr.update_score(lid, sc, upd)
                    elif added < 64:
                        slot_plr_ids[si] = plr.add(env.levels.specs[si], sc, upd)
                        added += 1

            # PopArt value normalization (R3): rescale critic weights to preserve predictions
            if value_norm is not None:
                value_norm.update(ret_buf, model.critic)
                norm_ret_buf = value_norm.normalize(ret_buf)
            else:
                norm_ret_buf = ret_buf

            # Rollout value / return / action-diversity diagnostics (P2, R2)
            with torch.no_grad():
                v_flat = val_buf.reshape(-1)
                r_flat = ret_buf.reshape(-1)
                r_var = r_flat.var(unbiased=False)
                ev = float((1.0 - (r_flat - v_flat).var(unbiased=False) / (r_var + 1e-8)).item()) if float(r_var.item()) > 1e-8 else 0.0
                val_mean = float(v_flat.mean().item())
                val_std = float(v_flat.std(unbiased=False).item())
                ret_mean = float(r_flat.mean().item())
                ret_std = float(r_flat.std(unbiased=False).item())

                act_flat = act_buf.reshape(-1)
                jump_hold_frac = float(((act_flat & BIT_JUMP) != 0).float().mean().item())
                a_counts = torch.bincount(act_flat, minlength=NUM_ACTIONS).float()
                a_probs = a_counts / torch.clamp_min(a_counts.sum(), 1.0)
                act_emp_ent = float((-(a_probs * torch.log(a_probs + 1e-12))).sum().item())
                act_unique = int((a_counts > 0).sum().item())

            # PPO update: re-shuffle every epoch, tensor_split drops ZERO remainder envs, KL early-stopping
            t_ppo0 = time.perf_counter()
            model.train()
            mb_count = _compute_minibatch_count(B, T, cfg.minibatches, cfg.max_frames_per_mb)
            pg_losses: list[float] = []
            vf_losses: list[float] = []
            aux_losses: list[float] = []
            entropies: list[float] = []
            kls: list[float] = []
            clipfracs: list[float] = []
            grad_norms: list[float] = []
            kl_early_stopped = False

            def _compute_aux_loss(aux_out: dict, mb_idx_t: torch.Tensor) -> torch.Tensor:
                if not aux_out or aux_dyn_buf is None or aux_frz_buf is None or aux_rtg_buf is None:
                    return torch.zeros((), dtype=torch.float32, device=device)
                dyn_p = aux_out["dynamics"].float()
                dyn_t = aux_dyn_buf[:, mb_idx_t]
                l_xy = nn.functional.mse_loss(dyn_p[..., :2], dyn_t[..., :2])
                l_fl = nn.functional.binary_cross_entropy_with_logits(dyn_p[..., 2], dyn_t[..., 2])
                l_frz = nn.functional.binary_cross_entropy_with_logits(aux_out["freeze"].float(), aux_frz_buf[:, mb_idx_t])
                l_rtg = nn.functional.cross_entropy(
                    aux_out["rtg_logits"].float().reshape(-1, cfg.aux_dist_bins),
                    aux_rtg_buf[:, mb_idx_t].reshape(-1),
                )
                return l_xy + l_fl + l_frz + l_rtg

            for _epoch in range(cfg.ppo_epochs):
                env_perm = torch.randperm(B, device=device)
                mb_splits = torch.tensor_split(env_perm, mb_count)
                for mb_idx in mb_splits:
                    if len(mb_idx) == 0:
                        continue
                    mb_adv = adv_buf[:, mb_idx]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    optimizer.zero_grad(set_to_none=True)
                    aux_out_mb: dict = {}
                    if amp_enabled:
                        with torch.autocast("cuda", dtype=amp_dtype):
                            if use_aux:
                                new_lp, new_v, ent, aux_out_mb = model.evaluate_sequences(
                                    sp_buf[:, mb_idx],
                                    pr_buf[:, mb_idx],
                                    act_buf[:, mb_idx],
                                    done_prev_buf[:, mb_idx],
                                    h0[:, mb_idx],
                                    return_aux=True,
                                )
                            else:
                                new_lp, new_v, ent = model.evaluate_sequences(
                                    sp_buf[:, mb_idx],
                                    pr_buf[:, mb_idx],
                                    act_buf[:, mb_idx],
                                    done_prev_buf[:, mb_idx],
                                    h0[:, mb_idx],
                                )
                            log_ratio = new_lp - lp_buf[:, mb_idx]
                            ratio = torch.exp(log_ratio)
                            surr1 = ratio * mb_adv
                            surr2 = torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef) * mb_adv
                            pg_loss = -torch.min(surr1, surr2).mean()
                            vf_loss = 0.5 * ((new_v - norm_ret_buf[:, mb_idx]) ** 2).mean()
                            ent_mean = ent.mean()
                            aux_loss_t = _compute_aux_loss(aux_out_mb, mb_idx) if use_aux else torch.zeros((), dtype=torch.float32, device=device)
                            loss = pg_loss + cfg.vf_coef * vf_loss - (ent_coef + cfg.action_diversity_coef) * ent_mean + cfg.aux_loss_coef * aux_loss_t
                    else:
                        if use_aux:
                            new_lp, new_v, ent, aux_out_mb = model.evaluate_sequences(
                                sp_buf[:, mb_idx],
                                pr_buf[:, mb_idx],
                                act_buf[:, mb_idx],
                                done_prev_buf[:, mb_idx],
                                h0[:, mb_idx],
                                return_aux=True,
                            )
                        else:
                            new_lp, new_v, ent = model.evaluate_sequences(
                                sp_buf[:, mb_idx],
                                pr_buf[:, mb_idx],
                                act_buf[:, mb_idx],
                                done_prev_buf[:, mb_idx],
                                h0[:, mb_idx],
                            )
                        log_ratio = new_lp - lp_buf[:, mb_idx]
                        ratio = torch.exp(log_ratio)
                        surr1 = ratio * mb_adv
                        surr2 = torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef) * mb_adv
                        pg_loss = -torch.min(surr1, surr2).mean()
                        vf_loss = 0.5 * ((new_v - norm_ret_buf[:, mb_idx]) ** 2).mean()
                        ent_mean = ent.mean()
                        aux_loss_t = _compute_aux_loss(aux_out_mb, mb_idx) if use_aux else torch.zeros((), dtype=torch.float32, device=device)
                        loss = pg_loss + cfg.vf_coef * vf_loss - (ent_coef + cfg.action_diversity_coef) * ent_mean + cfg.aux_loss_coef * aux_loss_t

                    with torch.no_grad():
                        approx_kl_t = ((ratio.float() - 1.0) - log_ratio.float()).mean()
                        clipfrac_t = ((ratio.float() - 1.0).abs() > cfg.clip_coef).float().mean()
                        kl_val = float(approx_kl_t.item())
                        cf_val = float(clipfrac_t.item())

                    loss.backward()
                    gn = float(nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm).item())
                    optimizer.step()

                    pg_losses.append(float(pg_loss.item()))
                    vf_losses.append(float(vf_loss.item()))
                    if use_aux:
                        aux_losses.append(float(aux_loss_t.item()))
                    entropies.append(float(ent_mean.item()))
                    kls.append(kl_val)
                    clipfracs.append(cf_val)
                    grad_norms.append(gn)

                    if cfg.target_kl > 0.0 and kl_val > float(cfg.target_kl):
                        kl_early_stopped = True
                        break
                if kl_early_stopped:
                    break

            t_ppo_s = time.perf_counter() - t_ppo0
            upd_dt = time.perf_counter() - t_upd
            fps_dec = (B * T) / max(upd_dt, 1e-6)
            fps_phys = fps_dec * eff_frame_skip
            mem_stats = collect_memory_stats(device)
            cpu_stats = cpu_mon.sample()
            gpu_stats = collect_gpu_stats(device)

            ep_raw_mean = (
                round(sum(completed_ep_raw_returns) / len(completed_ep_raw_returns), 3)
                if completed_ep_raw_returns
                else None
            )
            ep_boot_mean = (
                round(sum(completed_ep_boot_returns) / len(completed_ep_boot_returns), 3)
                if completed_ep_boot_returns
                else None
            )
            ep_len_mean = round(sum(completed_ep_lens) / len(completed_ep_lens), 1) if completed_ep_lens else None
            fall_rate = round(sum(completed_ep_falls) / len(completed_ep_falls), 4) if completed_ep_falls else None

            metric_row: dict = {
                "ts": round(time.time(), 2),
                "run_id": run_id,
                "update": upd,
                "total_env_steps": total_env_steps,
                "total_physics_frames": total_env_steps * eff_frame_skip,
                "device": str(device),
                "decision_hz": eff_decision_hz,
                "decision_fps": round(fps_dec, 1),
                "physics_fps": round(fps_phys, 1),
                "t_rollout_s": round(t_rollout_s, 3),
                "t_replace_s": round(t_replace_s, 3),
                "t_ppo_s": round(t_ppo_s, 3),
                "curriculum_mode": curriculum.mode,
                "frontier_tier": curriculum.frontier_tier,
                "speed_ramp": round(curriculum.speed_ramp, 3),
                "ent_coef": round(ent_coef, 5),
                "ent_held": bool(cfg.ent_hold_enabled and not t2_mastered),
                "minibatches_used": mb_count,
                "minibatches_executed": len(pg_losses),
                "kl_early_stopped": kl_early_stopped,
                "chunk_milestones_hit": chunk_milestones_hit,
                "sp_buf_dtype": str(buf_dtype).replace("torch.", ""),
                "async_procgen": producer is not None,
                "procgen_workers": cfg.procgen_workers,
                "train_win_rates": {str(t): round(v, 4) for t, v in curriculum.all_win_rates().items()},
                "ep_raw_return_mean": ep_raw_mean,
                "ep_boot_return_mean": ep_boot_mean,
                "ep_return_mean": ep_raw_mean,
                "ep_win_rate": round(sum(completed_ep_wins) / len(completed_ep_wins), 4) if completed_ep_wins else None,
                "ep_len_mean": ep_len_mean,
                "tier_ep_len_mean": {str(t): round(sum(v) / len(v), 1) for t, v in sorted(tier_ep_lens.items()) if v},
                "fall_rate": fall_rate,
                "tier_fall_rates": {str(t): round(sum(v) / len(v), 4) for t, v in sorted(tier_ep_falls.items()) if v},
                "jump_hold_frac": round(jump_hold_frac, 4),
                "action_unique_active": act_unique,
                "action_emp_entropy": round(act_emp_ent, 4),
                "pg_loss": round(sum(pg_losses) / max(1, len(pg_losses)), 5),
                "vf_loss": round(sum(vf_losses) / max(1, len(vf_losses)), 5),
                "aux_loss": round(sum(aux_losses) / max(1, len(aux_losses)), 5) if aux_losses else None,
                "entropy": round(sum(entropies) / max(1, len(entropies)), 4),
                "approx_kl": round(sum(kls) / max(1, len(kls)), 6),
                "clipfrac": round(sum(clipfracs) / max(1, len(clipfracs)), 4),
                "grad_norm": round(sum(grad_norms) / max(1, len(grad_norms)), 4),
                "explained_variance": round(ev, 4),
                "value_mean": round(val_mean, 4),
                "value_std": round(val_std, 4),
                "return_mean": round(ret_mean, 4),
                "return_std": round(ret_std, 4),
                "value_norm_mu": round(value_norm.mu, 4) if value_norm is not None else 0.0,
                "value_norm_sigma": round(value_norm.sigma, 4) if value_norm is not None else 1.0,
                "plr_buffer_size": len(plr) if plr is not None else 0,
                "plr_mean_score": plr.stats()["mean_score"] if plr is not None else 0.0,
                "elapsed_s": round(time.perf_counter() - t_start, 2),
                **mem_stats,
                **cpu_stats,
                **gpu_stats,
            }

            is_final_upd = upd == start_update + cfg.total_updates
            did_off_eval = bool(cfg.eval_every > 0 and (upd % cfg.eval_every == 0 or is_final_upd))
            val_cadence = cfg.val_eval_every if cfg.val_eval_every > 0 else cfg.eval_every
            did_val_eval = bool(val_cadence > 0 and (upd % val_cadence == 0 or is_final_upd))
            time_up = bool(cfg.max_duration_seconds > 0.0 and (time.perf_counter() - t_start) >= cfg.max_duration_seconds)
            did_eval = did_off_eval or did_val_eval or time_up

            if did_eval:
                eval_label = "Val + Official" if ((did_val_eval or time_up) and (did_off_eval or time_up)) else ("Val Suite" if did_val_eval else "Official Multi-Seed")
                tracker.set_state(
                    "evaluating",
                    "Evaluating",
                    detail=f"{eval_label} (update {upd})",
                    update=upd,
                    mem=mem_stats,
                )
                t_eval0 = time.perf_counter()
                val_res: dict | None = None
                off_res: dict | None = None

                if did_val_eval or time_up:
                    val_res = eval_val_suite(
                        model,
                        device=device,
                        val_path=VAL_SUITE_PATH,
                        stall_patience_s=cfg.eval_stall_patience_s,
                    )
                    last_val_t2_wr = float(val_res["tier_win_rates"].get(2, 0.0))
                    curr_ev = curriculum.step_eval(val_res["tier_win_rates"])
                    if producer is not None:
                        producer.set_frontier_tier(curriculum.frontier_tier)
                        producer.set_active_tiers(curriculum.active_tiers())

                    metric_row["val_overall_win_rate"] = val_res["overall_win_rate"]
                    metric_row["val_overall_mean_prog_pct"] = val_res["overall_mean_prog_pct"]
                    metric_row["val_tier_win_rates"] = {str(k): v for k, v in val_res["tier_win_rates"].items()}
                    metric_row["val_tier_mean_prog_pct"] = {str(k): v for k, v in val_res["tier_mean_prog_pct"].items()}
                    metric_row["archetype_win_rates"] = val_res["archetype_win_rates"]
                    metric_row["archetype_chunk_cross_rates"] = val_res["archetype_chunk_cross_rates"]
                    metric_row["curriculum_advanced"] = curr_ev["advanced"]

                if did_off_eval or time_up:
                    off_res = eval_official_multiseed_sim(
                        model,
                        device=device,
                        max_seconds=cfg.eval_official_max_seconds,
                        official_path=OFFICIAL_LEVEL_PATH,
                        num_rollouts=cfg.eval_official_rollouts,
                    )
                    metric_row["sim_official_completed"] = off_res["completed"]
                    metric_row["sim_official_completion_rate"] = off_res["completion_rate"]
                    metric_row["sim_official_progress_pct"] = off_res["progress_pct"]
                    metric_row["sim_official_median_pct"] = off_res["progress_median_pct"]
                    metric_row["sim_official_mean_pct"] = off_res["progress_mean_pct"]
                    metric_row["sim_official_best_pct"] = off_res["progress_best_pct"]
                    metric_row["sim_official_greedy_pct"] = off_res["greedy_progress_pct"]
                    metric_row["sim_official_time_s"] = off_res["time_s"]
                    metric_row["sim_official_reach_probs"] = off_res["reach_probs"]

                metric_row["eval_dt_s"] = round(time.perf_counter() - t_eval0, 2)

                extra_meta: dict = {}
                if val_res is not None:
                    extra_meta["val_overall_win_rate"] = val_res["overall_win_rate"]
                    extra_meta["val_overall_mean_prog_pct"] = val_res["overall_mean_prog_pct"]
                if off_res is not None:
                    extra_meta["sim_official_progress_pct"] = off_res["progress_pct"]
                    extra_meta["sim_official_completed"] = off_res["completed"]
                    extra_meta["sim_official_time_s"] = off_res["time_s"]
                meta_now = _build_meta(extra_meta)

                # Val-only model selection (E2)
                if val_res is not None:
                    cand_score = (float(val_res["overall_win_rate"]), float(val_res["overall_mean_prog_pct"]))
                    if cand_score >= best_val_score:
                        best_val_score = cand_score
                        best_val_wr = float(val_res["overall_win_rate"])
                        meta_now["best_val_wr"] = best_val_wr
                        meta_now["best_val_prog"] = best_val_score[1]
                        save_checkpoint(ckpt_dir / "best_val.pt", model, optimizer, curriculum.state_dict(), meta_now)

                if off_res is not None and cfg.save_official_pb_ckpt:
                    is_new_off_pb = False
                    if off_res["completed"] and (off_res["time_s"] < best_off_time or best_off_prog < 100.0):
                        is_new_off_pb = True
                        best_off_prog = 100.0
                        best_off_time = off_res["time_s"]
                    elif (not off_res["completed"]) and off_res["progress_pct"] > best_off_prog:
                        is_new_off_pb = True
                        best_off_prog = off_res["progress_pct"]
                    if is_new_off_pb:
                        meta_now["best_off_prog"] = best_off_prog
                        meta_now["best_off_time"] = best_off_time
                        save_checkpoint(ckpt_dir / "best_official_sim.pt", model, optimizer, curriculum.state_dict(), meta_now)

            _append_metric(metrics_path, metric_row)
            last_summary = metric_row
            last_completed_upd = upd

            tracker.set_state(
                "training",
                "Training",
                detail=f"{metric_row['physics_fps']:,.0f} phys FPS | T{curriculum.frontier_tier} | r={t_rollout_s:.2f}s rep={t_replace_s:.2f}s ppo={t_ppo_s:.2f}s",
                update=upd,
                mem=mem_stats,
                cpu=cpu_stats,
                gpu=gpu_stats,
                extra={
                    "physics_fps": metric_row["physics_fps"],
                    "total_physics_frames": metric_row["total_physics_frames"],
                    "frontier_tier": curriculum.frontier_tier,
                },
            )

            if did_eval or upd % 10 == 0 or time_up:
                extra_eval = ""
                if did_eval or time_up:
                    extra_eval = (
                        f" | val_wr={metric_row.get('val_overall_win_rate', 0.0):.3f}"
                        f" val_prog={metric_row.get('val_overall_mean_prog_pct', 0.0):.1f}%"
                        f" off_prog={metric_row.get('sim_official_progress_pct', 0.0):.1f}%"
                    )
                vram_tag = f" vram={mem_stats.get('gpu_vram_alloc_gb', 0):.1f}G" if "gpu_vram_alloc_gb" in mem_stats else ""
                print(
                    f"[upd {upd}] {metric_row['physics_fps']:,.0f} phys FPS (r={t_rollout_s:.2f}s rep={t_replace_s:.2f}s ppo={t_ppo_s:.2f}s{vram_tag}) | T{curriculum.frontier_tier}"
                    f" | ret={metric_row['ep_return_mean']} | ent={metric_row['entropy']:.3f}"
                    f"{extra_eval} | {metric_row['elapsed_s']:.0f}s",
                    flush=True,
                )

            did_save = bool(
                cfg.save_every > 0 and (upd % cfg.save_every == 0 or upd == start_update + cfg.total_updates)
            )
            if did_save or time_up:
                save_checkpoint(ckpt_dir / "latest.pt", model, optimizer, curriculum.state_dict(), _build_meta())

            now_t = time.perf_counter()
            did_sync_step = bool(cfg.sync_every > 0 and upd % cfg.sync_every == 0)
            did_sync_time = bool(
                cfg.sync_interval_minutes > 0.0 and (now_t - last_sync_t) >= cfg.sync_interval_minutes * 60.0
            )
            if sync_callback is not None and (did_sync_step or did_sync_time or time_up):
                tracker.set_state("syncing", "Syncing to GitHub", detail=f"Pushing runs-sync (update {upd})", update=upd, mem=mem_stats)
                sync_callback(ckpt_dir)
                last_sync_t = time.perf_counter()
                tracker.set_state("training", "Training", detail=f"Resumed after sync (update {upd})", update=upd, mem=mem_stats)

            if time_up:
                break
        if owns_tracker:
            tracker.set_state("finished", "Idle (last run finished)", detail=f"Finished at update {last_summary.get('update', '?')}", update=last_summary.get("update"))
    except KeyboardInterrupt:
        if last_completed_upd > start_update:
            upd = last_completed_upd
            save_checkpoint(ckpt_dir / "latest.pt", model, optimizer, curriculum.state_dict(), _build_meta({"interrupted": True}))
        if owns_tracker:
            tracker.set_state("finished", "Idle (interrupted safely)", detail=f"Saved latest.pt at update {last_completed_upd}", update=last_completed_upd)
        raise
    except Exception as exc:
        if owns_tracker:
            tracker.set_state("error", "Error", detail=str(exc)[:180])
        raise
    finally:
        if producer is not None:
            producer.close()
        if owns_tracker:
            tracker.close()

    return last_summary
