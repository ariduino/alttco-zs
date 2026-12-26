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

import torch
import torch.nn as nn

from ..config import CHECKPOINTS_DIR, METRICS_PATH, OFFICIAL_LEVEL_PATH, STATUS_PATH, VAL_SUITE_PATH, ensure_dirs
from ..eval.sim_eval import eval_combined_sim
from ..model.network import IMPALAGRUActorCritic, load_checkpoint, save_checkpoint
from ..procgen.generator import ProceduralTowerGenerator
from ..sim.constants import FRAME_SKIP, OBS_CHANNELS, OBS_WINDOW, PROP_DIM, TILE_SIZE
from ..sim.domain_rand import DomainRandConfig
from ..sim.env_batch import ALTTCOBatchEnv
from ..sim.level_batch import LevelSpec
from .curriculum import CurriculumController
from .telemetry import CpuMonitor, StatusTracker, collect_memory_stats


def _procgen_worker_batch(seed: int, tier: int, count: int) -> list[LevelSpec]:
    """Top-level picklable worker generating a batch of verified towers on a spare CPU core."""
    g = ProceduralTowerGenerator(seed=seed)
    return [g.generate_tower(tier=tier) for _ in range(count)]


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
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    ent_coef_start: float = 0.015
    ent_coef_end: float = 0.005
    ent_anneal_updates: int = 500
    max_grad_norm: float = 0.5
    eval_every: int = 10
    eval_official_max_seconds: float = 180.0
    eval_stall_patience_s: float = 25.0
    save_every: int = 10
    sync_every: int = 0
    sync_interval_minutes: float = 10.0
    refresh_on_done: bool = True
    async_procgen: bool = True
    compile_mode: str = ""
    sp_buf_dtype: str = "auto"
    chunk_milestone_bonus: float = 1.0
    start_tier: int = 1
    seed: int = 42
    domain_rand: bool = True
    use_amp: bool = True
    channels_last: bool = True
    cnn_widths: tuple[int, int, int] = (32, 64, 64)
    gru_hidden: int = 256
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
    ) -> None:
        self.max_tier = int(max_tier)
        self.num_workers = max(0, int(num_workers))
        self._frontier_tier = max(1, min(self.max_tier, int(frontier_tier)))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._gen = ProceduralTowerGenerator(seed=seed)
        if rng_state is not None:
            try:
                self._gen.rng.bit_generator.state = rng_state
            except Exception:
                pass
        self._fallback_gen = ProceduralTowerGenerator(seed=seed + 7919)
        self._seed_counter = int(seed) + 100003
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

    def _next_tier_to_fill(self) -> int | None:
        with self._lock:
            ft = self._frontier_tier
        order = [ft] + list(range(1, ft))
        for t in order:
            if not self._queues[t].full():
                return t
        return None

    def _next_seed(self) -> int:
        with self._lock:
            self._seed_counter += 17
            return self._seed_counter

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
                        fut = self._pool.submit(_procgen_worker_batch, self._next_seed(), tier, batch_sz)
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
                spec = self._gen.generate_tower(tier=tier)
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
            return self._fallback_gen.generate_tower(tier=t)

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
    base = {1: 450, 2: 800, 3: 1300, 4: 2200}.get(tier, 900)
    return int(base * mult)


def _sample_episode_max_steps(
    tiers: Sequence[int],
    mult: float,
    jitter: float,
    rng: torch.Generator,
    device: torch.device,
    step_quantum: int = 16,
) -> torch.Tensor:
    bases = torch.tensor([float(_max_steps_for_tier(int(t), mult)) for t in tiers], dtype=torch.float32)
    if jitter > 0.0 and len(tiers) > 0:
        scales = (1.0 - jitter) + (2.0 * jitter) * torch.rand(len(tiers), generator=rng)
        bases = bases * scales
    if step_quantum > 1 and len(tiers) > 0:
        # Quantize reset horizons into clean step buckets so done.any() fires in batches instead of every tick
        lo_vals = torch.clamp_min((bases * 0.0 + 30.0), 30.0)
        bases = torch.maximum(lo_vals, (bases / float(step_quantum)).round() * float(step_quantum))
    return torch.clamp_min(bases.round().long(), 30).to(device)


def _initial_staggered_max_steps(
    tiers: Sequence[int],
    mult: float,
    stagger: bool,
    jitter: float,
    rng: torch.Generator,
    device: torch.device,
    buckets: int = 16,
) -> torch.Tensor:
    if not stagger or len(tiers) <= 1:
        return _sample_episode_max_steps(tiers, mult, jitter, rng, device, step_quantum=1)
    bases = torch.tensor([float(_max_steps_for_tier(int(t), mult)) for t in tiers], dtype=torch.float32)
    hi = 1.0 + max(0.0, float(jitter))
    if buckets > 0 and buckets < len(tiers):
        b_scales = torch.linspace(0.55, hi, buckets)
        b_idx = torch.arange(len(tiers)) % buckets
        perm = torch.randperm(len(tiers), generator=rng)
        staggered = bases * b_scales[b_idx[perm]]
    else:
        ramp = torch.linspace(0.50, hi, len(tiers))
        perm = torch.randperm(len(tiers), generator=rng)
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
) -> list[LevelSpec]:
    """Generate a fast pool of verified towers and tile across B slots (unique towers refill on reset)."""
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
                        futs.append(pool.submit(_procgen_worker_batch, seed + 9001 + seq * 37, t, chunk))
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
        pool_specs.append(gen.generate_tower(tier=curriculum.sample_tier()))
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

    gen = ProceduralTowerGenerator(seed=cfg.seed + 1000)
    curriculum = CurriculumController(start_tier=cfg.start_tier, seed=cfg.seed)

    # Model & optimizer (or resume)
    start_update = 0
    total_env_steps = 0
    best_val_wr = -1.0
    best_off_prog = -1.0
    best_off_time = 1e9
    ent_anneal_updates = max(cfg.ent_anneal_updates, cfg.total_updates)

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
        best_off_prog = float(meta.get("best_off_prog", -1.0))
        best_off_time = float(meta.get("best_off_time", 1e9))
        ent_anneal_updates = int(meta.get("ent_anneal_updates", ent_anneal_updates))
        # Restore procedural generator RNG state so resumes keep generating unseen towers
        gen_rng_state = meta.get("gen_rng_state")
        if gen_rng_state is not None:
            try:
                gen.rng.bit_generator.state = gen_rng_state
            except Exception:
                pass
    else:
        model = IMPALAGRUActorCritic(
            gru_hidden=cfg.gru_hidden,
            cnn_widths=cfg.cnn_widths,
        ).to(device)
        if cfg.channels_last and device.type == "cuda":
            model.enable_channels_last(True)
        optimizer = _make_optimizer(model)

    B = cfg.num_envs
    T = cfg.rollout_len
    dr = DomainRandConfig(enabled=cfg.domain_rand)
    init_levels = _generate_initial_tower_pool(
        gen=gen,
        curriculum=curriculum,
        num_envs=B,
        pool_size=cfg.init_tower_pool_size,
        num_workers=cfg.procgen_workers,
        status_tracker=tracker,
        seed=cfg.seed + start_update * 101,
    )
    env = ALTTCOBatchEnv(init_levels, device=device, domain_rand=dr, seed=cfg.seed + start_update * 10007)

    best_y = env.y.clone()
    ep_steps = torch.zeros(B, dtype=torch.long, device=device)
    ep_return = torch.zeros(B, dtype=torch.float32, device=device)
    ep_max_chunk = torch.zeros(B, dtype=torch.long, device=device)
    ep_rng = torch.Generator(device="cpu").manual_seed(cfg.seed + 31337)
    ep_tiers = torch.tensor([s.tier for s in env.levels.specs], dtype=torch.long, device=device)
    ep_max_steps = _initial_staggered_max_steps(
        ep_tiers.tolist(),
        cfg.max_episode_steps_mult,
        cfg.stagger_initial_timeouts,
        cfg.episode_timeout_jitter,
        ep_rng,
        device,
        buckets=cfg.timeout_stagger_buckets,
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
            model.encode_obs = torch.compile(model.encode_obs, mode=cfg.compile_mode, dynamic=True)  # type: ignore[method-assign]
        except Exception as e:
            print(f"[v3] torch.compile skipped ({e}); continuing eager", flush=True)

    last_summary: dict = {}
    t_start = time.perf_counter()
    last_sync_t = t_start
    cpu_mon = CpuMonitor()
    run_id = f"{int(time.time()) % 1000000:06d}"
    last_completed_upd = start_update

    sp_buf = torch.zeros((T, B, OBS_CHANNELS, OBS_WINDOW, OBS_WINDOW), dtype=buf_dtype, device=device)
    pr_buf = torch.zeros((T, B, PROP_DIM), dtype=torch.float32, device=device)
    act_buf = torch.zeros((T, B), dtype=torch.long, device=device)
    lp_buf = torch.zeros((T, B), dtype=torch.float32, device=device)
    rew_buf = torch.zeros((T, B), dtype=torch.float32, device=device)
    val_buf = torch.zeros((T, B), dtype=torch.float32, device=device)
    done_prev_buf = torch.zeros((T, B), dtype=torch.float32, device=device)
    done_buf = torch.zeros((T, B), dtype=torch.float32, device=device)

    chunk_ys_tensor = _build_chunk_ys_tensor(env.levels.specs, device=device)
    producer: AsyncTowerProducer | None = None
    if cfg.async_procgen and cfg.refresh_on_done:
        buf_per_tier = (
            int(cfg.procgen_buffer_per_tier)
            if cfg.procgen_buffer_per_tier > 0
            else max(64, min(1024, max(1, B // 2)))
        )
        producer = AsyncTowerProducer(
            seed=cfg.seed + 5000 + start_update * 31,
            frontier_tier=curriculum.frontier_tier,
            buffer_per_tier=buf_per_tier,
            rng_state=gen.rng.bit_generator.state,
            num_workers=cfg.procgen_workers,
        )

    def _build_meta(extra: dict | None = None) -> dict:
        m = {
            "update": upd,
            "total_env_steps": total_env_steps,
            "best_val_wr": best_val_wr,
            "best_off_prog": best_off_prog,
            "best_off_time": best_off_time,
            "ent_anneal_updates": ent_anneal_updates,
            "gen_rng_state": producer.rng_state() if producer is not None else gen.rng.bit_generator.state,
            "config": asdict(cfg),
        }
        if extra:
            m.update(extra)
        return m

    try:
        for upd in range(start_update + 1, start_update + cfg.total_updates + 1):
            t_upd = time.perf_counter()
            t_replace_s = 0.0
            # Persistent entropy annealing across --resume runs
            frac = min(1.0, upd / float(max(1, ent_anneal_updates)))
            ent_coef = cfg.ent_coef_start + frac * (cfg.ent_coef_end - cfg.ent_coef_start)
            time_pen = curriculum.time_penalty_per_step()

            h0 = h.detach().clone()
            model.eval()
            completed_ep_returns: list[float] = []
            completed_ep_wins: list[int] = []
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

                    sp_next, pr_next, comp = env.step(a, frame_skip=FRAME_SKIP)
                    ep_steps += 1
                    total_env_steps += B

                    # High-water vertical progress reward (non-farmable)
                    delta_tiles = torch.clamp_min((best_y - env.y) / float(TILE_SIZE), 0.0)
                    best_y = torch.minimum(best_y, env.y)
                    rew = 0.25 * delta_tiles + time_pen

                    # Vectorized GPU chunk milestone bonus (zero CPU sync!)
                    if cfg.chunk_milestone_bonus > 0.0:
                        gain, ep_max_chunk = compute_chunk_milestone_update(env.y, chunk_ys_tensor, ep_max_chunk)
                        rew = rew + cfg.chunk_milestone_bonus * gain.float()
                        chunk_milestones_tensor = chunk_milestones_tensor + gain.sum()

                    # Vectorized summit completion bonus (zero comp.any() sync!)
                    par_steps = torch.clamp_min(ep_max_steps.float() * 0.45, 60.0)
                    if curriculum.speed_ramp > 0.0:
                        ratio = torch.clamp(par_steps / torch.clamp_min(ep_steps.float(), 1.0), 0.0, 2.0)
                        summit_rew = 20.0 + curriculum.speed_ramp * 15.0 * ratio
                    else:
                        summit_rew = 20.0
                    rew = rew + torch.where(comp, summit_rew, 0.0)

                    timeout = ep_steps >= ep_max_steps
                    trunc = timeout & (~comp)
                    done = comp | timeout

                    act_buf[t] = a
                    lp_buf[t] = lp.float()
                    val_buf[t] = v.float()
                    done_buf[t] = done.float()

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
                            rew[t_ids] += cfg.gamma * v_boot.float()

                        rew_buf[t] = rew
                        ep_return += rew

                        done_ids = torch.nonzero(done, as_tuple=False).reshape(-1)
                        done_id_list = done_ids.tolist()
                        for idx in done_id_list:
                            t_ep = int(ep_tiers[idx].item())
                            w_ep = bool(comp[idx].item())
                            curriculum.record_episode(t_ep, w_ep)
                            completed_ep_returns.append(float(ep_return[idx].item()))
                            completed_ep_wins.append(1 if w_ep else 0)

                        # Slot-only replacement & obs build (never touches active environments!)
                        if cfg.refresh_on_done:
                            new_tiers = [curriculum.sample_tier() for _ in done_id_list]
                            if producer is not None:
                                new_specs = producer.get_batch(new_tiers)
                            else:
                                new_specs = [gen.generate_tower(tier=tier_i) for tier_i in new_tiers]
                            sp_reset, pr_reset = env.replace_levels(
                                new_specs, env_mask=done, return_only_masked=True
                            )
                            chunk_ys_tensor = _update_chunk_ys_rows(chunk_ys_tensor, done_ids, new_specs)
                            new_tiers_t = torch.tensor([s.tier for s in new_specs], dtype=torch.long, device=device)
                            new_max_t = _sample_episode_max_steps(
                                [int(s.tier) for s in new_specs],
                                cfg.max_episode_steps_mult,
                                cfg.episode_timeout_jitter,
                                ep_rng,
                                device,
                            )
                            ep_tiers[done_ids] = new_tiers_t
                            ep_max_steps[done_ids] = new_max_t
                        else:
                            sp_reset, pr_reset = env.reset(env_mask=done, return_only_masked=True)
                            ep_max_steps[done_ids] = _sample_episode_max_steps(
                                ep_tiers[done_ids].tolist(),
                                cfg.max_episode_steps_mult,
                                cfg.episode_timeout_jitter,
                                ep_rng,
                                device,
                            )

                        best_y[done_ids] = env.y[done_ids]
                        ep_steps[done_ids] = 0
                        ep_return[done_ids] = 0.0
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
                last_val = last_val.float()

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

            # PPO update: re-shuffle every epoch, tensor_split drops ZERO remainder envs, VRAM-safe mb_count
            t_ppo0 = time.perf_counter()
            model.train()
            mb_count = _compute_minibatch_count(B, T, cfg.minibatches, cfg.max_frames_per_mb)
            pg_losses: list[float] = []
            vf_losses: list[float] = []
            entropies: list[float] = []

            for _epoch in range(cfg.ppo_epochs):
                env_perm = torch.randperm(B, device=device)
                mb_splits = torch.tensor_split(env_perm, mb_count)
                for mb_idx in mb_splits:
                    if len(mb_idx) == 0:
                        continue
                    mb_adv = adv_buf[:, mb_idx]
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                    optimizer.zero_grad(set_to_none=True)
                    if amp_enabled:
                        with torch.autocast("cuda", dtype=amp_dtype):
                            new_lp, new_v, ent = model.evaluate_sequences(
                                sp_buf[:, mb_idx],
                                pr_buf[:, mb_idx],
                                act_buf[:, mb_idx],
                                done_prev_buf[:, mb_idx],
                                h0[:, mb_idx],
                            )
                            ratio = torch.exp(new_lp - lp_buf[:, mb_idx])
                            surr1 = ratio * mb_adv
                            surr2 = torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef) * mb_adv
                            pg_loss = -torch.min(surr1, surr2).mean()
                            vf_loss = 0.5 * ((new_v - ret_buf[:, mb_idx]) ** 2).mean()
                            ent_mean = ent.mean()
                            loss = pg_loss + cfg.vf_coef * vf_loss - ent_coef * ent_mean
                    else:
                        new_lp, new_v, ent = model.evaluate_sequences(
                            sp_buf[:, mb_idx],
                            pr_buf[:, mb_idx],
                            act_buf[:, mb_idx],
                            done_prev_buf[:, mb_idx],
                            h0[:, mb_idx],
                        )
                        ratio = torch.exp(new_lp - lp_buf[:, mb_idx])
                        surr1 = ratio * mb_adv
                        surr2 = torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef) * mb_adv
                        pg_loss = -torch.min(surr1, surr2).mean()
                        vf_loss = 0.5 * ((new_v - ret_buf[:, mb_idx]) ** 2).mean()
                        ent_mean = ent.mean()
                        loss = pg_loss + cfg.vf_coef * vf_loss - ent_coef * ent_mean

                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    optimizer.step()

                    pg_losses.append(float(pg_loss.item()))
                    vf_losses.append(float(vf_loss.item()))
                    entropies.append(float(ent_mean.item()))

            t_ppo_s = time.perf_counter() - t_ppo0
            upd_dt = time.perf_counter() - t_upd
            fps_dec = (B * T) / max(upd_dt, 1e-6)
            fps_phys = fps_dec * FRAME_SKIP
            mem_stats = collect_memory_stats(device)
            cpu_stats = cpu_mon.sample()

            metric_row: dict = {
                "ts": round(time.time(), 2),
                "run_id": run_id,
                "update": upd,
                "total_env_steps": total_env_steps,
                "total_physics_frames": total_env_steps * FRAME_SKIP,
                "device": str(device),
                "decision_hz": 30,
                "decision_fps": round(fps_dec, 1),
                "physics_fps": round(fps_phys, 1),
                "t_rollout_s": round(t_rollout_s, 3),
                "t_replace_s": round(t_replace_s, 3),
                "t_ppo_s": round(t_ppo_s, 3),
                "frontier_tier": curriculum.frontier_tier,
                "speed_ramp": round(curriculum.speed_ramp, 3),
                "ent_coef": round(ent_coef, 5),
                "minibatches_used": mb_count,
                "chunk_milestones_hit": chunk_milestones_hit,
                "sp_buf_dtype": str(buf_dtype).replace("torch.", ""),
                "async_procgen": producer is not None,
                "procgen_workers": cfg.procgen_workers,
                "train_win_rates": {str(t): round(v, 4) for t, v in curriculum.all_win_rates().items()},
                "ep_return_mean": round(sum(completed_ep_returns) / len(completed_ep_returns), 3) if completed_ep_returns else None,
                "ep_win_rate": round(sum(completed_ep_wins) / len(completed_ep_wins), 4) if completed_ep_wins else None,
                "pg_loss": round(sum(pg_losses) / max(1, len(pg_losses)), 5),
                "vf_loss": round(sum(vf_losses) / max(1, len(vf_losses)), 5),
                "entropy": round(sum(entropies) / max(1, len(entropies)), 4),
                "elapsed_s": round(time.perf_counter() - t_start, 2),
                **mem_stats,
                **cpu_stats,
            }

            did_eval = bool(cfg.eval_every > 0 and (upd % cfg.eval_every == 0 or upd == start_update + cfg.total_updates))
            time_up = bool(cfg.max_duration_seconds > 0.0 and (time.perf_counter() - t_start) >= cfg.max_duration_seconds)
            if did_eval or time_up:
                tracker.set_state(
                    "evaluating",
                    "Evaluating",
                    detail=f"51-env Val + Official (update {upd})",
                    update=upd,
                    mem=mem_stats,
                )
                t_eval0 = time.perf_counter()
                val_res, off_res = eval_combined_sim(
                    model,
                    device=device,
                    val_path=VAL_SUITE_PATH,
                    official_path=OFFICIAL_LEVEL_PATH,
                    max_official_seconds=cfg.eval_official_max_seconds,
                    stall_patience_s=cfg.eval_stall_patience_s,
                )
                eval_dt_s = time.perf_counter() - t_eval0
                curr_ev = curriculum.step_eval(val_res["tier_win_rates"])
                if producer is not None:
                    producer.set_frontier_tier(curriculum.frontier_tier)

                metric_row["eval_dt_s"] = round(eval_dt_s, 2)
                metric_row["val_overall_win_rate"] = val_res["overall_win_rate"]
                metric_row["val_overall_mean_prog_pct"] = val_res["overall_mean_prog_pct"]
                metric_row["val_tier_win_rates"] = {str(k): v for k, v in val_res["tier_win_rates"].items()}
                metric_row["val_tier_mean_prog_pct"] = {str(k): v for k, v in val_res["tier_mean_prog_pct"].items()}
                metric_row["archetype_win_rates"] = val_res["archetype_win_rates"]
                metric_row["sim_official_completed"] = off_res["completed"]
                metric_row["sim_official_progress_pct"] = off_res["progress_pct"]
                metric_row["sim_official_time_s"] = off_res["time_s"]
                metric_row["curriculum_advanced"] = curr_ev["advanced"]

                meta_now = _build_meta(
                    {
                        "sim_official_progress_pct": off_res["progress_pct"],
                        "sim_official_completed": off_res["completed"],
                        "sim_official_time_s": off_res["time_s"],
                        "val_overall_win_rate": val_res["overall_win_rate"],
                    }
                )

                if val_res["overall_win_rate"] >= best_val_wr:
                    best_val_wr = val_res["overall_win_rate"]
                    meta_now["best_val_wr"] = best_val_wr
                    save_checkpoint(ckpt_dir / "best_val.pt", model, optimizer, curriculum.state_dict(), meta_now)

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
