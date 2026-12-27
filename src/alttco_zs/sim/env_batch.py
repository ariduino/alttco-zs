"""Vectorized PyTorch ALTTCO physics simulator (MPS + CUDA + CPU).

Zero Python loops over batch dimension B or full level grids in the hot path.
Exact parity with ALTTCO/scripts/player.gd and all 5 active special tiles.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch

from .constants import (
    BIT_JUMP,
    BIT_LEFT,
    BIT_RIGHT,
    CLOUD_ANIM_FRAMES,
    CLOUD_AREA_HALF,
    CLOUD_PASSABLE_THRESHOLD,
    COYOTE_TIME,
    FIREPLACE_HALF_H,
    FIREPLACE_HALF_W,
    FIREPLACE_OFFSET_Y,
    FIXED_DT,
    FRAME_SKIP,
    FREEZER_RADIUS,
    FREEZE_SLIDE_SPEED,
    FROZEN_TIME,
    GRAVITY,
    JUMP_BUFFER_TIME,
    JUMP_POWER,
    JUMP_RELEASE_FACTOR,
    MOVE_SPEED,
    OBS_CHANNELS,
    OBS_HALF,
    OBS_WINDOW,
    PLAYER_HALF_H,
    PLAYER_HALF_W,
    PROP_DIM,
    SPRING_AREA_HALF,
    SPRING_CD_FRAMES,
    SPRING_POWER,
    TERMINAL_VEL,
    TILE_SIZE,
    UNFROZEN_TIME,
    WATER_AREA_HALF,
    WATER_FREEZE_FRAMES,
)
from .domain_rand import DomainRandConfig
from .level_batch import LevelBatch, LevelSpec

# Local collision & area-check patch offsets (row, col)
def _make_offsets(r_lo: int, r_hi: int, c_lo: int, c_hi: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    rs = torch.arange(r_lo, r_hi + 1, dtype=torch.long, device=device)
    cs = torch.arange(c_lo, c_hi + 1, dtype=torch.long, device=device)
    gr, gc = torch.meshgrid(rs, cs, indexing="ij")
    return gr.reshape(-1), gc.reshape(-1)


def _overlap_water_or_cloud(
    px: torch.Tensor,
    py: torch.Tensor,
    tcx: torch.Tensor,
    tcy: torch.Tensor,
    half: float,
) -> torch.Tensor:
    return (torch.abs(px - tcx) <= (half + PLAYER_HALF_W)) & (torch.abs(py - tcy) <= (half + PLAYER_HALF_H))


def _overlap_freezer(
    px: torch.Tensor,
    py: torch.Tensor,
    tcx: torch.Tensor,
    tcy: torch.Tensor,
) -> torch.Tensor:
    # Capsule segment: x = px, y in [py - 4, py + 4], radius = 2.0
    cap_half = PLAYER_HALF_H - PLAYER_HALF_W  # 4.0
    cy_clamped = torch.clamp(tcy, py - cap_half, py + cap_half)
    dx = px - tcx
    dy = cy_clamped - tcy
    thresh = FREEZER_RADIUS + PLAYER_HALF_W  # 5.75
    return (dx * dx + dy * dy) <= (thresh * thresh)


def _overlap_fireplace(
    px: torch.Tensor,
    py: torch.Tensor,
    tcx: torch.Tensor,
    tcy: torch.Tensor,
) -> torch.Tensor:
    fcy = tcy + FIREPLACE_OFFSET_Y
    return (torch.abs(px - tcx) <= (FIREPLACE_HALF_W + PLAYER_HALF_W)) & (
        torch.abs(py - fcy) <= (FIREPLACE_HALF_H + PLAYER_HALF_H)
    )


class ALTTCOBatchEnv:
    """Batched PyTorch ALTTCO environment running B towers simultaneously."""

    def __init__(
        self,
        levels: Sequence[LevelSpec] | LevelBatch,
        device: torch.device | str = "cpu",
        domain_rand: DomainRandConfig | None = None,
        seed: int = 0,
        wide_view: bool = False,
    ) -> None:
        self.device = torch.device(device)
        if isinstance(levels, LevelBatch):
            self.levels = levels
            self.device = levels.device
        else:
            self.levels = LevelBatch(levels, device=self.device)

        self.B = self.levels.batch_size
        self.H = self.levels.max_h
        self.W = self.levels.max_w
        self.domain_rand = domain_rand or DomainRandConfig(enabled=False)
        self.wide_view = bool(wide_view)
        self.obs_channels = OBS_CHANNELS + (1 if self.wide_view else 0)

        self._gen = torch.Generator(device="cpu")
        self._gen.manual_seed(seed)

        # Precompute offset templates
        self._col_dr, self._col_dc = _make_offsets(-2, 2, -1, 1, self.device)
        self._area_dr, self._area_dc = _make_offsets(-2, 2, -2, 2, self.device)
        # Fireplace 48x48 offset -19 spans vertically [-43, +5] from tile center -> player checks tiles below
        # i.e. tile center can be up to +49 px below player y and -11 px above player y -> row offsets [-2, +7]
        self._fp_dr, self._fp_dc = _make_offsets(-2, 7, -4, 4, self.device)
        self._obs_dr, self._obs_dc = _make_offsets(-OBS_HALF, OBS_HALF, -OBS_HALF, OBS_HALF, self.device)
        if self.wide_view:
            w_rs = torch.arange(-32, 33, 2, dtype=torch.long, device=self.device)
            w_cs = torch.arange(-32, 33, 2, dtype=torch.long, device=self.device)
            wgr, wgc = torch.meshgrid(w_rs, w_cs, indexing="ij")
            self._wide_dr = wgr.reshape(-1)
            self._wide_dc = wgc.reshape(-1)
        else:
            self._wide_dr = None
            self._wide_dc = None
        self._batch_idx = torch.arange(self.B, dtype=torch.long, device=self.device)

        # Timestamp-based dynamic tile timers: (B, H, W) float32 on device (zero full-grid decrements!)
        self._water_frozen_until = torch.zeros((self.B, self.H, self.W), dtype=torch.float32, device=self.device)
        self._cloud_poof_until = torch.zeros((self.B, self.H, self.W), dtype=torch.float32, device=self.device)
        self._spring_cd_until = torch.zeros((self.B, self.H, self.W), dtype=torch.float32, device=self.device)
        self._mps_scatter_ok: bool | None = None

        # Player state tensors (B,)
        z_f = lambda: torch.zeros(self.B, dtype=torch.float32, device=self.device)
        z_b = lambda: torch.zeros(self.B, dtype=torch.bool, device=self.device)
        self.x = z_f()
        self.y = z_f()
        self.prev_x = z_f()
        self.prev_y = z_f()
        self.vx = z_f()
        self.vy = z_f()
        self.facing_dir = torch.ones(self.B, dtype=torch.float32, device=self.device)
        self.slide_dir = torch.ones(self.B, dtype=torch.float32, device=self.device)
        self.on_floor = z_b()
        self.on_wall = z_b()
        self.is_frozen = z_b()
        self.can_release_jump = z_b()
        self.freeze_timer_stopped = z_b()
        self.in_fireplace = z_b()
        self.prev_jump_held = z_b()
        self.freeze_timer = torch.full((self.B,), UNFROZEN_TIME, dtype=torch.float32, device=self.device)
        self.coyote_timer = z_f()
        self.jump_buffer_timer = z_f()
        self.completed = z_b()
        self.last_action = torch.zeros(self.B, dtype=torch.long, device=self.device)
        self.physics_frames = torch.zeros(self.B, dtype=torch.long, device=self.device)

        # Per-episode physics jitter multipliers (1.0 when domain rand off)
        self.move_speed = torch.full((self.B,), MOVE_SPEED, dtype=torch.float32, device=self.device)
        self.jump_power = torch.full((self.B,), JUMP_POWER, dtype=torch.float32, device=self.device)
        self.gravity = torch.full((self.B,), GRAVITY, dtype=torch.float32, device=self.device)

        self.reset()

    @property
    def water_frozen(self) -> torch.Tensor:
        return torch.clamp_min(self._water_frozen_until - self.physics_frames[:, None, None].float(), 0.0)

    @property
    def cloud_poof(self) -> torch.Tensor:
        return torch.clamp_min(self._cloud_poof_until - self.physics_frames[:, None, None].float(), 0.0)

    @property
    def spring_cd(self) -> torch.Tensor:
        return torch.clamp_min(self._spring_cd_until - self.physics_frames[:, None, None].float(), 0.0)

    def set_water_frozen(self, env_idx: int, r: int, c: int, frames: float) -> None:
        self._water_frozen_until[env_idx, r, c] = float(self.physics_frames[env_idx].item()) + float(frames)

    def _scatter_max_tile(
        self,
        buf: torch.Tensor,
        b_idx: torch.Tensor,
        rc: torch.Tensor,
        cc_c: torch.Tensor,
        mask: torch.Tensor,
        new_val: torch.Tensor,
    ) -> None:
        """Zero-sync, alias-free max scatter into (B, H, W) timestamp buffer."""
        if buf.device.type == "mps":
            if self._mps_scatter_ok is None:
                try:
                    flat_idx = ((b_idx * self.H + rc) * self.W + cc_c).reshape(-1)
                    vals = torch.where(mask, new_val, torch.zeros_like(new_val)).reshape(-1)
                    buf.reshape(-1).scatter_reduce_(0, flat_idx, vals, reduce="amax", include_self=True)
                    self._mps_scatter_ok = True
                    return
                except Exception:
                    self._mps_scatter_ok = False
            if not self._mps_scatter_ok:
                if mask.any():
                    buf[b_idx[mask], rc[mask], cc_c[mask]] = torch.maximum(
                        buf[b_idx[mask], rc[mask], cc_c[mask]], new_val[mask]
                    )
                return
        flat_idx = ((b_idx * self.H + rc) * self.W + cc_c).reshape(-1)
        vals = torch.where(mask, new_val, torch.zeros_like(new_val)).reshape(-1)
        buf.reshape(-1).scatter_reduce_(0, flat_idx, vals, reduce="amax", include_self=True)

    def _alloc_player_tensors(self, b: int) -> None:
        self._batch_idx = torch.arange(b, dtype=torch.long, device=self.device)
        z_f = lambda: torch.zeros(b, dtype=torch.float32, device=self.device)
        z_b = lambda: torch.zeros(b, dtype=torch.bool, device=self.device)
        self.x = z_f()
        self.y = z_f()
        self.prev_x = z_f()
        self.prev_y = z_f()
        self.vx = z_f()
        self.vy = z_f()
        self.facing_dir = torch.ones(b, dtype=torch.float32, device=self.device)
        self.slide_dir = torch.ones(b, dtype=torch.float32, device=self.device)
        self.on_floor = z_b()
        self.on_wall = z_b()
        self.is_frozen = z_b()
        self.can_release_jump = z_b()
        self.freeze_timer_stopped = z_b()
        self.in_fireplace = z_b()
        self.prev_jump_held = z_b()
        self.freeze_timer = torch.full((b,), UNFROZEN_TIME, dtype=torch.float32, device=self.device)
        self.coyote_timer = z_f()
        self.jump_buffer_timer = z_f()
        self.completed = z_b()
        self.last_action = torch.zeros(b, dtype=torch.long, device=self.device)
        self.physics_frames = torch.zeros(b, dtype=torch.long, device=self.device)
        self.move_speed = torch.full((b,), MOVE_SPEED, dtype=torch.float32, device=self.device)
        self.jump_power = torch.full((b,), JUMP_POWER, dtype=torch.float32, device=self.device)
        self.gravity = torch.full((b,), GRAVITY, dtype=torch.float32, device=self.device)

    def _grow_grid_capacity(self, new_h: int, new_w: int) -> None:
        if new_h <= self.H and new_w <= self.W:
            return
        tgt_h = max(self.H, new_h)
        tgt_w = max(self.W, new_w)
        dev = self.device
        for attr in (
            "solid_mask",
            "water_mask",
            "cloud_mask",
            "spring_mask",
            "fireplace_mask",
            "fireplace_zone_mask",
            "freezer_mask",
            "goal_mask",
        ):
            old = getattr(self.levels, attr)
            fill_val = True if attr == "solid_mask" else False
            grown = torch.full((self.B, tgt_h, tgt_w), fill_val, dtype=old.dtype, device=dev)
            grown[:, : self.H, : self.W] = old
            setattr(self.levels, attr, grown)
        for tattr in ("_water_frozen_until", "_cloud_poof_until", "_spring_cd_until"):
            old_t = getattr(self, tattr)
            grown_t = torch.zeros((self.B, tgt_h, tgt_w), dtype=old_t.dtype, device=dev)
            grown_t[:, : self.H, : self.W] = old_t
            setattr(self, tattr, grown_t)
        self.levels.max_h = tgt_h
        self.levels.max_w = tgt_w
        self.H = tgt_h
        self.W = tgt_w

    def replace_levels(
        self,
        levels: Sequence[LevelSpec] | LevelBatch,
        env_mask: torch.Tensor | None = None,
        return_only_masked: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Replace all levels (resizing if B changes) or specific slots (auto-growing H/W if needed)."""
        new_batch = levels if isinstance(levels, LevelBatch) else LevelBatch(levels, device=self.device)
        if env_mask is None:
            size_changed = new_batch.batch_size != self.B
            self.levels = new_batch
            self.B = new_batch.batch_size
            self.H = new_batch.max_h
            self.W = new_batch.max_w
            self._water_frozen_until = torch.zeros((self.B, self.H, self.W), dtype=torch.float32, device=self.device)
            self._cloud_poof_until = torch.zeros((self.B, self.H, self.W), dtype=torch.float32, device=self.device)
            self._spring_cd_until = torch.zeros((self.B, self.H, self.W), dtype=torch.float32, device=self.device)
            if size_changed:
                self._alloc_player_tensors(self.B)
            return self.reset()
        else:
            ids = torch.nonzero(env_mask, as_tuple=False).reshape(-1)
            assert len(ids) == new_batch.batch_size
            if new_batch.max_h > self.H or new_batch.max_w > self.W:
                self._grow_grid_capacity(new_batch.max_h, new_batch.max_w)
            h, w = new_batch.max_h, new_batch.max_w
            for attr in (
                "solid_mask",
                "water_mask",
                "cloud_mask",
                "spring_mask",
                "fireplace_mask",
                "fireplace_zone_mask",
                "freezer_mask",
                "goal_mask",
            ):
                dst = getattr(self.levels, attr)
                src = getattr(new_batch, attr)
                dst[ids] = True if attr == "solid_mask" else False
                dst[ids, :h, :w] = src
            for attr in ("min_cx", "min_cy", "widths", "heights", "spawn_xy", "goal_rect", "world_bounds", "infinite", "tiers"):
                getattr(self.levels, attr)[ids] = getattr(new_batch, attr)
            for k, idx in enumerate(ids.tolist()):
                self.levels.specs[idx] = new_batch.specs[k]
            return self.reset(env_mask=env_mask, return_only_masked=return_only_masked, _ids=ids)

    def reset(
        self,
        env_mask: torch.Tensor | None = None,
        return_only_masked: bool = False,
        _ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reset all environments (or only slots flagged True in env_mask)."""
        if env_mask is None:
            self._water_frozen_until.zero_()
            self._cloud_poof_until.zero_()
            self._spring_cd_until.zero_()
            sx = self.levels.spawn_xy[:, 0].clone()
            sy = self.levels.spawn_xy[:, 1].clone()
            init_frozen = torch.zeros(self.B, dtype=torch.bool, device=self.device)
            init_ft = torch.full((self.B,), UNFROZEN_TIME, dtype=torch.float32, device=self.device)
            ms = torch.full((self.B,), MOVE_SPEED, dtype=torch.float32, device=self.device)
            jp = torch.full((self.B,), JUMP_POWER, dtype=torch.float32, device=self.device)
            gr = torch.full((self.B,), GRAVITY, dtype=torch.float32, device=self.device)
            dr = self.domain_rand
            if dr.enabled:
                n = self.B
                sx = sx + ((torch.rand(n, generator=self._gen) * 2.0 - 1.0) * dr.spawn_x_jitter).to(self.device)
                if dr.randomize_freeze_phase:
                    u_f = torch.rand(n, generator=self._gen).to(self.device)
                    init_frozen = u_f < dr.frozen_start_prob
                    u_t = torch.rand(n, generator=self._gen).to(self.device)
                    unfr_t = dr.unfrozen_min_s + u_t * (UNFROZEN_TIME - dr.unfrozen_min_s)
                    fr_t = dr.frozen_min_s + u_t * (FROZEN_TIME - dr.frozen_min_s)
                    init_ft = torch.where(init_frozen, fr_t, unfr_t)
                if dr.physics_jitter_pct > 0.0:
                    p = dr.physics_jitter_pct
                    ms = MOVE_SPEED * (1.0 + (torch.rand(n, generator=self._gen) * 2.0 - 1.0) * p).to(self.device)
                    jp = JUMP_POWER * (1.0 + (torch.rand(n, generator=self._gen) * 2.0 - 1.0) * p).to(self.device)
                    gr = GRAVITY * (1.0 + (torch.rand(n, generator=self._gen) * 2.0 - 1.0) * p).to(self.device)

            self.x.copy_(sx)
            self.y.copy_(sy)
            self.prev_x.copy_(sx)
            self.prev_y.copy_(sy)
            self.vx.copy_(torch.where(init_frozen, torch.full_like(self.vx, FREEZE_SLIDE_SPEED), torch.zeros_like(self.vx)))
            self.vy.zero_()
            self.facing_dir.fill_(1.0)
            self.slide_dir.fill_(1.0)
            self.on_floor.zero_()
            self.on_wall.zero_()
            self.is_frozen.copy_(init_frozen)
            self.can_release_jump.zero_()
            self.freeze_timer_stopped.zero_()
            self.in_fireplace.zero_()
            self.prev_jump_held.zero_()
            self.freeze_timer.copy_(init_ft)
            self.coyote_timer.zero_()
            self.jump_buffer_timer.zero_()
            self.completed.zero_()
            self.last_action.zero_()
            self.physics_frames.zero_()
            self.move_speed.copy_(ms)
            self.jump_power.copy_(jp)
            self.gravity.copy_(gr)
            return self.build_obs()

        mask = env_mask.to(device=self.device, dtype=torch.bool)
        ids = _ids if _ids is not None else torch.nonzero(mask, as_tuple=False).reshape(-1)
        k = int(ids.numel())
        if k == 0:
            if return_only_masked:
                return (
                    torch.zeros((0, self.obs_channels, OBS_WINDOW, OBS_WINDOW), dtype=torch.float32, device=self.device),
                    torch.zeros((0, PROP_DIM), dtype=torch.float32, device=self.device),
                )
            return self.build_obs()

        # Clear ONLY reset slots in timestamp tile buffers (never touches active envs!)
        self._water_frozen_until[ids] = 0.0
        self._cloud_poof_until[ids] = 0.0
        self._spring_cd_until[ids] = 0.0

        sx = self.levels.spawn_xy[ids, 0].clone()
        sy = self.levels.spawn_xy[ids, 1].clone()
        init_frozen = torch.zeros(k, dtype=torch.bool, device=self.device)
        init_ft = torch.full((k,), UNFROZEN_TIME, dtype=torch.float32, device=self.device)
        ms = torch.full((k,), MOVE_SPEED, dtype=torch.float32, device=self.device)
        jp = torch.full((k,), JUMP_POWER, dtype=torch.float32, device=self.device)
        gr = torch.full((k,), GRAVITY, dtype=torch.float32, device=self.device)

        dr = self.domain_rand
        if dr.enabled:
            sx = sx + ((torch.rand(k, generator=self._gen) * 2.0 - 1.0) * dr.spawn_x_jitter).to(self.device)
            if dr.randomize_freeze_phase:
                u_f = torch.rand(k, generator=self._gen).to(self.device)
                init_frozen = u_f < dr.frozen_start_prob
                u_t = torch.rand(k, generator=self._gen).to(self.device)
                unfr_t = dr.unfrozen_min_s + u_t * (UNFROZEN_TIME - dr.unfrozen_min_s)
                fr_t = dr.frozen_min_s + u_t * (FROZEN_TIME - dr.frozen_min_s)
                init_ft = torch.where(init_frozen, fr_t, unfr_t)
            if dr.physics_jitter_pct > 0.0:
                p = dr.physics_jitter_pct
                ms = MOVE_SPEED * (1.0 + (torch.rand(k, generator=self._gen) * 2.0 - 1.0) * p).to(self.device)
                jp = JUMP_POWER * (1.0 + (torch.rand(k, generator=self._gen) * 2.0 - 1.0) * p).to(self.device)
                gr = GRAVITY * (1.0 + (torch.rand(k, generator=self._gen) * 2.0 - 1.0) * p).to(self.device)

        self.x[ids] = sx
        self.y[ids] = sy
        self.prev_x[ids] = sx
        self.prev_y[ids] = sy
        self.vx[ids] = torch.where(init_frozen, torch.full((k,), FREEZE_SLIDE_SPEED, dtype=torch.float32, device=self.device), torch.zeros(k, dtype=torch.float32, device=self.device))
        self.vy[ids] = 0.0
        self.facing_dir[ids] = 1.0
        self.slide_dir[ids] = 1.0
        self.on_floor[ids] = False
        self.on_wall[ids] = False
        self.is_frozen[ids] = init_frozen
        self.can_release_jump[ids] = False
        self.freeze_timer_stopped[ids] = False
        self.in_fireplace[ids] = False
        self.prev_jump_held[ids] = False
        self.freeze_timer[ids] = init_ft
        self.coyote_timer[ids] = 0.0
        self.jump_buffer_timer[ids] = 0.0
        self.completed[ids] = False
        self.last_action[ids] = 0
        self.physics_frames[ids] = 0
        self.move_speed[ids] = ms
        self.jump_power[ids] = jp
        self.gravity[ids] = gr

        return self.build_obs(env_ids=ids if return_only_masked else None)

    def _gather_solid_patch(self, rr: torch.Tensor, cc: torch.Tensor) -> torch.Tensor:
        """Gather active solid boolean (B, K) at grid indices (rr, cc)."""
        in_x = (cc >= 0) & (cc < self.levels.widths[:, None])
        in_y_bot = cc >= 0  # unused helper
        _ = in_y_bot
        in_y = (rr >= 0) & (rr < self.levels.heights[:, None])
        valid = in_x & in_y
        # Above top of tower is open sky; outside left/right/bottom is solid only via world_bounds
        oob_sky = rr < 0
        rc = torch.clamp(rr, 0, self.H - 1)
        cc_c = torch.clamp(cc, 0, self.W - 1)
        b_idx = self._batch_idx[:, None].expand_as(rc)

        cur_t = self.physics_frames[:, None].float()
        s_static = self.levels.solid_mask[b_idx, rc, cc_c]
        s_water = self.levels.water_mask[b_idx, rc, cc_c] & (self._water_frozen_until[b_idx, rc, cc_c] > cur_t)
        c_rem = torch.clamp_min(self._cloud_poof_until[b_idx, rc, cc_c] - cur_t, 0.0)
        s_cloud = self.levels.cloud_mask[b_idx, rc, cc_c] & (c_rem <= float(CLOUD_PASSABLE_THRESHOLD))
        solid = (s_static | s_water | s_cloud) & valid & (~oob_sky)
        return solid

    def _move_and_slide(self) -> None:
        """Vectorized horizontal-then-vertical sweep matching Godot CharacterBody2D."""
        dt = FIXED_DT
        hw = PLAYER_HALF_W
        hh = PLAYER_HALF_H
        eps = 0.02
        b_idx = self._batch_idx[:, None]

        # ---- Horizontal sweep ----
        x0 = self.x
        y0 = self.y
        nx = x0 + self.vx * dt

        cgx = torch.floor(nx / TILE_SIZE).long() - self.levels.min_cx
        cgy = torch.floor(y0 / TILE_SIZE).long() - self.levels.min_cy
        rr = cgy[:, None] + self._col_dr[None, :]
        cc = cgx[:, None] + self._col_dc[None, :]

        solid = self._gather_solid_patch(rr, cc)
        tx0 = (cc + self.levels.min_cx[:, None]).float() * TILE_SIZE
        tx1 = tx0 + TILE_SIZE
        ty0 = (rr + self.levels.min_cy[:, None]).float() * TILE_SIZE
        ty1 = ty0 + TILE_SIZE

        # Vertical overlap (shrink slightly so floor/ceiling doesn't trigger wall hit)
        y_ov = (y0[:, None] + hh - eps > ty0) & (y0[:, None] - hh + eps < ty1)
        x_ov = (nx[:, None] + hw > tx0) & (nx[:, None] - hw < tx1)
        hit_h = solid & x_ov & y_ov

        moving_r = self.vx > 0.0
        moving_l = self.vx < 0.0
        hit_r = hit_h & moving_r[:, None] & (x0[:, None] + hw <= tx0 + 3.0)
        hit_l = hit_h & moving_l[:, None] & (x0[:, None] - hw >= tx1 - 3.0)

        # Fallback: if spawned/pushed deep into tile horizontally
        any_r = hit_r.any(dim=1)
        any_l = hit_l.any(dim=1)
        big = 1e9
        min_tx0 = torch.where(hit_r, tx0, torch.full_like(tx0, big)).min(dim=1).values
        max_tx1 = torch.where(hit_l, tx1, torch.full_like(tx1, -big)).max(dim=1).values

        nx = torch.where(any_r, min_tx0 - hw, nx)
        nx = torch.where(any_l, max_tx1 + hw, nx)

        # World bounds left/right walls: always clamp position, only flag on_wall when moving INTO wall
        wb_l = self.levels.world_bounds[:, 0]
        wb_r = self.levels.world_bounds[:, 1]
        hit_wb_l = ((nx - hw) <= wb_l) & moving_l
        hit_wb_r = ((nx + hw) >= wb_r) & moving_r
        nx = torch.clamp(nx, wb_l + hw, wb_r - hw)

        on_wall = any_r | any_l | hit_wb_l | hit_wb_r
        self.vx = torch.where(on_wall, torch.zeros_like(self.vx), self.vx)
        self.x = nx

        # ---- Vertical sweep ----
        ny = y0 + self.vy * dt
        cgx2 = torch.floor(self.x / TILE_SIZE).long() - self.levels.min_cx
        cgy2 = torch.floor(ny / TILE_SIZE).long() - self.levels.min_cy
        rr2 = cgy2[:, None] + self._col_dr[None, :]
        cc2 = cgx2[:, None] + self._col_dc[None, :]

        solid2 = self._gather_solid_patch(rr2, cc2)
        tx0_2 = (cc2 + self.levels.min_cx[:, None]).float() * TILE_SIZE
        tx1_2 = tx0_2 + TILE_SIZE
        ty0_2 = (rr2 + self.levels.min_cy[:, None]).float() * TILE_SIZE
        ty1_2 = ty0_2 + TILE_SIZE

        x_ov2 = (self.x[:, None] + hw - eps > tx0_2) & (self.x[:, None] - hw + eps < tx1_2)
        y_ov2 = (ny[:, None] + hh > ty0_2) & (ny[:, None] - hh < ty1_2)
        hit_v = solid2 & x_ov2 & y_ov2

        moving_d = self.vy >= 0.0
        moving_u = self.vy < 0.0
        # Resting floor probe matching Godot CharacterBody2D safe_margin (0.08 px)
        floor_probe = solid2 & x_ov2 & (ny[:, None] + hh >= ty0_2 - 0.08) & (y0[:, None] + hh <= ty0_2 + 4.5) & moving_d[:, None]
        hit_d = hit_v & moving_d[:, None] & (y0[:, None] + hh <= ty0_2 + 4.5)
        hit_u = hit_v & moving_u[:, None] & (y0[:, None] - hh >= ty1_2 - 4.5)

        any_d = hit_d.any(dim=1)
        any_u = hit_u.any(dim=1)
        min_ty0 = torch.where(hit_d, ty0_2, torch.full_like(ty0_2, big)).min(dim=1).values
        max_ty1 = torch.where(hit_u, ty1_2, torch.full_like(ty1_2, -big)).max(dim=1).values

        ny = torch.where(any_d, min_ty0 - hh, ny)
        ny = torch.where(any_u, max_ty1 + hh, ny)

        self.vy = torch.where(any_d | any_u, torch.zeros_like(self.vy), self.vy)
        self.y = ny
        self.on_floor = any_d | floor_probe.any(dim=1)
        self.on_wall = on_wall

        # Embedded-in-newly-solidified tile ejection (e.g., water freezes or cloud reforms overlapping player)
        cgx_e = torch.floor(self.x / TILE_SIZE).long() - self.levels.min_cx
        cgy_e = torch.floor(self.y / TILE_SIZE).long() - self.levels.min_cy
        rr_e = cgy_e[:, None] + self._col_dr[None, :]
        cc_e = cgx_e[:, None] + self._col_dc[None, :]
        solid_e = self._gather_solid_patch(rr_e, cc_e)
        tx0_e = (cc_e + self.levels.min_cx[:, None]).float() * TILE_SIZE
        tx1_e = tx0_e + TILE_SIZE
        ty0_e = (rr_e + self.levels.min_cy[:, None]).float() * TILE_SIZE
        ty1_e = ty0_e + TILE_SIZE
        emb_ov = (
            solid_e
            & (self.x[:, None] + hw - eps > tx0_e)
            & (self.x[:, None] - hw + eps < tx1_e)
            & (self.y[:, None] + hh - eps > ty0_e)
            & (self.y[:, None] - hh + eps < ty1_e)
        )
        # Minimum-vertical-translation embedded-tile ejection (S1: no ceiling-elevator exploit, zero CPU sync!)
        emb_any = emb_ov.any(dim=1)
        min_ty0_e = torch.where(emb_ov, ty0_e, torch.full_like(ty0_e, big)).min(dim=1).values
        max_ty1_e = torch.where(emb_ov, ty1_e, torch.full_like(ty1_e, -big)).max(dim=1).values
        pen_up = (self.y + hh) - min_ty0_e
        pen_down = max_ty1_e - (self.y - hh)
        push_up = emb_any & (pen_up <= pen_down)
        push_down = emb_any & (pen_down < pen_up)
        self.y = torch.where(push_up, min_ty0_e - hh, self.y)
        self.y = torch.where(push_down, max_ty1_e + hh, self.y)
        self.vy = torch.where(push_up & (self.vy > 0.0), torch.zeros_like(self.vy), self.vy)
        self.vy = torch.where(push_down & (self.vy < 0.0), torch.zeros_like(self.vy), self.vy)
        self.on_floor = self.on_floor | push_up
        _ = b_idx

    def _trigger_freeze(self, mask: torch.Tensor) -> None:
        self.is_frozen = self.is_frozen | mask
        self.slide_dir = torch.where(mask, self.facing_dir, self.slide_dir)
        self.vx = torch.where(mask, self.facing_dir * FREEZE_SLIDE_SPEED, self.vx)
        self.freeze_timer = torch.where(mask, torch.full_like(self.freeze_timer, FROZEN_TIME), self.freeze_timer)
        self.freeze_timer_stopped = torch.where(mask, torch.zeros_like(self.freeze_timer_stopped), self.freeze_timer_stopped)

    def _trigger_thaw(self, mask: torch.Tensor) -> None:
        self.is_frozen = self.is_frozen & (~mask)

    def _handle_special_tiles(self, active: torch.Tensor) -> None:
        """Zero-sync Area2D body_entered / body_exited transitions for all 5 special tiles."""
        next_t = self.physics_frames[:, None].float() + active.float()[:, None]

        cgx = torch.floor(self.x / TILE_SIZE).long() - self.levels.min_cx
        cgy = torch.floor(self.y / TILE_SIZE).long() - self.levels.min_cy
        rr = cgy[:, None] + self._area_dr[None, :]
        cc = cgx[:, None] + self._area_dc[None, :]
        valid = (rr >= 0) & (rr < self.levels.heights[:, None]) & (cc >= 0) & (cc < self.levels.widths[:, None])
        rc = torch.clamp(rr, 0, self.H - 1)
        cc_c = torch.clamp(cc, 0, self.W - 1)
        b_idx = self._batch_idx[:, None].expand_as(rc)

        tcx = (cc + self.levels.min_cx[:, None]).float() * TILE_SIZE + TILE_SIZE * 0.5
        tcy = (rr + self.levels.min_cy[:, None]).float() * TILE_SIZE + TILE_SIZE * 0.5

        # Water block: 20x20 Area2D, re-triggers freeze animation on re-entry while frozen
        w_present = self.levels.water_mask[b_idx, rc, cc_c] & valid & active[:, None]
        w_now = w_present & _overlap_water_or_cloud(self.x[:, None], self.y[:, None], tcx, tcy, WATER_AREA_HALF)
        w_prev = w_present & _overlap_water_or_cloud(self.prev_x[:, None], self.prev_y[:, None], tcx, tcy, WATER_AREA_HALF)
        w_enter = w_now & (~w_prev) & self.is_frozen[:, None]
        self._scatter_max_tile(
            self._water_frozen_until,
            b_idx,
            rc,
            cc_c,
            w_enter,
            (next_t + float(WATER_FREEZE_FRAMES)).expand_as(rc),
        )

        # Cloud block: 20x20 Area2D, poofs on entry while frozen (if anim idle)
        c_present = self.levels.cloud_mask[b_idx, rc, cc_c] & valid & active[:, None]
        c_now = c_present & _overlap_water_or_cloud(self.x[:, None], self.y[:, None], tcx, tcy, CLOUD_AREA_HALF)
        c_prev = c_present & _overlap_water_or_cloud(self.prev_x[:, None], self.prev_y[:, None], tcx, tcy, CLOUD_AREA_HALF)
        c_cur = torch.clamp_min(self._cloud_poof_until[b_idx, rc, cc_c] - next_t, 0.0)
        c_enter = c_now & (~c_prev) & self.is_frozen[:, None] & (c_cur <= 0.0)
        self._scatter_max_tile(
            self._cloud_poof_until,
            b_idx,
            rc,
            cc_c,
            c_enter,
            (next_t + float(CLOUD_ANIM_FRAMES)).expand_as(rc),
        )

        # Spring: 8x8 Area2D, sets vy = -400 and 1.0s cooldown (works frozen or unfrozen)
        sp_present = self.levels.spring_mask[b_idx, rc, cc_c] & valid & active[:, None]
        sp_cd = torch.clamp_min(self._spring_cd_until[b_idx, rc, cc_c] - next_t, 0.0)
        sp_now = sp_present & (sp_cd <= 0.0) & _overlap_water_or_cloud(
            self.x[:, None], self.y[:, None], tcx, tcy, SPRING_AREA_HALF
        )
        sp_any = sp_now.any(dim=1)
        self.vy = torch.where(sp_any, torch.full_like(self.vy, SPRING_POWER), self.vy)
        self.can_release_jump = self.can_release_jump & (~sp_any)
        self._scatter_max_tile(
            self._spring_cd_until,
            b_idx,
            rc,
            cc_c,
            sp_now,
            (next_t + float(SPRING_CD_FRAMES)).expand_as(rc),
        )

        # Freezer block: Circle r=3.75, instant freeze on entry if not frozen
        fz_present = self.levels.freezer_mask[b_idx, rc, cc_c] & valid & active[:, None]
        fz_now = fz_present & _overlap_freezer(self.x[:, None], self.y[:, None], tcx, tcy)
        fz_prev = fz_present & _overlap_freezer(self.prev_x[:, None], self.prev_y[:, None], tcx, tcy)
        fz_hit = (fz_now & (~fz_prev)).any(dim=1) & (~self.is_frozen) & active
        self._trigger_freeze(fz_hit)

        # Fireplace: 48x48 offset (0, -19), enter thaws + stops FreezeTimer; exit restarts 15s
        fp_rr = cgy[:, None] + self._fp_dr[None, :]
        fp_cc = cgx[:, None] + self._fp_dc[None, :]
        fp_valid = (
            (fp_rr >= 0) & (fp_rr < self.levels.heights[:, None]) & (fp_cc >= 0) & (fp_cc < self.levels.widths[:, None])
        )
        fp_rc = torch.clamp(fp_rr, 0, self.H - 1)
        fp_cc_c = torch.clamp(fp_cc, 0, self.W - 1)
        fp_b = self._batch_idx[:, None].expand_as(fp_rc)
        fp_present = self.levels.fireplace_mask[fp_b, fp_rc, fp_cc_c] & fp_valid
        fp_tcx = (fp_cc + self.levels.min_cx[:, None]).float() * TILE_SIZE + TILE_SIZE * 0.5
        fp_tcy = (fp_rr + self.levels.min_cy[:, None]).float() * TILE_SIZE + TILE_SIZE * 0.5
        in_fp_now = (fp_present & _overlap_fireplace(self.x[:, None], self.y[:, None], fp_tcx, fp_tcy)).any(dim=1)

        fp_enter = in_fp_now & (~self.in_fireplace) & active
        fp_exit = (~in_fp_now) & self.in_fireplace & active
        self._trigger_thaw(fp_enter & self.is_frozen)
        self.freeze_timer_stopped = torch.where(
            fp_enter, torch.ones_like(self.freeze_timer_stopped), self.freeze_timer_stopped
        )
        self.freeze_timer_stopped = torch.where(
            fp_exit, torch.zeros_like(self.freeze_timer_stopped), self.freeze_timer_stopped
        )
        self.freeze_timer = torch.where(
            fp_exit, torch.full_like(self.freeze_timer, UNFROZEN_TIME), self.freeze_timer
        )
        self.in_fireplace = torch.where(active, in_fp_now, self.in_fireplace)

    def step_physics_frame(self, actions: torch.Tensor) -> None:
        """Advance exactly 1 physics tick at 60 Hz for all B environments (zero CPU sync!)."""
        a = actions.to(device=self.device, dtype=torch.long)
        active = ~self.completed

        left = (a & BIT_LEFT) != 0
        right = (a & BIT_RIGHT) != 0
        jump_held = (a & BIT_JUMP) != 0
        just_pressed = jump_held & (~self.prev_jump_held)
        just_released = (~jump_held) & self.prev_jump_held
        direction = right.float() - left.float()  # SOCD neutral -> 0.0

        self.prev_x = self.x.clone()
        self.prev_y = self.y.clone()

        # 1. Jump buffer & coyote timers
        self.jump_buffer_timer = torch.where(
            just_pressed,
            torch.full_like(self.jump_buffer_timer, JUMP_BUFFER_TIME),
            torch.clamp_min(self.jump_buffer_timer - FIXED_DT, 0.0),
        )
        self.coyote_timer = torch.where(
            self.on_floor,
            torch.full_like(self.coyote_timer, COYOTE_TIME),
            torch.clamp_min(self.coyote_timer - FIXED_DT, 0.0),
        )

        # 2. Movement branch (matching player.gd exact order & quirks)
        normal_mask = active & (~self.is_frozen)
        frozen_mask = active & self.is_frozen

        # Normal movement
        do_jump = normal_mask & (self.coyote_timer > 0.0) & (self.jump_buffer_timer > 0.0)
        airborne_normal = normal_mask & (self.coyote_timer <= 0.0)
        do_release_cut = airborne_normal & just_released & self.can_release_jump & (self.vy < 0.0)
        do_normal_grav = airborne_normal & (~do_release_cut)

        self.vy = torch.where(do_jump, self.jump_power, self.vy)
        self.can_release_jump = torch.where(do_jump, torch.ones_like(self.can_release_jump), self.can_release_jump)
        self.jump_buffer_timer = torch.where(do_jump, torch.zeros_like(self.jump_buffer_timer), self.jump_buffer_timer)
        self.coyote_timer = torch.where(do_jump, torch.zeros_like(self.coyote_timer), self.coyote_timer)

        self.vy = torch.where(do_release_cut, self.vy * JUMP_RELEASE_FACTOR, self.vy)
        self.can_release_jump = torch.where(
            do_release_cut, torch.zeros_like(self.can_release_jump), self.can_release_jump
        )
        self.vy = torch.where(do_normal_grav, torch.clamp_max(self.vy + FIXED_DT * self.gravity, TERMINAL_VEL), self.vy)

        self.vx = torch.where(normal_mask, direction * self.move_speed, self.vx)
        dir_nz = normal_mask & (direction != 0.0)
        self.facing_dir = torch.where(dir_nz, direction, self.facing_dir)

        # Frozen movement
        bounce = frozen_mask & self.on_wall
        self.slide_dir = torch.where(bounce, -self.slide_dir, self.slide_dir)
        self.vx = torch.where(bounce, self.slide_dir * FREEZE_SLIDE_SPEED, self.vx)
        frozen_grav = frozen_mask & (~self.on_floor)
        self.vy = torch.where(frozen_grav, torch.clamp_max(self.vy + FIXED_DT * self.gravity, TERMINAL_VEL), self.vy)

        # 3. move_and_slide()
        self._move_and_slide()

        # 4. Special tile interactions (body_entered / body_exited)
        self._handle_special_tiles(active)

        # 5. Global FreezeTimer tick (unless stopped inside fireplace) — zero CPU sync!
        ticking = active & (~self.freeze_timer_stopped)
        self.freeze_timer = torch.where(ticking, self.freeze_timer - FIXED_DT, self.freeze_timer)
        timed_out = ticking & (self.freeze_timer <= 0.0)
        to_thaw = timed_out & self.is_frozen
        to_freeze = timed_out & (~self.is_frozen)
        self._trigger_thaw(to_thaw)
        self.freeze_timer = torch.where(
            to_thaw, torch.full_like(self.freeze_timer, UNFROZEN_TIME), self.freeze_timer
        )
        self._trigger_freeze(to_freeze)

        # 6. GameEnd goal AABB check (ignored on infinite towers)
        gr = self.levels.goal_rect
        hit_goal = (
            active
            & (~self.levels.infinite)
            & (self.x + PLAYER_HALF_W >= gr[:, 0])
            & (self.x - PLAYER_HALF_W <= gr[:, 2])
            & (self.y + PLAYER_HALF_H >= gr[:, 1])
            & (self.y - PLAYER_HALF_H <= gr[:, 3])
        )
        self.completed = self.completed | hit_goal

        # 7. WorldBounds bottom safety clamp/respawn (unconditional, zero CPU sync!)
        fell = active & (self.y > self.levels.world_bounds[:, 2])
        self.x = torch.where(fell, self.levels.spawn_xy[:, 0], self.x)
        self.y = torch.where(fell, self.levels.spawn_xy[:, 1], self.y)
        self.vx = torch.where(fell, torch.zeros_like(self.vx), self.vx)
        self.vy = torch.where(fell, torch.zeros_like(self.vy), self.vy)
        self.is_frozen = self.is_frozen & (~fell)
        self.freeze_timer_stopped = self.freeze_timer_stopped & (~fell)
        self.in_fireplace = self.in_fireplace & (~fell)
        self.freeze_timer = torch.where(
            fell, torch.full_like(self.freeze_timer, UNFROZEN_TIME), self.freeze_timer
        )
        self.coyote_timer = torch.where(fell, torch.zeros_like(self.coyote_timer), self.coyote_timer)
        self.jump_buffer_timer = torch.where(
            fell, torch.zeros_like(self.jump_buffer_timer), self.jump_buffer_timer
        )
        self.can_release_jump = self.can_release_jump & (~fell)
        self.on_floor = self.on_floor & (~fell)
        self.on_wall = self.on_wall & (~fell)

        self.prev_jump_held = torch.where(active, jump_held, self.prev_jump_held)
        self.last_action = torch.where(active, a, self.last_action)
        self.physics_frames = torch.where(active, self.physics_frames + 1, self.physics_frames)

    def step(
        self,
        actions: torch.Tensor,
        frame_skip: int = FRAME_SKIP,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Step B environments at 30 Hz (frame_skip=2 substeps of 60 Hz physics).

        Returns (spatial_obs, prop_obs, completed_mask).
        """
        for _ in range(frame_skip):
            self.step_physics_frame(actions)
        sp, pr = self.build_obs()
        return sp, pr, self.completed.clone()

    def build_obs(self, env_ids: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Build pure sight-reading observation: (spatial (K, 9, 33, 33), prop (K, 18)).

        When env_ids is provided, computes ONLY those slots (avoids full-batch work on partial resets).
        Strictly translation-invariant: ZERO global (x, y), ZERO BFS GPS.
        """
        if env_ids is None:
            px, py = self.x, self.y
            vx, vy = self.vx, self.vy
            facing, slide = self.facing_dir, self.slide_dir
            on_fl, on_wl = self.on_floor, self.on_wall
            is_frz, can_rel, in_fp = self.is_frozen, self.can_release_jump, self.in_fireplace
            ft, ft_stop = self.freeze_timer, self.freeze_timer_stopped
            coyote, jbuf = self.coyote_timer, self.jump_buffer_timer
            last_a = self.last_action
            cur_t = self.physics_frames[:, None].float()
            min_cx, min_cy = self.levels.min_cx, self.levels.min_cy
            widths, heights = self.levels.widths, self.levels.heights
            wb = self.levels.world_bounds
            gr = self.levels.goal_rect
            inf = self.levels.infinite
            b_sel = self._batch_idx
            out_b = self.B
        else:
            ids = env_ids.to(device=self.device, dtype=torch.long).reshape(-1)
            out_b = int(ids.numel())
            if out_b == 0:
                return (
                    torch.zeros((0, self.obs_channels, OBS_WINDOW, OBS_WINDOW), dtype=torch.float32, device=self.device),
                    torch.zeros((0, PROP_DIM), dtype=torch.float32, device=self.device),
                )
            px, py = self.x[ids], self.y[ids]
            vx, vy = self.vx[ids], self.vy[ids]
            facing, slide = self.facing_dir[ids], self.slide_dir[ids]
            on_fl, on_wl = self.on_floor[ids], self.on_wall[ids]
            is_frz, can_rel, in_fp = self.is_frozen[ids], self.can_release_jump[ids], self.in_fireplace[ids]
            ft, ft_stop = self.freeze_timer[ids], self.freeze_timer_stopped[ids]
            coyote, jbuf = self.coyote_timer[ids], self.jump_buffer_timer[ids]
            last_a = self.last_action[ids]
            cur_t = self.physics_frames[ids][:, None].float()
            min_cx, min_cy = self.levels.min_cx[ids], self.levels.min_cy[ids]
            widths, heights = self.levels.widths[ids], self.levels.heights[ids]
            wb = self.levels.world_bounds[ids]
            gr = self.levels.goal_rect[ids]
            inf = self.levels.infinite[ids]
            b_sel = ids

        cgx = torch.floor(px / TILE_SIZE).long() - min_cx
        cgy = torch.floor(py / TILE_SIZE).long() - min_cy
        rr = cgy[:, None] + self._obs_dr[None, :]  # (K, 1089)
        cc = cgx[:, None] + self._obs_dc[None, :]  # (K, 1089)

        wx = (cc + min_cx[:, None]).float() * TILE_SIZE + TILE_SIZE * 0.5
        wy = (rr + min_cy[:, None]).float() * TILE_SIZE + TILE_SIZE * 0.5
        oob_wall = (wx <= wb[:, 0:1]) | (wx >= wb[:, 1:2]) | (wy >= wb[:, 2:3])
        valid = (rr >= 0) & (rr < heights[:, None]) & (cc >= 0) & (cc < widths[:, None])
        rc = torch.clamp(rr, 0, self.H - 1)
        cc_c = torch.clamp(cc, 0, self.W - 1)
        b_idx = b_sel[:, None].expand_as(rc)

        solid = (self.levels.solid_mask[b_idx, rc, cc_c] & valid) | oob_wall
        water = self.levels.water_mask[b_idx, rc, cc_c] & valid
        w_rem = torch.clamp_min(self._water_frozen_until[b_idx, rc, cc_c] - cur_t, 0.0)
        w_timer = torch.where(
            water,
            torch.clamp(w_rem / float(WATER_FREEZE_FRAMES), 0.0, 1.0),
            torch.zeros_like(wx),
        )
        cloud = self.levels.cloud_mask[b_idx, rc, cc_c] & valid
        c_poof = torch.clamp_min(self._cloud_poof_until[b_idx, rc, cc_c] - cur_t, 0.0)
        c_pass_len = float(CLOUD_ANIM_FRAMES - CLOUD_PASSABLE_THRESHOLD)  # 90
        c_ramp = torch.clamp((float(CLOUD_ANIM_FRAMES) - c_poof) / c_pass_len, 0.0, 1.0)
        c_state = torch.where(cloud, torch.where(c_poof > float(CLOUD_PASSABLE_THRESHOLD), c_ramp, torch.ones_like(wx)), torch.zeros_like(wx))

        spring = self.levels.spring_mask[b_idx, rc, cc_c] & valid
        sp_cd = torch.clamp_min(self._spring_cd_until[b_idx, rc, cc_c] - cur_t, 0.0)
        sp_ready = torch.where(
            spring,
            torch.clamp(1.0 - sp_cd / float(SPRING_CD_FRAMES), 0.0, 1.0),
            torch.zeros_like(wx),
        )

        fp_zone = self.levels.fireplace_zone_mask[b_idx, rc, cc_c] & valid
        freezer = self.levels.freezer_mask[b_idx, rc, cc_c] & valid
        goal = self.levels.goal_mask[b_idx, rc, cc_c] & valid & (~inf[:, None])

        channels_list = [
            solid.float(),
            water.float(),
            w_timer,
            cloud.float(),
            c_state,
            sp_ready,
            fp_zone.float(),
            freezer.float(),
            goal.float(),
        ]
        if self.wide_view and self._wide_dr is not None and self._wide_dc is not None:
            # 2x-downsampled 65x65 solid-only view (max-pool over 2x2 tile blocks so 1-tile ledges stay visible)
            w_any = torch.zeros((out_b, self._wide_dr.shape[0]), dtype=torch.bool, device=self.device)
            for d_r, d_c in ((0, 0), (0, 1), (1, 0), (1, 1)):
                wrr = cgy[:, None] + self._wide_dr[None, :] + d_r
                wcc = cgx[:, None] + self._wide_dc[None, :] + d_c
                wwx = (wcc + min_cx[:, None]).float() * TILE_SIZE + TILE_SIZE * 0.5
                wwy = (wrr + min_cy[:, None]).float() * TILE_SIZE + TILE_SIZE * 0.5
                woob = (wwx <= wb[:, 0:1]) | (wwx >= wb[:, 1:2]) | (wwy >= wb[:, 2:3])
                wval = (wrr >= 0) & (wrr < heights[:, None]) & (wcc >= 0) & (wcc < widths[:, None])
                wrc = torch.clamp(wrr, 0, self.H - 1)
                wccc = torch.clamp(wcc, 0, self.W - 1)
                wb_idx = b_sel[:, None].expand_as(wrc)
                w_any = w_any | (self.levels.solid_mask[wb_idx, wrc, wccc] & wval) | woob
            channels_list.append(w_any.float())

        spatial = torch.stack(channels_list, dim=1).reshape(out_b, self.obs_channels, OBS_WINDOW, OBS_WINDOW)

        frac_x = (px - torch.floor(px / TILE_SIZE) * TILE_SIZE) / TILE_SIZE
        frac_y = (py - torch.floor(py / TILE_SIZE) * TILE_SIZE) / TILE_SIZE
        ft_denom = torch.where(is_frz, torch.full_like(ft, FROZEN_TIME), torch.full_like(ft, UNFROZEN_TIME))
        ft_norm = torch.where(ft_stop, torch.ones_like(ft), torch.clamp(ft / ft_denom, 0.0, 1.0))

        gcx = 0.5 * (gr[:, 0] + gr[:, 2])
        gcy = 0.5 * (gr[:, 1] + gr[:, 3])
        dx_g = gcx - px
        dy_g = gcy - py
        dist_g = torch.sqrt(dx_g * dx_g + dy_g * dy_g + 1e-8)
        g_dir_x = torch.where(inf, torch.zeros_like(dx_g), dx_g / dist_g)
        g_dir_y = torch.where(inf, -torch.ones_like(dy_g), dy_g / dist_g)

        prev_l = ((last_a & BIT_LEFT) != 0).float()
        prev_r = ((last_a & BIT_RIGHT) != 0).float()
        prev_move_dir = prev_r - prev_l
        prev_jump = ((last_a & BIT_JUMP) != 0).float()

        prop = torch.stack(
            [
                frac_x,
                frac_y,
                vx / 200.0,
                vy / 500.0,
                facing,
                slide,
                on_fl.float(),
                on_wl.float(),
                is_frz.float(),
                can_rel.float(),
                in_fp.float(),
                ft_norm,
                torch.clamp(coyote / COYOTE_TIME, 0.0, 1.0),
                torch.clamp(jbuf / JUMP_BUFFER_TIME, 0.0, 1.0),
                g_dir_x,
                g_dir_y,
                prev_move_dir,
                prev_jump,
            ],
            dim=1,
        )
        assert prop.shape == (out_b, PROP_DIM)
        return spatial, prop
