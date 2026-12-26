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

        self._gen = torch.Generator(device="cpu")
        self._gen.manual_seed(seed)

        # Precompute offset templates
        self._col_dr, self._col_dc = _make_offsets(-2, 2, -1, 1, self.device)
        self._area_dr, self._area_dc = _make_offsets(-2, 2, -2, 2, self.device)
        # Fireplace 48x48 offset -19 spans vertically [-43, +5] from tile center -> player checks tiles below
        # i.e. tile center can be up to +49 px below player y and -11 px above player y -> row offsets [-2, +7]
        self._fp_dr, self._fp_dc = _make_offsets(-2, 7, -4, 4, self.device)
        self._obs_dr, self._obs_dc = _make_offsets(-OBS_HALF, OBS_HALF, -OBS_HALF, OBS_HALF, self.device)
        self._batch_idx = torch.arange(self.B, dtype=torch.long, device=self.device)

        # Dynamic tile timers: (B, H, W) float32 on device (MPS-safe)
        self.water_frozen = torch.zeros((self.B, self.H, self.W), dtype=torch.float32, device=self.device)
        self.cloud_poof = torch.zeros((self.B, self.H, self.W), dtype=torch.float32, device=self.device)
        self.spring_cd = torch.zeros((self.B, self.H, self.W), dtype=torch.float32, device=self.device)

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
        for tattr in ("water_frozen", "cloud_poof", "spring_cd"):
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Replace all levels (resizing if B changes) or specific slots (auto-growing H/W if needed)."""
        new_batch = levels if isinstance(levels, LevelBatch) else LevelBatch(levels, device=self.device)
        if env_mask is None:
            size_changed = new_batch.batch_size != self.B
            self.levels = new_batch
            self.B = new_batch.batch_size
            self.H = new_batch.max_h
            self.W = new_batch.max_w
            self.water_frozen = torch.zeros((self.B, self.H, self.W), dtype=torch.float32, device=self.device)
            self.cloud_poof = torch.zeros((self.B, self.H, self.W), dtype=torch.float32, device=self.device)
            self.spring_cd = torch.zeros((self.B, self.H, self.W), dtype=torch.float32, device=self.device)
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
            return self.reset(env_mask=env_mask)

    def reset(self, env_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Reset all environments (or those flagged True in env_mask)."""
        if env_mask is None:
            mask = torch.ones(self.B, dtype=torch.bool, device=self.device)
        else:
            mask = env_mask.to(device=self.device, dtype=torch.bool)
        if not mask.any():
            return self.build_obs()

        m_f = mask.float()
        # Clear mutable tile timers for reset envs
        mask_3d = mask[:, None, None]
        self.water_frozen.masked_fill_(mask_3d, 0.0)
        self.cloud_poof.masked_fill_(mask_3d, 0.0)
        self.spring_cd.masked_fill_(mask_3d, 0.0)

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
            jitter_x = (torch.rand(n, generator=self._gen) * 2.0 - 1.0) * dr.spawn_x_jitter
            sx = sx + jitter_x.to(self.device)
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

        self.x = torch.where(mask, sx, self.x)
        self.y = torch.where(mask, sy, self.y)
        self.prev_x = torch.where(mask, sx, self.prev_x)
        self.prev_y = torch.where(mask, sy, self.prev_y)
        self.vx = torch.where(mask, torch.where(init_frozen, torch.full_like(self.vx, FREEZE_SLIDE_SPEED), torch.zeros_like(self.vx)), self.vx)
        self.vy = torch.where(mask, torch.zeros_like(self.vy), self.vy)
        self.facing_dir = torch.where(mask, torch.ones_like(self.facing_dir), self.facing_dir)
        self.slide_dir = torch.where(mask, torch.ones_like(self.slide_dir), self.slide_dir)
        self.on_floor = torch.where(mask, torch.zeros_like(self.on_floor), self.on_floor)
        self.on_wall = torch.where(mask, torch.zeros_like(self.on_wall), self.on_wall)
        self.is_frozen = torch.where(mask, init_frozen, self.is_frozen)
        self.can_release_jump = torch.where(mask, torch.zeros_like(self.can_release_jump), self.can_release_jump)
        self.freeze_timer_stopped = torch.where(mask, torch.zeros_like(self.freeze_timer_stopped), self.freeze_timer_stopped)
        self.in_fireplace = torch.where(mask, torch.zeros_like(self.in_fireplace), self.in_fireplace)
        self.prev_jump_held = torch.where(mask, torch.zeros_like(self.prev_jump_held), self.prev_jump_held)
        self.freeze_timer = torch.where(mask, init_ft, self.freeze_timer)
        self.coyote_timer = torch.where(mask, torch.zeros_like(self.coyote_timer), self.coyote_timer)
        self.jump_buffer_timer = torch.where(mask, torch.zeros_like(self.jump_buffer_timer), self.jump_buffer_timer)
        self.completed = torch.where(mask, torch.zeros_like(self.completed), self.completed)
        self.last_action = torch.where(mask, torch.zeros_like(self.last_action), self.last_action)
        self.physics_frames = torch.where(mask, torch.zeros_like(self.physics_frames), self.physics_frames)
        self.move_speed = torch.where(mask, ms, self.move_speed)
        self.jump_power = torch.where(mask, jp, self.jump_power)
        self.gravity = torch.where(mask, gr, self.gravity)
        _ = m_f

        return self.build_obs()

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

        s_static = self.levels.solid_mask[b_idx, rc, cc_c]
        s_water = self.levels.water_mask[b_idx, rc, cc_c] & (self.water_frozen[b_idx, rc, cc_c] > 0.0)
        s_cloud = self.levels.cloud_mask[b_idx, rc, cc_c] & (
            self.cloud_poof[b_idx, rc, cc_c] <= float(CLOUD_PASSABLE_THRESHOLD)
        )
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
        if emb_ov.any():
            emb_any = emb_ov.any(dim=1)
            eject_y = torch.where(emb_ov, ty0_e, torch.full_like(ty0_e, big)).min(dim=1).values - hh
            self.y = torch.where(emb_any, eject_y, self.y)
            self.vy = torch.where(emb_any & (self.vy > 0.0), torch.zeros_like(self.vy), self.vy)
            self.on_floor = self.on_floor | emb_any
        _ = b_idx

    def _trigger_freeze(self, mask: torch.Tensor) -> None:
        if not mask.any():
            return
        self.is_frozen = torch.where(mask, torch.ones_like(self.is_frozen), self.is_frozen)
        self.slide_dir = torch.where(mask, self.facing_dir, self.slide_dir)
        self.vx = torch.where(mask, self.facing_dir * FREEZE_SLIDE_SPEED, self.vx)
        self.freeze_timer = torch.where(mask, torch.full_like(self.freeze_timer, FROZEN_TIME), self.freeze_timer)
        self.freeze_timer_stopped = torch.where(mask, torch.zeros_like(self.freeze_timer_stopped), self.freeze_timer_stopped)

    def _trigger_thaw(self, mask: torch.Tensor) -> None:
        if not mask.any():
            return
        self.is_frozen = torch.where(mask, torch.zeros_like(self.is_frozen), self.is_frozen)

    def _handle_special_tiles(self) -> None:
        """Exact Area2D body_entered / body_exited transitions for all 5 special tiles."""
        # Decrement active mutable tile timers first (1 physics frame)
        self.water_frozen = torch.clamp_min(self.water_frozen - 1.0, 0.0)
        self.cloud_poof = torch.clamp_min(self.cloud_poof - 1.0, 0.0)
        self.spring_cd = torch.clamp_min(self.spring_cd - 1.0, 0.0)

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
        w_present = self.levels.water_mask[b_idx, rc, cc_c] & valid
        w_now = w_present & _overlap_water_or_cloud(self.x[:, None], self.y[:, None], tcx, tcy, WATER_AREA_HALF)
        w_prev = w_present & _overlap_water_or_cloud(self.prev_x[:, None], self.prev_y[:, None], tcx, tcy, WATER_AREA_HALF)
        w_enter = w_now & (~w_prev) & self.is_frozen[:, None]
        if w_enter.any():
            self.water_frozen[b_idx[w_enter], rc[w_enter], cc_c[w_enter]] = float(WATER_FREEZE_FRAMES)

        # Cloud block: 20x20 Area2D, poofs on entry while frozen (if anim idle)
        c_present = self.levels.cloud_mask[b_idx, rc, cc_c] & valid
        c_now = c_present & _overlap_water_or_cloud(self.x[:, None], self.y[:, None], tcx, tcy, CLOUD_AREA_HALF)
        c_prev = c_present & _overlap_water_or_cloud(self.prev_x[:, None], self.prev_y[:, None], tcx, tcy, CLOUD_AREA_HALF)
        c_cur = self.cloud_poof[b_idx, rc, cc_c]
        c_enter = c_now & (~c_prev) & self.is_frozen[:, None] & (c_cur <= 0.0)
        if c_enter.any():
            self.cloud_poof[b_idx[c_enter], rc[c_enter], cc_c[c_enter]] = float(CLOUD_ANIM_FRAMES)

        # Spring: 8x8 Area2D, sets vy = -400 and 1.0s cooldown (works frozen or unfrozen)
        sp_present = self.levels.spring_mask[b_idx, rc, cc_c] & valid
        sp_cd = self.spring_cd[b_idx, rc, cc_c]
        sp_now = sp_present & (sp_cd <= 0.0) & _overlap_water_or_cloud(
            self.x[:, None], self.y[:, None], tcx, tcy, SPRING_AREA_HALF
        )
        sp_any = sp_now.any(dim=1)
        if sp_any.any():
            self.vy = torch.where(sp_any, torch.full_like(self.vy, SPRING_POWER), self.vy)
            self.can_release_jump = torch.where(sp_any, torch.zeros_like(self.can_release_jump), self.can_release_jump)
            self.spring_cd[b_idx[sp_now], rc[sp_now], cc_c[sp_now]] = float(SPRING_CD_FRAMES)

        # Freezer block: Circle r=3.75, instant freeze on entry if not frozen
        fz_present = self.levels.freezer_mask[b_idx, rc, cc_c] & valid
        fz_now = fz_present & _overlap_freezer(self.x[:, None], self.y[:, None], tcx, tcy)
        fz_prev = fz_present & _overlap_freezer(self.prev_x[:, None], self.prev_y[:, None], tcx, tcy)
        fz_hit = (fz_now & (~fz_prev)).any(dim=1) & (~self.is_frozen)
        if fz_hit.any():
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

        fp_enter = in_fp_now & (~self.in_fireplace)
        fp_exit = (~in_fp_now) & self.in_fireplace
        if fp_enter.any():
            self._trigger_thaw(fp_enter & self.is_frozen)
            self.freeze_timer_stopped = torch.where(
                fp_enter, torch.ones_like(self.freeze_timer_stopped), self.freeze_timer_stopped
            )
        if fp_exit.any():
            self.freeze_timer_stopped = torch.where(
                fp_exit, torch.zeros_like(self.freeze_timer_stopped), self.freeze_timer_stopped
            )
            self.freeze_timer = torch.where(
                fp_exit, torch.full_like(self.freeze_timer, UNFROZEN_TIME), self.freeze_timer
            )
        self.in_fireplace = in_fp_now

    def step_physics_frame(self, actions: torch.Tensor) -> None:
        """Advance exactly 1 physics tick at 60 Hz for all B environments."""
        a = actions.to(device=self.device, dtype=torch.long)
        active = ~self.completed
        if not active.any():
            return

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
        self._handle_special_tiles()

        # 5. Global FreezeTimer tick (unless stopped inside fireplace)
        ticking = active & (~self.freeze_timer_stopped)
        self.freeze_timer = torch.where(ticking, self.freeze_timer - FIXED_DT, self.freeze_timer)
        timed_out = ticking & (self.freeze_timer <= 0.0)
        if timed_out.any():
            to_thaw = timed_out & self.is_frozen
            to_freeze = timed_out & (~self.is_frozen)
            if to_thaw.any():
                self._trigger_thaw(to_thaw)
                self.freeze_timer = torch.where(
                    to_thaw, torch.full_like(self.freeze_timer, UNFROZEN_TIME), self.freeze_timer
                )
            if to_freeze.any():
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

        # 7. WorldBounds bottom safety clamp/respawn (clear stale player timers/freeze state)
        fell = active & (self.y > self.levels.world_bounds[:, 2])
        if fell.any():
            self.x = torch.where(fell, self.levels.spawn_xy[:, 0], self.x)
            self.y = torch.where(fell, self.levels.spawn_xy[:, 1], self.y)
            self.vx = torch.where(fell, torch.zeros_like(self.vx), self.vx)
            self.vy = torch.where(fell, torch.zeros_like(self.vy), self.vy)
            self.is_frozen = torch.where(fell, torch.zeros_like(self.is_frozen), self.is_frozen)
            self.freeze_timer_stopped = torch.where(
                fell, torch.zeros_like(self.freeze_timer_stopped), self.freeze_timer_stopped
            )
            self.in_fireplace = torch.where(fell, torch.zeros_like(self.in_fireplace), self.in_fireplace)
            self.freeze_timer = torch.where(
                fell, torch.full_like(self.freeze_timer, UNFROZEN_TIME), self.freeze_timer
            )
            self.coyote_timer = torch.where(fell, torch.zeros_like(self.coyote_timer), self.coyote_timer)
            self.jump_buffer_timer = torch.where(
                fell, torch.zeros_like(self.jump_buffer_timer), self.jump_buffer_timer
            )
            self.can_release_jump = torch.where(fell, torch.zeros_like(self.can_release_jump), self.can_release_jump)
            self.on_floor = torch.where(fell, torch.zeros_like(self.on_floor), self.on_floor)
            self.on_wall = torch.where(fell, torch.zeros_like(self.on_wall), self.on_wall)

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

    def build_obs(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Build pure sight-reading observation: (spatial (B, 9, 33, 33), prop (B, 18)).

        Strictly translation-invariant: ZERO global (x, y), ZERO BFS GPS.
        """
        cgx = torch.floor(self.x / TILE_SIZE).long() - self.levels.min_cx
        cgy = torch.floor(self.y / TILE_SIZE).long() - self.levels.min_cy
        rr = cgy[:, None] + self._obs_dr[None, :]  # (B, 1089)
        cc = cgx[:, None] + self._obs_dc[None, :]  # (B, 1089)

        # World-wall bounds mask in world pixels for OOB solid fill
        wx = (cc + self.levels.min_cx[:, None]).float() * TILE_SIZE + TILE_SIZE * 0.5
        wy = (rr + self.levels.min_cy[:, None]).float() * TILE_SIZE + TILE_SIZE * 0.5
        oob_wall = (
            (wx <= self.levels.world_bounds[:, 0:1])
            | (wx >= self.levels.world_bounds[:, 1:2])
            | (wy >= self.levels.world_bounds[:, 2:3])
        )
        valid = (rr >= 0) & (rr < self.levels.heights[:, None]) & (cc >= 0) & (cc < self.levels.widths[:, None])
        rc = torch.clamp(rr, 0, self.H - 1)
        cc_c = torch.clamp(cc, 0, self.W - 1)
        b_idx = self._batch_idx[:, None].expand_as(rc)

        # Gather all channels
        solid = (self.levels.solid_mask[b_idx, rc, cc_c] & valid) | oob_wall
        water = self.levels.water_mask[b_idx, rc, cc_c] & valid
        w_timer = torch.where(
            water,
            torch.clamp(self.water_frozen[b_idx, rc, cc_c] / float(WATER_FREEZE_FRAMES), 0.0, 1.0),
            torch.zeros_like(wx),
        )
        cloud = self.levels.cloud_mask[b_idx, rc, cc_c] & valid
        c_poof = self.cloud_poof[b_idx, rc, cc_c]
        # 1.0 when solid; while passable (poof > 30), ramps 0.0 -> 1.0 as reform approaches
        c_pass_len = float(CLOUD_ANIM_FRAMES - CLOUD_PASSABLE_THRESHOLD)  # 90
        c_ramp = torch.clamp((float(CLOUD_ANIM_FRAMES) - c_poof) / c_pass_len, 0.0, 1.0)
        c_state = torch.where(cloud, torch.where(c_poof > float(CLOUD_PASSABLE_THRESHOLD), c_ramp, torch.ones_like(wx)), torch.zeros_like(wx))

        spring = self.levels.spring_mask[b_idx, rc, cc_c] & valid
        sp_cd = self.spring_cd[b_idx, rc, cc_c]
        sp_ready = torch.where(
            spring,
            torch.clamp(1.0 - sp_cd / float(SPRING_CD_FRAMES), 0.0, 1.0),
            torch.zeros_like(wx),
        )

        fp_zone = self.levels.fireplace_zone_mask[b_idx, rc, cc_c] & valid
        freezer = self.levels.freezer_mask[b_idx, rc, cc_c] & valid
        goal = self.levels.goal_mask[b_idx, rc, cc_c] & valid & (~self.levels.infinite[:, None])

        spatial = torch.stack(
            [
                solid.float(),
                water.float(),
                w_timer,
                cloud.float(),
                c_state,
                sp_ready,
                fp_zone.float(),
                freezer.float(),
                goal.float(),
            ],
            dim=1,
        ).reshape(self.B, OBS_CHANNELS, OBS_WINDOW, OBS_WINDOW)

        # Proprioception (18 floats)
        frac_x = (self.x - torch.floor(self.x / TILE_SIZE) * TILE_SIZE) / TILE_SIZE
        frac_y = (self.y - torch.floor(self.y / TILE_SIZE) * TILE_SIZE) / TILE_SIZE
        ft_denom = torch.where(self.is_frozen, torch.full_like(self.freeze_timer, FROZEN_TIME), torch.full_like(self.freeze_timer, UNFROZEN_TIME))
        ft_norm = torch.where(
            self.freeze_timer_stopped,
            torch.ones_like(self.freeze_timer),
            torch.clamp(self.freeze_timer / ft_denom, 0.0, 1.0),
        )

        # Coarse goal direction unit vector (or (0, -1) "climb up" in infinite mode)
        gr = self.levels.goal_rect
        gcx = 0.5 * (gr[:, 0] + gr[:, 2])
        gcy = 0.5 * (gr[:, 1] + gr[:, 3])
        dx_g = gcx - self.x
        dy_g = gcy - self.y
        dist_g = torch.sqrt(dx_g * dx_g + dy_g * dy_g + 1e-8)
        g_dir_x = torch.where(self.levels.infinite, torch.zeros_like(dx_g), dx_g / dist_g)
        g_dir_y = torch.where(self.levels.infinite, -torch.ones_like(dy_g), dy_g / dist_g)

        prev_l = ((self.last_action & BIT_LEFT) != 0).float()
        prev_r = ((self.last_action & BIT_RIGHT) != 0).float()
        prev_move_dir = prev_r - prev_l
        prev_jump = ((self.last_action & BIT_JUMP) != 0).float()

        prop = torch.stack(
            [
                frac_x,
                frac_y,
                self.vx / 200.0,
                self.vy / 500.0,
                self.facing_dir,
                self.slide_dir,
                self.on_floor.float(),
                self.on_wall.float(),
                self.is_frozen.float(),
                self.can_release_jump.float(),
                self.in_fireplace.float(),
                ft_norm,
                torch.clamp(self.coyote_timer / COYOTE_TIME, 0.0, 1.0),
                torch.clamp(self.jump_buffer_timer / JUMP_BUFFER_TIME, 0.0, 1.0),
                g_dir_x,
                g_dir_y,
                prev_move_dir,
                prev_jump,
            ],
            dim=1,
        )
        assert prop.shape == (self.B, PROP_DIM)
        return spatial, prop
