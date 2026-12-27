"""Compact IMPALA-style residual CNN + 256-dim GRU actor-critic for ALTTCO zero-shot."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..sim.constants import NUM_ACTIONS, OBS_CHANNELS, OBS_WINDOW, PROP_DIM


class _ResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(x)
        out = self.conv1(out)
        out = F.relu(out)
        out = self.conv2(out)
        return out + x


class _ConvSequence(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride2_stem: bool = False) -> None:
        super().__init__()
        if stride2_stem:
            self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1)
            self.pool: nn.Module = nn.Identity()
        else:
            self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
            self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.res1 = _ResBlock(out_ch)
        self.res2 = _ResBlock(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.pool(x)
        x = self.res1(x)
        x = self.res2(x)
        return x


class IMPALAGRUActorCritic(nn.Module):
    """Pure sight-reading policy: (C, 33, 33) spatial + (18,) prop -> GRU -> actor/critic (+ optional aux heads)."""

    def __init__(
        self,
        in_channels: int = OBS_CHANNELS,
        prop_dim: int = PROP_DIM,
        num_actions: int = NUM_ACTIONS,
        gru_hidden: int = 256,
        cnn_widths: tuple[int, int, int] = (32, 64, 64),
        stride2_stem: bool = False,
        enable_aux_heads: bool = False,
        aux_dist_bins: int = 16,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.prop_dim = prop_dim
        self.num_actions = num_actions
        self.gru_hidden = gru_hidden
        self.cnn_widths = cnn_widths
        self.stride2_stem = bool(stride2_stem)
        self.enable_aux_heads = bool(enable_aux_heads)
        self.aux_dist_bins = int(aux_dist_bins)

        c1, c2, c3 = cnn_widths
        self.cnn = nn.Sequential(
            _ConvSequence(in_channels, c1, stride2_stem=self.stride2_stem),  # 33 -> 17
            _ConvSequence(c1, c2),                                           # 17 -> 9
            _ConvSequence(c2, c3),                                           # 9 -> 5
            nn.ReLU(),
        )
        # Dynamically infer flattened CNN feature size for robustness
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, OBS_WINDOW, OBS_WINDOW)
            flat_dim = self.cnn(dummy).reshape(1, -1).shape[1]

        self.cnn_proj = nn.Sequential(
            nn.Linear(flat_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
        )
        self.prop_mlp = nn.Sequential(
            nn.Linear(prop_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(256 + 64, gru_hidden),
            nn.ReLU(),
        )
        self.gru = nn.GRU(input_size=gru_hidden, hidden_size=gru_hidden, batch_first=False)
        self.actor = nn.Linear(gru_hidden, num_actions)
        self.critic = nn.Linear(gru_hidden, 1)
        if self.enable_aux_heads:
            self.aux_dynamics: nn.Linear | None = nn.Linear(gru_hidden, 3)  # (dx_tiles, dy_tiles, next_on_floor_logit)
            self.aux_freeze: nn.Linear | None = nn.Linear(gru_hidden, 1)    # on_floor / freeze-landing logit
            self.aux_rtg_dist: nn.Linear | None = nn.Linear(gru_hidden, self.aux_dist_bins)
        else:
            self.aux_dynamics = None
            self.aux_freeze = None
            self.aux_rtg_dist = None
        self._channels_last = False

        self._init_weights()

    def compile_resblocks(self, mode: str = "default") -> bool:
        """Attempt torch.compile fusion on CNN ResBlocks (eager fallback if unavailable)."""
        if not hasattr(torch, "compile"):
            return False
        try:
            self.cnn = torch.compile(self.cnn, mode=mode, dynamic=True)  # type: ignore[assignment]
            return True
        except Exception:
            return False

    def enable_channels_last(self, enabled: bool = True) -> None:
        self._channels_last = bool(enabled)
        fmt = torch.channels_last if self._channels_last else torch.contiguous_format
        self.cnn.to(memory_format=fmt)  # type: ignore[call-overload]

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(m.weight, gain=2**0.5)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.zeros_(self.actor.bias)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
        nn.init.zeros_(self.critic.bias)

    def initial_hidden(self, batch_size: int, device: torch.device | str = "cpu") -> torch.Tensor:
        return torch.zeros(1, batch_size, self.gru_hidden, dtype=torch.float32, device=device)

    def encode_obs_eager(self, spatial: torch.Tensor, prop: torch.Tensor) -> torch.Tensor:
        conv_dtype = self.cnn[0].conv.weight.dtype
        if not torch.is_autocast_enabled() and spatial.dtype != conv_dtype:
            spatial = spatial.to(conv_dtype)
        if self._channels_last and spatial.ndim == 4:
            spatial = spatial.to(memory_format=torch.channels_last)
        z_sp = self.cnn(spatial).reshape(spatial.shape[0], -1)
        z_sp = self.cnn_proj(z_sp)
        z_pr = self.prop_mlp(prop)
        return self.fusion(torch.cat([z_sp, z_pr], dim=-1))

    def encode_obs(self, spatial: torch.Tensor, prop: torch.Tensor) -> torch.Tensor:
        return self.encode_obs_eager(spatial, prop)

    def forward_step(
        self,
        spatial: torch.Tensor,
        prop: torch.Tensor,
        h: torch.Tensor,
        done_prev: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step forward pass for rollout collection or live eval.

        Args:
            spatial: (B, 9, 33, 33)
            prop: (B, 18)
            h: (1, B, H)
            done_prev: optional (B,) bool/float mask where 1 resets hidden state before step
        """
        if done_prev is not None:
            keep = (1.0 - done_prev.float()).reshape(1, -1, 1)
            h = h * keep
        feat = self.encode_obs(spatial, prop).unsqueeze(0)  # (1, B, H)
        out, h_next = self.gru(feat, h)
        out = out.squeeze(0)  # (B, H)
        logits = self.actor(out)
        value = self.critic(out).squeeze(-1)
        return logits, value, h_next

    @torch.no_grad()
    def act(
        self,
        spatial: torch.Tensor,
        prop: torch.Tensor,
        h: torch.Tensor,
        done_prev: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value, h_next = self.forward_step(spatial, prop, h, done_prev=done_prev)
        dist = torch.distributions.Categorical(logits=logits)
        action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        log_prob = dist.log_prob(action)
        return action, log_prob, value, h_next

    @torch.no_grad()
    def act_eager(
        self,
        spatial: torch.Tensor,
        prop: torch.Tensor,
        h: torch.Tensor,
        done_prev: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step action using uncompiled encode_obs_eager (avoids torch.compile recompiles on variable bootstrap batches)."""
        if done_prev is not None:
            keep = (1.0 - done_prev.float()).reshape(1, -1, 1)
            h = h * keep
        feat = self.encode_obs_eager(spatial, prop).unsqueeze(0)
        out, h_next = self.gru(feat, h)
        out = out.squeeze(0)
        logits = self.actor(out)
        value = self.critic(out).squeeze(-1)
        dist = torch.distributions.Categorical(logits=logits)
        action = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), value, h_next

    def evaluate_sequences(
        self,
        spatial_seq: torch.Tensor,
        prop_seq: torch.Tensor,
        actions_seq: torch.Tensor,
        dones_prev_seq: torch.Tensor,
        h0: torch.Tensor,
        return_aux: bool = False,
    ) -> tuple[Any, ...]:
        """Evaluate (T, B) sequences with exact per-step GRU done-mask resets.

        Args:
            spatial_seq: (T, B, C, 33, 33)
            prop_seq: (T, B, 18)
            actions_seq: (T, B) long
            dones_prev_seq: (T, B) float (1.0 means previous step finished; reset h before step t)
            h0: (1, B, H) initial hidden state before t=0
            return_aux: when True, append auxiliary predictions dict as 4th element
        """
        t_len, b_sz = actions_seq.shape
        # Encode all (T * B) observations in one batched CNN+MLP pass for max GPU speed
        feats = self.encode_obs(
            spatial_seq.reshape(t_len * b_sz, self.in_channels, OBS_WINDOW, OBS_WINDOW),
            prop_seq.reshape(t_len * b_sz, self.prop_dim),
        ).reshape(t_len, b_sz, self.gru_hidden)

        # Unroll GRU: fast fused cuDNN call for environments without mid-sequence resets
        h0_eff = h0 * (1.0 - dones_prev_seq[0]).reshape(1, b_sz, 1)
        if t_len == 1 or not bool((dones_prev_seq[1:] > 0.5).any().item()):
            seq_out, _ = self.gru(feats, h0_eff.contiguous())
        else:
            has_mid_reset = (dones_prev_seq[1:] > 0.5).any(dim=0)
            clean_idx = torch.nonzero(~has_mid_reset, as_tuple=False).reshape(-1)
            reset_idx = torch.nonzero(has_mid_reset, as_tuple=False).reshape(-1)

            clean_out: torch.Tensor | None = None
            if clean_idx.numel() > 0:
                clean_out, _ = self.gru(feats[:, clean_idx], h0_eff[:, clean_idx].contiguous())

            reset_out: torch.Tensor | None = None
            if reset_idx.numel() > 0:
                r_sz = int(reset_idx.numel())
                r_feats = feats[:, reset_idx]
                r_dones = dones_prev_seq[:, reset_idx]
                r_reset_ts = torch.nonzero((r_dones[1:] > 0.5).any(dim=1), as_tuple=False).reshape(-1).tolist()
                cuts = [0] + [t + 1 for t in r_reset_ts] + [t_len]
                h_r = h0_eff[:, reset_idx].contiguous()
                segs: list[torch.Tensor] = []
                for s0, s1 in zip(cuts[:-1], cuts[1:]):
                    if s0 > 0:
                        keep_r = (1.0 - r_dones[s0]).reshape(1, r_sz, 1)
                        h_r = (h_r * keep_r).contiguous()
                    out_seg, h_r = self.gru(r_feats[s0:s1], h_r)
                    segs.append(out_seg)
                reset_out = torch.cat(segs, dim=0)

            out_dtype = clean_out.dtype if clean_out is not None else reset_out.dtype  # type: ignore[union-attr]
            seq_out = torch.empty((t_len, b_sz, self.gru_hidden), dtype=out_dtype, device=feats.device)
            if clean_out is not None:
                seq_out[:, clean_idx] = clean_out
            if reset_out is not None:
                seq_out[:, reset_idx] = reset_out

        logits = self.actor(seq_out)
        values = self.critic(seq_out).squeeze(-1)
        dist = torch.distributions.Categorical(logits=logits)
        log_probs = dist.log_prob(actions_seq)
        entropy = dist.entropy()
        if not return_aux:
            return log_probs, values, entropy
        aux: dict[str, torch.Tensor] = {}
        if self.enable_aux_heads and self.aux_dynamics is not None and self.aux_freeze is not None and self.aux_rtg_dist is not None:
            aux = {
                "dynamics": self.aux_dynamics(seq_out),
                "freeze": self.aux_freeze(seq_out).squeeze(-1),
                "rtg_logits": self.aux_rtg_dist(seq_out),
            }
        return log_probs, values, entropy, aux

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def config_dict(self) -> dict[str, Any]:
        return {
            "in_channels": self.in_channels,
            "prop_dim": self.prop_dim,
            "num_actions": self.num_actions,
            "gru_hidden": self.gru_hidden,
            "cnn_widths": list(self.cnn_widths),
            "stride2_stem": self.stride2_stem,
            "enable_aux_heads": self.enable_aux_heads,
            "aux_dist_bins": self.aux_dist_bins,
        }


def save_checkpoint(
    path: Path,
    model: IMPALAGRUActorCritic,
    optimizer: torch.optim.Optimizer | None = None,
    curriculum_state: dict[str, Any] | None = None,
    meta: dict[str, Any] | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_config": model.config_dict(),
        "model_state": model.state_dict(),
        "meta": meta or {},
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    if curriculum_state is not None:
        payload["curriculum_state"] = curriculum_state
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


def load_checkpoint(
    path: Path,
    device: torch.device | str = "cpu",
    weights_only: bool = False,
) -> tuple[IMPALAGRUActorCritic, dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=weights_only)
    cfg = payload.get("model_config", {})
    model = IMPALAGRUActorCritic(
        in_channels=int(cfg.get("in_channels", OBS_CHANNELS)),
        prop_dim=int(cfg.get("prop_dim", PROP_DIM)),
        num_actions=int(cfg.get("num_actions", NUM_ACTIONS)),
        gru_hidden=int(cfg.get("gru_hidden", 256)),
        cnn_widths=tuple(cfg.get("cnn_widths", [32, 64, 64])),  # type: ignore[arg-type]
        stride2_stem=bool(cfg.get("stride2_stem", False)),
        enable_aux_heads=bool(cfg.get("enable_aux_heads", False)),
        aux_dist_bins=int(cfg.get("aux_dist_bins", 16)),
    ).to(device)
    model.load_state_dict(payload["model_state"])
    return model, payload
