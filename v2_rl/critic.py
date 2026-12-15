"""Strict-FP32 Temporal 1D-Conv Value Critic for Flow Matching RL (PPO-Clip & A2C+GAE).

Key improvements over the legacy broken mean-pooled MLP critic:
1. Always executes in float32 (never inside bf16 autocast) -> zero quantization collapse.
2. Uses zero-cost SFT 1-step denoised mel prediction x1_hat_ref = state + (1 - t) * ref_vel
   (reusing the reference forward pass already required for KL regularization).
3. Multi-scale dilated ResConv1d + masked mean/std/max temporal pooling preserves temporal
   SNR, energy dynamics, and speaker alignment cues.
4. Bias initialized near typical composite reward (~0.62) for clean early convergence.
"""
import math
import torch
from torch import nn

from flowtse_rl.audio import lengths_to_mask


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(half - 1, 1)
        )
        args = t.float()[:, None] * freqs[None, :] * 2.0 * math.pi
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        return self.mlp(emb)


class ResConvBlock(nn.Module):
    def __init__(self, channels: int, dilation: int = 1):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=5, padding=2 * dilation, dilation=dilation)
        self.norm2 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act(self.norm1(x))) * mask
        h = self.conv2(self.act(self.norm2(h))) * mask
        return (x + h) * mask


def masked_mean_std_max(x: torch.Tensor, mask: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Compute masked [mean, std, max] along time dimension. x: [B, C, T], mask: [B, 1, T]."""
    denom = lengths.float().clamp_min(1.0)[:, None]
    x_m = x * mask
    mean = x_m.sum(dim=-1) / denom
    diff = (x - mean[:, :, None]) * mask
    var = (diff * diff).sum(dim=-1) / denom
    std = var.clamp_min(1e-6).sqrt()
    neg_inf = torch.full_like(x, -1e4)
    mx = torch.where(mask > 0.5, x, neg_inf).max(dim=-1).values
    return torch.cat([mean, std, mx], dim=-1)


class TemporalValueCritic(nn.Module):
    """Predicts scalar expected terminal composite reward V(s_t, mix, enroll, t) in FP32."""

    def __init__(self, mel_dim: int = 100, hidden: int = 192, time_dim: int = 64, init_bias: float = 0.62):
        super().__init__()
        # Input channels: state (100) + x1_hat_ref (100) + (mix - x1_hat_ref) (100) + enroll_mean (100) = 400
        self.in_proj = nn.Conv1d(mel_dim * 4, hidden, kernel_size=5, padding=2)
        self.time_emb = SinusoidalTimeEmb(time_dim)
        self.time_to_film = nn.Linear(time_dim, hidden * 2)
        self.blocks = nn.ModuleList([
            ResConvBlock(hidden, dilation=1),
            ResConvBlock(hidden, dilation=2),
            ResConvBlock(hidden, dilation=4),
        ])
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 3 + time_dim),
            nn.Linear(hidden * 3 + time_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 1),
        )
        # Initialize final bias near expected composite reward
        nn.init.zeros_(self.head[-1].weight)
        nn.init.constant_(self.head[-1].bias, init_bias)

    def forward(
        self,
        state: torch.Tensor,
        x1_hat_ref: torch.Tensor,
        time: torch.Tensor,
        mix: torch.Tensor,
        enroll: torch.Tensor,
        lengths: torch.Tensor,
        elengths: torch.Tensor,
    ) -> torch.Tensor:
        # Force strict FP32 regardless of outer autocast context
        with torch.autocast(device_type=state.device.type, enabled=False):
            state_f = state.float()
            x1_f = x1_hat_ref.float()
            mix_f = mix.float()
            enr_f = enroll.float()
            t_f = time.float()

            mask = lengths_to_mask(lengths, state_f.shape[-1])[:, None].float()
            emask = lengths_to_mask(elengths, enr_f.shape[-1])[:, None].float()
            enr_mean = (enr_f * emask).sum(dim=-1, keepdim=True) / elengths.float().clamp_min(1.0)[:, None, None]
            enr_broad = enr_mean.expand(-1, -1, state_f.shape[-1])

            residual = mix_f - x1_f
            feat = torch.cat([state_f, x1_f, residual, enr_broad], dim=1) * mask
            h = self.in_proj(feat) * mask

            temb = self.time_emb(t_f)
            scale, shift = self.time_to_film(temb).chunk(2, dim=-1)
            h = (h * (1.0 + 0.1 * scale[:, :, None]) + 0.1 * shift[:, :, None]) * mask

            for block in self.blocks:
                h = block(h, mask)

            pooled = masked_mean_std_max(h, mask, lengths)
            out = self.head(torch.cat([pooled, temb], dim=-1)).squeeze(-1)
            return out
