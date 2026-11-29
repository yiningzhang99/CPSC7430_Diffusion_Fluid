"""UNet noise predictor eps_theta(x_t, t) and its physics-conditioned variant eps_theta(x_t, t, c).

Attribution: the architecture is the DDPM UNet as implemented in ermongroup/ddim (MIT license),
with the periodic (circular) padding and the gradient-embedding branch added by Shu et al. (2023).
We rewrote it as one class with a `conditional` switch; module names are kept identical to the
authors' code so their checkpoints load with `load_state_dict` (see `load_authors_checkpoint`).

Shape: x is (B, 3, n, n), three consecutive vorticity frames, normalized. t is (B,) diffusion steps.
The conditioning c (same shape as x) is the PDE-residual gradient; c = None means "unconditional",
which the conditional model learned through condition dropout (classifier-free guidance).

Architecture (defaults = the authors' 256x256 models: ch=64, ch_mult=(1,1,1,2), 1 res block):

    x -> conv_in --(conditional: concat emb_conv(c), combine_conv)--> down path  (ResBlocks, stride-2 conv)
      -> middle (ResBlock, self-attention, ResBlock)
      -> up path (ResBlocks on [h, skip], nearest x2 + conv) -> GroupNorm, swish, conv_out -> eps
    Self-attention is also used after the ResBlocks at the resolutions in attn_resolutions.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal embedding of the diffusion step, (B,) -> (B, dim), as in DDPM."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / (half - 1))
    args = t.float()[:, None] * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=1)


def norm(ch: int) -> nn.GroupNorm:
    return nn.GroupNorm(num_groups=8, num_channels=ch, eps=1e-6)


def conv3x3(c_in: int, c_out: int, padding_mode: str = "circular") -> nn.Conv2d:
    """3x3 convolution; circular padding because the flow is periodic."""
    return nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, padding_mode=padding_mode)


class ResBlock(nn.Module):
    """GroupNorm -> swish -> conv, plus the projected time embedding, twice; 1x1 conv on the skip if needed."""

    def __init__(self, c_in: int, c_out: int, temb_ch: int, dropout: float):
        super().__init__()
        self.norm1, self.conv1 = norm(c_in), conv3x3(c_in, c_out)
        self.temb_proj = nn.Linear(temb_ch, c_out)
        self.norm2, self.dropout, self.conv2 = norm(c_out), nn.Dropout(dropout), conv3x3(c_out, c_out)
        if c_in != c_out:
            self.nin_shortcut = nn.Conv2d(c_in, c_out, kernel_size=1)

    def forward(self, x, temb):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.temb_proj(F.silu(temb))[:, :, None, None]
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        if hasattr(self, "nin_shortcut"):
            x = self.nin_shortcut(x)
        return x + h


class AttnBlock(nn.Module):
    """Single-head self-attention over all grid points, with a residual connection."""

    def __init__(self, ch: int):
        super().__init__()
        self.norm = norm(ch)
        self.q, self.k, self.v, self.proj_out = (nn.Conv2d(ch, ch, kernel_size=1) for _ in range(4))

    def forward(self, x):
        b, c, h, w = x.shape
        y = self.norm(x)
        q, k, v = (f(y).reshape(b, c, h * w).transpose(1, 2) for f in (self.q, self.k, self.v))  # (b, hw, c)
        out = F.scaled_dot_product_attention(q, k, v)
        return x + self.proj_out(out.transpose(1, 2).reshape(b, c, h, w))


class Downsample(nn.Module):
    """Stride-2 3x3 conv; the input is padded periodically by one pixel on the right and bottom."""

    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, ch, kernel_size=3, stride=2)

    def forward(self, x):
        return self.conv(F.pad(x, (0, 1, 0, 1), mode="circular"))


class Upsample(nn.Module):
    """Nearest-neighbour x2 followed by a 3x3 conv."""

    def __init__(self, ch: int):
        super().__init__()
        self.conv = conv3x3(ch, ch)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class UNet(nn.Module):
    def __init__(self, resolution: int = 256, in_channels: int = 3, ch: int = 64,
                 ch_mult=(1, 1, 1, 2), num_res_blocks: int = 1, attn_resolutions=(16,),
                 dropout: float = 0.0, conditional: bool = False, conv_out_padding: str = "circular"):
        """conv_out_padding: the authors' unconditional inference model used "zeros" in the last conv
        although training used "circular"; their released checkpoints work better with "circular"
        (see original/REPRO_LOG.md)."""
        super().__init__()
        self.resolution, self.ch, self.conditional = resolution, ch, conditional
        self.num_res_blocks = num_res_blocks
        temb_ch = 4 * ch

        self.temb = nn.Module()
        self.temb.dense = nn.ModuleList([nn.Linear(ch, temb_ch), nn.Linear(temb_ch, temb_ch)])
        self.conv_in = conv3x3(in_channels, ch)
        if conditional:
            # embeds the residual gradient c and merges it with the features of x_t
            self.emb_conv = nn.Sequential(nn.Conv2d(in_channels, ch, kernel_size=1), nn.GELU(), conv3x3(ch, ch))
            self.combine_conv = nn.Conv2d(2 * ch, ch, kernel_size=1)

        # down path; skip_chs records the channels of every feature map kept for a skip connection
        res, c_cur, skip_chs = resolution, ch, [ch]
        self.down = nn.ModuleList()
        for level, mult in enumerate(ch_mult):
            stage = nn.Module()
            stage.block, stage.attn = nn.ModuleList(), nn.ModuleList()
            for _ in range(num_res_blocks):
                stage.block.append(ResBlock(c_cur, ch * mult, temb_ch, dropout))
                c_cur = ch * mult
                if res in attn_resolutions:
                    stage.attn.append(AttnBlock(c_cur))
                skip_chs.append(c_cur)
            if level != len(ch_mult) - 1:
                stage.downsample = Downsample(c_cur)
                res //= 2
                skip_chs.append(c_cur)
            self.down.append(stage)

        self.mid = nn.Module()
        self.mid.block_1 = ResBlock(c_cur, c_cur, temb_ch, dropout)
        self.mid.attn_1 = AttnBlock(c_cur)
        self.mid.block_2 = ResBlock(c_cur, c_cur, temb_ch, dropout)

        # up path, built from the coarsest level; stored finest-first to match the authors' indices
        up = []
        for level in reversed(range(len(ch_mult))):
            stage = nn.Module()
            stage.block, stage.attn = nn.ModuleList(), nn.ModuleList()
            for _ in range(num_res_blocks + 1):
                stage.block.append(ResBlock(c_cur + skip_chs.pop(), ch * ch_mult[level], temb_ch, dropout))
                c_cur = ch * ch_mult[level]
                if res in attn_resolutions:
                    stage.attn.append(AttnBlock(c_cur))
            if level != 0:
                stage.upsample = Upsample(c_cur)
                res *= 2
            up.insert(0, stage)
        self.up = nn.ModuleList(up)

        self.norm_out = norm(c_cur)
        self.conv_out = conv3x3(c_cur, in_channels, padding_mode=conv_out_padding)

    def forward(self, x: torch.Tensor, t: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
        assert x.shape[-1] == x.shape[-2] == self.resolution, f"expected {self.resolution}x{self.resolution} input"
        temb = timestep_embedding(t, self.ch).to(x.dtype)
        temb = self.temb.dense[1](F.silu(self.temb.dense[0](temb)))

        h = self.conv_in(x)
        if self.conditional:
            c_emb = self.emb_conv(c) if c is not None else torch.zeros_like(h)
            h = self.combine_conv(torch.cat([h, c_emb], dim=1))
        elif c is not None:
            raise ValueError("an unconditional UNet cannot take a condition")

        hs = [h]
        for stage in self.down:
            for i, block in enumerate(stage.block):
                h = block(h, temb)
                if len(stage.attn):
                    h = stage.attn[i](h)
                hs.append(h)
            if hasattr(stage, "downsample"):
                h = stage.downsample(h)
                hs.append(h)

        h = self.mid.block_2(self.mid.attn_1(self.mid.block_1(h, temb)), temb)

        for stage in reversed(self.up):
            for i, block in enumerate(stage.block):
                h = block(torch.cat([h, hs.pop()], dim=1), temb)
                if len(stage.attn):
                    h = stage.attn[i](h)
            if hasattr(stage, "upsample"):
                h = stage.upsample(h)

        return self.conv_out(F.silu(self.norm_out(h)))


def load_authors_checkpoint(path: str, conditional: bool, resolution: int = 256, ema: bool = True,
                            map_location="cpu", **unet_kwargs) -> UNet:
    """Build a UNet and load a checkpoint saved by the authors' train_ddpm code.

    Their files are lists [model_state, optimizer_state, epoch, step, ema_state]; with ema=True the
    EMA weights (last entry) are loaded, which is what their inference code uses.
    """
    states = torch.load(path, map_location=map_location, weights_only=False)
    model = UNet(resolution=resolution, conditional=conditional, **unet_kwargs)
    model.load_state_dict(states[-1] if ema else states[0])
    return model
