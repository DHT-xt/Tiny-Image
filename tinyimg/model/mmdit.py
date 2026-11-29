"""A small SD3-style MMDiT.

Two token streams (text, image), each with its own weights, mixed by one joint attention per block.
adaLN-Zero modulation from c = timestep embedding + MLP(pooled CLIP).
"""
import math

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from . import layers as L


def timestep_embedding(t, dim, max_period=10000.0):
    """t in [0, 1] -> sinusoidal features (scaled to 0..1000 like DiT)."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = (t.float() * 1000.0)[:, None] * freqs[None]
    return torch.cat([args.cos(), args.sin()], dim=-1)


class Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(L.gelu_tanh(self.fc1(x)))


class StreamIn(nn.Module):
    """Per-stream half of a block: modulation, qkv projection + qk-norm."""

    def __init__(self, dim, heads, pre_only=False):
        super().__init__()
        self.heads = heads
        self.pre_only = pre_only
        self.mod = nn.Linear(dim, (2 if pre_only else 6) * dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        hd = dim // heads
        self.q_norm = L.RMSNorm(hd)
        self.k_norm = L.RMSNorm(hd)
        if not pre_only:
            self.proj = nn.Linear(dim, dim)
            self.mlp = Mlp(dim, 4 * dim)

    def pre(self, x, c):
        m = self.mod(c).chunk(2 if self.pre_only else 6, dim=-1)
        h = L.ln_modulate(x, m[0], m[1])
        B, N, D = h.shape
        q, k, v = self.qkv(h).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        return self.q_norm(q), self.k_norm(k), v, m

    def post(self, x, attn_out, m):
        _, _, g1, s2, sc2, g2 = m
        x = L.gated_residual(x, g1, self.proj(attn_out))
        x = L.gated_residual(x, g2, self.mlp(L.ln_modulate(x, s2, sc2)))
        return x


class JointBlock(nn.Module):
    def __init__(self, dim, heads, txt_pre_only=False):
        super().__init__()
        self.txt = StreamIn(dim, heads, pre_only=txt_pre_only)
        self.img = StreamIn(dim, heads)

    def forward(self, txt, img, c, cos, sin):
        tq, tk, tv, tm = self.txt.pre(txt, c)
        iq, ik, iv, im = self.img.pre(img, c)
        iq, ik = L.rope(iq, cos, sin), L.rope(ik, cos, sin)
        q = torch.cat([tq, iq], dim=2)
        k = torch.cat([tk, ik], dim=2)
        v = torch.cat([tv, iv], dim=2)
        o = L.attention(q, k, v)  # (B, H, Lt+Li, Dh)
        B, H, _, Dh = o.shape
        Lt = txt.shape[1]
        o = o.transpose(1, 2).reshape(B, -1, H * Dh)
        to, io = o[:, :Lt], o[:, Lt:]
        img = self.img.post(img, io, im)
        if not self.txt.pre_only:
            txt = self.txt.post(txt, to, tm)
        return txt, img


class FinalLayer(nn.Module):
    def __init__(self, dim, out_dim):
        super().__init__()
        self.mod = nn.Linear(dim, 2 * dim)
        self.linear = nn.Linear(dim, out_dim)

    def forward(self, x, c):
        shift, scale = self.mod(c).chunk(2, dim=-1)
        return self.linear(L.ln_modulate(x, shift, scale))


class MMDiT(nn.Module):
    def __init__(self, in_ch=4, latent_size=32, patch=2, dim=384, depth=8, heads=6, text_dim=768,
                 checkpointing=False, **_):
        super().__init__()
        self.in_ch, self.patch, self.latent_size = in_ch, patch, latent_size
        self.grid = latent_size // patch
        self.checkpointing = checkpointing
        self.x_embed = nn.Linear(in_ch * patch * patch, dim)
        self.txt_embed = nn.Linear(text_dim, dim)
        self.t_embed = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.y_embed = nn.Sequential(nn.Linear(text_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.blocks = nn.ModuleList(
            [JointBlock(dim, heads, txt_pre_only=(i == depth - 1)) for i in range(depth)])
        self.final = FinalLayer(dim, in_ch * patch * patch)
        cos, sin = L.rope_2d_tables(self.grid, self.grid, dim // heads)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.initialize()

    def initialize(self):
        def _xavier(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        self.apply(_xavier)
        nn.init.normal_(self.t_embed[0].weight, std=0.02)
        nn.init.normal_(self.t_embed[2].weight, std=0.02)
        for b in self.blocks:  # adaLN-Zero: every block starts as identity
            for s in (b.txt, b.img):
                nn.init.zeros_(s.mod.weight)
                nn.init.zeros_(s.mod.bias)
        nn.init.zeros_(self.final.mod.weight)
        nn.init.zeros_(self.final.mod.bias)
        nn.init.zeros_(self.final.linear.weight)
        nn.init.zeros_(self.final.linear.bias)

    def patchify(self, x):
        B, C, H, W = x.shape
        p = self.patch
        x = x.view(B, C, H // p, p, W // p, p).permute(0, 2, 4, 1, 3, 5)
        return x.reshape(B, (H // p) * (W // p), C * p * p)

    def unpatchify(self, x):
        B = x.shape[0]
        p, g, C = self.patch, self.grid, self.in_ch
        x = x.view(B, g, g, C, p, p).permute(0, 3, 1, 4, 2, 5)
        return x.reshape(B, C, g * p, g * p)

    def forward(self, x, t, text, pooled):
        img = self.x_embed(self.patchify(x))
        txt = self.txt_embed(text.to(img.dtype))
        c = self.t_embed(timestep_embedding(t, 256).to(img.dtype)) + self.y_embed(pooled.to(img.dtype))
        c = torch.nn.functional.silu(c)
        cos, sin = self.rope_cos, self.rope_sin
        for blk in self.blocks:
            if self.checkpointing and self.training:
                txt, img = checkpoint(blk, txt, img, c, cos, sin, use_reentrant=False)
            else:
                txt, img = blk(txt, img, c, cos, sin)
        return self.unpatchify(self.final(img, c))


def build_model(cfg_model: dict) -> MMDiT:
    return MMDiT(**cfg_model)
