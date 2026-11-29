"""Triton gated residual, RoPE and tanh-GELU (fwd + bwd)."""
import torch
import triton
import triton.language as tl

from .norm import _n_progs, _tile


# ============================================================================== gated residual
@triton.jit
def _gres_fwd(X, GATE, Yin, OUT, n_rows, N, D, s_g, R: tl.constexpr, BLOCK_D: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.arange(0, BLOCK_D)
    m2 = (rows < n_rows)[:, None] & (cols < D)[None, :]
    off = rows[:, None] * D + cols[None, :]
    b = rows // N
    g = tl.load(GATE + b[:, None] * s_g + cols[None, :], mask=m2, other=0.0).to(tl.float32)
    x = tl.load(X + off, mask=m2, other=0.0).to(tl.float32)
    y = tl.load(Yin + off, mask=m2, other=0.0).to(tl.float32)
    tl.store(OUT + off, (x + g * y).to(OUT.dtype.element_ty), mask=m2)


@triton.jit
def _gres_bwd(DO, GATE, Yin, DY, DGP, N, D, s_g, G, R: tl.constexpr, BLOCK_D: tl.constexpr):
    b = tl.program_id(0)
    gp = tl.program_id(1)
    cols = tl.arange(0, BLOCK_D)
    cm = cols < D
    gate = tl.load(GATE + b * s_g + cols, mask=cm, other=0.0).to(tl.float32)
    dg = tl.zeros([BLOCK_D], dtype=tl.float32)
    for start in range(gp * R, N, G * R):
        rl = start + tl.arange(0, R)
        m2 = (rl < N)[:, None] & cm[None, :]
        off = (b * N + rl)[:, None] * D + cols[None, :]
        do = tl.load(DO + off, mask=m2, other=0.0).to(tl.float32)
        y = tl.load(Yin + off, mask=m2, other=0.0).to(tl.float32)
        tl.store(DY + off, (do * gate[None, :]).to(DY.dtype.element_ty), mask=m2)
        dg += tl.sum(do * y, 0)
    tl.store(DGP + (b * G + gp) * D + cols, dg, mask=cm)


# ============================================================================== RoPE (interleaved pairs)
@triton.jit
def _rope_k(X, COS, SIN, Y, n_rows, L, SIGN: tl.constexpr, HALF: tl.constexpr, R: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    h = tl.arange(0, HALF)
    rm = (rows < n_rows)[:, None]
    pos = rows % L
    base = rows[:, None] * (2 * HALF) + 2 * h[None, :]
    x0 = tl.load(X + base, mask=rm, other=0.0).to(tl.float32)
    x1 = tl.load(X + base + 1, mask=rm, other=0.0).to(tl.float32)
    toff = pos[:, None] * HALF + h[None, :]
    c = tl.load(COS + toff, mask=rm, other=0.0)
    s = tl.load(SIN + toff, mask=rm, other=0.0) * SIGN
    tl.store(Y + base, (x0 * c - x1 * s).to(Y.dtype.element_ty), mask=rm)
    tl.store(Y + base + 1, (x0 * s + x1 * c).to(Y.dtype.element_ty), mask=rm)


# ============================================================================== tanh-GELU
@triton.jit
def _tanh(z):
    return 2.0 * tl.sigmoid(2.0 * z) - 1.0


@triton.jit
def _gelu_fwd(X, Y, n, BLOCK: tl.constexpr):
    o = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = o < n
    x = tl.load(X + o, mask=m, other=0.0).to(tl.float32)
    t = _tanh(0.7978845608028654 * (x + 0.044715 * x * x * x))
    tl.store(Y + o, (0.5 * x * (1.0 + t)).to(Y.dtype.element_ty), mask=m)


@triton.jit
def _gelu_bwd(DY, X, DX, n, BLOCK: tl.constexpr):
    o = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = o < n
    x = tl.load(X + o, mask=m, other=0.0).to(tl.float32)
    dy = tl.load(DY + o, mask=m, other=0.0).to(tl.float32)
    k = 0.7978845608028654
    t = _tanh(k * (x + 0.044715 * x * x * x))
    d = 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * k * (1.0 + 3.0 * 0.044715 * x * x)
    tl.store(DX + o, (dy * d).to(DX.dtype.element_ty), mask=m)
