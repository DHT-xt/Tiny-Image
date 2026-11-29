"""Triton RMSNorm and LayerNorm+adaLN-modulate, forward and backward.

Both process a 2D tile of R rows x BLOCK_D columns per program. That matters for the QK-norm case
(head_dim = 64): one row per program would launch ~100k tiny programs.

Parameter gradients (dweight, dshift, dscale) are reductions over rows: each program accumulates a
partial in registers, writes it to a small buffer, and torch sums the buffer (a 2-stage reduction,
no atomics, deterministic).
"""
import torch
import triton
import triton.language as tl


def _tile(D):
    BLOCK_D = triton.next_power_of_2(D)
    R = max(1, min(64, 4096 // BLOCK_D))
    return BLOCK_D, R


def _n_progs(n_rows, R, cap):
    return max(1, min(cap, triton.cdiv(n_rows, R)))


# ============================================================================== RMSNorm
@triton.jit
def _rms_fwd(X, W, Y, RSTD, n_rows, D, eps, R: tl.constexpr, BLOCK_D: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.arange(0, BLOCK_D)
    rm = rows < n_rows
    cm = cols < D
    m2 = rm[:, None] & cm[None, :]
    off = rows[:, None] * D + cols[None, :]
    x = tl.load(X + off, mask=m2, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, 1) / D + eps)
    w = tl.load(W + cols, mask=cm, other=0.0).to(tl.float32)
    y = x * rstd[:, None] * w[None, :]
    tl.store(Y + off, y.to(Y.dtype.element_ty), mask=m2)
    tl.store(RSTD + rows, rstd, mask=rm)


@triton.jit
def _rms_bwd(DY, X, W, RSTD, DX, DWP, n_rows, D, G, R: tl.constexpr, BLOCK_D: tl.constexpr):
    g = tl.program_id(0)
    cols = tl.arange(0, BLOCK_D)
    cm = cols < D
    w = tl.load(W + cols, mask=cm, other=0.0).to(tl.float32)
    dw = tl.zeros([BLOCK_D], dtype=tl.float32)
    for start in range(g * R, n_rows, G * R):
        rows = start + tl.arange(0, R)
        rm = rows < n_rows
        m2 = rm[:, None] & cm[None, :]
        off = rows[:, None] * D + cols[None, :]
        x = tl.load(X + off, mask=m2, other=0.0).to(tl.float32)
        dy = tl.load(DY + off, mask=m2, other=0.0).to(tl.float32)
        rstd = tl.load(RSTD + rows, mask=rm, other=0.0)
        xhat = x * rstd[:, None]
        wdy = dy * w[None, :]
        c = tl.sum(xhat * wdy, 1) / D
        dx = (wdy - xhat * c[:, None]) * rstd[:, None]
        tl.store(DX + off, dx.to(DX.dtype.element_ty), mask=m2)
        dw += tl.sum(dy * xhat, 0)
    tl.store(DWP + g * D + cols, dw, mask=cm)


# ============================================================================== LayerNorm + modulate
@triton.jit
def _ln_mod_fwd(X, SH, SC, Y, MEAN, RSTD, n_rows, N, D, s_sh, s_sc, eps,
                R: tl.constexpr, BLOCK_D: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    cols = tl.arange(0, BLOCK_D)
    rm = rows < n_rows
    cm = cols < D
    m2 = rm[:, None] & cm[None, :]
    off = rows[:, None] * D + cols[None, :]
    x = tl.load(X + off, mask=m2, other=0.0).to(tl.float32)
    mean = tl.sum(x, 1) / D
    diff = tl.where(m2, x - mean[:, None], 0.0)
    rstd = tl.rsqrt(tl.sum(diff * diff, 1) / D + eps)
    b = rows // N
    sh = tl.load(SH + b[:, None] * s_sh + cols[None, :], mask=m2, other=0.0).to(tl.float32)
    sc = tl.load(SC + b[:, None] * s_sc + cols[None, :], mask=m2, other=0.0).to(tl.float32)
    y = diff * rstd[:, None] * (1.0 + sc) + sh
    tl.store(Y + off, y.to(Y.dtype.element_ty), mask=m2)
    tl.store(MEAN + rows, mean, mask=rm)
    tl.store(RSTD + rows, rstd, mask=rm)


@triton.jit
def _ln_mod_bwd(DY, X, SC, MEAN, RSTD, DX, DSHP, DSCP, N, D, s_sc, G,
                R: tl.constexpr, BLOCK_D: tl.constexpr):
    b = tl.program_id(0)
    g = tl.program_id(1)
    cols = tl.arange(0, BLOCK_D)
    cm = cols < D
    sc1 = 1.0 + tl.load(SC + b * s_sc + cols, mask=cm, other=0.0).to(tl.float32)
    dsh = tl.zeros([BLOCK_D], dtype=tl.float32)
    dsc = tl.zeros([BLOCK_D], dtype=tl.float32)
    for start in range(g * R, N, G * R):
        rl = start + tl.arange(0, R)
        rm = rl < N
        rows = b * N + rl
        m2 = rm[:, None] & cm[None, :]
        off = rows[:, None] * D + cols[None, :]
        x = tl.load(X + off, mask=m2, other=0.0).to(tl.float32)
        dy = tl.load(DY + off, mask=m2, other=0.0).to(tl.float32)
        mean = tl.load(MEAN + rows, mask=rm, other=0.0)
        rstd = tl.load(RSTD + rows, mask=rm, other=0.0)
        xhat = tl.where(m2, (x - mean[:, None]) * rstd[:, None], 0.0)
        dsh += tl.sum(dy, 0)
        dsc += tl.sum(dy * xhat, 0)
        gdy = dy * sc1[None, :]
        c1 = tl.sum(xhat * gdy, 1) / D
        c2 = tl.sum(gdy, 1) / D
        dx = (gdy - c2[:, None] - xhat * c1[:, None]) * rstd[:, None]
        tl.store(DX + off, dx.to(DX.dtype.element_ty), mask=m2)
    po = (b * G + g) * D + cols
    tl.store(DSHP + po, dsh, mask=cm)
    tl.store(DSCP + po, dsc, mask=cm)
