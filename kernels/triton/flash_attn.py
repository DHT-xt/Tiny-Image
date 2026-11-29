"""Non-causal FlashAttention-2 style forward/backward in Triton (B, H, L, Dh), any L (masked tail).

Why this exists: PyTorch's Windows wheels ship without the FlashAttention SDPA backend, so the
fastest built-in option there is the mem-efficient (xformers-style) kernel.

fwd : online softmax over K/V blocks, saves O and the log-sum-exp (base 2) per query row.
bwd : delta = rowsum(dO * O) in torch, then one kernel for dK/dV (loop over Q blocks) and one for
      dQ (loop over K/V blocks); no atomics.
"""
import math

import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634


def _cfgs():
    return [triton.Config({"BM": bm, "BN": bn}, num_warps=w, num_stages=s)
            for bm, bn, w, s in [(64, 64, 4, 2), (64, 32, 4, 2), (128, 64, 8, 2), (32, 64, 4, 2), (64, 64, 4, 3)]]


@triton.autotune(configs=_cfgs(), key=["L", "D"])
@triton.jit
def _fwd(Q, K, V, O, LSE, qk_scale, L, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    mb = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    base = bh * L * D
    offs_m = mb * BM + tl.arange(0, BM)
    offs_n = tl.arange(0, BN)
    offs_d = tl.arange(0, D)
    mm = offs_m < L
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=mm[:, None], other=0.0)
    m_i = tl.full([BM], float("-inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, D], tl.float32)
    for start in range(0, L, BN):
        kn = start + offs_n
        km = kn < L
        k = tl.load(K + base + kn[:, None] * D + offs_d[None, :], mask=km[:, None], other=0.0)
        v = tl.load(V + base + kn[:, None] * D + offs_d[None, :], mask=km[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale.to(tl.float32)
        s = tl.where(km[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.math.exp2(s - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    acc = acc / l_i[:, None]
    tl.store(O + base + offs_m[:, None] * D + offs_d[None, :], acc.to(O.dtype.element_ty), mask=mm[:, None])
    tl.store(LSE + bh * L + offs_m, m_i + tl.math.log2(l_i), mask=mm)


@triton.autotune(configs=_cfgs(), key=["L", "D"])
@triton.jit
def _bwd_dkdv(Q, K, V, DO, LSE, DELTA, DK, DV, qk_scale, sm_scale, L,
              D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    nb = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    base = bh * L * D
    kn = nb * BN + tl.arange(0, BN)
    km = kn < L
    offs_d = tl.arange(0, D)
    k = tl.load(K + base + kn[:, None] * D + offs_d[None, :], mask=km[:, None], other=0.0)
    v = tl.load(V + base + kn[:, None] * D + offs_d[None, :], mask=km[:, None], other=0.0)
    dk = tl.zeros([BN, D], tl.float32)
    dv = tl.zeros([BN, D], tl.float32)
    for start in range(0, L, BM):
        offs_m = start + tl.arange(0, BM)
        mm = offs_m < L
        q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=mm[:, None], other=0.0)
        do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=mm[:, None], other=0.0)
        lse = tl.load(LSE + bh * L + offs_m, mask=mm, other=0.0)
        delta = tl.load(DELTA + bh * L + offs_m, mask=mm, other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale.to(tl.float32)
        p = tl.math.exp2(s - lse[:, None])
        p = tl.where(mm[:, None] & km[None, :], p, 0.0)
        dv += tl.dot(tl.trans(p.to(do.dtype)), do)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
    dk *= sm_scale.to(tl.float32)
    tl.store(DK + base + kn[:, None] * D + offs_d[None, :], dk.to(DK.dtype.element_ty), mask=km[:, None])
    tl.store(DV + base + kn[:, None] * D + offs_d[None, :], dv.to(DV.dtype.element_ty), mask=km[:, None])


@triton.autotune(configs=_cfgs(), key=["L", "D"])
@triton.jit
def _bwd_dq(Q, K, V, DO, LSE, DELTA, DQ, qk_scale, sm_scale, L,
            D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    mb = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    base = bh * L * D
    offs_m = mb * BM + tl.arange(0, BM)
    mm = offs_m < L
    offs_d = tl.arange(0, D)
    q = tl.load(Q + base + offs_m[:, None] * D + offs_d[None, :], mask=mm[:, None], other=0.0)
    do = tl.load(DO + base + offs_m[:, None] * D + offs_d[None, :], mask=mm[:, None], other=0.0)
    lse = tl.load(LSE + bh * L + offs_m, mask=mm, other=0.0)
    delta = tl.load(DELTA + bh * L + offs_m, mask=mm, other=0.0)
    dq = tl.zeros([BM, D], tl.float32)
    for start in range(0, L, BN):
        kn = start + tl.arange(0, BN)
        km = kn < L
        k = tl.load(K + base + kn[:, None] * D + offs_d[None, :], mask=km[:, None], other=0.0)
        v = tl.load(V + base + kn[:, None] * D + offs_d[None, :], mask=km[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale.to(tl.float32)
        p = tl.math.exp2(s - lse[:, None])
        p = tl.where(km[None, :], p, 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(k.dtype), k)
    dq *= sm_scale.to(tl.float32)
    tl.store(DQ + base + offs_m[:, None] * D + offs_d[None, :], dq.to(DQ.dtype.element_ty), mask=mm[:, None])
