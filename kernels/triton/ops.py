"""Triton kernels exposed as opaque torch.library custom ops (fwd + bwd), with autograd.

Why custom ops instead of torch.autograd.Function: with autograd.Function, torch.compile traces
*into* the Triton launches and has to infer which buffers each kernel mutates. For kernels with
runtime-bounded loops that analysis fails, and in this model it silently produced NaNs. A
custom_op with a fake (meta) implementation is a black box to Inductor: it schedules the call as
is and fuses everything around it.
"""
import math

import torch
import triton

from . import elementwise as ew
from . import flash_attn as fa
from . import norm as nm

LIB = "tinyimg"


def _f32(*shape, like):
    return torch.empty(*shape, device=like.device, dtype=torch.float32)


def _cols_contig(t):
    return t if t.stride(-1) == 1 else t.contiguous()


# =============================================================================== RMSNorm
@torch.library.custom_op(f"{LIB}::rms_fwd", mutates_args=())
def rms_fwd(x: torch.Tensor, w: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    D = x.shape[-1]
    x2 = x.reshape(-1, D).contiguous()
    n = x2.shape[0]
    BLOCK_D, R = nm._tile(D)
    y = torch.empty_like(x2)
    rstd = _f32(n, like=x)
    nm._rms_fwd[(triton.cdiv(n, R),)](x2, w, y, rstd, n, D, eps, R=R, BLOCK_D=BLOCK_D, num_warps=4)
    return y.view(x.shape), rstd


@rms_fwd.register_fake
def _(x, w, eps):
    return torch.empty_like(x, memory_format=torch.contiguous_format), x.new_empty(x.numel() // x.shape[-1],
                                                                                   dtype=torch.float32)


@torch.library.custom_op(f"{LIB}::rms_bwd", mutates_args=())
def rms_bwd(dy: torch.Tensor, x: torch.Tensor, w: torch.Tensor, rstd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    D = x.shape[-1]
    x2 = x.reshape(-1, D).contiguous()
    dy2 = dy.reshape(-1, D).contiguous()
    n = x2.shape[0]
    BLOCK_D, R = nm._tile(D)
    dx = torch.empty_like(x2)
    G = nm._n_progs(n, R, 512)
    dwp = _f32(G, D, like=x)
    nm._rms_bwd[(G,)](dy2, x2, w, rstd, dx, dwp, n, D, G, R=R, BLOCK_D=BLOCK_D, num_warps=4)
    return dx.view(x.shape), dwp.sum(0).to(w.dtype)


@rms_bwd.register_fake
def _(dy, x, w, rstd):
    return torch.empty_like(x, memory_format=torch.contiguous_format), torch.empty_like(w)


def _rms_setup(ctx, inputs, output):
    x, w, _ = inputs
    ctx.save_for_backward(x, w, output[1])


def _rms_backward(ctx, dy, _drstd):
    x, w, rstd = ctx.saved_tensors
    dx, dw = rms_bwd(dy, x, w, rstd)
    return dx, dw, None


rms_fwd.register_autograd(_rms_backward, setup_context=_rms_setup)


def rms_norm(x, weight, eps: float = 1e-6):
    return rms_fwd(x, weight, eps)[0]


# =============================================================================== LayerNorm + modulate
@torch.library.custom_op(f"{LIB}::ln_mod_fwd", mutates_args=())
def ln_mod_fwd(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, eps: float
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, N, D = x.shape
    x2 = x.contiguous().view(-1, D)
    shift, scale = _cols_contig(shift), _cols_contig(scale)
    BLOCK_D, R = nm._tile(D)
    n = B * N
    y = torch.empty_like(x2)
    mean, rstd = _f32(n, like=x), _f32(n, like=x)
    nm._ln_mod_fwd[(triton.cdiv(n, R),)](x2, shift, scale, y, mean, rstd, n, N, D, shift.stride(0),
                                         scale.stride(0), eps, R=R, BLOCK_D=BLOCK_D, num_warps=4)
    return y.view(B, N, D), mean, rstd


@ln_mod_fwd.register_fake
def _(x, shift, scale, eps):
    n = x.shape[0] * x.shape[1]
    return (torch.empty_like(x, memory_format=torch.contiguous_format),
            x.new_empty(n, dtype=torch.float32), x.new_empty(n, dtype=torch.float32))


@torch.library.custom_op(f"{LIB}::ln_mod_bwd", mutates_args=())
def ln_mod_bwd(dy: torch.Tensor, x: torch.Tensor, scale: torch.Tensor, mean: torch.Tensor, rstd: torch.Tensor
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, N, D = x.shape
    x2 = x.contiguous().view(-1, D)
    dy2 = dy.contiguous().view(-1, D)
    scale = _cols_contig(scale)
    BLOCK_D, R = nm._tile(D)
    dx = torch.empty_like(x2)
    G = nm._n_progs(N, R, max(1, 256 // B))
    dshp, dscp = _f32(B, G, D, like=x), _f32(B, G, D, like=x)
    nm._ln_mod_bwd[(B, G)](dy2, x2, scale, mean, rstd, dx, dshp, dscp, N, D, scale.stride(0), G,
                           R=R, BLOCK_D=BLOCK_D, num_warps=4)
    return dx.view(B, N, D), dshp.sum(1).to(scale.dtype), dscp.sum(1).to(scale.dtype)


@ln_mod_bwd.register_fake
def _(dy, x, scale, mean, rstd):
    B, _, D = x.shape
    return (torch.empty_like(x, memory_format=torch.contiguous_format),
            scale.new_empty(B, D), scale.new_empty(B, D))


def _ln_setup(ctx, inputs, output):
    x, shift, scale, _ = inputs
    ctx.save_for_backward(x, scale, output[1], output[2])
    ctx.sh_dtype = shift.dtype


def _ln_backward(ctx, dy, _dm, _dr):
    x, scale, mean, rstd = ctx.saved_tensors
    dx, dsh, dsc = ln_mod_bwd(dy, x, scale, mean, rstd)
    return dx, dsh.to(ctx.sh_dtype), dsc, None


ln_mod_fwd.register_autograd(_ln_backward, setup_context=_ln_setup)


def ln_modulate(x, shift, scale, eps: float = 1e-6):
    return ln_mod_fwd(x, shift, scale, eps)[0]


# =============================================================================== gated residual
@torch.library.custom_op(f"{LIB}::gres_fwd", mutates_args=())
def gres_fwd(x: torch.Tensor, gate: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    B, N, D = x.shape
    x2, y2, gate = x.contiguous(), y.contiguous(), _cols_contig(gate)
    out = torch.empty_like(x2)
    BLOCK_D, R = nm._tile(D)
    ew._gres_fwd[(triton.cdiv(B * N, R),)](x2, gate, y2, out, B * N, N, D, gate.stride(0),
                                           R=R, BLOCK_D=BLOCK_D, num_warps=4)
    return out


@gres_fwd.register_fake
def _(x, gate, y):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


@torch.library.custom_op(f"{LIB}::gres_bwd", mutates_args=())
def gres_bwd(do: torch.Tensor, gate: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    B, N, D = y.shape
    do, y2, gate = do.contiguous(), y.contiguous(), _cols_contig(gate)
    dy = torch.empty_like(y2)
    BLOCK_D, R = nm._tile(D)
    G = nm._n_progs(N, R, max(1, 256 // B))
    dgp = _f32(B, G, D, like=y)
    ew._gres_bwd[(B, G)](do, gate, y2, dy, dgp, N, D, gate.stride(0), G, R=R, BLOCK_D=BLOCK_D, num_warps=4)
    return dy, dgp.sum(1).to(gate.dtype)


@gres_bwd.register_fake
def _(do, gate, y):
    return torch.empty_like(y, memory_format=torch.contiguous_format), gate.new_empty(gate.shape)


def _gres_setup(ctx, inputs, output):
    _, gate, y = inputs
    ctx.save_for_backward(gate, y)


def _gres_backward(ctx, do):
    gate, y = ctx.saved_tensors
    dy, dg = gres_bwd(do, gate, y)
    return do, dg, dy  # dx is the upstream grad itself, no kernel needed


gres_fwd.register_autograd(_gres_backward, setup_context=_gres_setup)


def gated_residual(x, gate, y):
    return gres_fwd(x, gate, y)


# =============================================================================== RoPE
@torch.library.custom_op(f"{LIB}::rope_apply", mutates_args=())
def rope_apply(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, sign: float) -> torch.Tensor:
    L, Dh = x.shape[-2], x.shape[-1]
    x2 = x.contiguous().view(-1, Dh)
    y = torch.empty_like(x2)
    n = x2.shape[0]
    R = max(1, 2048 // Dh)
    ew._rope_k[(triton.cdiv(n, R),)](x2, cos.contiguous(), sin.contiguous(), y, n, L,
                                     SIGN=sign, HALF=Dh // 2, R=R, num_warps=4)
    return y.view(x.shape)


@rope_apply.register_fake
def _(x, cos, sin, sign):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def _rope_setup(ctx, inputs, output):
    _, cos, sin, sign = inputs
    ctx.save_for_backward(cos, sin)
    ctx.sign = sign


def _rope_backward(ctx, dy):
    cos, sin = ctx.saved_tensors
    return rope_apply(dy, cos, sin, -ctx.sign), None, None, None  # inverse rotation


rope_apply.register_autograd(_rope_backward, setup_context=_rope_setup)


def rope(x, cos, sin):
    return rope_apply(x, cos, sin, 1.0)


# =============================================================================== tanh-GELU
@torch.library.custom_op(f"{LIB}::gelu_fwd", mutates_args=())
def gelu_fwd(x: torch.Tensor) -> torch.Tensor:
    x = x.contiguous()
    y = torch.empty_like(x)
    n = x.numel()
    ew._gelu_fwd[(triton.cdiv(n, 2048),)](x, y, n, BLOCK=2048, num_warps=8)
    return y


@gelu_fwd.register_fake
def _(x):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


@torch.library.custom_op(f"{LIB}::gelu_bwd", mutates_args=())
def gelu_bwd(dy: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    x = x.contiguous()
    dx = torch.empty_like(x)
    n = x.numel()
    ew._gelu_bwd[(triton.cdiv(n, 2048),)](dy.contiguous(), x, dx, n, BLOCK=2048, num_warps=8)
    return dx


@gelu_bwd.register_fake
def _(dy, x):
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def _gelu_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0])


def _gelu_backward(ctx, dy):
    return gelu_bwd(dy, ctx.saved_tensors[0])


gelu_fwd.register_autograd(_gelu_backward, setup_context=_gelu_setup)


def gelu_tanh(x):
    return gelu_fwd(x)


# =============================================================================== FlashAttention
@torch.library.custom_op(f"{LIB}::flash_fwd", mutates_args=())
def flash_fwd(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    B, H, L, D = q.shape
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    o = torch.empty_like(q)
    lse = _f32(B * H, L, like=q)
    fa._fwd[lambda meta: (triton.cdiv(L, meta["BM"]), B * H)](q, k, v, o, lse, fa.LOG2E / math.sqrt(D), L, D=D)
    return o, lse


@flash_fwd.register_fake
def _(q, k, v):
    B, H, L, D = q.shape
    return torch.empty_like(q, memory_format=torch.contiguous_format), q.new_empty(B * H, L, dtype=torch.float32)


@torch.library.custom_op(f"{LIB}::flash_bwd", mutates_args=())
def flash_bwd(do: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, o: torch.Tensor,
              lse: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, L, D = q.shape
    q, k, v, o, do = q.contiguous(), k.contiguous(), v.contiguous(), o.contiguous(), do.contiguous()
    delta = (o.float() * do.float()).sum(-1).view(B * H, L)
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    s = 1.0 / math.sqrt(D)
    fa._bwd_dkdv[lambda meta: (triton.cdiv(L, meta["BN"]), B * H)](
        q, k, v, do, lse, delta, dk, dv, s * fa.LOG2E, s, L, D=D)
    fa._bwd_dq[lambda meta: (triton.cdiv(L, meta["BM"]), B * H)](
        q, k, v, do, lse, delta, dq, s * fa.LOG2E, s, L, D=D)
    return dq, dk, dv


@flash_bwd.register_fake
def _(do, q, k, v, o, lse):
    e = lambda t: torch.empty_like(t, memory_format=torch.contiguous_format)  # noqa: E731
    return e(q), e(k), e(v)


def _flash_setup(ctx, inputs, output):
    q, k, v = inputs
    ctx.save_for_backward(q, k, v, output[0], output[1])


def _flash_backward(ctx, do, _dlse):
    q, k, v, o, lse = ctx.saved_tensors
    return flash_bwd(do, q, k, v, o, lse)


flash_fwd.register_autograd(_flash_backward, setup_context=_flash_setup)


def flash_attention(q, k, v):
    return flash_fwd(q, k, v)[0]
