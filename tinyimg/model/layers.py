"""Elementwise / normalization ops used by MMDiT, with a switchable backend.

backend "torch"  : plain PyTorch reference (also what torch.compile fuses on its own)
backend "triton" : hand-written Triton kernels (kernels/triton)
backend "cuda"   : hand-written CUDA C++ kernels (kernels/cuda, JIT-built)

The attention op has its own switch (see `set_attention`).
"""
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

_BACKEND = "torch"
_ATTN = "auto"
_SDPA_MAP = {
    "math": [SDPBackend.MATH],
    "efficient": [SDPBackend.EFFICIENT_ATTENTION],
    "flash": [SDPBackend.FLASH_ATTENTION],
    "cudnn": [SDPBackend.CUDNN_ATTENTION],
}


def set_backend(name: str):
    global _BACKEND
    assert name in ("torch", "triton", "cuda"), name
    _BACKEND = name


def get_backend() -> str:
    return _BACKEND


def set_attention(name: str):
    """auto | math | efficient | flash | cudnn | triton"""
    global _ATTN
    _ATTN = name


def _impl():
    if _BACKEND == "triton":
        from kernels import triton as k
        return k
    if _BACKEND == "cuda":
        from kernels import cuda as k
        return k
    return None


# ---------------------------------------------------------------- reference implementations
def rms_norm_ref(x, weight, eps: float = 1e-6):
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (y * weight.float()).to(x.dtype)


def ln_modulate_ref(x, shift, scale, eps: float = 1e-6):
    """LayerNorm without affine, then x * (1 + scale) + shift.  shift/scale: (B, D) broadcast over seq."""
    y = F.layer_norm(x.float(), (x.shape[-1],), eps=eps)
    return (y * (1 + scale.float()[:, None]) + shift.float()[:, None]).to(x.dtype)


def gated_residual_ref(x, gate, y):
    return x + gate[:, None] * y


def rope_ref(x, cos, sin):
    """Interleaved-pair rotary embedding. x: (B, H, L, Dh); cos/sin: (L, Dh/2) fp32."""
    xf = x.float().unflatten(-1, (-1, 2))
    x0, x1 = xf[..., 0], xf[..., 1]
    o0 = x0 * cos - x1 * sin
    o1 = x0 * sin + x1 * cos
    return torch.stack((o0, o1), -1).flatten(-2).to(x.dtype)


def gelu_tanh_ref(x):
    return F.gelu(x, approximate="tanh")


# ---------------------------------------------------------------- dispatch
def rms_norm(x, weight, eps: float = 1e-6):
    k = _impl()
    return k.rms_norm(x, weight, eps) if k else rms_norm_ref(x, weight, eps)


def ln_modulate(x, shift, scale, eps: float = 1e-6):
    k = _impl()
    return k.ln_modulate(x, shift, scale, eps) if k else ln_modulate_ref(x, shift, scale, eps)


def gated_residual(x, gate, y):
    k = _impl()
    return k.gated_residual(x, gate, y) if k and hasattr(k, "gated_residual") else gated_residual_ref(x, gate, y)


def rope(x, cos, sin):
    k = _impl()
    return k.rope(x, cos, sin) if k and hasattr(k, "rope") else rope_ref(x, cos, sin)


def gelu_tanh(x):
    k = _impl()
    return k.gelu_tanh(x) if k and hasattr(k, "gelu_tanh") else gelu_tanh_ref(x)


def attention(q, k, v):
    """q, k, v: (B, H, L, Dh)."""
    if _ATTN == "triton":
        from kernels.triton import flash_attention
        return flash_attention(q, k, v)
    if _ATTN == "auto":
        return F.scaled_dot_product_attention(q, k, v)
    with sdpa_kernel(_SDPA_MAP[_ATTN]):
        return F.scaled_dot_product_attention(q, k, v)


# ---------------------------------------------------------------- modules
class RMSNorm(torch.nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return rms_norm(x, self.weight, self.eps)


def rope_2d_tables(h: int, w: int, head_dim: int, theta: float = 10000.0):
    """cos/sin tables (h*w, head_dim/2): first half of the pairs rotate with the row, second with the column."""
    assert head_dim % 4 == 0
    q = head_dim // 4
    freqs = 1.0 / theta ** (torch.arange(q, dtype=torch.float64) / q)
    ys, xs = torch.meshgrid(torch.arange(h, dtype=torch.float64), torch.arange(w, dtype=torch.float64), indexing="ij")
    ang = torch.cat([ys.reshape(-1, 1) * freqs, xs.reshape(-1, 1) * freqs], dim=1)  # (L, Dh/2)
    return ang.cos().float(), ang.sin().float()
