# Public API: opaque torch.library custom ops (safe under torch.compile). Raw @triton.jit kernels
# live in norm.py / elementwise.py / flash_attn.py.
from .ops import flash_attention, gated_residual, gelu_tanh, ln_modulate, rms_norm, rope  # noqa: F401
