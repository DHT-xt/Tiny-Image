"""CUDA C++ RMSNorm / LN+modulate, JIT-built with torch.utils.cpp_extension (sm_89).

Needs the CUDA Toolkit (nvcc, same major.minor as torch.version.cuda) and MSVC. On Windows, if
cl.exe is not on PATH, the Visual Studio x64 environment is loaded automatically via vcvars64.bat.
Ops not implemented here (rope, gelu, gated residual) fall back to the torch reference in layers.py.
"""
import glob
import os
import shutil
import subprocess

import torch

_EXT = None
_HERE = os.path.dirname(os.path.abspath(__file__))


def _setup_msvc_env():
    if os.name != "nt" or shutil.which("cl"):
        return
    pats = [r"C:\Program Files\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat",
            r"C:\Program Files (x86)\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat"]
    found = sorted(p for pat in pats for p in glob.glob(pat))
    if not found:
        raise RuntimeError("cl.exe not found and no vcvars64.bat; install VS Build Tools (C++ workload)")
    out = subprocess.run(f'cmd /s /c ""{found[-1]}" >nul && set"', capture_output=True, text=True, shell=True).stdout
    for line in out.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            os.environ[k] = v


def _setup_cuda_home():
    if os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH"):
        return
    want = torch.version.cuda
    cands = sorted(glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*"))
    pick = next((c for c in cands if c.endswith("v" + want)), cands[-1] if cands else None)
    if pick:
        os.environ["CUDA_HOME"] = pick
        os.environ["PATH"] = os.path.join(pick, "bin") + os.pathsep + os.environ["PATH"]


def load(verbose=False):
    global _EXT
    if _EXT is None:
        _setup_msvc_env()
        _setup_cuda_home()
        from torch.utils.cpp_extension import load as _load
        major, minor = torch.cuda.get_device_capability()
        # CUDA 13's CCCL headers refuse MSVC's legacy preprocessor -> /Zc:preprocessor
        host = ["-Xcompiler", "/Zc:preprocessor"] if os.name == "nt" else []
        _EXT = _load(
            name="tinyimg_cuda_norm",
            sources=[os.path.join(_HERE, "bindings.cpp"), os.path.join(_HERE, "norm_kernels.cu")],
            extra_cflags=["/O2", "/Zc:preprocessor"] if os.name == "nt" else ["-O3"],
            extra_cuda_cflags=["-O3", "--use_fast_math", f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}",
                               "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_BFLOAT162_OPERATORS__", *host],
            build_directory=_build_dir(),
            verbose=verbose,
        )
    return _EXT


def _build_dir():
    d = os.path.join(_HERE, "_build")
    os.makedirs(d, exist_ok=True)
    return d


# Opaque custom ops (same reasoning as kernels/triton/ops.py): torch.compile treats them as black boxes
# instead of graph-breaking on the pybind calls.
@torch.library.custom_op("tinyimg_cuda::rms_fwd", mutates_args=())
def rms_fwd(x: torch.Tensor, w: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    y, rstd = load().rms_fwd(x2, w.to(x2.dtype).contiguous(), eps)
    return y.view(x.shape), rstd


@rms_fwd.register_fake
def _(x, w, eps):
    return torch.empty_like(x, memory_format=torch.contiguous_format), x.new_empty(x.numel() // x.shape[-1],
                                                                                   dtype=torch.float32)


@torch.library.custom_op("tinyimg_cuda::rms_bwd", mutates_args=())
def rms_bwd(dy: torch.Tensor, x: torch.Tensor, w: torch.Tensor, rstd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    D = x.shape[-1]
    x2 = x.reshape(-1, D).contiguous()
    dx, part = load().rms_bwd(dy.reshape(-1, D).contiguous(), x2, w.to(x2.dtype).contiguous(), rstd)
    return dx.view(x.shape), part.sum(0).to(w.dtype)


@rms_bwd.register_fake
def _(dy, x, w, rstd):
    return torch.empty_like(x, memory_format=torch.contiguous_format), torch.empty_like(w)


def _rms_setup(ctx, inputs, output):
    ctx.save_for_backward(inputs[0], inputs[1], output[1])


def _rms_backward(ctx, dy, _):
    x, w, rstd = ctx.saved_tensors
    dx, dw = rms_bwd(dy, x, w, rstd)
    return dx, dw, None


rms_fwd.register_autograd(_rms_backward, setup_context=_rms_setup)


def _cols(t, dtype):
    t = t.to(dtype)
    return t if t.stride(-1) == 1 else t.contiguous()


@torch.library.custom_op("tinyimg_cuda::ln_mod_fwd", mutates_args=())
def ln_mod_fwd(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, eps: float
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    y, mean, rstd = load().lnmod_fwd(x, _cols(shift, x.dtype), _cols(scale, x.dtype), eps)
    return y, mean, rstd


@ln_mod_fwd.register_fake
def _(x, shift, scale, eps):
    n = x.shape[0] * x.shape[1]
    return (torch.empty_like(x, memory_format=torch.contiguous_format),
            x.new_empty(n, dtype=torch.float32), x.new_empty(n, dtype=torch.float32))


@torch.library.custom_op("tinyimg_cuda::ln_mod_bwd", mutates_args=())
def ln_mod_bwd(dy: torch.Tensor, x: torch.Tensor, scale: torch.Tensor, mean: torch.Tensor, rstd: torch.Tensor
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = x.contiguous()
    dx, psh, psc = load().lnmod_bwd(dy.contiguous(), x, _cols(scale, x.dtype), mean, rstd)
    return dx, psh.sum(1).to(scale.dtype), psc.sum(1).to(scale.dtype)


@ln_mod_bwd.register_fake
def _(dy, x, scale, mean, rstd):
    B, _, D = x.shape
    return torch.empty_like(x, memory_format=torch.contiguous_format), scale.new_empty(B, D), scale.new_empty(B, D)


def _ln_setup(ctx, inputs, output):
    x, shift, scale, _ = inputs
    ctx.save_for_backward(x, scale, output[1], output[2])
    ctx.sh_dtype = shift.dtype


def _ln_backward(ctx, dy, _dm, _dr):
    x, scale, mean, rstd = ctx.saved_tensors
    dx, dsh, dsc = ln_mod_bwd(dy, x, scale, mean, rstd)
    return dx, dsh.to(ctx.sh_dtype), dsc, None


ln_mod_fwd.register_autograd(_ln_backward, setup_context=_ln_setup)


def rms_norm(x, weight, eps: float = 1e-6):
    return rms_fwd(x, weight, eps)[0]


def ln_modulate(x, shift, scale, eps: float = 1e-6):
    return ln_mod_fwd(x, shift, scale, eps)[0]
