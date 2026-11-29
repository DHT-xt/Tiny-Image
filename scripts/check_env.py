"""Sanity-check the CUDA training environment."""
import shutil
import subprocess

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def ok(name, cond, extra=""):
    print(f"[{'OK' if cond else '--'}] {name} {extra}")
    return cond


def main():
    ok("torch", True, f"{torch.__version__} (CUDA {torch.version.cuda})")
    if not ok("cuda available", torch.cuda.is_available()):
        return
    p = torch.cuda.get_device_properties(0)
    ok("gpu", True, f"{p.name} sm_{p.major}{p.minor} {p.total_memory / 2**30:.1f} GiB, {p.multi_processor_count} SMs")
    ok("bf16", torch.cuda.is_bf16_supported())

    q = torch.randn(2, 8, 333, 64, device="cuda", dtype=torch.bfloat16)
    for be in (SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH):
        try:
            with sdpa_kernel(be):
                F.scaled_dot_product_attention(q, q, q)
            ok(f"sdpa {be.name}", True)
        except Exception as e:  # noqa: BLE001
            ok(f"sdpa {be.name}", False, str(e).splitlines()[0])

    try:
        import triton
        import triton.language as tl

        @triton.jit
        def _add(x, y, n, B: tl.constexpr):
            o = tl.program_id(0) * B + tl.arange(0, B)
            m = o < n
            tl.store(y + o, tl.load(x + o, mask=m) + 1, mask=m)

        x = torch.zeros(1000, device="cuda")
        y = torch.empty_like(x)
        _add[(4,)](x, y, 1000, B=256)
        ok("triton", bool((y == 1).all()), triton.__version__)
    except Exception as e:  # noqa: BLE001
        ok("triton", False, repr(e)[:200])

    try:
        f = torch.compile(lambda a: (a * 2).sin().sum())
        f(torch.randn(64, device="cuda"))
        ok("torch.compile (inductor)", True)
    except Exception as e:  # noqa: BLE001
        ok("torch.compile (inductor)", False, repr(e)[:200])

    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from kernels.cuda import _setup_cuda_home, _setup_msvc_env  # same discovery the JIT build uses
    want = torch.version.cuda.split(".")[0]
    try:
        _setup_cuda_home()
        _setup_msvc_env()
    except RuntimeError as e:
        print("     ", e)
    nvcc = shutil.which("nvcc")
    if ok("nvcc", nvcc is not None, nvcc or f"(install a CUDA {want}.x Toolkit for the CUDA C++ extensions)"):
        out = subprocess.run([nvcc, "--version"], capture_output=True, text=True).stdout.strip().splitlines()
        ver = next((l for l in out if "release" in l), out[-1])
        ok(f"nvcc major matches torch (CUDA {torch.version.cuda})", f"release {want}." in ver, ver.strip())
    ok("cl.exe (MSVC)", shutil.which("cl") is not None, shutil.which("cl") or "(install VS Build Tools, C++ workload)")


if __name__ == "__main__":
    main()
