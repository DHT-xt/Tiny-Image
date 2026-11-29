"""Microbenchmarks: torch eager vs torch.compile vs Triton vs CUDA C++, fwd and fwd+bwd, bf16.

  python bench/bench_kernels.py
Shapes match the tiny model at batch 48: image stream (48, 256, 384), QK-norm (48, 6, 333, 64).
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import tinyimg  # noqa: E402,F401  (sets triton env defaults)
import torch  # noqa: E402
import triton  # noqa: E402
from triton.testing import do_bench  # noqa: E402

from tinyimg.model import layers as L  # noqa: E402

DT = torch.bfloat16


def impls():
    out = {"eager": None, "compile": "compile"}
    import kernels.triton as kt
    out["triton"] = kt
    try:
        import kernels.cuda as kc
        kc.load()
        out["cuda"] = kc
    except Exception as e:  # noqa: BLE001
        print("cuda ext unavailable:", str(e).splitlines()[0][:150])
    return out


def cases(B=48):
    D, N, H, Lj, Dh = 384, 256, 6, 333, 64
    dev = "cuda"
    cos, sin = (t.to(dev) for t in L.rope_2d_tables(16, 16, Dh))
    mod = torch.randn(B, 6 * D, device=dev, dtype=DT)
    yield ("rms_norm (qk) ", "rms_norm", L.rms_norm_ref,
           lambda: [torch.randn(B, H, Lj, Dh, device=dev, dtype=DT), torch.ones(Dh, device=dev, dtype=DT)])
    yield ("ln_modulate   ", "ln_modulate", lambda x, m: L.ln_modulate_ref(x, m[:, :D], m[:, D:2 * D]),
           lambda: [torch.randn(B, N, D, device=dev, dtype=DT), mod.clone()])
    yield ("gated_residual", "gated_residual", L.gated_residual_ref,
           lambda: [torch.randn(B, N, D, device=dev, dtype=DT), torch.randn(B, D, device=dev, dtype=DT),
                    torch.randn(B, N, D, device=dev, dtype=DT)])
    yield ("rope          ", "rope", lambda x: L.rope_ref(x, cos, sin),
           lambda: [torch.randn(B, H, N, Dh, device=dev, dtype=DT)])
    yield ("gelu_tanh     ", "gelu_tanh", L.gelu_tanh_ref,
           lambda: [torch.randn(B, N, 4 * D, device=dev, dtype=DT)])
    yield ("attention     ", "attention", None,
           lambda: [torch.randn(B, H, Lj, Dh, device=dev, dtype=DT) for _ in range(3)])


def bind(name, ref, impl, mod):
    D = 384
    if name == "attention":
        import torch.nn.functional as F
        from torch.nn.attention import SDPBackend, sdpa_kernel

        def sdpa(q, k, v):
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION]):
                return F.scaled_dot_product_attention(q, k, v)
        if impl == "eager":
            return sdpa
        if impl == "triton":
            from kernels.triton import flash_attention
            return flash_attention
        return None
    if impl == "eager":
        return ref
    if impl == "compile":
        return torch.compile(ref)
    fn = getattr(mod, name, None)
    if fn is None:
        return None
    if name == "ln_modulate":
        return lambda x, m: fn(x, m[:, :D], m[:, D:2 * D])
    if name == "rope":
        cos, sin = (t.cuda() for t in L.rope_2d_tables(16, 16, 64))
        return lambda x: fn(x, cos, sin)
    return fn


def main():
    torch.manual_seed(0)
    im = impls()
    rows = []
    for label, name, ref, make in cases():
        inputs = make()
        nbytes = sum(t.numel() * t.element_size() for t in inputs)
        line = {}
        for impl, mod in im.items():
            fn = bind(name, ref, impl, mod)
            if fn is None:
                continue
            xs = [t.detach().clone().requires_grad_() for t in inputs]
            fwd_ms = do_bench(lambda: fn(*xs), warmup=25, rep=100)
            y = fn(*xs)
            g = torch.randn_like(y)

            def fb():
                for t in xs:
                    t.grad = None
                fn(*xs).backward(g)
            fb_ms = do_bench(fb, warmup=25, rep=100)
            line[impl] = (fwd_ms, fb_ms)
        base = line["eager"]
        parts = [f"{k}: fwd {v[0] * 1e3:7.1f}us ({base[0] / v[0]:.2f}x)  f+b {v[1] * 1e3:7.1f}us ({base[1] / v[1]:.2f}x)"
                 for k, v in line.items()]
        gbs = nbytes * 2 / (line.get("triton", base)[0] * 1e-3) / 1e9  # rough: read inputs + write same-size output
        print(f"{label} [{nbytes / 2**20:6.1f} MiB in, triton fwd ~{gbs:5.0f} GB/s]")
        for p in parts:
            print("    " + p)
        rows.append((label.strip(), line))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "bench_kernels.md"), "w") as f:
        impl_names = list(im)
        f.write("| op | " + " | ".join(f"{i} fwd us | {i} f+b us" for i in impl_names) + " |\n")
        f.write("|---|" + "---|---|" * len(impl_names) + "\n")
        for label, line in rows:
            cells = []
            for i in impl_names:
                v = line.get(i)
                cells += [f"{v[0] * 1e3:.1f}", f"{v[1] * 1e3:.1f}"] if v else ["-", "-"]
            f.write(f"| {label} | " + " | ".join(cells) + " |\n")
    print("wrote results/bench_kernels.md")


if __name__ == "__main__":
    main()
