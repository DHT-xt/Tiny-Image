"""Custom kernels vs PyTorch reference: forward output and all input gradients.

  pytest tests -q                 # triton (+ cuda if it builds)
  pytest tests -q -k triton
"""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tinyimg.model import layers as L  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DT = [torch.float32, torch.bfloat16]
TOL = {torch.float32: (2e-5, 2e-4), torch.bfloat16: (2e-2, 2e-2)}  # (atol, rtol)


def backends():
    out = [pytest.param("triton", id="triton")]
    out.append(pytest.param("cuda", id="cuda"))
    return out


def get_impl(name):
    if name == "triton":
        import kernels.triton as k
        return k
    try:
        import kernels.cuda as k
        k.load()
        return k
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"cuda extension unavailable: {str(e).splitlines()[0][:120]}")


def check(fn_ref, fn_new, inputs, dtype, grad_tol_scale=1.0):
    """Run both fns on cloned leaf inputs, compare outputs and grads (random upstream grad)."""
    a = [x.detach().clone().requires_grad_(x.is_floating_point()) for x in inputs]
    b = [x.detach().clone().requires_grad_(x.is_floating_point()) for x in inputs]
    ya, yb = fn_ref(*a), fn_new(*b)
    atol, rtol = TOL[dtype]
    torch.testing.assert_close(yb.float(), ya.float(), atol=atol, rtol=rtol)
    g = torch.randn_like(ya)
    ya.backward(g)
    yb.backward(g)
    for i, (xa, xb) in enumerate(zip(a, b)):
        if xa.grad is None:
            continue
        # parameter grads are sums over many rows -> compare relative to their scale
        scale = xa.grad.float().abs().max().clamp_min(1.0)
        torch.testing.assert_close(xb.grad.float() / scale, xa.grad.float() / scale,
                                   atol=atol * grad_tol_scale, rtol=rtol * grad_tol_scale,
                                   msg=lambda m: f"grad of input {i}: {m}")


@pytest.mark.parametrize("backend", backends())
@pytest.mark.parametrize("dtype", DT)
@pytest.mark.parametrize("shape", [(4, 6, 333, 64), (3, 77, 384), (2, 10, 100)])
def test_rms_norm(backend, dtype, shape):
    k = get_impl(backend)
    x = torch.randn(shape, device="cuda", dtype=dtype)
    w = (1 + 0.1 * torch.randn(shape[-1], device="cuda")).to(dtype)
    check(L.rms_norm_ref, k.rms_norm, [x, w], dtype)


@pytest.mark.parametrize("backend", backends())
@pytest.mark.parametrize("dtype", DT)
@pytest.mark.parametrize("shape", [(4, 256, 384), (3, 77, 512), (2, 33, 100)])
def test_ln_modulate(backend, dtype, shape):
    k = get_impl(backend)
    B, N, D = shape
    x = (torch.randn(shape, device="cuda") * 2 + 0.5).to(dtype)
    mod = torch.randn(B, 6 * D, device="cuda", dtype=dtype) * 0.5
    sh, sc = mod.chunk(6, -1)[0], mod.chunk(6, -1)[1]  # non-contiguous views like in the model

    def ref(x, mod):
        m = mod.chunk(6, -1)
        return L.ln_modulate_ref(x, m[0], m[1])

    def new(x, mod):
        m = mod.chunk(6, -1)
        return k.ln_modulate(x, m[0], m[1])

    check(ref, new, [x, mod], dtype)
    del sh, sc


@pytest.mark.parametrize("dtype", DT)
@pytest.mark.parametrize("shape", [(4, 256, 384), (2, 33, 100)])
def test_gated_residual(dtype, shape):
    k = get_impl("triton")
    B, N, D = shape
    x = torch.randn(shape, device="cuda", dtype=dtype)
    y = torch.randn(shape, device="cuda", dtype=dtype)
    g = torch.randn(B, D, device="cuda", dtype=dtype)
    check(L.gated_residual_ref, k.gated_residual, [x, g, y], dtype)


@pytest.mark.parametrize("dtype", DT)
@pytest.mark.parametrize("hw,dh", [((16, 16), 64), ((8, 4), 32)])
def test_rope(dtype, hw, dh):
    k = get_impl("triton")
    cos, sin = L.rope_2d_tables(*hw, dh)
    cos, sin = cos.cuda(), sin.cuda()
    x = torch.randn(3, 5, hw[0] * hw[1], dh, device="cuda", dtype=dtype)
    check(lambda x: L.rope_ref(x, cos, sin), lambda x: k.rope(x, cos, sin), [x], dtype)


@pytest.mark.parametrize("dtype", DT)
def test_gelu(dtype):
    k = get_impl("triton")
    x = torch.randn(4, 257, 1536, device="cuda", dtype=dtype) * 3
    check(L.gelu_tanh_ref, k.gelu_tanh, [x], dtype)


@pytest.mark.parametrize("L_", [333, 256, 77, 1000])
@pytest.mark.parametrize("dh", [64, 32])
def test_flash_attention(L_, dh):
    from kernels.triton import flash_attention
    q, kk, v = (torch.randn(2, 3, L_, dh, device="cuda", dtype=torch.bfloat16) for _ in range(3))

    def ref(q, k, v):  # fp32 math reference
        return torch.nn.functional.scaled_dot_product_attention(q.float(), k.float(), v.float()).to(q.dtype)

    check(ref, flash_attention, [q, kk, v], torch.bfloat16, grad_tol_scale=2.0)


def test_model_backend_equivalence():
    """Whole MMDiT fwd+bwd: triton backend vs torch backend, same weights."""
    from tinyimg.model.mmdit import MMDiT
    torch.manual_seed(0)
    m = MMDiT(dim=128, depth=3, heads=2).cuda()
    for p in m.parameters():  # break adaLN-zero init so every path carries signal
        p.data.add_(torch.randn_like(p) * 0.02)
    x = torch.randn(2, 4, 32, 32, device="cuda")
    t = torch.rand(2, device="cuda")
    txt = torch.randn(2, 77, 768, device="cuda")
    pooled = torch.randn(2, 768, device="cuda")
    outs, grads = [], []
    for be, attn in [("torch", "math"), ("triton", "triton")]:
        L.set_backend(be)
        L.set_attention(attn)
        m.zero_grad()
        y = m(x, t, txt, pooled)
        y.square().mean().backward()
        outs.append(y.detach())
        grads.append(torch.cat([p.grad.flatten() for p in m.parameters()]))
    L.set_backend("torch")
    L.set_attention("auto")
    torch.testing.assert_close(outs[1], outs[0], atol=2e-3, rtol=2e-3)
    cos = torch.nn.functional.cosine_similarity(grads[0], grads[1], dim=0)
    assert cos > 0.9999, cos


@pytest.mark.parametrize("attn", ["efficient", "triton"])
def test_model_triton_under_compile(attn):
    """Regression: as autograd.Function the Triton ops gave NaNs under torch.compile. As custom ops they must
    match eager torch."""
    import torch._dynamo
    from tinyimg.model.mmdit import MMDiT
    torch.manual_seed(0)
    m = MMDiT(dim=128, depth=3, heads=2).cuda()
    for p in m.parameters():
        p.data.add_(torch.randn_like(p) * 0.02)
    x = torch.randn(2, 4, 32, 32, device="cuda")
    t = torch.rand(2, device="cuda")
    txt = torch.randn(2, 77, 768, device="cuda")
    pooled = torch.randn(2, 768, device="cuda")
    res = []
    for be, at, comp in [("torch", "math", False), ("triton", attn, True)]:
        L.set_backend(be)
        L.set_attention(at)
        torch._dynamo.reset()
        f = torch.compile(m) if comp else m
        m.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = f(x, t, txt, pooled)
        y.float().square().mean().backward()
        res.append((y.float().detach(), torch.cat([p.grad.flatten() for p in m.parameters()])))
    L.set_backend("torch")
    L.set_attention("auto")
    torch._dynamo.reset()
    assert torch.isfinite(res[1][0]).all() and torch.isfinite(res[1][1]).all()
    torch.testing.assert_close(res[1][0], res[0][0], atol=5e-2, rtol=5e-2)
    assert torch.nn.functional.cosine_similarity(res[0][1], res[1][1], dim=0) > 0.999
