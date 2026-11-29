"""Rectified flow (SD3 formulation).

x_t = (1 - t) * x0 + t * eps,   model predicts v = eps - x0,   t ~ logit-normal(0, 1).
Sampling integrates dx/dt = v from t=1 (noise) to t=0 (data) with Euler steps.
"""
import torch
import torch.nn.functional as F


def sample_t(n, device, mean=0.0, std=1.0):
    return torch.sigmoid(torch.randn(n, device=device) * std + mean)


def apply_cfg_dropout(text, pooled, null_text, null_pooled, p: float):
    if p <= 0:
        return text, pooled
    drop = torch.rand(text.shape[0], device=text.device) < p
    text = torch.where(drop[:, None, None], null_text.to(text.dtype), text)
    pooled = torch.where(drop[:, None], null_pooled.to(pooled.dtype), pooled)
    return text, pooled


def flow_loss(model, x0, text, pooled):
    t = sample_t(x0.shape[0], x0.device)
    eps = torch.randn_like(x0)
    tt = t[:, None, None, None]
    xt = (1 - tt) * x0 + tt * eps
    v = model(xt, t, text, pooled)
    return F.mse_loss(v.float(), (eps - x0).float())


def shift_t(t, shift: float):
    return shift * t / (1 + (shift - 1) * t)


@torch.no_grad()
def euler_sample(model, text, pooled, null_text, null_pooled, shape, steps=40, cfg_scale=4.0,
                 shift=1.0, generator=None, device="cuda"):
    x = torch.randn(shape, device=device, generator=generator)
    ts = shift_t(torch.linspace(1.0, 0.0, steps + 1, device=device), shift)
    B = shape[0]
    nt = null_text.to(text.dtype).expand(B, *null_text.shape)
    npool = null_pooled.to(pooled.dtype).expand(B, *null_pooled.shape)
    for i in range(steps):
        t, t_next = ts[i], ts[i + 1]
        tb = t.expand(B)
        if cfg_scale != 1.0:
            v = model(torch.cat([x, x]), torch.cat([tb, tb]), torch.cat([text, nt]), torch.cat([pooled, npool]))
            vc, vu = v.float().chunk(2)
            v = vu + cfg_scale * (vc - vu)
        else:
            v = model(x, tb, text, pooled).float()
        x = x + (t_next - t) * v
    return x
