"""Builds model + optimizer + a single training-step callable from a config.

Shared by train.py and bench/bench_train.py so every optimization flag behaves the same in both.
"""
import contextlib

import torch

from .common import amp_dtype
from .diffusion.flow import apply_cfg_dropout, flow_loss
from .model import layers as L
from .model.mmdit import build_model


def apply_global_opts(opt: dict):
    tf32 = bool(opt.get("tf32", False))
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    torch.set_float32_matmul_precision("high" if tf32 else "highest")
    L.set_backend(opt.get("backend", "torch"))
    L.set_attention(opt.get("sdpa", "auto"))


def build(cfg: dict, device="cuda"):
    opt = cfg["opt"]
    tr = cfg["train"]
    apply_global_opts(opt)
    model = build_model(cfg["model"]).to(device)
    kw = dict(lr=tr["lr"], betas=(0.9, 0.99), weight_decay=tr.get("wd", 0.0), eps=1e-8)
    fused = opt.get("optimizer", "fused")
    if fused == "fused":
        kw["fused"] = True
    elif fused == "foreach":
        kw["foreach"] = True
    else:
        kw["foreach"] = False
    optim = torch.optim.AdamW(model.parameters(), **kw)
    return model, optim


class TrainStep:
    """One optimizer step. The forward+loss (and its backward) is what torch.compile sees."""

    def __init__(self, model, optim, cfg, null_text, null_pooled):
        self.model, self.optim, self.cfg = model, optim, cfg
        opt, tr = cfg["opt"], cfg["train"]
        self.dtype = amp_dtype(opt.get("amp", "bf16"))
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.dtype == torch.float16)
        self.grad_clip = tr.get("grad_clip", 0.0)
        self.cfg_dropout = tr.get("cfg_dropout", 0.1)
        self.null_text, self.null_pooled = null_text, null_pooled
        self.set_to_none = opt.get("zero_grad_set_to_none", True)

        def loss_fn(x0, text, pooled):
            text, pooled = apply_cfg_dropout(text, pooled, self.null_text, self.null_pooled, self.cfg_dropout)
            return flow_loss(self.model, x0, text, pooled)

        mode = opt.get("compile", False)
        if mode:
            kw = {} if mode is True or mode == "default" else {"mode": mode}
            loss_fn = torch.compile(loss_fn, **kw)
        self.loss_fn = loss_fn

    def autocast(self):
        if self.dtype is None:
            return contextlib.nullcontext()
        return torch.autocast("cuda", dtype=self.dtype)

    def __call__(self, batch):
        self.optim.zero_grad(set_to_none=self.set_to_none)
        with self.autocast():
            loss = self.loss_fn(batch["latents"], batch["text"], batch["pooled"])
        self.scaler.scale(loss).backward()
        if self.grad_clip:
            self.scaler.unscale_(self.optim)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip,
                                           foreach=True)
        self.scaler.step(self.optim)
        self.scaler.update()
        return loss.detach()


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.params = [p.detach().clone().float() for p in model.parameters()]

    @torch.no_grad()
    def update(self, model):
        torch._foreach_lerp_(self.params, [p.detach().float() for p in model.parameters()], 1 - self.decay)

    @torch.no_grad()
    def copy_to(self, model):
        for e, p in zip(self.params, model.parameters()):
            p.copy_(e)

    def state_dict(self):
        return self.params

    def load_state_dict(self, params):
        for e, p in zip(self.params, params):
            e.copy_(p)
