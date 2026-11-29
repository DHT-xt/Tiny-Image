"""Train the tiny MMDiT on cached latents.

  python -m tinyimg.train --config configs/tiny.yaml
  python -m tinyimg.train --config configs/tiny.yaml --overfit 64 --set train.steps=2000
  python -m tinyimg.train --config configs/tiny.yaml --set opt.compile=default opt.backend=triton
"""
import argparse
import json
import math
import os
import time

import torch

from .common import load_config, seed_all
from .data.dataset import LatentData, Loader
from .engine import EMA, TrainStep, build


def lr_at(step, tr):
    warm = tr.get("warmup", 0)
    if step < warm:
        return tr["lr"] * (step + 1) / warm
    if tr.get("schedule", "constant") == "cosine":
        p = (step - warm) / max(1, tr["steps"] - warm)
        return tr["lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))
    return tr["lr"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tiny.yaml")
    ap.add_argument("--set", nargs="*", default=[], help="overrides like opt.amp=bf16 train.lr=1e-4")
    ap.add_argument("--overfit", type=int, default=0, help="train on the first N samples only")
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    tr, dc = cfg["train"], cfg["data"]
    seed_all(tr.get("seed", 0))
    out = tr["out"] + (f"_overfit{args.overfit}" if args.overfit else "")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    data = LatentData(dc["dir"], text_len=dc.get("text_len", 77), limit=args.overfit,
                      text_on_gpu=dc.get("text_on_gpu", "auto"))
    loader = Loader(data, tr["batch_size"], seed=tr.get("seed", 0), hflip=dc.get("hflip", False) and not args.overfit)
    model, optim = build(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params: {n_params / 1e6:.1f}M | samples: {len(data)} | text on gpu: {data.text_on_gpu}")
    ema = EMA(model, tr.get("ema", 0.999))
    step0 = 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cuda")
        model.load_state_dict(ck["model"])
        optim.load_state_dict(ck["optim"])
        ema.load_state_dict(ck["ema"])
        step0 = ck["step"]

    step_fn = TrainStep(model, optim, cfg, data.null_text, data.null_pooled)
    log = open(os.path.join(out, "log.jsonl"), "a")
    model.train()
    t_last, losses = time.perf_counter(), []
    for step in range(step0, tr["steps"]):
        for g in optim.param_groups:
            g["lr"] = lr_at(step, tr)
        loss = step_fn(next(loader))
        ema.update(model)
        losses.append(loss.clone())
        if (step + 1) % tr.get("log_every", 50) == 0:
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t_last) / len(losses)
            lv = torch.stack(losses).mean().item()
            rec = dict(step=step + 1, loss=lv, lr=optim.param_groups[0]["lr"], step_ms=dt * 1e3,
                       img_s=tr["batch_size"] / dt, mem_gb=torch.cuda.max_memory_allocated() / 2**30)
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            t_last, losses = time.perf_counter(), []
        last = step + 1 == tr["steps"]
        if (step + 1) % tr.get("save_every", 1000) == 0 or last:
            torch.save(dict(model=model.state_dict(), optim=optim.state_dict(), ema=ema.state_dict(),
                            step=step + 1, cfg=cfg), os.path.join(out, "ckpt.pt"))
        if (step + 1) % tr.get("sample_every", 1000) == 0 or last:
            from .sample import sample_grid_from_cache
            path = os.path.join(out, f"samples_{step + 1:06d}.png")
            sample_grid_from_cache(cfg, model, ema, data, path, n=tr.get("n_samples", 16))
            print("wrote", path, flush=True)
            t_last = time.perf_counter()


if __name__ == "__main__":
    main()
