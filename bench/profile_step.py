"""Profile a few training steps -> chrome trace + top-kernel table.

  python bench/profile_step.py --set opt.backend=triton opt.sdpa=triton
  python bench/profile_step.py --set opt.compile=default
Open traces/*.json in chrome://tracing or https://ui.perfetto.dev .
For a system-level view (launch gaps, CPU overhead):  nsys profile -t cuda,nvtx python bench/profile_step.py
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile, schedule  # noqa: E402

from tinyimg.common import load_config  # noqa: E402
from tinyimg.data.dataset import LatentData, Loader  # noqa: E402
from tinyimg.engine import TrainStep, build  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tiny.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    cfg = load_config(os.path.join(ROOT, args.config), args.set)
    dc = cfg["data"]
    data = LatentData(os.path.join(ROOT, dc["dir"]), text_len=dc.get("text_len", 77))
    loader = Loader(data, cfg["train"]["batch_size"])
    model, optim = build(cfg)
    step = TrainStep(model, optim, cfg, data.null_text, data.null_pooled)
    for _ in range(10):
        step(next(loader))
    torch.cuda.synchronize()
    name = args.name or ("_".join(s.replace("opt.", "").replace("=", "-") for s in args.set) or "baseline")
    os.makedirs(os.path.join(ROOT, "traces"), exist_ok=True)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 schedule=schedule(wait=1, warmup=2, active=3), record_shapes=False) as prof:
        for _ in range(6):
            with torch.profiler.record_function("train_step"):
                step(next(loader))
            prof.step()
    torch.cuda.synchronize()
    path = os.path.join(ROOT, "traces", f"{name}.json")
    prof.export_chrome_trace(path)
    ka = prof.key_averages()
    n_kernels = sum(e.count for e in ka if e.device_type == torch.autograd.DeviceType.CUDA) / 3
    print(ka.table(sort_by="cuda_time_total", row_limit=25))
    print(f"~{n_kernels:.0f} CUDA kernel launches per step | trace: {path}")


if __name__ == "__main__":
    main()
