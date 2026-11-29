"""Training-throughput ladder: each run toggles one more optimization.

  python bench/bench_train.py                       # default ladder on configs/tiny.yaml
  python bench/bench_train.py --only bf16,compile   # subset (substring match on run names)
  python bench/bench_train.py --config configs/small.yaml --tag small
  python bench/bench_train.py --ladder kernels      # custom-kernel comparisons

Each run happens in a fresh subprocess (clean compile caches, allocator, peak-memory stats).
Reports median step time, img/s, peak memory, achieved TFLOP/s and "MFU" relative to a measured
bf16 matmul peak on this GPU (more honest than a datasheet number for a GeForce card).
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

BASE = dict(tf32=False, amp="none", sdpa="math", optimizer="loop", compile=False, backend="torch")

# (name, opt overrides cumulative on top of the previous entry, extra cfg overrides)
LADDERS = {
    "default": [
        ("01_fp32_math", {}, {}),
        ("02_tf32", dict(tf32=True), {}),
        ("03_bf16_autocast", dict(amp="bf16"), {}),
        ("04a_sdpa_efficient", dict(sdpa="efficient"), {}),
        ("04b_sdpa_cudnn", dict(sdpa="cudnn"), {}),
        ("04c_sdpa_flash", dict(sdpa="flash"), {}),
        ("05a_adamw_foreach", dict(sdpa="efficient", optimizer="foreach"), {}),
        ("05b_adamw_fused", dict(optimizer="fused"), {}),
        ("06a_text_memmap_prefetch", {}, {"data.text_on_gpu": False}),
        ("06b_text_len_32", {}, {"data.text_len": 32}),
        ("07a_compile_default", dict(compile="default"), {}),
        ("07b_compile_max_autotune", dict(compile="max-autotune-no-cudagraphs"), {}),
        ("08_compile_cudagraphs", dict(compile="reduce-overhead"), {}),
        ("09a_ckpt_same_batch", dict(compile="default"), {"model.checkpointing": True}),
        ("09b_ckpt_2x_batch", dict(compile="default"), {"model.checkpointing": True, "train.batch_size": "2x"}),
        ("09c_no_ckpt_2x_batch", dict(compile="default"), {"train.batch_size": "2x"}),
    ],
    "kernels": [
        ("10a_eager_torch", dict(tf32=True, amp="bf16", sdpa="efficient", optimizer="fused"), {}),
        ("10b_eager_triton", dict(backend="triton"), {}),
        ("10c_eager_cuda", dict(backend="cuda"), {}),
        ("10c2_compile_cuda", dict(backend="cuda", compile="default"), {}),
        ("10d_eager_triton_flashattn", dict(backend="triton", sdpa="triton"), {}),
        ("10e_compile_torch", dict(backend="torch", sdpa="efficient", compile="default"), {}),
        ("10f_compile_triton", dict(backend="triton", compile="default"), {}),
        ("10g_compile_triton_flashattn", dict(backend="triton", sdpa="triton", compile="default"), {}),
    ],
}


def expand(ladder):
    opt, extra, out = dict(BASE), {}, []
    for name, o, e in ladder:
        opt = {**opt, **o}
        out.append((name, dict(opt), dict(e)))  # extra overrides are NOT cumulative
    return out


# ------------------------------------------------------------------------------------------ child
def measured_matmul_tflops():
    import torch
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    for _ in range(5):
        a @ b
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    s.record()
    for _ in range(50):
        a @ b
    e.record()
    torch.cuda.synchronize()
    return 2 * 4096**3 * 50 / (s.elapsed_time(e) / 1e3) / 1e12


def count_flops(cfg, batch):
    """FLOPs of one forward+backward (matmuls + attention), counted on an eager bf16 model."""
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    from tinyimg.diffusion.flow import flow_loss
    from tinyimg.engine import apply_global_opts
    from tinyimg.model.mmdit import build_model
    apply_global_opts(dict(cfg["opt"], backend="torch", sdpa="math", compile=False))
    m = build_model(dict(cfg["model"], checkpointing=False)).cuda()
    fc = FlopCounterMode(display=False)
    with fc, torch.autocast("cuda", dtype=torch.bfloat16):
        flow_loss(m, batch["latents"], batch["text"], batch["pooled"]).backward()
    del m
    torch.cuda.empty_cache()
    return fc.get_total_flops()


def child(args):
    import torch
    from tinyimg.common import load_config, merged, seed_all
    from tinyimg.data.dataset import LatentData, Loader
    from tinyimg.engine import TrainStep, build

    spec = json.loads(args.spec)
    cfg = load_config(args.config)
    cfg = merged(cfg, opt=spec["opt"])
    if args.batch:
        cfg["train"]["batch_size"] = args.batch
    for k, v in spec["extra"].items():
        sec, key = k.split(".")
        if v == "2x":
            v = cfg[sec][key] * 2
        cfg[sec][key] = v
    seed_all(0)
    dc = cfg["data"]
    data = LatentData(dc["dir"], text_len=dc.get("text_len", 77), text_on_gpu=dc.get("text_on_gpu", "auto"))
    loader = Loader(data, cfg["train"]["batch_size"], seed=0, hflip=True)
    res = dict(name=spec["name"], batch=cfg["train"]["batch_size"], text_len=dc.get("text_len", 77),
               opt=spec["opt"], extra=spec["extra"])
    try:
        flops = count_flops(cfg, next(loader))
        torch.cuda.reset_peak_memory_stats()
        model, optim = build(cfg)
        step = TrainStep(model, optim, cfg, data.null_text, data.null_pooled)
        t0 = time.perf_counter()
        for _ in range(args.warmup):
            loss = step(next(loader))
        torch.cuda.synchronize()
        res["warmup_s"] = time.perf_counter() - t0
        times, losses = [], []
        for _ in range(args.steps):
            b = next(loader)
            s, e = torch.cuda.Event(True), torch.cuda.Event(True)
            s.record()
            loss = step(b)
            e.record()
            losses.append(loss.clone())
            times.append((s, e))
        torch.cuda.synchronize()
        ms = [s.elapsed_time(e) for s, e in times]
        # wall-clock over the timed loop also captures CPU-side overhead / launch gaps
        med = statistics.median(ms)
        peak = measured_matmul_tflops()
        res.update(step_ms=med, step_ms_p10=sorted(ms)[len(ms) // 10], step_ms_p90=sorted(ms)[len(ms) * 9 // 10],
                   img_s=cfg["train"]["batch_size"] / med * 1e3,
                   peak_mem_gb=torch.cuda.max_memory_allocated() / 2**30,
                   gflop_per_step=flops / 1e9, tflops=flops / (med / 1e3) / 1e12,
                   matmul_peak_tflops=peak, mfu=flops / (med / 1e3) / 1e12 / peak,
                   final_loss=torch.stack(losses).float().mean().item(), ok=True)
    except Exception as e:  # noqa: BLE001
        msg = str(e).strip().splitlines()
        res.update(ok=False, error=(msg[0] if msg else repr(e))[:300])
    print("@@RESULT@@" + json.dumps(res), flush=True)


# ------------------------------------------------------------------------------------------ parent
def fmt_table(rows):
    base = next((r for r in rows if r.get("ok")), None)
    lines = ["| run | batch | step ms | img/s | speedup | peak GB | TFLOP/s | MFU* | warmup s | note |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if not r.get("ok"):
            lines.append(f"| {r['name']} | {r.get('batch', '')} | - | - | - | - | - | - | - | FAILED: {r.get('error', '')[:80]} |")
            continue
        sp = r["img_s"] / base["img_s"]
        lines.append(f"| {r['name']} | {r['batch']} | {r['step_ms']:.1f} | {r['img_s']:.0f} | {sp:.2f}x | "
                     f"{r['peak_mem_gb']:.2f} | {r['tflops']:.1f} | {r['mfu'] * 100:.0f}% | {r['warmup_s']:.0f} | "
                     f"loss {r['final_loss']:.3f} |")
    if base:
        lines.append(f"\n*MFU relative to a measured 4096^3 bf16 matmul ({base['matmul_peak_tflops']:.1f} TFLOP/s). "
                     "Speedup is img/s vs the first row.")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tiny.yaml")
    ap.add_argument("--ladder", default="default", choices=list(LADDERS))
    ap.add_argument("--only", default="")
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--tag", default="")
    ap.add_argument("--batch", type=int, default=0, help="override train.batch_size")
    ap.add_argument("--child", action="store_true")
    ap.add_argument("--spec", default="")
    args = ap.parse_args()
    if args.child:
        return child(args)

    runs = expand(LADDERS[args.ladder])
    if args.only:
        keys = args.only.split(",")
        runs = [r for r in runs if any(k in r[0] for k in keys)]
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    tag = args.tag or (os.path.splitext(os.path.basename(args.config))[0] + "_" + args.ladder)
    jl = os.path.join(ROOT, "results", f"bench_{tag}.jsonl")
    rows = []
    for name, opt, extra in runs:
        spec = json.dumps(dict(name=name, opt=opt, extra=extra))
        cmd = [sys.executable, os.path.abspath(__file__), "--child", "--config", args.config, "--spec", spec,
               "--warmup", str(args.warmup), "--steps", str(args.steps), "--batch", str(args.batch)]
        print(f"== {name}  opt={opt} extra={extra}", flush=True)
        p = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
        line = next((l for l in p.stdout.splitlines() if l.startswith("@@RESULT@@")), None)
        if line is None:
            res = dict(name=name, ok=False, error=(p.stderr.strip().splitlines() or ["crashed"])[-1])
        else:
            res = json.loads(line[len("@@RESULT@@"):])
        rows.append(res)
        if res.get("ok"):
            print(f"   {res['step_ms']:.1f} ms  {res['img_s']:.0f} img/s  {res['peak_mem_gb']:.2f} GB  "
                  f"{res['tflops']:.1f} TFLOP/s  loss {res['final_loss']:.3f}", flush=True)
        else:
            print("   FAILED:", res.get("error"), flush=True)
        with open(jl, "a") as f:
            f.write(json.dumps(res) + "\n")
    table = fmt_table(rows)
    md = os.path.join(ROOT, "results", f"bench_{tag}.md")
    with open(md, "w") as f:
        f.write(f"# {tag}\n\nconfig: {args.config}\n\n{table}\n")
    print("\n" + table + f"\n\nwrote {md}")


if __name__ == "__main__":
    main()
