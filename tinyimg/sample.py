"""Sampling helpers + CLI.

  python -m tinyimg.sample --ckpt checkpoints/tiny/ckpt.pt --prompt "a red dragon pokemon" --prompt "a blue bird"
"""
import argparse
import copy
import os

import torch
from PIL import Image

from .diffusion.flow import euler_sample

_VAE = None


def get_vae():
    global _VAE
    if _VAE is None:
        from diffusers import AutoencoderKL
        from .data.prepare import VAE_ID
        _VAE = AutoencoderKL.from_pretrained(VAE_ID, torch_dtype=torch.float16).to("cuda").eval()
    return _VAE


@torch.no_grad()
def decode(latents):
    vae = get_vae()
    x = vae.decode(latents.half() / vae.config.scaling_factor).sample
    return ((x.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()


def save_grid(imgs, path, cols=None):
    n = len(imgs)
    cols = cols or int(n ** 0.5 + 0.999)
    rows = (n + cols - 1) // cols
    h, w = imgs.shape[1:3]
    grid = Image.new("RGB", (cols * w, rows * h))
    for i, im in enumerate(imgs):
        grid.paste(Image.fromarray(im), ((i % cols) * w, (i // cols) * h))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    grid.save(path)


@torch.no_grad()
def generate(model, text, pooled, null_text, null_pooled, cfg, seed=0):
    s = cfg.get("sample", {})
    m = cfg["model"]
    g = torch.Generator(device="cuda").manual_seed(seed)
    was_training = model.training
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lat = euler_sample(model, text, pooled, null_text, null_pooled,
                           (text.shape[0], m["in_ch"], m["latent_size"], m["latent_size"]),
                           steps=s.get("steps", 40), cfg_scale=s.get("cfg_scale", 4.0), shift=s.get("shift", 1.0),
                           generator=g)
    model.train(was_training)
    return lat


@torch.no_grad()
def sample_grid_from_cache(cfg, model, ema, data, path, n=16):
    """Sample with EMA weights using the first n cached captions; saves real|generated rows."""
    ema_model = copy.deepcopy(model)
    ema.copy_to(ema_model)
    idx = torch.arange(min(n, len(data)))
    b = data.get(idx)
    lat = generate(ema_model, b["text"], b["pooled"], data.null_text, data.null_pooled, cfg)
    imgs = decode(torch.cat([b["latents"], lat]))
    save_grid(imgs, path, cols=len(idx))
    with open(path.replace(".png", ".txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(data.captions[i] for i in idx.tolist()))
    del ema_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--prompt", action="append", required=True)
    ap.add_argument("--out", default="samples/out.png")
    ap.add_argument("--n", type=int, default=4, help="images per prompt")
    ap.add_argument("--cfg-scale", type=float, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-ema", action="store_true")
    args = ap.parse_args()

    from transformers import CLIPTextModel, CLIPTokenizer
    from .data.prepare import CLIP_ID, encode_text
    from .engine import apply_global_opts
    from .model.mmdit import build_model

    ck = torch.load(args.ckpt, map_location="cuda", weights_only=False)
    cfg = ck["cfg"]
    cfg.setdefault("sample", {})
    if args.cfg_scale is not None:
        cfg["sample"]["cfg_scale"] = args.cfg_scale
    if args.steps is not None:
        cfg["sample"]["steps"] = args.steps
    apply_global_opts(dict(cfg["opt"], compile=False))
    model = build_model(cfg["model"]).cuda()
    model.load_state_dict(ck["model"])
    if not args.no_ema:
        for p, e in zip(model.parameters(), ck["ema"]):
            p.data.copy_(e)

    tok = CLIPTokenizer.from_pretrained(CLIP_ID)
    clip = CLIPTextModel.from_pretrained(CLIP_ID, torch_dtype=torch.float16).cuda().eval()
    tl = cfg["data"].get("text_len", 77)
    prompts = [p for p in args.prompt for _ in range(args.n)]
    t, p = encode_text(tok, clip, prompts, "cuda")
    nt, npool = encode_text(tok, clip, [""], "cuda")
    text = torch.from_numpy(t[:, :tl]).cuda()
    pooled = torch.from_numpy(p).cuda()
    lat = generate(model, text, pooled, torch.from_numpy(nt[0, :tl]).cuda(), torch.from_numpy(npool[0]).cuda(),
                   cfg, seed=args.seed)
    save_grid(decode(lat), args.out, cols=args.n)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
