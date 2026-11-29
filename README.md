# Tiny-Image

A small SD3-style **MMDiT** (text-to-image, rectified flow) used as a test bench for CUDA training
optimizations. It uses a frozen pretrained SD-VAE and CLIP-L, both run once up front to cache latents
and text states. Only the transformer is trained.

## Setup (Windows, RTX 4060 / sm_89)

```powershell
python -m pip install --user uv
python -m uv sync --python 3.12
.venv\Scripts\python scripts\check_env.py
```

torch comes from the **cu130** index. For the CUDA C++ kernels you also need a **CUDA 13.x Toolkit** (tested
with 13.5). Its major version has to match `torch.version.cuda`; torch only warns about a minor mismatch.
The toolkit and MSVC (`vcvars64.bat`) are found automatically, and the extension is JIT-built on first use
(~50 s, cached in `kernels/cuda/_build`). CUDA 13 needs MSVC's `/Zc:preprocessor`, which the build passes.

## Data

```powershell
.venv\Scripts\python -m tinyimg.data.prepare --dataset reach-vb/pokemon-blip-captions --out data/pokemon
.venv\Scripts\python -m tinyimg.data.prepare --dataset pixparse/cc3m-wds --streaming --limit 30000 --out data/cc3m30k
```

## Train / sample

```powershell
.venv\Scripts\python -m tinyimg.train --config configs/tiny.yaml --overfit 64 --set train.steps=1500
.venv\Scripts\python -m tinyimg.train --config configs/tiny.yaml --set opt.compile=default
.venv\Scripts\python -m tinyimg.sample --ckpt checkpoints/tiny/ckpt.pt --prompt "a drawing of a green dragon"
```

Every optimization is a flag under `opt:` in the config (`amp`, `tf32`, `sdpa`, `optimizer`, `compile`,
`backend`), plus `data.text_len` and `model.checkpointing`.

## Benchmarks

```powershell
.venv\Scripts\python bench\bench_train.py --batch 48            # PyTorch-level ladder -> results/bench_*.md
.venv\Scripts\python bench\bench_train.py --batch 48 --ladder kernels
.venv\Scripts\python bench\bench_kernels.py                     # per-op microbench
.venv\Scripts\python bench\profile.py --set opt.backend=triton  # chrome trace in traces/
.venv\Scripts\python -m pytest tests -q                         # kernels vs reference (fwd + grads)
```

## Layout

- `tinyimg/model/mmdit.py`: the MMDiT. Joint attention over [text; image], adaLN-Zero, QK-RMSNorm, 2D RoPE.
- `tinyimg/model/layers.py`: reference ops plus the `torch | triton | cuda` backend switch and the attention switch.
- `tinyimg/engine.py`: model/optimizer/train-step builder, shared by training and benchmarks.
- `kernels/triton/`: RMSNorm, LN+modulate, gated residual, RoPE, GELU, and FlashAttention (fwd+bwd).
- `kernels/cuda/`: RMSNorm and LN+modulate in CUDA C++ (JIT `cpp_extension`).
