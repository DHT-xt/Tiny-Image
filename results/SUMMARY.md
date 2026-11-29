# Training optimization results: tiny MMDiT (34M params) on an RTX 4060 8 GB

Setup: batch 48, 256 image tokens + 77 text tokens, Windows 11, **torch 2.14.1+cu130**, triton-windows 3.9,
CUDA Toolkit 13.5 for the C++ extension. Median of 40 steps after 15 warmup steps; each row runs in its own process.
MFU is measured against a 4096³ bf16 matmul on this card (~30 TFLOP/s). The first run on torch
2.11+cu128 is kept in `old_cu128/`.

## PyTorch-level ladder (cumulative; speedup vs fp32)

| step | ms/step | img/s | speedup | peak GB | TFLOP/s |
|---|---|---|---|---|---|
| 01 fp32, math attention | 447.3 | 107 | 1.00x | 6.27 | 3.4 |
| 02 + TF32 | 392.2 | 122 | 1.14x | 6.27 | 3.9 |
| 03 + bf16 autocast | 331.8 | 145 | 1.35x | 5.11 | 4.6 |
| 04 + SDPA mem-efficient (cuDNN 235 ms; **flash: not in Windows wheels**) | 239.8 | 200 | 1.86x | 3.86 | 6.4 |
| 05 + fused AdamW (foreach: 245 ms) | 229.3 | 209 | 1.95x | 3.86 | 6.7 |
| 06a text states from memmap + pinned + prefetch thread | 228.9 | 210 | 1.95x | 3.77 | 6.7 |
| 06b text_len 77 -> 32 (exact for causal CLIP; captions are ≤18 tokens) | 207.8 | 231 | 2.15x | 3.35 | 6.3 |
| 07 + torch.compile (default) | 121.9 | 394 | **3.67x** | 2.81 | 12.6 |
| 07b compile max-autotune (173 s warmup) | 119.6 | 401 | 3.74x | 2.81 | 12.8 |
| 08 compile reduce-overhead (CUDA graphs) | 118.4 | 405 | 3.78x | 2.81 | 13.0 |
| 09a + activation checkpointing | 142.7 | 336 | 3.14x | **1.11** | 10.7 |
| 09b checkpointing, batch 96 | 296.8 | 323 | 3.01x | 1.47 | 10.3 |
| 09c no checkpointing, batch 96 | 226.3 | 424 | 3.95x | 4.92 | 13.6 |

## Custom kernels (bf16 + efficient SDPA + fused AdamW, text_len 77; speedup vs eager torch)

| run | ms/step | img/s | speedup | peak GB |
|---|---|---|---|---|
| eager, torch ops | 236.8 | 203 | 1.00x | 3.86 |
| eager, Triton norm/modulate/rope/gelu/residual | 122.6 | 392 | 1.93x | 2.78 |
| eager, CUDA C++ norm + modulate (rest falls back to eager torch) | 165.5 | 290 | 1.43x | 2.78 |
| eager, Triton ops + Triton FlashAttention | **109.7** | **438** | **2.16x** | 2.74 |
| compile, torch ops | 113.6 | 422 | 2.08x | 2.81 |
| compile, CUDA C++ ops | 116.7 | 411 | 2.03x | 2.74 |
| compile, Triton ops | 110.8 | 433 | 2.14x | 2.75 |
| compile, Triton ops + FlashAttention | 109.6 | 438 | 2.16x | 2.74 |

The per-op microbench (`bench_kernels.md`) shows Triton and CUDA C++ within 3-8% of each other and of
Inductor, all near the 4060's 272 GB/s DRAM bandwidth. FlashAttention fwd+bwd is 1.2x faster than the
mem-efficient SDPA.

Numerical check: 400 training steps with the same seed give the same loss curve (1.78 -> 0.73, within ~1%)
for eager torch, eager Triton+flash, compile torch and compile Triton+flash. The `loss` column in the
`bench_*.md` tables averages only 40 steps and moves by a few % with RNG, so it is noise.

## Takeaways
- **Eager mode is bound by elementwise/norm ops, not matmuls.** bf16 alone gives only 1.17x because
  the memory-bound LayerNorm/modulate/RoPE/QK-norm dominate. Fusing them, by hand or with Inductor,
  roughly halves the step.
- **Hand-written Triton + FlashAttention in eager is the fastest config (109.7 ms)**, tied with compile
  plus the same kernels, and it needs no compile time.
- **CUDA C++ vs Triton:** same speed per op (both bandwidth-bound), but Triton was far less code to cover
  every op, including backward. The eager CUDA row is slower only because RoPE/GELU/residual weren't
  ported and fall back to eager torch. That's coverage, not kernel quality.
- **torch 2.11 -> 2.14:** compile got ~9% slower on this model (111 -> 122 ms), CUDA graphs went from
  a small loss to a small gain, and checkpointing memory dropped from 1.99 to 1.11 GB. Benchmark
  numbers depend on the torch version.
- Pitfalls found: (1) Triton kernels wrapped in `autograd.Function` gave **NaNs under torch.compile**,
  because dynamo traces into the launches and its mutation analysis fails on runtime-bounded loops;
  registering them as `torch.library.custom_op` fixes it (`kernels/triton/ops.py`, test
  `test_model_triton_under_compile`). (2) Under Inductor, Python float args reach Triton kernels as fp64.
  (3) CUDA 13 + MSVC needs `/Zc:preprocessor`, and nvcc's major version must match torch's CUDA.
