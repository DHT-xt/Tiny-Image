# tiny_b48_kernels

config: configs/tiny.yaml

| run | batch | step ms | img/s | speedup | peak GB | TFLOP/s | MFU* | warmup s | note |
|---|---|---|---|---|---|---|---|---|---|
| 10a_eager_torch | 48 | 242.2 | 198 | 1.00x | 3.85 | 6.3 | 23% | 4 | loss 1.135 |
| 10b_eager_triton | 48 | 123.8 | 388 | 1.96x | 2.78 | 12.4 | 42% | 3 | loss 1.134 |
| 10c_eager_cuda | 48 | - | - | - | - | - | - | - | FAILED: CUDA_HOME environment variable is not set. Please set it to your CUDA install ro |
| 10d_eager_triton_flashattn | 48 | 116.2 | 413 | 2.08x | 2.78 | 13.2 | 45% | 4 | loss 1.134 |
| 10e_compile_torch | 48 | 111.4 | 431 | 2.17x | 2.81 | 13.8 | 46% | 10 | loss 1.133 |
| 10f_compile_triton | 48 | 111.3 | 431 | 2.18x | 2.75 | 13.8 | 46% | 27 | loss 1.127 |
| 10g_compile_triton_flashattn | 48 | 113.4 | 423 | 2.14x | 2.74 | 13.5 | 46% | 19 | loss 1.133 |

*MFU relative to a measured 4096^3 bf16 matmul (28.0 TFLOP/s). Speedup is img/s vs the first row.
