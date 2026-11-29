# tiny_b48_kernels

config: configs/tiny.yaml

| run | batch | step ms | img/s | speedup | peak GB | TFLOP/s | MFU* | warmup s | note |
|---|---|---|---|---|---|---|---|---|---|
| 10a_eager_torch | 48 | 236.8 | 203 | 1.00x | 3.86 | 6.5 | 21% | 4 | loss 1.135 |
| 10b_eager_triton | 48 | 122.6 | 392 | 1.93x | 2.78 | 12.5 | 45% | 2 | loss 1.134 |
| 10c_eager_cuda | 48 | 165.5 | 290 | 1.43x | 2.78 | 9.3 | 34% | 4 | loss 1.135 |
| 10c2_compile_cuda | 48 | 116.7 | 411 | 2.03x | 2.74 | 13.1 | 44% | 44 | loss 1.139 |
| 10d_eager_triton_flashattn | 48 | 109.7 | 438 | 2.16x | 2.74 | 14.0 | 50% | 26 | loss 1.106 |
| 10e_compile_torch | 48 | 113.6 | 422 | 2.08x | 2.81 | 13.5 | 44% | 55 | loss 1.108 |
| 10f_compile_triton | 48 | 110.8 | 433 | 2.14x | 2.75 | 13.8 | 46% | 19 | loss 1.111 |
| 10g_compile_triton_flashattn | 48 | 109.6 | 438 | 2.16x | 2.74 | 14.0 | 45% | 6 | loss 1.113 |

*MFU relative to a measured 4096^3 bf16 matmul (30.4 TFLOP/s). Speedup is img/s vs the first row.
