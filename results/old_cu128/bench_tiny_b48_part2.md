# tiny_b48_part2

config: configs/tiny.yaml

| run | batch | step ms | img/s | speedup | peak GB | TFLOP/s | MFU* | warmup s | note |
|---|---|---|---|---|---|---|---|---|---|
| 07a_compile_default | 48 | 111.4 | 431 | 1.00x | 2.81 | 13.8 | 45% | 12 | loss 1.133 |
| 07b_compile_max_autotune | 48 | 110.3 | 435 | 1.01x | 2.82 | 13.9 | 46% | 182 | loss 1.131 |
| 08_compile_cudagraphs | 48 | 116.2 | 413 | 0.96x | 2.81 | 13.2 | 47% | 26 | loss 1.133 |
| 09a_ckpt_same_batch | 48 | 143.6 | 334 | 0.78x | 1.99 | 10.7 | 35% | 84 | loss 1.132 |
| 09b_ckpt_2x_batch | 96 | 280.5 | 342 | 0.79x | 3.26 | 10.9 | 36% | 84 | loss 1.135 |
| 09c_no_ckpt_2x_batch | 96 | 218.3 | 440 | 1.02x | 4.92 | 14.1 | 48% | 68 | loss 1.130 |

*MFU relative to a measured 4096^3 bf16 matmul (30.4 TFLOP/s). Speedup is img/s vs the first row.
