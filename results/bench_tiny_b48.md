# tiny_b48

config: configs/tiny.yaml

| run | batch | step ms | img/s | speedup | peak GB | TFLOP/s | MFU* | warmup s | note |
|---|---|---|---|---|---|---|---|---|---|
| 01_fp32_math | 48 | 447.3 | 107 | 1.00x | 6.27 | 3.4 | 11% | 7 | loss 1.134 |
| 02_tf32 | 48 | 392.2 | 122 | 1.14x | 6.27 | 3.9 | 13% | 6 | loss 1.134 |
| 03_bf16_autocast | 48 | 331.8 | 145 | 1.35x | 5.11 | 4.6 | 15% | 5 | loss 1.135 |
| 04a_sdpa_efficient | 48 | 239.8 | 200 | 1.86x | 3.86 | 6.4 | 21% | 4 | loss 1.135 |
| 04b_sdpa_cudnn | 48 | 235.0 | 204 | 1.90x | 3.87 | 6.5 | 22% | 4 | loss 1.135 |
| 04c_sdpa_flash | 48 | - | - | - | - | - | - | - | FAILED: No available kernel. Aborting execution. |
| 05a_adamw_foreach | 48 | 245.5 | 196 | 1.82x | 3.86 | 6.2 | 21% | 4 | loss 1.135 |
| 05b_adamw_fused | 48 | 229.3 | 209 | 1.95x | 3.86 | 6.7 | 22% | 4 | loss 1.135 |
| 06a_text_memmap_prefetch | 48 | 228.9 | 210 | 1.95x | 3.77 | 6.7 | 22% | 4 | loss 1.139 |
| 06b_text_len_32 | 48 | 207.8 | 231 | 2.15x | 3.35 | 6.3 | 22% | 3 | loss 1.137 |
| 07a_compile_default | 48 | 121.9 | 394 | 3.67x | 2.81 | 12.6 | 42% | 11 | loss 1.108 |
| 07b_compile_max_autotune | 48 | 119.6 | 401 | 3.74x | 2.81 | 12.8 | 44% | 173 | loss 1.112 |
| 08_compile_cudagraphs | 48 | 118.4 | 405 | 3.78x | 2.81 | 13.0 | 45% | 32 | loss 1.108 |
| 09a_ckpt_same_batch | 48 | 142.7 | 336 | 3.14x | 1.11 | 10.7 | 35% | 72 | loss 1.138 |
| 09b_ckpt_2x_batch | 96 | 296.8 | 323 | 3.01x | 1.47 | 10.3 | 35% | 82 | loss 1.131 |
| 09c_no_ckpt_2x_batch | 96 | 226.3 | 424 | 3.95x | 4.92 | 13.6 | 47% | 63 | loss 1.119 |

*MFU relative to a measured 4096^3 bf16 matmul (30.3 TFLOP/s). Speedup is img/s vs the first row.
