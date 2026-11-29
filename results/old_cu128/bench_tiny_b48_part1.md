# tiny_b48

config: configs/tiny.yaml

| run | batch | step ms | img/s | speedup | peak GB | TFLOP/s | MFU* | warmup s | note |
|---|---|---|---|---|---|---|---|---|---|
| 01_fp32_math | 48 | 428.2 | 112 | 1.00x | 6.27 | 3.6 | 12% | 6 | loss 1.134 |
| 02_tf32 | 48 | 360.8 | 133 | 1.19x | 6.27 | 4.3 | 14% | 6 | loss 1.134 |
| 03_bf16_autocast | 48 | 318.3 | 151 | 1.35x | 5.11 | 4.8 | 16% | 5 | loss 1.135 |
| 04a_sdpa_efficient | 48 | 233.2 | 206 | 1.84x | 3.85 | 6.6 | 21% | 4 | loss 1.135 |
| 04b_sdpa_cudnn | 48 | 233.1 | 206 | 1.84x | 3.86 | 6.6 | 21% | 4 | loss 1.134 |
| 04c_sdpa_flash | 48 | - | - | - | - | - | - | - | FAILED: No available kernel. Aborting execution. |
| 05a_adamw_foreach | 48 | 230.3 | 208 | 1.86x | 3.85 | 6.7 | 22% | 4 | loss 1.135 |
| 05b_adamw_fused | 48 | 222.7 | 215 | 1.92x | 3.85 | 6.9 | 22% | 3 | loss 1.135 |
| 06a_text_memmap_prefetch | 48 | 221.6 | 217 | 1.93x | 3.77 | 6.9 | 22% | 3 | loss 1.139 |
| 06b_text_len_32 | 48 | 202.1 | 237 | 2.12x | 3.35 | 6.5 | 21% | 3 | loss 1.140 |
| 07a_compile_default | 48 | 108.9 | 441 | 3.93x | 2.81 | 14.1 | 46% | 65 | loss 1.133 |
| 07b_compile_max_autotune | 48 | - | - | - | - | - | - | - | FAILED: module 'profile' has no attribute 'run' |
| 08_compile_cudagraphs | 48 | - | - | - | - | - | - | - | FAILED: module 'profile' has no attribute 'run' |
| 09a_ckpt_same_batch | 48 | - | - | - | - | - | - | - | FAILED: module 'profile' has no attribute 'run' |
| 09b_ckpt_2x_batch | 96 | - | - | - | - | - | - | - | FAILED: module 'profile' has no attribute 'run' |
| 09c_no_ckpt_2x_batch | 96 | - | - | - | - | - | - | - | FAILED: module 'profile' has no attribute 'run' |

*MFU relative to a measured 4096^3 bf16 matmul (30.5 TFLOP/s). Speedup is img/s vs the first row.
