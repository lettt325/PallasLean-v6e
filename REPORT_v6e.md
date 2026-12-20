# PallasLean-v6e Verification Report (Target: TPU v6e (TPU v6e))

Portable zero-external-repo suite (`examples/portable_v6e_suite.py`), scoped VMEM limit `64 MiB` (physical `128 MiB`, SMEM `1024 KiB`, accumulators `0`), 56.9 s total.

- **Obligation counts**: `{"PROVED": 274, "N/A": 15, "WARN": 1, "FAILED": 8}`
- **Lean 4 certificate check** (`PallasLean/Certificates.lean`): **PROVED** (11.3 s)
- **Level D hardware model**: `ue=7.71e-06`, `ue2=2.22e-07`, `u_div=3.05e-07`, `rsqrt_u=1.58e-07` (TPU-measured (results_v6e.json, TPU v6 lite))

## Mosaic MLIR Memory & Hardware Profile

| kernel | Mosaic `@fn` | VMEM (KiB) | scoped limit | fits scoped | fits physical | SMEM (B) | accum? | f32->bf16 |
|---|---|---:|---:|---|---|---:|---|---:|
| `v6e.kv_page_write` | `@v6e_kv_page_write` | 128.0 | 64 MiB | YES | YES | 64 | no | 0 |
| `v6e.kv_page_write[unused_input_warn]` | `@v6e_kv_page_write_warn` | 192.0 | 64 MiB | YES | YES | 64 | no | 0 |
| `v6e.qk_norm_rope` | `@v6e_qk_norm_rope` | 833.0 | 64 MiB | YES | YES | 0 | no | 2 |
| `v6e.flash_attn[single-step]` | `@v6e_flash_attn_single_step` | 1152.0 | 64 MiB | YES | YES | 0 | no | 2 |
| `v6e.flash_attn[causal,multi-block]` | `@v6e_flash_attn_bq128` | 448.0 | 64 MiB | YES | YES | 0 | no | 1 |
| `v6e.flash_attn[causal,odd_block_q=129]` | `@v6e_flash_attn_bq129` | 468.0 | 64 MiB | YES | YES | 0 | no | 1 |
| `v6e.flash_attn[causal,ab_oob]` | `@v6e_flash_attn_ab_oob` | 576.0 | 64 MiB | YES | YES | 0 | no | 1 |
| `v6e.ragged_mqa[requires_len>=256]` | `@v6e_ragged_mqa` | 288.0 | 64 MiB | YES | YES | 32 | no | 0 |
| `v6e.ragged_mqa[weak_requires_len>=0]` | `@v6e_ragged_mqa` | 288.0 | 64 MiB | YES | YES | 32 | no | 0 |
| `v6e.gmm[with_existing_out]` | `@v6e_gmm_with_existing_out` | 448.0 | 64 MiB | YES | YES | 64 | no | 0 |
| `v6e.gmm[no_existing_out]` | `@v6e_gmm_no_existing_out` | 320.0 | 64 MiB | YES | YES | 64 | no | 0 |
| `v6e.gmm[quant_midrun_reset]` | `@v6e_gmm_quant_midrun_reset` | 456.0 | 64 MiB | YES | YES | 64 | no | 0 |
| `v6e.update_kv_cache_dma` | `@v6e_update_kv_cache_dma` | 32.0 | 64 MiB | YES | YES | 32 | no | 0 |
| `v6e.exp2_online_softmax` | `@v6e_exp2_online_softmax` | 576.0 | 64 MiB | YES | YES | 0 | no | 2 |
| `v6e.vmem_overflow_guard` | `@v6e_vmem_overflow_guard` | 81920.0 | 64 MiB | NO | YES | 0 | no | 0 |
| `v6e.vmem_overflow_guard[scoped=96MiB]` | `@v6e_vmem_overflow_guard` | 81920.0 | 96 MiB | YES | YES | 0 | no | 0 |

## Level D: Exact Rational Floating-Point Rounding Bounds

| kernel | requires | f32->bf16 casts | eps (abs) | spec_tol | status |
|---|---|---|---:|---:|---|
| `v6e.flash_attn[single-step]` | \|q\|,\|k\|,\|v\|<=1, kv=1024, d=128, scale=1/8 | `[[128, 1024], [128, 128]]` | 0.008463 | 0.01 | **PROVED** |
| `v6e.flash_attn[causal,multi-block]` | \|q\|,\|k\|,\|v\|<=1, kv=512 (4x128), d=128, scale=1/8 | `[[128, 128]]` | 0.004512 | 0.01 | **PROVED** |
| `v6e.ragged_mqa[requires_len>=256]` | \|q\|<=1/8, \|k\|,\|v\|<=1, T=4096 (16x256), d=128 | `[]` | 0.000867 | 0.001 | **PROVED** |
| `v6e.qk_norm_rope` | \|qkv\|<=1, \|w\|<=1, \|cos_sin\|<=1, rms>=1/2, hd=128 | `[[128, 512], [128, 256]]` | 0.03137 | 0.04 | **PROVED** |
| `v6e.gmm[with_existing_out]` | \|lhs\|<=1, \|rhs\|<=1/16, K=256 (2x128), acc=f32 | `[]` | 0.0001221 | 0.0002 | **PROVED** |
| `v6e.exp2_online_softmax` | \|q\|,\|k\|,\|v\|<=1, kv=512 (4x128), d=128, scale=1/8, exp2+LOG2E+bf16 PV | `[[128, 128], [128, 128]]` | 0.008355 | 0.02 | **PROVED** |

## Level A & Level C Per-Kernel Obligations

### `v6e.kv_page_write`

| status | obligation | detail |
|---|---|---|
| **PROVED** | `in-bounds[pages]` | blocks [16, 1, 1, 1] |
| **PROVED** | `in-bounds[kv]` | blocks [1, 1, 1, 1] |
| **PROVED** | `in-bounds[kv_out]` | blocks [4096, 1, 1, 1] |
| **PROVED** | `prefetch-bounds[0]` | 1 reads |
| **N/A** | `parallel-race[kv_out]` | no parallel dims |
| **N/A** | `contiguity[kv_out]` | unconditional full overwrite: scatter semantics (Lean Pipeline.overwrite_is_scatter) |
| **N/A** | `coverage[kv_out]` | aliased to an input: unvisited blocks keep their value |
| **PROVED** | `termination` | bounded grid [16] |
| **PROVED** | `v6e-mosaic-lower` | TPU v6e TC module @v6e_kv_page_write (vector.load=2, tpu.vector_store=1) |
| **PROVED** | `v6e-vmem-budget` | VMEM 128.0 KiB / 64 MiB scoped (128 MiB physical), SMEM 64 B / 1024 KiB (Lean PallasLean.fitsV6eScopedMemory) |
| **PROVED** | `v6e-no-accumulator` | TPU v6e has 0 dedicated accumulator registers; kernel uses no accumulator memory space |

### `v6e.kv_page_write[unused_input_warn]`

| status | obligation | detail |
|---|---|---|
| **PROVED** | `in-bounds[pages]` | blocks [16, 1, 1, 1] |
| **PROVED** | `in-bounds[kv]` | blocks [4096, 1, 1, 1] |
| **PROVED** | `in-bounds[kv_out]` | blocks [4096, 1, 1, 1] |
| **PROVED** | `prefetch-bounds[0]` | 2 reads |
| **N/A** | `parallel-race[kv_out]` | no parallel dims |
| **N/A** | `contiguity[kv_out]` | unconditional full overwrite: scatter semantics (Lean Pipeline.overwrite_is_scatter) |
| **N/A** | `coverage[kv_out]` | aliased to an input: unvisited blocks keep their value |
| **PROVED** | `termination` | bounded grid [16] |
| **PROVED** | `v6e-mosaic-lower` | TPU v6e TC module @v6e_kv_page_write_warn (vector.load=2, tpu.vector_store=1) |
| **PROVED** | `v6e-vmem-budget` | VMEM 192.0 KiB / 64 MiB scoped (128 MiB physical), SMEM 64 B / 1024 KiB (Lean PallasLean.fitsV6eScopedMemory) |
| **PROVED** | `v6e-no-accumulator` | TPU v6e has 0 dedicated accumulator registers; kernel uses no accumulator memory space |
| **WARN** | `unused-input[kv]` | block is DMA'd HBM->VMEM every step but never read; pass it with memory_space=pl.ANY |

### `v6e.qk_norm_rope`

| status | obligation | detail |
|---|---|---|
| **PROVED** | `in-bounds[qkv]` | blocks [4, 2] |
| **PROVED** | `in-bounds[cos_sin]` | blocks [4, 1] |
| **PROVED** | `in-bounds[q_w]` | blocks [1] |
| **PROVED** | `in-bounds[k_w]` | blocks [1] |
| **PROVED** | `in-bounds[q_out]` | blocks [4, 1] |
| **PROVED** | `in-bounds[k_out]` | blocks [4, 1] |
| **PROVED** | `parallel-race[q_out]` | parallel dims [0] |
| **PROVED** | `parallel-race[k_out]` | parallel dims [0] |
| **N/A** | `contiguity[q_out]` | unconditional full overwrite: scatter semantics (Lean Pipeline.overwrite_is_scatter) |
| **PROVED** | `coverage[q_out]` |  |
| **N/A** | `contiguity[k_out]` | unconditional full overwrite: scatter semantics (Lean Pipeline.overwrite_is_scatter) |
| **PROVED** | `coverage[k_out]` |  |
| **PROVED** | `termination` | bounded grid [4] |
| **PROVED** | `v6e-mosaic-lower` | TPU v6e TC module @v6e_qk_norm_rope (math.rsqrt=6, arith.extf=4, arith.truncf=2, vector.load=6, tpu.vector_store=2) |
| **PROVED** | `v6e-vmem-budget` | VMEM 833.0 KiB / 64 MiB scoped (128 MiB physical), SMEM 0 B / 1024 KiB (Lean PallasLean.fitsV6eScopedMemory) |
| **PROVED** | `v6e-no-accumulator` | TPU v6e has 0 dedicated accumulator registers; kernel uses no accumulator memory space |
| **PROVED** | `C:rmsnorm-rope-exact` | all 4 Q heads, 2 K heads, 128 rows, 64 RoPE pairs match exact RMSNorm+RoPE; V cols >= 768 untouched (Lean RoPERMSNorm) |

### `v6e.flash_attn[single-step]`

| status | obligation | detail |
|---|---|---|
| **PROVED** | `in-bounds[q]` | blocks [1, 2, 8, 1] |
| **PROVED** | `in-bounds[k]` | blocks [1, 2, 1, 1] |
| **PROVED** | `in-bounds[v]` | blocks [1, 2, 1, 1] |
| **PROVED** | `in-bounds[o]` | blocks [1, 2, 8, 1] |
| **PROVED** | `parallel-race[o]` | parallel dims [0, 1] |
| **N/A** | `contiguity[o]` | unconditional full overwrite: scatter semantics (Lean Pipeline.overwrite_is_scatter) |
| **PROVED** | `coverage[o]` |  |
| **PROVED** | `termination` | bounded grid [1, 2, 8] |
| **PROVED** | `v6e-mosaic-lower` | TPU v6e TC module @v6e_flash_attn_single_step (tpu.matmul=2, math.exp=1, arith.truncf=2, vector.load=4, tpu.vector_store=1) |
| **PROVED** | `v6e-vmem-budget` | VMEM 1152.0 KiB / 64 MiB scoped (128 MiB physical), SMEM 0 B / 1024 KiB (Lean PallasLean.fitsV6eScopedMemory) |
| **PROVED** | `v6e-no-accumulator` | TPU v6e has 0 dedicated accumulator registers; kernel uses no accumulator memory space |
| **PROVED** | `C:single-step-scores` | C:score[t=0]=PROVED |
| **PROVED** | `C:single-step-softmax` | exact softmax(S - max(S)) @ V across all 128x128 elements |

### `v6e.flash_attn[causal,multi-block]`

| status | obligation | detail |
|---|---|---|
| **PROVED** | `in-bounds[q]` | blocks [1, 2, 4, 1] |
| **PROVED** | `in-bounds[k]` | blocks [1, 2, 4, 1] |
| **PROVED** | `in-bounds[v]` | blocks [1, 2, 4, 1] |
| **PROVED** | `in-bounds[o]` | blocks [1, 2, 4, 1] |
| **PROVED** | `parallel-race[o]` | parallel dims [0, 1] |
| **PROVED** | `contiguity[o]` |  |
| **PROVED** | `write-at-end[o]` |  |
| **PROVED** | `coverage[o]` |  |
| **PROVED** | `init-at-start[scratch0]` |  |
| **PROVED** | `no-midrun-reset[scratch0]` |  |
| **PROVED** | `init-at-start[scratch1]` |  |
| **PROVED** | `no-midrun-reset[scratch1]` |  |
| **PROVED** | `init-at-start[scratch2]` |  |
| **PROVED** | `no-midrun-reset[scratch2]` |  |
| **PROVED** | `termination` | bounded grid [1, 2, 4, 4] |
| **PROVED** | `v6e-mosaic-lower` | TPU v6e TC module @v6e_flash_attn_bq128 (tpu.matmul=2, math.exp=2, arith.extf=1, arith.truncf=1, vector.load=14, tpu.vector_store=7, scf.if=3) |
| **PROVED** | `v6e-vmem-budget` | VMEM 448.0 KiB / 64 MiB scoped (128 MiB physical), SMEM 0 B / 1024 KiB (Lean PallasLean.fitsV6eScopedMemory) |
| **PROVED** | `v6e-no-accumulator` | TPU v6e has 0 dedicated accumulator registers; kernel uses no accumulator memory space |
| **PROVED** | `C:step[0, 1, 3, 1]` | max + l' + acc' (e) proved across all rows/cols and 128 lanes |
| **PROVED** | `C:step@final[0, 1, 3, 3]` | max + l' + acc' (e) proved across all rows/cols and 128 lanes |
| **PROVED** | `C:step@init[0, 1, 3, 0]` | max + l' + acc' (e) proved across all rows/cols and 128 lanes |
| **PROVED** | `C:score[t=0]` | cut == scale*QK^T + mask on every grid point reaching it |
| **PROVED** | `C:skip-sound` | skipped tiles contain no kept (row, col) |

### `v6e.flash_attn[causal,odd_block_q=129]`

| status | obligation | detail |
|---|---|---|
| **PROVED** | `in-bounds[q]` | blocks [1, 1, 1, 1] |
| **PROVED** | `in-bounds[k]` | blocks [1, 1, 2, 1] |
| **PROVED** | `in-bounds[v]` | blocks [1, 1, 2, 1] |
| **PROVED** | `in-bounds[o]` | blocks [1, 1, 1, 1] |
| **PROVED** | `parallel-race[o]` | parallel dims [0, 1] |
| **PROVED** | `contiguity[o]` |  |
| **PROVED** | `write-at-end[o]` |  |
| **PROVED** | `coverage[o]` |  |
| **PROVED** | `init-at-start[scratch0]` |  |
| **PROVED** | `no-midrun-reset[scratch0]` |  |
| **PROVED** | `init-at-start[scratch1]` |  |
| **PROVED** | `no-midrun-reset[scratch1]` |  |
| **PROVED** | `init-at-start[scratch2]` |  |
| **PROVED** | `no-midrun-reset[scratch2]` |  |
| **PROVED** | `termination` | bounded grid [1, 1, 1, 2] |
| **PROVED** | `v6e-mosaic-lower` | TPU v6e TC module @v6e_flash_attn_bq129 (tpu.matmul=2, math.exp=2, arith.extf=1, arith.truncf=1, vector.load=14, tpu.vector_store=7, scf.if=3) |
| **PROVED** | `v6e-vmem-budget` | VMEM 468.0 KiB / 64 MiB scoped (128 MiB physical), SMEM 0 B / 1024 KiB (Lean PallasLean.fitsV6eScopedMemory) |
| **PROVED** | `v6e-no-accumulator` | TPU v6e has 0 dedicated accumulator registers; kernel uses no accumulator memory space |
| **PROVED** | `C:score[t=0]` | cut == scale*QK^T + mask on every grid point reaching it |
| **FAILED** | `C:skip-sound` | a skipped tile contains a kept entry — counterexample `{"grid": [0, 0, 0, 1], "row": 128, "col": 128}` |

### `v6e.flash_attn[causal,ab_oob]`

| status | obligation | detail |
|---|---|---|
| **PROVED** | `in-bounds[q]` | blocks [1, 2, 2, 1] |
| **PROVED** | `in-bounds[k]` | blocks [1, 2, 4, 1] |
| **PROVED** | `in-bounds[v]` | blocks [1, 2, 4, 1] |
| **FAILED** | `in-bounds[ab]` | block index / slice out of range — counterexample `{"grid": [0, 0, 1, 2], "block_index": [0, 0, 2, 0], "num_blocks": [1, 2, 2, 4]}` |
| **PROVED** | `in-bounds[o]` | blocks [1, 2, 2, 1] |
| **PROVED** | `parallel-race[o]` | parallel dims [0, 1] |
| **PROVED** | `contiguity[o]` |  |
| **PROVED** | `write-at-end[o]` |  |
| **PROVED** | `coverage[o]` |  |
| **PROVED** | `init-at-start[scratch0]` |  |
| **PROVED** | `no-midrun-reset[scratch0]` |  |
| **PROVED** | `init-at-start[scratch1]` |  |
| **PROVED** | `no-midrun-reset[scratch1]` |  |
| **PROVED** | `init-at-start[scratch2]` |  |
| **PROVED** | `no-midrun-reset[scratch2]` |  |
| **PROVED** | `termination` | bounded grid [1, 2, 2, 4] |
| **PROVED** | `v6e-mosaic-lower` | TPU v6e TC module @v6e_flash_attn_ab_oob (tpu.matmul=2, math.exp=2, arith.extf=1, arith.truncf=1, vector.load=15, tpu.vector_store=7, scf.if=3) |
| **PROVED** | `v6e-vmem-budget` | VMEM 576.0 KiB / 64 MiB scoped (128 MiB physical), SMEM 0 B / 1024 KiB (Lean PallasLean.fitsV6eScopedMemory) |
| **PROVED** | `v6e-no-accumulator` | TPU v6e has 0 dedicated accumulator registers; kernel uses no accumulator memory space |

### `v6e.ragged_mqa[requires_len>=256]`

| status | obligation | detail |
|---|---|---|
| **PROVED** | `in-bounds[q]` | blocks [8, 1, 1] |
| **PROVED** | `in-bounds[k]` | blocks [8, 16, 1] |
| **PROVED** | `in-bounds[v]` | blocks [8, 16, 1] |
| **PROVED** | `in-bounds[o]` | blocks [8, 1, 1] |
| **PROVED** | `in-bounds[m]` | blocks [8, 1, 1] |
| **PROVED** | `in-bounds[l]` | blocks [8, 1, 1] |
| **PROVED** | `prefetch-bounds[0]` | 4 reads |
| **PROVED** | `parallel-race[o]` | parallel dims [0] |
| **PROVED** | `parallel-race[m]` | parallel dims [0] |
| **PROVED** | `parallel-race[l]` | parallel dims [0] |
| **PROVED** | `contiguity[o]` |  |
| **PROVED** | `init-at-start[o]` |  |
| **PROVED** | `no-midrun-reset[o]` |  |
| **PROVED** | `coverage[o]` |  |
| **PROVED** | `contiguity[m]` |  |
| **PROVED** | `init-at-start[m]` |  |
| **PROVED** | `no-midrun-reset[m]` |  |
| **PROVED** | `coverage[m]` |  |
| **PROVED** | `contiguity[l]` |  |
| **PROVED** | `init-at-start[l]` |  |
| **PROVED** | `no-midrun-reset[l]` |  |
| **PROVED** | `coverage[l]` |  |
| **PROVED** | `termination` | bounded grid [8, 16] |
| **PROVED** | `v6e-mosaic-lower` | TPU v6e TC module @v6e_ragged_mqa (tpu.matmul=2, math.exp=3, arith.extf=2, vector.load=12, tpu.vector_store=6, scf.if=2) |
| **PROVED** | `v6e-vmem-budget` | VMEM 288.0 KiB / 64 MiB scoped (128 MiB physical), SMEM 32 B / 1024 KiB (Lean PallasLean.fitsV6eScopedMemory) |
| **PROVED** | `v6e-no-accumulator` | TPU v6e has 0 dedicated accumulator registers; kernel uses no accumulator memory space |
| **PROVED** | `C:step[3, 5]` | max + l' + acc' (e) proved across all rows/cols and 128 lanes |
| **PROVED** | `C:step@final[3, 15]` | max + l' + acc' (e) proved across all rows/cols and 128 lanes |
| **PROVED** | `C:step@init[3, 0]` | max + l' + acc' (e) proved across all rows/cols and 128 lanes |
| **PROVED** | `C:score[t=0]` | cut == scale*QK^T + mask on every grid point reaching it |
| **PROVED** | `C:skip-sound` | skipped tiles contain no kept (row, col) |

### `v6e.ragged_mqa[weak_requires_len>=0]`

| status | obligation | detail |
|---|---|---|
| **PROVED** | `in-bounds[q]` | blocks [8, 1, 1] |
| **FAILED** | `in-bounds[k]` | block index / slice out of range — counterexample `{"grid": [2, 1], "prefetch0": {"2": 1}, "block_index": [2, -1, 0], "num_blocks": [8, 16, 1]}` |
| **FAILED** | `in-bounds[v]` | block index / slice out of range — counterexample `{"grid": [2, 1], "prefetch0": {"2": 1}, "block_index": [2, -1, 0], "num_blocks": [8, 16, 1]}` |
| **PROVED** | `in-bounds[o]` | blocks [8, 1, 1] |
| **PROVED** | `in-bounds[m]` | blocks [8, 1, 1] |
| **PROVED** | `in-bounds[l]` | blocks [8, 1, 1] |
| **PROVED** | `prefetch-bounds[0]` | 4 reads |
| **PROVED** | `parallel-race[o]` | parallel dims [0] |
| **PROVED** | `parallel-race[m]` | parallel dims [0] |
| **PROVED** | `parallel-race[l]` | parallel dims [0] |
| **PROVED** | `contiguity[o]` |  |
| **PROVED** | `init-at-start[o]` |  |
| **PROVED** | `no-midrun-reset[o]` |  |
| **PROVED** | `coverage[o]` |  |
| **PROVED** | `contiguity[m]` |  |
| **PROVED** | `init-at-start[m]` |  |
| **PROVED** | `no-midrun-reset[m]` |  |
| **PROVED** | `coverage[m]` |  |
| **PROVED** | `contiguity[l]` |  |
| **PROVED** | `init-at-start[l]` |  |
| **PROVED** | `no-midrun-reset[l]` |  |
| **PROVED** | `coverage[l]` |  |
| **PROVED** | `termination` | bounded grid [8, 16] |
| **PROVED** | `v6e-mosaic-lower` | TPU v6e TC module @v6e_ragged_mqa (tpu.matmul=2, math.exp=3, arith.extf=2, vector.load=12, tpu.vector_store=6, scf.if=2) |
| **PROVED** | `v6e-vmem-budget` | VMEM 288.0 KiB / 64 MiB scoped (128 MiB physical), SMEM 32 B / 1024 KiB (Lean PallasLean.fitsV6eScopedMemory) |
| **PROVED** | `v6e-no-accumulator` | TPU v6e has 0 dedicated accumulator registers; kernel uses no accumulator memory space |

### `v6e.gmm[with_existing_out]`

| status | obligation | detail |
|---|---|---|
| **PROVED** | `in-bounds[lhs]` | blocks [2, 2] |
| **PROVED** | `in-bounds[rhs]` | blocks [4, 2, 2] |
| **PROVED** | `in-bounds[existing_out]` | blocks [2, 2] |
| **PROVED** | `in-bounds[out]` | blocks [2, 2] |
| **PROVED** | `prefetch-bounds[0]` | 2 reads |
| **PROVED** | `prefetch-bounds[1]` | 3 reads |
| **PROVED** | `prefetch-bounds[2]` | 8 reads |
| **PROVED** | `prefetch-bounds[3]` | 2 reads |
| **PROVED** | `parallel-race[out]` | parallel dims [0] |
| **PROVED** | `contiguity[out]` |  |
| **PROVED** | `init-at-start[out]` |  |
| **PROVED** | `no-midrun-reset[out]` |  |
| **N/A** | `coverage[out]` | aliased to an input: unvisited blocks keep their value |
| **PROVED** | `init-at-start[scratch0]` |  |
| **PROVED** | `no-midrun-reset[scratch0]` |  |
| **PROVED** | `termination` | bounded grid [2, dynamic, 2] |
| **PROVED** | `v6e-mosaic-lower` | TPU v6e TC module @v6e_gmm_with_existing_out (tpu.matmul=1, vector.load=10, tpu.vector_store=4, scf.if=3) |
| **PROVED** | `v6e-vmem-budget` | VMEM 448.0 KiB / 64 MiB scoped (128 MiB physical), SMEM 64 B / 1024 KiB (Lean PallasLean.fitsV6eScopedMemory) |
| **PROVED** | `v6e-no-accumulator` | TPU v6e has 0 dedicated accumulator registers; kernel uses no accumulator memory space |
| **PROVED** | `C:gmm-step@init[0, 0, 0]` | BlockSpec maps + k_i=0 zero acc, add LHS@RHS, seed out from existing_out across all 128x128 |
| **PROVED** | `C:gmm-step@final[0, 1, 1]` | BlockSpec maps + k_i=1 update rows in [g_start, g_end) and preserve prior rows across all 128x128 |

### `v6e.gmm[no_existing_out]`

| status | obligation | detail |
|---|---|---|
| **PROVED** | `in-bounds[lhs]` | blocks [2, 2] |
| **PROVED** | `in-bounds[rhs]` | blocks [4, 2, 2] |
| **PROVED** | `in-bounds[out]` | blocks [2, 2] |
| **PROVED** | `prefetch-bounds[0]` | 2 reads |
| **PROVED** | `prefetch-bounds[1]` | 3 reads |
| **PROVED** | `prefetch-bounds[2]` | 3 reads |
| **PROVED** | `prefetch-bounds[3]` | 2 reads |
| **PROVED** | `parallel-race[out]` | parallel dims [0] |
| **PROVED** | `contiguity[out]` |  |
| **FAILED** | `init-at-start[out]` | accumulator read without init at run start — counterexample `{"grid": [0, 0, 0], "pred": [0, 0, 0], "prefetch1": {"0": 1}, "prefetch2": {"0": 0}, "prefetch3": {"0": 0}}` |
| **PROVED** | `no-midrun-reset[out]` |  |
| **FAILED** | `coverage[out]` | output block never written — counterexample `{"block": [1, 0]}` |
| **PROVED** | `init-at-start[scratch0]` |  |
| **PROVED** | `no-midrun-reset[scratch0]` |  |
| **PROVED** | `termination` | bounded grid [2, dynamic, 2] |
| **PROVED** | `v6e-mosaic-lower` | TPU v6e TC module @v6e_gmm_no_existing_out (tpu.matmul=1, vector.load=8, tpu.vector_store=3, scf.if=2) |
| **PROVED** | `v6e-vmem-budget` | VMEM 320.0 KiB / 64 MiB scoped (128 MiB physical), SMEM 64 B / 1024 KiB (Lean PallasLean.fitsV6eScopedMemory) |
| **PROVED** | `v6e-no-accumulator` | TPU v6e has 0 dedicated accumulator registers; kernel uses no accumulator memory space |

### `v6e.gmm[quant_midrun_reset]`

| status | obligation | detail |
|---|---|---|
| **PROVED** | `in-bounds[lhs]` | blocks [2, 4] |
| **PROVED** | `in-bounds[rhs]` | blocks [4, 4, 2] |
| **PROVED** | `in-bounds[rhs_scale]` | blocks [4, 2, 1, 2] |
| **PROVED** | `in-bounds[existing_out]` | blocks [2, 2] |
| **PROVED** | `in-bounds[out]` | blocks [2, 2] |
| **PROVED** | `prefetch-bounds[0]` | 2 reads |
| **PROVED** | `prefetch-bounds[1]` | 4 reads |
| **PROVED** | `prefetch-bounds[2]` | 8 reads |
| **PROVED** | `prefetch-bounds[3]` | 2 reads |
| **PROVED** | `parallel-race[out]` | parallel dims [0] |
| **PROVED** | `contiguity[out]` |  |
| **PROVED** | `init-at-start[out]` |  |
| **FAILED** | `no-midrun-reset[out]` | accumulator re-initialised mid-run — counterexample `{"grid": [0, 4, 1, 0], "pred": [0, 4, 0, 1], "prefetch1": {"0": 0, "4": 2}, "prefetch2": {"0": 0, "3": 0, "4": 1}, "prefetch3": {"0": 0}}` |
| **N/A** | `coverage[out]` | aliased to an input: unvisited blocks keep their value |
| **PROVED** | `init-at-start[scratch0]` |  |
| **PROVED** | `no-midrun-reset[scratch0]` |  |
| **PROVED** | `termination` | bounded grid [2, dynamic, 2, 2] |
| **PROVED** | `v6e-mosaic-lower` | TPU v6e TC module @v6e_gmm_quant_midrun_reset (tpu.matmul=1, vector.load=12, tpu.vector_store=4, scf.if=3) |
| **PROVED** | `v6e-vmem-budget` | VMEM 456.0 KiB / 64 MiB scoped (128 MiB physical), SMEM 64 B / 1024 KiB (Lean PallasLean.fitsV6eScopedMemory) |
| **PROVED** | `v6e-no-accumulator` | TPU v6e has 0 dedicated accumulator registers; kernel uses no accumulator memory space |

### `v6e.update_kv_cache_dma`

| status | obligation | detail |
|---|---|---|
| **PROVED** | `in-bounds[new_kv]` | blocks [1, 1, 1, 1] |
| **PROVED** | `in-bounds[kv_cache]` | blocks [1, 1, 1, 1] |
| **PROVED** | `in-bounds[kv_out]` | blocks [1, 1, 1, 1] |
| **PROVED** | `prefetch-bounds[0]` | 1 reads |
| **N/A** | `parallel-race[kv_out]` | no parallel dims |
| **N/A** | `contiguity[kv_out]` | explicit HBM ref (memory_space=any): no VMEM output pipeline |
| **PROVED** | `write-at-end[kv_out]` | live explicit HBM DMA write (memory_space=any) |
| **N/A** | `coverage[kv_out]` | aliased to an input: unvisited blocks keep their value |
| **PROVED** | `init-at-start[scratch0]` | per-step staging buffer: written before read on every grid step |
| **N/A** | `no-midrun-reset[scratch0]` | per-step staging buffer (not a cross-step accumulator) |
| **PROVED** | `termination` | bounded grid [8], dma_pairs=2 |
| **PROVED** | `dma-bounds` | 8 static+dynamic DMA slice bounds verified |
| **PROVED** | `v6e-mosaic-lower` | TPU v6e TC module @v6e_update_kv_cache_dma (tpu.enqueue_dma=2, tpu.wait_dma=2) |
| **PROVED** | `v6e-vmem-budget` | VMEM 32.0 KiB / 64 MiB scoped (128 MiB physical), SMEM 32 B / 1024 KiB (Lean PallasLean.fitsV6eScopedMemory) |
| **PROVED** | `v6e-no-accumulator` | TPU v6e has 0 dedicated accumulator registers; kernel uses no accumulator memory space |

### `v6e.exp2_online_softmax`

| status | obligation | detail |
|---|---|---|
| **PROVED** | `in-bounds[q]` | blocks [1, 2, 4, 1] |
| **PROVED** | `in-bounds[k]` | blocks [1, 2, 4, 1] |
| **PROVED** | `in-bounds[v]` | blocks [1, 2, 4, 1] |
| **PROVED** | `in-bounds[o]` | blocks [1, 2, 4, 1] |
| **PROVED** | `in-bounds[lse]` | blocks [1, 2, 4, 1] |
| **PROVED** | `parallel-race[o]` | parallel dims [0, 1] |
| **PROVED** | `parallel-race[lse]` | parallel dims [0, 1] |
| **PROVED** | `contiguity[o]` |  |
| **PROVED** | `write-at-end[o]` |  |
| **PROVED** | `coverage[o]` |  |
| **PROVED** | `contiguity[lse]` |  |
| **PROVED** | `write-at-end[lse]` |  |
| **PROVED** | `coverage[lse]` |  |
| **PROVED** | `init-at-start[scratch0]` |  |
| **PROVED** | `no-midrun-reset[scratch0]` |  |
| **PROVED** | `init-at-start[scratch1]` |  |
| **PROVED** | `no-midrun-reset[scratch1]` |  |
| **PROVED** | `init-at-start[scratch2]` |  |
| **PROVED** | `no-midrun-reset[scratch2]` |  |
| **PROVED** | `termination` | bounded grid [1, 2, 4, 4] |
| **PROVED** | `v6e-mosaic-lower` | TPU v6e TC module @v6e_exp2_online_softmax (tpu.matmul=2, math.exp2=2, arith.truncf=2, vector.load=17, tpu.vector_store=8, scf.if=3) |
| **PROVED** | `v6e-vmem-budget` | VMEM 576.0 KiB / 64 MiB scoped (128 MiB physical), SMEM 0 B / 1024 KiB (Lean PallasLean.fitsV6eScopedMemory) |
| **PROVED** | `v6e-no-accumulator` | TPU v6e has 0 dedicated accumulator registers; kernel uses no accumulator memory space |
| **PROVED** | `C:step@init[0, 1, 3, 0]` | max + l' + acc' (exp2, unnorm) proved across all rows/cols and 128 lanes |
| **PROVED** | `C:step[0, 1, 3, 1]` | max + l' + acc' (exp2, unnorm) proved across all rows/cols and 128 lanes |
| **PROVED** | `C:step@final[0, 1, 3, 3]` | max + l' + acc' (exp2, unnorm) proved across all rows/cols and 128 lanes |
| **PROVED** | `C:score[t=0]` | cut == scale*QK^T + mask on every grid point reaching it |
| **PROVED** | `C:skip-sound` | skipped tiles contain no kept (row, col) |

### `v6e.vmem_overflow_guard`

| status | obligation | detail |
|---|---|---|
| **PROVED** | `in-bounds[x]` | blocks [2, 1] |
| **PROVED** | `in-bounds[o]` | blocks [2, 1] |
| **PROVED** | `parallel-race[o]` | parallel dims [0] |
| **PROVED** | `contiguity[o]` |  |
| **PROVED** | `write-at-end[o]` |  |
| **PROVED** | `coverage[o]` |  |
| **PROVED** | `init-at-start[scratch0]` |  |
| **PROVED** | `no-midrun-reset[scratch0]` |  |
| **PROVED** | `termination` | bounded grid [2, 2] |
| **PROVED** | `v6e-mosaic-lower` | TPU v6e TC module @v6e_vmem_overflow_guard (vector.load=6, tpu.vector_store=3, scf.if=2) |
| **FAILED** | `v6e-vmem-budget` | VMEM 81920.0 KiB / 64 MiB scoped (128 MiB physical), SMEM 0 B / 1024 KiB (Lean PallasLean.fitsV6eScopedMemory) |
| **PROVED** | `v6e-no-accumulator` | TPU v6e has 0 dedicated accumulator registers; kernel uses no accumulator memory space |

### `v6e.vmem_overflow_guard[scoped=96MiB]`

| status | obligation | detail |
|---|---|---|
| **PROVED** | `in-bounds[x]` | blocks [2, 1] |
| **PROVED** | `in-bounds[o]` | blocks [2, 1] |
| **PROVED** | `parallel-race[o]` | parallel dims [0] |
| **PROVED** | `contiguity[o]` |  |
| **PROVED** | `write-at-end[o]` |  |
| **PROVED** | `coverage[o]` |  |
| **PROVED** | `init-at-start[scratch0]` |  |
| **PROVED** | `no-midrun-reset[scratch0]` |  |
| **PROVED** | `termination` | bounded grid [2, 2] |
| **PROVED** | `v6e-mosaic-lower` | TPU v6e TC module @v6e_vmem_overflow_guard (vector.load=6, tpu.vector_store=3, scf.if=2) |
| **PROVED** | `v6e-vmem-budget` | VMEM 81920.0 KiB / 96 MiB scoped (128 MiB physical), SMEM 0 B / 1024 KiB (Lean PallasLean.fitsV6eScopedMemory) |
| **PROVED** | `v6e-no-accumulator` | TPU v6e has 0 dedicated accumulator registers; kernel uses no accumulator memory space |
