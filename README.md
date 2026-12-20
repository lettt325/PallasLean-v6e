# PallasLean-v6e: Portable Formal Verification of TPU v6e Pallas/Mosaic Kernels in Lean 4

English | [中文 (v7x reference)](README_zh.md)

**PallasLean-v6e** extends [PallasLean](REPORT.md) (migrating [TensorLean](https://tensorlean.ai/)'s *"From Math to Machine, in Minutes"* methodology from NVIDIA PTX to Google Cloud TPU) to **Google Cloud TPU v6e (Trillium, `ChipVersion.TPU_V6E`)** while remaining backward-compatible with **TPU v7x (`TPU7x`)**.

It is **100% portable and self-contained**: zero external sibling repositories (`sglang-torchtpu`, `sglang-jax`, or `maxtext`) are required to run full 4-level formal verification, offline `libtpu` Final LLO compilation, Lean 4 certificate checking, pytest regression tests, or real TPU `v6e-1` / `v6e-8` hardware validation. Optional runners are also included for external open-source repos whenever sibling checkouts exist.

---

## 1. TPU v6e (Trillium) vs. TPU v7x Architecture Model

| Hardware Property | TPU v6e (Trillium, default `--target v6e`) | TPU v7x (`--target v7x`, reference) | Formalized In |
|---|---|---|---|
| **Chip Version / Gen** | `ChipVersion.TPU_V6E` (Gen 6) | `ChipVersion.TPU_7X` (Gen 7) | `tpuverify.arch.TPU_V6E` / `PallasLean/Spec.lean` |
| **VREG Geometry** | $8 \times 128$ (sublane $\times$ lane) | $8 \times 128$ (sublane $\times$ lane) | `PallasLean/CausalSkip.lean` (`gcd(bq, bk) > 1`) |
| **MXUs per TensorCore** | Dual $256 \times 256$ BF16/FP8/INT8 | Dual $256 \times 256$ BF16/FP8 | `STree.err_bound` (`PallasLean/Rounding.lean`) |
| **Dedicated Accumulators** | **0** (`v6e-no-accumulator` enforced) | **128** | `tpuverify.obligations` + `tpuverify.mosaic` |
| **Physical VMEM** | **128 MiB** (`134,217,728 B`) | **64 MiB** (`67,108,864 B`) | `PallasLean.fitsV6eMemory` / `fitsV7xMemory` |
| **Default XLA Scoped VMEM** | **64 MiB** (`--xla_tpu_scoped_vmem_limit_kib=65536`; raisable to 96–112 MiB on v6e) | **64 MiB** | `PallasLean.fitsV6eScopedMemory` |
| **SMEM / HBM** | **1 MiB** SMEM / **32 GiB** HBM2e per chip | **1 MiB** SMEM / **96 GiB** HBM per TensorCore (**192 GiB** per 2-TC chip) | `tpuverify.arch` |
| **EUP & FTZ Arithmetic** | `exp`, `exp2` (`LOG2E`), `rsqrt`, reciprocal `div`, subnormal FTZ ($\eta = 2^{-126}$) | `exp`, `rsqrt`, `div`, subnormal FTZ ($\eta = 2^{-126}$) | `ExpModel`, `Exp2Model`, `DivModel` (`Rounding.lean`) |
| **Offline AOT Topology** | `v6e=1x1` (1-chip) or `v6e:2x4` (`v6e-8`) | `tpu7x:2x2x1` | `validate/aot_compile_v6e.py` |

Why TPU Pallas verification differs from GPU PTX:
* **Pallas Output-Buffer No-Reload Rule (`PallasLean/Pipeline.lean`)**: Pallas never reloads an output block from HBM into VMEM on block-index change—it only flushes VMEM $\to$ HBM. Reading `out[...]` before initializing it at run start, resetting it mid-run, or revisiting a block non-contiguously silently corrupts output with stale VMEM contents.
* **Sublane Geometry & Causal Skipping (`PallasLean/CausalSkip.lean`)**: Strict causal tile skipping `(r+1)*bq - 1 > c*bk` is sound *iff* $\gcd(b_q, b_k) > 1$ (guaranteed when $8 \mid b_q$ and $8 \mid b_k$); coprime block sizes (e.g. `block_q=129, block_k=128`) silently drop diagonal entries.
* **Scoped vs. Physical VMEM (`PallasLean/Spec.lean`)**: On TPU v6e, an 80 MiB kernel fits 128 MiB physical VMEM (`fitsV6eMemory`), fails XLA's default 64 MiB scoped limit (`CompileTimeScopedVmemOom` / `E1001`), and compiles cleanly once `--xla_tpu_scoped_vmem_limit_kib=98304` (96 MiB) is set (`fitsV6eScopedMemory`).

---

## 2. Four-Level Verification + Real LLO Pipeline

```mermaid
flowchart TD
    Src["Pallas TPU v6e Kernel<br/>(portable_v6e_suite / custom kernel)"] --> Extract["tpuverify.extract + tpuverify.mosaic<br/>(tpu_v6e_context: 8x128 VPU, Dual 256x256 MXU,<br/>64 MiB scoped / 128 MiB physical VMEM, 0 accum)"]
    Spec["5-Tuple KernelSpec<br/>(spec_math, spec_mut, spec_layout, spec_tol, requires)"] --> LevelA
    Spec --> LevelC
    Spec --> LevelD

    Extract --> LevelA["Level A: Z3 Pipeline, DMA & Mosaic Verifier<br/>in-bounds, prefetch-bounds, parallel-race, contiguity,<br/>init-at-start, no-midrun-reset, write-at-end, coverage,<br/>termination, dma-bounds, v6e-mosaic-lower,<br/>v6e-vmem-budget, v6e-no-accumulator"]
    Extract --> LevelC["Level C: SymPy + Z3 Algebraic Verifier<br/>Semiring step recurrence (m, l, acc), score & mask,<br/>causal/ragged skip soundness, RMSNorm+RoPE, GMM"]
    Extract --> LevelD["Level D: Exact Rational Round-off Verifier<br/>Dtype-chain + STree / ExpModel / Exp2Model / DivModel<br/>(calibrated on real TPU v6e EUP/VPU)"]

    Src --> AOT["Offline libtpu 0.0.50 AOT (CPU host)<br/>validate/aot_compile_v6e.py -> *-final_bundles.txt<br/>+ static-per-bundle-utilization.txt -> llo_verify"]
    Src --> HW["Real TPU v6e-1 / v6e-8 Validation<br/>validate/tpu_validate_v6e.py (--isolated)<br/>EUP/VPU/MXU calibration + FP64 + pmap ICI psum"]
    HW -.->|"load_v6e_calibration()"| LevelD

    LevelA --> CertGen["tpuverify.cert_gen<br/>Generates PallasLean/Certificates.lean"]
    LevelC --> CertGen
    LevelD --> CertGen
    LevelB["Level B: Lean 4 Formal Library (PallasLean/*.lean)<br/>Spec, Recurrence, OnlineSoftmax, Pipeline,<br/>CausalSkip, RoPERMSNorm, GroupedMM, Rounding"] --> CertGen
    CertGen --> Lake["Lean 4 Kernel Check (lake env lean / lake build)"]
```

---

## 3. Portable TPU v6e Suite (`examples/portable_v6e_suite.py`)

All 15 kernels are real, executable JAX/Pallas TPU kernels compatible with `jax 0.12.0.1` and `libtpu 0.0.50`, with **zero external repo imports**:

| # | Kernel | Category | Key Obligations Verified / Caught |
|---|---|---|---|
| 1a | `v6e.kv_page_write` | Positive | Clean scatter (`memory_space=pl.ANY` alias, Lean `overwrite_is_scatter`), 0 warnings |
| 1b | `v6e.kv_page_write[unused_input_warn]` | Warning | Catches `WARN: unused-input[kv]` (redundant HBM $\to$ VMEM DMA) |
| 2 | `v6e.qk_norm_rope` | Positive | Packed QKV per-head RMSNorm + NeoX RoPE, V cols untouched (Levels A + C + D; no `jax 0.12` gather crash) |
| 3a | `v6e.flash_attn[single-step]` | Positive | Dense single-step FlashAttention with bf16 PV cast (Levels A + D `softmax_then_pv`) |
| 3b | `v6e.flash_attn[causal,multi-block]` | Positive | Causal online softmax (`block_q=128, block_k=128`; Levels A + B + C + D `online_normalized`) |
| 4 | `v6e.flash_attn[causal,odd_block_q=129]` | Negative Bug | Catches `FAILED: C:skip-sound` (`row=128, col=128` dropped) + reproduces on real v6e |
| 5 | `v6e.flash_attn[causal,ab_oob]` | Negative Bug | Catches `FAILED: in-bounds[ab]` (speculative `next_q=2 >= 2`) + reproduces on real v6e |
| 6a | `v6e.ragged_mqa[requires_len>=256]` | Positive | Proved under `256 <= lengths[b] <= 4096` (Levels A + B + C + D) |
| 6b | `v6e.ragged_mqa[weak_requires_len>=0]` | Negative Bug | Catches `FAILED: in-bounds[k]/[v]` at block index `-1` + hardware `BoundsCheck` halt |
| 7a | `v6e.gmm[with_existing_out]` | Positive | Grouped MM with `existing_out` init (Levels A + B + C `check_gmm_step` + D `gmm_roundoff`) |
| 7b | `v6e.gmm[no_existing_out]` | Negative Bug | Catches `FAILED: init-at-start[out]` (stale VMEM leak on padded tail rows) |
| 7c | `v6e.gmm[quant_midrun_reset]` | Negative Bug | Catches `FAILED: no-midrun-reset[out]` (`b_i=1, k_i=0` wipes `b_i=0`) |
| 8 | `v6e.update_kv_cache_dma` | Positive | Explicit `memory_space=pl.ANY` + `make_async_copy` (`dma-bounds`, `termination dma_pairs=2`) |
| 9 | `v6e.exp2_online_softmax` | Positive | Hardware EUP `exp2` + `LOG2E` causal online softmax (Level A + Level D `online_exp2_normalized` + LLO `vexp2`) |
| 10 | `v6e.vmem_overflow_guard` | Negative Limit | 80 MiB VMEM: **FAILS** 64 MiB default scoped limit (static + `libtpu` `E1001`), **PASSES** on v6e at 96 MiB (`<= 128 MiB` physical) |

---

## 4. Quick Start

### A. CPU-Only Formal Verification & Lean 4 Certificates (No TPU Required)

```bash
# 1. Build Lean 4 formal theories (PallasLean/*.lean)
PATH="$HOME/.elan/bin:$PATH" lake build

# 2. Run the full 100% portable TPU v6e verification suite (Levels A, B, C, D)
#    Generates PallasLean/Certificates.lean, examples/results_v6e.json, and REPORT_v6e.md
.venv/bin/python examples/run_v6e.py

# 3. Run the comprehensive pytest suite (arch, Mosaic, Levels A/C/D, cert_gen, LLO parser, offline AOT)
.venv/bin/pytest -v tests/test_pallaslean_v6e.py
```

### B. Native `linux/amd64` Offline `libtpu` AOT Compilation & Final LLO Verification (No TPU Required)

Requires `jax` + `jaxlib` + `libtpu` (tested with `jax 0.12.0.1` and `libtpu 0.0.50`) on any `linux/amd64` CPU machine:

```bash
# Compile all portable TPU v6e kernels offline to real TPU v6e Final LLO bundles
# Dumps *-final_bundles.txt, *-final_hlo-static-per-bundle-utilization.txt, and mosaic/*.txt
.venv/bin/python validate/aot_compile_v6e.py --target v6e=1x1 --out validate/aot_v6e_out

# Or target an 8-chip v6e-8 topology:
.venv/bin/python validate/aot_compile_v6e.py --target v6e:2x4 --out validate/aot_v6e_out
```

### C. Real TPU `v6e-1` and `v6e-8` Hardware Validation

Copy the `PallasLean-v6e/` directory to a TPU `v6e-1` or `v6e-8` VM (zero external repos needed!):

```bash
# 1. Run all hardware calibrations (exp, exp2, div, rsqrt, FTZ, 256x256 BF16 MXU),
#    positive kernel FP64 bound checks, negative bug reproductions (isolated per subprocess
#    so hardware BoundsCheck halts never poison later tests), and automatic multi-chip
#    pmap + ICI psum determinism on v6e-8:
python3 validate/tpu_validate_v6e.py --isolated --out validate/results_v6e.json

# 2. Re-run Level D + Lean 4 certificate generation using your real TPU v6e calibration:
python3 examples/run_v6e.py --calibration validate/results_v6e.json
```

For CPU dry-run testing of the validation harness without TPU hardware:

```bash
JAX_PLATFORMS=cpu .venv/bin/python validate/tpu_validate_v6e.py --interpret --skip-oob-halts --out /tmp/dry_v6e.json
```

### D. Optional External Open-Source Repo Runners

```bash
# Legacy external-repo runners (default to --target v6e; also accept --target v7x):
.venv/bin/python examples/run_all.py --target v6e
.venv/bin/python examples/scan_5repos.py --target v6e
```

---

## 5. Portability Checklist

To relocate `PallasLean-v6e/` onto any fresh `linux/amd64` host or Cloud TPU `v6e-1` / `v6e-8` VM:
* **Required files**: `PallasLean/`, `PallasLean.lean`, `lakefile.toml`, `lean-toolchain`, `frontend/tpuverify/`, `examples/portable_v6e_suite.py`, `examples/run_v6e.py`, `validate/aot_compile_v6e.py`, `validate/tpu_validate_v6e.py`, `tests/test_pallaslean_v6e.py`.
* **Python dependencies**: `jax`, `jaxlib`, `numpy`, `z3-solver`, `sympy`, `pytest` (plus `libtpu` for offline AOT or TPU runtime).
* **Lean 4 toolchain (optional for certificate type-checking)**: `elan` + toolchain pinned in `lean-toolchain`. Use `--skip-lean` on TPU VMs without `lake`.
