# PallasLean-v6e Comprehensive Bug Audit Report

> **Purpose**: Authoritative, fix-ready bug catalogue for downstream engineering agents tasked with resolving soundness, formal-verification, mathematical, compiler-analysis, and runtime bugs across `PallasLean-v6e`.
> **Repository**: `/root/PallasLean-v6e`
> **Audited Commit**: `98f485d` (`Initial release: PallasLean-v6e formal verification toolkit for TPU v6e`) on branch `main`
> **Audit Date**: 2026-12-19

---

## 1. Audit Provenance, `agy` Session IDs, & Verification References

### 1.1 `agy` Sessions & Sub-Agent Transcripts

Future agents can inspect the complete tool traces, intermediate derivations, and exact commands run during this audit via the `agy` conversation IDs and local transcript logs below. Start with `transcript.jsonl` (compact) and read specific lines of `transcript_full.jsonl` when `truncated_fields` is present.

| Role | Agent Type | `agy` Session / Conversation ID | Conversation URI | Scope & Artifacts | Local Transcript Paths |
|---|---|---|---|---|---|
| **Coordinator & Empirical Verifier (Main Session)** | Primary (`Gemini Carbon (High)`) | `d832a528-4cfc-4831-88e3-89a74a1d9eee` | `conversation://d832a528-4cfc-4831-88e3-89a74a1d9eee` | Full repository read, Google Cloud TPU v6e/v7x docs & `jax._src.tpu_info` / `jax._src.pallas.mosaic.lowering` reference cross-checks, sub-agent coordination, live Mosaic MLIR dumps, and end-to-end Python/JAX/Z3/SymPy counterexample execution. | Compact: `/root/.gemini/antigravity-cli/brain/d832a528-4cfc-4831-88e3-89a74a1d9eee/.system_generated/logs/transcript.jsonl`<br>Full: `/root/.gemini/antigravity-cli/brain/d832a528-4cfc-4831-88e3-89a74a1d9eee/.system_generated/logs/transcript_full.jsonl` |
| **Sub-Agent 1: `Static Verifier & Compiler Auditor`** | `research` | `d1b906a5-3325-426f-92a6-f1ebd0307078` | `conversation://d1b906a5-3325-426f-92a6-f1ebd0307078` | Exhaustive line-by-line audit & live reproducers across `frontend/tpuverify/{extract,obligations,interp,z3dom,symdom,level_c,mosaic,llo_verify,loader}.py`, `examples/*.py`, `validate/*.py`, `validate/*.sh`, and `probe/*.py`. | Compact: `/root/.gemini/antigravity-cli/brain/d1b906a5-3325-426f-92a6-f1ebd0307078/.system_generated/logs/transcript.jsonl`<br>Full: `/root/.gemini/antigravity-cli/brain/d1b906a5-3325-426f-92a6-f1ebd0307078/.system_generated/logs/transcript_full.jsonl` |
| **Sub-Agent 2: `Formal Math & Numerical Roundoff Auditor`** | `research` | `e338f34b-6738-47a8-851e-e9c867ee6e42` | `conversation://e338f34b-6738-47a8-851e-e9c867ee6e42` | Exhaustive mathematical, floating-point round-off, and formal proof audit across `PallasLean/*.lean`, `frontend/tpuverify/{roundoff,cert_gen}.py`, `examples/{portable_v6e_suite,run_v6e,run_all}.py`, and `validate/{tpu_validate_v6e,aot_compile_v6e}.py`. | Compact: `/root/.gemini/antigravity-cli/brain/e338f34b-6738-47a8-851e-e9c867ee6e42/.system_generated/logs/transcript.jsonl`<br>Full: `/root/.gemini/antigravity-cli/brain/e338f34b-6738-47a8-851e-e9c867ee6e42/.system_generated/logs/transcript_full.jsonl` |

### 1.2 Authoritative References & Environment Cross-Checked

1. **JAX / Pallas / Mosaic TPU Source Code (`jax 0.12.1` / `jaxlib 0.12.1`)**:
   - `jax._src.tpu_info` (`ChipVersion`, `TpuInfo`, `_get_tpu_info_impl`, `infer_tiling`, `@jax_util.cache`)
   - `jax._src.pallas.core` (`Blocked`, `Squeezed`, `Element`, `BoundedSlice`, `BlockMapping`, `index_map_out_tree`)
   - `jax._src.pallas.mosaic.lowering` (`_dot_general_lowering_rule` precision lowering: `Precision.DEFAULT -> None` 1-pass BF16 MXU vs `Precision.HIGH -> bf16x3` vs `Precision.HIGHEST -> fp32`, and grid-free `grid=()` single-buffering)
2. **Official Google Cloud TPU Documentation**:
   - TPU v6e (Trillium): 1 TensorCore/chip, dual $256 \times 256$ MXUs, 128 MiB physical VMEM, 1 MiB SMEM, 32 GB HBM3 (31.25 GiB usable), 0 dedicated accumulators.
   - TPU v7x (Ironwood): 2 independent TensorCores/chip (no Megacore), **192 GiB (206 GB) HBM3E per chip** (**96 GiB / 103 GB per TensorCore**), 64 MiB VMEM per TensorCore, 128 accumulators.
3. **Committed TPU Silicon & Offline `libtpu 0.0.50` Artifacts**:
   - `validate/results_v6e.json` (real TPU v6e-8 `TPU v6 lite` measurements)
   - `validate/results_v6e1.json` (real TPU v6e-1 measurements with nested `"checks"` schema)
   - `validate/results.json` (real TPU v7x `TPU7x` measurements)
   - `validate/isolated_repro_results.json` (TPU v7x isolated reproducer run)
   - `validate/aot_v6e_out/aot_v6e_results.json` (offline `libtpu 0.0.50` Final LLO bundle dumps)
   - `examples/scan_5repos_results.json` (5-repo sweep trace failures)
4. **Formal & Numerical Standards**:
   - IEEE-754 `binary32` ($u_{32} = 2^{-24}$, min normal $\eta_{32} = 2^{-126}$) & `bfloat16` ($u_{\text{bf16}} = 2^{-8}$, min normal $\eta_{\text{bf16}} = 2^{-126}$) with TPU subnormal Flush-to-Zero (FTZ), Higham's *Accuracy and Stability of Numerical Algorithms*, and Lean 4 (`v4.37.0-rc1`) / Mathlib real division & semiring semantics.
5. **Host Environment Note for Fixing Agents**:
   - This Ubuntu Linux server has **7.8 GiB RAM and 0 B swap** (`4` CPU cores). Run `uv run` / `pytest` / `lake build` sequentially (never launch multiple heavy JAX/Z3/Lean compilations concurrently) to prevent OOM reboots.

---

## 2. Executive Summary & Master Index of All 45 Bugs

| ID | Severity | Component / Files | Impact Category | Summary |
|---|---|---|---|---|
| `BUG-S01` | **CRITICAL** | `examples/portable_v6e_suite.py`, `examples/kernels.py`, `examples/scan_5repos.py` | Bug in "PROVED" Kernel | `v6e.gmm[with_existing_out]` omits `input_output_aliases`, returning `NaN`/uninitialized HBM on unvisited M-tiles; hidden by contradictory `_gmm_requires`. |
| `BUG-D01` | **CRITICAL SOUNDNESS** | `frontend/tpuverify/roundoff.py`, `examples/portable_v6e_suite.py`, `examples/run_v6e.py`, `examples/run_all.py` | Unsound Bound (36× violation) | Implicit TPU v6e BF16 MXU truncation (`Precision.DEFAULT`) missed by `dtype_chain`; valid inputs exceed proved `eps_abs` & `spec_tol` in `ragged_mqa` (36×) and `flash_attn[causal,multi-block]`. |
| `BUG-D02` | **CRITICAL SOUNDNESS** | `frontend/tpuverify/roundoff.py`, `examples/portable_v6e_suite.py`, `examples/run_v6e.py`, `validate/tpu_validate_v6e.py` | Unsound Bound (4×–235×) | `qk_norm_rope_roundoff`: degenerate `|qkv|<=1 ∧ rms>=1` (measure zero), dead `rsqrt_u`, omitted `eps=1e-6`, omitted `bf16` `cos_sin` error, underestimated `e_rope`. |
| `BUG-D03` | **CRITICAL SOUNDNESS** | `frontend/tpuverify/roundoff.py` | False `PROVED` (Negative Bound) | `softmax_then_pv`, `online_normalized`, and `online_exp2_normalized` divide by `(1 - rho_L)` without checking `rho_L < 1`, yielding negative `eps_abs <= spec_tol` (`PROVED`). |
| `BUG-D04` | **HIGH SOUNDNESS** | `frontend/tpuverify/roundoff.py`, `PallasLean/Rounding.lean` | Unsound Bound | `exp_rel`/`exp2_rel`: unchecked $d \le 1.793$ domain, dead `etae`/`etae2` FTZ fields, and unproved relative lemma mismatch with `Rounding.lean`. |
| `BUG-D05` | **HIGH SOUNDNESS** | `frontend/tpuverify/roundoff.py` | Unsound Bound | False `"bf16 x bf16 products are exact in f32"` assumption ignores subnormal FTZ underflow (`bf16` shares `f32`'s $[-126, 127]$ exponent range). |
| `BUG-D06` | **HIGH SOUNDNESS** | `frontend/tpuverify/roundoff.py` | Unsound Bound | `_score_err` underestimates computed score magnitude $|\tilde{s}_j|$ in `rnd(2 * s_abs)` and omits `fl32(scale)` / `fl32(scale * LOG2E)` representation errors. |
| `BUG-D07` | **HIGH SOUNDNESS** | `frontend/tpuverify/roundoff.py` | Unsound Bound (127×) | `_rel_sum` assumes $S \ge 1$, shrinking FTZ floor when `v_abs < 1` and undercounting multi-block FTZ errors across non-maximal blocks. |
| `BUG-D08` | **HIGH SOUNDNESS** | `frontend/tpuverify/roundoff.py`, `examples/run_all.py` | Unsound Bound | `online_normalized` omits final division rounding & ignores `p_cast`; linearizes `+ n_blocks * u32`; `online_exp2_normalized` omits `o * (1/l)` mul rounding & `lse` bound; quantized GMM uses unscaled `gmm_roundoff`. |
| `BUG-D09` | **HIGH SOUNDNESS** | `frontend/tpuverify/roundoff.py`, `examples/run_v6e.py`, `examples/run_all.py`, `validate/tpu_validate_v6e.py` | Unsound Calibration (8×) | Uncalibrated fallback `ExpModel(ue=2^-21)` is 8.08× smaller than real TPU v6e silicon (`64.7 ULPs`); `load_v6e_calibration` silently ignores `results_v6e1.json`; `run_all.py` rounds downward; `div_calibration` tests constant `/ 3.0`. |
| `BUG-D10` | **HIGH SOUNDNESS** | `examples/portable_v6e_suite.py`, `examples/run_v6e.py`, `frontend/tpuverify/cert_gen.py`, `PallasLean/Certificates.lean` | False Lean Hypothesis | Finite mask error (`F32_MASK = -2.38e38` vs `-inf`) is omitted, emitting literally false `(hm : |kr - km| <= 0)` over `ℝ`; plus `s + ab + F32_MASK` can overflow to `-inf -> NaN`. |
| `BUG-A01` | **CRITICAL SOUNDNESS** | `frontend/tpuverify/obligations.py` | False `PROVED` | `no-midrun-reset` uses `bp.inits` (`Not(prior_r)`), completely missing mid-run accumulator wipes occurring after any prior read in the body. |
| `BUG-A02` | **CRITICAL SOUNDNESS** | `frontend/tpuverify/obligations.py` | False `PROVED` | Chained/squeezed `NDIndexer` bug in `_covers_full` & `_static_slice_box`: writing 1 of 128 elements proves full initialization (`init-at-start: PROVED`); `written_boxes` ignored inside `@pl.when`. |
| `BUG-A03` | **CRITICAL SOUNDNESS** | `frontend/tpuverify/obligations.py` | False `PROVED` | `body_preds` treats `dma_start` as a full synchronous write/init of `dst` without checking slice coverage or matching `dma_wait`. |
| `BUG-A04` | **CRITICAL SOUNDNESS** | `frontend/tpuverify/obligations.py` | False `PROVED` | Dynamic `make_async_copy` indices & `memory_space=pl.ANY` bypass `in-bounds`, `dma-bounds`, `write-at-end`, and `_coverage` (`i + 99999` OOB passes 100% `PROVED`). |
| `BUG-A05` | **CRITICAL SOUNDNESS** | `frontend/tpuverify/extract.py`, `frontend/tpuverify/obligations.py` | False `PROVED` | `BoundedSlice` `zip`-truncation drops trailing OOB dims; `Element` misses overlapping `parallel-race` & `pad_lo`; `parallel-race` misses cross-core `input_output_aliases` read-write races. |
| `BUG-A06` | **HIGH SOUNDNESS** | `frontend/tpuverify/obligations.py` | False `PROVED` | Lazy `pf_arr` + 0D-only evaluation in `body_preds` misses SMEM `pf_ref[99999]` OOB reads; `j = j.jaxpr` unwraps `ClosedJaxpr` before reading `consts`. |
| `BUG-A07` | **HIGH SOUNDNESS** | `frontend/tpuverify/obligations.py`, `frontend/tpuverify/interp.py` | False `PROVED` | `while` misses `cond_nconsts` offset (shifting effects to wrong refs!), ignores `cond_jaxpr`, assumes $\ge 1$ iteration for `while`/`scan(0)`, and skips/zero-inits `run_scoped` VMEM refs. |
| `BUG-A08` | **HIGH SOUNDNESS** | `frontend/tpuverify/obligations.py` | False `PROVED` | Unproven `1 <= dyn_G <= 65536` assumption (`num_active = 0` in GMM) and brittle `p[:-1]` scratch partition heuristic masking mid-run scratch resets. |
| `BUG-A09` | **HIGH SOUNDNESS** | `frontend/tpuverify/obligations.py` | False `PROVED` | `_check_termination` checks raw syntactic AST count `dma_starts == dma_waits`, missing `cond` branch exclusivity, `scan` trip counts, semaphore identity, and `while` early return. |
| `BUG-C01` | **CRITICAL SOUNDNESS** | `frontend/tpuverify/symdom.py`, `frontend/tpuverify/level_c.py` | False `PROVED` | `SymDom` maps `max` and `min` identically to opaque symbols; replacing `jnp.maximum` with `jnp.minimum` yields 100% `NaN` at runtime while Levels A, C, and D all report `PROVED`. |
| `BUG-C02` | **CRITICAL SOUNDNESS** | `frontend/tpuverify/level_c.py`, `examples/portable_v6e_suite.py`, `examples/level_c_specs.py` | False `PROVED` | Corner-only spot-checking (`h in (0, num_q-1)`, col `0` only in GMM, 2 rows/cols in `check_step`) misses >98% of elements; wiping Q heads 1 & 2 to zero passes `PROVED`. |
| `BUG-C03` | **CRITICAL SOUNDNESS** | `frontend/tpuverify/level_c.py` | False `PROVED` | `check_kimi_attn_res` checks only `dead_syms` non-occurrence at `(0,0)`, never checking the softmax-mixture or RMSNorm formula (constant `0` passes `PROVED`). |
| `BUG-C04` | **HIGH SOUNDNESS** | `examples/run_v6e.py`, `frontend/tpuverify/level_c.py` | Missing Verification | `v6e.exp2_online_softmax` and `v6e.flash_attn[single-step]` have zero Level C checks yet receive Lean tolerance certificates assuming `km = spec`. |
| `BUG-C05` | **HIGH SOUNDNESS** | `frontend/tpuverify/level_c.py` | False `PROVED` | `check_skip` defaults `path = BoolVal(True)` when `cuts == []` (`unsat` -> `C:skip-sound: PROVED`) and ignores `cuts[1:]`. |
| `BUG-C06` | **HIGH SOUNDNESS** | `frontend/tpuverify/level_c.py`, `frontend/tpuverify/interp.py`, `frontend/tpuverify/z3dom.py` | False `PROVED` | `check_scores` `cond_choice=nbr` explores only the single longest `cond` branch; `Z3Dom.eq_index` omits JAX switch clamping. |
| `BUG-C07` | **HIGH SOUNDNESS** | `frontend/tpuverify/level_c.py` | False `PROVED` | `check_step` silently skips final output verification whenever `o1` still holds initial `"junk..."` symbols. |
| `BUG-C08` | **HIGH SOUNDNESS & CRASH** | `frontend/tpuverify/interp.py`, `frontend/tpuverify/z3dom.py`, `frontend/tpuverify/level_c.py` | False `PROVED` / Crash | `Interp._swap` misses symbolic Z3 reads; `Z3Dom` maps `-inf` to free `Real("NEG_INF")`, `integer_pow(x, -1)` to `1`, bitwise/shifts to `RealSort` (crash); `reshape`/`concatenate` crash on symbolic Z3 ints; `level_c.py:233` crashes unpacking 3-tuple `Element` dims. |
| `BUG-B01` | **FORMAL GAP** | `frontend/tpuverify/cert_gen.py`, `PallasLean/Certificates.lean`, `PallasLean/Spec.lean`, `PallasLean/Rounding.lean` | Vacuous Certificate | `tol_cert_*` theorems are disconnected arithmetic tautologies over unconstrained free reals `{kf kr km spec : ℝ}`; `KernelSpec`, `STree`, `RoundModel`, `ExpModel`, etc. are dead code in certificates. |
| `BUG-B02` | **HIGH SOUNDNESS** | `frontend/tpuverify/cert_gen.py`, `PallasLean/Certificates.lean` | Invalid Certificate | `cert_gen.py:70` executes `del results` and emits positive Lean proof certificates for all 5 `FAILED`/hardware-crashing negative-bug kernels. |
| `BUG-B03` | **SPEC / CODE BUG** | `frontend/tpuverify/cert_gen.py`, `PallasLean/Certificates.lean` | Stale / Hardcoded Certs | Hardcoded external-repo `sglang.*`/`maxtext.*` theorems (including absent `kimi_attn_res_decode`) emitted into portable v6e `Certificates.lean`, omitting `exp2_online_softmax` and `update_kv_cache_dma`. |
| `BUG-B04` | **MATH / DOCS BUG** | `README.md`, `examples/portable_v6e_suite.py`, `PallasLean/CausalSkip.lean` | False Math Claim | Claims causal skipping is sound *"iff `8 | bq` and `8 | bk`"*; by Bézout's identity, exact iff condition is `gcd(bq, bk) > 1` (e.g. `bq = bk = 3` is sound). |
| `BUG-B05` | **FORMAL GAP** | `PallasLean/Pipeline.lean` | Incomplete Semantics | `run ... 0` executes 1 step and cannot represent 0-step empty dynamic grids (`num_active = 0` in GMM); `same_block_step` only covers constant `fun _ => b`. |
| `BUG-B06` | **FORMAL GAP** | `PallasLean/OnlineSoftmax.lean` | Junk Division / Gap | `online_softmax_exact` & `kimi_attn_res_exact` rely on Lean `0 / 0 = 0` when all blocks are skipped (TPU produces `NaN`/`±inf`); unchained normalized step; no base-2 `exp2`/`lse` theory. |
| `BUG-B07` | **FORMAL GAP** | `PallasLean/Rounding.lean`, `PallasLean/RoPERMSNorm.lean` | Missing Hypotheses | `ExpModel`/`Exp2Model` omit `0 <= ue, etae`; `RoundModel`/`DivModel` omit overflow bounds; `rmsNormElem_scale_pos` proves only `eps = 0` while kernels use `eps = 1e-6`. |
| `BUG-B08` | **REFERENCE / SPEC BUG** | `README.md`, `frontend/tpuverify/arch.py`, `PallasLean/Spec.lean` | Hardware Spec Error | Confuses TPU v7x per-TensorCore HBM (`96 GiB` / `103 GB`) with per-chip HBM (`192 GiB` / `206 GB` across 2 TensorCores per Ironwood chip). |
| `BUG-M01` | **CRITICAL SOUNDNESS** | `frontend/tpuverify/mosaic.py` | False `PROVED` (GC Aliasing) | `_EXPORT_CACHE` keys by `id(fn)` without retaining `fn`; CPython lambda address reuse after GC returns a 256 KiB kernel's MLIR for an 80 MiB OOM kernel (`v6e-vmem-budget: PROVED`). |
| `BUG-M02` | **IMPLEMENTATION BUG** | `frontend/tpuverify/mosaic.py`, `REPORT_v6e.md` | Always-Zero Metric | `f32_to_bf16_truncs` regex `r"arith\.truncf\b.*?\bf32\s+to\s+vector<[^>]+xbf16>"` never matches `vector<...xf32> to vector<...xbf16>` (`\bf32` fails after `x`), always returning `0`. |
| `BUG-M03` | **HIGH SOUNDNESS** | `frontend/tpuverify/mosaic.py` | False `PROVED` / Bad VMEM | `([^>]+)` misses nested `vector<...>` memrefs (`0 B`); misses aligned `alloca`/`alloc`; ignores `(8, 128)` VREG tile padding (8× undercount -> OOM passes `PROVED`); miscounts `i4`/4-bit/0D-grid/`element_window`; `tpu_context` doesn't invalidate `tpu_info` cache. |
| `BUG-M04` | **IMPLEMENTATION BUG** | `frontend/tpuverify/llo_verify.py`, `validate/aot_v6e_out/aot_v6e_results.json` | Corrupted LLO Counts | `mxu0_ops`/`mxu1_ops` count `vpop.f32.mrf.mxu0/1` (`36+36` vs `mxu_ops=8`); drops lines 2+ of multi-line bundles; doesn't strip `//` comments (`"compiler": 71`); matches `shalt.err` & commented `shalt`; counts `vsyncpa` as `dma_waits`. |
| `BUG-M05` | **IMPLEMENTATION BUG** | `validate/aot_compile_v6e.py`, `validate/aot_v6e_out/aot_v6e_results.json` | Wrong Primary Kernel | Missing `donate_argnums` emits 338-bundle `copy.3.kv_in_ref`, which `_primary_bundle` selects over the actual `v6e_kv_page_write*.1` (66/118 bundles) and `v6e_update_kv_cache_dma.1` (56 bundles) kernels. |
| `BUG-M06` | **IMPLEMENTATION BUG** | `validate/aot_compile_v7x.py` | Broken LLO Parser Call | Globs `*final*.txt` (matching utilization tables) and passes them directly to `parse_final_bundles` instead of `collect_llo_summaries`. |
| `BUG-M07` | **IMPLEMENTATION BUG** | `examples/run_all.py`, `examples/run_v6e.py`, `examples/scan_5repos.py`, `frontend/tpuverify/obligations.py` | Silent Kernel Truncation | `run_all.py:110` puts `return mdl` inside `for mdl in extract(...)`; `run_v6e.py:85` drops `mdls[1:]`; `scan_5repos.py` skips Mosaic/VMEM and status reporting on subkernels `#1+`. |
| `BUG-M08` | **CRASH BUG** | `frontend/tpuverify/loader.py` | Runtime `AttributeError` | `stub_module("a.b.c")` never sets parent attribute `a.b` or `__path__`, breaking `import a.b.c; a.b.c.x`; `load_file` leaks half-initialized modules on failure. |
| `BUG-M09` | **IMPLEMENTATION & CRASH** | `validate/{tpu_validate,repro_bugs_isolated,repro_bug2_bug4_sharp}.py`, `validate/run_local_libtpu_docker.sh`, `probe/{prims,jaxpr_probe}.py`, `.github/workflows/lean_action_ci.yml` | Broken Repros / CI | `tpu_validate.py` & `repro_bugs_isolated.py` assert `got_mean == 10.0` on `gs=[64,64,64,64]` (where `got_mean == 133.0`, yielding `bug_reproduced: false`); hardcoded `/tmp/tpu_logs/tl`; missing `tuned_block_sizes.py`; `probe/prims.py` crashes on `v.jaxpr`; CI uses non-existent `actions/checkout@v7` & runs no Python tests. |

---

## 3. Detailed Bug Specifications, Proofs, Reproducers, & Fix Guidance

### Group S — Positive Suite Kernel Bug

#### `BUG-S01` [CRITICAL] Real Uninitialized-HBM Bug in "PROVED" Positive Kernel `v6e.gmm[with_existing_out]`, Hidden by Artificial `_gmm_requires`
* **Files & Lines**:
  - `examples/portable_v6e_suite.py:868-962` (`gmm_fn`, `_gmm_requires`)
  - `examples/kernels.py:144-165` (`megablox_gmm` `requires`)
  - `examples/scan_5repos.py:218-226` (`gmm_req`)
  - `frontend/tpuverify/level_c.py:421-448` (`check_gmm_step`)
  - `validate/tpu_validate_v6e.py:401-411` (`gmm_with_existing_out_bound`)
* **Detailed Root Cause**:
  1. In `gmm_fn` (`portable_v6e_suite.py:928-947`), when `existing_out` is passed, `pl.pallas_call` **never sets `input_output_aliases`** aliasing `existing_out` to `out`. XLA allocates a fresh, uninitialized HBM output buffer, and `_init_out` (`out_ref[...] = ex_ref[...]`) executes **only** on M-tiles visited by `grid_id in range(num_active)`.
  2. Whenever active groups do not cover all M-tiles (e.g., `m_rows = 256, tm = 128` $\implies$ `m_tiles = 2`, and `group_sizes = [64, 0, 0, 0]` $\implies$ `num_active = 1`), `m_tile 1` (`rows 128..255`) is **never visited** and retains uninitialized HBM garbage (`NaN` under `interpret=True`) instead of `existing_out[128:256, :]`, directly violating `_ref_gmm` (`tpu_validate_v6e.py:89`).
  3. `_gmm_requires` (`portable_v6e_suite.py:958`) **masked this `coverage[out]` failure** by hardcoding:
     ```python
     cov = z3.And(ctx.pf[2][0] == 0, ctx.pf[2][1] == 1, ctx.G[1] == m_tiles)
     ```
     This forces `num_active == 2` and forbids shared M-tiles (`m_tile_ids[1] == 0`). Consequently, **both** `tpu_validate_v6e.py:406` (`gs = [64, 64, 96, 32]` $\implies$ `num_active = 4`, `m_tile_ids = [0, 0, 1, 1, 1]`) and `level_c.py:424` (`pf2 = [0, 0, 1, 1, 1]`) **violate `_gmm_requires`**, rendering the Level A proof vacuous on the actual partial-tile benchmark!
* **How Proven / Reproducer**:
  Executed `PS.gmm_fn` directly with `jax 0.12.1` (`interpret=True`):
  ```python
  M, K, N, G = 256, 256, 256, 4
  lhs = jnp.ones((M, K), jnp.bfloat16)
  rhs = jnp.ones((G, K, N), jnp.bfloat16)
  gs = jnp.array([64, 0, 0, 0], jnp.int32)
  ex = jnp.full((M, N), 42.0, jnp.float32)
  out = np.asarray(PS.gmm_fn(lhs, rhs, gs, existing_out=ex, tiling=(128, 128, 128), interpret=True))
  # Observed:
  # rows [0:64]   mean = 256.0  (expected 256.0)
  # rows [64:128] mean =  42.0  (expected  42.0)
  # rows [128:256] mean =  nan  (expected  42.0 from existing_out!)
  ```
* **Recommended Fix**:
  1. Add `input_output_aliases={6: 0}` (for 3D `existing_out` at arg index 6: 4 prefetch + `lhs` + `rhs` + `existing_out`, and `{7: 0}` when `rhs_scale` is also present — computed dynamically from `len(call_args) - 1`) in `gmm_fn` so unvisited M-tiles preserve `existing_out` in HBM (and `coverage[out]` becomes legitimately `N/A` via aliasing, matching `maxtext.megablox_gmm[with_existing_out]` in `REPORT.md:191`).
  2. Replace the contradictory `cov` clause in `_gmm_requires` (and `kernels.py` / `scan_5repos.py`) with the true `make_gmm_metadata` invariant: `0 <= ctx.G[1] <= max_tiles` and monotone `pf[2]` (allowing shared tiles like `[0, 0, 1, 1, 1]` and partial coverage).

---

### Group D — Level D Numerical Round-Off Verifier (`frontend/tpuverify/roundoff.py`, `examples/run_v6e.py`, `examples/run_all.py`, `validate/tpu_validate_v6e.py`)

#### `BUG-D01` [CRITICAL SOUNDNESS] Implicit TPU v6e BF16 MXU Operand Rounding (`Precision.DEFAULT`) Missed by `dtype_chain`, `_score_err`, and `online_normalized`
* **Files & Lines**:
  - `frontend/tpuverify/roundoff.py:105-111` (`_score_err`), `136-155` (`online_normalized`), `306-324` (`dtype_chain`)
  - `examples/portable_v6e_suite.py:69-72` (`_dot_fp32`), `283, 301` (`flash_attn_fn`), `496-512, 565-570` (`ragged_mqa_fn`)
  - `examples/run_v6e.py:237-287, 342-358`
  - `examples/run_all.py:236-295`
  - `PallasLean/Certificates.lean:162-180`
* **Detailed Root Cause**:
  1. `_dot_fp32` (`portable_v6e_suite.py:69-72`) invokes `lax.dot_general(a, b, dimension_numbers=(dims, ((), ())), preferred_element_type=jnp.float32)` **without `precision=lax.Precision.HIGHEST`**.
  2. Verified in `jax._src.pallas.mosaic.lowering._dot_general_lowering_rule` (`jax 0.12.1`): when `precision` is `None` or `lax.Precision.DEFAULT`, Mosaic lowers `dot_general` to `tpu.matmul` with `precision_attr = None` (1-pass BF16 MXU execution, truncating `float32` operands to `bfloat16` with $u_{\text{bf16}} = 2^{-8} = 0.00390625$), whereas `Precision.HIGH` emits `#tpu.contract_precision<bf16x3>` and `Precision.HIGHEST` emits `#tpu.contract_precision<fp32>`.
  3. `dtype_chain` (`roundoff.py:306-324`) only scans `convert_element_type` equations in the jaxpr, reporting `f32_to_bf16 = []` for `v6e.ragged_mqa` (where `q` is `jnp.float32`, `kt`/`vt` are cast to `jnp.float32`, and `s` is `jnp.float32`) and `v6e.flash_attn[causal,multi-block]` (where `p` and `vt` are `jnp.float32`).
  4. Furthermore, `run_v6e.py:253-287, 342-358` and `run_all.py:257-295` call `dtype_chain` and **discard** its output, hardcoding `p_cast="float32"` or `"bfloat16"`, while `run_v6e.py:238` (`"bfloat16" if dc_ss["f32_to_bf16"] else "float32"`) conflates the output cast `o.astype(bf16)` with an internal `p` cast.
  5. Even in pure IEEE `f32`, `f32 * bf16` (`q * k` in `ragged_mqa`) has $24 + 8 = 32$ significand bits and is **not exact in `f32`**, violating `_score_err`'s `esum = Fr(0)`.
* **How Proven / Reproducers**:
  1. **Lowered Mosaic MLIR**: `tpuverify.mosaic.export` on `v6e.ragged_mqa[requires_len>=256]` and `v6e.flash_attn[causal,multi-block]` emitted:
     ```mlir
     %17 = tpu.matmul %10, %13, %cst <dimension_numbers = ..., transpose_lhs_hint = false> : vector<8x128xf32>, vector<256x128xf32>, vector<8x256xf32> -> vector<8x256xf32>
     %55 = tpu.matmul %47, %19, %cst_35 <dimension_numbers = ..., transpose_lhs_hint = false> : vector<128x128xf32>, vector<128x128xf32>, vector<128x128xf32> -> vector<128x128xf32>
     ```
     with **no** `#tpu.contract_precision<fp32>` attribute.
  2. **Committed Real TPU v6e Silicon Data**: In `validate/results_v6e.json:122, 128`, `flash_causal_multiblock_bound` (`p_cast="float32"`) and `exp2_online_softmax_bound` (explicit `p.astype(bf16)`) produced the **exact same 17-digit error `0.002688685960195003`**, and `ragged_mqa_bound` (`float32` output) measured `0.0004528` (`7,600` fp32 ULPs) on random uniform inputs.
  3. **Executable Counterexample 1 — `v6e.ragged_mqa[requires_len>=256]`** (proved `eps_abs = 0.0008573`, `spec_tol = 0.001`):
     - Inputs satisfying `|q| <= 1/8, |k| <= 1, |v| <= 1, T = 4096, D = 128`:
       `q[:, :, :64] = float32(511 / 4096)` (`0.12475586 < 0.125`, rounds UP in `bf16` to `0.125`), `q[:, :, 64:] = float32(509 / 4096)` (`0.12426758 < 0.125`, rounds DOWN in `bf16` to `508 / 4096`); `k[:, :2048, :64] = +1, k[:, :2048, 64:] = -1`, `k[:, 2048:, :64] = -1, k[:, 2048:, 64:] = +1`; `v[:, :2048] = +1, v[:, 2048:] = -1`.
     - Measured TPU v6e BF16-MXU error vs FP64 spec: **`0.03101127`** — **36.17× `eps_abs`** and **31.01× `spec_tol`**.
  4. **Executable Counterexample 2 — `v6e.flash_attn[causal,multi-block]`** (proved `eps_abs = 0.004511021`):
     - Exact `bfloat16` inputs in `[-1, 1]`: `q = 1`, `k[0] = 0` (`score = 0`), `k[1:512]` with 11 dims `= -0.5`, dim 11 `= -0.013916015625`, dim 12 `= bf16(8*ln(257/512) + 5.5 + 0.013916015625 + 1e-6)` (so `p = 0.50195317 -> bf16 0.50390625`), `v[0] = -0.5, v[1:] = +1.0`.
     - Measured TPU v6e error on row 511 vs FP64 spec: **`0.005825 > 0.004511021`**.
* **Recommended Fix**:
  1. Enhance `dtype_chain(model)` to inspect every `dot_general` equation's `(lhs.dtype, rhs.dtype, precision)` (and cross-check Mosaic MLIR `tpu.matmul` `precision` attributes): whenever an `f32` operand enters `dot_general` with `precision` in `(None, Precision.DEFAULT)`, classify its effective MXU precision as `"bfloat16"`; for `Precision.HIGH`, classify as `bf16x3`; only for `Precision.HIGHEST` classify as `"float32"`.
  2. Propagate `q_cast`, `k_cast`, `p_cast`, and `v_cast` from `dtype_chain` into `_score_err` and `online_normalized` (or explicitly pass `precision=lax.Precision.HIGHEST` in `ragged_mqa_fn` / `flash_attn_fn` when true FP32 matmuls are intended).

---

#### `BUG-D02` [CRITICAL SOUNDNESS] `qk_norm_rope_roundoff`: Degenerate/Unenforced `rms >= 1`, Dead `rsqrt_u`, Omitted `eps`, Omitted `bf16` `cos_sin` Quantization, & Underestimated `e_rope`
* **Files & Lines**:
  - `frontend/tpuverify/roundoff.py:286-303` (`load_v6e_calibration` `rsqrt_u`), `339-354` (`qk_norm_rope_roundoff`)
  - `examples/portable_v6e_suite.py:163-241` (`qk_norm_rope_fn`, `spec_qk_norm_rope`)
  - `examples/run_v6e.py:303-314`
  - `validate/tpu_validate_v6e.py:292-326`
  - `validate/results_v6e.json:55-60, 102-107`
* **Detailed Root Cause**:
  1. **Degenerate & Unenforced Precondition**: `spec_qk_norm_rope` sets `"requires": None`, while `run_v6e.py:306` claims `|qkv|<=1, |w|<=1, rms>=1, hd=128` (and imposes **no bound** on `cos_sin`). For any $x \in [-1, 1]^{128}$, $\sqrt{\frac{1}{128}\sum x_i^2} \ge 1$ holds **if and only if $x \in \{-1, +1\}^{128}$** (measure zero!). `tpu_validate_v6e.py:294` samples `uniform(-1, 1)` (whose RMS is $1/\sqrt{3} \approx 0.577 < 1$), violating `rms >= 1` and hitting `k_max_abs_err = 0.0077767` vs `eps_bound = 0.0078285` on a single random seed.
  2. **Dead `rsqrt_u` Calibration**: Real TPU v6e hardware measured `rsqrt` error at **`1.324 ULPs` (`7.892e-8 > u32 = 5.960e-8`)** (`results_v6e.json:55`). `load_v6e_calibration` computes `cal["rsqrt_u"]` (`1.578e-7 = 2.65 ULPs`, fallback `2^-22 = 4 ULPs`), **which is never read anywhere in the codebase**; `qk_norm_rope_roundoff:346` hardcodes 1-ULP `u32 = 2^-24` in `(1 + u32) ** 4`.
  3. **Omission of `eps = 1e-6`**: Against unregularized RMSNorm (`RoPERMSNorm.lean:62`), at `x_abs = min_rms = 1e-3, w_abs = 1`, true deviation is $1 - 1/\sqrt{2} = 0.2929 \gg 0.007829$ (37× unsound). Even against regularized `sqrt(ms + eps)`, `qk_norm_rope_roundoff` omits `fl32(eps)` representation error and the `+ eps` floating-point addition rounding `(1 + u32) + eta32`.
  4. **Omission of `bfloat16` Quantization on `cos_sin`**: `qk_norm_rope_fn` accepts `cos_sin` in `bfloat16`. Against exact unit-circle $(\cos\theta, \sin\theta)$ (`RoPERMSNorm.lean:36`), `bf16` rounding of `cos_sin` adds up to `0.003751` error even with `out_dtype="float32"` (vs claimed `0.00001597`, **235× unsound**; masked in `tpu_validate_v6e.py:305` by using the already-`bf16`-rounded `cs_b` as the FP64 reference).
  5. **Underestimated `e_rope` Magnitude**: Line 351 computes `2 * rnd(norm_abs, "float32") + rnd(rope_abs, "float32")` using `norm_abs` instead of `norm_abs + e_norm` (and product magnitude `(norm_abs + e_norm)*(1 + u32) + eta32`).
* **How Proven / Reproducer**:
  Live execution of `PS.qk_norm_rope_fn(..., interpret=True)` with `|qkv| <= 1`, `|w| <= 1`, `c = 1, s = 0` (`qkv[:, 0] = 1.0, qkv[:, 1] = 0.56640625, qkv[:, 2:] = 0`):
  - Exact FP64 output at col 0: `9.843800`; `bf16` kernel output: `9.875`.
  - Measured error: **`0.03120015`**, violating both proved `eps_abs = 0.007829` (**3.99×**) and `spec_tol = 0.02`.
* **Recommended Fix**:
  1. Add `eps: Fr`, `rsqrt_u: Fr`, `cs_abs: Fr`, and `cs_dtype: str` parameters to `qk_norm_rope_roundoff`; thread `cal["rsqrt_u"]` from `load_v6e_calibration` in `run_v6e.py` and `run_all.py`; fix `e_rope` to use `norm_abs + e_norm`.
  2. Replace the degenerate `|qkv|<=1, rms>=1` precondition with a realistic, satisfiable precondition (e.g., `|qkv| <= 1, |w| <= 1, |cos_sin| <= 1, rms >= 1/2`), update `spec_tol` accordingly, and ensure `tpu_validate_v6e.py` generates inputs satisfying `requires` (and clarifies whether `cos_sin` is exact pre-quantized bf16 or real trig).

---

#### `BUG-D03` [CRITICAL SOUNDNESS] Unchecked `rho_l < 1` / `rho_L < 1` Yields Negative Error Bounds (`eps_abs < 0 <= spec_tol` -> False `PROVED`)
* **Files & Lines**: `frontend/tpuverify/roundoff.py:125` (`softmax_then_pv`), `151` (`online_normalized`), `202` (`online_exp2_normalized`).
* **Detailed Root Cause**:
  All three attention bound functions divide by `(1 - rho_l)` or `(1 - rho_L)` without asserting `rho_l < 1` / `rho_L < 1`. When `rho_L > 1`, `(1 - rho_L)` becomes negative, flipping `e_o` and `e_out` negative! Downstream checks (`eps_abs <= spec_tol` in `run_v6e.py:457`, `run_all.py:429`, `cert_gen.py:160`) then evaluate `-6.303 <= 0.01 == True`, marking an arbitrarily unstable configuration as **`PROVED`**!
* **How Proven / Reproducer**:
  ```python
  em = ExpModel(ue=Fr(1, 2**21), etae=Fr(2)**-126)
  r = online_normalized(AttnShape(512, 128, Fr(20), Fr(20), Fr(1), Fr(1), 'float32', 'bfloat16'), em, 4, 128)
  # Observed: rho_wt = 1.4670, eps_abs = -6.303366, eps_abs <= Fr(1, 100) -> True!
  ```
* **Recommended Fix**: Assert `0 <= rho_l < 1` / `0 <= rho_L < 1` (raising `ValueError("denominator relative error >= 1; bound invalid")` if violated) and assert `eps_fr >= 0` in `cert_gen.py`.

---

#### `BUG-D04` [HIGH SOUNDNESS] `exp_rel` & `exp2_rel`: Unchecked $d \le 1.793$ Domain, Dead `etae`/`etae2` FTZ Fields, & Broken Link to `Rounding.lean`
* **Files & Lines**: `frontend/tpuverify/roundoff.py:52-91`; `PallasLean/Rounding.lean:161-199`.
* **Detailed Root Cause**:
  1. `exp_rel` (`arg_err * (1 + arg_err)`) and `exp2_rel` (`dl * (1 + dl)`) use $e^d - 1 \le d(1 + d)$, which holds **only for $0 \le d \le 1.79328...$** and is never checked (`d = 2` gives `6.0 < e^2 - 1 = 6.389056`).
  2. `em.etae` and `em2.etae2` are **completely unread dead fields** across the entire file. Whenever $\tilde{a} < -87.3365$ (or $\tilde{a}_2 < -126$), TPU FTZ flushes `fexp(\tilde{a}) = 0`, giving relative error `1.0` ($100\%$), not `ue`.
  3. The docstring cites `PallasLean.Rounding.exp_lipschitz` ($|e^a - e^b| \le e^M |a - b|$), which at $M = \max(a, \tilde{a}) = a + d$ yields $e^a \cdot d e^d$ (strictly larger than $e^a \cdot d(1+d)$); the relative lemma $e^d - 1 \le d(1+d)$ does not exist in `Rounding.lean`.
* **How Proven**: Direct Python evaluation: `exp_rel(Fr(2), ExpModel(Fr(0), Fr(0))) == Fr(6, 1) < math.exp(2) - 1 == 6.389056`; AST inspection confirmed zero reads of `.etae` / `.etae2` in `roundoff.py`.
* **Recommended Fix**: Enforce `0 <= arg_err <= 1` (`0 <= dl <= 1`), propagate additive FTZ errors `n_kv * em.etae` (and `em2.etae2`) explicitly into the numerator and denominator sum bounds (using global denominator lower bound $S_{\text{total}} \ge 1$), and add a Lean theorem `exp_rel_bound` in `PallasLean/Rounding.lean` matching `roundoff.py`.

---

#### `BUG-D05` [HIGH SOUNDNESS] False `"bf16 x bf16 products are exact in f32"` Claim Under Subnormal FTZ
* **Files & Lines**: `frontend/tpuverify/roundoff.py:106-109` (`_score_err`), `128-129` (`softmax_then_pv`), `193-195` (`online_exp2_normalized`), `328-333` (`gmm_roundoff`), `343` (`qk_norm_rope_roundoff`).
* **Detailed Root Cause**:
  Unlike IEEE `float16`, `bfloat16` has the **same 8-bit exponent range $[-126, +127]$ as `float32`**. Two normal `bfloat16` numbers in $[-1, 1]$ can multiply to as little as $2^{-252} \ll 2^{-126}$, flushing to `0.0` under TPU FTZ (and even IEEE-754 underflow below $2^{-149}$). Thus `esum` for $D$ `bf16 * bf16` leaf products is $D \cdot \eta_{32}$, not `Fr(0)`.
* **How Proven / Reproducer**:
  With `k_dim = 128, tiles_k = 1, lhs_abs = 2^-63, rhs_abs = 2^-63` and exact normal `bf16` values $a = \frac{255}{256}\cdot 2^{-63}, b = 2^{-63}$:
  - Every product $a \cdot b = \frac{255}{256}\cdot 2^{-126} < 2^{-126}$ flushes to `0.0`.
  - Exact sum = **`127.5 * 2^-126`**, whereas `gmm_roundoff(128, 1, Fr(2)**-63, Fr(2)**-63)["eps_abs"]` = **`127.00193 * 2^-126`** (unsound).
* **Recommended Fix**: Pass `esum = n * ETA["float32"]` into `tree_sum` for `bf16 * bf16` products in `_score_err`, `softmax_then_pv`, `online_exp2_normalized`, `gmm_roundoff`, and `qk_norm_rope_roundoff`.

---

#### `BUG-D06` [HIGH SOUNDNESS] `_score_err` Underestimates Computed Score Magnitude $|\tilde{s}_j|$ in `e_arg` & Omits `scale` Representation Error
* **Files & Lines**: `frontend/tpuverify/roundoff.py:105-111, 121, 142, 144, 180-184`.
* **Detailed Root Cause**:
  `s_abs = sh.scale * (qk + e)` bounds the *unrounded* product $|\text{scale} \cdot d_j|$. After fp32 rounding $\tilde{s}_j = \text{fl}(\text{scale} \cdot d_j)$, $|\tilde{s}_j| \le s_{\text{abs}} + \text{rnd}(s_{\text{abs}})$, so `rnd(2 * s_abs)` (lines 121, 142, 144) and `rnd(2 * s2_abs)` (lines 182, 184) underestimate subtraction rounding error whenever `scale` is non-power-of-2 (always true for `scale * LOG2E`). Also omits `|fl32(scale) - scale|` and `|fl32(sm_scale * LOG2E) - sm_scale / ln(2)|`.
* **How Proven**: Exact algebraic inspection of `_score_err` (`roundoff.py:109-111`) and `online_exp2_normalized` (`roundoff.py:178-184`).
* **Recommended Fix**: Bound computed score magnitude by `s_comp_abs = s_abs + rnd(s_abs)` (and `s2_comp_abs = s2_abs + e_s2`), and include `u32 * sh.scale` / `u32 * s2_abs` representation error for non-exact `float32` scaling constants.

---

#### `BUG-D07` [HIGH SOUNDNESS] `_rel_sum(n, rho)` Unsound $S \ge 1$ Assumption for `v_abs < 1` & Non-Maximal Multi-Block Tiles
* **Files & Lines**: `frontend/tpuverify/roundoff.py:113-117, 125-130, 149-151, 190, 199-202`.
* **Detailed Root Cause**:
  1. `_rel_sum` divides the additive FTZ error $(n - 1) g \eta_{32}$ by $S$ assuming $S \ge 1$. On line 130 (`e_o = _rel_sum(sh.n_kv, leaf_rel) * (1 + rho_w) * sh.v_abs`), multiplying by `sh.v_abs` shrinks the hardware FTZ floor below $\eta_{32}$ whenever `v_abs < 1`!
  2. In `online_normalized:149-150` and `online_exp2_normalized:190, 199`, `_rel_sum(block, ...)` counts per-block FTZ `(block - 1) * g * eta32` **once** rather than `n_blocks` times (non-maximal blocks can have $S_{\text{block}} \ll 1$).
  3. `softmax_then_pv:125-129` uses `u32` instead of `DivModel.u_div` for `p / l` and omits FTZ `+ eta` on `p / l`, `(p / l).astype(bf16)`, and `w * v`.
* **How Proven / Reproducer**:
  `sh = AttnShape(2, 1, Fr(1), Fr(1), Fr(2)**-126, Fr(1, 8), "bfloat16", "float32")` with $q = 0, k = 0, v = [2^{-126}, 0]$: exact output $= 0.5 \cdot 2^{-126}$ flushes to `0.0` under FTZ (actual error = **`0.5 * 2^-126`**), whereas `softmax_then_pv` returns **`0.003937 * 2^-126`** (**127× unsound**).
* **Recommended Fix**: Keep additive FTZ `eta` terms separate from relative error factors (do not multiply `(n - 1) * g * eta` by `v_abs`), sum additive FTZ across all `n_blocks`, and pass `DivModel` into `softmax_then_pv`.

---

#### `BUG-D08` [HIGH SOUNDNESS] `online_normalized` & `online_exp2_normalized`: Omitted Division/Mul Rounding, Linearized Cross Terms, Ignored `p_cast`, Missing `lse` Bound, & Unscaled Quantized GMM
* **Files & Lines**: `frontend/tpuverify/roundoff.py:136-218`; `examples/portable_v6e_suite.py:1164-1165`; `examples/run_all.py:291-302`.
* **Detailed Root Cause**:
  1. `online_normalized:151` (`(rho_U + rho_L) * sh.v_abs / (1 - rho_L)`) equals `((1 + rho_U)/(1 - rho_L) - 1) * V` with **zero final division rounding** `(1 + dm.u_div)` or `+ dm.eta`, ignores `DivModel` on intermediate `/ l'` steps, and **completely ignores `sh.p_cast`**.
  2. `online_normalized:149-150` and `online_exp2_normalized:190, 199` write `_rel_sum(block, rho_wt) + n_blocks * u32` instead of `(1 + _rel_sum(block, rho_wt)) * (1 + u32)**n_blocks - 1` + `n_blocks * eta32`, dropping positive cross terms $A K u_{32}$ and $\binom{K}{2} u_{32}^2$.
  3. `online_exp2_normalized:202` models `o_scr[0, 0] * (1.0 / lv)` (`portable_v6e_suite.py:1164`) as one `dm.u_div` operation, omitting the `(1 + u32)` + `eta32` from the `*` multiplication, and omits any bound for the second kernel output `lse = m_scr + log2(lv)`.
  4. `run_all.py:292` applies unscaled `gmm_roundoff` to quantized `sglang_jax.megablox_gmm[quant_b1,existing_out]`, omitting `acc * rhs_scale` and `existing_out + ...` rounding.
* **How Proven**: Exact algebraic comparison of `roundoff.py:149-153, 190-204` against the traced kernel equations in `portable_v6e_suite.py:295-303, 503-518, 1140-1166`.
* **Recommended Fix**: Use exact multiplicative composition `(1 + A) * (1 + u32)**n_blocks - 1`, include `DivModel` in `online_normalized`, respect `sh.p_cast` in `online_normalized`, multiply by `(1 + u32)` for `o_scr * (1.0 / lv)` in `online_exp2_normalized`, add an `lse` bound, and add `quant_gmm_roundoff`.

---

#### `BUG-D09` [HIGH SOUNDNESS] Uncalibrated `ExpModel(ue=2^-21)` Is 8.08× Too Small on TPU v6e, `load_v6e_calibration` Silently Fails on `results_v6e1.json`, & Calibration Flaws
* **Files & Lines**:
  - `frontend/tpuverify/roundoff.py:230-303` (`load_v6e_calibration`)
  - `examples/run_v6e.py:214-217`
  - `examples/run_all.py:225-232`
  - `validate/tpu_validate_v6e.py:206-254, 329, 353, 398`
  - `validate/results_v6e.json:21`, `validate/results_v6e1.json:28`
* **Detailed Root Cause**:
  1. TPU v6e has no native `vexp.f32`; `libtpu` lowers `exp(x)` to `vmul.f32(x, fl32(log2e)) + vexp2.f32`, which has measured relative error **`3.8543e-6` (`64.66 ULPs = 8.083 * 2^-21`)** (`results_v6e.json:21`). Yet `roundoff.py:240`, `run_v6e.py:214`, `run_all.py:225`, and **`tpu_validate_v6e.py:329, 353, 398`** hardcode `ue = Fr(1, 2**21) = 4.768e-7` (**8.08× smaller than real silicon!**).
  2. `load_v6e_calibration` reads only top-level `data.get("exp_calibration")` and `data.get("env", {}).get("device_kind")`. Committed `validate/results_v6e1.json` nests calibration under `data["checks"]["exp_calibration"]` and places `device_kind` at top level, so `load_v6e_calibration("validate/results_v6e1.json")` **silently discards all hardware measurements** and returns `2^-21`!
  3. `run_all.py:232` computes `Fr(c["ue_max_rel"]).limit_denominator(2**40) * 2`, where `limit_denominator` can round **downward** below the measured error and lacks any `u32` floor.
  4. `tpu_validate_v6e.py:239` calibrates division via `lambda v: v / 3.0`, which XLA strength-reduces into multiplication by compile-time constant `fl32(1/3)` rather than runtime `a / b`.
* **How Proven / Reproducer**:
  ```python
  cal1 = load_v6e_calibration('validate/results_v6e1.json')
  cal_main = load_v6e_calibration('validate/results_v6e.json')
  # Observed:
  # results_v6e1.json ue = 4.76837158203125e-07  (silent fallback 2^-21!)
  # results_v6e.json  ue = 7.708591715504958e-06 (16.17x larger!)
  ```
* **Recommended Fix**: Set conservative fallback `ExpModel.ue = Fr(1, 2**17)` (or `Fr(1, 2**16)`), support both top-level and `data["checks"]` schemas in `load_v6e_calibration`, use `load_v6e_calibration` in `run_all.py` and `tpu_validate_v6e.py`, and benchmark dynamic two-input `a / b` across varied exponent ranges in `div_calibration`.

---

#### `BUG-D10` [HIGH SOUNDNESS / FORMAL GAP] Finite Mask Error (`F32_MASK = -2.38e38` vs `-inf`) Omitted — Emits False Hypothesis `(hm : |kr - km| ≤ 0)` Over `ℝ`
* **Files & Lines**:
  - `examples/portable_v6e_suite.py:58, 285-289, 502, 1147`
  - `examples/run_v6e.py:253-358`
  - `frontend/tpuverify/cert_gen.py:157-170`
  - `PallasLean/Certificates.lean:165, 175, 205`
* **Detailed Root Cause**:
  1. `flash_attn[causal,multi-block]`, `ragged_mqa`, and `exp2_online_softmax` mask excluded positions with finite `F32_MASK = -0.7 * finfo(f32).max ≈ -2.38e38`, whereas the mathematical specification (`_ref_attn`, `_ref_ragged_mqa`, `km = spec`) uses `-inf` exclusion. Over exact $\mathbb{R}$, $\exp(\text{F32\_MASK}) > 0$ and $2^{\text{F32\_MASK}} > 0$ strictly, so `kr != km` (`|kr - km| > 0`) whenever masked values differ from unmasked outputs.
  2. Neither `run_v6e.py` nor `run_all.py` computes `mask_frac` using `OnlineSoftmax.mask_approx` ($2 V b / B$), causing `Certificates.lean` to emit `(hm : |kr - km| ≤ 0)` — a **literally false hypothesis over `ℝ`**.
  3. Bonus overflow hazard (`portable_v6e_suite.py:285-289`): when both `ab` (containing `F32_MASK`) and `causal=True` are active, `s + ab + F32_MASK = -1.4 * fmax = -inf`, yielding `-inf - (-inf) = NaN` if a block row is fully masked!
* **How Proven**: Exact real analysis over $\mathbb{R}$ + inspection of `Certificates.lean:165, 175, 205` and `portable_v6e_suite.py:285-289`.
* **Recommended Fix**: Compute a strictly positive outward-rounded `mask_frac` via `mask_approx` for every finite-masked kernel and pass it to `cert_gen.py`; use `jnp.where(k_pos <= q_pos, s, F32_MASK)` rather than `s + jnp.where(..., 0.0, F32_MASK)` when `ab` is present.

---

### Group A — Level A Static Pipeline, Index, & DMA Verifier (`frontend/tpuverify/extract.py`, `frontend/tpuverify/obligations.py`)

#### `BUG-A01` [CRITICAL SOUNDNESS] `no-midrun-reset` Uses `bp.inits` (`Not(prior_r)`), Blind to Mid-Run Accumulator Wipes After Any Prior Read
* **Files & Lines**: `frontend/tpuverify/obligations.py:420-423, 782-785, 828-831`.
* **Detailed Root Cause**:
  In `body_preds`, a full write is added to `inits[i]` only under `z3.And(path_cond, z3.Not(prior_r))`, where `prior_r = reads.get(i, F)`. If an accumulator is read earlier in the body (e.g. `o_ref[...] = o_ref[...] + x_ref[...]`), `reads[i]` becomes `True`. Any **subsequent** mid-run wipe (`@pl.when(i == 2): o_ref[...] = 0`) sees `prior_r == True`, contributes `False` to `inits[i]`, and is completely invisible to `no-midrun-reset`.
* **How Proven / Reproducer**:
  Live reproducer with `grid=(4,)` initializing `o_ref[...] = 0` at `i == 0`, accumulating `o_ref[...] = o_ref[...] + x_ref[...]`, and wiping `o_ref[...] = 0` at `i == 2` returned:
  ```python
  {'in-bounds[in0]': 'PROVED', 'in-bounds[out0]': 'PROVED', 'contiguity[out0]': 'PROVED',
   'init-at-start[out0]': 'PROVED', 'no-midrun-reset[out0]': 'PROVED', 'coverage[out0]': 'PROVED', 'termination': 'PROVED'}
  ```
* **Recommended Fix**: Track dataflow dependency of each `swap`'s written value `eqn.invars[1]` on prior `get`s from ref `i`: any full overwrite whose value does **not** depend on prior contents of ref `i` is a reset (regardless of whether `reads[i]` happened earlier) and must be added to `resets[i]` checked by `no-midrun-reset`.

---

#### `BUG-A02` [CRITICAL SOUNDNESS] Chained / Squeezed `NDIndexer` Slice Bug in `_covers_full` & `_static_slice_box`
* **Files & Lines**: `frontend/tpuverify/obligations.py:88-103` (`_covers_full`), `407-424` (`body_preds` `written_boxes`), `455-489` (`_static_slice_box`).
* **Detailed Root Cause**:
  1. In `_covers_full`, `shape = ref_aval.inner_aval.shape` is **never updated** across `for t in transforms:` when an integer index squeezes out a dimension. Non-`NDIndexer` transforms (reshape/bitcast) are silently ignored (`return True`), and `elif size != 1:` accepts any OOB constant or dynamic variable on a size-1 dim as full coverage.
  2. `_static_slice_box` pushes `(lo + st, lo + st + 1)` without squeezing integer-indexed dimensions and drops omitted trailing axes `box[len(t.indices):]`, so chained indexers index the wrong axis.
  3. `written_boxes` is only updated when `z3.is_true(path_cond)`, so writing then reading a ref inside the same `@pl.when(...)` branch records a spurious `reads` (false `init-at-start` failure).
* **How Proven / Reproducer**:
  Live reproducer on `(1, 128)` `o_ref`: `o_ref.at[0].at[0:1][...] = x_ref[0, 0:1]` writes **1 of 128 elements** leaving 127 elements uninitialized, followed by `o_ref[...] = o_ref[...] + 1.0`. On `t1 = [:1]`, `_covers_full` compared `ix.size (1) == shape[0] (1)` instead of `shape[1] (128)` and marked **`init-at-start[out0]: PROVED`**.
* **Recommended Fix**: Maintain evolving `cur_shape` across `transforms` (squeezing integer axes, preserving trailing unindexed axes, returning `False` on unknown transforms, and checking integer index `== 0` for size-1 dims); track `written_boxes` per branch scope (copy-on-branch inside `cond`).

---

#### `BUG-A03` [CRITICAL SOUNDNESS] `dma_start` Treated as Definite Full Synchronous Write & Init in `body_preds`
* **Files & Lines**: `frontend/tpuverify/obligations.py:397-405` (contrast `effects` at `131-134`).
* **Detailed Root Cause**:
  Unlike `effects` (which sets only `writes_some = True`), `body_preds` unconditionally adds `path_cond` to `inits[di]` and `writes[di]` for `dma_start`'s destination `dst`, ignoring both partial slice transforms on `items[1]` (`scr.at[0:8, :]`) and whether a matching `dma_wait` completed before `dst` is read.
* **How Proven / Reproducer**:
  Live reproducer allocating `pltpu.VMEM((128, 128), jnp.float32)` scratch, DMAing only `0:8` rows (`make_async_copy(x_hbm.at[0:8, :], scr_vmem.at[0:8, :], sem)`), and copying `o_ref[...] = scr_vmem[...]` returned **`init-at-start[scratch0]: PROVED`**.
* **Recommended Fix**: Only mark `dst` as initialized/written when (a) a matching `dma_wait` on the same semaphore executes before any subsequent read, and (b) `_covers_full` verifies that `items[1]`'s transforms cover the entire `dst` buffer.

---

#### `BUG-A04` [CRITICAL SOUNDNESS] Dynamic `make_async_copy` Indices & `memory_space=pl.ANY` Bypass `in-bounds`, `dma-bounds`, `write-at-end`, & `_coverage`
* **Files & Lines**: `frontend/tpuverify/obligations.py:515-575` (`_check_dma_bounds`), `750-767` (`is_hbm_ref`), `941-961` (`_coverage`).
* **Detailed Root Cause**:
  1. `BlockSpec(memory_space=pl.ANY)` has a trivial 1-block window `[1, ...]` with `index_map -> (0, ...)`, so `in-bounds` and `_coverage` trivially pass.
  2. `_check_dma_bounds` checks **only static `jc.Literal`/`int`** slice bounds and silently ignores all dynamic `jc.Var` indices while incrementing `checked` on trailing static `:` dimensions and reporting `dma-bounds: PROVED`.
  3. For `is_hbm_ref`, `write-at-end` checks only path-insensitive `bp.effects.get(i).writes_some` (dead code `@pl.when(False): dma_start(...)` passes `PROVED`!).
  4. `_coverage` checks only that some grid point's `index_map` equals `tgt` (`_keys_eq(K, tgt)`), never verifying `bp.writes` holds on that step!
* **How Proven / Reproducer**:
  Modifying `v6e.update_kv_cache_dma` to `src_hbm.at[i + 99999, :, :, :]` (8-page HBM array) and `kv_out_hbm.at[dst_ref[i] + 99999, :, :, :]` (64-page HBM array) with `requires=None` returned **`PROVED` on every single obligation** (`dma-bounds: PROVED (6 static DMA slice bounds verified)`, `in-bounds: PROVED`, `write-at-end: PROVED`).
* **Recommended Fix**: Evaluate dynamic `dma_start` `NDIndexer` start/size terms symbolically via `Interp(ctx.dom)` under `base` and discharge `0 <= start ∧ start + size <= dim` in Z3; gate `_coverage` by `Wp` (`bp.writes`); require path-sensitive DMA write coverage for `pl.ANY` outputs.

---

#### `BUG-A05` [CRITICAL SOUNDNESS] `BoundedSlice` `zip`-Truncation, `Element` Overlapping `parallel-race` & Ignored `pad_lo`, & Cross-Core Alias Read-Write Races
* **Files & Lines**: `frontend/tpuverify/extract.py:74-90`; `frontend/tpuverify/obligations.py:294-320, 694-698, 726-740`.
* **Detailed Root Cause**:
  1. `extract.py` discards `bm.index_map_out_tree`. For `pl.BoundedSlice(bs)`, `index_map` returns `pl.ds(start, size)` (2 dynamic outvars for 1 dim, or static parts hidden in `index_map_out_tree`), while `_nblocks` computes `-(-n // bs)`. Then `zip(ix, nbl)` (`obligations.py:696`) shifts dimensions and **silently truncates trailing dimensions**!
  2. For `pl.Element(bs)`, `block_index` is an element start offset covering `[i, i + bs)`. Parallel cores at offsets `0` and `64` with `bs = 128` race on `[64:128]`, yet `_keys_eq([0], [64])` is `False` (`unsat` -> **`parallel-race: PROVED`**).
  3. `Element` discards `pad[0]` (`pad_lo`) and clamps `max(1, n + pad_hi - bs + 1)`, falsely proving `index 0` in-bounds when `bs > n + pad_hi`.
  4. `parallel-race` only checks write-write equality on outputs, missing read-write races across parallel TensorCores on `input_output_aliases` buffers; and `_keys_eq([], []) == True` causes false `FAILED` on `pl.ANY` / 0-output-index-map parallel kernels.
* **How Proven / Reproducer**:
  Live reproducer with `BlockSpec((pl.BoundedSlice(128), 128), lambda i: (pl.ds(i, i + 1), 99999))` on `(256, 512)` (4 col blocks, accessing block `99999`) dropped `99999` in `zip(ix, nbl)` and returned **`in-bounds[in0]: PROVED`**.
* **Recommended Fix**: Unflatten `index_map` outputs via `bm.index_map_out_tree`; check element-interval containment `[-pad_lo <= start, start + size <= n + pad_hi]` for `Element`/`BoundedSlice` (without `max(1, ...)` clamping); check interval intersection `[s_p, s_p + sz_p) ∩ [s_q, s_q + sz_q) ≠ ∅` plus cross-core `input_output_aliases` read-write overlap in `parallel-race`.

---

#### `BUG-A06` [HIGH SOUNDNESS] SMEM Scalar-Prefetch OOB Reads Missed by Lazy `Arr` & Non-0D Filtering, Plus Dead `ClosedJaxpr.consts` Loop
* **Files & Lines**: `frontend/tpuverify/obligations.py:271-285, 369-373, 442-450, 711-720`.
* **Detailed Root Cause**:
  1. `pf_arr` appends to `ctx.pf_reads` only as a side effect when its element closure is forced. In `body_preds`, `get` on `pf_arr` constructs a lazy `Arr` never forced unless consumed by `cond`'s `.scalar()`, and line 442 skips all non-0D expressions (`pf_ref[0:4]`).
  2. Lines 369–370 unwrap `if hasattr(j, "jaxpr"): j = j.jaxpr` **before** reading `getattr(j, "consts", ())`, so `ClosedJaxpr.consts` is always `()` and sub-jaxpr `constvars` are never bound.
* **How Proven / Reproducer**:
  Live reproducer reading `pf_ref[99999]` from a 4-element SMEM prefetch array and adding it to `x_ref[...]` returned **`prefetch-bounds[0]: PROVED (1 reads)`** (counting only the `index_map` read).
* **Recommended Fix**: Eagerly inspect every `get` on a prefetch ref in `body_preds` and record all static/symbolic index bounds into `ctx.pf_reads` (even for vector slices); read `consts = getattr(j, "consts", ())` *before* unwrapping `j = j.jaxpr`.

---

#### `BUG-A07` [HIGH SOUNDNESS] `while` Loop `cond_nconsts` Index Shift, Ignored `cond_jaxpr`, Zero-Trip `while`/`scan(0)`, & Unverified `run_scoped` Refs
* **Files & Lines**: `frontend/tpuverify/obligations.py:161-179, 426-440`; `frontend/tpuverify/interp.py:155-172`.
* **Detailed Root Cause**:
  1. In JAX's `while` primitive, `eqn.invars` is `[*cond_consts, *body_consts, *init_carry]`, so `body_jaxpr.invars[0]` corresponds to `eqn.invars[eqn.params["cond_nconsts"]]`, **not** `eqn.invars[0]`. Both `effects` and `body_preds` index `enumerate(eqn.invars)` without subtracting `cond_nconsts`, assigning effects of one `Ref` to a completely different `Ref`!
  2. `cond_jaxpr` is never analyzed (missing uninitialized reads in loop conditions).
  3. `while` and `scan(length=0)` are treated as unconditionally executing $\ge 1$ time (`writes_all = True` -> false `inits`/`writes`).
  4. `run_scoped` VMEM allocations (`sub_raw.invars`) are never checked for `init-at-start` in Level A, are collapsed path-insensitively (hiding conditional mid-run resets inside `run_scoped`), and are **zero-initialized** (`dom.lit(0, k)`) in `Interp.eval_eqn` (`interp.py:166`), hiding uninitialized `run_scoped` reads in both Level A and Level C!
* **How Proven / Reproducer**:
  Live reproducer with `lax.while_loop(lambda i: i < ub, body, 0)` (`cond_nconsts = 1`) reading an uninitialized scratch ref `scr_uninit` inside `body` shifted `sub` indices by 1, misattributed `o_ref`'s `writes_all=True` to `scr_uninit`, and skipped `init-at-start[scratch0]` completely (`PROVED`).
* **Recommended Fix**: Offset `body_jaxpr` invars by `eqn.params["cond_nconsts"]`; analyze `cond_jaxpr` (`cond_consts` + carry); do not treat `while` or `scan(length=0)` as `writes_all` unless provably $\ge 1$ trip; walk `run_scoped` bodies path-sensitively, check `init-at-start` on allocated VMEM invars, and initialize them with fresh garbage symbols in `Interp`.

---

#### `BUG-A08` [HIGH SOUNDNESS] Unproven Dynamic Grid Bound `1 <= dyn_G <= 65536` & Brittle Scratch Partition Heuristic
* **Files & Lines**: `frontend/tpuverify/obligations.py:217-219, 821-831`.
* **Detailed Root Cause**:
  1. `Ctx.__init__` hardcodes `z3.And(g >= 1, g <= 65536)` for every dynamic grid dim without proving it (`num_active == 0` in `gmm_fn` when `group_sizes = [0, 0, 0, 0]`, and large grids may exceed `65536`).
  2. Line 821 hardcodes `Kp, Kq = p[:-1], qv[:-1]` whenever `len(p) > 1 and model.num_prefetch > 0 and has_accum_out`. On a 4D grid `(n_i, g_i, b_i, k_i)` with scalar prefetch and an accumulating output, a scratch accumulator intended to persist across `b_i` that resets mid-run at `(b_i=1, k_i=0)` sees `Kp = (n_i, g_i, 1) != Kq = (n_i, g_i, 0)` and passes `no-midrun-reset: PROVED`.
* **How Proven**: Code inspection + counterexample construction on 4D quantized GMM grids and all-zero `group_sizes`.
* **Recommended Fix**: Allow `dyn_G >= 0` (handling empty-grid coverage when `dyn_G == 0`) or derive grid bounds from outer jaxpr / `requires`; infer each scratch buffer's intended lifetime from its read/write/consumption dependencies rather than a global `p[:-1]` heuristic.

---

#### `BUG-A09` [HIGH SOUNDNESS] `_check_termination` Syntactic AST Count for DMA Semaphores
* **Files & Lines**: `frontend/tpuverify/obligations.py:578-615`.
* **Detailed Root Cause**:
  `_check_termination` checks only raw syntactic AST totals `dma_starts != dma_waits`, ignoring:
  - `cond` branch exclusivity (`lax.cond(pred, rd.start, rd.wait)` has 1 start and 1 wait in AST -> `PROVED`, deadlocks 100% of runs!),
  - `scan` loop trip counts (`dma_start` inside `scan(length=4)` + 1 `dma_wait` outside -> `PROVED`),
  - semaphore identity (`start` on `sem_a`, `wait` on `sem_b` -> `PROVED`),
  - explicit `semaphore_signal`/`semaphore_wait` primitives, and
  - early return on `while` (`line 604`) before checking `dma_starts != dma_waits` (`line 607`).
* **How Proven**: Direct control-flow analysis of `obligations.py:585-614`.
* **Recommended Fix**: Track per-semaphore `(starts, waits)` recursively along control-flow paths: multiply counts by `scan.length`, verify equality in **every** `cond` branch independently, verify `dma_starts == dma_waits` even when `while` loops exist, and support `semaphore_signal`/`semaphore_wait`.

---

### Group C — Level C Algebraic Verifier & Symbolic Interpreter (`frontend/tpuverify/level_c.py`, `symdom.py`, `z3dom.py`, `interp.py`)

#### `BUG-C01` [CRITICAL SOUNDNESS] `SymDom` Treats `max` and `min` Identically as Unconstrained Opaque Symbols — `jnp.minimum` Overflow-to-`NaN` Bug Passes All Levels as `PROVED`
* **Files & Lines**: `frontend/tpuverify/symdom.py:123-128, 145-150`; `frontend/tpuverify/level_c.py:142-158`; `frontend/tpuverify/roundoff.py:65-69`.
* **Detailed Root Cause**:
  `SymDom` replaces `max`, `min`, `reduce_max`, and `reduce_min` alike with fresh unconstrained real symbols `M`. `check_step` then reads `mk = m1.at(roles.m_at(r, 0))` directly from whatever the kernel wrote to `m_scr` and checks the exact-real shift-invariant identity `l' = exp(M0 - mk)*l + sum exp(S - mk)` using that `mk`. It **never checks** that `mk == max(M0, max_j S(0, r, j))` (or even `mk >= M0` and `mk >= S_ij`), even though Level D (`roundoff.py:66`, `exp_lipschitz`) unconditionally requires all `exp` arguments to be $\le 0$!
* **How Proven / Reproducer**:
  Replacing `jnp.maximum(m_prev, m_curr)` with `jnp.minimum(m_prev, m_curr)` in `flash_attn_fn` keeps `m_next = F32_MASK = -2.38e38`, causing `exp(s - m_next) = +inf` and **100% `NaN` outputs at runtime**, yet Level A, `C:step@init`, `C:step`, `C:score`, and Level D **all report `PROVED`**.
* **Recommended Fix**: In `SymDom`, distinguish `max`/`reduce_max` from `min`/`reduce_min` (e.g., symbolic `sp.Max`), and assert in `check_step` that `mk == sp.Max(M0, *[S(0, r, j) for j in range(nj)])` (or discharge `mk >= M0 ∧ ∀ j, mk >= S(0, r, j)` in Z3) so Level D's non-positive-exponent precondition is genuinely proved.

---

#### `BUG-C02` [CRITICAL SOUNDNESS] Corner-Only Spot-Checking in `check_qk_norm_rope`, `check_step`, & `check_gmm_step` Misses >98% of Heads, Rows, & Columns
* **Files & Lines**:
  - `frontend/tpuverify/level_c.py:142-166` (`check_step`), `355-386` (`check_qk_norm_rope`), `421-448` (`check_gmm_step`)
  - `examples/portable_v6e_suite.py:371-372, 540-541`
  - `examples/level_c_specs.py:29, 41`
* **Detailed Root Cause**:
  1. `check_qk_norm_rope:363-373` loops `for r in (0, bm - 1)`, **`for h in (0, num_q - 1)` (completely skipping Q heads `h = 1` and `h = 2` out of `4`!)**, and `for c in (0, half - 1)` (`2` channel pairs out of `64`). It also asserts `"V cols >= 768 untouched"` in its `PROVED` message without ever inspecting `model.blocks[0]`'s `BlockSpec` or bounds-checking `Arr.at` (`interp.py:36`).
  2. `check_gmm_step:421-448` checks **only column `c = 0`** at 3 points `(0, 0)`, `(10, 0)`, and `(70, 0)` (skipping `c in 1..127`), on 1 hardcoded concrete schedule `pf0=[0,64,128,256,256]`, at 2 concrete grid points `(0,0,0)` and `(0,1,1)` (assuming `k_tiles == 2`), and never checks `BlockSpec` index maps (indexing `rhs` by `mtid` instead of `gid` passes `PROVED`).
  3. `check_step` checks only 2 rows `(0, block_q - 1)`, 2 cols `(0, dh - 1)`, 3 lanes `{0, 1, 127}`, and 2–3 concrete grid points `pids`.
* **How Proven / Reproducer**:
  Live reproducer `broken_qkr` that sets Q heads `1` and `2` to `jnp.zeros((128, 128), jnp.float32)` (destroying 50% of Q output!) returned:
  ```python
  [Result(kernel='broken_qkr', name='C:rmsnorm-rope-exact', status='PROVED',
          detail='q_out and k_out match RMSNorm + NeoX RoPE spec; V cols >= 768 untouched (Lean RoPERMSNorm)', cex=None)]
  ```
* **Recommended Fix**: Verify all heads `range(num_q)`, `range(num_kv)`, and all channels (or encode universally quantified indices `(r, h, c)` in Z3 as `check_scores` does); check `model.blocks[0]` column bounds `< (num_q + num_kv) * hd` explicitly; verify `gmm` index maps and arbitrary `c`, `r`, `k_i` symbolically in Z3.

---

#### `BUG-C03` [CRITICAL SOUNDNESS] `check_kimi_attn_res` Only Checks Symbol Absence (`dead_syms`) — Constant-Zero `normed_out` Passes `PROVED`
* **Files & Lines**: `frontend/tpuverify/level_c.py:389-418`.
* **Detailed Root Cause**:
  Lines 407–409 check only:
  ```python
  out0 = refs[5].contents.at((0, 0))
  dead_syms = {BK(0, j, c) for j in range(nvb, num_blocks) for c in (0, hidden - 1)}
  live_only = not (out0.free_symbols & dead_syms)
  ```
  It never verifies that `normed_out` computes the softmax mixture or output RMSNorm, and checks only token `0`, channel `0`, against dead symbols at channels `{0, 127}`. Leaving `normed_out` unwritten (`sp.Integer(0)`), returning `0.0`, omitting RMSNorm, or reading dead bank channel `BK(0, 5, 1)` all pass **`C:bank-mixture: PROVED`**.
* **How Proven**: Direct code inspection of `level_c.py:407-418` (`sp.Integer(0).free_symbols == set()`, so `live_only == True`).
* **Recommended Fix**: Compare `refs[5].contents.at((r, c))` algebraically via `_zero(...)` against the exact shift-invariant softmax mixture + RMSNorm specification across all rows and channels (and verify `out.free_symbols` contains zero symbols from `range(nvb, num_blocks)` for all `c in range(hidden)`).

---

#### `BUG-C04` [HIGH SOUNDNESS] `v6e.exp2_online_softmax` and `v6e.flash_attn[single-step]` Have Zero Level C Checks
* **Files & Lines**: `examples/run_v6e.py:139-205`; `frontend/tpuverify/level_c.py:114-175`.
* **Detailed Root Cause**:
  `run_v6e.py` performs **zero** Level C algebraic checks (`check_step`, `check_scores`, `check_skip`) on `v6e.exp2_online_softmax` and `v6e.flash_attn[single-step]` (and `check_step` only supports base-$e$ `sp.exp` with per-step `/ l_next`, not base-2 `2^x` with unnormalized accumulation + end-of-loop `1.0 / lv` and `lse = m + log2(lv)`). Despite zero Level C verification, `cert_gen.py` emits `tol_cert_v6e_exp2_online_softmax` and `tol_cert_v6e_flash_attn_single_step` assuming `ha : km = spec`.
* **How Proven**: Inspection of `examples/run_v6e.py:140-204` and `REPORT_v6e.md:107-120, 327-350` (zero `C:*` rows for either kernel).
* **Recommended Fix**: Add base-2 `exp2` + unnormalized `o_scr` + final-step normalization/LSE support to `check_step` (and single-step dense attention checking), and run Level C on both kernels in `run_v6e.py`.

---

#### `BUG-C05` [HIGH SOUNDNESS] `check_skip` Falsely Returns `PROVED` When `cuts == []` & Ignores `cuts[1:]`
* **Files & Lines**: `frontend/tpuverify/level_c.py:276-305`.
* **Detailed Root Cause**:
  Line 284 writes `path = z3.And(*cuts[0][2]) if cuts and cuts[0][2] else z3.BoolVal(True)`.
  1. When `cuts` is **empty** (`len(cuts) == 0`, e.g., no `reduce_max` matched `score_shape` or the kernel never computed scores), `path` defaults to `BoolVal(True)`, `z3.Not(path)` is `False` (`unsat`), and `check_skip` falsely returns **`C:skip-sound: PROVED`**!
  2. When `len(cuts) > 1` (e.g., `block_k_major = 256, block_k = 128` producing 2 sub-step cuts per grid step), `cuts[1:]` path conditions are completely ignored.
* **How Proven**: Direct inspection of `level_c.py:284-296`.
* **Recommended Fix**: Return `Result(model.name, "C:skip-sound", "UNKNOWN", "no score cuts found")` if `not cuts`, and check skip soundness using the disjunction/union of paths across all sub-step cuts `cuts[t]`.

---

#### `BUG-C06` [HIGH SOUNDNESS] `check_scores` `cond_choice=nbr` Explores Only the Longest `cond` Branch & `Z3Dom.eq_index` Omits Switch Clamping
* **Files & Lines**: `frontend/tpuverify/level_c.py:251-254`; `frontend/tpuverify/interp.py:415-429`; `frontend/tpuverify/z3dom.py:150-151`.
* **Detailed Root Cause**:
  `check_scores` supplies `nbr = lambda eqn, v: max(range(len(branches)), key=lambda b: len(branches[b].eqns))`, deterministically exploring **only one branch** of any `lax.cond` / `lax.switch` and discarding all shorter branches (e.g., a fast-path non-diagonal tile branch with a score bug is never checked!). Additionally, `Z3Dom.eq_index(v, k)` pushes `v == k` without JAX's `clamp(v, 0, nb - 1)` semantics (`v < 0 -> branch 0`, `v >= nb -> branch nb - 1`).
* **How Proven**: Code inspection of `level_c.py:251-254`, `interp.py:415-429`, and `z3dom.py:150-151`.
* **Recommended Fix**: Fork symbolic execution in `check_scores` across every feasible branch of `cond` with clamped path constraints (`clamped == bi`), collecting and verifying all reachable cuts.

---

#### `BUG-C07` [HIGH SOUNDNESS] `check_step` Forgives Unwritten `"junk..."` Final Outputs
* **Files & Lines**: `frontend/tpuverify/level_c.py:163-166`.
* **Detailed Root Cause**:
  Line 165 (`if not str(o1).startswith("junk") and _zero(o1 - ak) != 0:`) skips verifying `o1 == ak` whenever `o1` is still an initial `"junk..."` symbol. Even when `check_step` is called at the final reduction step `(0, 1, 3, 3)` (`kv_i == grid_kv - 1`), a kernel that fails to write `o_ref` (or writes row `0` while leaving row `127` unwritten) silently passes!
* **How Proven**: Code inspection of `level_c.py:163-166` and `examples/run_v6e.py:150`.
* **Recommended Fix**: Add `final: bool = False` to `check_step`: when `final=True` and `roles.out is not None`, unconditionally require `_zero(o1 - ak) == 0` (failing if `str(o1).startswith("junk")`).

---

#### `BUG-C08` [HIGH SOUNDNESS & CRASH] `Interp._swap` Misses Symbolic Z3 Reads, `Z3Dom` `-inf` / Negative `integer_pow` / Bitwise Sort Bugs, & `level_c.py` 3-Tuple `Element` Crash
* **Files & Lines**:
  - `frontend/tpuverify/interp.py:206-214` (`reshape`), `242-256` (`concatenate`), `401-412` (`_swap`)
  - `frontend/tpuverify/z3dom.py:12-15` (`_real_lit`), `117-128` (`op`)
  - `frontend/tpuverify/level_c.py:233` (`check_scores` `b.dims` unpack)
  - `examples/scan_5repos_results.json:53-58`
* **Detailed Root Cause**:
  1. `Interp._swap` builds `region: dict[tuple[int, ...], ...]` keyed by concrete Python ints; `f(idx)` calls `region.get(tuple(idx))`. Under symbolic Z3 queries `(ti, tj)` in `check_scores`, `region.get(...)` always misses (`None`) and returns `old.at(idx)`, silently hiding corrupting indexed ref writes!
  2. `z3dom._real_lit(-inf)` returns an unconstrained free `z3.Real("NEG_INF")` (which Z3 can assign `+100.0`).
  3. `z3dom.op("integer_pow", [x, y])` loops `for _ in range(a[1]):` — for negative `y` (e.g. `x ** -1`), `range(-1)` is empty and it returns **`1`**!
  4. `_ELEMENTWISE` ops `shift_left`, `shift_right_logical`, `shift_right_arithmetic`, and `xor` fall through `z3dom.op` line 127 to `RealSort -> RealSort` uninterpreted functions, crashing Z3 with `Z3Exception: Sort mismatch` when given `IntSort`/`BoolSort` operands.
  5. `interp.py:211` (`reshape`, which also ignores `eqn.params["dimensions"]` transpose) and `interp.py:249` (`concatenate`) call `int(i)` on symbolic Z3 indices, crashing with `TypeError`.
  6. `level_c.py:233` unpacks `for d, (kind, bs) in enumerate(b.dims):`, crashing with `ValueError: too many values to unpack (expected 2)` on 3-tuple `("element", bs, pad_hi)` dims (and wrongly computing `bidx[d] * bs + loc` instead of `bidx[d] + loc` for element dims).
* **How Proven**: Code inspection + live `scan_5repos_results.json:56` (`"error": "ValueError: too many values to unpack (expected 2)"`).
* **Recommended Fix**: Support symbolic index matching in `_swap` (`z3.If` over written slice boxes); handle negative `integer_pow` via `1 / out`; implement `xor` and integer shift ops with `IntSort`/`BoolSort` in `z3dom.py`; compute symbolic flat index arithmetic in `reshape` (respecting `dimensions`) and `z3.If` branching in `concatenate`; unpack `kind, bs = dim[0], dim[1]` in `level_c.py:233` with `bidx[d] + loc` for `"element"`/`"bounded"`.

---

### Group B — Level B Lean 4 Formalization, Certificates, & Hardware Reference Specs (`PallasLean/*.lean`, `cert_gen.py`, `arch.py`, `README.md`)

#### `BUG-B01` [FORMAL GAP] `Certificates.lean` `tol_cert_*` Theorems Are Disconnected Arithmetic Tautologies Over Free Reals
* **Files & Lines**: `frontend/tpuverify/cert_gen.py:151-174`; `PallasLean/Certificates.lean:151-212`; `PallasLean/Spec.lean:136-197`; `PallasLean/Rounding.lean:17-211`.
* **Detailed Root Cause**:
  Every generated `tol_cert_<kernel>` quantifies `{kf kr km spec : ℝ}` as arbitrary free real numbers and accepts `(hr : |kf - kr| ≤ eps_rat) (hm : |kr - km| ≤ 0) (ha : km = spec)` as **unproven hypotheses**, running `have htri := triangle hr hm ha; linarith` solely to check `eps_rat ≤ tol_rat`. Zero certificates ever reference `KernelSpec`, `SatisfiesSpec`, `satisfiesSpec_of_triangle`, `assert_cut`, `RoundModel`, `STree`, `STree.err_bound`, `mul_err`, `ExpModel`, `Exp2Model`, or `DivModel` — even if `roundoff.py` returned `0` for every kernel, `lake build` would report `PROVED`.
* **How Proven**: Direct inspection of `PallasLean/Certificates.lean` and `frontend/tpuverify/cert_gen.py:151-174`.
* **Recommended Fix**: Generate Lean derivations in `Certificates.lean` that instantiate `KernelSpec`, `RoundModel`, `ExpModel`/`Exp2Model`/`DivModel`, `STree.err_bound`, and `OnlineSoftmax.mask_approx` to *derive* `hr` and `hm` inside Lean's kernel from the kernel's shapes, dtypes, and hardware parameters, and discharge `SatisfiesSpec` via `satisfiesSpec_of_triangle`.

---

#### `BUG-B02` [HIGH SOUNDNESS] `cert_gen.py` Discards `results` (`del results`) and Emits Positive Proof Certificates for `FAILED` / Hardware-Crashing Bug Kernels
* **Files & Lines**: `frontend/tpuverify/cert_gen.py:70, 103-174`; `PallasLean/Certificates.lean:64-132`.
* **Detailed Root Cause**:
  Line 70 of `cert_gen.py` executes `del results`, ignoring all Level A and Level C failures. Consequently, `PallasLean/Certificates.lean` emits positive `v6e_scoped_mem_cert_*` and `v6e_mem_cert_*` proof theorems for **all 5 negative-bug kernels** (`odd_block_q=129`, `ab_oob`, `weak_requires_len>=0`, `no_existing_out`, `quant_midrun_reset`) plus `vmem_overflow_guard` (`FAILED` at 64 MiB). If a positive kernel fails Level A or Level C, `cert_gen.py` still certifies it and `run_v6e.py` still prints `Lean cert: PROVED`.
* **How Proven**: Direct inspection of `cert_gen.py:70` and `PallasLean/Certificates.lean:64-132`.
* **Recommended Fix**: Inspect `results` inside `generate_certificates_lean` to group obligations by kernel; emit positive certificates **only** for kernels with zero `FAILED`/`UNKNOWN` obligations (and fail or emit separate explicit refutation theorems for negative-bug tests).

---

#### `BUG-B03` [SPEC / CODE BUG] Hardcoded External-Repo `sglang.*` / `maxtext.*` Theorems Emitted Into Portable `v6e` `Certificates.lean`
* **Files & Lines**: `frontend/tpuverify/cert_gen.py:176-240`; `PallasLean/Certificates.lean:214-250`.
* **Detailed Root Cause**:
  Section 3 of `generate_certificates_lean` unconditionally emits 7 hardcoded theorems for external-repo kernels (`cert_sglang_kv_page_write`, `cert_sglang_flash_causal_skip`, `cert_sglang_flash_odd_block_q_bug`, `cert_maxtext_ragged_mqa_exact`, `cert_sglang_qk_norm_rope_v_isolated`, `cert_sglang_kimi_attn_res_decode` — which **does not exist** in `portable_v6e_suite.py`! — and `cert_maxtext_megablox_gmm_k2`) with hardcoded constants (`128`, `16`, `512+256`, `5`, `2`), while emitting **zero** algebraic/pipeline certificates for `v6e.exp2_online_softmax`, `v6e.update_kv_cache_dma`, or `v6e.flash_attn[single-step]`.
* **How Proven**: Direct inspection of `PallasLean/Certificates.lean:214-250` generated by `examples/run_v6e.py`.
* **Recommended Fix**: Generate Section 3 theorems dynamically from the actual verified kernel specs and traced dimensions in `results`, instead of emitting a hardcoded external-repo string literal.

---

#### `BUG-B04` [MATH / DOCS BUG] False `"sound iff 8 | bq and 8 | bk"` Claim for Causal Tile Skipping
* **Files & Lines**: `README.md:32`; `examples/portable_v6e_suite.py:309`; `PallasLean/CausalSkip.lean:10-21`.
* **Detailed Root Cause**:
  `README.md:32` and `portable_v6e_suite.py:309` claim strict causal tile skipping `(r + 1) * bq - 1 > c * bk` is sound **iff** `8 | bq` and `8 | bk`. By **Bézout's Identity**, for $b_q, b_k > 0$, $(r + 1) b_q - c b_k = 1$ has solutions in $r, c \in \mathbb{N}$ **if and only if $\gcd(b_q, b_k) = 1$**.
* **How Proven**: Counterexample to `"iff"`: $b_q = 3, b_k = 3$ (both odd, neither divisible by 8) or $b_q = 130, b_k = 128$ ($\gcd = 2$, $8 \nmid 130$): $\gcd(b_q, b_k) \ge 2$ divides $(r+1)b_q - c b_k$, so $(r+1)b_q - c b_k = 1$ is impossible and strict skipping is 100% sound.
* **Recommended Fix**: Generalize `CausalSkip.skip_sound` to `(hg : 1 < Nat.gcd bq bk)` (keeping `8 ∣ bq → 8 ∣ bk` as a corollary) and correct `"iff"` to `"iff gcd(bq, bk) > 1 (guaranteed when 8 | bq and 8 | bk)"` in `README.md` and `portable_v6e_suite.py`.

---

#### `BUG-B05` [FORMAL GAP] `PallasLean/Pipeline.lean` Cannot Represent Empty (`0`-Step) Dynamic Grids & Models Only 1D Unconditional Buffers
* **Files & Lines**: `PallasLean/Pipeline.lean:30-40, 106-109`.
* **Detailed Root Cause**:
  `run ... 0` and `final ... 0` execute step `0` unconditionally (writing `body 0 true garbage` to `hbm0 (ob 0)`), so a 0-step empty dynamic grid (e.g., `num_active = 0` in `gmm_fn` when `group_sizes = [0, 0, 0, 0]`) cannot be represented. Also `same_block_step` only covers constant `ob = fun _ => b`, not multi-tile contiguous schedules or conditional `@pl.when` writes.
* **How Proven**: Direct inspection of `PallasLean/Pipeline.lean:30-40, 106-109`.
* **Recommended Fix**: Define `runList` / `finalList` over a `List ℕ` schedule (with `[]` returning `hbm0` unchanged) and prove multi-run contiguous accumulation over arbitrary block schedules.

---

#### `BUG-B06` [FORMAL GAP] `PallasLean/OnlineSoftmax.lean` Uses `0 / 0 = 0` Junk Division, Lacks Normalized Multi-Step Induction, & Lacks Base-2 `exp2` / `lse` Formalization
* **Files & Lines**: `PallasLean/OnlineSoftmax.lean:48-53, 112-151`.
* **Detailed Root Cause**:
  1. `online_softmax_exact` and `kimi_attn_res_exact` have no non-emptiness hypothesis (`∃ k < n, ¬ skip k ∧ c k < c (k + 1)`): when `n = 0` or all blocks are skipped, both sides equal `0 / 0 = 0` via Lean's junk division, whereas hardware produces `NaN` / `±inf`.
  2. `sglang_fa_step` and `maxtext_ragged_step` prove only 1-step algebraic identities assuming `l' ≠ 0`, never proving `l' > 0` or chaining normalized `acc` across `n` steps (including skipped steps) to `osState`.
  3. Base-2 `exp2` online softmax and `lse = m + log2(l)` are completely unformalized.
* **How Proven**: Direct inspection of `PallasLean/OnlineSoftmax.lean`.
* **Recommended Fix**: Add non-emptiness / positive-denominator lemmas (`0 < osState c skip x (fun _ => 1) mu n`), chain normalized multi-step updates by induction, and add `osState2` / `online_exp2_softmax_exact` / `lse2` theorems.

---

#### `BUG-B07` [FORMAL GAP] `Rounding.lean` & `RoPERMSNorm.lean` Missing Positivity/Overflow Hypotheses & `eps = 0` Mismatch
* **Files & Lines**: `PallasLean/Rounding.lean:17-23, 179-211`; `PallasLean/RoPERMSNorm.lean:6, 36, 62-75`.
* **Detailed Root Cause**:
  1. `ExpModel` and `Exp2Model` omit `0 ≤ ue`, `0 ≤ etae` (`0 ≤ ue2`, `0 ≤ etae2`); `RoundModel` and `DivModel` omit finite-range overflow bounds (`|x| ≤ max_finite`).
  2. `RoPERMSNorm.rmsNormElem_scale_pos` proves scale invariance only for `eps = 0`, whereas all kernels use `eps = 1e-6 > 0` (not scale-invariant); `qkv_v_slice_disjoint` is merely `not_lt.mpr`; docstring line 6 still references TPU v7x.
* **How Proven**: Direct inspection of `PallasLean/Rounding.lean` and `PallasLean/RoPERMSNorm.lean`.
* **Recommended Fix**: Add `hu : 0 ≤ ue`, `heta : 0 ≤ etae`, `RsqrtModel`, finite-range hypotheses, and `eps > 0` regularized RMSNorm lemmas.

---

#### `BUG-B08` [REFERENCE / SPEC BUG] TPU v7x HBM Capacity Per Chip vs. Per TensorCore Confused (`96 GiB` vs `192 GiB`)
* **Files & Lines**: `README.md:24`; `frontend/tpuverify/arch.py:40, 89`; `PallasLean/Spec.lean:62`.
* **Detailed Root Cause**:
  Authoritative `jax._src.tpu_info` (`_get_tpu_info_impl`, `ChipVersion.TPU_7X`) specifies **per-TensorCore** resources: TPU v7x (Ironwood) has `tensor_cores_per_chip = 2` and `hbm_capacity_bytes = 206_000_000_000 // 2 = 103_000_000_000` (**96 GiB per TensorCore**, **192 GiB per chip**), confirmed by Google Cloud Ironwood specs. Yet `README.md:24` lists `SMEM / HBM per Chip: 1 MiB SMEM / 96 GiB HBM` and `arch.py:40` documents `hbm_capacity_bytes` as *"HBM capacity per chip in bytes"*.
* **How Proven**: Cross-checked `jax._src.tpu_info._get_tpu_info_impl` (`jax 0.12.1`) and Google Cloud TPU v7x (Ironwood) architecture documentation.
* **Recommended Fix**: Document `hbm_capacity_bytes` in `arch.py` and `Spec.lean` as **per-TensorCore** (`96 GiB` per TensorCore / `192 GiB` per 2-TensorCore chip on v7x; `32 GiB` per TensorCore & per chip on v6e) and fix `README.md:24`.

---

### Group M — Mosaic MLIR Analyzer, Final LLO Verifier, Suite Runners, & Validation Scripts (`mosaic.py`, `llo_verify.py`, `loader.py`, `examples/*`, `validate/*`, `probe/*`)

#### `BUG-M01` [CRITICAL SOUNDNESS] `_EXPORT_CACHE` in `mosaic.py` Keys by `id(fn)`, Returning Wrong Kernel's MLIR After Lambda GC
* **Files & Lines**: `frontend/tpuverify/mosaic.py:124, 145-161`.
* **Detailed Root Cause**:
  `export()` caches lowered MLIR under `key = (arch.key, id(fn), arg_sig)` without holding a reference to `fn` (and collapses tuple/list/dict args to `None`). When short-lived `lambda` wrappers are garbage-collected, CPython reuses the memory address `id(fn)` for the next lambda. If two kernels share input `(shape, dtype)`, the second kernel silently receives the first kernel's cached MLIR!
* **How Proven / Reproducer**:
  Lowering a 256 KiB kernel on `(4096, 2048) f32`, deleting its lambda, and lowering an **80 MiB VMEM-overflowing kernel** on `(4096, 2048) f32` reused `id(fn)`, hit `_EXPORT_CACHE`, and falsely marked **`v6e-vmem-budget: PROVED (VMEM 256.0 KiB / 64 MiB scoped)`** on the 80 MiB OOM kernel.
* **Recommended Fix**: Use `weakref.finalize(fn, _evict, id(fn))` (or hold `fn` in a bounded LRU cache / key by traced `ClosedJaxpr` content hash) and hash static PyTree arguments properly instead of collapsing them to `None`.

---

#### `BUG-M02` [IMPLEMENTATION BUG] `f32_to_bf16_truncs` Regex in `mosaic.py` Always Returns `0` Across the Entire Codebase
* **Files & Lines**: `frontend/tpuverify/mosaic.py:353`; `REPORT_v6e.md:16-31`.
* **Detailed Root Cause**:
  Line 353 uses `re.findall(r"arith\.truncf\b.*?\bf32\s+to\s+vector<[^>]+xbf16>", mlir_text)`. In actual Mosaic MLIR:
  ```mlir
  %103 = arith.truncf %102 : vector<128x512xf32> to vector<128x512xbf16>
  ```
  `f32` is preceded by word character `x` (`512xf32`, so `\bf32` fails!) and followed by `>` (`xf32> to`, so `\s+to` also fails!). Every single kernel in `REPORT_v6e.md:16-31` therefore reports `f32->bf16 = 0` even when `arith.truncf=2` is present!
* **How Proven**: Live `export()` MLIR dump of `v6e.qk_norm_rope` and `v6e.flash_attn[causal,multi-block]` + committed `REPORT_v6e.md:16-31`.
* **Recommended Fix**: Replace regex with `r"arith\.truncf\b[^\n]*?(?:vector<[^>]*xf32>|\bf32)\s+to\s+(?:vector<[^>]*xbf16>|\bbf16)"` and add a pytest assertion checking `ms.f32_to_bf16_truncs == 2` on `v6e.qk_norm_rope` and `v6e.exp2_online_softmax`.

---

#### `BUG-M03` [HIGH SOUNDNESS] `analyze_mosaic` VMEM Footprint Undercounts `vector<...>` Memrefs, Aligned `alloca`, Dynamic `?` Dims, & `(8, 128)` VREG Tiling Padding, Plus Cache / Parsing Flaws
* **Files & Lines**: `frontend/tpuverify/mosaic.py:42-59, 65-106, 218-224, 248-334`.
* **Detailed Root Cause**:
  1. `([^>]+)` in `_ARG_MEMREF_RE` and `_ALLOCA_MEMREF_RE` fails on any memref containing nested `>` (`memref<2x16xvector<8x128xbf16>, #tpu.memory_space<vmem>>`, `#tpu.tiled<...>`, `affine_map<...>`), counting **0 bytes**.
  2. `_ALLOCA_MEMREF_RE` misses attribute-bearing `memref.alloca() {alignment = 64 : i64} : memref<...>` and `memref.alloc`.
  3. `_memref_bytes` computes unpadded `math.prod(dims) * dtype_bytes`, ignoring TPU `(8, 128)` sublane/lane VMEM tile padding (`memref<10000x1x128xf32>` allocates 80 MiB physical VMEM on TPU, yet `_memref_bytes` reports 10 MiB $\implies$ False `PROVED`! Confirmed in `aot_v6e_results.json:865`, where `odd_block_q=129` pads to `136 * 128 * 2 = 34,816 B`) and silently drops `?` dynamic dims (`'?'.isdigit() == False` -> factor `1`).
  4. `_DTYPE_BYTES["i4"] = 1` overcounts 4-bit integers 2×; `ui4`, `si4`, `f4E2M1FN`, `f8E4M3FNUZ`, `f8E5M2FNUZ` are missing and fall back to 4 bytes (4×–8× overcount).
  5. `grid=()` grid-free `pallas_call` is single-buffered in Mosaic (`lowering.py:1212`) rather than 2× double-buffered; `_window_param_entries` truncates prematurely on `pl.Element`'s `#tpu.element_window<[0, 0], [0, 0]>` (`],` inside nested brackets); `func\.func @transform_\d+` lacks `\(` delimiter; `main_header` inspects only 1 line; and `tpu_context` does not clear `@jax_util.cache` on `_ti.get_tpu_info`.
* **How Proven**: Code inspection + live Mosaic MLIR grammar & `aot_v6e_results.json:865` padding evidence.
* **Recommended Fix**: Write a balanced-delimiter parser for MLIR `memref<...>` types and `window_params = [...]`; support `vector<...>` element types, `memref.alloca`/`memref.alloc` with attributes, bit-accurate sub-byte dtypes, and TPU `(8, 128)` VREG tile alignment padding (`jax._src.tpu_info.infer_tiling`); detect empty `iteration_bounds` for single-buffering; fail/warn on `?` dynamic memref dimensions.

---

#### `BUG-M04` [IMPLEMENTATION BUG] `llo_verify.py` Counts `vpop.f32.mrf.mxu0/1` as MXU Matmuls (`mxu0_ops + mxu1_ops >> mxu_ops`) & Multi-Line / Comment / Mnemonic Parser Bugs
* **Files & Lines**: `frontend/tpuverify/llo_verify.py:59-66, 158-242`; `validate/aot_v6e_out/aot_v6e_results.json:615-617, 911-913, 1086`.
* **Detailed Root Cause**:
  1. `mxu0_ops` and `mxu1_ops` (`lines 199-200`) omit `not k.startswith("vpop")` (unlike `mxu_ops` on line 204), so result-pop `vpop.f32.mrf.mxu0`/`mxu1` instructions are counted as MXU matmuls (e.g. `ragged_mqa`: `mxu0_ops=36, mxu1_ops=36` while `mxu_ops=8`; `flash_attn[single-step]`: `mxu0_ops=256, mxu1_ops=256` while `mxu_ops=296`).
  2. Line-by-line `_BUNDLE_RE` drops all instructions after the first newline in multi-line VLIW bundles (explicitly enabled by `aot_compile_v7x.py:35-38`).
  3. `//` comments are never stripped, extracting bogus mnemonics like `"compiler": 71` and `"inlined_call_operand.": 1` (`aot_v6e_results.json:1086, 1219`).
  4. `[thread:$0]` prefixes drop void DMA instructions; `has_shalt` matches `shalt.err` crash-trap handlers and `shalt` inside `/* ... */` comments (`raw_text` on line 197); and `vsyncpa`/`vsyncadd` setup ops are miscounted as `dma_waits`.
* **How Proven**: Directly evidenced in committed `validate/aot_v6e_out/aot_v6e_results.json:615-617, 911-913, 1086, 1219`.
* **Recommended Fix**: Add `and not k.startswith("vpop")` to `mxu0_ops`/`mxu1_ops`; strip both `/* ... */` and `// ...` comments; accumulate `{ ... }` VLIW bundles across newlines; handle `[thread:...]` prefixes; check `k == "shalt"` (excluding `shalt.err`) in `clean`; exclude `vsyncpa`/`vsyncadd` from `dma_waits`.

---

#### `BUG-M05` [IMPLEMENTATION BUG] `validate/aot_compile_v6e.py` `_primary_bundle` Picks XLA Buffer-Copy Thunks (`copy.3.kv_in_ref`) Over the Pallas Kernel
* **Files & Lines**: `validate/aot_compile_v6e.py:183, 263-271`; `validate/aot_v6e_out/aot_v6e_results.json:134-160, 265-295`.
* **Detailed Root Cause**:
  `aot_compile_v6e.py:183` compiles `jax.jit(fn, in_shardings=...)` without `donate_argnums` for aliased inputs, forcing XLA to emit a 338-bundle HBM copy thunk (`copy.3.kv_in_ref` / `copy.3.kv_in_hbm`, `alias_size_in_bytes=0`). For non-MXU/non-EUP DMA/scatter kernels (`v6e.kv_page_write`, `v6e.kv_page_write[unused_input_warn]`, `v6e.update_kv_cache_dma`), `mxu_ops + eup_ops == 0`, so `_primary_bundle` breaks ties by `num_bundles` (`338 > 66`, `338 > 118`, `275 > 56`) and selects `copy.3.*` instead of `v6e_kv_page_write.1`, `v6e_kv_page_write_warn.1`, and `v6e_update_kv_cache_dma.1` — completely hiding the extra DMA (`dma_starts: 3` vs `2`, `118` vs `66` bundles) in `unused_input_warn`!
* **How Proven**: Directly evidenced in committed `validate/aot_v6e_out/aot_v6e_results.json:134-160, 265-295`.
* **Recommended Fix**: Pass `donate_argnums` for aliased inputs in `aot_compile_v6e.py` (or match the Pallas kernel custom-call name in `_primary_bundle` while deprioritizing `-copy.` / `-fusion` HLO thunks).

---

#### `BUG-M06` [IMPLEMENTATION BUG] `validate/aot_compile_v7x.py` Feeds Utilization Tables Into `parse_final_bundles`
* **Files & Lines**: `validate/aot_compile_v7x.py:207-211`.
* **Detailed Root Cause**:
  `aot_compile_v7x.py:207` globs `(out / "llo").rglob("*final*.txt")` (which matches `*-final_hlo-static-per-bundle-utilization.txt`!) and calls `parse_final_bundles(name, f)` on every file instead of `collect_llo_summaries`, emitting bogus 1-instruction `top_level_llo` records (`{"mxu": 1}`) and never pairing bundle streams with utilization tables.
* **How Proven**: Direct code inspection of `validate/aot_compile_v7x.py:206-211`.
* **Recommended Fix**: Replace the manual `*final*.txt` glob loop with `collect_llo_summaries(name, out / "llo", seen=seen_llo)`.

---

#### `BUG-M07` [IMPLEMENTATION BUG] Multi-Kernel `pallas_call` Functions Silently Truncated to First Kernel in `run_all.py`, `run_v6e.py`, & `scan_5repos.py`
* **Files & Lines**: `examples/run_all.py:73-110`; `examples/run_v6e.py:84-85`; `examples/scan_5repos.py:93, 122`; `frontend/tpuverify/obligations.py:845`.
* **Detailed Root Cause**:
  1. `run_all.py:110` has `return mdl` indented **inside** `for mdl in extract(...):`, immediately aborting after subkernel `#0`!
  2. `run_v6e.py:85` indexes `mdls[0]` and drops `mdls[1:]`.
  3. `scan_5repos.py:93` passes `fn_args=None` for `idx >= 1` (skipping Mosaic/VMEM verification on subkernels `#1+`) and line 122 summarizes status solely from `entry["subkernels"][0]`.
  4. `obligations.py:845` silently falls back to `lowered[0]` when `k_idx >= len(lowered)`.
* **How Proven**: Direct inspection of `examples/run_all.py:73-110`, `run_v6e.py:84-85`, `scan_5repos.py:93, 122`, and `obligations.py:845`.
* **Recommended Fix**: Dedent `return` outside the loop in `run_all.py`, iterate over all extracted `KernelModel`s in `run_v6e.py`, pass `fn_args` and aggregate statuses across all subkernels in `scan_5repos.py`, and fail explicitly if `k_idx >= len(lowered)` in `obligations.py`.

---

#### `BUG-M08` [CRASH BUG] `frontend/tpuverify/loader.py` `stub_module` Breaks Hierarchical Package Attribute Access & `load_file` Leaks Broken Modules
* **Files & Lines**: `frontend/tpuverify/loader.py:13-28`.
* **Detailed Root Cause**:
  `stub_module("a.b.c", ...)` inserts `sys.modules["a"]`, `sys.modules["a.b"]`, and `sys.modules["a.b.c"]` without linking `setattr(sys.modules["a"], "b", sys.modules["a.b"])` or setting `__path__ = []`. Any code running `import a.b.c; a.b.c.attr` or `from a import b` crashes with `AttributeError: module 'a' has no attribute 'b'`. Also `load_file` does not check `spec is None` and leaves partially executed modules in `sys.modules` on exception.
* **How Proven**: Live verification in Python 3.12 (`stub_module("foo.bar.baz", x=1); import foo.bar.baz; foo.bar.baz.x` raises `AttributeError: module 'foo' has no attribute 'bar'`).
* **Recommended Fix**: Link each child module onto its parent via `setattr`, set `__path__ = []` on parent packages, check `if spec is None or spec.loader is None: raise ImportError(...)`, and clean up `sys.modules.pop(name, None)` on `exec_module` failure.

---

#### `BUG-M09` [IMPLEMENTATION & CRASH BUGS] Validation, Probe, & CI Script Bugs (`tpu_validate.py`, `repro_bugs_isolated.py`, `repro_bug2_bug4_sharp.py`, `run_local_libtpu_docker.sh`, `probe/*.py`, `.github/workflows/lean_action_ci.yml`)
* **Files & Lines**:
  - `validate/tpu_validate.py:303-310`, `validate/repro_bugs_isolated.py:125-138, 198, 221`, `validate/isolated_repro_results.json:1-21`
  - `validate/repro_bug2_bug4_sharp.py:25, 44`
  - `validate/run_local_libtpu_docker.sh:29-31`
  - `probe/prims.py:11-16, 22-24`, `probe/jaxpr_probe.py:5`
  - `.github/workflows/lean_action_ci.yml:19`
* **Detailed Root Causes**:
  1. `tpu_validate.py:303-310` and `repro_bugs_isolated.py:125-138` test Bug 5 (`quant_midrun_reset`) with `gs = [64, 64, 64, 64]`, where groups 0 & 1 share tile 0 and groups 2 & 3 share tile 1 (`first_time` is `False` on groups 1 & 3, so `got_mean == 133.0`, not `10.0`), causing `abs(got_mean - 10.0) < 1e-3` to evaluate to **`False`** (confirmed in committed `validate/isolated_repro_results.json:19`: `"got_mean": 133.0, "b0_wiped_bug_reproduced": false`; whereas `gs = [128, 128, 0, 0]` gives `got_mean = 10.0`).
  2. `repro_bugs_isolated.py` and `repro_bug2_bug4_sharp.py` hardcode `/tmp/tpu_logs/tl/...` with no CLI flags.
  3. `run_local_libtpu_docker.sh`, `aot_compile_v7x.py`, and `tpu_validate.py` omit `tuned_block_sizes.py` when bundling/loading `sglang-jax` `gmm.py`.
  4. `probe/prims.py:11-16` repeats `if isinstance(v, jc.Jaxpr): walk(v.jaxpr, ...) elif isinstance(v, jc.Jaxpr): ...`, crashing with `AttributeError: 'Jaxpr' object has no attribute 'jaxpr'` while never matching `jc.ClosedJaxpr`; both `probe/prims.py` and `probe/jaxpr_probe.py` fail to stub `torch`/`sglang_tpu` before loading `flash_attention.py`.
  5. `.github/workflows/lean_action_ci.yml:19` pins non-existent `actions/checkout@v7` and runs no Python `pytest` CI job.
* **How Proven**: Committed `validate/isolated_repro_results.json:1-21` + direct inspection of all scripts and `.github/workflows/lean_action_ci.yml`.
* **Recommended Fix**: Use `gs = [128, 128, 0, 0]` in `tpu_validate.py` and `repro_bugs_isolated.py`; add `--src`/`--out` CLI flags to repro scripts; include `tuned_block_sizes.py` in Docker/AOT/validate scripts; fix `ClosedJaxpr` vs `Jaxpr` handling and stubs in `probe/*.py`; switch CI to `actions/checkout@v4` and add a `pytest` workflow job.

---

## 4. Recommended Fix Order & Regression Verification Checklist for Future Agents

To fix all 45 bugs cleanly with minimal merge conflicts across parallel agents, execute in four dependency-ordered phases and add a regression test in `tests/test_pallaslean_v6e.py` for **every single bug ID**:

1. **Phase 1 — Static & Symbolic Verification Core** (`BUG-M08`, `BUG-A01`–`BUG-A09`, `BUG-C01`–`BUG-C08`)
   - Files: `frontend/tpuverify/{loader,extract,interp,z3dom,symdom,obligations,level_c}.py`
   - Regression tests: add negative-soundness unit tests proving each previously bypassed buggy kernel (`buggy_accum` mid-run wipe after read, 1-of-128 chained `NDIndexer` write, partial-slice `dma_start`, `i + 99999` dynamic DMA OOB, `BoundedSlice` trailing OOB, overlapping `Element` parallel race, `pf_ref[99999]` body read, `while` with `cond_nconsts > 0`, `lax.cond` unbalanced DMA, `jnp.minimum` online softmax, zeroed Q heads 1 & 2, constant-0 `kimi_attn_res`, empty-`cuts` `check_skip`) now returns `FAILED` / `UNKNOWN` (never `PROVED`).
2. **Phase 2 — Mosaic MLIR, LLO, & Architecture Registry** (`BUG-B08`, `BUG-M01`–`BUG-M06`)
   - Files: `frontend/tpuverify/{arch,mosaic,llo_verify}.py`, `validate/{aot_compile_v6e,aot_compile_v7x}.py`
   - Regression tests: lambda GC cache-collision test (`_EXPORT_CACHE`), `f32_to_bf16_truncs > 0` assertion, nested `vector<...>` & `(8, 128)` tile-padded VMEM budget test, `vpop.f32.mrf.mxu0/1` exclusion in `mxu0_ops`/`mxu1_ops`, multi-line LLO bundle parsing, and `_primary_bundle` kernel selection test.
3. **Phase 3 — Level D Exact Rational Round-Off & Level B Lean 4 Formalization** (`BUG-D01`–`BUG-D10`, `BUG-B01`–`BUG-B07`)
   - Files: `PallasLean/{Spec,Pipeline,CausalSkip,OnlineSoftmax,RoPERMSNorm,Rounding}.lean`, `frontend/tpuverify/{roundoff,cert_gen}.py`
   - Regression tests: reject `rho_L >= 1` and `arg_err > 1` (never negative `eps_abs`), verify `dtype_chain` detects implicit `Precision.DEFAULT` `f32 -> bf16` MXU truncation, verify `load_v6e_calibration("validate/results_v6e1.json")` reads nested `"checks"`, verify `rsqrt_u` is wired into `qk_norm_rope_roundoff`, verify `mask_frac > 0` for finite-masked kernels, verify `cert_gen.py` omits positive certs for `FAILED` kernels, and run `lake build` sequentially (monitoring RAM on 0-swap hosts).
4. **Phase 4 — Suite Kernels, Drivers, Validation, Docs, & CI** (`BUG-S01`, `BUG-M07`, `BUG-M09`, `README.md`)
   - Files: `examples/{portable_v6e_suite,run_v6e,run_all,kernels,scan_5repos}.py`, `validate/*`, `probe/*`, `.github/workflows/lean_action_ci.yml`, `README.md`
   - Regression tests: verify `PS.gmm_fn(..., existing_out=full(42.0))` with `gs = [64, 0, 0, 0]` preserves `42.0` (no `NaN`) on `rows [128:256]`, verify `run_v6e.py` executes Level C on `v6e.exp2_online_softmax` and `v6e.flash_attn[single-step]`, and run full `pytest -v tests/test_pallaslean_v6e.py` + `JAX_PLATFORMS=cpu python3 validate/tpu_validate_v6e.py --interpret --skip-oob-halts --out /tmp/dry_v6e.json`.
