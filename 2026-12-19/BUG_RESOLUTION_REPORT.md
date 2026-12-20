# PallasLean-v6e Comprehensive Bug Resolution & Formal Hardware Verification Report

> **Purpose**: Authoritative, zero-omission engineering, formal-proof, numerical-analysis, compiler-analysis, and live Cloud TPU silicon verification record documenting the complete resolution of all 45 bugs catalogued in `2026-12-19/BUG_AUDIT_REPORT.md`, alongside multi-agent session provenance and operational playbooks for future AI agents working on `PallasLean-v6e`.
> **Repository**: `/root/PallasLean-v6e`
> **Baseline Audited Commit**: `98f485d` (`Initial release: PallasLean-v6e formal verification toolkit for TPU v6e`) on branch `main`
> **Resolution Date**: `2026-12-19`
> **Archive Directory**: `/root/PallasLean-v6e/2026-12-19/`
> **Paired Audit Catalogue**: `/root/PallasLean-v6e/2026-12-19/BUG_AUDIT_REPORT.md`
> **Final Verification Verdict**: **`45 / 45 PASS` (`0` defects remaining)** — `lake build` exit `0` (`18,311` jobs, `0` `sorry`/`admit`/`axiom`), **`212 / 212`** Lean 4 declarations clean under `#print axioms` (`{propext, Classical.choice, Quot.sound}` only) + **`6 / 6`** forged `eps_frac = Fr(0)` certificates rejected by Lean 4 (`returncode != 0`), **`115 passed, 1 skipped, 0 failed`** in full `pytest -v` (`64 passed, 1 skipped, 0 failed` in consolidated `tests/test_pallaslean_v6e.py`), **`20 / 20`** live Cloud TPU `v6e-1` & `v6e-8` silicon tests passing exact `fractions.Fraction` bounds + 8-chip ICI determinism, **`13 / 13`** valid kernels + scoped VMEM OOM guard verified on real `libtpu 0.0.42.1` Final LLO bundles (`67` bundle records, `5 / 5` aliased buffer donations active), and **`$0.00/hr`** active Cloud TPU burn (`0` active nodes, `0` queued resources).

---

## 1. Resolution Provenance, Complete `agy` Session & Sub-Agent Registry, Cloud TPU Hardware Nodes, & Future-Agent Playbook

### 1.1 Complete `agy` Session & Sub-Agent Registry (All 12 Sessions / Agents)

Future AI agents can inspect every reasoning trace, Z3/SymPy derivation, Lean 4 proof iteration, IAP-SSH Cloud TPU execution log, and intermediate diff across both the **Audit Phase (3 sessions)** and the **Resolution & Hardware Verification Campaign (9 sessions)** using the `agy` conversation IDs and local JSONL transcripts below. Start with `transcript.jsonl` (compact) and inspect specific lines in `transcript_full.jsonl` whenever `truncated_fields` is non-empty.

| Phase / Wave | Role | Agent Type & Model | `agy` Session / Conversation ID | Conversation URI | Exclusive File Partition / Scope & Artifacts | Local Transcript Paths |
|---|---|---|---|---|---|---|
| **Audit Phase** | **Audit Coordinator & Empirical Verifier** | Primary (`Gemini Carbon (High)`) | `d832a528-4cfc-4831-88e3-89a74a1d9eee` | `conversation://d832a528-4cfc-4831-88e3-89a74a1d9eee` | Full repository read against baseline `98f485d`, Cloud TPU v6e/v7x & `jax._src.tpu_info` / `jax._src.pallas.mosaic.lowering` source cross-checks, live Python/JAX/Z3/SymPy counterexample execution, and authoring of `2026-12-19/BUG_AUDIT_REPORT.md`. | Compact: `/root/.gemini/antigravity-cli/brain/d832a528-4cfc-4831-88e3-89a74a1d9eee/.system_generated/logs/transcript.jsonl`<br>Full: `/root/.gemini/antigravity-cli/brain/d832a528-4cfc-4831-88e3-89a74a1d9eee/.system_generated/logs/transcript_full.jsonl` |
| **Audit Phase** | **Audit Sub-Agent 1: `Static Verifier & Compiler Auditor`** | `research` | `d1b906a5-3325-426f-92a6-f1ebd0307078` | `conversation://d1b906a5-3325-426f-92a6-f1ebd0307078` | Exhaustive line-by-line audit & live counterexamples across `frontend/tpuverify/{extract,obligations,interp,z3dom,symdom,level_c,mosaic,llo_verify,loader}.py`, `examples/*.py`, `validate/*.py`, `validate/*.sh`, `probe/*.py`, and `.github/workflows/lean_action_ci.yml`. | Compact: `/root/.gemini/antigravity-cli/brain/d1b906a5-3325-426f-92a6-f1ebd0307078/.system_generated/logs/transcript.jsonl`<br>Full: `/root/.gemini/antigravity-cli/brain/d1b906a5-3325-426f-92a6-f1ebd0307078/.system_generated/logs/transcript_full.jsonl` |
| **Audit Phase** | **Audit Sub-Agent 2: `Formal Math & Numerical Roundoff Auditor`** | `research` | `e338f34b-6738-47a8-851e-e9c867ee6e42` | `conversation://e338f34b-6738-47a8-851e-e9c867ee6e42` | Exhaustive floating-point round-off, finite-mask, and Lean 4 formal proof audit across `PallasLean/*.lean`, `frontend/tpuverify/{roundoff,cert_gen}.py`, `examples/{portable_v6e_suite,run_v6e,run_all}.py`, and `validate/{tpu_validate_v6e,aot_compile_v6e}.py`. | Compact: `/root/.gemini/antigravity-cli/brain/e338f34b-6738-47a8-851e-e9c867ee6e42/.system_generated/logs/transcript.jsonl`<br>Full: `/root/.gemini/antigravity-cli/brain/e338f34b-6738-47a8-851e-e9c867ee6e42/.system_generated/logs/transcript_full.jsonl` |
| **Resolution Lead** | **Lead Agent Carbon: Strategic Multi-Agent Coordinator** | Primary (`Gemini Carbon (High)`) | `ec73c251-8069-46de-b25f-c9ba7ff15b75` | `conversation://ec73c251-8069-46de-b25f-c9ba7ff15b75` | Strictly strategic-only coordinator (zero direct operational edits or shell commands): designed disjoint file-ownership partitions across 8 specialist child agents, connected peer messaging, enforced `/tmp/pallaslean_heavy.lock` RAM safety, gated Wave 2B Carbon remediations, and signed off the 45/45 verification gate. | Compact: `/root/.gemini/antigravity-cli/brain/ec73c251-8069-46de-b25f-c9ba7ff15b75/.system_generated/logs/transcript.jsonl`<br>Full: `/root/.gemini/antigravity-cli/brain/ec73c251-8069-46de-b25f-c9ba7ff15b75/.system_generated/logs/transcript_full.jsonl` |
| **Wave 1** | **Child 1: `Static Verifier Core Engineer`** | `pallas_peer_engineer` (`pro` / Helium) | `123c07af-d826-45b3-aa1d-c93f67ec8431` | `conversation://123c07af-d826-45b3-aa1d-c93f67ec8431` | Exclusive owner of `frontend/tpuverify/{loader,extract,interp,z3dom,symdom,obligations,level_c}.py` and `tests/test_bugs_ac_core.py` (resolved `BUG-M08`, `BUG-A01`–`BUG-A09`, `BUG-C01`–`BUG-C08`, and the `obligations.py` portion of `BUG-M07`). | Compact: `/root/.gemini/antigravity-cli/brain/123c07af-d826-45b3-aa1d-c93f67ec8431/.system_generated/logs/transcript.jsonl`<br>Full: `/root/.gemini/antigravity-cli/brain/123c07af-d826-45b3-aa1d-c93f67ec8431/.system_generated/logs/transcript_full.jsonl` |
| **Wave 1** | **Child 2: `Mosaic and LLO Engineer`** | `pallas_peer_engineer` (`pro` / Helium) | `0a30023d-1903-4917-a40c-b4c9c0aa3ca0` | `conversation://0a30023d-1903-4917-a40c-b4c9c0aa3ca0` | Exclusive Wave 1 owner of `frontend/tpuverify/{arch,mosaic,llo_verify}.py`, `validate/{aot_compile_v6e,aot_compile_v7x}.py`, and `tests/test_bugs_mosaic_llo.py` (resolved `BUG-B08` arch registry, `BUG-M01`–`BUG-M03`, `BUG-M06`, and initial `BUG-M04`/`BUG-M05`). | Compact: `/root/.gemini/antigravity-cli/brain/0a30023d-1903-4917-a40c-b4c9c0aa3ca0/.system_generated/logs/transcript.jsonl`<br>Full: `/root/.gemini/antigravity-cli/brain/0a30023d-1903-4917-a40c-b4c9c0aa3ca0/.system_generated/logs/transcript_full.jsonl` |
| **Wave 1** | **Child 3: `Lean4 and Roundoff Mathematician`** | `pallas_peer_engineer` (`pro` / Helium) | `3e112184-c72d-4f98-9a11-8bb811377a06` | `conversation://3e112184-c72d-4f98-9a11-8bb811377a06` | Installed `elan` + Lean `v4.37.0-rc1` + Mathlib `.olean` cache; exclusive Wave 1 owner of `PallasLean/*.lean`, `frontend/tpuverify/{roundoff,cert_gen}.py`, and `tests/test_bugs_lean_roundoff.py` (resolved `BUG-D01`–`BUG-D10`, `BUG-B02`–`BUG-B08`, and initial `BUG-B01`). | Compact: `/root/.gemini/antigravity-cli/brain/3e112184-c72d-4f98-9a11-8bb811377a06/.system_generated/logs/transcript.jsonl`<br>Full: `/root/.gemini/antigravity-cli/brain/3e112184-c72d-4f98-9a11-8bb811377a06/.system_generated/logs/transcript_full.jsonl` |
| **Wave 1** | **Child 4: `Suite and TPU Hardware Engineer`** | `pallas_peer_engineer` (`pro` / Helium) | `e135f722-d448-4d12-b717-4d8ed6895caf` | `conversation://e135f722-d448-4d12-b717-4d8ed6895caf` | Exclusive Wave 1 owner of `examples/*`, `validate/*` (except AOT scripts), `probe/*`, `.github/workflows/lean_action_ci.yml`, `README.md`, `README_zh.md`, and `tests/test_bugs_suite_drivers.py` (resolved `BUG-S01`, `BUG-M07`, `BUG-M09`, cross-cutting Level C/D driver wiring, and live Cloud TPU `v6e-1` & `v6e-8` silicon validation). | Compact: `/root/.gemini/antigravity-cli/brain/e135f722-d448-4d12-b717-4d8ed6895caf/.system_generated/logs/transcript.jsonl`<br>Full: `/root/.gemini/antigravity-cli/brain/e135f722-d448-4d12-b717-4d8ed6895caf/.system_generated/logs/transcript_full.jsonl` |
| **Wave 2 & Final Gate** | **Child 5: `Independent Formal Auditor`** | `pallas_formal_auditor` (**`Gemini Carbon (High)`**) | `915ce2e8-b530-4643-b6ee-4191e5dd99d1` | `conversation://915ce2e8-b530-4643-b6ee-4191e5dd99d1` | Exclusive owner of `tests/test_pallaslean_v6e.py` and `2026-12-19/BUG_RESOLUTION_REPORT.md`: performed deep Carbon diff audit catching Round-1 defects in `BUG-B01`, `BUG-M04`, and `BUG-M05`; proved architectural soundness of `has_shalt == False` on `inlined_call` callees; consolidated all 45 explicit bug-ID regression tests into `tests/test_pallaslean_v6e.py`; ran 212-declaration `#print axioms` audit, 6/6 `eps_frac=0` Lean rejection checks, and exact `Fraction` silicon/LLO audits. | Compact: `/root/.gemini/antigravity-cli/brain/915ce2e8-b530-4643-b6ee-4191e5dd99d1/.system_generated/logs/transcript.jsonl`<br>Full: `/root/.gemini/antigravity-cli/brain/915ce2e8-b530-4643-b6ee-4191e5dd99d1/.system_generated/logs/transcript_full.jsonl` |
| **Wave 2B Remediation** | **Child 6: `Carbon Lean Cert Remediator`** | `pallas_peer_engineer` (**`Gemini Carbon (High)`**) | `38d349c8-24d9-4334-8d2c-caa1abaa5c38` | `conversation://38d349c8-24d9-4334-8d2c-caa1abaa5c38` | Authored initial closed-form Lean 4 rounding formulas in `PallasLean/Rounding.lean` and fixed `examples/kernels.py:98` (`spec_tol=Fr(1, 25)`) before hitting a 5m API stream idle timeout; progress cleanly inherited and completed by Child 8. | Compact: `/root/.gemini/antigravity-cli/brain/38d349c8-24d9-4334-8d2c-caa1abaa5c38/.system_generated/logs/transcript.jsonl`<br>Full: `/root/.gemini/antigravity-cli/brain/38d349c8-24d9-4334-8d2c-caa1abaa5c38/.system_generated/logs/transcript_full.jsonl` |
| **Wave 2B Remediation** | **Child 7: `Carbon LLO and AOT Remediator`** | `pallas_peer_engineer` (**`Gemini Carbon (High)`**) | `d8464f29-2181-4e50-a13d-9c654ddbae51` | `conversation://d8464f29-2181-4e50-a13d-9c654ddbae51` | Eliminated Round-1 defects in `BUG-M04` (`vmatprep`/`vmatpush` slot exclusion, `compiler-scheduling-barrier`/`inlined_call_operand` & quoted-string filtering in `llo_verify.py`) and `BUG-M05` (`jax 0.10.2` `tpu_info`/`TPU v6 lite` `donate_argnums` & `mosaic_names` in `mosaic.py` + `aot_compile_v6e.py`), and regenerated real `v6e-1` `validate/aot_v6e_out/aot_v6e_results.json`. | Compact: `/root/.gemini/antigravity-cli/brain/d8464f29-2181-4e50-a13d-9c654ddbae51/.system_generated/logs/transcript.jsonl`<br>Full: `/root/.gemini/antigravity-cli/brain/d8464f29-2181-4e50-a13d-9c654ddbae51/.system_generated/logs/transcript_full.jsonl` |
| **Wave 2B Remediation** | **Child 8: `Carbon Lean Cert Finisher`** | `pallas_peer_engineer` (**`Gemini Carbon (High)`**) | `a6188881-798b-4795-a03a-df147ec76da0` | `conversation://a6188881-798b-4795-a03a-df147ec76da0` | Completed 2,490-line `PallasLean/Rounding.lean` with cubic upper-bound companions (`powUpBinomCubic`, `*_le_fast`), implemented non-vacuous `round_cert_*`/`mask_bound_cert_*`/`satisfies_cert_*` emission in `cert_gen.py`, regenerated `PallasLean/Certificates.lean`, `examples/results_v6e.json`, and `REPORT_v6e.md`, and proved 6/6 Lean rejections of forged `eps_frac = Fr(0)`. | Compact: `/root/.gemini/antigravity-cli/brain/a6188881-798b-4795-a03a-df147ec76da0/.system_generated/logs/transcript.jsonl`<br>Full: `/root/.gemini/antigravity-cli/brain/a6188881-798b-4795-a03a-df147ec76da0/.system_generated/logs/transcript_full.jsonl` |

---

### 1.2 Cloud TPU v6e Hardware Nodes, Software Environments, & Billing Closure

All hardware calibrations, positive numerical bounds, 8-chip ICI determinism checks, negative hardware-bug reproducers, and `libtpu` Final LLO VLIW bundle compilations were executed on real Google Cloud Spot TPU v6e (Trillium) nodes managed autonomously via `tpu-manager` (`project-e30b66cc-dc5b-416b-8ff`):

| Cloud TPU Node Name | Accelerator & Topology | GCP Zone | Acquisition Purpose & Agent | Software Environment on TPU VM | Committed Artifacts Produced | Teardown & Billing Status |
|---|---|---|---|---|---|---|
| `pallas-v6e-1-6db6fab8-asouth1c` | `v6e-1` (1 chip, 1 TensorCore, `TPU v6 lite`) | `asia-south1-c` | Wave 1 live single-chip silicon validation + initial AOT run (Child 4) | `jax 0.10.2`, `jaxlib 0.10.2`, `libtpu 0.0.42.1-nightly20260403`, `numpy 2.5.5` | `validate/results_v6e1.json` (`19/19` tests `ok=True`, `1` multi-chip skipped on 1-device host; `104.78s`) | Deleted via `tpu-manager delete` immediately after run |
| `pallas-v6e-8-20398926-asouth1c` | `v6e-8` (8 chips, `2x4` ICI torus, `TPU v6 lite`) | `asia-south1-c` | Wave 1 live 8-chip silicon validation + 8-chip `pmap` Pallas + `lax.psum` ICI check (Child 4) | `jax 0.10.2`, `jaxlib 0.10.2`, `libtpu 0.0.42.1-nightly20260403`, `numpy 2.5.5` | `validate/results_v6e8.json` & `validate/results_v6e.json` (`20/20` tests `ok=True`, `cross_chip_output_max_diff=0.0`, `ici_psum_max_err=0.0`; `129.07s`) | Deleted via `tpu-manager delete` immediately after run |
| `pallas-v6e-1-cf308b09-asouth1c` | `v6e-1` (1 chip, 1 TensorCore, `TPU v6 lite`) | `asia-south1-c` | Wave 2B clean regeneration of Final LLO bundles with `donate_argnums` & fixed `llo_verify.py` (Child 7) | `jax 0.10.2`, `jaxlib 0.10.2`, `libtpu 0.0.42.1-nightly20260403`, `numpy 2.5.5` | `validate/aot_v6e_out/aot_v6e_results.json` (`13/13` valid workloads compiled + `vmem_overflow_guard@64MiB` OOM / `@96MiB` OK; `5/5` aliased buffer donations active) | Deleted via `tpu-manager delete` immediately after run |

* **Local CPU Verification Host Environment (`/root/PallasLean-v6e`)**:
  - **OS / CPU / Memory**: Linux x86_64, `4` vCPUs, **`7.8 GiB` RAM, `0 B` swap**.
  - **Python Environment**: `/root/.cache/uv/environments-v2/a18ede1e7dd8e4d9/49fe2feb64824f22/bin/python` (Python `3.12.3`, `jax 0.12.1`, `jaxlib 0.12.1`, `z3-solver`, `sympy 1.14.0`, `numpy`, `pytest 9.2.0`).
  - **Lean 4 Toolchain**: `~/.elan/bin/lake` & `~/.elan/bin/lean` (`leanprover/lean4:v4.37.0-rc1`, Mathlib `v4.37.0-rc1` precompiled `.olean` cache).
* **Final Cloud Billing Closure (`tpu-manager status --json` at `2026-12-19T20:36:04Z`)**:
  ```json
  {
    "project": "project-e30b66cc-dc5b-416b-8ff",
    "timestamp": "2026-12-19T20:36:04Z",
    "local_currency": "BRL",
    "active_nodes": [],
    "queued_resources": [],
    "active_burn_usd_per_hour": 0.0,
    "active_burn_local_per_hour": 0.0
  }
  ```

---

### 1.3 Operational Playbook & Key Technical Lessons for Future Agents

1. **Mandatory Host RAM Serialization (`7.8 GiB` RAM, `0 B` Swap)**:
   - Concurrent `lake build` / `lake env lean` / `pytest` / JAX-CPU processes will exhaust `7.8 GiB` RAM and trigger kernel OOM kills. **Always** wrap heavy commands in:
     ```bash
     flock -w 900 /tmp/pallaslean_heavy.lock env JAX_PLATFORMS=cpu PATH="$HOME/.elan/bin:$PATH" <cmd>
     ```
   - Use the pre-built UV environment binaries directly (avoiding `uv run` network/lock overhead):
     - Python: `/root/.cache/uv/environments-v2/a18ede1e7dd8e4d9/49fe2feb64824f22/bin/python`
     - Pytest: `/root/.cache/uv/environments-v2/a18ede1e7dd8e4d9/49fe2feb64824f22/bin/pytest`

2. **`jax 0.10.2` (Cloud TPU VM) vs `jax 0.12.1` (Local CPU Host) Compatibility Traps**:
   - **Module relocation**: `jax 0.12.1` exposes `jax._src.tpu_info`, whereas `jax 0.10.2` keeps it at `jax._src.pallas.mosaic.tpu_info`. Always import with `try: from jax._src import tpu_info except ImportError: from jax._src.pallas.mosaic import tpu_info` (implemented in `frontend/tpuverify/mosaic.py:21-24`).
   - **Device-kind string**: `jax 0.10.2`'s `chip_version_from_device_kind` recognizes `"TPU v6 lite"` rather than `"TPU v6e"`. `tpu_context("v6e")` (`mosaic.py:114-127`) automatically probes `("TPU v6e", "TPU v6 lite")` and selects the first recognized string so Mosaic lowering and `_derive_alias_info` work identically across both JAX versions.
   - **`libtpu` offline AOT topology**: `libtpu 0.0.42.1`'s `get_topology_for_devices` rejects `"v6e=1x1"` in offline mode (`UNIMPLEMENTED: Failed to find topology`) unless `"v6e=2x2"` is requested (`aot_compile_v6e.py:194-224`) or real TPU hardware devices (`jax.devices("tpu")[:1]`) are used when executing directly on a `v6e-1` VM.

3. **Lean 4 Fast-`norm_num` Engineering (`powUpBinomCubic` vs Exact `(1 + u)^k` Blowup)**:
   - Evaluating exact powers like `(1 + 2^-24)^1023` or `(1 + 2^-24)^255` directly inside Lean 4 `norm_num` produces rationals with $>24{,}500$-bit denominators (`2^(24*1023)`), timing out Lean's kernel/tactic evaluator.
   - `PallasLean/Rounding.lean:625-658` solves this without weakening certificate statements: every `round_cert_<kid>` theorem states the **exact** closed-form formula (`gmmErrFormula`, `qkNormRopeErrFormula`, `softmaxThenPvErrFormula`, `onlineNormalizedErrFormula`, `onlineExp2NormalizedErrFormula`), then transitions via a proven monotonicity theorem (`*_le_fast`) to a cubic binomial upper bound `powUpBinomCubic k u = 1 + k*u + k^2*u^2 + k^3*u^3` (valid for all $0 \le u$ and $k \cdot u \le 1$ via `one_add_pow_le_powUpBinomCubic`), which `norm_num` discharges in $<2\text{ s}$!

4. **Final LLO `has_shalt == False` vs `shalt.err` Semantics on `inlined_call` Sub-Programs**:
   - In `libtpu` (`0.0.42.1` and `0.0.50`), individual Pallas Mosaic kernels (`*-v6e_<name>.1-*-final_bundles.txt`) are compiled as `inlined_call` sub-program callees invoked by the top-level program (`TLP`) and return to `TLP` rather than halting the TensorCore (bare `shalt` appears only in `<late-finalization>`).
   - Inside kernel sub-programs, the only `shalt*` instructions are predicated `shalt.err` trap handlers emitted for DMA `BoundsCheck` assertions. Pre-fix `llo_verify.py` reported `has_shalt == True` on 28/56 bundles solely because `"shalt" in "shalt.err"` matched `BoundsCheck` traps (`HEAD.has_shalt <==> dma_bounds_checks > 0` across all 56/56 bundles). Excluding `shalt.err` (`llo_verify.py:415-417`) makes `has_shalt` accurately reflect normal TensorCore halt instructions (`False` on `inlined_call` callees, `True` on top-level/finalization programs).

5. **CPU `interpret=True` Shared-Buffer Aliasing vs Real TPU VMEM/HBM Pipeline Semantics**:
   - On real TPU v6e/v7x hardware, `v6e.gmm[quant_midrun_reset]` loads `out_ref` into a VMEM tile register, wipes `acc` on `jb == 1` (`first_time` bug forgetting `jb > 0`), and writes `existing_out + b1 = 10 + 0 = 10.0` (losing `b0 = 256.0`). Under JAX CPU `interpret=True`, `out_ref[...]` mutates the shared NumPy output array in place at the end of `(jb=0, kb=1)` before `(jb=1, kb=0)` re-reads `out_ref[...]`, masking the bug in CPU interpret mode (`266.0`) while real TPU silicon (`validate/results_v6e1.json`, `results_v6e8.json`) reproduces `got_mean = 10.0` (`b0_wiped_bug_reproduced = True`) and `obligations.py` statically catches `no-midrun-reset[scratch0] = FAILED`.

---

## 2. Executive Summary & Master Resolution Index of All 45 Bugs

| ID | Status | Original Severity | Modified Production Files | Resolving & Auditing Agents | Regression Test in `tests/test_pallaslean_v6e.py` | Resolution Summary |
|---|---|---|---|---|---|---|
| `BUG-S01` | **RESOLVED & VERIFIED** | CRITICAL | `examples/{portable_v6e_suite,kernels,scan_5repos}.py`, `validate/tpu_validate_v6e.py` | Child 4; Audited: Child 5 | `test_bug_s01_gmm_existing_out_aliases_and_unvisited_tiles` | Dynamic `input_output_aliases={existing_arg_idx: 0}` added to `gmm_fn`; contradictory `cov` clause in `_gmm_requires` replaced with true `make_gmm_metadata` invariant supporting partial M-tile coverage (`gs=[64,0,0,0]` preserves `42.0`, zero `NaN` on silicon & CPU). |
| `BUG-D01` | **RESOLVED & VERIFIED** | CRITICAL SOUNDNESS | `frontend/tpuverify/roundoff.py`, `examples/{portable_v6e_suite,run_v6e,run_all}.py`, `validate/tpu_validate_v6e.py` | Child 3, Child 4; Audited: Child 5 | `test_bug_d01_implicit_mxu_bf16_dtype_chain_and_adversarial` | `dtype_chain` inspects `dot_general` `precision` (`DEFAULT` $\to$ 1-pass `bfloat16`, `HIGH` $\to$ `bf16x3`, `HIGHEST` $\to$ `float32`); `_dot_fp32` sets `Precision.HIGHEST` when both operands are `fp32`; `_score_err`/`online_normalized` propagate implicit operand truncation (`511/4096` adversarial silicon err drops from `0.031` to `1.15e-8`). |
| `BUG-D02` | **RESOLVED & VERIFIED** | CRITICAL SOUNDNESS | `frontend/tpuverify/roundoff.py`, `examples/{portable_v6e_suite,run_v6e,kernels}.py`, `validate/tpu_validate_v6e.py` | Child 3, Child 4, Child 6/8; Audited: Child 5 | `test_bug_d02_qk_norm_rope_roundoff_rms_rsqrt_eps_cossin` | Precondition relaxed to non-degenerate `min_rms = 1/2` (`spec_tol = 1/25`); `qk_norm_rope_roundoff` incorporates calibrated `rsqrt_u`, `fl32(eps)` representation error, `bf16` `cos_sin` input quantization, and full 4-op RoPE rounding (`silicon 0.01109 <= eps 0.03137 <= 0.04`). |
| `BUG-D03` | **RESOLVED & VERIFIED** | CRITICAL SOUNDNESS | `frontend/tpuverify/{roundoff,cert_gen}.py` | Child 3; Audited: Child 5 | `test_bug_d03_rho_ge_one_rejected_no_negative_eps` | Domain guards in `softmax_then_pv`, `online_normalized`, `online_exp2_normalized`, and `cert_gen.py` raise `ValueError` whenever `rho_l >= 1`, `rho_L >= 1`, or any bound/tolerance is negative. |
| `BUG-D04` | **RESOLVED & VERIFIED** | HIGH SOUNDNESS | `frontend/tpuverify/roundoff.py`, `PallasLean/Rounding.lean` | Child 3; Audited: Child 5 | `test_bug_d04_exp_rel_domain_and_active_ftz_etae` | `exp_rel` ($0 \le d \le 1$) and `exp2_rel` ($0 \le d \cdot \ln 2 \le 1$) enforce domain bounds and match `PallasLean.exp_rel_err`/`exp2_rel_err`; `etae`/`etae2` FTZ floors actively propagate through all attention bounds. |
| `BUG-D05` | **RESOLVED & VERIFIED** | HIGH SOUNDNESS | `frontend/tpuverify/roundoff.py` | Child 3; Audited: Child 5 | `test_bug_d05_bf16_mul_subnormal_ftz_leaf_underflow` | `_dot_leaf_err` and `gmm_roundoff`/`quant_gmm_roundoff` include per-product `ETA["float32"] = 2^-126` subnormal FTZ underflow on `bf16 * bf16` products alongside `u_mul` when operands exceed `bf16`. |
| `BUG-D06` | **RESOLVED & VERIFIED** | HIGH SOUNDNESS | `frontend/tpuverify/roundoff.py` | Child 3; Audited: Child 5 | `test_bug_d06_score_comp_abs_and_scale_rep_err` | `_score_err` and `_score2_err` compute `s_comp_abs` (bounding computed $|\tilde{s}_j|$ prior to max-subtraction) and add exact `_f32_rep_err(scale)` and `_f32_bracket_err_and_abs(scale * LOG2E)` errors. |
| `BUG-D07` | **RESOLVED & VERIFIED** | HIGH SOUNDNESS | `frontend/tpuverify/roundoff.py`, `PallasLean/Rounding.lean` | Child 3, Child 8; Audited: Child 5 | `test_bug_d07_separated_ftz_floor_when_v_abs_lt_1` | Split `_rel_sum` into `_rel_sum_rel` (scaled by `v_abs`) and `_rel_sum_eta` (unscaled additive FTZ floor, never shrunk when `v_abs < 1`), accumulated across all `n_blocks` tiles. |
| `BUG-D08` | **RESOLVED & VERIFIED** | HIGH SOUNDNESS | `frontend/tpuverify/roundoff.py`, `examples/{run_v6e,run_all}.py`, `validate/tpu_validate_v6e.py` | Child 3, Child 4; Audited: Child 5 | `test_bug_d08_online_div_pcast_crossterms_lse2_and_quant_gmm` | `online_normalized` models `DivModel`, `p_cast`, and exact `(1 + u32)^n_blocks` cross-terms; `online_exp2_normalized` includes `o * (1/l)` multiplication rounding and `lse_eps_abs`; added `quant_gmm_roundoff` for block-quantized GMM. |
| `BUG-D09` | **RESOLVED & VERIFIED** | HIGH SOUNDNESS | `frontend/tpuverify/roundoff.py`, `examples/{run_v6e,run_all}.py`, `validate/tpu_validate_v6e.py` | Child 3, Child 4; Audited: Child 5 | `test_bug_d09_default_exp_ue_nested_checks_schema_and_div_cal` | `DEFAULT_EXP_UE = Fr(1, 125_000)` ($8\times 10^{-6} > 2 \times 3.854\times 10^{-6}$); `load_v6e_calibration` parses nested `"checks"` + top-level keys; `run_all.py` uses outward `_safe_2x_rel`; `div_calibration` sweeps 2-operand `x / d` across `2^[-30..30]`. |
| `BUG-D10` | **RESOLVED & VERIFIED** | HIGH SOUNDNESS | `frontend/tpuverify/{roundoff,cert_gen}.py`, `examples/{portable_v6e_suite,run_v6e}.py`, `PallasLean/{Rounding,Certificates}.lean` | Child 3, Child 4, Child 8; Audited: Child 5 | `test_bug_d10_finite_mask_error_and_ab_causal_no_nan` | Added `finite_mask_error` & Lean `finiteMaskBound_sound`/`finiteMaskBound2_sound` (`mask_bound_cert_*` with `mask_rat = 1/10^9 > 0`); replaced additive `s + F32_MASK` with `jnp.where(causal_keep, s, F32_MASK)` preventing `-inf -> NaN` overflow when combined with `ab = F32_MASK`. |
| `BUG-A01` | **RESOLVED & VERIFIED** | CRITICAL SOUNDNESS | `frontend/tpuverify/obligations.py` | Child 1; Audited: Child 5 | `test_bug_a01_midrun_reset_after_prior_read` | Separated `bp.inits` (`writes_full ∧ ¬prior_r` for `init-at-start`) from `bp.overwrites_full` (unconditional full overwrite even after an earlier read, checked by `no-midrun-reset`). |
| `BUG-A02` | **RESOLVED & VERIFIED** | CRITICAL SOUNDNESS | `frontend/tpuverify/obligations.py` | Child 1; Audited: Child 5 | `test_bug_a02_chained_squeezed_ndindexer_and_branch_boxes` | Implemented `_transforms_cover_full` composition across chained/squeezed `NDIndexer` chains, fixed integer-indexed dimension collapse in `_static_slice_box`, and propagated conditional `(guard, box)` `written_boxes` through `cond` branches into `_box_covered`. |
| `BUG-A03` | **RESOLVED & VERIFIED** | CRITICAL SOUNDNESS | `frontend/tpuverify/obligations.py` | Child 1; Audited: Child 5 | `test_bug_a03_dma_start_partial_and_unwaited` | `dma_start` records pending `(sem_key, dst_ref, full_cov, box, guard)` entries; full/box write credit is granted only upon a matching `dma_wait` on the same semaphore in the same execution step. |
| `BUG-A04` | **RESOLVED & VERIFIED** | CRITICAL SOUNDNESS | `frontend/tpuverify/obligations.py` | Child 1; Audited: Child 5 | `test_bug_a04_dynamic_dma_oob_and_hbm_write_coverage` | Added `_check_dma_bounds` verifying symbolic Z3 slice ranges for every `dma_start`/`dma_wait` and `_hbm_dma_coverage` tracking guarded HBM DMA writes for `memory_space=pl.ANY` outputs (`write-at-end` & `coverage`). |
| `BUG-A05` | **RESOLVED & VERIFIED** | CRITICAL SOUNDNESS | `frontend/tpuverify/{extract,obligations}.py` | Child 1; Audited: Child 5 | `test_bug_a05_bounded_slice_element_overlap_pad_lo_and_alias_race` | `extract.py` preserves 4-tuple `("element", sz, pad_lo, pad_hi)` & `"bounded_slice"`; `Ctx.block_index_structured` verifies all index-map dims without `zip` truncation; `_blocks_overlap` checks half-open `[lo, hi)` element intervals for `parallel-race` including cross-core `input_output_aliases` RW hazards. |
| `BUG-A06` | **RESOLVED & VERIFIED** | HIGH SOUNDNESS | `frontend/tpuverify/obligations.py` | Child 1; Audited: Child 5 | `test_bug_a06_prefetch_body_oob_scalar_and_vector` | `_pf_transforms_record` / `_pf_get_record` eagerly record `0 <= idx < dim` bounds for every scalar and multi-D slice access on SMEM prefetch refs across all nested jaxprs; `_unwrap_jaxpr` preserves `ClosedJaxpr.consts`. |
| `BUG-A07` | **RESOLVED & VERIFIED** | HIGH SOUNDNESS | `frontend/tpuverify/{obligations,interp}.py` | Child 1; Audited: Child 5 | `test_bug_a07_while_cond_nconsts_scan0_and_run_scoped` | `_while_arg_lists` slices `invars[cond_nconsts + body_nconsts:]` and analyzes `cond_jaxpr`; `while` gates body effects on symbolic `entry_cond` (`0`-trip safe); `scan(length=0)` is a no-op; `run_scoped` allocates fresh VMEM/semaphore refs (`junk` in `Interp`, `init-at-start` in `obligations.py`). |
| `BUG-A08` | **RESOLVED & VERIFIED** | HIGH SOUNDNESS | `frontend/tpuverify/obligations.py` | Child 1; Audited: Child 5 | `test_bug_a08_dyn_grid_zero_and_4d_scratch_midrun_reset` | Relaxed dynamic grid domain to `0 <= g <= 65536` (covering 0-step grids `num_active = 0`); replaced `p[:-1]` heuristic with `_scratch_partition` inferring parallel vs reduction grid dimensions from output `BlockSpec` index maps. |
| `BUG-A09` | **RESOLVED & VERIFIED** | HIGH SOUNDNESS | `frontend/tpuverify/obligations.py` | Child 1; Audited: Child 5 | `test_bug_a09_termination_per_semaphore_path_and_loop_balance` | Rewrote `_check_termination` as a path-sensitive Z3 symbolic semaphore delta analyzer (`delta[sem] == 0` on all reachable paths, rejecting unbalanced `cond` branches, `scan` multiplier mismatches, cross-semaphore waits, and `while` loops with non-zero per-iteration delta). |
| `BUG-C01` | **RESOLVED & VERIFIED** | CRITICAL SOUNDNESS | `frontend/tpuverify/{symdom,level_c}.py` | Child 1; Audited: Child 5 | `test_bug_c01_symdom_max_vs_min_and_flash_minimum_rejected` | Implemented distinct `SymMax` and `SymMin` symbolic lattice nodes in `SymDom` plus Z3 `_check_is_max` verification (`m >= old_m ∧ m >= blk_scores`) in `level_c.py` (swapping `jnp.maximum` $\to$ `jnp.minimum` now returns `FAILED`). |
| `BUG-C02` | **RESOLVED & VERIFIED** | CRITICAL SOUNDNESS | `frontend/tpuverify/level_c.py`, `examples/{portable_v6e_suite,level_c_specs}.py` | Child 1, Child 4; Audited: Child 5 | `test_bug_c02_universal_coverage_qkr_heads_and_gmm_cols_maps` | Eliminated corner-only spot-checking: `check_qk_norm_rope` checks all Q/K heads, rows, and RoPE pairs + V-column isolation; `check_gmm_step` universally quantifies `(r, c)` + `g_map`/`t_map` bindings; `_check_step_z3_universal` proves universal `(row, col)` online softmax invariants in Z3. |
| `BUG-C03` | **RESOLVED & VERIFIED** | CRITICAL SOUNDNESS | `frontend/tpuverify/level_c.py` | Child 1; Audited: Child 5 | `test_bug_c03_kimi_attn_res_full_mixture_and_dead_bank` | Rewrote `check_kimi_attn_res` to prove the full RMSNorm + shift-invariant 5-source softmax weighted mixture across all output lanes alongside dead-bank non-interference (rejecting constant-zero & corrupted-weight kernels). |
| `BUG-C04` | **RESOLVED & VERIFIED** | HIGH SOUNDNESS | `frontend/tpuverify/{level_c,cert_gen}.py`, `examples/{portable_v6e_suite,run_v6e}.py` | Child 1, Child 3, Child 4; Audited: Child 5 | `test_bug_c04_level_c_for_exp2_online_softmax_and_single_step_attn` | Added `base="exp2"` + `lse` verification to `check_step`, added `check_single_step_attn`, wired both into `run_v6e.py` (`REPORT_v6e.md`), and gated attention Level D certificates in `cert_gen.py` on a `PROVED` `C:*` obligation. |
| `BUG-C05` | **RESOLVED & VERIFIED** | HIGH SOUNDNESS | `frontend/tpuverify/level_c.py` | Child 1; Audited: Child 5 | `test_bug_c05_check_skip_empty_and_multi_cuts` | `check_skip` returns `UNKNOWN` (`no assert_cut reached`) when `cuts == []` and takes `z3.Or(*cuts)` across all reachable `assert_cut` points. |
| `BUG-C06` | **RESOLVED & VERIFIED** | HIGH SOUNDNESS | `frontend/tpuverify/{level_c,interp,z3dom,symdom}.py` | Child 1; Audited: Child 5 | `test_bug_c06_check_scores_all_cond_branches_and_switch_clamping` | Added `_explore_cond_paths` enumerating all feasible `cond` branch combinations with their Z3 path guards in `check_scores`, and implemented JAX switch index clamping (`idx <= 0` $\to$ `0`, `idx >= n-1` $\to$ `n-1`) in `Z3Dom.eq_index` & `SymDom.eq_index`. |
| `BUG-C07` | **RESOLVED & VERIFIED** | HIGH SOUNDNESS | `frontend/tpuverify/level_c.py` | Child 1; Audited: Child 5 | `test_bug_c07_check_step_final_rejects_unwritten_junk` | Added `final: bool = False` parameter to `check_step` (enabled on `@final` step checks in `run_v6e.py` / `run_all.py`) that immediately fails if final HBM output `o1` retains any unwritten `"junk"` symbol. |
| `BUG-C08` | **RESOLVED & VERIFIED** | HIGH SOUNDNESS & CRASH | `frontend/tpuverify/{interp,z3dom,level_c}.py` | Child 1; Audited: Child 5 | `test_bug_c08_interp_symbolic_swap_reshape_concat_z3dom_and_element_dims` | `Interp._swap` builds `dom.select` over symbolic slice indices; `_real_lit` rejects `±inf`/`NaN` via `Unresolved`; `Z3Dom.op` handles negative `integer_pow` (`1 / x^k`) and integer bitwise/shift ops; `reshape`/`concatenate` handle symbolic Z3 cells; `_hbm_block_reader` unpacks both 3-tuple and 4-tuple `Element` dims. |
| `BUG-B01` | **RESOLVED & VERIFIED** | FORMAL GAP | `PallasLean/{Spec,Rounding,Certificates}.lean`, `frontend/tpuverify/{roundoff,cert_gen}.py`, `examples/kernels.py` | Child 3, Child 6, **Child 8 (Carbon)**; Audited: Child 5 | `test_bug_b01_certificates_instantiate_kernelspec_and_satisfiesspec` | Formalized exact closed-form & fast cubic rounding formulas in `PallasLean/Rounding.lean`, hypothesis-free `round_cert_<kid>` & `mask_bound_cert_<kid>` theorems in `Certificates.lean`, `KernelSpec` + `SatisfiesSpec` via `satisfiesSpec_of_triangle`, active `hue`/`heta`/`hud`/`hed` rewrites, and 6/6 Lean rejections of forged `eps_frac = Fr(0)`. |
| `BUG-B02` | **RESOLVED & VERIFIED** | HIGH SOUNDNESS | `frontend/tpuverify/cert_gen.py`, `PallasLean/Certificates.lean` | Child 3; Audited: Child 5 | `test_bug_b02_no_positive_certs_for_failed_kernels` | `_classify_results` partitions `results` into `certified` (all obligations `PROVED`/`N/A`/`WARN`) vs `failed` (any `FAILED`/`UNKNOWN`); failed kernels receive zero positive memory/tolerance/algebraic certificates and emit only `theorem refute_<kid>` refutations. |
| `BUG-B03` | **RESOLVED & VERIFIED** | SPEC / CODE BUG | `frontend/tpuverify/cert_gen.py`, `PallasLean/Certificates.lean` | Child 3; Audited: Child 5 | `test_bug_b03_no_hardcoded_external_certs_in_portable_v6e` | Replaced hardcoded `sglang.*`/`maxtext.*`/`kimi_attn_res_decode` template strings with `_emit_dynamic_section3` driven strictly by `certified` and `failed` kernels in `results` (emitting `v6e.exp2_online_softmax` & `v6e.update_kv_cache_dma` certs). |
| `BUG-B04` | **RESOLVED & VERIFIED** | MATH / DOCS BUG | `PallasLean/CausalSkip.lean`, `examples/portable_v6e_suite.py`, `README.md`, `README_zh.md` | Child 3, Child 4; Audited: Child 5 | `test_bug_b04_causal_skip_iff_gcd_gt_one_lean_and_docs` | Proved exact characterization `skip_sound_iff_gcd_gt_one` (`skip_sound_gcd` + Bézout refutation `skip_unsound_of_coprime` + `skip_sound_3_3`) in `PallasLean/CausalSkip.lean` and updated docs/docstrings from `8 | bq ∧ 8 | bk` to `gcd(bq, bk) > 1`. |
| `BUG-B05` | **RESOLVED & VERIFIED** | FORMAL GAP | `PallasLean/Pipeline.lean` | Child 3; Audited: Child 5 | `test_bug_b05_pipeline_finallist_empty_and_multirun` | Formalized list-based dynamic schedules `runList`/`finalList` (covering 0-step empty schedule `finalList_nil` and `overwrite_is_scatter_list`) plus multi-group accumulation `two_contiguous_runs_accumulate` and `multi_contiguous_runs_accumulate`. |
| `BUG-B06` | **RESOLVED & VERIFIED** | FORMAL GAP | `PallasLean/OnlineSoftmax.lean` | Child 3; Audited: Child 5 | `test_bug_b06_online_softmax_pos_denom_multistep_and_exp2_lse2` | Proved strict denominator positivity (`osState_denom_pos`, `online_softmax_exact_pos`, `kimi_attn_res_exact_pos`), multi-step loop induction (`sglangFaLoop_exact_pos`, `maxtextRaggedLoop_exact_pos`), base-2 `osState2` (`online_exp2_softmax_exact_pos`), and `lse2_exact`. |
| `BUG-B07` | **RESOLVED & VERIFIED** | FORMAL GAP | `PallasLean/{Rounding,RoPERMSNorm}.lean` | Child 3; Audited: Child 5 | `test_bug_b07_rounding_and_rope_rmsnorm_hypotheses` | Added `0 ≤ ue, etae` to `ExpModel`/`Exp2Model`, added `RsqrtModel`, `Log2Model`, `BoundedRoundModel`, `BoundedDivModel`, `rsqrt_rel_err`, and proved regularized $\varepsilon > 0$ RMSNorm lemmas (`rmsNormElem_denom_pos`, `rmsNormElem_abs_le`, `rmsNormElem_scale_pos_reg`, `rmsNormElem_eps_diff_le`). |
| `BUG-B08` | **RESOLVED & VERIFIED** | REFERENCE / SPEC BUG | `frontend/tpuverify/arch.py`, `PallasLean/Spec.lean`, `README.md`, `README_zh.md` | Child 2, Child 3, Child 4; Audited: Child 5 | `test_bug_b08_v7x_per_tensorcore_vs_per_chip_hbm` | Added `tensor_cores_per_chip` & `chip_hbm_capacity_bytes` (`TPU_V6E`: `1` TC, `34.4 GB` TC/chip; `TPU_V7X`: `2` TCs, `103 GB` / `96 GiB` per TC, `206 GB` / `192 GiB` per chip) across `arch.py`, `Spec.lean` (`v7xArch_chip_hbm`), `README.md`, and `README_zh.md`. |
| `BUG-M01` | **RESOLVED & VERIFIED** | CRITICAL SOUNDNESS | `frontend/tpuverify/mosaic.py` | Child 2; Audited: Child 5 | `test_bug_m01_export_cache_gc_aliasing_and_pytree_sig` | Replaced unsafe `id(fn)` cache keying with weakref finalizer eviction (`weakref.ref(fn, _evict)`), live fallback retention for non-weakrefable callables, and recursive cycle-safe PyTree canonicalization `_canonical_arg_sig`. |
| `BUG-M02` | **RESOLVED & VERIFIED** | IMPLEMENTATION BUG | `frontend/tpuverify/mosaic.py`, `REPORT_v6e.md`, `examples/results_v6e.json` | Child 2, Child 4; Audited: Child 5 | `test_bug_m02_f32_to_bf16_truncs_nonzero_in_mosaic_and_report` | Fixed `_F32_TO_BF16_RE` (`(?:vector<[^>\n]*x)?f32\s+to\s+(?:vector<[^>\n]*x)?bf16\b`), accurately reporting `2` truncations in `qk_norm_rope`, `flash_attn[single-step]`, `exp2_online_softmax` and `1` in `flash_attn[causal,multi-block]` in `REPORT_v6e.md`. |
| `BUG-M03` | **RESOLVED & VERIFIED** | HIGH SOUNDNESS | `frontend/tpuverify/mosaic.py` | Child 2; Audited: Child 5 | `test_bug_m03_mosaic_nested_vector_vreg_padding_subbyte_gridfree_and_cache` | Built balanced `<...>` MLIR `memref` parser supporting nested `vector<...>`, aligned `alloca`/`alloc`, `(8, 128)` VMEM VREG tile padding (SMEM unpadded), sub-byte dtypes (`i4`/`f4E2M1FN`/`i2`/`i1`), `grid=()` 1× buffering, dynamic `?` rejection, and `get_tpu_info.cache_clear()` on `tpu_context` enter/exit. |
| `BUG-M04` | **RESOLVED & VERIFIED** | IMPLEMENTATION BUG | `frontend/tpuverify/llo_verify.py`, `validate/aot_v6e_out/aot_v6e_results.json` | Child 2, **Child 7 (Carbon)**; Audited: Child 5 | `test_bug_m04_llo_multiline_comments_prefixes_vpop_shalt_and_vsyncpa` | Multi-line `{...}` bundle accumulation, state-machine stripping of `/* */`, `//`, `#`, and quoted strings, `[thread:$0]` handling, exclusion of `vpop`/`vmatprep`/`vmatpush` from `mxu0_ops`/`mxu1_ops`, exclusion of `shalt.err` & `vsyncpa`/`vsyncadd`, and filtering of `compiler-*`/`inlined_call*` across 67 live v6e LLO bundle records. |
| `BUG-M05` | **RESOLVED & VERIFIED** | IMPLEMENTATION BUG | `validate/aot_compile_v6e.py`, `frontend/tpuverify/mosaic.py`, `validate/aot_v6e_out/aot_v6e_results.json` | Child 2, **Child 7 (Carbon)**; Audited: Child 5 | `test_bug_m05_aot_v6e_donate_argnums_and_primary_bundle` | `_derive_alias_info` extracts `input_output_aliases` $\to$ `donate_argnums` and `mosaic_names` (with `jax 0.10.2` `"TPU v6 lite"` compatibility); `_primary_bundle` matches Mosaic symbol stems and deprioritizes `copy.*`/`fusion`/`TLP` thunks across all 13/13 live `v6e-1` compiled kernels. |
| `BUG-M06` | **RESOLVED & VERIFIED** | IMPLEMENTATION BUG | `validate/aot_compile_v7x.py` | Child 2; Audited: Child 5 | `test_bug_m06_aot_v7x_uses_collect_llo_summaries` | Replaced broken `*final*.txt` glob loop with `collect_llo_summaries(name, out / "llo", seen=seen_llo)`, pairing `*-final_bundles.txt` with utilization tables without misparsing utilization headers as LLO instructions. |
| `BUG-M07` | **RESOLVED & VERIFIED** | IMPLEMENTATION BUG | `examples/{run_all,run_v6e,scan_5repos}.py`, `frontend/tpuverify/obligations.py` | Child 1, Child 4; Audited: Child 5 | `test_bug_m07_multi_subkernel_handling_across_runners_and_obligations` | Dedented `return last_mdl` outside `for mdl in extract(...)` in `run_all.py`; iterated over all `enumerate(mdls)` in `run_v6e.py`; passed `fn_args` and aggregated statuses across all subkernels in `scan_5repos.py`; `obligations.py` returns `FAILED` when `k_idx >= len(lowered)`. |
| `BUG-M08` | **RESOLVED & VERIFIED** | CRASH BUG | `frontend/tpuverify/loader.py`, `validate/{aot_compile_v7x,tpu_validate,repro_bugs_isolated,repro_bug2_bug4_sharp}.py` | Child 1, Child 2, Child 4; Audited: Child 5 | `test_bug_m08_loader_package_hierarchy_and_error_cleanup` | `stub_module("a.b.c")` links parent `setattr(parent, child_name, mod)` and sets `__path__ = []` on intermediate packages; `load_file` validates `spec`/`spec.loader` and pops failed modules from `sys.modules` on exception. |
| `BUG-M09` | **RESOLVED & VERIFIED** | IMPLEMENTATION & CRASH | `validate/{tpu_validate,repro_bugs_isolated,repro_bug2_bug4_sharp,run_local_libtpu_docker.sh,aot_compile_v7x.py}`, `probe/{prims,jaxpr_probe}.py`, `.github/workflows/lean_action_ci.yml` | Child 2, Child 4; Audited: Child 5 | `test_bug_m09_validate_repro_docker_probe_and_ci_fixes` | Updated Bug 5 repros to `gs=[128,128,0,0]` (`got_mean == 10.0`), added `--src`/`--out` CLI flags, bundled `tuned_block_sizes.py`, fixed `ClosedJaxpr` unwrapping & `torch`/`sglang_tpu` stubs in `probe/*.py`, and upgraded CI to `actions/checkout@v4` with a `python-tests` (`pytest -v`) job. |

---

## 3. Detailed Per-Bug Resolution Specifications, Mathematical Proofs, & Verification Evidence

### Group S — Positive Suite Kernel Bug (`BUG-S01`)

#### `BUG-S01` [RESOLVED & VERIFIED] Real Uninitialized-HBM Bug in `v6e.gmm[with_existing_out]` & Contradictory `_gmm_requires`
* **Modified Files, Functions, & Current Lines**:
  - `examples/portable_v6e_suite.py`: `gmm_fn` (`773–962`, specifically dynamic `alias_map` at `938–960`), `_gmm_requires` (`965–979`)
  - `examples/kernels.py`: `megablox_gmm` `requires` (`157–168`)
  - `examples/scan_5repos.py`: `gmm_req` (`226–237`)
  - `validate/tpu_validate_v6e.py`: `gmm_with_existing_out_bound` (`545–595`)
* **Resolving & Auditing Agents**: Resolved by Child 4 (`e135f722-d448-4d12-b717-4d8ed6895caf`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  1. In `gmm_fn` (`portable_v6e_suite.py:938–960`), when `existing_out is not None`, `pl.pallas_call` now receives `input_output_aliases={len(call_args) - 1: 0}` (`{6: 0}` for 3D unquantized `rhs` where `call_args` has 4 prefetch arrays + `lhs` + `rhs` + `existing_out`, and `{7: 0}` for 4D block-quantized `rhs` where `rhs_scale` precedes `existing_out`). XLA and Mosaic now alias the output buffer directly to `existing_out` in HBM (confirmed in `aot_v6e_results.json`: `donate_argnums=[3]`, `alias_size_in_bytes=262144`), so any M-tile unvisited by `0 <= grid_id < num_active` preserves `existing_out` verbatim instead of returning uninitialized HBM / `NaN`, and `coverage[out]` is legitimately discharged via input-output aliasing (`N/A`).
  2. Replaced the contradictory `cov = z3.And(ctx.pf[2][0] == 0, ctx.pf[2][1] == 1, ctx.G[1] == m_tiles)` hack in `_gmm_requires` (`portable_v6e_suite.py:965–979`), `kernels.py:157–168`, and `scan_5repos.py:226–237` with the true `make_gmm_metadata` invariant: `0 <= ctx.G[1] <= max_tiles`, `0 <= pf[1][i] < num_groups`, `0 <= pf[2][i] < m_tiles`, and monotonicity `pf[2][i] <= pf[2][i + 1]`, allowing both shared partial tiles (`[0, 0, 1, 1]`) and partial M-tile schedules (`num_active < m_tiles`).
* **Verification Evidence**:
  - **CPU & Pytest** (`test_bug_s01_gmm_existing_out_aliases_and_unvisited_tiles` in `tests/test_pallaslean_v6e.py:568–616` and `tests/test_bugs_suite_drivers.py:51–128`): Executing `PS.gmm_fn(lhs, rhs, gs=[64, 0, 0, 0], existing_out=full(42.0))` (both 3D unquantized and 4D quantized) produces `256.0` on rows `[0:64]` and exact `42.0` (zero `NaN`) on rows `[64:128]` and unvisited tile 1 rows `[128:256]`; Z3 confirms `_gmm_requires` is satisfiable under both `gs = [64, 64, 96, 32]` (`m_tile_ids = [0, 0, 1, 1]`) and `gs = [64, 0, 0, 0]` (`num_active = 1`).
  - **Real TPU `v6e-1` & `v6e-8` Silicon** (`validate/results_v6e1.json` & `results_v6e8.json`, `gmm_with_existing_out_bound`): `partial_unvisited_has_nan = False`, `partial_unvisited_max_abs_err = 0.0`, `partial_tile0_tail_max_abs_err = 0.0`, `max_abs_err = 1.6531e-7 <= 1.2207e-4`.

---

### Group D — Level D Numerical Round-Off Verifier (`BUG-D01` .. `BUG-D10`)

#### `BUG-D01` [RESOLVED & VERIFIED] Implicit TPU v6e BF16 MXU Operand Truncation (`Precision.DEFAULT`) in `dtype_chain`, `_dot_fp32`, `_score_err`, & `online_normalized`
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/roundoff.py`: `AttnShape` (`168–185`), `_operand_cast_err` (`188–194`), `_dot_leaf_err` (`197–225`), `_score_err` (`228–262`), `_score2_err` (`265–286`), `softmax_then_pv` (`334–412`), `online_normalized` (`415–537`), `_norm_one_prec` (`785–799`), `_norm_dot_prec` (`802–810`), `_eff_mxu_dtype` (`813–820`), `dtype_chain` (`823–926`)
  - `examples/portable_v6e_suite.py`: `_dot_fp32` (`73–87`)
  - `examples/run_v6e.py`: `_attn_shape_from_dc` (`87–115`)
  - `examples/run_all.py`: `_attn_shape_from_dc` (`68–86`)
  - `validate/tpu_validate_v6e.py`: `flash_causal_multiblock_bound` (`488–518`), `ragged_mqa_bound` (`521–542`)
* **Resolving & Auditing Agents**: Resolved by Child 3 (`3e112184-c72d-4f98-9a11-8bb811377a06`) & Child 4 (`e135f722-d448-4d12-b717-4d8ed6895caf`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  1. Rewrote `dtype_chain` (`roundoff.py:823–926`) to inspect `eqn.params["precision"]` on every `dot_general` equation, matching `jax._src.pallas.mosaic.lowering._dot_general_lowering_rule` on TPU v6e: `Precision.DEFAULT` (`None`) maps `float32` MXU inputs to effective `"bfloat16"` (`u = 2^-8`) and records `(op_tag, lhs/rhs, shape)` in `implicit_mxu_bf16`; `Precision.HIGH` maps `float32` inputs to 3-pass `"bf16x3"` (`u = 2^-23`); and `Precision.HIGHEST` preserves full `"float32"` (`u = 2^-24`).
  2. Extended `AttnShape` and `_dot_leaf_err` (`roundoff.py:168–225`) to model per-operand truncation `(r_a, e_a)` and `(r_b, e_b)` whenever input dtype precision exceeds the effective MXU pass dtype (e.g., `float32` $P$ or $Q, K, V$ truncated to `bfloat16` under `Precision.DEFAULT`), plus per-multiply `u_mul` for multi-pass/FMA dot products (`float32` / `bf16x3`).
  3. Updated `_dot_fp32` (`portable_v6e_suite.py:73–87`) so that when **both** operands are explicitly `float32` (as in `ragged_mqa` $Q, K$ and $P, V$ and `flash_attn[causal,multi-block]` $P, V$), `precision=lax.Precision.HIGHEST` is passed to execute true FP32 matmuls, while `bfloat16` operands continue running at single-pass BF16 MXU speed.
* **Verification Evidence**:
  - **Counterexample Rejection**: Under `Precision.DEFAULT`, `online_normalized` now computes `eps_abs > 0.03101127` on `ragged_mqa` (exceeding `spec_tol = 0.001` and catching the 36× violation!) and `eps_abs > 0.005825` on `flash_attn[causal,multi-block]` (`test_bug_d01_implicit_mxu_bf16_dtype_chain_and_adversarial`, `tests/test_pallaslean_v6e.py:621–682`).
  - **Real TPU `v6e-1` & `v6e-8` Silicon**: With `_dot_fp32` using `Precision.HIGHEST` on FP32 operands, the `511/4096` adversarial input on `v6e.ragged_mqa[requires_len>=256]` drops from `0.03101` to **`1.1550e-8`** (`max_abs_err = 3.5276e-8 <= eps_exact = 8.6698e-4 <= 0.001`), and adversarial row-511 on `v6e.flash_attn[causal,multi-block]` measures **`1.9190e-3 <= eps_exact = 4.5124e-3 <= 0.01`**.

---

#### `BUG-D02` [RESOLVED & VERIFIED] `qk_norm_rope_roundoff`: Non-Degenerate `min_rms = 1/2`, Active `rsqrt_u`, `fl32(eps)`, `bf16` `cos_sin`, & 4-Op RoPE Error
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/roundoff.py`: `qk_norm_rope_roundoff` (`1011–1106`)
  - `PallasLean/Rounding.lean`: `qkNormRopeErrFormula`, `qkNormRopeErrFormulaFast`, `qkNormRope_rstd_sound`, `qkNormRopeErrFormula_le_fast` (`876–1083`)
  - `examples/run_v6e.py`: `qk_norm_rope` Level D call (`398–418`)
  - `examples/kernels.py`: `qk_norm_rope` `spec_tol=Fr(1, 25)` (`98`)
  - `validate/tpu_validate_v6e.py`: `qk_norm_rope_bound` (`438–462`)
* **Resolving & Auditing Agents**: Resolved by Child 3 (`3e112184-c72d-4f98-9a11-8bb811377a06`), Child 4 (`e135f722-d448-4d12-b717-4d8ed6895caf`), and Child 6/8 (`38d349c8-24d9-4334-8d2c-caa1abaa5c38`, `a6188881-798b-4795-a03a-df147ec76da0`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  1. Replaced the measure-zero precondition `|qkv| <= 1 ∧ rms >= 1` with realistic `|qkv| <= 1, |w| <= 1, |cos_sin| <= 1, min_rms = Fr(1, 2)` and `spec_tol = Fr(1, 25) = 0.04` in both `run_v6e.py` and `examples/kernels.py:98`.
  2. Rewrote `qk_norm_rope_roundoff` (`roundoff.py:1011–1106`) and its exact Lean counterpart `qkNormRopeErrFormula` (`Rounding.lean:913–919`) from first principles: validates `hd >= 1, min_rms > 0, eps >= 0, rsqrt_u >= 0`; models `x^2` rounding + FTZ (`u32 + eta32`), tree sum `g_sum = (1 + u32)^hd - 1`, exact division-by-`hd` check (`u_mean = 0` iff `hd` is a power of 2 else `u32`), `fl32(eps)` representation error (`_f32_rep_err(eps)` for `eps = 1e-6`), exact perturbation `(1 + rsqrt_u) / sqrt(1 - rho_denom) - 1` bounded rationally via `1 / sqrt(1 - r) <= 1 + r / (2*(1 - r))` (`qkNormRope_rstd_sound`), `x * rstd * w` multiplication chain, `bf16` quantization of `cos`/`sin` (`u_cs = U["bfloat16"] = 2^-8`), and all 4 FP32 operations (`x1*c`, `x2*s`, `sub/add`, and output cast `rnd(y_abs + e_y, out_dtype)`).
* **Verification Evidence**:
  - **Pytest** (`test_bug_d02_qk_norm_rope_roundoff_rms_rsqrt_eps_cossin`, `tests/test_pallaslean_v6e.py:685–699`): Confirms `out_dtype="float32"` with `cs_dtype="bfloat16"` gives `eps_abs > 0.003751` (catching the audit counterexample), `rsqrt_u` strictly increases `eps_abs`, `eps=1e-6` alters `rho_denom`, and `min_rms=0` raises `ValueError`.
  - **Lean 4 & Real Silicon**: `round_cert_v6e_qk_norm_rope` (`Certificates.lean:351`) proves `qkNormRopeErrFormula ... <= 7843447 / 250000000` (`0.031373788 <= 0.04`); on real `v6e-1`/`v6e-8` silicon with unquantized FP64 reference `cos`/`sin` and `min_q_rms = 0.5045, min_k_rms = 0.5110 >= 0.5`, `max(q_err, k_err) = 0.01108755 <= 0.03137379` (`35.34%` of bound).

---

#### `BUG-D03` [RESOLVED & VERIFIED] Domain Guards Preventing Negative `eps_abs` When `rho_l >= 1` or `rho_L >= 1`
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/roundoff.py`: `_validate_sh_positive` (`327–331`), `softmax_then_pv` (`368–371`), `online_normalized` (`493–496`), `online_exp2_normalized` (`605–608`), `qk_norm_rope_roundoff` (`1050–1053`)
  - `frontend/tpuverify/cert_gen.py`: `generate_certificates_lean` (`1155–1161`)
* **Resolving & Auditing Agents**: Resolved by Child 3 (`3e112184-c72d-4f98-9a11-8bb811377a06`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  - Added explicit positivity and denominator-stability checks across all Level D bound functions: `if rho_l >= 1: raise ValueError(...)` in `softmax_then_pv`, `if rho_L >= 1: raise ValueError(...)` in `online_normalized` and `online_exp2_normalized`, `if rho_denom >= 1: raise ValueError(...)` in `qk_norm_rope_roundoff`, and `if eps_raw < 0 or mask_raw < 0 or tol_fr < 0: raise ValueError(...)` in `generate_certificates_lean`.
* **Verification Evidence**:
  - `test_bug_d03_rho_ge_one_rejected_no_negative_eps` (`tests/test_pallaslean_v6e.py:702–713`) verifies that `AttnShape(512, 128, Fr(20), Fr(20), Fr(1), Fr(1), ...)` (which previously produced `eps_abs = -0.7859 <= 0.01 -> PROVED`) now raises `ValueError` across `online_normalized`, `softmax_then_pv`, and `online_exp2_normalized`, and negative `eps_frac`/`mask_frac` raises `ValueError` in `generate_certificates_lean`.

---

#### `BUG-D04` [RESOLVED & VERIFIED] `exp_rel` / `exp2_rel` Domain Enforcement, Active FTZ `etae` / `etae2` Propagation, & Lean 4 Alignment
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/roundoff.py`: `exp_rel` (`129–141`), `exp2_rel` (`144–161`), `_exp_eta` (`164–165`), `softmax_then_pv` (`359–380`), `online_normalized` (`455–512`), `online_exp2_normalized` (`568–621`)
  - `PallasLean/Rounding.lean`: `ExpModel` (`173–181`), `exp_rel_bound` (`184–192`), `exp_rel_err` (`196–227`), `Exp2Model` (`243–250`), `exp2_rel_bound` (`252–261`), `exp2_rel_err` (`264–307`)
* **Resolving & Auditing Agents**: Resolved by Child 3 (`3e112184-c72d-4f98-9a11-8bb811377a06`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  1. `exp_rel(arg_err, model)` now enforces `model.ue >= 0, model.etae >= 0` and `0 <= arg_err <= 1` (where $|e^t - 1| \le |t|(1 + |t|)$ holds rigorously for $|t| \le 1$, proved in `PallasLean.exp_lipschitz` and `PallasLean.exp_rel_err`), returning `(1 + ue) * (1 + d*(1 + d)) - 1 = d*(1 + d) + ue*(1 + d*(1 + d))`. Analogously, `exp2_rel` enforces `0 <= arg_err * LN2_UP <= 1` (`LN2_UP = 693147181 / 10^9 > ln 2`, proved via `Real.log_two_lt_d9` in `Rounding.lean` & `Certificates.lean`).
  2. Propagated `model.etae` and `model.etae2` into `rho_l`/`rho_L` (`_rel_sum_eta`), `e_w0` (`(1 + u_div) * (etae / (1 - rho_l)) + eta_div`), and multi-block rescaling/numerator recurrences (`onlineLinearIter` terms `C` and `B`).
* **Verification Evidence**:
  - `test_bug_d04_exp_rel_domain_and_active_ftz_etae` (`tests/test_pallaslean_v6e.py:716–725`) confirms `exp_rel(Fr(2), ...)` and `exp2_rel(Fr(2), ...)` raise `ValueError`, and setting `etae = 10^-4` strictly increases `eps_abs` in `softmax_then_pv`, `online_normalized`, and `online_exp2_normalized`.
  - Lean 4 `exp_model_sound_*` and `exp2_model_sound_*` (`Certificates.lean:102, 170, 253, 469`) discharge directly from `PallasLean.exp_rel_err` and `exp2_rel_err` with zero custom axioms.

---

#### `BUG-D05` [RESOLVED & VERIFIED] Subnormal FTZ Underflow (`ETA["float32"] = 2^-126`) on `bf16 * bf16` Leaf Products
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/roundoff.py`: `_dot_leaf_err` (`197–225`), `gmm_roundoff` (`929–964`), `quant_gmm_roundoff` (`967–1008`)
  - `PallasLean/Rounding.lean`: `gmmErrFormula` (`697–702`), `gmm_tile_err_sound` (`753–768`), `gmmErrFormula_f32_sound` (`771–808`), `mulPairAdd` (`1090–1091`), `mulPair_sound` (`1139–1182`)
* **Resolving & Auditing Agents**: Resolved by Child 3 (`3e112184-c72d-4f98-9a11-8bb811377a06`) & Child 8 (`a6188881-798b-4795-a03a-df147ec76da0`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  - Removed the unsound assumption that `bf16 * bf16` products have zero leaf error in FP32: because `bfloat16` has the same 8-bit exponent bias as `binary32` ($e_{\min} = -126$), `a * b` for normal `bf16` inputs such as $a = (255/256)\cdot 2^{-63}, b = 2^{-63}$ has exact product $< 2^{-126}$ and flushes to `0.0` under TPU FTZ.
  - `_dot_leaf_err` (`roundoff.py:197–225`) and `gmm_roundoff` (`roundoff.py:944–952`) now add `eta32 = 2^-126` leaf FTZ error to every elementary product (`e_leaf = ... + eta32`), resulting in `(1 + tree_sum(k)) * eta32` per inner-product tree plus accumulation FTZ (`tree_sum(k) * eta32`).
* **Verification Evidence**:
  - `test_bug_d05_bf16_mul_subnormal_ftz_leaf_underflow` (`tests/test_pallaslean_v6e.py:728–733`) verifies `gmm_roundoff(128, 1, 2^-63, 2^-63)["eps_abs"] > (255/2) * 2^-126` (covering the exact `127.5 * 2^-126` FTZ underflow counterexample) and `_score_err(...) >= 128 * ETA["float32"]`.
  - Lean 4 `gmm_f32_sound_v6e_gmm_with_existing_out` (`Certificates.lean:409–419`) proves soundness of `gmmErrFormula` directly over `STree` (`gmmErrFormula_f32_sound`).

---

#### `BUG-D06` [RESOLVED & VERIFIED] Computed Score Magnitude `s_comp_abs` & Non-Power-of-Two `fl32(scale)` / `fl32(scale * LOG2E)` Representation Error
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/roundoff.py`: `_f32_rep_err` (`73–84`), `_f32_bracket_err_and_abs` (`87–104`), `_score_err` (`228–262`), `_score2_err` (`265–286`)
  - `PallasLean/Rounding.lean`: `scoreErr` (`1308–1320`), `score2Err` (`1376–1387`)
* **Resolving & Auditing Agents**: Resolved by Child 3 (`3e112184-c72d-4f98-9a11-8bb811377a06`) & Child 8 (`a6188881-798b-4795-a03a-df147ec76da0`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  1. Implemented exact IEEE-754 `binary32` nearest-even representation error `_f32_rep_err(x)` (`|Fr(np.float32(float(x))) - x|` for dyadic/rational scales, with outward `rnd(x)` fallback) and interval bracket `_f32_bracket_err_and_abs` for `scale * LOG2E` (bracketing $\log_2 e \in [1442695040/10^9, 1442695041/10^9]$).
  2. `_score_err` and `_score2_err` now return `(e_s, s_comp_abs)` where `s_comp_abs = s_abs + e_s` bounds the **computed** score $|\tilde{s}_j| \le |s_j| + e_s$, and `e_arg = 2 * e_s + rnd(2 * s_comp_abs)` replaces the underestimated `rnd(2 * s_abs)`.
* **Verification Evidence**:
  - `test_bug_d06_score_comp_abs_and_scale_rep_err` (`tests/test_pallaslean_v6e.py:736–742`) proves `s_comp_abs > scale * head_dim` and confirms non-power-of-two `scale = Fr(1, 3)` carries strictly positive `|fl32(1/3) - 1/3|` error above pure linear scaling of `scale = Fr(1, 8)`.

---

#### `BUG-D07` [RESOLVED & VERIFIED] Separated Additive FTZ Floor (`_rel_sum_eta`) for `v_abs < 1` & Per-Block Multi-Tile FTZ Accumulation
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/roundoff.py`: `_rel_sum_rel` (`289–294`), `_rel_sum_eta` (`297–305`), `softmax_then_pv` (`385–390`), `online_normalized` (`488–518`), `online_exp2_normalized` (`600–623`)
  - `PallasLean/Rounding.lean`: `relSumRel` (`1186–1189`), `relSumEta` (`1191–1193`), `stree_rel_add_err_sound` (`1246–1264`)
* **Resolving & Auditing Agents**: Resolved by Child 3 (`3e112184-c72d-4f98-9a11-8bb811377a06`) & Child 8 (`a6188881-798b-4795-a03a-df147ec76da0`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  - Replaced `_rel_sum(n, r, e_leaf)` (which folded `n * e_leaf` into a relative factor later multiplied by `v_abs`, shrinking FTZ underflow by `v_abs = 2^-126` to $2^{-252}$!) with two separate operators proved sound over `STree` in `PallasLean.stree_rel_add_err_sound`:
    - `_rel_sum_rel(n, r) = (1 + r) * (1 + tree_sum(n)) - 1` (multiplied by true sum bound $S$ or $V \cdot L$), and
    - `_rel_sum_eta(n, e_leaf) = n * (1 + tree_sum(n)) * e_leaf + tree_sum(n) * eta32` (pure additive FTZ error, never multiplied by `v_abs`).
  - In `online_normalized` and `online_exp2_normalized`, additive FTZ errors sum across all `n_blocks` blocks (`g_b * (n_blocks * _rel_sum_eta(block, ...) + (n_blocks - 1) * eta32)`), covering non-maximal tiles whose true sum is $\approx 0$.
* **Verification Evidence**:
  - `test_bug_d07_separated_ftz_floor_when_v_abs_lt_1` (`tests/test_pallaslean_v6e.py:745–754`) verifies `softmax_then_pv` with `v_abs = 2^-126` satisfies `eps_abs >= 0.5 * 2^-126` (eliminating the 127× undercount on the audit counterexample) and `e_L_add(n_blocks=4) > 4 * e_L_add(n_blocks=1)`.

---

#### `BUG-D08` [RESOLVED & VERIFIED] Final `DivModel` & Reciprocal-Multiply Rounding, `p_cast` in `online_normalized`, Exact `(1 + u32)^n_blocks`, `lse_eps_abs`, & `quant_gmm_roundoff`
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/roundoff.py`: `online_normalized` (`415–537`), `online_exp2_normalized` (`540–660`), `quant_gmm_roundoff` (`967–1008`)
  - `PallasLean/Rounding.lean`: `quantGmmErrFormula` (`811–822`), `onlineNormalizedErrFormula` (`1813–1843`), `onlineExp2NormalizedErrFormula` (`2109–2135`), `exp2_recip_mul_norm_sound` (`2167–2248`), `div_err_bound` (`2432–2486`)
  - `examples/run_all.py`: `sglang_jax_gmm` quantized Level D check (`388–405`)
  - `validate/tpu_validate_v6e.py`: `exp2_online_softmax_bound` (`lse2_max_abs_err` vs `lse2_eps_bound`, `465–485`)
* **Resolving & Auditing Agents**: Resolved by Child 3 (`3e112184-c72d-4f98-9a11-8bb811377a06`), Child 4 (`e135f722-d448-4d12-b717-4d8ed6895caf`), and Child 8 (`a6188881-798b-4795-a03a-df147ec76da0`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  1. `online_normalized` (`roundoff.py:415–537`) now takes `div_model: DivModel`, applies final `acc / l` division rounding `(1 + u_div) * q_err + u_div * v_abs + eta_div` (matching `PallasLean.div_err_bound`), honors `sh.p_cast` (e.g. `bfloat16` truncation of `p` before `P @ V`), and uses exact `(1 + r) * (1 + u32)^n_blocks - 1` instead of linearized `+ n_blocks * u32`.
  2. `online_exp2_normalized` (`roundoff.py:540–660`) includes the outer FP32 multiplication rounding `e_o = (1 + u32) * err_pre_mul + u32 * v_abs + eta32` on `o_scr * (1.0 / lv)` (proved in `PallasLean.exp2_recip_mul_norm_sound`) and computes `lse_eps_abs` bounding `m + log2(l)` (`log2_u + u32` plus `rho_L / ((1 - rho_L) * ln 2)`).
  3. Added `quant_gmm_roundoff` (`roundoff.py:967–1008`) & Lean `quantGmmErrFormula` (`Rounding.lean:811–822`) modeling per-subblock `(acc_b * scale)` multiplication, `num_q_blocks` summation, and `existing_out + acc` addition for `sglang_jax_gmm`.
* **Verification Evidence**:
  - `test_bug_d08_online_div_pcast_crossterms_lse2_and_quant_gmm` (`tests/test_pallaslean_v6e.py:757–775`) verifies strict sensitivity to `DivModel`, `p_cast="bfloat16"`, `lse_eps_abs > 0`, and `quant_gmm_roundoff > gmm_roundoff`.
  - On real `v6e-1` & `v6e-8` silicon (`exp2_online_softmax_bound`), `lse2_max_abs_err = 1.4539e-6 <= lse2_eps_bound = 3.8150e-4` (`0.3811%` of bound, `lse2_within_bound = True`).

---

#### `BUG-D09` [RESOLVED & VERIFIED] Conservative `DEFAULT_EXP_UE`, Nested `"checks"` Calibration Schema, Outward Rational Conversion, & 2-Operand `div_calibration`
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/roundoff.py`: `DEFAULT_EXP_UE = Fr(1, 125_000)` (`43`), `_safe_2x_rel` (`689–694`), `_safe_2x_abs` (`697–699`), `load_v6e_calibration` (`702–782`)
  - `examples/run_all.py`: outward rational calibration conversion (`305–325`)
  - `validate/tpu_validate_v6e.py`: `div_calibration` (`215–265`), `log2_calibration` (`285–315`)
* **Resolving & Auditing Agents**: Resolved by Child 3 (`3e112184-c72d-4f98-9a11-8bb811377a06`) & Child 4 (`e135f722-d448-4d12-b717-4d8ed6895caf`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  1. Raised uncalibrated fallback `DEFAULT_EXP_UE` from `2^-21` ($4.768\times 10^{-7}$, 8× below silicon!) to `Fr(1, 125_000) = 8e-6` ($> 2 \times 3.8543\times 10^{-6}$ real Trillium EUP `exp` error).
  2. Updated `load_v6e_calibration` (`roundoff.py:702–782`) to unwrap `checks = data.get("checks") if isinstance(data.get("checks"), dict) else data` and fall back across `data.get("env", {}).get("device_kind")` and top-level `data.get("device_kind")`, supporting both flat (`results_v6e.json`) and nested (`"checks"`) schemas, while converting float measurements outward via `Fr(val)` (exact IEEE binary float rational, never downward-truncating `.limit_denominator(10**12)`).
  3. Rewrote `div_calibration` (`tpu_validate_v6e.py:215–265`) to pass two runtime tensor operands `(x_ref, d_ref)` into Pallas (preventing XLA constant-folding `1 / 3.0` into multiplication) across full exponent range `2^[-30, 30]` (`div_exp_range = [-30, 30]`).
* **Verification Evidence**:
  - `test_bug_d09_default_exp_ue_nested_checks_schema_and_div_cal` (`tests/test_pallaslean_v6e.py:778–808`) verifies `DEFAULT_EXP_UE >= 8e-6`, identical calibration loading across synthetic nested `"checks"` JSON and real `validate/results_v6e1.json` / `results_v6e.json` (`ue >= 2 * Fr(3.854295857752479e-06)`), and `div_exp_range == [-30, 30]`.

---

#### `BUG-D10` [RESOLVED & VERIFIED] Positive Finite-Mask Approximation Bounds (`finite_mask_error` / `mask_cert_*`) & `jnp.where` Causal Mask Overflow Fix
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/roundoff.py`: `finite_mask_error` (`663–686`)
  - `PallasLean/Rounding.lean`: `finiteMaskBound` (`476–479`), `finiteMaskBound_sound` (`481–511`), `finiteMaskBound2` (`514–516`), `finiteMaskBound2_sound` (`518–548`)
  - `frontend/tpuverify/cert_gen.py`: `_build_mask_cert_spec` (`643–699`)
  - `PallasLean/Certificates.lean`: `mask_bound_cert_*` & `mask_cert_*` (`200–213, 283–296, 500–513`)
  - `examples/portable_v6e_suite.py`: `flash_attn_fn` causal `jnp.where` (`368–376`)
  - `examples/run_v6e.py`: `mask_frac = finite_mask_error(...)` wiring (`362–445`)
* **Resolving & Auditing Agents**: Resolved by Child 3 (`3e112184-c72d-4f98-9a11-8bb811377a06`), Child 4 (`e135f722-d448-4d12-b717-4d8ed6895caf`), and Child 8 (`a6188881-798b-4795-a03a-df147ec76da0`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  1. Derived and proved in Lean 4 (`finiteMaskBound_sound` using $e^x \le 3^{\lceil x \rceil}$ and $e^{-y} \le 1/(1 + y)$, and `finiteMaskBound2_sound` using $2^x \le 2^{\lceil x \rceil}$ and $2^{-y} \le 1/(1 + y \ln 2)$) strict rational upper bounds on $|(A + a)/(B + b) - A/B|$ when masked entries use finite `F32_MASK = -2.38e38` instead of $-\infty$.
  2. `run_v6e.py` computes `mask_frac = finite_mask_error(...) > 0` for all three finite-masked attention kernels (`flash_attn[causal,multi-block]`: $7.97\times 10^{-21}$, `ragged_mqa`: $6.38\times 10^{-20}$, `exp2_online_softmax`: $4.73\times 10^{-21}$), and `Certificates.lean` proves `mask_bound_cert_<kid> : finiteMaskBound ... ≤ 1 / 1000000000` and `mask_cert_<kid>`, eliminating the false `|kr - km| ≤ 0` hypothesis!
  3. In `flash_attn_fn` (`portable_v6e_suite.py:368–376`), replaced `s = s + jnp.where(causal, 0.0, F32_MASK)` (which added `-2.38e38 + -2.38e38 -> -inf` when `ab` already held `F32_MASK`, producing `(-inf) - (-inf) = NaN`!) with `s = jnp.where(r_idx >= c_idx, s, F32_MASK)`.
* **Verification Evidence**:
  - `test_bug_d10_finite_mask_error_and_ab_causal_no_nan` (`tests/test_pallaslean_v6e.py:811–833`) confirms `finite_mask_error > 0` for base-$e$ and base-2, verifies all 3 `mask_cert_*` theorems exist in `PallasLean/Certificates.lean`, and runs `PS.flash_attn_fn` with `ab = full(F32_MASK)` + `causal=True` confirming zero `NaN`s (`not np.isnan(out).any()`).

---

### Group A — Level A Static Memory, DMA, & Pipeline Verifier (`BUG-A01` .. `BUG-A09`)

#### `BUG-A01` [RESOLVED & VERIFIED] `no-midrun-reset` Misses Accumulator Wipes After Any Prior Read (`bp.overwrites_full` vs `bp.inits`)
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/obligations.py`: `BodyPreds` (`726–736`, adding `overwrites_full`), `body_preds` (`806–1355`), `check_kernel` (`1910–1985`, `no-midrun-reset` check using `bp.overwrites_full[pos]`)
* **Resolving & Auditing Agents**: Resolved by Child 1 (`123c07af-d826-45b3-aa1d-c93f67ec8431`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  - Pre-fix `body_preds` recorded only `bp.inits[r]`, which guarded every full write with `z3.Not(prior_r[r])`. Any kernel that read `out_ref[...]` earlier in the iteration body (`out_ref[...] = out_ref[...] + x_ref[...]`) set `prior_r[out_ref] = True`, causing a subsequent `@pl.when(i == 2)` `out_ref[...] = zeros_like(out_ref)` wipe in the same body to be completely ignored by `no-midrun-reset`!
  - Decoupled `bp.inits[r]` (`writes_full ∧ ¬prior_r`, used strictly for `init-at-start`) from `bp.overwrites_full[r]` (recording any pure full-buffer overwrite without reading the overwritten expression's dependency on `r` at that statement, regardless of `prior_r`). `no-midrun-reset` now checks `z3.And(non_start_step, bp.overwrites_full[pos])`, catching mid-run wipes both before and after reads in the kernel body.
* **Verification Evidence**:
  - `test_bug_a01_midrun_reset_after_prior_read` (`tests/test_pallaslean_v6e.py:838–864` & `tests/test_bugs_ac_core.py:98–123`) runs `check_kernel` on the exact audit counterexample (`@pl.when(i == 0)` zero-init, `or_[...] = or_[...] + xr[...]`, `@pl.when(i == 2)` zero-wipe): `init-at-start[out0] == "PROVED"`, `no-midrun-reset[out0] == "FAILED"` with exact counterexample `cex["grid"] == [2]`.

---

#### `BUG-A02` [RESOLVED & VERIFIED] Chained & Squeezed `NDIndexer` Composition in `_covers_full` / `_static_slice_box` & Conditional `written_boxes`
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/obligations.py`: `_transforms_cover_full` (`128–161`), `_covers_full` (`164–168`), `_static_slice_box` (`646–687`), `_box_covered` (`690–721`), `BodyPreds.written_boxes` (`734`), `_cond_merge` (`739–746`), `body_preds` (`955–1075`)
* **Resolving & Auditing Agents**: Resolved by Child 1 (`123c07af-d826-45b3-aa1d-c93f67ec8431`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  1. Replaced single-indexer inspection with full `NDIndexer` chain composition in `_transforms_cover_full` (`obligations.py:128–161`) and `_static_slice_box` (`646–687`): tracks the live `[lo, hi)` sub-box across arbitrarily many chained `.at[...]` transforms and integer-indexed squeezed axes (so `.at[0]` on `(1, 128)` collapses axis 0 to `[0, 1)` of size `1` while keeping axis 1 of size `128`, and chaining `.at[0:1]` restricts axis 1 to `[0, 1)` — covering `1/128` elements rather than falsely comparing `size == 1` against axis 0!).
  2. Upgraded `written_boxes[r]` from unconditional static tuples to guarded pairs `list[tuple[z3.BoolRef, tuple[tuple[int, int], ...]]]`, propagating branch path guards `(z3.And(path_guard, br_guard), box)` out of `cond`/`@pl.when` branches and encoding universal point coverage `∀ pt ∈ ref_shape: ⋁ (guard_k ∧ pt ∈ box_k)` in `_box_covered` (`690–721`).
* **Verification Evidence**:
  - `test_bug_a02_chained_squeezed_ndindexer_and_branch_boxes` (`tests/test_pallaslean_v6e.py:867–884` & `tests/test_bugs_ac_core.py:130–174`) proves `or_.at[0].at[0:1][...] = xr[0, 0:1]` yields `_covers_full == False`, `_static_slice_box == ((0, 1), (0, 1))`, and `init-at-start[out0] == "FAILED"`, while complementary `@pl.when` half-buffer writes covering `[0:64]` and `[64:128]` under exhaustive guards prove `PROVED` (and non-exhaustive guards fail).

---

#### `BUG-A03` [RESOLVED & VERIFIED] `dma_start` Partial-Slice Coverage & Mandatory Matching `dma_wait` Before `init-at-start` / Write Credit
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/obligations.py`: `_dma_items` (`171–179`), `_dma_refs` (`182–187`), `_dma_sem_item` (`190–192`), `effects` (`296–340`), `body_preds` (`1005–1085`)
* **Resolving & Auditing Agents**: Resolved by Child 1 (`123c07af-d826-45b3-aa1d-c93f67ec8431`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  - Removed the unsound immediate write/init credit on `dma_start`: `effects` and `body_preds` now parse the exact `(dst_ref, dst_transforms)` and `(sem_ref, sem_transforms)` trees on `dma_start`, compute `_transforms_cover_full` and `_static_slice_box` for `dst_transforms`, and enqueue a pending asynchronous transfer keyed by `(sem_ref, sem_idx, dst_ref)` together with `had_prior_read_at_start`.
  - Write and `init-at-start` credit is committed **if and only if** a subsequent `dma_wait` on the matching semaphore executes along the path **before** any read of `dst_ref` (`not prior_r[dst]` at both `dma_start` and pre-wait reads). Reading `scr[...]` before `rd.wait()` or copying only `0:8` of `128` rows never satisfies `init-at-start`.
* **Verification Evidence**:
  - `test_bug_a03_dma_start_partial_and_unwaited` (`tests/test_pallaslean_v6e.py:887–924` & `tests/test_bugs_ac_core.py:181–222`) verifies both `partial_dma` (`xh.at[0:8, :] -> scr.at[0:8, :]` followed by `rd.wait()`) and `unwaited_dma` (`oh[...] = scr[...]` before `rd.wait()`) return `init-at-start[scratch0] == "FAILED"`, whereas a full-buffer `dma_start` + `dma_wait` prior to `scr[...]` read returns `PROVED`.

---

#### `BUG-A04` [RESOLVED & VERIFIED] Dynamic `make_async_copy` Symbolic Z3 Bounds (`dma-bounds`) & `memory_space=pl.ANY` HBM Write Coverage
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/obligations.py`: `_eval_idx_sym` (`201–211`), `_check_dma_bounds` (`1360–1448`), `_hbm_dma_coverage` (`1711–1789`), `check_kernel` (`1840–1875, 2010–2050`), `_coverage` (`2178–2207`)
* **Resolving & Auditing Agents**: Resolved by Child 1 (`123c07af-d826-45b3-aa1d-c93f67ec8431`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  1. Implemented `_check_dma_bounds` (`obligations.py:1360–1448`), which symbolically evaluates the kernel body with `Interp(Z3Dom, ...)` (tracking `program_id`, scalar prefetch arrays `ctx.pf`, loop counters, and branch guards) to extract exact Z3 start/size expressions for every `dma_start` and `dma_wait` source and destination `NDIndexer` slice, proving `0 <= start ∧ start + size <= dim` under `ctx.in_dom() ∧ path_guard` (and flagging unresolvable data-dependent indices as `UNKNOWN` rather than silently passing).
  2. Implemented `_hbm_dma_coverage` (`obligations.py:1711–1789`) for non-aliased `memory_space=pl.ANY` HBM outputs: tracks guarded DMA writes `(guard ∧ waited)` and verifies every output HBM element is covered by at least one grid iteration (preventing dead `@pl.when(False)` HBM kernels from passing `coverage` or `write-at-end`).
* **Verification Evidence**:
  - `test_bug_a04_dynamic_dma_oob_and_hbm_write_coverage` (`tests/test_pallaslean_v6e.py:927–966` & `tests/test_bugs_ac_core.py:229–306`) verifies that `src_hbm.at[i + 99999, ...]` / `kv_out_hbm.at[dst_ref[i] + 99999, ...]` fails with `dma-bounds == "FAILED"`, partial `@pl.when(program_id(0) == 0)` fails `coverage[out0] == "FAILED"`, and valid `v6e.update_kv_cache_dma` proves `dma-bounds == "PROVED"`.

---

#### `BUG-A05` [RESOLVED & VERIFIED] `BoundedSlice` Untruncated Dimension Bounds, `Element` Interval Overlap & `pad_lo`, and Cross-Core Alias Read-Write Race Check
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/extract.py`: `_dims` (`77–94`, preserving 4-tuple `("element", sz, pad_lo, pad_hi)` and `("bounded_slice", bs)`), `KernelModel` (`37–50`)
  - `frontend/tpuverify/obligations.py`: `Ctx._eval_index_map_items` (`493–512`), `Ctx.block_index_structured` (`514–547`), `_nblocks` (`563–582`), `_blocks_overlap` (`585–619`), `check_kernel` (`1820–1915`, `in-bounds` and `parallel-race` + cross-core alias RW hazard)
* **Resolving & Auditing Agents**: Resolved by Child 1 (`123c07af-d826-45b3-aa1d-c93f67ec8431`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  1. `extract._dims` (`extract.py:77–94`) now preserves `"bounded_slice"` and both `(pad_lo, pad_hi)` on `pl.Element(block_size, (pad_lo, pad_hi))` as `("element", sz, pad_lo, pad_hi)`.
  2. `Ctx.block_index_structured` (`obligations.py:514–547`) reconstructs index-map return leaves via `index_map_out_tree` (`pl.Slice(start, size)` vs scalar indices) without `zip`-truncating against `b.dims`, verifying `0 <= start`, `0 <= size <= block_cap`, and `start + size <= hbm_dim` for every `BoundedSlice` and `-pad_lo <= start` / `start + sz <= hbm_dim + pad_hi` for every `Element` dimension.
  3. Replaced point-equality `_keys_eq` in `parallel-race` with `_blocks_overlap` (`585–619`), checking half-open element interval intersection `max(lo1, lo2) < min(hi1, hi2)` across distinct parallel grid points `p1 != p2` (catching stride-64 `pl.Element(128)` overlap!), and added a cross-iteration read-write race check whenever an output is aliased (`input_output_aliases`) to an input read at overlapping HBM coordinates by a different parallel core.
* **Verification Evidence**:
  - `test_bug_a05_bounded_slice_element_overlap_pad_lo_and_alias_race` (`tests/test_pallaslean_v6e.py:969–1005` & `tests/test_bugs_ac_core.py:313–387`) confirms trailing `BoundedSlice` OOB fails `in-bounds`, overlapping `pl.Element(128)` with stride `64` fails `parallel-race`, negative `Element` index within `-pad_lo` is handled accurately while `< -pad_lo` fails `in-bounds`, and parallel aliased neighbor-reads fail `parallel-race`.

---

#### `BUG-A06` [RESOLVED & VERIFIED] Eager SMEM Prefetch Body Bounds Recording (Scalar & Multi-D Slice) & `ClosedJaxpr.consts` Preservation
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/obligations.py`: `_unwrap_jaxpr` (`93–96`), `_const_arr_from_val` (`99–125`), `Ctx.record_pf_read` (`459–461`), `Ctx.record_pf_dim_read` (`463–466`), `_pf_transforms_record` (`749–791`), `_pf_get_record` (`794–803`), `body_preds` (`890–945, 1140–1310`)
* **Resolving & Auditing Agents**: Resolved by Child 1 (`123c07af-d826-45b3-aa1d-c93f67ec8431`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  - Added `_unwrap_jaxpr(j)` returning `(j.jaxpr, j.consts)` before unwrapping `ClosedJaxpr` (fixing the bug where `j = j.jaxpr` wiped `getattr(j, "consts", ())` to `()`!).
  - Added `_pf_transforms_record` and `_pf_get_record` (`obligations.py:749–803`) invoked on every `get`, `swap`, and nested `cond`/`scan`/`while`/`run_scoped` equation in `body_preds`, eagerly recording `(guard, idx_expr, axis_dim)` in `ctx.pf_reads` for both 0D scalar reads (`pf_ref[99999]`) and multi-dimensional slice reads (`pf_ref[0:4]`, `pf_ref[i, j]`), even when the read result is only consumed by tensor arithmetic rather than a branch predicate.
* **Verification Evidence**:
  - `test_bug_a06_prefetch_body_oob_scalar_and_vector` (`tests/test_pallaslean_v6e.py:1008–1022` & `tests/test_bugs_ac_core.py:394–427`) proves both `pf_ref[99999]` (0D scalar OOB used only in `or_[...] = xr[...] + pf_ref[99999]`) and multi-element `pf_ref` slice OOB return `prefetch-bounds[0] == "FAILED"`.

---

#### `BUG-A07` [RESOLVED & VERIFIED] `while` `cond_nconsts` Offset & 0-Trip Semantics, `scan(length=0)`, and `run_scoped` VMEM/Semaphore Verification
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/obligations.py`: `_while_arg_lists` (`248–255`), `_scan_arg_lists` (`258–266`), `effects` (`355–422`), `body_preds` (`1150–1348`), `check_kernel` (`1988–2008`, `scoped_vmem` `init-at-start` obligations)
  - `frontend/tpuverify/interp.py`: `eval_eqn` (`348–418`, `while` and `run_scoped` handling), `_scan` (`594–617`)
* **Resolving & Auditing Agents**: Resolved by Child 1 (`123c07af-d826-45b3-aa1d-c93f67ec8431`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  1. `_while_arg_lists` (`obligations.py:248–255`) partitions `eqn.invars` into `cond_consts = invars[:cn]`, `body_consts = invars[cn:cn+bn]`, and `init_carry = invars[cn+bn:]` using `eqn.params["cond_nconsts"]` and `body_nconsts`, binding `cond_jaxpr` to `cond_consts + init_carry` and `body_jaxpr` to `body_consts + init_carry` (fixing the ref-alignment shift!).
  2. `while` loops evaluate `entry_cond` from `cond_jaxpr` on initial carry: body writes/inits are guarded by `entry_cond` (so a potentially 0-trip `while` loop never falsely proves unconditional `init-at-start` or `coverage`). Similarly, `scan` checks `eqn.params["length"] == 0` and treats 0-trip scans as a pure no-op.
  3. `run_scoped` allocates fresh `Ref` descriptors for all scoped VMEM buffers and semaphores: `Interp` initializes scoped VMEM buffers with fresh `"scoped_junk_*"` symbols (never zero-initializing uninitialized VMEM!), and `obligations.py` checks `init-at-start[scoped*]` on every scoped VMEM allocation read before full initialization.
* **Verification Evidence**:
  - `test_bug_a07_while_cond_nconsts_scan0_and_run_scoped` (`tests/test_pallaslean_v6e.py:1025–1059` & `tests/test_bugs_ac_core.py:434–501`) verifies that a `while_loop` with `cond_nconsts > 0` and dynamic 0-trip condition, a `lax.scan` with `length=0`, and an uninitialized `pl.run_scoped` VMEM buffer all return `init-at-start[...] == "FAILED"`.

---

#### `BUG-A08` [RESOLVED & VERIFIED] Zero-Trip Dynamic Grids (`0 <= dyn_G <= 65536`) & Output-Index-Map `_scratch_partition` for 4D/Arbitrary Grids
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/obligations.py`: `Ctx.__init__` (`433–451`, `0 <= g <= 65536` for dynamic grid dims), `_grid_vars_in` (`1678–1691`), `_scratch_partition` (`1694–1708`), `check_kernel` (`1955–1985`)
* **Resolving & Auditing Agents**: Resolved by Child 1 (`123c07af-d826-45b3-aa1d-c93f67ec8431`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  1. Relaxed `Ctx.__init__` (`obligations.py:441–446`) on dynamic grid dimensions from `1 <= g` to `0 <= g <= 65536`; when `g == 0`, `ctx.in_dom()` (`0 <= p_i < g`) is unsatisfiable (`unsat`), cleanly validating vacuous per-iteration body obligations while forcing non-aliased `coverage` checks to verify whether `g == 0` leaves unvisited output tiles!
  2. Replaced `p[:-1]` in scratch accumulator lifecycle checks (`init-at-start[scratch*]` / `no-midrun-reset[scratch*]`) with `_scratch_partition(mdl, ctx, p)` (`obligations.py:1694–1708`): inspects `mdl.dim_semantics` (`"parallel"` vs `"arbitrary"`) and `_grid_vars_in` across output `BlockSpec` index maps so multi-axis reduction loops (e.g. 4D `(batch, m, k1, k2)` where both `k1` and `k2` reduce into the same output tile `(batch, m)`) partition by `(batch, m)` and catch mid-run wipes on `(k1 > 0, k2 == 0)`!
* **Verification Evidence**:
  - `test_bug_a08_dyn_grid_zero_and_4d_scratch_midrun_reset` (`tests/test_pallaslean_v6e.py:1062–1108` & `tests/test_bugs_ac_core.py:508–560`) proves a dynamic-grid kernel without `input_output_aliases` fails `coverage` when `dyn_G == 0`, and a 4D `(1, 1, 2, 2)` kernel that resets scratch at `k2 == 0` (wiping `k1 == 0`'s accumulation at `(0, 0, 1, 0)`) fails `no-midrun-reset[scratch0] == "FAILED"`.

---

#### `BUG-A09` [RESOLVED & VERIFIED] Path-Sensitive Per-Semaphore Z3 Delta Verification in `_check_termination`
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/obligations.py`: `_check_termination` (`1453–1634`)
* **Resolving & Auditing Agents**: Resolved by Child 1 (`123c07af-d826-45b3-aa1d-c93f67ec8431`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  - Replaced raw AST opcode counting (`dma_starts == dma_waits`) with a path-sensitive Z3 symbolic semaphore delta analyzer `_check_termination` (`obligations.py:1453–1634`):
    - Tracks `deltas: dict[SemKey, z3.ArithRef]` per individual semaphore `(sem_ref, static_or_sym_index)` across every basic block and control-flow construct.
    - `cond`/`switch`: merges branch deltas via `z3.If(branch_cond, delta_b, ...)` (rejecting `lax.cond(pred, lambda: rd.start(), lambda: rd.wait())` where one branch has `+1` and the other `-1`, even though static AST count is `1 == 1`!).
    - `scan`: multiplies body delta by `length` (and verifies `delta >= 0` before waits).
    - `while`: requires per-iteration loop body `delta[sem] == 0` on every reachable iteration (or returns `FAILED`/`UNKNOWN` if dynamic loop trip count alters net semaphore count), and checks that no semaphore goes negative (`wait` before `start`) and final `delta[sem] == 0` for all semaphores under `ctx.in_dom()`.
* **Verification Evidence**:
  - `test_bug_a09_termination_per_semaphore_path_and_loop_balance` (`tests/test_pallaslean_v6e.py:1111–1146` & `tests/test_bugs_ac_core.py:567–653`) proves mutually-exclusive `cond` `start`/`wait`, cross-semaphore `start(sem0)` + `wait(sem1)`, and `scan(length=2)` `start` + single `wait` all return `termination == "FAILED"`, while balanced multi-semaphore double-buffered pipelines return `PROVED`.

---

### Group C — Level C Symbolic & Algebraic Equivalence Verifier (`BUG-C01` .. `BUG-C08`)

#### `BUG-C01` [RESOLVED & VERIFIED] Distinct `SymMax` vs `SymMin` Lattice Nodes in `SymDom` & Z3 `_check_is_max` Verification
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/symdom.py`: `_sign` (`17–24`), `SymMax` (`27–58`), `SymMin` (`61–92`), `SymDom._cmp` (`168–178`), `SymDom.op` (`180–211`), `SymDom.reduce` (`213–221`)
  - `frontend/tpuverify/level_c.py`: `_check_is_max` (`120–134`), `_check_step_z3_universal` (`440–475`), `check_step` (`695–720`)
* **Resolving & Auditing Agents**: Resolved by Child 1 (`123c07af-d826-45b3-aa1d-c93f67ec8431`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  1. Replaced the shared opaque `sp.Function("max")` fallback (which mapped both `max` and `min` to the exact same symbol!) with two distinct, algebraically simplifying SymPy `sp.Function` classes in `symdom.py:27–92`: `SymMax` (idempotent, commutative/associative flattening, identity `-oo`, absorbing `+oo`, simplifying `SymMax(a, b) >= a` to `True`) and `SymMin` (dual lattice rules, `SymMin(a, b) <= a`), plus distinct `reduce_max` vs `reduce_min` reductions.
  2. Added Z3 semantic verification `_check_is_max` (`level_c.py:120–134`) in `check_step`: proves via Z3 that the kernel's updated running maximum `m_new` satisfies `m_new >= m_prev` AND `∀ col: m_new >= score[row, col]` (and equals `max(m_prev, max_j score[row, j])`), immediately refuting any kernel that uses `jnp.minimum`, `reduce_min`, or omits a column in row-max!
* **Verification Evidence**:
  - `test_bug_c01_symdom_max_vs_min_and_flash_minimum_rejected` (`tests/test_pallaslean_v6e.py:1151–1201` & `tests/test_bugs_ac_core.py:672–730`) confirms `SymDom.op("max", [a, b]) != SymDom.op("min", [a, b])` and proves that replacing `jnp.maximum` with `jnp.minimum` in FlashAttention (which produces 100% `NaN` at runtime) now returns `FAILED` in `check_step`.

---

#### `BUG-C02` [RESOLVED & VERIFIED] Full Universal Element/Head/Column Verification in `check_qk_norm_rope`, `check_gmm_step`, & `check_step`
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/level_c.py`: `_check_step_z3_universal` (`288–582`), `check_step` (`585–771`), `check_qk_norm_rope` (`1196–1312`), `check_gmm_step` (`1492–1634`)
  - `examples/portable_v6e_suite.py`: `flash_roles` (`444–460`), `ragged_roles` (`669–683`), `exp2_roles` (`1232–1250`)
  - `examples/level_c_specs.py`: `ragged_roles` (`21–29`), `flash_roles` (`32–41`)
* **Resolving & Auditing Agents**: Resolved by Child 1 (`123c07af-d826-45b3-aa1d-c93f67ec8431`) & Child 4 (`e135f722-d448-4d12-b717-4d8ed6895caf`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  1. `check_qk_norm_rope` (`level_c.py:1196–1312`): Eliminated `h in (0, num_q - 1)` corner sampling; now verifies **every** Q head `0 .. num_q_heads - 1`, **every** K head `0 .. num_kv_heads - 1`, all rows, and all `hd // 2` RoPE pairs `(x1*cos - x2*sin, x2*cos + x1*sin)` + RMSNorm denominator `sqrt(mean(x^2) + eps)`, plus V-column non-interference (`col >= q_size + kv_size`).
  2. `check_gmm_step` (`level_c.py:1492–1634`): Eliminated `col == 0` spot-checking; now runs over `Z3Dom` with universally quantified `(r, c)` across the full `(tm, tn)` tile (`0 <= r < tm, 0 <= c < tn`), verifying `lhs`/`rhs` HBM block-index mappings (`g_map`, `t_map`), group-mask boundary `row_in_group`, accumulation on `k > 0`, and `existing_out` preservation on inactive rows.
  3. `_check_step_z3_universal` (`level_c.py:288–582`): Replaces 2-row/2-lane SymPy spot-checking with a universal Z3 proof over symbolic `0 <= row < bq` and `0 <= lane < head_dim` (using uninterpreted `exp`/`exp2` homomorphisms `exp(a + b) == exp(a)*exp(b)` and `exp(0) == 1`).
* **Verification Evidence**:
  - `test_bug_c02_universal_coverage_qkr_heads_and_gmm_cols_maps` (`tests/test_pallaslean_v6e.py:1204–1252` & `tests/test_bugs_ac_core.py:737–849`) proves zeroing interior Q head `1` (out of 4), zeroing GMM column `7` (while col `0` is exact), or corrupting `g_map` in GMM all return `FAILED` (previously all three passed `PROVED`!).

---

#### `BUG-C03` [RESOLVED & VERIFIED] Full Softmax-Mixture + RMSNorm Algebraic Proof in `check_kimi_attn_res`
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/level_c.py`: `check_kimi_attn_res` (`1315–1489`)
* **Resolving & Auditing Agents**: Resolved by Child 1 (`123c07af-d826-45b3-aa1d-c93f67ec8431`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  - Rewrote `check_kimi_attn_res` (`level_c.py:1315–1489`) so that instead of merely checking absence of `dead_syms` at `(0, 0)`, it symbolically executes the kernel across all output dimensions and proves:
    1. Dead/masked banks contribute zero free symbols anywhere in the output; AND
    2. Every output element equals the exact RMSNorm-projected, max-shifted softmax convex combination $\sum_{s \in \text{live}} \exp(\text{logit}_s - m) \cdot V_s[d] \,/\, \sum_{s \in \text{live}} \exp(\text{logit}_s - m)$ where $\text{logit}_s$ matches the exact inner product of `RMSNorm(V_s) * w_norm` against `query_proj`.
* **Verification Evidence**:
  - `test_bug_c03_kimi_attn_res_full_mixture_and_dead_bank` (`tests/test_pallaslean_v6e.py:1255–1280` & `tests/test_bugs_ac_core.py:856–930`) verifies that a valid Kimi Attention-Residuals kernel returns `PROVED`, while a constant-zero kernel (`or_[...] = 0`), a kernel dropping `V_1`, or a kernel leaking a dead bank all return `FAILED`.

---

#### `BUG-C04` [RESOLVED & VERIFIED] Level C Proofs for `v6e.exp2_online_softmax` (`exp2` + `lse2`) & `v6e.flash_attn[single-step]`, Plus `cert_gen.py` Level C Gate
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/level_c.py`: `Roles` (`50–66`, `base="e" | "exp2"`, `lse`), `_check_step_z3_universal` & `check_step` (`288–771`, `exp2` + `log2` `lse` invariant), `check_single_step_attn` (`917–1191`)
  - `frontend/tpuverify/cert_gen.py`: `_is_attention_kernel` (`84–90`), `_has_level_c_proved` (`115–119`), `generate_certificates_lean` (`1166–1172`)
  - `examples/portable_v6e_suite.py`: `exp2_roles` (`1232–1250`), `exp2_score_spec` (`1253–1260`)
  - `examples/run_v6e.py`: Level C execution for `v6e.flash_attn[single-step]` (`271–291`) and `v6e.exp2_online_softmax` (`328–355`)
* **Resolving & Auditing Agents**: Resolved by Child 1 (`123c07af-d826-45b3-aa1d-c93f67ec8431`), Child 3 (`3e112184-c72d-4f98-9a11-8bb811377a06`), and Child 4 (`e135f722-d448-4d12-b717-4d8ed6895caf`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  1. Extended `check_step` to support `base="exp2"` (verifying $2^{s - m}$ rescaling, `LOG2E` score scaling, `acc * (1 / l)` final normalization, and final `lse = m + log2(l)` at `@final`) and wired `v6e.exp2_online_softmax` into `run_v6e.py` (`C:step@init`, `C:step`, `C:step@final`, `C:score[t=0]`, `C:skip-sound` — all 5 `PROVED` in `REPORT_v6e.md`).
  2. Implemented `check_single_step_attn` (`level_c.py:917–1191`) proving `C:single-step-scores` ($S = \text{scale}\cdot QK^\top + \text{mask}$) and universal `C:single-step-softmax` ($O = \text{softmax}(S - \max S) V$ across all rows and 128 lanes) for `v6e.flash_attn[single-step]` (both `PROVED` in `REPORT_v6e.md:148–149`).
  3. Added a hard soundness gate in `cert_gen.py:1166–1172`: any attention/softmax kernel lacking at least one `PROVED` Level C (`C:*`) obligation is skipped from receiving positive `satisfies_cert_*` / `tol_cert_*` Lean certificates.
* **Verification Evidence**:
  - `test_bug_c04_level_c_for_exp2_online_softmax_and_single_step_attn` (`tests/test_pallaslean_v6e.py:1283–1293`) and `test_bug_b02_no_positive_certs_for_failed_kernels` (`1477–1498`) confirm both kernels pass Level C (`PROVED`), appear in `REPORT_v6e.md`, and cannot obtain positive Lean tolerance certificates if Level C is omitted.

---

#### `BUG-C05` [RESOLVED & VERIFIED] `check_skip` Rejects Empty `cuts == []` (`UNKNOWN`) & Disjoins Multiple `assert_cut` Sites
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/level_c.py`: `check_skip` (`884–912`)
* **Resolving & Auditing Agents**: Resolved by Child 1 (`123c07af-d826-45b3-aa1d-c93f67ec8431`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  - In `check_skip` (`level_c.py:884–912`), when `cuts` is empty (`not cuts`), `check_skip` now immediately returns `Result("C:skip-sound", "UNKNOWN", "no assert_cut reached in kernel")` instead of defaulting `path = z3.BoolVal(True)` (which previously made `Not(path)` identically `False` $\to$ `unsat` $\to$ vacuous `PROVED`!).
  - When a kernel has multiple `assert_cut` sites (`len(cuts) >= 2`), `reached = z3.Or(*[g for g, _ in cuts])` accurately characterizes tile execution across all cut paths rather than discarding `cuts[1:]`.
* **Verification Evidence**:
  - `test_bug_c05_check_skip_empty_and_multi_cuts` (`tests/test_pallaslean_v6e.py:1296–1309` & `tests/test_bugs_ac_core.py:974–1005`) verifies an uninstrumented kernel without `assert_cut` returns `UNKNOWN` (never `PROVED`) and a 2-branch `assert_cut` kernel proves `PROVED` when sound and `FAILED` when either branch skips a kept `(row, col)`.

---

#### `BUG-C06` [RESOLVED & VERIFIED] All-Branch Path Enumeration in `check_scores` (`_explore_cond_paths`) & Switch Index Clamping in `Z3Dom.eq_index`
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/level_c.py`: `_explore_cond_paths` (`166–247`), `check_scores` (`795–881`)
  - `frontend/tpuverify/z3dom.py`: `Z3Dom.eq_index` (`185–194`)
  - `frontend/tpuverify/symdom.py`: `SymDom.eq_index` (`233–241`)
* **Resolving & Auditing Agents**: Resolved by Child 1 (`123c07af-d826-45b3-aa1d-c93f67ec8431`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  1. Replaced `cond_choice=nbr` (which picked only the single longest `cond` branch in `check_scores`, completely ignoring shorter branches!) with `_explore_cond_paths` (`level_c.py:166–247`), which recursively forks execution across **every** feasible branch of every `lax.cond` / `lax.switch`, conjoining the exact Z3 branch condition `dom.eq_index(idx, b, n_branches)` onto `path_guard` and verifying `cut_arr == score_spec` on every reachable branch reaching `assert_cut`.
  2. Updated `Z3Dom.eq_index(idx, k, n_branches)` (`z3dom.py:185–194`) and `SymDom.eq_index` (`symdom.py:233–241`) to match XLA/JAX `lax.switch` clamping semantics: branch `0` runs iff `idx <= 0`, branch `n - 1` runs iff `idx >= n - 1`, and interior branch `k` runs iff `idx == k`.
* **Verification Evidence**:
  - `test_bug_c06_check_scores_all_cond_branches_and_switch_clamping` (`tests/test_pallaslean_v6e.py:1312–1343` & `tests/test_bugs_ac_core.py:1006–1036`) proves a 2-branch kernel whose shorter branch scales scores by wrong factor `0.9` (while the longer branch uses `0.5`) returns `FAILED`, and Z3 confirms `dom.eq_index(v, 0, 3) <=> (v <= 0)` and `dom.eq_index(v, 2, 3) <=> (v >= 2)`.

---

#### `BUG-C07` [RESOLVED & VERIFIED] Mandatory Final HBM Output Write Check (`final=True`) Rejecting Unwritten `"junk"` in `check_step`
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/level_c.py`: `_is_junk` (`282–283`), `_check_step_z3_universal` (`515–565`), `check_step` (`585–771`, `final: bool = False`)
  - `examples/run_v6e.py`: `final=True` on `@final` step calls (`303, 319, 338`)
  - `examples/run_all.py`: `final=True` on `@final` step calls (`226, 255`)
* **Resolving & Auditing Agents**: Resolved by Child 1 (`123c07af-d826-45b3-aa1d-c93f67ec8431`) & Child 4 (`e135f722-d448-4d12-b717-4d8ed6895caf`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  - Previously, `check_step` only checked `o1 == acc1 / l1` *if* `"junk"` did not appear in `o1`, silently succeeding when `@pl.when(k == K - 1)` had an off-by-one bug (`k == K`) and never wrote `o_ref` at all!
  - Added `final: bool = False` to `check_step`: whenever `final=True` is passed (used on every `C:step@final` obligation), if any sampled or universally quantified entry of `o_ref` still depends on its pre-step `"junk"` symbol or fails to equal normalized `acc' / l'` (and `m' + log2(l')` for `lse`), `check_step` immediately returns `FAILED`.
* **Verification Evidence**:
  - `test_bug_c07_check_step_final_rejects_unwritten_junk` (`tests/test_pallaslean_v6e.py:1346–1351`) confirms calling `check_step(..., (0, 1, 3, 1), final=True)` (non-final iteration where `o_ref` is unwritten `"junk"`) returns `FAILED`, while final iteration `(0, 1, 3, 3)` with `final=True` returns `PROVED`.

---

#### `BUG-C08` [RESOLVED & VERIFIED] Symbolic `Interp._swap`, `±inf`/`NaN` Rejection in `_real_lit`, Negative `integer_pow`, Integer Bitwise/Shifts, Symbolic `reshape`/`concatenate`, & 3/4-Tuple `Element` Unpacking
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/interp.py`: `eval_eqn` (`240–305`, symbolic `reshape` / `concatenate` / `broadcast_in_dim` / `slice`), `_swap` (`524–569`, symbolic `dom.select` index updates)
  - `frontend/tpuverify/z3dom.py`: `_real_lit` (`12–17`), `Z3Dom.op` (`106–163`, negative `integer_pow` & integer bitwise/shift ops)
  - `frontend/tpuverify/level_c.py`: `_hbm_block_reader` (`776–792`, `dim[0] == "element"` unpacking via `dim[1]`)
* **Resolving & Auditing Agents**: Resolved by Child 1 (`123c07af-d826-45b3-aa1d-c93f67ec8431`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  1. `Interp._swap` (`interp.py:524–569`): When an `NDIndexer` contains symbolic Z3/SymPy indices or slices, `_swap` no longer mutates concrete Python dict cells only or raises `TypeError`; instead it constructs a functional array `Arr(old.shape, lambda idx: dom.select(in_slice(idx), val_at(idx), old.at(idx)))`.
  2. `_real_lit` (`z3dom.py:12–17`): Rejects `math.isinf(x) or math.isnan(x)` by raising `Unresolved(f"non-finite literal {x!r}")` instead of silently fabricating an unconstrained free real constant `z3.Real("NEG_INF")` (which could take value `+42.0` in Z3!).
  3. `Z3Dom.op` (`z3dom.py:106–163`): Implements negative `integer_pow(x, -k)` as `z3.RealVal(1) / (x ** k)` (e.g. `x^-1 == 1/x`, fixing `x ** -1 -> 1`!) and handles integer `xor`, `and`, `or`, `shift_left` (`a * 2^b`), and `shift_right_logical`/`arithmetic` (`tdiv(a, 2^b)`) on `IntSort()` without `RealSort` sort-mismatch crashes.
  4. `Interp.eval_eqn` (`interp.py:240–305`): Implements index-arithmetic `Arr` closures for `reshape` and `concatenate` so symbolic Z3 `IntRef` elements never hit `int(z3_expr)` crashes.
  5. `_hbm_block_reader` (`level_c.py:776–792`): Indexes `kind = dim[0]; sz = dim[1]` instead of `for kind, sz in block.dims`, seamlessly supporting 2-tuple `("blocked", sz)`, 3-tuple `("element", sz, pad)`, and 4-tuple `("element", sz, pad_lo, pad_hi)`.
* **Verification Evidence**:
  - `test_bug_c08_interp_symbolic_swap_reshape_concat_z3dom_and_element_dims` (`tests/test_pallaslean_v6e.py:1354–1390` & `tests/test_bugs_ac_core.py:1043–1125`) exercises every single one of these six sub-fixes directly in Z3 and `Interp`.

---

### Group B — Level B Lean 4 Formalization & Certificate Generator (`BUG-B01` .. `BUG-B08`)

#### `BUG-B01` [RESOLVED & VERIFIED] Non-Vacuous Lean 4 Concrete Formula Certificates (`round_cert_*`, `mask_bound_cert_*`), `KernelSpec`/`SatisfiesSpec` Instantiation, & Lean Rejection of Forged `eps_frac = Fr(0)`
* **Modified Files, Functions/Theorems, & Current Lines**:
  - `PallasLean/Spec.lean`: `KernelSpec` (`156–168`), `SatisfiesSpec` (`171–181`), `satisfiesSpec_of_triangle` (`185–208`)
  - `PallasLean/Rounding.lean`: `powUpBinomCubic` & `one_add_pow_le_powUpBinomCubic` (`625–658`), `gmmErrFormula` / `gmmErrFormulaFast` / `gmm_tile_err_sound` / `gmmErrFormula_f32_sound` (`697–808`), `quantGmmErrFormula` (`811–872`), `qkNormRopeErrFormula` / `qkNormRope_rstd_sound` / `qkNormRopeErrFormula_le_fast` (`876–1083`), `softmaxThenPvErrFormula` / `softmax_weight_div_sound` / `softmaxThenPvErrFormula_le_fast` (`1587–1778`), `onlineNormalizedErrFormula` / `onlineNorm_step_eq` / `onlineNormalizedErrFormula_le_fast` (`1782–2078`), `onlineExp2NormalizedErrFormula` / `exp2_recip_mul_norm_sound` / `onlineExp2NormalizedErrFormula_le_fast` (`2082–2415`), `div_err_bound` (`2432–2486`)
  - `frontend/tpuverify/roundoff.py`: `"cert_model"` dictionary emission across `softmax_then_pv` (`395–411`), `online_normalized` (`521–536`), `online_exp2_normalized` (`643–659`), `gmm_roundoff` (`955–963`), `quant_gmm_roundoff` (`998–1007`), `qk_norm_rope_roundoff` (`1093–1105`)
  - `frontend/tpuverify/cert_gen.py`: `_build_formula_cert_spec` (`252–633`), `_build_mask_cert_spec` (`643–699`), `_emit_model_lemmas` (`702–827`), `generate_certificates_lean` (`1005–1263`)
  - `PallasLean/Certificates.lean`: Section 2 concrete `round_cert_*`, `mask_bound_cert_*`, `mask_cert_*`, `kernel_spec_*`, `satisfies_cert_*`, `tol_cert_*`, and model-grounding theorems (`100–551`)
  - `examples/kernels.py`: `qk_norm_rope` `spec_tol=Fr(1, 25)` (`98`)
* **Resolving & Auditing Agents**: Initial Wave 1 scaffolding by Child 3 (`3e112184-c72d-4f98-9a11-8bb811377a06`); **Wave 2 audit defect caught by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`)** (who proved via `lake env lean` that Wave 1's `satisfies_cert_*` still accepted forged `eps_frac = Fr(0)` because `eps_rat` remained an unconstrained hypothesis RHS and `_hue`/`_heta`/`_hud`/`_hed` were unused); **remediated in Wave 2B by Child 6 (`38d349c8-24d9-4334-8d2c-caa1abaa5c38`) & Child 8 (`a6188881-798b-4795-a03a-df147ec76da0`, Gemini Carbon High)**; re-verified by Child 5.
* **Root-Cause Elimination & Implementation**:
  1. Formalized all 5 Level D exact rational error formulas inside Lean 4 (`PallasLean/Rounding.lean:697–2415`) bit-for-bit identical to `roundoff.py`, grounded in `RoundModel`, `STree`, `ExpModel`, `Exp2Model`, `DivModel`, and `RsqrtModel` (`gmm_tile_err_sound`, `gmmErrFormula_f32_sound`, `qkNormRope_rstd_sound`, `softmax_weight_div_sound`, `onlineNorm_step_eq`, `exp2_recip_mul_norm_sound`, `div_err_bound`).
  2. For every certified Level D kernel, `cert_gen.py` now emits:
     - Active model-grounding lemmas (`exp_model_sound_*`, `exp2_model_sound_*`, `div_model_sound_*`, `rmsnorm_elem_sound_*`, `rmsnorm_rstd_sound_*`, `gmm_tile_sound_*`, `gmm_f32_sound_*`) using `simpa only [hue, heta]` / `simpa only [hud, hed]` (zero dead `_hue` binders);
     - A **hypothesis-free concrete Lean 4 theorem** `theorem round_cert_<kid> : <ExactFormula>(concrete params) ≤ eps_rat` discharged inside Lean 4 via `(<ExactFormula>_le_fast ...).trans (by norm_num [...Fast])` (and `mask_bound_cert_<kid> : finiteMaskBound ... ≤ mask_rat` for finite-masked kernels);
     - `def kernel_spec_<kid> : KernelSpec State Input ι` binding `spec_tol`; and
     - `theorem satisfies_cert_<kid> : SatisfiesSpec (kernel_spec_<kid> ...) execOut execMut` and `theorem tol_cert_<kid>`, whose hypotheses `hround` / `hr` bind `<ExactFormula>(concrete params)` directly and chain `(hround ...).trans round_cert_<kid>` into `satisfiesSpec_of_triangle`.
  3. Anti-vacuity preservation in `cert_gen.py:1185–1192`: if a caller supplies an unsound `eps_raw < fspec.exact_val` (such as `eps_raw = Fr(0)`), `cert_gen.py` **never** bumps `eps_fr` up to `fast_val`; it emits `<ExactFormula>(...) ≤ eps_raw`, which Lean 4's kernel/tactic rejects!
* **Verification Evidence**:
  - `lake build` compiles `PallasLean/Rounding.lean` (2,490 lines) and `PallasLean/Certificates.lean` (656 lines) in 17s with `0` warnings/errors on `Rounding.lean`/`Certificates.lean` and `0` custom axioms across all 212 declarations.
  - `test_bug_b01_certificates_instantiate_kernelspec_and_satisfiesspec` (`tests/test_pallaslean_v6e.py:1395–1474`) and `test_bug_b01_non_vacuity_forged_zero_eps_rejected_by_lean` (`tests/test_bugs_lean_roundoff.py:495–614`) run `lake env lean` on forged `eps_frac = Fr(0)` certificates for **all 6 Level D kernels** and assert `proc.returncode != 0` on every single one (`6/6` rejected by Lean 4!).

---

#### `BUG-B02` [RESOLVED & VERIFIED] Strict Rejection of Failed / Unknown Kernels in `cert_gen.py` (`refute_*` Theorems Only, Zero Positive Certs)
* **Modified Files, Functions/Theorems, & Current Lines**:
  - `frontend/tpuverify/cert_gen.py`: `_classify_results` (`93–112`), `_emit_dynamic_section3` (`967–1002`), `generate_certificates_lean` (`1025–1027, 1068–1069, 1163–1173`)
  - `PallasLean/Certificates.lean`: `refute_v6e_flash_attn_causal_odd_block_q_129` (`640–642`), `refute_v6e_gmm_no_existing_out` (`645–647`), `refute_v6e_gmm_quant_midrun_reset` (`650–652`)
* **Resolving & Auditing Agents**: Resolved by Child 3 (`3e112184-c72d-4f98-9a11-8bb811377a06`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  - Removed `del results` from `generate_certificates_lean`! `_classify_results(results)` (`cert_gen.py:93–112`) inspects all obligations per kernel: a kernel enters `certified` **if and only if** it has $\ge 1$ obligation and every obligation status is in `{"PROVED", "N/A", "WARN"}` (zero `"FAILED"`, zero `"UNKNOWN"`). Any kernel with a `"FAILED"` or `"UNKNOWN"` obligation enters `failed`.
  - Section 1 (`fitsV6eScopedMemory` / `fitsV6eMemory`), Section 2 (`kernel_spec_*` / `satisfies_cert_*` / `tol_cert_*`), and Section 3 positive algebraic `cert_*` theorems are emitted **exclusively** for `kname in certified`. Failed negative-bug kernels receive **only** explicit `theorem refute_<kid>` refutation theorems (`CausalSkip.skip_unsound_odd_block_q`, `GroupedMM.gmm_uninit_vmem_leak`, `GroupedMM.gmm_quant_midrun_reset_loses_prior_block`).
* **Verification Evidence**:
  - Verified directly in committed `PallasLean/Certificates.lean`: **zero** positive `v6e_mem_cert_*`, `tol_cert_*`, `satisfies_cert_*`, or `cert_*` theorems exist for any of the 6 negative-bug workloads (`odd_block_q=129`, `ab_oob`, `weak_requires_len>=0`, `no_existing_out`, `quant_midrun_reset`, `vmem_overflow_guard` at 64 MiB), tested in `test_bug_b02_no_positive_certs_for_failed_kernels` (`tests/test_pallaslean_v6e.py:1477–1498`).

---

#### `BUG-B03` [RESOLVED & VERIFIED] Dynamic Suite-Driven Section 3 Algebraic Certificates (Zero Hardcoded `sglang`/`maxtext`/`kimi_attn_res_decode` in Portable `v6e` `Certificates.lean`)
* **Modified Files, Functions/Theorems, & Current Lines**:
  - `frontend/tpuverify/cert_gen.py`: `_emit_dynamic_section3` (`830–1002`), `generate_certificates_lean` (`1241–1257`)
  - `PallasLean/Certificates.lean`: Section 3 (`553–654`)
* **Resolving & Auditing Agents**: Resolved by Child 3 (`3e112184-c72d-4f98-9a11-8bb811377a06`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  - Deleted the hardcoded `_BUILTIN_ALGEBRA_CERTS` string block (which emitted external `sglang.*`, `maxtext.*`, and absent `kimi_attn_res_decode` theorems into portable `v6e` `Certificates.lean` while omitting `v6e.exp2_online_softmax` and `v6e.update_kv_cache_dma`).
  - `_emit_dynamic_section3` dynamically emits Lean 4 algebraic/pipeline theorems strictly for the `certified` kernels present in `results`, parameterized by each kernel's actual `n_blocks`, `block_q`, `block_k`, and `tiles_k`: including `cert_v6e_exp2_online_softmax_exp2_exact`, `cert_v6e_exp2_online_softmax_lse2_exact`, `cert_v6e_update_kv_cache_dma_scatter_list`, `cert_v6e_flash_attn_single_step_exact`, `cert_v6e_flash_attn_causal_multi_block_causal_skip`, `cert_v6e_flash_attn_causal_multi_block_online_softmax`, `cert_v6e_ragged_mqa_requires_len_256_online_softmax`, `cert_v6e_qk_norm_rope_v_isolated`, `cert_v6e_qk_norm_rope_rope_isometry`, `cert_v6e_gmm_with_existing_out_k_tiles`, and `cert_v6e_kv_page_write*_scatter*`.
* **Verification Evidence**:
  - `test_bug_b03_no_hardcoded_external_certs_in_portable_v6e` (`tests/test_pallaslean_v6e.py:1501–1508`) confirms `"cert_sglang_"`, `"cert_maxtext_"`, and `"kimi_attn_res_decode"` are absent from `PallasLean/Certificates.lean` while `cert_v6e_exp2_online_softmax_exp2_exact` and `cert_v6e_update_kv_cache_dma_scatter_list` are present and kernel-checked.

---

#### `BUG-B04` [RESOLVED & VERIFIED] Exact Number-Theoretic Causal Tile-Skipping Theorem (`skip_sound_iff_gcd_gt_one`: `gcd(bq, bk) > 1`, Not `8 | bq ∧ 8 | bk`)
* **Modified Files, Functions/Theorems, & Current Lines**:
  - `PallasLean/CausalSkip.lean`: `skip_sound_gcd` (`28–53`), `skip_sound` (`56–63`, corollary for `d ≥ 2`), `skip_unsound_of_coprime` (`67–108`), `skip_sound_iff_gcd_gt_one` (`111–124`), `skip_unsound_odd_block_q` (`127–129`), `skip_sound_3_3` (`131–133`)
  - `examples/portable_v6e_suite.py`: causal-skip docstring (`534–540`)
  - `README.md` (`125`) & `README_zh.md` (`125`)
* **Resolving & Auditing Agents**: Resolved by Child 3 (`3e112184-c72d-4f98-9a11-8bb811377a06`) & Child 4 (`e135f722-d448-4d12-b717-4d8ed6895caf`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  - Proved both directions of the exact Bézout characterization in `PallasLean/CausalSkip.lean`:
    1. **Sufficiency (`skip_sound_gcd`)**: Whenever `1 < Nat.gcd bq bk`, let $g = \gcd(bq, bk) \ge 2$; since $g \mid c \cdot bk$ and $g \mid (r + 1) \cdot bq$, $\neg(c \cdot bk < (r + 1) \cdot bq - 1)$ implies $c \cdot bk \ge (r + 1) \cdot bq$, hence $c \cdot bk + j \ge (r + 1) \cdot bq > r \cdot bq + i$ for all $i < bq, j < bk$ (instantiated at $bq = bk = 3$ in `skip_sound_3_3`, refuting the false `"iff 8 | bq and 8 | bk"` claim!).
    2. **Necessity (`skip_unsound_of_coprime`)**: Whenever `Nat.gcd bq bk = 1` with $bq > 1, bk > 0$, modular inverse / Bézout's identity constructs $(r, c)$ with $c \cdot bk = (r + 1) \cdot bq - 1$, where tile $(r, c)$ is skipped (`¬ runs r bq c bk`) yet diagonal entry $(i, j) = (bq - 1, 0)$ satisfies $c \cdot bk + 0 = r \cdot bq + (bq - 1)$ (`col == row`, kept!).
    3. **Biconditional (`skip_sound_iff_gcd_gt_one`)**: Combines both into `∀ hbq : 1 < bq, ∀ hbk : 0 < bk, (∀ r c, ¬ runs r bq c bk → ∀ i < bq, ∀ j < bk, c * bk + j > r * bq + i) ↔ 1 < Nat.gcd bq bk`.
  - Updated `README.md`, `README_zh.md`, and `examples/portable_v6e_suite.py` to state the exact `gcd(bq, bk) > 1` condition (noting TPU v6e MXU tiling chooses multiples of `(8, 128)`, which implies $\gcd \ge 8 > 1$).
* **Verification Evidence**:
  - `lake build` + `#print axioms PallasLean.CausalSkip.skip_sound_iff_gcd_gt_one` (`[propext, Classical.choice, Quot.sound]`) + `test_bug_b04_causal_skip_iff_gcd_gt_one_lean_and_docs` (`tests/test_pallaslean_v6e.py:1511–1517`).

---

#### `BUG-B05` [RESOLVED & VERIFIED] List-Schedule Pipeline Semantics (`finalList_nil` Empty 0-Step Grids & `multi_contiguous_runs_accumulate`)
* **Modified Files, Functions/Theorems, & Current Lines**:
  - `PallasLean/Pipeline.lean`: `runListFrom` (`114–123`), `runList` (`125–128`), `finalList` (`130–135`), `finalList_nil` (`137–139`), `lastWriteList` (`146–148`), `overwrite_is_scatter_list` (`168–173`), `two_contiguous_runs_accumulate` (`207–225`), `multi_contiguous_runs_accumulate` (`278–302`)
* **Resolving & Auditing Agents**: Resolved by Child 3 (`3e112184-c72d-4f98-9a11-8bb811377a06`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  - Added list-indexed pipeline execution `runList` / `finalList` over `sched : List ℕ` (where `sched = []` models a 0-step dynamic grid such as `num_active = 0` in Grouped Matmul, proved in `finalList_nil : finalList g body h0 [] = h0`, unlike `Nat`-indexed `run ... 0` which always ran 1 step).
  - Proved `overwrite_is_scatter_list` for arbitrary `sched : List ℕ` (including `[]` and duplicate page indices) and proved `two_contiguous_runs_accumulate` & `multi_contiguous_runs_accumulate` over arbitrary lists of `(block_id, trip_count)` runs `runs : List (ℕ × ℕ)`, generalizing `same_block_step` beyond constant single-block schedules.
* **Verification Evidence**:
  - `lake build` + `#print axioms` on all 11 `Pipeline.lean` theorems + `test_bug_b05_pipeline_finallist_empty_and_multirun` (`tests/test_pallaslean_v6e.py:1520–1524`).

---

#### `BUG-B06` [RESOLVED & VERIFIED] Strictly Positive Softmax Denominators (No `0 / 0 = 0`), Multi-Step `sglangFaLoop` / `maxtextRaggedLoop`, & Base-2 `osState2` + `lse2_exact`
* **Modified Files, Functions/Theorems, & Current Lines**:
  - `PallasLean/OnlineSoftmax.lean`: `procSum_exp_pos` (`72–84`), `osState_denom_pos` (`86–91`), `online_softmax_exact_pos` (`94–104`), `kimi_attn_res_exact_pos` (`199–211`), `sglangFaLoop` & `sglangFaLoop_exact_pos` (`215–307`), `maxtextRaggedLoop` & `maxtextRaggedLoop_exact_pos` (`310–396`), `prod_exp2_telescope` (`400–408`), `osState2` & `osState2_closed` (`414–431`), `osState2_denom_pos` (`447–452`), `online_exp2_softmax_exact_pos` (`462–472`), `lse2` & `lse2_exact` (`474–489`)
* **Resolving & Auditing Agents**: Resolved by Child 3 (`3e112184-c72d-4f98-9a11-8bb811377a06`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  1. Eliminated reliance on Lean's `0 / 0 = 0` convention: under explicit non-emptiness `(hne : ∃ k < n, ¬ skip k ∧ c k < c (k + 1))` (or `0 < n` for `kimi_attn_res_exact_pos`), proved `0 < osState c skip x (fun _ => 1) mu n` and `0 < procSum c skip (fun j => Real.exp (x j) * 1) n` alongside the normalized quotient equality (`online_softmax_exact_pos`, `kimi_attn_res_exact_pos`).
  2. Chained `sglang_fa_step` and `maxtext_ragged_step` across $n$-block loops (`sglangFaLoop`, `maxtextRaggedLoop`) by induction (`sglangFaLoop_exact_pos`, `maxtextRaggedLoop_exact_pos`), proving loop denominator positivity at every active step so intermediate rescaling divisions `(acc * l_old) / l_new` never divide by zero.
  3. Formalized base-2 online softmax `osState2` (`2^(x_j - mu_n)` telescoping via `prod_exp2_telescope`), proved `online_exp2_softmax_exact_pos`, and proved `lse2_exact : mu n + Real.logb 2 (osState2 c skip x (fun _ => 1) mu n) = lse2 c skip x n`.
* **Verification Evidence**:
  - `lake build` + `#print axioms` across all 25 theorems in `PallasLean/OnlineSoftmax.lean` + `test_bug_b06_online_softmax_pos_denom_multistep_and_exp2_lse2` (`tests/test_pallaslean_v6e.py:1527–1535`).

---

#### `BUG-B07` [RESOLVED & VERIFIED] `ExpModel`/`Exp2Model` Non-Negativity, Bounded Overflow Models, `RsqrtModel`/`Log2Model`, & Regularized $\varepsilon > 0$ RMSNorm Lemmas
* **Modified Files, Functions/Theorems, & Current Lines**:
  - `PallasLean/Rounding.lean`: `ExpModel` (`173–181`, `hue : 0 ≤ ue`, `hetae : 0 ≤ etae`), `exp_rel_err` (`196–227`), `Exp2Model` (`243–250`, `hue2 : 0 ≤ ue2`, `hetae2 : 0 ≤ etae2`), `exp2_rel_err` (`264–307`), `RsqrtModel` (`320–327`), `Log2Model` (`329–336`), `BoundedRoundModel` (`338–353`), `BoundedDivModel` (`355–365`), `rsqrt_rel_err` (`368–438`)
  - `PallasLean/RoPERMSNorm.lean`: `rmsNormElem_denom_pos` (`69–72`), `rmsNormElem_abs_le` (`74–93`), `rmsNormElem_scale_pos_reg` (`95–104`), `rmsNormElem_eps_diff_le` (`106–120`)
* **Resolving & Auditing Agents**: Resolved by Child 3 (`3e112184-c72d-4f98-9a11-8bb811377a06`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  1. Added `hue : 0 ≤ ue`, `hetae : 0 ≤ etae` to `ExpModel` and `hue2 : 0 ≤ ue2`, `hetae2 : 0 ≤ etae2` to `Exp2Model`; defined `RsqrtModel`, `Log2Model`, `BoundedRoundModel` (gating rounding validity on `|x| ≤ maxVal` to model finite IEEE/BF16 range), and `BoundedDivModel`; and proved `rsqrt_rel_err` bounding `|rm.frsqrt d' - 1 / Real.sqrt d|`.
  2. Extended `PallasLean/RoPERMSNorm.lean` from unregularized `eps = 0` (`rmsNormElem_scale_pos`) to regularized `eps > 0` (`eps = 1e-6` in real kernels): proved `rmsNormElem_denom_pos` (`0 < Real.sqrt (ms + eps)` for `0 ≤ ms, 0 < eps`), `rmsNormElem_abs_le` (`|rmsNormElem x w ms eps| ≤ |x| * |w| / Real.sqrt eps`), scale-sub-invariance `rmsNormElem_scale_pos_reg`, and Lipschitz $\varepsilon$-perturbation bound `rmsNormElem_eps_diff_le`.
* **Verification Evidence**:
  - `lake build` + `#print axioms` across all 69 theorems in `Rounding.lean` and 8 theorems in `RoPERMSNorm.lean` (`0` `sorry`/`admit`/`axiom`) + `test_bug_b07_rounding_and_rope_rmsnorm_hypotheses` (`tests/test_pallaslean_v6e.py:1538–1548`).

---

#### `BUG-B08` [RESOLVED & VERIFIED] Per-TensorCore (`96 GiB` / `103 GB`) vs Per-Chip (`192 GiB` / `206 GB`) HBM Distinction on Dual-TensorCore TPU v7x (Ironwood)
* **Modified Files, Functions/Theorems, & Current Lines**:
  - `frontend/tpuverify/arch.py`: `TPUArchSpec.tensor_cores_per_chip` (`27`), `TPUArchSpec.hbm_capacity_bytes` (`32`), `TPUArchSpec.chip_hbm_capacity_bytes` (`56–58`), `TPU_V6E` (`65–90`, `tensor_cores_per_chip=1`, `34_400_000_000`), `TPU_V7X` (`95–121`, `tensor_cores_per_chip=2`, `103_000_000_000` per TC / `206_000_000_000` per chip)
  - `PallasLean/Spec.lean`: `TPUArch.tensorCoresPerChip` (`35`), `TPUArch.chipHbmCapacityBytes` (`43–44`), `v6e_chip_hbm` (`82`), `v7xArch_chip_hbm` (`84–85`)
  - `README.md` (`26`) & `README_zh.md` (`26`)
* **Resolving & Auditing Agents**: Resolved by Child 2 (`0a30023d-1903-4917-a40c-b4c9c0aa3ca0`), Child 3 (`3e112184-c72d-4f98-9a11-8bb811377a06`), and Child 4 (`e135f722-d448-4d12-b717-4d8ed6895caf`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  - Added `tensor_cores_per_chip` (`1` on v6e, `2` on v7x matching `ChipVersion.TPU_7X.num_physical_tensor_cores_per_chip == 2`) and `chip_hbm_capacity_bytes = tensor_cores_per_chip * hbm_capacity_bytes` in `arch.py` and `PallasLean/Spec.lean` (`theorem v7xArch_chip_hbm : v7xArch.chipHbmCapacityBytes = 206000000000 := rfl`), and updated the hardware comparison tables in `README.md` and `README_zh.md` to state `96 GiB per TC / 192 GiB per chip (2 TCs)`.
* **Verification Evidence**:
  - `test_bug_b08_v7x_per_tensorcore_vs_per_chip_hbm` (`tests/test_pallaslean_v6e.py:1551–1562` & `tests/test_bugs_mosaic_llo.py:61–71`) cross-checks `TPU_V6E` and `TPU_V7X` directly against `jax._src.tpu_info.get_tpu_info_for_chip`, `Spec.lean`, and `README.md`.

---

### Group M — Mosaic MLIR Analyzer, Final LLO Parser, Drivers, & Tooling (`BUG-M01` .. `BUG-M09`)

#### `BUG-M01` [RESOLVED & VERIFIED] Weakref-Finalized `_EXPORT_CACHE` (Zero GC Lambda Address Aliasing) & Cycle-Safe Recursive PyTree `_canonical_arg_sig`
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/mosaic.py`: `_UncacheableError` (`193–194`), `_EXPORT_CACHE` / `_STRONG_CALLABLE_REFS` / `_evict_cache_key` (`197–207`), `clear_cache` (`210–213`), `_canonical_arg_sig` (`216–280`), `export` (`283–337`)
* **Resolving & Auditing Agents**: Resolved by Child 2 (`0a30023d-1903-4917-a40c-b4c9c0aa3ca0`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  1. Eliminated raw `id(fn)` cache collisions across garbage-collected lambdas: `export()` attaches `weakref.ref(fn, _make_evictor(cache_key))` so the moment `fn` is finalized by CPython GC — **before** its memory address can ever be reused by a new lambda — all `_EXPORT_CACHE` entries for `fn_id` are evicted! For custom slotted callables that do not support weakrefs (`TypeError`), `_STRONG_CALLABLE_REFS[fn_id] = fn` keeps `fn` alive until `clear_cache()` so its `id(fn)` remains unique.
  2. Replaced shallow `[(a.shape, a.dtype) if hasattr(a, "shape") else a]` keying with recursive `_canonical_arg_sig` (`mosaic.py:216–280`), distinguishing `bool` vs `int` (`True` vs `1`), `+0.0` vs `-0.0` (`math.copysign`), `NaN`, nested dicts/lists/tuples/custom PyTrees, and detecting cyclic containers (`seen_containers`) via `_UncacheableError` (bypassing caching cleanly instead of crashing).
* **Verification Evidence**:
  - `test_bug_m01_export_cache_gc_aliasing_and_pytree_sig` (`tests/test_pallaslean_v6e.py:1567–1613` & `tests/test_bugs_mosaic_llo.py:78–181`) allocates and deletes alternating 256 KiB and 80 MiB lambdas across `gc.collect()` cycles (observing CPython `id()` reuse!), proving the 80 MiB kernel never inherits the 256 KiB kernel's MLIR (`fits_scoped_vmem == False` every time) and `len(_EXPORT_CACHE) == 0` after GC.

---

#### `BUG-M02` [RESOLVED & VERIFIED] Vector & Scalar `arith.truncf` Regex (`f32_to_bf16_truncs`) & Non-Zero Reporting in `REPORT_v6e.md`
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/mosaic.py`: `_F32_TO_BF16_RE` (`405–408`), `analyze_mosaic` (`835–837`)
  - `REPORT_v6e.md` (`16–27`) & `examples/results_v6e.json`
* **Resolving & Auditing Agents**: Resolved by Child 2 (`0a30023d-1903-4917-a40c-b4c9c0aa3ca0`) & Child 4 (`e135f722-d448-4d12-b717-4d8ed6895caf`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  - Replaced `r"arith\.truncf\b.*?\bf32\s+to\s+vector<[^>]+xbf16>"` (where `\bf32` never matched after `x` in `vector<8x128xf32>`) with:
    ```python
    _F32_TO_BF16_RE = re.compile(
        r"\barith\.truncf\b[^\n]*?(?:vector<[^>\n]*x|\b)f32\s+to\s+(?:vector<[^>\n]*x)?bf16\b"
    )
    ```
    matching vector-to-vector, scalar-to-scalar, and mixed `f32 -> bf16` truncations while excluding `f32 -> f16` and commented lines.
* **Verification Evidence**:
  - `test_bug_m02_f32_to_bf16_truncs_nonzero_in_mosaic_and_report` (`tests/test_pallaslean_v6e.py:1616–1629`) confirms `v6e.qk_norm_rope == 2`, `v6e.flash_attn[single-step] == 2`, `v6e.exp2_online_softmax == 2`, `v6e.flash_attn[causal,multi-block] == 1`, and verifies the non-zero `f32->bf16` column in committed `REPORT_v6e.md`.

---

#### `BUG-M03` [RESOLVED & VERIFIED] Balanced Nested-`vector<...>` MLIR Parser, `(8, 128)` VREG Tile Padding, Sub-Byte Dtypes, `grid=()` 1× Buffering, & `tpu_info` Cache Invalidation
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/mosaic.py`: `_DTYPE_BITS` (`383–403`), `_clear_tpu_info_caches` (`88–98`), `tpu_context` (`102–165`), `_strip_mlir_comments` (`418–419`), `_extract_balanced` (`422–448`), `_split_top_level` (`451–499`), `_parse_memref_at` (`502–517`), `_iter_memrefs` (`520–540`), `_iter_alloc_memrefs` (`543–573`), `_extract_main_func_header` (`576–637`), `_window_param_entries` (`640–663`), `_is_grid_free` (`666–674`), `_parse_dims_and_dtype` (`677–709`), `_memref_bytes` (`712–749`), `analyze_mosaic` (`752–851`)
* **Resolving & Auditing Agents**: Resolved by Child 2 (`0a30023d-1903-4917-a40c-b4c9c0aa3ca0`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  1. Replaced `memref<([^>]+)>` regexes with balanced bracket parsers (`_extract_balanced`, `_split_top_level`, `_parse_memref_at`) after `_strip_mlir_comments`, accurately parsing `memref<2x16xvector<8x128xbf16>, #tpu.memory_space<vmem>>`, multi-line `func.func @main(...) attributes {...}` headers, and `memref.alloca()` / `memref.alloc()` with `{alignment = 64 : i64}` attributes.
  2. Implemented TPU VMEM `(8, 128)` VREG tile padding in `_memref_bytes` (`mosaic.py:712–749`): untiled VMEM scalar memrefs pad `(dim[-2], dim[-1])` up to multiples of `(arch.num_sublanes=8, arch.num_lanes=128)` (or `#tpu.tiled<[...]>` tile dims when explicitly annotated), whereas SMEM scalar memrefs remain unpadded and already-vectorized `vector<8x128x...>` memrefs are not double-padded. Dynamic `?` dimensions raise `ValueError`.
  3. Replaced truncating integer byte maps (`"i4": 1`, `"i1": 1`) with exact bit-width table `_DTYPE_BITS` (`i32/f32=32`, `bf16/f16/i16=16`, `f8*/i8=8`, `i4/ui4/f4E2M1FN=4`, `i2=2`, `i1=1`) using `math.ceil(elems * bits / 8)`.
  4. `_is_grid_free` (`666–674`) detects `iteration_bounds = array<i64>` (0D `grid=()`) or omitted `window_params` and applies 1× single-buffering rather than 2× pipeline double-buffering; `_window_param_entries` inspects `pipeline_mode = <synchronous>` per argument independently of `element_window`.
  5. `_clear_tpu_info_caches()` calls `get_tpu_info.cache_clear()` on both entry and `finally:` exit of `tpu_context` so JAX's `@jax_util.cache` (`StrongLRUCache`) never leaks stale `v6e`/`v7x` `TpuInfo` across context switches.
* **Verification Evidence**:
  - `test_bug_m03_mosaic_nested_vector_vreg_padding_subbyte_gridfree_and_cache` (`tests/test_pallaslean_v6e.py:1632–1660` & `tests/test_bugs_mosaic_llo.py:184–355`) verifies `10000x1x128xf32` pads sublane `1 -> 8` (`81,920,000 B > 64 MiB -> fits_scoped_vmem == False`), `129x128xbf16` grid-free pads `129 -> 136` (`34,816 B`), `i4`/`f4E2M1FN`/`i2`/`i1` byte counts are exact, `?x128xf32` raises `ValueError`, and `get_tpu_info.cache_info().currsize == 0` on `tpu_v7x_context` enter/exit.

---

#### `BUG-M04` [RESOLVED & VERIFIED] Final LLO Multi-Line Bundle Parser, `vpop`/`vmatprep`/`vmatpush` MXU Slot Exclusion, Comment & Quoted-String Stripping, & Pseudo-Op Filtering
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/llo_verify.py`: `_NON_MXU_SLOT_PREFIXES = ("vpop", "vmatprep", "vmatpush")` (`97`), `_IGNORED_MNEMONICS` / `_IGNORED_MNEMONIC_PREFIXES` (`98–100`), `_strip_comments` (`103–168`), `_is_ignored_mnemonic` (`171–183`), `_extract_mnemonic` (`186–204`), `_is_mxu_unit_op` / `_is_mxu_op` (`265–278`), `_consume_bundle_text` (`281–290`), `parse_final_bundles` (`293–471`)
  - `validate/aot_v6e_out/aot_v6e_results.json`: regenerated across all 14 workloads on real `v6e-1`
* **Resolving & Auditing Agents**: Initial Wave 1 fix by Child 2 (`0a30023d-1903-4917-a40c-b4c9c0aa3ca0`); **live `libtpu 0.0.42.1` defects diagnosed in Wave 2 by Child 2 & Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`)** (catching `vmatprep.*.mxu0` & `vmatpush3.*.mxu1` pushing `mxu0_ops + mxu1_ops > mxu_ops` on `ragged_mqa`/`gmm`, plus `%99 = compiler-scheduling-barrier` and `inlined_call_operand.<no memory space>` leaking `"compiler"` and `"inlined_call_operand."` into `top_mnemonics`); **remediated in Wave 2B by Child 7 (`d8464f29-2181-4e50-a13d-9c654ddbae51`, Gemini Carbon High)**; re-verified by Child 5.
* **Root-Cause Elimination & Implementation**:
  1. `_consume_bundle_text` (`llo_verify.py:281–290`) accumulates `{ ... }` VLIW bundles across arbitrary newlines by brace depth.
  2. `_strip_comments` (`103–168`) runs a character-level state machine stripping nested/multi-line `/* ... */` comments, `// ...` comments, `# ...` line comments (preserving `[#allocation19_spill]` inside brackets!), and `"..."` string literal contents (so `"compiler { shalt } _spill"` never triggers fake mnemonics, braces, `has_shalt`, or spill counts).
  3. `_is_mxu_unit_op` and `_is_mxu_op` (`265–278`) exclude all three non-matmul MXU register-transfer prefixes `_NON_MXU_SLOT_PREFIXES = ("vpop", "vmatprep", "vmatpush")`, guaranteeing `mxu0_ops + mxu1_ops <= mxu_ops` in complete agreement with `libtpu`'s per-bundle utilization table `MXU` column!
  4. `_extract_mnemonic` & `_is_ignored_mnemonic` (`171–204`) handle `[thread:$0]` and `@p0` predicate prefixes, allow interior hyphens without trailing `.`/`-`, filter `snop`, `vnop`, `inlined_call*`, and `compiler*` (`compiler-scheduling-barrier`), check exact `mnem == "shalt"` (excluding `shalt.err`), and exclude `vsyncpa`/`vsyncadd` from `dma_waits`.
* **Verification Evidence**:
  - Verified across **all 67 bundle records** (`llo_bundles` + `primary_llo`) of all **13/13** compiled kernels in live `validate/aot_v6e_out/aot_v6e_results.json` (`test_bug_m04_llo_multiline_comments_prefixes_vpop_shalt_and_vsyncpa`, `tests/test_pallaslean_v6e.py:1663–1718`): `mxu0_ops + mxu1_ops <= mxu_ops` holds on `67/67` records and `0` `"compiler"`, `"inlined_call*"`, or trailing-punctuation tokens exist anywhere in `top_mnemonics`.

---

#### `BUG-M05` [RESOLVED & VERIFIED] Automatic `donate_argnums` & `mosaic_names` Derivation (Including `jax 0.10.2` `"TPU v6 lite"`) and Mosaic-Aware `_primary_bundle` Selection
* **Modified Files, Functions, & Current Lines**:
  - `validate/aot_compile_v6e.py`: `_derive_alias_info` (`146–184`), `_worker_compile_one` (`187–256`), `_bundle_hlo_stem` (`321–323`), `_primary_bundle` (`326–368`)
  - `frontend/tpuverify/mosaic.py`: `jax._src.pallas.mosaic.tpu_info` import fallback (`21–24`), `tpu_context` `("TPU v6e", "TPU v6 lite")` candidate probe (`114–127`)
  - `validate/aot_v6e_out/aot_v6e_results.json`: regenerated on real `v6e-1` (`pallas-v6e-1-cf308b09-asouth1c`)
* **Resolving & Auditing Agents**: Initial Wave 1 fix by Child 2 (`0a30023d-1903-4917-a40c-b4c9c0aa3ca0`); **Wave 2 audit defect caught by Child 2 & Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`)** (`_derive_alias_info` hit silent `except Exception` on `jax 0.10.2` on the TPU VM because `jax._src.tpu_info` was absent and `"TPU v6e"` returned `None` from `chip_version_from_device_kind`, leaving `donate_argnums: []` and `copy.3` in `aot_v6e_results.json`); **remediated in Wave 2B by Child 7 (`d8464f29-2181-4e50-a13d-9c654ddbae51`, Gemini Carbon High)**; re-verified by Child 5.
* **Root-Cause Elimination & Implementation**:
  1. `_derive_alias_info(fn, args, target="v6e")` (`aot_compile_v6e.py:146–184`, with silent `try/except` removed!) traces `fn(*args)` to map Pallas `input_output_aliases` back to top-level `jax.jit` `donate_argnums` and exports Mosaic MLIR under `tpu_context("v6e")` (now compatible with `jax 0.10.2`'s `"TPU v6 lite"`) to extract exact `mosaic_names`.
  2. `_worker_compile_one` compiles with `jax.jit(fn, in_shardings=..., donate_argnums=donate_argnums)`, eliminating XLA's 338-bundle `copy.3` HBM buffer-copy thunk (`alias_size_in_bytes = 134,217,728` B on `kv_page_write*`, `2,097,152` B on `update_kv_cache_dma`, `262,144` B on `gmm[with_existing_out]` and `gmm[quant_midrun_reset]`).
  3. `_primary_bundle` (`326–368`) ranks bundles by `(matches_mosaic_name, not_is_helper_copy_or_fusion_or_tlp, mxu_ops + eup_ops, valu_ops + dma_starts, num_bundles)`, deterministically selecting the true Pallas Mosaic kernel even when `mxu_ops + eup_ops == 0`.
* **Verification Evidence**:
  - `test_bug_m05_aot_v6e_donate_argnums_and_primary_bundle` (`tests/test_pallaslean_v6e.py:1721–1779`) verifies on live `validate/aot_v6e_out/aot_v6e_results.json` that all **13/13** compiled kernels have non-empty `mosaic_names`, all **5/5** aliased kernels have `donate_argnums` (`[2], [2], [2], [3], [4]`) and `alias_size_in_bytes > 0`, `_primary_bundle` selects `v6e_kv_page_write.1`, `v6e_kv_page_write_warn.1`, and `v6e_update_kv_cache_dma.1`, and `unused_input_warn`'s redundant VMEM DMA is directly exposed (`dma_starts: 4` vs `3`, `num_bundles: 151` vs `100`).

---

#### `BUG-M06` [RESOLVED & VERIFIED] `validate/aot_compile_v7x.py` Uses `collect_llo_summaries` Instead of Raw `*final*.txt` Utilization-Table Globbing
* **Modified Files, Functions, & Current Lines**:
  - `validate/aot_compile_v7x.py`: `collect_llo_summaries` import & call (`23, 211–216`)
* **Resolving & Auditing Agents**: Resolved by Child 2 (`0a30023d-1903-4917-a40c-b4c9c0aa3ca0`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  - Replaced `(out / "llo").rglob("*final*.txt")` + `parse_final_bundles(name, f)` in `validate/aot_compile_v7x.py` with `collect_llo_summaries(name, out / "llo", seen=seen_llo)`, which selects `*-final_bundles.txt` (falling back to `*-final-top-level-llo.txt` only if no bundle dump exists) and pairs each bundle dump with its `*-final_hlo-static-per-bundle-utilization.txt` sidecar instead of parsing utilization headers as fake instructions.
* **Verification Evidence**:
  - `test_bug_m06_aot_v7x_uses_collect_llo_summaries` (`tests/test_pallaslean_v6e.py:1782–1795` & `tests/test_bugs_mosaic_llo.py:569–607`) verifies via AST inspection and live directory execution that utilization files are paired rather than parsed as standalone bundles.

---

#### `BUG-M07` [RESOLVED & VERIFIED] Multi-Subkernel `pallas_call` Verification Across `run_all.py`, `run_v6e.py`, `scan_5repos.py`, & `obligations.py`
* **Modified Files, Functions, & Current Lines**:
  - `examples/run_all.py`: `level_a` (`96–146`, `return last_mdl` dedented outside `for k_idx, mdl in enumerate(...)`)
  - `examples/run_v6e.py`: `_run_level_a` (`118–175`, iterating `for k_idx, mdl in enumerate(mdls):` with `k_idx` naming)
  - `examples/scan_5repos.py`: `run_one` (`81–148`, passing `fn_args` to all subkernels and aggregating worst-case status across `for sk in entry["subkernels"]:`)
  - `frontend/tpuverify/obligations.py`: `check_kernel` (`2076–2095`, explicit `FAILED` obligation when `k_idx >= len(lowered)` instead of silent fallback to `lowered[0]`)
* **Resolving & Auditing Agents**: Resolved by Child 1 (`123c07af-d826-45b3-aa1d-c93f67ec8431`) & Child 4 (`e135f722-d448-4d12-b717-4d8ed6895caf`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  - Fixed all four multi-subkernel truncation sites: `run_all.py` processes every extracted `pallas_call` equation before returning; `run_v6e.py` iterates over all `enumerate(mdls)` rather than `mdls[0]`; `scan_5repos.py` passes `fn_args=(fn, args)` on `idx >= 1` so subkernels `#1+` undergo full Mosaic/VMEM verification and aggregates `FAILED`/`UNKNOWN` across all subkernels; and `obligations.py` emits `Result(f"{arch.key}-mosaic-lower", "FAILED", ...)` if `mdl`'s `#k_idx` suffix exceeds `len(lowered)`.
* **Verification Evidence**:
  - `test_bug_m07_multi_subkernel_handling_across_runners_and_obligations` (`tests/test_pallaslean_v6e.py:1798–1811` & `tests/test_bugs_suite_drivers.py:232–250`) verifies AST structure on `run_all.py`, multi-kernel loop structure on `run_v6e.py` & `scan_5repos.py`, and explicit `v6e-mosaic-lower == "FAILED"` on out-of-range `name="m07_test#5"`.

---

#### `BUG-M08` [RESOLVED & VERIFIED] Hierarchical Package Attribute Linking in `loader.stub_module` & Clean `sys.modules` Rollback in `loader.load_file`
* **Modified Files, Functions, & Current Lines**:
  - `frontend/tpuverify/loader.py`: `stub_module` (`13–29`), `load_file` (`32–47`)
  - `validate/aot_compile_v7x.py` (`51–69`), `validate/tpu_validate.py` (`38–54`), `validate/repro_bugs_isolated.py` (`26–42`), `validate/repro_bug2_bug4_sharp.py` (`14–27`)
* **Resolving & Auditing Agents**: Resolved by Child 1 (`123c07af-d826-45b3-aa1d-c93f67ec8431`), Child 2 (`0a30023d-1903-4917-a40c-b4c9c0aa3ca0`), and Child 4 (`e135f722-d448-4d12-b717-4d8ed6895caf`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  - `stub_module("a.b.c", **attrs)` (`loader.py:13–29`) now sets `mod.__path__ = []` on all intermediate package modules (`"a"`, `"a.b"`) and links every child module onto its parent via `setattr(parent_mod, part, child_mod)`, so both `import a.b.c; a.b.c.x` and `from a.b import c` succeed in Python 3.12 without `AttributeError`.
  - `load_file` (`loader.py:32–47`) validates `if spec is None or spec.loader is None: raise ImportError(...)` and wraps `spec.loader.exec_module(m)` in `try ... except BaseException:` restoring the prior `sys.modules` state (`sys.modules.pop(name, None)`) on any failure.
* **Verification Evidence**:
  - `test_bug_m08_loader_package_hierarchy_and_error_cleanup` (`tests/test_pallaslean_v6e.py:1814–1832` & `tests/test_bugs_ac_core.py:65–91`) confirms `import pltest_m08_pkg.sub.leaf; pltest_m08_pkg.sub.leaf.x == 42`, `hasattr(pltest_m08_pkg, "__path__")`, and zero leaked `sys.modules` entry when `load_file` raises `RuntimeError`.

---

#### `BUG-M09` [RESOLVED & VERIFIED] Validation, Reproducer, Docker, Probe, & GitHub Actions CI Fixes
* **Modified Files, Functions, & Current Lines**:
  - `validate/tpu_validate.py`: `gs = [128, 128, 0, 0]` (`315–325`) & `tuned_block_sizes.py` loading (`75–85`)
  - `validate/repro_bugs_isolated.py`: `gs = [128, 128, 0, 0]` (`135–150`), `tuned_block_sizes.py` (`55–65`), `--src` / `--out` CLI flags (`216–246`)
  - `validate/repro_bug2_bug4_sharp.py`: `--src` / `--out` CLI flags & hierarchical `stub` (`14–86`)
  - `validate/run_local_libtpu_docker.sh` (`29–33`) & `validate/aot_compile_v7x.py` (`95–102`): bundle/load `tuned_block_sizes.py`
  - `probe/prims.py` (`1–78`) & `probe/jaxpr_probe.py` (`1–73`): `_unwrap_jaxpr` handling `jc.ClosedJaxpr` vs `jc.Jaxpr` + `stub_module("torch", ...)` / `sglang_tpu` stubs
  - `.github/workflows/lean_action_ci.yml` (`1–48`): `actions/checkout@v4` + `python-tests` job running `pytest -v`
* **Resolving & Auditing Agents**: Resolved by Child 2 (`0a30023d-1903-4917-a40c-b4c9c0aa3ca0`) & Child 4 (`e135f722-d448-4d12-b717-4d8ed6895caf`); independently audited by Child 5 (`915ce2e8-b530-4643-b6ee-4191e5dd99d1`).
* **Root-Cause Elimination & Implementation**:
  1. Changed Bug 5 (`quant_midrun_reset`) group sizes in `validate/tpu_validate.py` and `validate/repro_bugs_isolated.py` from `[64, 64, 64, 64]` (where 2 groups shared each 128-row tile, yielding `133.0` instead of `10.0`) to `[128, 128, 0, 0]` (1 full tile per active group, where `(jb=1, kb=0)` wipes `b0 = 256.0` and leaves `existing_out + b1 = 10.0`, matching `validate/tpu_validate_v6e.py` and real `v6e-1`/`v6e-8` silicon `got_mean = 10.0, b0_wiped_bug_reproduced = True`).
  2. Added `argparse` `--src` and `--out` CLI flags to `repro_bugs_isolated.py` and `repro_bug2_bug4_sharp.py`; added `tuned_block_sizes.py` to `run_local_libtpu_docker.sh`, `aot_compile_v7x.py`, `tpu_validate.py`, and `repro_bugs_isolated.py`.
  3. Fixed `probe/prims.py` (`elif isinstance(v, jc.ClosedJaxpr): walk(v.jaxpr, ...)`) and `probe/jaxpr_probe.py` (`_unwrap_jaxpr`) plus `stub_module("torch", ...)` stubs so both probe scripts parse and execute without `AttributeError` or `ModuleNotFoundError`.
  4. Replaced non-existent `actions/checkout@v7` with `actions/checkout@v4` in `.github/workflows/lean_action_ci.yml` and added a parallel `python-tests` CI job running `pytest -v`.
* **Verification Evidence**:
  - `test_bug_m09_validate_repro_docker_probe_and_ci_fixes` (`tests/test_pallaslean_v6e.py:1835–1854` & `tests/test_bugs_suite_drivers.py:257–288`) executes `--help` on both reproducer scripts, AST-parses `probe/*.py`, verifies `tuned_block_sizes.py` across all 4 scripts, and validates `.github/workflows/lean_action_ci.yml`.

---

## 4. End-to-End Formal, Real-Silicon, & LLO Verification Matrices + Reproducible Commands

### 4.1 Lean 4 Kernel Build, 212-Declaration `#print axioms` Audit, & 6/6 Forged `eps_frac = Fr(0)` Non-Vacuity Matrix

* **Forbidden Token Scan**: `grep -rnE '\b(sorry|admit|axiom)\b' PallasLean/ PallasLean.lean` $\implies$ **`0` matches (`ZERO_MATCHES`)**.
* **Full Kernel Build**: `lake build` (`leanprover/lean4:v4.37.0-rc1`) $\implies$ **Exit code `0`** (`18,311` build jobs succeeded).
* **Exhaustive `#print axioms` Audit (`212 / 212` Declarations)**:

| Lean 4 Module | Lines | Audited Declarations | Axiom Set Observed Under `#print axioms` | `sorryAx` / Custom Axioms | Verdict |
|---|---:|---:|---|---:|---|
| `PallasLean/Spec.lean` | 219 | 5 theorems | `⊆ {propext, Classical.choice, Quot.sound}` | `0` | **CLEAN** |
| `PallasLean/Recurrence.lean` | 64 | 4 theorems | `⊆ {propext, Classical.choice, Quot.sound}` | `0` | **CLEAN** |
| `PallasLean/CausalSkip.lean` | 135 | 6 theorems | `⊆ {propext, Classical.choice, Quot.sound}` | `0` | **CLEAN** |
| `PallasLean/Pipeline.lean` | 306 | 11 theorems | `⊆ {propext, Classical.choice, Quot.sound}` | `0` | **CLEAN** |
| `PallasLean/GroupedMM.lean` | 88 | 5 theorems | `⊆ {propext, Classical.choice, Quot.sound}` | `0` | **CLEAN** |
| `PallasLean/RoPERMSNorm.lean` | 129 | 8 theorems | `⊆ {propext, Classical.choice, Quot.sound}` | `0` | **CLEAN** |
| `PallasLean/OnlineSoftmax.lean` | 491 | 25 theorems | `⊆ {propext, Classical.choice, Quot.sound}` | `0` | **CLEAN** |
| `PallasLean/Rounding.lean` | 2,490 | 69 theorems | `⊆ {propext, Classical.choice, Quot.sound}` | `0` | **CLEAN** |
| `PallasLean/Certificates.lean` | 656 | 79 (`theorem` + `def`) | `⊆ {propext, Classical.choice, Quot.sound}` | `0` | **CLEAN** |
| **Total (`PallasLean`)** | **4,578** | **212 declarations** | **`{'Classical.choice', 'Quot.sound', 'propext'}`** | **`0`** | **212 / 212 CLEAN** |

* **Non-Vacuity Forged Zero-Bound (`eps_frac = Fr(0)`) Rejection Matrix (`6 / 6` Rejected by `lake env lean`)**:

| Level D Kernel | Lean Closed-Form Formula in `round_cert_<kid>` | Valid `eps_cert` (`lake env lean` = `0`) | Forged `eps_frac = Fr(0)` (`lake env lean`) | Non-Vacuity Verdict |
|---|---|---|---|---|
| `v6e.flash_attn[single-step]` | `softmaxThenPvErrFormula 1024 128 ...` | `8462821 / 1000000000` (`PASS`) | `returncode != 0` (**REJECTED**) | **NON-VACUOUS** |
| `v6e.flash_attn[causal,multi-block]` | `onlineNormalizedErrFormula 128 4 128 ...` | `451239 / 100000000` (`PASS`) | `returncode != 0` (**REJECTED**) | **NON-VACUOUS** |
| `v6e.ragged_mqa[requires_len>=256]` | `onlineNormalizedErrFormula 128 16 256 ...` | `27093 / 31250000` (`PASS`) | `returncode != 0` (**REJECTED**) | **NON-VACUOUS** |
| `v6e.qk_norm_rope` | `qkNormRopeErrFormula 128 ...` | `7843447 / 250000000` (`PASS`) | `returncode != 0` (**REJECTED**) | **NON-VACUOUS** |
| `v6e.gmm[with_existing_out]` | `gmmErrFormula 128 2 ...` | `122071 / 1000000000` (`PASS`) | `returncode != 0` (**REJECTED**) | **NON-VACUOUS** |
| `v6e.exp2_online_softmax` | `onlineExp2NormalizedErrFormula 512 128 4 128 ...` | `8354631 / 1000000000` (`PASS`) | `returncode != 0` (**REJECTED**) | **NON-VACUOUS** |

---

### 4.2 Real Cloud TPU `v6e-1` & `v6e-8` Silicon Calibration, Exact `Fraction` Bound Matrix, 8-Chip ICI Determinism, & 5/5 Negative Hardware Bug Reproducers

* **Hardware Micro-Benchmark Calibrations (`validate/results_v6e1.json` & `validate/results_v6e8.json`, `TPU v6 lite`)**:
  - `exp_calibration`: `ue_max_rel = 3.854296e-06` (`64.66 ULPs`), `etae_max_abs_below_normal = 1.175455e-38`, `ftz = True`, `exp0_exact = True` $\implies$ **2× Safety Model `ue = 7.708592e-06`**.
  - `exp2_calibration`: `ue2_max_rel = 1.108467e-07` (`1.86 ULPs`), `etae2_max_abs_below_normal = 1.175277e-38`, `ftz = True`, `exp2_0_exact = True` $\implies$ **2× Safety Model `ue2 = 2.216935e-07`**.
  - `div_calibration` (2-operand `x / d` across `2^[-30, 30]`): `recip_max_rel = 1.158394e-07` (`1.94 ULPs`), `div_max_rel = 1.526250e-07` (`2.56 ULPs`) $\implies$ **2× Safety Model `u_div = 3.052501e-07`**.
  - `rsqrt_calibration`: `rsqrt_max_rel = 7.891896e-08` (`1.32 ULPs`) $\implies$ **2× Safety Model `rsqrt_u = 1.578379e-07`**.
  - `ftz_calibration`: `subnormal_flushed_to_zero = True`, `output_absmax = 0.0`, `within_eta = True`.
  - `mxu_256x256_calibration`: `max_abs_err = 3.397465e-06 <= stree_err_bound = 3.891021e-03` (`within_stree_bound = True`).

* **Exact Rational (`fractions.Fraction`) Silicon Error vs Certified Lean 4 Bound Matrix**:

| Kernel | Real TPU Silicon Max Error (`v6e-1` / `v6e-8`) | Exact `roundoff.py` `eps_exact` | Lean `round_cert_*` `eps_cert` | Lean `mask_cert` | `spec_tol` | `silicon / eps_exact` | Exact `Fraction` Inequality Check |
|---|---:|---:|---:|---:|---:|---:|---|
| `v6e.flash_attn[single-step]` | `3.930367e-03` | `8.462821e-03` | `8462821 / 1000000000` | `0` | `1 / 100` | `46.4428%` | `err <= eps_exact <= eps_cert <= tol` (**PASS**) |
| `v6e.flash_attn[causal,multi-block]` | `1.942718e-03` (`adv_row511`: `1.9190e-03`) | `4.512389e-03` | `451239 / 100000000` | `1 / 1000000000` | `1 / 100` | `43.0530%` | `err <= eps_exact <= eps_cert`, `eps+mask <= tol` (**PASS**) |
| `v6e.ragged_mqa[requires_len>=256]` | `3.527580e-08` (`adv_511_509`: `1.1550e-08`) | `8.669757e-04` | `27093 / 31250000` | `1 / 1000000000` | `1 / 1000` | `0.0041%` | `err <= eps_exact <= eps_cert`, `eps+mask <= tol` (**PASS**) |
| `v6e.qk_norm_rope` | `1.108755e-02` (`min_rms`: `0.5045 >= 0.5`) | `3.137379e-02` | `7843447 / 250000000` | `0` | `1 / 25` | `35.3402%` | `err <= eps_exact <= eps_cert <= tol` (**PASS**) |
| `v6e.gmm[with_existing_out]` | `1.653098e-07` (`gs=[64,0,0,0]` err: `0.0`, `NaN`: `False`) | `1.220708e-04` | `122071 / 1000000000` | `0` | `1 / 5000` | `0.1354%` | `err <= eps_exact <= eps_cert <= tol` (**PASS**) |
| `v6e.exp2_online_softmax` | `2.688686e-03` | `8.354630e-03` | `8354631 / 1000000000` | `1 / 1000000000` | `1 / 50` | `32.1820%` | `err <= eps_exact <= eps_cert`, `eps+mask <= tol` (**PASS**) |
| `v6e.exp2_online_softmax` (`lse2`) | `1.453928e-06` | `3.814964e-04` | — (`lse_eps_abs`) | `0` | — | `0.3811%` | `lse2_err <= lse_eps_abs` (**PASS**) |
| `v6e.kv_page_write` (duplicates) | `0.0` (`{5: 3.0, 7: 5.0, 9: 4.0, 0: 0.0}`) | Exact scatter | `cert_v6e_kv_page_write_scatter_list` | `0` | Exact | `0.0000%` | `matches == True` (**PASS**) |
| `v6e.update_kv_cache_dma` | `0.0` | Exact DMA scatter | `cert_v6e_update_kv_cache_dma_scatter_list` | `0` | Exact | `0.0000%` | `exact_match == True` (**PASS**) |
| **8-Chip `v6e-8` ICI (`pmap` + `psum`)** | `cross_chip_diff = 0.0`, `ici_psum_err = 0.0` | Bit-exact across 8 chips | — | `0` | Exact | `0.0000%` | `deterministic_across_chips == True`, `ici_psum_exact == True` (**PASS**) |

* **5 / 5 Negative Hardware Bug Reproducers Verified on Real Cloud TPU `v6e-1` & `v6e-8` Silicon**:
  1. `bug_flash_odd_block_q` (`block_q=129, block_k=128`, caught by `C:skip-sound = FAILED`): `row128_err_vs_spec = 1.938667`, `row128_err_vs_dropped_col128 = 0.0`, `bug_reproduced = True`.
  2. `bug_gmm_no_existing_out` (caught by `init-at-start[out] = FAILED`): `tile1_unmasked_tail_max = 2.00390625 != 0.0` (uninitialized VMEM leak), `bug_reproduced = True`.
  3. `bug_gmm_quant_midrun_reset` (`gs=[128, 128, 0, 0]`, caught by `no-midrun-reset[scratch0] = FAILED`): `expected = 266.0`, `got_mean = 10.0` (prior quantization subblock `b0 = 256.0` wiped on `jb = 1`), `b0_wiped_bug_reproduced = True`.
  4. `bug_flash_ab_oob` (caught by `in-bounds[ab] = FAILED`): `ran = False`, `JaxRuntimeError: INTERNAL: E0200: RuntimeUnexpectedCoreHalt` on real TPU silicon.
  5. `bug_ragged_negative_block` (`len=0 -> start_k - 1 = -1`, caught by `in-bounds[k/v] = FAILED`): `ran = False`, `hardware_bounds_check_halt = True` (`TensorCoreSequencer ... BoundsCheck 0 [deref of %s294] for dma.hbm_to_vmem`).

---

### 4.3 Real `v6e-1` `libtpu 0.0.42.1` Final LLO Bundle & Buffer-Donation Matrix (`validate/aot_v6e_out/aot_v6e_results.json`)

| Workload | `ok` | Scoped VMEM (KiB) | `donate_argnums` | `alias_size_in_bytes` | Primary Final LLO Bundle Stem | VLIW Bundles | `mxu_ops` (`mxu0`, `mxu1`, Dual%) | `vpop` | `eup` | `valu` | DMA (`start` / `wait` / `bc`) | Spills / Fills |
|---|---|---:|---|---:|---|---:|---|---:|---:|---:|---|---:|
| `v6e.kv_page_write` | `True` | `65,536` | `[2]` | `134,217,728` | `v6e_kv_page_write.1-71-final_bundles.txt` | `100` | `0` (`0`, `0`, `0.0%`) | `0` | `0` | `0` | `3` / `7` / `4` | `0` / `0` |
| `v6e.kv_page_write[unused_input_warn]` | `True` | `65,536` | `[2]` | `134,217,728` | `v6e_kv_page_write_warn.1-71-final_bundles.txt` | `151` | `0` (`0`, `0`, `0.0%`) | `0` | `0` | `0` | **`4`** / `10` / `6` | `0` / `0` |
| `v6e.qk_norm_rope` | `True` | `65,536` | `[]` | `0` | `v6e_qk_norm_rope.1-72-final_bundles.txt` | `1,156` | `0` (`0`, `0`, `0.0%`) | `392` | `96` | `1,259` | `6` / `14` / `10` | `254` / `303` |
| `v6e.flash_attn[single-step]` | `True` | `65,536` | `[]` | `0` | `v6e_flash_attn_single_step.1-72-final_bundles.txt` | `748` | `296` (`32`, `32`, `19.65%`) | `432` | `144` | `1,064` | `4` / `9` / `5` | `217` / `230` |
| `v6e.flash_attn[causal,multi-block]` | `True` | `65,536` | `[]` | `0` | `v6e_flash_attn_bq128.1-72-final_bundles.txt` | `654` | `213` (`20`, `32`, `6.42%`) | `192` | `48` | `556` | `4` / `9` / `5` | `84` / `84` |
| `v6e.flash_attn[causal,odd_block_q=129]` | `True` | `65,536` | `[]` | `0` | `v6e_flash_attn_bq129.1-72-final_bundles.txt` | `767` | `454` (`47`, `64`, `18.51%`) | `325` | `51` | `585` | `4` / `5` / `4` | `85` / `85` |
| `v6e.ragged_mqa[requires_len>=256]` | `True` | `65,536` | `[]` | `0` | `v6e_ragged_mqa.1-72-final_bundles.txt` | `648` | `48` (`6`, `6`, `0.0%`) | `31` | `5` | `457` | `7` / `14` / `11` | `40` / `42` |
| `v6e.gmm[with_existing_out]` | `True` | `65,536` | `[3]` | `262,144` | `v6e_gmm_with_existing_out.1-72-final_bundles.txt` | `341` | `20` (`2`, `2`, `2.93%`) | `16` | `0` | `101` | `5` / `7` / `7` | `0` / `0` |
| `v6e.gmm[no_existing_out]` | `True` | `65,536` | `[]` | `0` | `v6e_gmm_no_existing_out.1-72-final_bundles.txt` | `270` | `20` (`2`, `2`, `3.70%`) | `16` | `0` | `101` | `4` / `4` / `5` | `0` / `0` |
| `v6e.gmm[quant_midrun_reset]` | `True` | `65,536` | `[4]` | `262,144` | `v6e_gmm_quant_midrun_reset.1-72-final_bundles.txt` | `389` | `20` (`2`, `2`, `2.57%`) | `16` | `0` | `133` | `6` / `10` / `9` | `0` / `0` |
| `v6e.update_kv_cache_dma` | `True` | `65,536` | `[2]` | `2,097,152` | `v6e_update_kv_cache_dma.1-71-final_bundles.txt` | `47` | `0` (`0`, `0`, `0.0%`) | `0` | `0` | `0` | `3` / `5` / `4` | `0` / `0` |
| `v6e.exp2_online_softmax` | `True` | `65,536` | `[]` | `0` | `v6e_exp2_online_softmax.1-72-final_bundles.txt` | `485` | `49` (`4`, `4`, `0.0%`) | `128` | `64` | `343` | `4` / `9` / `5` | `0` / `0` |
| `v6e.vmem_overflow_guard@64MiB` | **`False`** | `65,536` | `[]` | — | *Rejected at compile time (`E1001: CompileTimeScopedVmemOom`)* | — | — | — | — | — | — | — |
| `v6e.vmem_overflow_guard@96MiB` | `True` | `98,304` | `[]` | `0` | `v6e_vmem_overflow_guard.1-71-final_bundles.txt` | `7,291` | `0` (`0`, `0`, `0.0%`) | `0` | `0` | `4,097` | `2` / `6` / `3` | `0` / `0` |

---

### 4.4 Complete Changed & Created File Inventory & Reproducible Verification Commands

* **Modified Tracked Files (`45` files, `+13,963 / -2,980` lines vs `98f485d`)**:
  - **Lean 4 Formal Library (`9` files)**: `PallasLean/{Spec,CausalSkip,Pipeline,OnlineSoftmax,RoPERMSNorm,GroupedMM,Rounding,Certificates}.lean` (`Rounding.lean` +2,266 lines; `Certificates.lean` regenerated 656 lines).
  - **Python Verifier Frontend (`12` files)**: `frontend/tpuverify/{arch,cert_gen,extract,interp,level_c,llo_verify,loader,mosaic,obligations,roundoff,symdom,z3dom}.py`.
  - **Suite, Drivers, & Generated Report (`7` files)**: `examples/{portable_v6e_suite,run_v6e,run_all,kernels,level_c_specs,scan_5repos,results_v6e.json}`, `REPORT_v6e.md` (`{"PROVED": 274, "N/A": 15, "WARN": 1, "FAILED": 8}`).
  - **Hardware Validation, AOT LLO, Probe, Docs, & CI (`16` files)**: `validate/{tpu_validate_v6e,tpu_validate,aot_compile_v6e,aot_compile_v7x,repro_bugs_isolated,repro_bug2_bug4_sharp,run_local_libtpu_docker.sh,results_v6e.json,results_v6e1.json,results_v6e8.json,aot_v6e_out/aot_v6e_results.json}`, `probe/{prims,jaxpr_probe}.py`, `.github/workflows/lean_action_ci.yml`, `README.md`, `README_zh.md`.
  - **Consolidated Pytest Suite (`1` tracked + `4` modular test files)**:
    - `tests/test_pallaslean_v6e.py` (1,870 lines, `65` tests including explicit `test_bug_<id>_*` regression tests for all 45 bug IDs + `test_all_45_bug_ids_have_explicit_regression_tests`)
    - `tests/test_bugs_ac_core.py` (1,125 lines, deep Level A/C & loader unit tests)
    - `tests/test_bugs_lean_roundoff.py` (639 lines, Level D + Lean 4 + 6/6 `eps_frac=0` non-vacuity tests)
    - `tests/test_bugs_mosaic_llo.py` (607 lines, Mosaic MLIR, LLO parser, & AOT bundle audit tests)
    - `tests/test_bugs_suite_drivers.py` (301 lines, suite, driver, repro CLI, probe, & CI tests)
  - **Archived Audit & Resolution Reports (`2` files)**:
    - `2026-12-19/BUG_AUDIT_REPORT.md`
    - `2026-12-19/BUG_RESOLUTION_REPORT.md`

* **Copy-Pasteable Verification Commands (RAM-Safe on `7.8 GiB` / `0 B` Swap Host)**:
  ```bash
  # 1. Confirm zero sorry / admit / custom axiom in PallasLean/
  grep -rnE '\b(sorry|admit|axiom)\b' PallasLean/ PallasLean.lean

  # 2. Full Lean 4 build (18,311 jobs, must exit 0)
  flock -w 900 /tmp/pallaslean_heavy.lock env JAX_PLATFORMS=cpu PATH="$HOME/.elan/bin:$PATH" lake build

  # 3. Run consolidated 45-bug regression suite (64 passed, 1 skipped)
  flock -w 900 /tmp/pallaslean_heavy.lock env JAX_PLATFORMS=cpu PATH="$HOME/.elan/bin:$PATH" \
    /root/.cache/uv/environments-v2/a18ede1e7dd8e4d9/49fe2feb64824f22/bin/pytest -v tests/test_pallaslean_v6e.py

  # 4. Run full repository pytest suite across all 5 test modules (115 passed, 1 skipped)
  flock -w 900 /tmp/pallaslean_heavy.lock env JAX_PLATFORMS=cpu PATH="$HOME/.elan/bin:$PATH" \
    /root/.cache/uv/environments-v2/a18ede1e7dd8e4d9/49fe2feb64824f22/bin/pytest -v

  # 5. Re-generate portable TPU v6e report & machine-check PallasLean/Certificates.lean
  flock -w 900 /tmp/pallaslean_heavy.lock env JAX_PLATFORMS=cpu PATH="$HOME/.elan/bin:$PATH" \
    /root/.cache/uv/environments-v2/a18ede1e7dd8e4d9/49fe2feb64824f22/bin/python examples/run_v6e.py

  # 6. Confirm zero active Cloud TPU nodes and $0.00/hr burn
  tpu-manager status --json
  ```
