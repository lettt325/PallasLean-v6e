"""Comprehensive pytest suite for PallasLean-v6e (portable TPU v6e formal verifier).

Covers:
  1. Architecture registry (`tpuverify.arch`: v6e vs v7x, aliases, validation)
  2. TPU v6e vs v7x Mosaic MLIR lowering, VMEM/SMEM capacity, and zero-accumulator checks
  3. Level A positive & negative bug obligations across the portable TPU v6e suite
  4. Level C algebraic proofs (RMSNorm+RoPE, FlashAttention step/scores/skip, odd_block_q=129 bug, GMM)
  5. Level D exact rational round-off bounds (`exp2_rel`, `online_exp2_normalized`, `DivModel`, calibration loader)
  6. Lean 4 certificate generation (`fitsV6eScopedMemory`, `fitsV6eMemory`, `fitsV7xMemory`, `tol_cert_*`)
  7. Final LLO bundle + utilization parser unit tests (`parse_final_bundles`, `collect_llo_summaries`)
  8. Offline `libtpu` v6e AOT compilation test (automatically skipped if `libtpu` is not installed)
"""
from __future__ import annotations

from fractions import Fraction as Fr
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest
import z3

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
EXAMPLES = ROOT / "examples"
VALIDATE = ROOT / "validate"

for _p in (str(FRONTEND), str(EXAMPLES)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import portable_v6e_suite as PS  # noqa: E402
from tpuverify.arch import DEFAULT_TARGET, TPU_V6E, TPU_V7X, get_arch  # noqa: E402
from tpuverify.cert_gen import generate_certificates_lean  # noqa: E402
from tpuverify.extract import extract  # noqa: E402
from tpuverify.level_c import (  # noqa: E402
    check_gmm_step,
    check_qk_norm_rope,
    check_scores,
    check_skip,
    check_step,
)
from tpuverify.llo_verify import collect_llo_summaries, parse_final_bundles  # noqa: E402
from tpuverify.mosaic import (  # noqa: E402
    analyze_mosaic,
    export,
    tpu_v6e_context,
    tpu_v7x_context,
)
from tpuverify.obligations import check_kernel  # noqa: E402
from tpuverify.roundoff import (  # noqa: E402
    AttnShape,
    DivModel,
    Exp2Model,
    ExpModel,
    dtype_chain,
    exp2_rel,
    gmm_roundoff,
    load_v6e_calibration,
    online_exp2_normalized,
    online_normalized,
    qk_norm_rope_roundoff,
    softmax_then_pv,
)


def _by_name(results):
    return {r.name: r for r in results}


# ============================================================================
# 1. Architecture registry
# ============================================================================

def test_arch_registry_v6e_and_v7x():
    assert DEFAULT_TARGET == "v6e"
    assert get_arch() == TPU_V6E
    assert TPU_V6E.generation == 6
    assert TPU_V6E.num_sublanes == 8
    assert TPU_V6E.num_lanes == 128
    assert TPU_V6E.mxu_column_size == 256
    assert TPU_V6E.num_mxus == 2
    assert TPU_V6E.num_accumulators == 0
    assert TPU_V6E.vmem_capacity_bytes == 128 * 1024 * 1024
    assert TPU_V6E.scoped_vmem_default_bytes == 64 * 1024 * 1024
    assert TPU_V6E.smem_capacity_bytes == 1 * 1024 * 1024
    assert TPU_V6E.lean_mem_pred == "fitsV6eMemory"
    assert TPU_V6E.lean_scoped_pred == "fitsV6eScopedMemory"

    assert TPU_V7X.generation == 7
    assert TPU_V7X.num_accumulators == 128
    assert TPU_V7X.vmem_capacity_bytes == 64 * 1024 * 1024
    assert TPU_V7X.lean_mem_pred == "fitsV7xMemory"

    for alias in ("v6e", "TPU v6e", "TPU v6 lite", "trillium", "v6e=1x1", "v6e-8", "v6e:2x4"):
        assert get_arch(alias) == TPU_V6E
    for alias in ("v7x", "TPU7x", "tpu7x:2x2x1", "tpu-v7x"):
        assert get_arch(alias) == TPU_V7X

    with pytest.raises(ValueError):
        get_arch("gpu-h100")


# ============================================================================
# 2. v6e vs v7x Mosaic lowering & VMEM budget
# ============================================================================

def test_mosaic_v6e_vs_v7x_contexts():
    from jax.experimental.pallas import tpu as pltpu

    with tpu_v6e_context() as info6:
        assert info6.generation == 6
        assert info6.num_accumulators == 0
        assert info6.vmem_capacity_bytes == 128 * 1024 * 1024
        assert pltpu.get_tpu_info().generation == 6

    with tpu_v7x_context() as info7:
        assert info7.generation == 7
        assert info7.num_accumulators == 128
        assert info7.vmem_capacity_bytes == 64 * 1024 * 1024
        assert pltpu.get_tpu_info().generation == 7


def test_mosaic_exp2_and_vmem_overflow_v6e_vs_v7x():
    spec_e2 = PS.spec_exp2_online_softmax()
    mdl_e2 = extract(spec_e2["fn"], *spec_e2["args"], name=spec_e2["label"], arg_names=spec_e2["names"], target="v6e")[0]
    kname, mlir = export(spec_e2["fn"], *spec_e2["args"], target="v6e")[0]
    ms = analyze_mosaic(kname, mlir, len(mdl_e2.blocks), len(mdl_e2.scratch_avals), target="v6e")
    assert ms.target == "v6e"
    assert ms.fits_vmem is True
    assert ms.fits_scoped_vmem is True
    assert ms.fits_smem is True
    assert ms.uses_accumulator is False
    assert ms.op_counts.get("math.exp2", 0) > 0

    # 80 MiB VMEM guard: fails 64 MiB scoped on v6e, fits 96 MiB on v6e, fails 64 MiB physical on v7x
    spec_ov = PS.spec_vmem_overflow_guard()
    mdl_ov = extract(spec_ov["fn"], *spec_ov["args"], name=spec_ov["label"], arg_names=spec_ov["names"], target="v6e")[0]
    kname_ov, mlir_ov = export(spec_ov["fn"], *spec_ov["args"], target="v6e")[0]

    ms_v6e_64 = analyze_mosaic(kname_ov, mlir_ov, len(mdl_ov.blocks), len(mdl_ov.scratch_avals), target="v6e")
    assert ms_v6e_64.vmem_bytes == 80 * 1024 * 1024
    assert ms_v6e_64.fits_vmem is True
    assert ms_v6e_64.fits_scoped_vmem is False

    ms_v6e_96 = analyze_mosaic(
        kname_ov, mlir_ov, len(mdl_ov.blocks), len(mdl_ov.scratch_avals),
        target="v6e", scoped_vmem_bytes=96 * 1024 * 1024,
    )
    assert ms_v6e_96.fits_vmem is True
    assert ms_v6e_96.fits_scoped_vmem is True

    ms_v7x = analyze_mosaic(kname_ov, mlir_ov, len(mdl_ov.blocks), len(mdl_ov.scratch_avals), target="v7x")
    assert ms_v7x.fits_vmem is False


# ============================================================================
# 3. Level A positive & negative obligations
# ============================================================================

@pytest.mark.parametrize(
    "label",
    [
        "v6e.kv_page_write",
        "v6e.qk_norm_rope",
        "v6e.flash_attn[single-step]",
        "v6e.flash_attn[causal,multi-block]",
        "v6e.ragged_mqa[requires_len>=256]",
        "v6e.gmm[with_existing_out]",
        "v6e.update_kv_cache_dma",
        "v6e.exp2_online_softmax",
    ],
)
def test_level_a_positive_kernels_proved(label):
    spec = PS.get_spec(label)
    mdl = extract(spec["fn"], *spec["args"], name=label, arg_names=spec["names"], target="v6e")[0]
    res = check_kernel(mdl, spec["requires"], fn_args=(spec["fn"], spec["args"]), target="v6e")
    bad = [r for r in res if r.status not in ("PROVED", "N/A")]
    assert bad == [], f"{label} had non-PROVED obligations: {bad}"
    by = _by_name(res)
    assert by["v6e-mosaic-lower"].status == "PROVED"
    assert by["v6e-vmem-budget"].status == "PROVED"
    assert by["v6e-no-accumulator"].status == "PROVED"
    assert by["termination"].status == "PROVED"
    if label == "v6e.update_kv_cache_dma":
        assert by["dma-bounds"].status == "PROVED"
        assert "dma_pairs=2" in by["termination"].detail


def test_level_a_kv_page_write_unused_input_warn():
    spec = PS.spec_kv_page_write(unused_input_warn=True)
    mdl = extract(spec["fn"], *spec["args"], name=spec["label"], arg_names=spec["names"], target="v6e")[0]
    res = check_kernel(mdl, spec["requires"], fn_args=(spec["fn"], spec["args"]), target="v6e")
    by = _by_name(res)
    assert by["unused-input[kv]"].status == "WARN"
    assert not any(r.status == "FAILED" for r in res)


def test_level_a_negative_bugs_caught():
    # 1) FlashAttention speculative ab_index_map OOB
    s_ab = PS.spec_flash_ab_oob()
    m_ab = extract(s_ab["fn"], *s_ab["args"], name=s_ab["label"], arg_names=s_ab["names"], target="v6e")[0]
    by_ab = _by_name(check_kernel(m_ab, s_ab["requires"], fn_args=(s_ab["fn"], s_ab["args"]), target="v6e"))
    assert by_ab["in-bounds[ab]"].status == "FAILED"
    assert by_ab["in-bounds[ab]"].cex["block_index"] == [0, 0, 2, 0]

    # 2) Ragged MQA weak requires len>=0 -> -1 block index
    s_rm = PS.spec_ragged_mqa(min_len=0)
    m_rm = extract(s_rm["fn"], *s_rm["args"], name=s_rm["label"], arg_names=s_rm["names"], target="v6e")[0]
    by_rm = _by_name(check_kernel(m_rm, s_rm["requires"], fn_args=(s_rm["fn"], s_rm["args"]), target="v6e"))
    assert by_rm["in-bounds[k]"].status == "FAILED"
    assert by_rm["in-bounds[v]"].status == "FAILED"
    assert by_rm["in-bounds[k]"].cex["block_index"][1] == -1

    # 3) GMM no_existing_out -> stale VMEM leak (init-at-start[out])
    s_g1 = PS.spec_gmm(with_existing_out=False)
    m_g1 = extract(s_g1["fn"], *s_g1["args"], name=s_g1["label"], arg_names=s_g1["names"], target="v6e")[0]
    by_g1 = _by_name(check_kernel(m_g1, s_g1["requires"], fn_args=(s_g1["fn"], s_g1["args"]), target="v6e"))
    assert by_g1["init-at-start[out]"].status == "FAILED"

    # 4) GMM quant_midrun_reset -> wipes b_i=0 (no-midrun-reset[out])
    s_g2 = PS.spec_gmm_quant_midrun_reset()
    m_g2 = extract(s_g2["fn"], *s_g2["args"], name=s_g2["label"], arg_names=s_g2["names"], target="v6e")[0]
    by_g2 = _by_name(check_kernel(m_g2, s_g2["requires"], fn_args=(s_g2["fn"], s_g2["args"]), target="v6e"))
    assert by_g2["no-midrun-reset[out]"].status == "FAILED"
    assert by_g2["no-midrun-reset[out]"].cex["grid"][2] == 1

    # 5) VMEM overflow guard: FAILED at 64 MiB scoped, PROVED at 96 MiB scoped
    s_vm = PS.spec_vmem_overflow_guard()
    m_vm = extract(s_vm["fn"], *s_vm["args"], name=s_vm["label"], arg_names=s_vm["names"], target="v6e")[0]
    by_vm64 = _by_name(check_kernel(m_vm, None, fn_args=(s_vm["fn"], s_vm["args"]), target="v6e"))
    assert by_vm64["v6e-vmem-budget"].status == "FAILED"
    by_vm96 = _by_name(
        check_kernel(m_vm, None, fn_args=(s_vm["fn"], s_vm["args"]), target="v6e", scoped_vmem_bytes=96 * 1024 * 1024)
    )
    assert by_vm96["v6e-vmem-budget"].status == "PROVED"


# ============================================================================
# 4. Level C algebraic proofs
# ============================================================================

def test_level_c_qk_norm_rope_and_gmm():
    s_qkr = PS.spec_qk_norm_rope()
    m_qkr = extract(s_qkr["fn"], *s_qkr["args"], name=s_qkr["label"], arg_names=s_qkr["names"], target="v6e")[0]
    r_qkr = check_qk_norm_rope(m_qkr, num_q=4, num_kv=2, hd=128, eps=1e-6)
    assert all(r.status == "PROVED" for r in r_qkr)

    s_gmm = PS.spec_gmm(with_existing_out=True)
    m_gmm = extract(s_gmm["fn"], *s_gmm["args"], name=s_gmm["label"], arg_names=s_gmm["names"], target="v6e")[0]
    r_gmm = check_gmm_step(m_gmm, tm=128, tk=128, tn=128)
    assert len(r_gmm) == 2
    assert all(r.status == "PROVED" for r in r_gmm)


def test_level_c_flash_causal_and_odd_block_q_bug():
    # Positive: causal multi-block (128, 128)
    s_mb = PS.spec_flash_causal_multiblock()
    m_mb = extract(s_mb["fn"], *s_mb["args"], name=s_mb["label"], arg_names=s_mb["names"], target="v6e")[0]
    r_step = check_step(m_mb, PS.flash_roles(128, 128, 128), (0, 1, 3, 1), None)
    r_init = check_step(m_mb, PS.flash_roles(128, 128, 128), (0, 1, 3, 0), None, init=True)
    r_sc, cuts, ctx, pt, pre = check_scores(m_mb, PS.flash_score_spec(128, 128), (128, 128), None, {"q": 1, "k": 1})
    r_sk = check_skip(
        m_mb, cuts, ctx, pt, pre,
        lambda _c, _p, gi, gj: z3.And(gj <= gi, gi < 512),
        lambda gp: (gp[2] * 128, gp[3] * 128),
        (128, 128),
    )
    assert all(r.status == "PROVED" for r in r_step + r_init + r_sc + [r_sk])

    # Negative bug: odd block_q=129 drops (row=128, col=128)
    s_129 = PS.spec_flash_odd_block_q()
    m_129 = extract(s_129["fn"], *s_129["args"], name=s_129["label"], arg_names=s_129["names"], target="v6e")[0]
    r_sc2, cuts2, ctx2, pt2, pre2 = check_scores(m_129, PS.flash_score_spec(129, 128), (129, 128), None, {"q": 1, "k": 1})
    r_sk2 = check_skip(
        m_129, cuts2, ctx2, pt2, pre2,
        lambda _c, _p, gi, gj: z3.And(gj <= gi, gi < 129),
        lambda gp: (gp[2] * 129, gp[3] * 128),
        (129, 128),
    )
    assert all(r.status == "PROVED" for r in r_sc2)
    assert r_sk2.status == "FAILED"
    assert r_sk2.cex["row"] == 128 and r_sk2.cex["col"] == 128


# ============================================================================
# 5. Level D rational round-off bounds & calibration loader
# ============================================================================

def test_level_d_rational_bounds_and_calibration(tmp_path):
    em = ExpModel(ue=Fr(1, 2**21), etae=Fr(2) ** -126)
    em2 = Exp2Model(ue2=Fr(1, 2**21), etae2=Fr(2) ** -126)
    dm = DivModel(u_div=Fr(1, 2**23), eta=Fr(2) ** -126)

    assert isinstance(exp2_rel(Fr(1, 1000), em2), Fr)
    assert exp2_rel(Fr(1, 1000), em2) > 0

    r_ss = softmax_then_pv(AttnShape(1024, 128, Fr(1), Fr(1), Fr(1), Fr(1, 8), "bfloat16", "bfloat16"), em)
    assert isinstance(r_ss["eps_abs"], Fr) and r_ss["eps_abs"] <= Fr(1, 100)

    r_mb = online_normalized(AttnShape(512, 128, Fr(1), Fr(1), Fr(1), Fr(1, 8), "float32", "bfloat16"), em, 4, 128)
    assert r_mb["eps_abs"] <= Fr(1, 100)

    r_e2 = online_exp2_normalized(
        AttnShape(512, 128, Fr(1), Fr(1), Fr(1), Fr(1, 8), "bfloat16", "bfloat16"),
        em2,
        n_blocks=4,
        block=128,
        div_model=dm,
    )
    assert isinstance(r_e2["eps_abs"], Fr) and r_e2["eps_abs"] <= Fr(1, 50)

    r_qkr = qk_norm_rope_roundoff(hd=128, x_abs=Fr(1), w_abs=Fr(1), min_rms=Fr(1), out_dtype="bfloat16")
    assert r_qkr["eps_abs"] <= Fr(1, 50)

    r_gmm = gmm_roundoff(k_dim=256, tiles_k=2, lhs_abs=Fr(1), rhs_abs=Fr(1, 16), out_dtype="float32")
    assert r_gmm["eps_abs"] <= Fr(1, 5000)

    # Synthetic calibration JSON -> load_v6e_calibration applies 2x safety factor
    cal_json = tmp_path / "cal_v6e.json"
    cal_json.write_text(json.dumps({
        "env": {"device_kind": "TPU v6 lite"},
        "exp_calibration": {"ok": True, "ue_max_rel": 1.2e-7, "etae_max_abs_below_normal": 1.1e-38},
        "exp2_calibration": {"ok": True, "ue2_max_rel": 1.0e-7, "etae2_max_abs_below_normal": 1.1e-38},
        "div_calibration": {"ok": True, "recip_max_rel": 1.0e-7, "div_max_rel": 1.5e-7},
        "rsqrt_calibration": {"ok": True, "rsqrt_max_rel": 2.0e-7},
    }))
    cal = load_v6e_calibration(cal_json)
    assert cal["exp_model"].ue >= Fr(24, 10**8)
    assert cal["exp2_model"].ue2 >= Fr(20, 10**8)
    assert cal["div_model"].u_div >= Fr(30, 10**8)
    assert cal["rsqrt_u"] >= Fr(40, 10**8)


# ============================================================================
# 6. Lean 4 certificate generator
# ============================================================================

def test_cert_gen_v6e_and_v7x():
    mosaic_summaries = [
        {"kernel": "v6e.exp2_online_softmax", "mosaic_name": "v6e_exp2_online_softmax", "vmem_bytes": 1_048_576, "smem_bytes": 0},
        {"kernel": "v6e.vmem_overflow_guard", "mosaic_name": "v6e_vmem_overflow_guard", "vmem_bytes": 80 * 1024 * 1024, "smem_bytes": 0},
    ]
    level_d = [
        {"kernel": "v6e.exp2_online_softmax", "eps_frac": Fr(85, 10000), "tol_frac": Fr(1, 50)},
    ]
    lean_v6e = generate_certificates_lean([], level_d, mosaic_summaries, target="v6e")
    assert "fitsV6eScopedMemory 67108864 1048576 0" in lean_v6e
    assert "fitsV6eMemory_of_scoped v6e_scoped_mem_cert_v6e_exp2_online_softmax" in lean_v6e
    # 80 MiB exceeds 64 MiB scoped, so only physical fitsV6eMemory is emitted (NOT scoped!)
    assert "v6e_scoped_mem_cert_v6e_vmem_overflow_guard" not in lean_v6e
    assert "theorem v6e_mem_cert_v6e_vmem_overflow_guard : fitsV6eMemory 83886080 0 := by decide" in lean_v6e
    assert "theorem tol_cert_v6e_exp2_online_softmax" in lean_v6e

    lean_v7x = generate_certificates_lean([], level_d, mosaic_summaries, target="v7x")
    assert "theorem v7x_mem_cert_v6e_exp2_online_softmax : fitsV7xMemory 1048576 0 := by decide" in lean_v7x
    # 80 MiB > 64 MiB v7x physical capacity -> no v7x cert emitted for overflow guard
    assert "v6e_vmem_overflow_guard" not in lean_v7x


# ============================================================================
# 7. LLO bundle & utilization parser unit tests
# ============================================================================

def test_llo_parser_bundles_and_utilization(tmp_path):
    bundles_file = tmp_path / "12345-test_kernel.1-71-final_bundles.txt"
    util_file = tmp_path / "12345-test_kernel.1-69-final_hlo-static-per-bundle-utilization.txt"

    bundles_file.write_text(
        "/* BoundsCheck 0 [deref of %hbm] */\n"
        "0x0 : { %v0 = vld [s0] ;; dma.hbm_to_vmem s1, s2 }\n"
        "0x1 LB: > { vmatmul.mxu0 %v0 ;; vmatmul.mxu1 %v1 ;; %v2 = vexp2.f32 %v0 }\n"
        "0x2 : { %v3 = vadd.f32 %v2, %v0 ;; dma.done.wait s3 }\n"
        "0x3 : { vst [s4], %v3 ;; shalt }\n",
        encoding="utf-8",
    )
    util_file.write_text(
        "MXU, EUP, XLU, VALU, VPOP, VLOAD, VLOAD:FILL, VSTORE, VSTORE:SPILL\n"
        "== UTILIZATION:\n"
        "0 0 0 0 0 1 0 0 0\n"
        "2 1 0 0 0 0 0 0 0\n"
        "0 0 0 1 0 0 0 0 0\n"
        "0 0 0 0 0 0 0 1 0\n",
        encoding="utf-8",
    )

    s = parse_final_bundles("test_kernel", bundles_file, utilization_path=util_file)
    assert s.llo_kind == "final_bundles"
    assert s.num_bundles == 4
    assert s.has_shalt is True
    assert s.dma_bounds_checks == 1
    assert s.mxu_ops == 2
    assert s.mxu0_ops == 1
    assert s.mxu1_ops == 1
    assert s.dual_mxu_pct == 25.0
    assert s.eup_ops == 1
    assert s.valu_ops == 1
    assert s.dma_starts == 1
    assert s.dma_waits == 1
    assert s.vload_ops == 1
    assert s.vstore_ops == 1
    assert s.vreg_fills == 0
    assert s.vreg_spills == 0

    seen: set[Path] = set()
    collected = collect_llo_summaries("test_kernel", tmp_path, seen=seen)
    assert len(collected) == 1
    assert collected[0].dual_mxu_pct == 25.0
    # Second call with same `seen` returns empty list (deduplication)
    assert collect_llo_summaries("test_kernel", tmp_path, seen=seen) == []


# ============================================================================
# 8. Offline libtpu v6e AOT compilation test (skips if libtpu not installed)
# ============================================================================

@pytest.mark.skipif(importlib.util.find_spec("libtpu") is None, reason="libtpu not installed")
def test_offline_aot_v6e_compile_and_vmem_guard(tmp_path):
    out_dir = tmp_path / "aot_out"
    cmd = [
        sys.executable,
        str(VALIDATE / "aot_compile_v6e.py"),
        "--out",
        str(out_dir),
        "--target",
        "v6e=1x1",
        "--kernels",
        "v6e.exp2_online_softmax,v6e.vmem_overflow_guard",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, f"aot_compile_v6e failed:\n{proc.stdout}\n{proc.stderr}"

    data = json.loads((out_dir / "aot_v6e_results.json").read_text(encoding="utf-8"))
    k_e2 = data["kernels"]["v6e.exp2_online_softmax"]
    assert k_e2["ok"] is True
    assert k_e2["mosaic_dump_count"] > 0
    assert len(k_e2["llo_bundles"]) >= 1
    prim = k_e2["primary_llo"]
    assert prim["num_bundles"] > 0
    assert prim["mxu_ops"] > 0
    assert prim["eup_ops"] > 0
    assert prim["has_shalt"] is True

    # Real libtpu confirms our static v6e-vmem-budget check: 80 MiB OOMs at 64 MiB, succeeds at 96 MiB!
    k_ov64 = data["kernels"]["v6e.vmem_overflow_guard@64MiB"]
    k_ov96 = data["kernels"]["v6e.vmem_overflow_guard@96MiB"]
    assert k_ov64["ok"] is False
    assert "VmemOom" in k_ov64["error"] or "RESOURCE_EXHAUSTED" in k_ov64["error"]
    assert k_ov96["ok"] is True
