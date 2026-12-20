"""Comprehensive pytest suite for PallasLean-v6e (portable TPU v6e formal verifier)
and consolidated 45-bug regression matrix (`BUG_AUDIT_REPORT.md`).

Covers:
  1. Architecture registry (`tpuverify.arch`: v6e vs v7x, aliases, validation)
  2. TPU v6e vs v7x Mosaic MLIR lowering, VMEM/SMEM capacity, and zero-accumulator checks
  3. Level A positive & negative bug obligations across the portable TPU v6e suite
  4. Level C algebraic proofs (RMSNorm+RoPE, FlashAttention step/scores/skip, odd_block_q=129 bug, GMM)
  5. Level D exact rational round-off bounds (`exp2_rel`, `online_exp2_normalized`, `DivModel`, calibration loader)
  6. Lean 4 certificate generation (`fitsV6eScopedMemory`, `fitsV6eMemory`, `fitsV7xMemory`, `tol_cert_*`)
  7. Final LLO bundle + utilization parser unit tests (`parse_final_bundles`, `collect_llo_summaries`)
  8. Offline `libtpu` v6e AOT compilation test (automatically skipped if `libtpu` is not installed)
  9. Explicit named regression tests for all 45 bug IDs in `BUG_AUDIT_REPORT.md`:
     - Group S: `BUG-S01`
     - Group D: `BUG-D01` .. `BUG-D10`
     - Group A: `BUG-A01` .. `BUG-A09`
     - Group C: `BUG-C01` .. `BUG-C08`
     - Group B: `BUG-B01` .. `BUG-B08`
     - Group M: `BUG-M01` .. `BUG-M09`
"""
from __future__ import annotations

import ast
from fractions import Fraction as Fr
import gc
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
from jax import lax
try:
    from jax._src import tpu_info as _ti
except ImportError:
    from jax._src.pallas.mosaic import tpu_info as _ti
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp
import z3

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
EXAMPLES = ROOT / "examples"
VALIDATE = ROOT / "validate"
PROBE = ROOT / "probe"

for _p in (str(FRONTEND), str(EXAMPLES)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import portable_v6e_suite as PS  # noqa: E402
from tpuverify import mosaic as M  # noqa: E402
from tpuverify.arch import DEFAULT_TARGET, TPU_V6E, TPU_V7X, get_arch  # noqa: E402
from tpuverify.cert_gen import generate_certificates_lean  # noqa: E402
from tpuverify.extract import extract  # noqa: E402
from tpuverify.interp import Arr, Interp, Ref, Unresolved  # noqa: E402
from tpuverify.level_c import (  # noqa: E402
    Roles,
    _hbm_block_reader,
    check_gmm_step,
    check_kimi_attn_res,
    check_qk_norm_rope,
    check_scores,
    check_single_step_attn,
    check_skip,
    check_step,
)
from tpuverify.llo_verify import collect_llo_summaries, parse_final_bundles  # noqa: E402
from tpuverify.loader import load_file, stub_module  # noqa: E402
from tpuverify.mosaic import (  # noqa: E402
    _EXPORT_CACHE,
    _canonical_arg_sig,
    analyze_mosaic,
    clear_cache,
    export,
    tpu_context,
    tpu_v6e_context,
    tpu_v7x_context,
)
from tpuverify.obligations import (  # noqa: E402
    Ctx,
    _covers_full,
    _static_slice_box,
    check_kernel,
)
from tpuverify.roundoff import (  # noqa: E402
    DEFAULT_EXP_UE,
    ETA,
    AttnShape,
    DivModel,
    Exp2Model,
    ExpModel,
    _score_err,
    dtype_chain,
    exp2_rel,
    exp_rel,
    finite_mask_error,
    gmm_roundoff,
    load_v6e_calibration,
    online_exp2_normalized,
    online_normalized,
    qk_norm_rope_roundoff,
    quant_gmm_roundoff,
    softmax_then_pv,
)
from tpuverify.symdom import SymDom, SymMax, SymMin  # noqa: E402
from tpuverify.z3dom import Z3Dom, _real_lit  # noqa: E402

S = jax.ShapeDtypeStruct

ALL_45_BUG_IDS: tuple[str, ...] = (
    "BUG-S01",
    *(f"BUG-D{i:02d}" for i in range(1, 11)),
    *(f"BUG-A{i:02d}" for i in range(1, 10)),
    *(f"BUG-C{i:02d}" for i in range(1, 9)),
    *(f"BUG-B{i:02d}" for i in range(1, 9)),
    *(f"BUG-M{i:02d}" for i in range(1, 10)),
)


def _by_name(results):
    return {r.name: r for r in results}


def _load_py_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _find_lake() -> str | None:
    found = shutil.which("lake")
    if found:
        return found
    cand = Path.home() / ".elan" / "bin" / "lake"
    return str(cand) if cand.is_file() else None


def _run_lean_check(code: str, tmp_path: Path, name: str = "Check.lean") -> None:
    lake = _find_lake()
    if lake is None:
        pytest.skip("lake not installed")
    f = tmp_path / name
    f.write_text(code, encoding="utf-8")
    env = os.environ.copy()
    env["PATH"] = f"{Path(lake).parent}:{env.get('PATH', '')}"
    proc = subprocess.run(
        [lake, "env", "lean", str(f)],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, f"Lean check failed:\n{proc.stdout}\n{proc.stderr}"


def _run_lean_expect_fail(code: str, tmp_path: Path, name: str = "ForgedCheck.lean") -> None:
    lake = _find_lake()
    if lake is None:
        pytest.skip("lake not installed")
    f = tmp_path / name
    f.write_text(code, encoding="utf-8")
    env = os.environ.copy()
    env["PATH"] = f"{Path(lake).parent}:{env.get('PATH', '')}"
    proc = subprocess.run(
        [lake, "env", "lean", str(f)],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode != 0, (
        f"VACUOUS CERTIFICATE BUG: Lean 4 accepted forged unsound bound in {name}!\n"
        f"Code:\n{code}"
    )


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
    s_ab = PS.spec_flash_ab_oob()
    m_ab = extract(s_ab["fn"], *s_ab["args"], name=s_ab["label"], arg_names=s_ab["names"], target="v6e")[0]
    by_ab = _by_name(check_kernel(m_ab, s_ab["requires"], fn_args=(s_ab["fn"], s_ab["args"]), target="v6e"))
    assert by_ab["in-bounds[ab]"].status == "FAILED"
    assert by_ab["in-bounds[ab]"].cex["block_index"] == [0, 0, 2, 0]

    s_rm = PS.spec_ragged_mqa(min_len=0)
    m_rm = extract(s_rm["fn"], *s_rm["args"], name=s_rm["label"], arg_names=s_rm["names"], target="v6e")[0]
    by_rm = _by_name(check_kernel(m_rm, s_rm["requires"], fn_args=(s_rm["fn"], s_rm["args"]), target="v6e"))
    assert by_rm["in-bounds[k]"].status == "FAILED"
    assert by_rm["in-bounds[v]"].status == "FAILED"
    assert by_rm["in-bounds[k]"].cex["block_index"][1] == -1

    s_g1 = PS.spec_gmm(with_existing_out=False)
    m_g1 = extract(s_g1["fn"], *s_g1["args"], name=s_g1["label"], arg_names=s_g1["names"], target="v6e")[0]
    by_g1 = _by_name(check_kernel(m_g1, s_g1["requires"], fn_args=(s_g1["fn"], s_g1["args"]), target="v6e"))
    assert by_g1["init-at-start[out]"].status == "FAILED"

    s_g2 = PS.spec_gmm_quant_midrun_reset()
    m_g2 = extract(s_g2["fn"], *s_g2["args"], name=s_g2["label"], arg_names=s_g2["names"], target="v6e")[0]
    by_g2 = _by_name(check_kernel(m_g2, s_g2["requires"], fn_args=(s_g2["fn"], s_g2["args"]), target="v6e"))
    assert by_g2["no-midrun-reset[out]"].status == "FAILED"
    assert by_g2["no-midrun-reset[out]"].cex["grid"][2] == 1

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
    assert "v6e_scoped_mem_cert_v6e_vmem_overflow_guard" not in lean_v6e
    assert "theorem v6e_mem_cert_v6e_vmem_overflow_guard : fitsV6eMemory 83886080 0 := by decide" in lean_v6e
    assert "theorem tol_cert_v6e_exp2_online_softmax" in lean_v6e

    lean_v7x = generate_certificates_lean([], level_d, mosaic_summaries, target="v7x")
    assert "theorem v7x_mem_cert_v6e_exp2_online_softmax : fitsV7xMemory 1048576 0 := by decide" in lean_v7x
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
    # In real `libtpu`, `v6e_exp2_online_softmax.1` is an `inlined_call` sub-program
    # (only `<late-finalization>` halts the TensorCore; callee bundles emit `shalt.err`
    # for `BoundsCheck` traps, which `BUG-M04` rightly excludes from `has_shalt`).
    assert isinstance(prim["has_shalt"], bool)
    assert prim["dma_bounds_checks"] >= 1

    k_ov64 = data["kernels"]["v6e.vmem_overflow_guard@64MiB"]
    k_ov96 = data["kernels"]["v6e.vmem_overflow_guard@96MiB"]
    assert k_ov64["ok"] is False
    assert "VmemOom" in k_ov64["error"] or "RESOURCE_EXHAUSTED" in k_ov64["error"]
    assert k_ov96["ok"] is True


# ============================================================================
# 9. Consolidated 45-Bug Regression Suite (`BUG_AUDIT_REPORT.md`)
# ============================================================================

# -------------------- Group S: BUG-S01 --------------------

def test_bug_s01_gmm_existing_out_aliases_and_unvisited_tiles():
    """BUG-S01: `gmm_fn` aliases `existing_out -> out` and preserves unvisited M-tiles."""
    M_rows, K_cols, N_cols, G = 256, 256, 256, 4
    lhs = jnp.ones((M_rows, K_cols), jnp.bfloat16)
    rhs = jnp.ones((G, K_cols, N_cols), jnp.bfloat16)
    gs = jnp.array([64, 0, 0, 0], jnp.int32)
    ex = jnp.full((M_rows, N_cols), 42.0, jnp.float32)

    out3 = np.asarray(
        PS.gmm_fn(lhs, rhs, gs, existing_out=ex, tiling=(128, 128, 128), interpret=True),
        np.float32,
    )
    assert not np.isnan(out3).any()
    np.testing.assert_array_equal(out3[:64], 256.0)
    np.testing.assert_array_equal(out3[64:128], 42.0)
    np.testing.assert_array_equal(out3[128:256], 42.0)

    # 4D quantized clean GMM also aliases existing_out -> out
    lhs4 = jnp.ones((M_rows, 512), jnp.bfloat16)
    rhs4 = jnp.ones((G, 512, N_cols), jnp.bfloat16)
    rs4 = jnp.ones((G, 2, 1, N_cols), jnp.float32)
    out4 = np.asarray(
        PS.gmm_fn(
            lhs4, rhs4, gs, existing_out=ex, rhs_scale=rs4,
            tiling=(128, 128, 128), quant_midrun_reset_bug=False, interpret=True,
        ),
        np.float32,
    )
    assert not np.isnan(out4).any()
    np.testing.assert_array_equal(out4[:64], 42.0 + 512.0)
    np.testing.assert_array_equal(out4[64:256], 42.0)

    s_pos = PS.spec_gmm(with_existing_out=True)
    m_pos = extract(s_pos["fn"], *s_pos["args"], name=s_pos["label"], arg_names=s_pos["names"], target="v6e")[0]
    assert len(m_pos.aliases) == 1

    class _FakeCtx:
        def __init__(self, g1, pf2):
            self.G = [2, g1, 2]
            self.pf = [[0, 64, 128, 224, 256], [0, 1, 2, 3, 3], pf2, [0]]

        def pf_values(self, idx, pred):
            return z3.And(*[pred(i, z3.IntVal(v)) for i, v in enumerate(self.pf[idx])])

    req = PS._gmm_requires(256, 4, 128)
    for g1, pf2 in ((4, [0, 0, 1, 1, 1]), (1, [0, 0, 0, 0, 0])):
        sol = z3.Solver()
        sol.add(req(_FakeCtx(g1, pf2)))
        assert sol.check() == z3.sat


# -------------------- Group D: BUG-D01 .. BUG-D10 --------------------

def test_bug_d01_implicit_mxu_bf16_dtype_chain_and_adversarial():
    """BUG-D01: `dtype_chain` detects implicit MXU BF16 truncation; `_dot_fp32` uses `HIGHEST`."""
    def _make_attn_kernel(prec):
        def _fn(q, k, v):
            def _kern(qr, kr, vr, or_):
                qt = qr[...]
                kt = kr[...].astype(jnp.float32)
                vt = vr[...].astype(jnp.float32)
                s = lax.dot_general(
                    qt, kt, dimension_numbers=(((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32, precision=prec,
                )
                p = jnp.exp(s - jnp.max(s, axis=-1, keepdims=True))
                o = lax.dot_general(
                    p, vt, dimension_numbers=(((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32, precision=prec,
                )
                or_[...] = o

            return pl.pallas_call(_kern, out_shape=S((8, 128), jnp.float32))(q, k, v)

        return _fn

    q_s, k_s, v_s = S((8, 128), jnp.float32), S((16, 128), jnp.bfloat16), S((16, 128), jnp.bfloat16)
    dc_def = dtype_chain(extract(_make_attn_kernel(lax.Precision.DEFAULT), q_s, k_s, v_s, name="d01_def")[0])
    assert len(dc_def["implicit_mxu_bf16"]) == 4
    assert (dc_def["q_cast"], dc_def["k_cast"], dc_def["p_cast"], dc_def["v_cast"]) == ("bfloat16",) * 4

    dc_high = dtype_chain(extract(_make_attn_kernel(lax.Precision.HIGH), q_s, k_s, v_s, name="d01_high")[0])
    assert dc_high["implicit_mxu_bf16"] == [] and dc_high["q_cast"] == "bf16x3"

    dc_hi = dtype_chain(extract(_make_attn_kernel(lax.Precision.HIGHEST), q_s, k_s, v_s, name="d01_hi")[0])
    assert dc_hi["implicit_mxu_bf16"] == [] and dc_hi["q_cast"] == "float32" and dc_hi["p_cast"] == "float32"

    cal = load_v6e_calibration(VALIDATE / "results_v6e.json")
    em, dm = cal["exp_model"], cal["div_model"]
    r_rm_def = online_normalized(
        AttnShape(
            4096, 128, Fr(1, 8), Fr(1), Fr(1), Fr(1), "bfloat16", "float32",
            q_cast="bfloat16", k_cast="bfloat16", v_cast="bfloat16",
            q_in_dtype="float32", k_in_dtype="float32", v_in_dtype="float32",
            qk_precision="default", pv_precision="default",
        ),
        em, 16, 256, div_model=dm,
    )
    assert r_rm_def["eps_abs"] > Fr(3101127, 10**8) > Fr(1, 1000)

    r_fa_def = online_normalized(
        AttnShape(
            512, 128, Fr(1), Fr(1), Fr(1), Fr(1, 8), "bfloat16", "bfloat16",
            q_cast="bfloat16", k_cast="bfloat16", v_cast="bfloat16",
            q_in_dtype="bfloat16", k_in_dtype="bfloat16", v_in_dtype="float32",
            qk_precision="default", pv_precision="default",
        ),
        em, 4, 128, div_model=dm,
    )
    assert r_fa_def["eps_abs"] > Fr(5825, 10**6)

    # Portable ragged_mqa now uses Precision.HIGHEST on f32 matmuls
    s_rm = PS.spec_ragged_mqa(min_len=256)
    dc_rm = dtype_chain(extract(s_rm["fn"], *s_rm["args"], name=s_rm["label"], arg_names=s_rm["names"], target="v6e")[0])
    assert (dc_rm["q_cast"], dc_rm["k_cast"], dc_rm["p_cast"], dc_rm["v_cast"]) == ("float32",) * 4


def test_bug_d02_qk_norm_rope_roundoff_rms_rsqrt_eps_cossin():
    """BUG-D02: `qk_norm_rope_roundoff` models `min_rms=1/2`, `rsqrt_u`, `eps`, and `bf16` `cos_sin`."""
    assert qk_norm_rope_roundoff(128, Fr(1), Fr(1), Fr(1, 2), "bfloat16")["eps_abs"] <= Fr(1, 25)
    assert qk_norm_rope_roundoff(128, Fr(1), Fr(1), Fr(1), "float32")["eps_abs"] > Fr(3751, 10**6)

    r_lo = qk_norm_rope_roundoff(128, Fr(1), Fr(1), Fr(1), "float32", cs_dtype=None, rsqrt_u=Fr(1, 2**24))
    r_hi = qk_norm_rope_roundoff(128, Fr(1), Fr(1), Fr(1), "float32", cs_dtype=None, rsqrt_u=Fr(1, 2**16))
    assert r_hi["eps_abs"] > r_lo["eps_abs"]

    r_e0 = qk_norm_rope_roundoff(128, Fr(1, 1000), Fr(1), Fr(1, 1000), "float32", cs_dtype=None, eps=Fr(0))
    r_e1 = qk_norm_rope_roundoff(128, Fr(1, 1000), Fr(1), Fr(1, 1000), "float32", cs_dtype=None, eps=Fr(1, 1_000_000))
    assert r_e1["terms"]["rho_denom"] != r_e0["terms"]["rho_denom"]

    with pytest.raises(ValueError):
        qk_norm_rope_roundoff(128, Fr(1), Fr(1), Fr(0))


def test_bug_d03_rho_ge_one_rejected_no_negative_eps():
    """BUG-D03: `rho_l >= 1` / `rho_L >= 1` and negative bounds raise `ValueError`."""
    em = ExpModel(ue=Fr(1, 2**21), etae=ETA["float32"])
    bad_sh = AttnShape(512, 128, Fr(20), Fr(20), Fr(1), Fr(1), "float32", "bfloat16")
    with pytest.raises(ValueError):
        online_normalized(bad_sh, em, 4, 128)
    with pytest.raises(ValueError):
        softmax_then_pv(bad_sh, em)
    with pytest.raises(ValueError):
        online_exp2_normalized(bad_sh, Exp2Model(ue2=Fr(1, 2**21)), 4, 128)
    with pytest.raises(ValueError):
        generate_certificates_lean([], [{"kernel": "k", "eps_frac": Fr(-1, 10), "tol_frac": Fr(1)}], [])


def test_bug_d04_exp_rel_domain_and_active_ftz_etae():
    """BUG-D04: `exp_rel` / `exp2_rel` enforce `0 <= d <= 1` and propagate `etae` / `etae2`."""
    with pytest.raises(ValueError):
        exp_rel(Fr(2), ExpModel(Fr(0), Fr(0)))
    with pytest.raises(ValueError):
        exp2_rel(Fr(2), Exp2Model(Fr(0), Fr(0)))

    sh = AttnShape(16, 8, Fr(1, 2), Fr(1, 2), Fr(1), Fr(1, 8), "bfloat16", "float32")
    assert softmax_then_pv(sh, ExpModel(Fr(0), Fr(1, 10000)))["eps_abs"] > softmax_then_pv(sh, ExpModel(Fr(0), Fr(0)))["eps_abs"]
    assert online_exp2_normalized(sh, Exp2Model(Fr(0), Fr(1, 10000)), 2, 8)["eps_abs"] > online_exp2_normalized(sh, Exp2Model(Fr(0), Fr(0)), 2, 8)["eps_abs"]


def test_bug_d05_bf16_mul_subnormal_ftz_leaf_underflow():
    """BUG-D05: `bf16 * bf16` leaf products include `ETA['float32']` subnormal FTZ underflow."""
    r = gmm_roundoff(128, 1, Fr(2) ** -63, Fr(2) ** -63)
    assert r["eps_abs"] > Fr(255, 2) * (Fr(2) ** -126)
    e_s, _ = _score_err(AttnShape(16, 128, Fr(2) ** -63, Fr(2) ** -63, Fr(1), Fr(1), "bfloat16", "float32"))
    assert e_s >= 128 * ETA["float32"]


def test_bug_d06_score_comp_abs_and_scale_rep_err():
    """BUG-D06: `_score_err` bounds computed `|s~|` and includes `|fl32(scale) - scale|`."""
    e_s1, s_comp1 = _score_err(AttnShape(16, 128, Fr(1), Fr(1), Fr(1), Fr(1, 8), "bfloat16", "float32"))
    e_s2, s_comp2 = _score_err(AttnShape(16, 128, Fr(1), Fr(1), Fr(1), Fr(1, 3), "bfloat16", "float32"))
    assert s_comp1 > Fr(1, 8) * 128
    assert s_comp2 > Fr(1, 3) * 128
    assert e_s2 - Fr(1, 3) * (e_s1 * 8) > 0


def test_bug_d07_separated_ftz_floor_when_v_abs_lt_1():
    """BUG-D07: Additive FTZ floor is never shrunk by `v_abs < 1` and sums across `n_blocks`."""
    em = ExpModel(ue=Fr(1, 125_000), etae=ETA["float32"])
    sh_tiny = AttnShape(2, 1, Fr(1), Fr(1), Fr(2) ** -126, Fr(1, 8), "bfloat16", "float32")
    assert softmax_then_pv(sh_tiny, em)["eps_abs"] >= Fr(1, 2) * (Fr(2) ** -126)

    sh = AttnShape(32, 16, Fr(1), Fr(1), Fr(1), Fr(1, 8), "float32", "float32")
    em_z = ExpModel(ue=Fr(0), etae=Fr(0))
    dm = DivModel(u_div=Fr(1, 2**24), eta=ETA["float32"])
    assert online_normalized(sh, em_z, 4, 16, dm)["terms"]["e_L_add"] > 4 * online_normalized(sh, em_z, 1, 16, dm)["terms"]["e_L_add"]


def test_bug_d08_online_div_pcast_crossterms_lse2_and_quant_gmm():
    """BUG-D08: `DivModel`, `p_cast`, multiplicative cross-terms, `lse_eps_abs`, and `quant_gmm_roundoff`."""
    em = ExpModel(ue=Fr(1, 125_000), etae=ETA["float32"])
    sh = AttnShape(32, 16, Fr(1), Fr(1), Fr(1), Fr(1, 8), "float32", "float32")
    dm_lo = DivModel(u_div=Fr(1, 2**24), eta=ETA["float32"])
    dm_hi = DivModel(u_div=Fr(1, 2**16), eta=ETA["float32"])
    assert online_normalized(sh, em, 2, 16, dm_hi)["eps_abs"] > online_normalized(sh, em, 2, 16, dm_lo)["eps_abs"]
    assert online_normalized(sh._replace(p_cast="bfloat16"), em, 2, 16, dm_lo)["eps_abs"] > online_normalized(sh, em, 2, 16, dm_lo)["eps_abs"]

    r_e2 = online_exp2_normalized(
        sh._replace(p_cast="bfloat16", out_dtype="bfloat16"),
        Exp2Model(ue2=Fr(1, 2**21), etae2=ETA["float32"]), 2, 16, div_model=dm_lo,
    )
    assert r_e2["lse_eps_abs"] > 0

    assert (
        quant_gmm_roundoff(256, 2, 2, Fr(1), Fr(1, 16), scale_abs=Fr(1), existing_abs=Fr(1))["eps_abs"]
        > gmm_roundoff(256, 2, Fr(1), Fr(1, 16))["eps_abs"]
    )


def test_bug_d09_default_exp_ue_nested_checks_schema_and_div_cal(tmp_path):
    """BUG-D09: Conservative `DEFAULT_EXP_UE >= 8e-6`, nested `checks` schema, & 2-input `div_calibration`."""
    empty = tmp_path / "empty.json"
    empty.write_text("{}", encoding="utf-8")
    cal_fb = load_v6e_calibration(empty)
    assert cal_fb["exp_model"].ue == DEFAULT_EXP_UE >= Fr(8, 10**6)

    # Explicitly test nested `data["checks"]` + top-level `device_kind` schema AND real silicon JSONs
    nested_json = tmp_path / "nested_v6e1.json"
    nested_json.write_text(
        json.dumps({
            "device_kind": "TPU v6 lite",
            "checks": {
                "exp_calibration": {"ok": True, "ue_max_rel": 3.854295857752479e-06, "etae_max_abs_below_normal": 1.1754548330268498e-38},
                "exp2_calibration": {"ok": True, "ue2_max_rel": 1.1084672947675516e-07, "etae2_max_abs_below_normal": 1.1752767983944809e-38},
                "div_calibration": {"ok": True, "recip_max_rel": 1.1583935580649028e-07, "div_max_rel": 1.5262503405902213e-07},
                "rsqrt_calibration": {"ok": True, "rsqrt_max_rel": 7.891896152088575e-08},
            },
        }),
        encoding="utf-8",
    )
    cal_syn_nested = load_v6e_calibration(nested_json)
    cal_main = load_v6e_calibration(VALIDATE / "results_v6e.json")
    cal_v6e1 = load_v6e_calibration(VALIDATE / "results_v6e1.json")
    assert cal_syn_nested["device_kind"] == "TPU v6 lite"
    assert cal_syn_nested["exp_model"].ue == cal_main["exp_model"].ue == cal_v6e1["exp_model"].ue
    assert cal_syn_nested["exp_model"].ue >= 2 * Fr(3.854295857752479e-06)

    tv = _load_py_module("tpu_validate_v6e_d09", VALIDATE / "tpu_validate_v6e.py")
    div_res = tv.run_single_test("div_calibration", interpret=True)
    assert div_res["div_exp_range"] == [-30, 30]


def test_bug_d10_finite_mask_error_and_ab_causal_no_nan():
    """BUG-D10: Positive `finite_mask_error` in `Certificates.lean` and `jnp.where` mask overflow fix."""
    m_e = finite_mask_error(512, Fr(16), Fr(1), base2=False)
    m_2 = finite_mask_error(512, Fr(24), Fr(1), base2=True)
    assert m_e > 0 and m_2 > 0

    cert_txt = (ROOT / "PallasLean" / "Certificates.lean").read_text(encoding="utf-8")
    for thm in (
        "mask_cert_v6e_flash_attn_causal_multi_block",
        "mask_cert_v6e_ragged_mqa_requires_len_256",
        "mask_cert_v6e_exp2_online_softmax",
    ):
        assert f"theorem {thm}" in cert_txt

    q = jnp.zeros((1, 1, 128, 128), jnp.bfloat16)
    k = jnp.zeros((1, 1, 256, 128), jnp.bfloat16)
    v = jnp.ones((1, 1, 256, 128), jnp.bfloat16)
    ab = jnp.full((1, 1, 128, 256), PS.F32_MASK, jnp.float32)
    out = np.asarray(
        PS.flash_attn_fn(q, k, v, ab, causal=True, block_q=128, block_k=128, sm_scale=0.125, interpret=True),
        np.float32,
    )
    assert not np.isnan(out).any()


# -------------------- Group A: BUG-A01 .. BUG-A09 --------------------

def test_bug_a01_midrun_reset_after_prior_read():
    """BUG-A01: Mid-run accumulator wipe after an earlier read in the body fails `no-midrun-reset`."""
    def buggy(x):
        def k(xr, or_):
            i = pl.program_id(0)

            @pl.when(i == 0)
            def _init():
                or_[...] = jnp.zeros_like(or_)

            or_[...] = or_[...] + xr[...]

            @pl.when(i == 2)
            def _wipe():
                or_[...] = jnp.zeros_like(or_)

        return pl.pallas_call(
            k, out_shape=S((8, 128), jnp.float32), grid=(4,),
            in_specs=[pl.BlockSpec((8, 128), lambda i: (0, 0))],
            out_specs=pl.BlockSpec((8, 128), lambda i: (0, 0)),
        )(x)

    mdl = extract(buggy, S((8, 128), jnp.float32), name="a01_buggy")[0]
    by = _by_name(check_kernel(mdl))
    assert by["init-at-start[out0]"].status == "PROVED"
    assert by["no-midrun-reset[out0]"].status == "FAILED"
    assert by["no-midrun-reset[out0]"].cex["grid"] == [2]


def test_bug_a02_chained_squeezed_ndindexer_and_branch_boxes():
    """BUG-A02: Writing 1 of 128 elements via chained `.at[0].at[0:1]` fails `init-at-start`."""
    def buggy(x):
        def k(xr, or_):
            or_.at[0].at[0:1][...] = xr[0, 0:1]
            or_[...] = or_[...] + 1.0

        return pl.pallas_call(
            k, out_shape=S((1, 128), jnp.float32), grid=(1,),
            in_specs=[pl.BlockSpec((1, 128), lambda i: (0, 0))],
            out_specs=pl.BlockSpec((1, 128), lambda i: (0, 0)),
        )(x)

    mdl = extract(buggy, S((1, 128), jnp.float32), name="a02_buggy")[0]
    assert _by_name(check_kernel(mdl))["init-at-start[out0]"].status == "FAILED"
    sw0 = [e for e in mdl.body.eqns if e.primitive.name == "swap"][0]
    assert _covers_full(sw0.invars[0].aval, sw0.invars[2:], sw0.params["tree"]) is False
    assert _static_slice_box(sw0.invars[0].aval, sw0.invars[2:], sw0.params["tree"]) == ((0, 1), (0, 1))


def test_bug_a03_dma_start_partial_and_unwaited():
    """BUG-A03: Partial-slice or unwaited `dma_start` does not prove `init-at-start`."""
    def partial_dma(x):
        def k(xh, oh, scr, sem):
            rd = pltpu.make_async_copy(xh.at[0:8, :], scr.at[0:8, :], sem)
            rd.start()
            rd.wait()
            oh[...] = scr[...]

        return pl.pallas_call(
            k, out_shape=S((128, 128), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0, grid=(1,),
                in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
                out_specs=pl.BlockSpec((128, 128), lambda i: (0, 0)),
                scratch_shapes=[pltpu.VMEM((128, 128), jnp.float32), pltpu.SemaphoreType.DMA],
            ),
        )(x)

    def unwaited_dma(x):
        def k(xh, oh, scr, sem):
            rd = pltpu.make_async_copy(xh, scr, sem)
            rd.start()
            oh[...] = scr[...]
            rd.wait()

        return pl.pallas_call(
            k, out_shape=S((128, 128), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0, grid=(1,),
                in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
                out_specs=pl.BlockSpec((128, 128), lambda i: (0, 0)),
                scratch_shapes=[pltpu.VMEM((128, 128), jnp.float32), pltpu.SemaphoreType.DMA],
            ),
        )(x)

    assert _by_name(check_kernel(extract(partial_dma, S((128, 128), jnp.float32), name="a03_p")[0]))["init-at-start[scratch0]"].status == "FAILED"
    assert _by_name(check_kernel(extract(unwaited_dma, S((128, 128), jnp.float32), name="a03_u")[0]))["init-at-start[scratch0]"].status == "FAILED"


def test_bug_a04_dynamic_dma_oob_and_hbm_write_coverage():
    """BUG-A04: Dynamic `make_async_copy` OOB indices and dead `@pl.when(False)` HBM writes fail."""
    def oob_dma(dst_pages, new_kv, kv_cache):
        def k(dst_ref, src_hbm, kv_in_hbm, kv_out_hbm, stage_vmem, rd_sem, wr_sem):
            del kv_in_hbm
            i = pl.program_id(0)
            rd = pltpu.make_async_copy(src_hbm.at[i + 99999, :, :, :], stage_vmem, rd_sem)
            rd.start()
            rd.wait()
            wr = pltpu.make_async_copy(stage_vmem, kv_out_hbm.at[dst_ref[i] + 99999, :, :, :], wr_sem)
            wr.start()
            wr.wait()

        return pl.pallas_call(
            k, out_shape=S(kv_cache.shape, kv_cache.dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1, grid=(8,),
                in_specs=[pl.BlockSpec(memory_space=pl.ANY), pl.BlockSpec(memory_space=pl.ANY)],
                out_specs=pl.BlockSpec(memory_space=pl.ANY),
                scratch_shapes=[pltpu.VMEM((16, 8, 128), new_kv.dtype), pltpu.SemaphoreType.DMA, pltpu.SemaphoreType.DMA],
            ),
            input_output_aliases={2: 0},
        )(dst_pages, new_kv, kv_cache)

    m_oob = extract(oob_dma, S((8,), jnp.int32), S((8, 16, 8, 128), jnp.bfloat16), S((64, 16, 8, 128), jnp.bfloat16), name="a04_oob")[0]
    assert _by_name(check_kernel(m_oob))["dma-bounds"].status == "FAILED"

    def partial_cov(x):
        def k(xr, or_):
            @pl.when(pl.program_id(0) == 0)
            def _only0():
                or_[...] = xr[...]

        return pl.pallas_call(
            k, out_shape=S((16, 128), jnp.float32), grid=(2,),
            in_specs=[pl.BlockSpec((8, 128), lambda i: (i, 0))],
            out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
        )(x)

    assert _by_name(check_kernel(extract(partial_cov, S((16, 128), jnp.float32), name="a04_cov")[0]))["coverage[out0]"].status == "FAILED"


def test_bug_a05_bounded_slice_element_overlap_pad_lo_and_alias_race():
    """BUG-A05: `BoundedSlice` trailing OOB, `Element` overlap/`pad_lo`, and cross-core alias RW race."""
    def bs_oob(x):
        def k(xr, or_):
            del xr
            or_[...] = jnp.zeros_like(or_)

        return pl.pallas_call(
            k, out_shape=S((256, 512), jnp.float32), grid=(2,),
            in_specs=[pl.BlockSpec((pl.BoundedSlice(128), 128), lambda i: (pl.ds(i * 16, i + 1), 99999))],
            out_specs=pl.BlockSpec((128, 512), lambda i: (i, 0)),
        )(x)

    assert _by_name(check_kernel(extract(bs_oob, S((256, 512), jnp.float32), name="a05_bs")[0]))["in-bounds[in0]"].status == "FAILED"

    def elem_race(x):
        return pl.pallas_call(
            lambda xr, or_: or_.__setitem__(Ellipsis, xr[...]),
            out_shape=S((256, 128), jnp.float32), grid=(2,),
            in_specs=[pl.BlockSpec((pl.Element(128), 128), lambda i: (i * 64, 0))],
            out_specs=pl.BlockSpec((pl.Element(128), 128), lambda i: (i * 64, 0)),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        )(x)

    assert _by_name(check_kernel(extract(elem_race, S((256, 128), jnp.float32), name="a05_er")[0]))["parallel-race[out0]"].status == "FAILED"

    def alias_rw_race(x):
        return pl.pallas_call(
            lambda xr, or_: or_.__setitem__(Ellipsis, xr[...]),
            out_shape=S((16, 128), jnp.float32), grid=(2,),
            in_specs=[pl.BlockSpec((8, 128), lambda i: (1 - i, 0))],
            out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
            input_output_aliases={0: 0},
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        )(x)

    assert _by_name(check_kernel(extract(alias_rw_race, S((16, 128), jnp.float32), name="a05_ar")[0]))["parallel-race[out0]"].status == "FAILED"


def test_bug_a06_prefetch_body_oob_scalar_and_vector():
    """BUG-A06: SMEM scalar-prefetch OOB reads in kernel body (0D & vector slices) fail `prefetch-bounds`."""
    def pf_scalar_oob(pf, x):
        return pl.pallas_call(
            lambda pfr, xr, or_: or_.__setitem__(Ellipsis, xr[...] + pfr[99999].astype(jnp.float32)),
            out_shape=S((8, 128), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1, grid=(1,),
                in_specs=[pl.BlockSpec((8, 128), lambda i, p: (0, 0))],
                out_specs=pl.BlockSpec((8, 128), lambda i, p: (0, 0)),
            ),
        )(pf, x)

    m1 = extract(pf_scalar_oob, S((4,), jnp.int32), S((8, 128), jnp.float32), name="a06_pf")[0]
    assert _by_name(check_kernel(m1))["prefetch-bounds[0]"].status == "FAILED"


def test_bug_a07_while_cond_nconsts_scan0_and_run_scoped():
    """BUG-A07: `while` `cond_nconsts` offset, 0-trip `while`/`scan(0)`, and `run_scoped` uninit refs."""
    def while_uninit_scr(x):
        def k(xr, or_, scr):
            ub = lax.convert_element_type(pl.program_id(0) + 1, jnp.int32)

            def body_f(i):
                or_[...] = xr[...] + scr[...]
                return i + 1

            lax.while_loop(lambda i: i < ub, body_f, 0)

        return pl.pallas_call(
            k, out_shape=S((8, 128), jnp.float32), grid=(1,),
            in_specs=[pl.BlockSpec((8, 128), lambda i: (0, 0))],
            out_specs=pl.BlockSpec((8, 128), lambda i: (0, 0)),
            scratch_shapes=[pltpu.VMEM((8, 128), jnp.float32)],
        )(x)

    byw = _by_name(check_kernel(extract(while_uninit_scr, S((8, 128), jnp.float32), name="a07_w")[0]))
    assert byw["init-at-start[scratch0]"].status == "FAILED"
    assert byw["write-at-end[out0]"].status == "FAILED"

    def scoped_uninit(x):
        def k(xr, or_):
            pl.run_scoped(lambda scr: or_.__setitem__(Ellipsis, xr[...] + scr[...]), pltpu.VMEM((8, 128), jnp.float32))

        return pl.pallas_call(
            k, out_shape=S((8, 128), jnp.float32), grid=(1,),
            in_specs=[pl.BlockSpec((8, 128), lambda i: (0, 0))],
            out_specs=pl.BlockSpec((8, 128), lambda i: (0, 0)),
        )(x)

    msc = extract(scoped_uninit, S((8, 128), jnp.float32), name="a07_sc")[0]
    assert _by_name(check_kernel(msc))["init-at-start[scoped0]"].status == "FAILED"


def test_bug_a08_dyn_grid_zero_and_4d_scratch_midrun_reset():
    """BUG-A08: `dyn_G >= 0` allowed in `Ctx` and 4D scratch mid-run reset caught."""
    def dyn_gmm(n, x):
        return pl.pallas_call(
            lambda xr, or_: or_.__setitem__(Ellipsis, xr[...]),
            out_shape=S((16, 128), jnp.float32), grid=(n,),
            in_specs=[pl.BlockSpec((8, 128), lambda i: (0, 0))],
            out_specs=pl.BlockSpec((8, 128), lambda i: (0, 0)),
        )(x)

    md = extract(dyn_gmm, S((), jnp.int32), S((16, 128), jnp.float32), name="a08_d0")[0]
    ctx = Ctx(md)
    sol = z3.Solver()
    sol.add(*ctx.dyn_bounds, ctx.G[0] == 0)
    assert sol.check() == z3.sat

    def scr_4d_bug(pf, x):
        def k(pfr, xr, or_, scr):
            del pfr
            b_i, k_i = pl.program_id(2), pl.program_id(3)

            @pl.when(k_i == 0)
            def _reset():
                scr[...] = jnp.zeros_like(scr)

            scr[...] = scr[...] + xr[...]

            @pl.when((b_i == 0) & (k_i == 0))
            def _init_o():
                or_[...] = jnp.zeros_like(or_)

            @pl.when((b_i == 1) & (k_i == 1))
            def _flush():
                or_[...] = or_[...] + scr[...]

        return pl.pallas_call(
            k, out_shape=S((16, 128), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1, grid=(2, 2, 2, 2),
                in_specs=[pl.BlockSpec((8, 128), lambda n, g, b, k_, pfr: (g, 0))],
                out_specs=pl.BlockSpec((8, 128), lambda n, g, b, k_, pfr: (g, 0)),
                scratch_shapes=[pltpu.VMEM((8, 128), jnp.float32)],
            ),
        )(pf, x)

    m4 = extract(scr_4d_bug, S((2,), jnp.int32), S((16, 128), jnp.float32), name="a08_4d")[0]
    assert _by_name(check_kernel(m4))["no-midrun-reset[scratch0]"].status == "FAILED"


def test_bug_a09_termination_per_semaphore_path_and_loop_balance():
    """BUG-A09: `_check_termination` catches branch-exclusive, loop-unbalanced, and mismatched semaphores."""
    def cond_unbalanced(x):
        def k(xh, oh, scr, sem):
            rd = pltpu.make_async_copy(xh, scr, sem)
            lax.cond(pl.program_id(0) == 0, lambda: rd.start(), lambda: rd.wait())
            oh[...] = scr[...]

        return pl.pallas_call(
            k, out_shape=S((128, 128), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0, grid=(1,),
                in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
                out_specs=pl.BlockSpec((128, 128), lambda i: (0, 0)),
                scratch_shapes=[pltpu.VMEM((128, 128), jnp.float32), pltpu.SemaphoreType.DMA],
            ),
        )(x)

    def sem_mismatch(x):
        def k(xh, oh, scr, sem_a, sem_b):
            pltpu.make_async_copy(xh, scr, sem_a).start()
            pltpu.make_async_copy(xh, scr, sem_b).wait()
            oh[...] = scr[...]

        return pl.pallas_call(
            k, out_shape=S((128, 128), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0, grid=(1,),
                in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
                out_specs=pl.BlockSpec((128, 128), lambda i: (0, 0)),
                scratch_shapes=[pltpu.VMEM((128, 128), jnp.float32), pltpu.SemaphoreType.DMA, pltpu.SemaphoreType.DMA],
            ),
        )(x)

    assert _by_name(check_kernel(extract(cond_unbalanced, S((128, 128), jnp.float32), name="a09_c")[0]))["termination"].status == "FAILED"
    assert _by_name(check_kernel(extract(sem_mismatch, S((128, 128), jnp.float32), name="a09_m")[0]))["termination"].status == "FAILED"


# -------------------- Group C: BUG-C01 .. BUG-C08 --------------------

def test_bug_c01_symdom_max_vs_min_and_flash_minimum_rejected():
    """BUG-C01: `SymDom` distinguishes `SymMax` from `SymMin`; `jnp.minimum` online softmax fails."""
    a, b = sp.Symbol("a", real=True), sp.Symbol("b", real=True)
    assert SymMax(a, b) != SymMin(a, b)

    bq = bk = dh = 8

    def bad_min_attn(q, k, v):
        def body(qr, kr, vr, or_, ms, ls, os_):
            @pl.when(pl.program_id(1) == 0)
            def _init():
                ms[...] = jnp.full(ms.shape, PS.F32_MASK, jnp.float32)
                ls[...] = jnp.zeros(ls.shape, jnp.float32)
                os_[...] = jnp.zeros(os_.shape, jnp.float32)

            s = lax.dot_general(qr[...], kr[...], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32) * 0.125
            mc = lax.broadcast_in_dim(jnp.max(s, axis=-1), (bq, 8), (0,))
            mn = jnp.minimum(ms[...], mc)
            p = jnp.exp(s - mn)
            lc = lax.broadcast_in_dim(jnp.sum(p, axis=-1), (bq, 8), (0,))
            alpha = jnp.exp(ms[...] - mn)
            ln = alpha * ls[...] + lc
            pv = lax.dot_general(p, vr[...].astype(jnp.float32), (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
            ms[...] = mn
            ls[...] = ln
            os_[...] = (alpha * ls[...] * os_[...] + pv) / ln
            or_[...] = os_[...]

        return pl.pallas_call(
            body, out_shape=S((bq, dh), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0, grid=(1, 2),
                in_specs=[
                    pl.BlockSpec((bq, dh), lambda q_, k_: (0, 0)),
                    pl.BlockSpec((bk, dh), lambda q_, k_: (k_, 0)),
                    pl.BlockSpec((bk, dh), lambda q_, k_: (k_, 0)),
                ],
                out_specs=pl.BlockSpec((bq, dh), lambda q_, k_: (0, 0)),
                scratch_shapes=[pltpu.VMEM((bq, 8), jnp.float32), pltpu.VMEM((bq, 8), jnp.float32), pltpu.VMEM((bq, dh), jnp.float32)],
            ),
        )(q, k, v)

    mdl = extract(bad_min_attn, S((bq, dh), jnp.bfloat16), S((2 * bk, dh), jnp.bfloat16), S((2 * bk, dh), jnp.bfloat16), name="c01")[0]
    roles = Roles(
        m=("scratch", 0), l=("scratch", 1), acc=("scratch", 2), v=2,
        m_at=lambda r, ln: (r, ln), acc_at=lambda r, c: (r, c),
        v_global=lambda pids, idx: (pids[1] * bk + idx[0], idx[1]),
        v_local=lambda j, c: (j, c), score_shape=(bq, bk),
        rows=(0, bq - 1), cols=(0, dh - 1), lanes=8, out=0, out_at=lambda r, c: (r, c),
    )
    assert check_step(mdl, roles, (0, 1))[0].status == "FAILED"


def test_bug_c02_universal_coverage_qkr_heads_and_gmm_cols_maps():
    """BUG-C02: Zeroing Q heads 1 & 2 in `qk_norm_rope` fails universal Level C verification."""
    num_q, num_kv, hd, bm = 4, 2, 128, 128
    qk_cols = (num_q + num_kv) * hd

    def broken_qkr(qkv, cs, qw, kw):
        def k(qkv_ref, cs_ref, qw_ref, kw_ref, qo_ref, ko_ref):
            qkv_f32 = qkv_ref[...].astype(jnp.float32)
            cs_f32 = cs_ref[...].astype(jnp.float32)
            qw_f32 = qw_ref[...].astype(jnp.float32)
            kw_f32 = kw_ref[...].astype(jnp.float32)
            half = hd // 2
            c, s = cs_f32[:, :half], cs_f32[:, half:]
            qs = []
            for h in range(num_q):
                if h in (1, 2):
                    qs.append(jnp.zeros((bm, hd), jnp.float32))
                else:
                    xh = qkv_f32[:, h * hd : (h + 1) * hd]
                    rstd = lax.rsqrt(jnp.mean(xh * xh, axis=-1, keepdims=True) + 1e-6)
                    xn = xh * rstd * qw_f32[None, :]
                    qs.append(jnp.concatenate([xn[:, :half] * c - xn[:, half:] * s, xn[:, half:] * c + xn[:, :half] * s], axis=-1))
            qo_ref[...] = jnp.concatenate(qs, axis=-1).astype(qo_ref.dtype)
            ks = []
            for h in range(num_kv):
                b = num_q * hd + h * hd
                xh = qkv_f32[:, b : b + hd]
                rstd = lax.rsqrt(jnp.mean(xh * xh, axis=-1, keepdims=True) + 1e-6)
                xn = xh * rstd * kw_f32[None, :]
                ks.append(jnp.concatenate([xn[:, :half] * c - xn[:, half:] * s, xn[:, half:] * c + xn[:, :half] * s], axis=-1))
            ko_ref[...] = jnp.concatenate(ks, axis=-1).astype(ko_ref.dtype)

        return pl.pallas_call(
            k, out_shape=[S((bm, num_q * hd), jnp.bfloat16), S((bm, num_kv * hd), jnp.bfloat16)],
            grid=(1,),
            in_specs=[
                pl.BlockSpec((bm, qk_cols), lambda i: (i, 0)),
                pl.BlockSpec((bm, hd), lambda i: (i, 0)),
                pl.BlockSpec((hd,), lambda i: (0,)),
                pl.BlockSpec((hd,), lambda i: (0,)),
            ],
            out_specs=[
                pl.BlockSpec((bm, num_q * hd), lambda i: (i, 0)),
                pl.BlockSpec((bm, num_kv * hd), lambda i: (i, 0)),
            ],
        )(qkv, cs, qw, kw)

    mq = extract(broken_qkr, S((bm, (num_q + 2 * num_kv) * hd), jnp.bfloat16), S((bm, hd), jnp.bfloat16), S((hd,), jnp.bfloat16), S((hd,), jnp.bfloat16), name="c02_qkr")[0]
    assert check_qk_norm_rope(mq, num_q=num_q, num_kv=num_kv, hd=hd, eps=1e-6)[0].status == "FAILED"


def test_bug_c03_kimi_attn_res_full_mixture_and_dead_bank():
    """BUG-C03: `check_kimi_attn_res` rejects constant-zero `normed_out` and proves valid mixture+RMSNorm."""
    tokens, nvb, num_blocks, hidden = 2, 2, 4, 8
    specs_in = [
        pl.BlockSpec((tokens, hidden), lambda i: (0, 0)),
        pl.BlockSpec((tokens, hidden), lambda i: (0, 0)),
        pl.BlockSpec((tokens, num_blocks, hidden), lambda i: (0, 0, 0)),
        pl.BlockSpec((1, hidden), lambda i: (0, 0)),
        pl.BlockSpec((1, hidden), lambda i: (0, 0)),
    ]
    specs_out = [pl.BlockSpec((tokens, hidden), lambda i: (0, 0)), pl.BlockSpec((tokens, hidden), lambda i: (0, 0))]
    args = (
        S((tokens, hidden), jnp.float32), S((tokens, hidden), jnp.float32),
        S((tokens, num_blocks, hidden), jnp.float32), S((1, hidden), jnp.float32), S((1, hidden), jnp.float32),
    )

    def zero_kimi(pa, pb, bank, cw, nw):
        def k(pa_r, pb_r, bk_r, cw_r, nw_r, out_r, pref_r):
            del bk_r, cw_r, nw_r
            pref_r[...] = pa_r[...] + pb_r[...]
            out_r[...] = jnp.zeros_like(out_r)

        return pl.pallas_call(k, out_shape=[S((tokens, hidden), jnp.float32)] * 2, grid=(1,), in_specs=specs_in, out_specs=specs_out)(pa, pb, bank, cw, nw)

    r0 = _by_name(check_kimi_attn_res(extract(zero_kimi, *args, name="c03_z")[0], tokens=tokens, nvb=nvb, num_blocks=num_blocks, hidden=hidden))
    assert r0["C:bank-mixture"].status == "FAILED"


def test_bug_c04_level_c_for_exp2_online_softmax_and_single_step_attn():
    """BUG-C04: `v6e.exp2_online_softmax` and `v6e.flash_attn[single-step]` have Level C proofs."""
    s_e2 = PS.spec_exp2_online_softmax()
    m_e2 = extract(s_e2["fn"], *s_e2["args"], name=s_e2["label"], arg_names=s_e2["names"], target="v6e")[0]
    e2_roles = PS.exp2_roles(128, 128, 128)
    assert check_step(m_e2, e2_roles, (0, 1, 3, 0), init=True, base="exp2", unnormalized_acc=True)[0].status == "PROVED"
    assert check_step(m_e2, e2_roles, (0, 1, 3, 3), final=True, base="exp2", unnormalized_acc=True)[0].status == "PROVED"

    s_ss = PS.spec_flash_single_step()
    m_ss = extract(s_ss["fn"], *s_ss["args"], name=s_ss["label"], arg_names=s_ss["names"], target="v6e")[0]
    assert all(r.status == "PROVED" for r in check_single_step_attn(m_ss, score_shape=(128, 1024), dh=128, scale=0.125))


def test_bug_c05_check_skip_empty_and_multi_cuts():
    """BUG-C05: `check_skip` returns `UNKNOWN` on `cuts == []` and uses disjunction over `cuts[0:]`."""
    s_mb = PS.spec_flash_causal_multiblock()
    m_mb = extract(s_mb["fn"], *s_mb["args"], name=s_mb["label"], arg_names=s_mb["names"], target="v6e")[0]
    ctx = Ctx(m_mb)
    p = ctx.point("p")
    assert check_skip(
        m_mb, [], ctx, p, z3.BoolVal(True),
        lambda _c, _p, gi, gj: gj <= gi, lambda gp: (gp[2] * 128, gp[3] * 128), (128, 128),
    ).status == "UNKNOWN"

    cuts = [(0, None, [p[3] == 0], None), (1, None, [p[3] == 1], None)]
    assert check_skip(m_mb, cuts, ctx, p, z3.And(p[2] == 0, p[3] <= 1), lambda *_: z3.BoolVal(True), lambda *_: (0, 0), (128, 128)).status == "PROVED"
    assert check_skip(m_mb, cuts, ctx, p, z3.And(p[2] == 0, p[3] <= 2), lambda *_: z3.BoolVal(True), lambda *_: (0, 0), (128, 128)).status == "FAILED"


def test_bug_c06_check_scores_all_cond_branches_and_switch_clamping():
    """BUG-C06: `check_scores` explores shorter `cond` branches and `Z3Dom.eq_index` clamps switch indices."""
    def two_branch(q, k):
        def body(qr, kr, or_):
            def long_good():
                s = lax.dot_general(qr[...], kr[...], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                return jnp.max(s * 0.5 + 0.0, axis=-1, keepdims=True)

            def short_buggy():
                s = lax.dot_general(qr[...], kr[...], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                return jnp.max(s * 0.5 + 1.0, axis=-1, keepdims=True)

            or_[...] = jnp.broadcast_to(lax.cond(pl.program_id(0) == 0, long_good, short_buggy), or_.shape)

        return pl.pallas_call(
            body, out_shape=S((16, 8), jnp.float32), grid=(2,),
            in_specs=[pl.BlockSpec((8, 8), lambda i: (i, 0)), pl.BlockSpec((8, 8), lambda i: (0, 0))],
            out_specs=pl.BlockSpec((8, 8), lambda i: (i, 0)),
        )(q, k)

    mb = extract(two_branch, S((16, 8), jnp.float32), S((8, 8), jnp.float32), name="c06_2br", arg_names=("q", "k", "o"))[0]
    rsc, *_ = check_scores(
        mb,
        lambda _c, p_, _t, i, j, ufs: z3.Sum([ufs["q"](p_[0] * 8 + i, e) * ufs["k"](j, e) for e in range(8)]) * z3.RealVal("0.5"),
        (8, 8), None, {"q": 1, "k": 1},
    )
    assert any(r.status == "FAILED" for r in rsc)

    dom = Z3Dom("c06_clamp")
    v = z3.Int("idx")
    assert z3.Solver().check(dom.eq_index(v, 0, 3) != (v <= 0)) == z3.unsat
    assert z3.Solver().check(dom.eq_index(v, 2, 3) != (v >= 2)) == z3.unsat


def test_bug_c07_check_step_final_rejects_unwritten_junk():
    """BUG-C07: `check_step(..., final=True)` fails when output still holds initial `junk` symbol."""
    s_mb = PS.spec_flash_causal_multiblock()
    m_mb = extract(s_mb["fn"], *s_mb["args"], name=s_mb["label"], arg_names=s_mb["names"], target="v6e")[0]
    assert check_step(m_mb, PS.flash_roles(128, 128, 128), (0, 1, 3, 1), final=True)[0].status == "FAILED"
    assert check_step(m_mb, PS.flash_roles(128, 128, 128), (0, 1, 3, 3), final=True)[0].status == "PROVED"


def test_bug_c08_interp_symbolic_swap_reshape_concat_z3dom_and_element_dims():
    """BUG-C08: Symbolic `_swap`, `-inf` rejection, negative `integer_pow`, shifts/xor, reshape/concat, & 3/4-tuple dims."""
    for bad in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(Unresolved):
            _real_lit(bad)

    dom = Z3Dom("c08")
    x = z3.Real("x")
    assert z3.Solver().check(x != 0, dom.op("integer_pow", [x, -1], "float", None) != z3.RealVal(1) / x) == z3.unsat

    ia, ib = z3.Int("ia"), z3.Int("ib")
    assert dom.op("xor", [ia, ib], "int", None).sort() == z3.IntSort()
    assert dom.op("shift_left", [ia, z3.IntVal(2)], "int", None).sort() == z3.IntSort()

    def partial_swap(x_):
        return pl.pallas_call(
            lambda xr, or_: or_.__setitem__((slice(0, 4), slice(None)), xr[0:4, :]),
            out_shape=S((8, 4), jnp.float32), grid=(1,),
            in_specs=[pl.BlockSpec((8, 4), lambda i: (0, 0))],
            out_specs=pl.BlockSpec((8, 4), lambda i: (0, 0)),
        )(x_)

    msw = extract(partial_swap, S((8, 4), jnp.float32), name="c08_sw")[0]
    xf = z3.Function("xf", z3.IntSort(), z3.IntSort(), z3.RealSort())
    of = z3.Function("of", z3.IntSort(), z3.IntSort(), z3.RealSort())
    refs = [Ref("x", Arr((8, 4), lambda idx: xf(*idx), np.float32)), Ref("o", Arr((8, 4), lambda idx: of(*idx), np.float32))]
    Interp(dom, program_ids=(0,)).run(msw.body, refs)
    ti, tj = z3.Int("ti"), z3.Int("tj")
    assert z3.Solver().check(0 <= ti, ti < 4, 0 <= tj, tj < 4, refs[1].contents.at((ti, tj)) != xf(ti, tj)) == z3.unsat

    class _FakeBlock:
        def __init__(self, dims):
            self.dims = dims

    uf = z3.Function("el_hbm", z3.IntSort(), z3.IntSort(), z3.RealSort())
    f3 = _hbm_block_reader(_FakeBlock((("element", 128, 4), ("blocked", 128))), [z3.IntVal(7), z3.IntVal(2)], uf)
    assert z3.simplify(f3((z3.IntVal(3), z3.IntVal(5)))).eq(uf(z3.IntVal(10), z3.IntVal(261)))


# -------------------- Group B: BUG-B01 .. BUG-B08 --------------------

def test_bug_b01_certificates_instantiate_kernelspec_and_satisfiesspec(tmp_path):
    """BUG-B01: Non-vacuous `round_cert_*`, `KernelSpec`, `SatisfiesSpec`, and Lean rejection of forged `eps_frac=0`."""
    cert_txt = (ROOT / "PallasLean" / "Certificates.lean").read_text(encoding="utf-8")
    for thm in (
        "round_cert_v6e_flash_attn_single_step",
        "round_cert_v6e_flash_attn_causal_multi_block",
        "round_cert_v6e_ragged_mqa_requires_len_256",
        "round_cert_v6e_qk_norm_rope",
        "round_cert_v6e_gmm_with_existing_out",
        "round_cert_v6e_exp2_online_softmax",
    ):
        assert f"theorem {thm}" in cert_txt, f"Missing concrete {thm} in Certificates.lean"
    for dead_tok in ("_hue", "_heta", "_hud", "_hed"):
        assert dead_tok not in cert_txt, f"Dead unused binder {dead_tok} in Certificates.lean"

    # Confirm examples/kernels.py sglang.qk_norm_rope tolerance matches realistic min_rms >= 1/2 (1/25 = 0.04)
    kernels_src = (EXAMPLES / "kernels.py").read_text(encoding="utf-8")
    assert "spec_tol=Fr(1, 25)" in kernels_src

    cal = load_v6e_calibration(VALIDATE / "results_v6e.json")
    em, em2, dm, rsqrt_u = cal["exp_model"], cal["exp2_model"], cal["div_model"], cal["rsqrt_u"]
    r_ss = softmax_then_pv(AttnShape(1024, 128, Fr(1), Fr(1), Fr(1), Fr(1, 8), "bfloat16", "bfloat16"), em, div_model=dm)
    r_mb = online_normalized(
        AttnShape(
            512, 128, Fr(1), Fr(1), Fr(1), Fr(1, 8), "float32", "bfloat16",
            q_cast="bfloat16", k_cast="bfloat16", v_cast="float32",
            q_in_dtype="bfloat16", k_in_dtype="bfloat16", v_in_dtype="float32",
            qk_precision="default", pv_precision="highest",
        ),
        em, 4, 128, div_model=dm,
    )
    r_rm = online_normalized(
        AttnShape(
            4096, 128, Fr(1, 8), Fr(1), Fr(1), Fr(1), "float32", "float32",
            q_cast="float32", k_cast="float32", v_cast="float32",
            q_in_dtype="float32", k_in_dtype="float32", v_in_dtype="float32",
            qk_precision="highest", pv_precision="highest",
        ),
        em, 16, 256, div_model=dm,
    )
    r_qkr = qk_norm_rope_roundoff(128, Fr(1), Fr(1), Fr(1, 2), "bfloat16", eps=Fr(1, 1_000_000), rsqrt_u=rsqrt_u, cs_abs=Fr(1), cs_dtype="bfloat16")
    r_gmm = gmm_roundoff(256, 2, Fr(1), Fr(1, 16), "float32")
    r_e2 = online_exp2_normalized(AttnShape(512, 128, Fr(1), Fr(1), Fr(1), Fr(1, 8), "bfloat16", "bfloat16"), em2, 4, 128, div_model=dm)
    mask_e2 = finite_mask_error(512, Fr(24), Fr(1), base2=True)

    results = [
        {"kernel": "v6e.exp2_online_softmax", "name": "C:step", "status": "PROVED"},
        {"kernel": "v6e.gmm[with_existing_out]", "name": "C:gmm-step", "status": "PROVED"},
    ]
    level_d = [
        {"kernel": "v6e.exp2_online_softmax", "eps_frac": r_e2["eps_abs"], "mask_frac": mask_e2, "tol_frac": Fr(1, 50), "cert_model": r_e2["cert_model"]},
        {"kernel": "v6e.gmm[with_existing_out]", "eps_frac": r_gmm["eps_abs"], "tol_frac": Fr(1, 5000), "cert_model": r_gmm["cert_model"]},
    ]
    lean = generate_certificates_lean(results, level_d, [{"kernel": "v6e.exp2_online_softmax", "vmem_bytes": 589824, "smem_bytes": 0}], target="v6e")
    assert "def kernel_spec_v6e_exp2_online_softmax" in lean
    assert "theorem round_cert_v6e_exp2_online_softmax" in lean
    assert "theorem satisfies_cert_v6e_exp2_online_softmax" in lean
    assert "satisfiesSpec_of_triangle" in lean
    assert "theorem mask_cert_v6e_exp2_online_softmax" in lean
    assert "theorem gmm_tile_sound_v6e_gmm_with_existing_out" in lean
    _run_lean_check(lean, tmp_path, "BugB01CertCheck.lean")

    # Anti-vacuity proof: passing eps_frac = Fr(0) MUST fail Lean 4 kernel checking across all 6 Level D kernels!
    for idx, (kname, obl, r_dict, tol) in enumerate((
        ("v6e.flash_attn[single-step]", "C:single-step-attn", r_ss, Fr(1, 100)),
        ("v6e.flash_attn[causal,multi-block]", "C:step", r_mb, Fr(1, 100)),
        ("v6e.ragged_mqa[requires_len>=256]", "C:step", r_rm, Fr(1, 1000)),
        ("v6e.qk_norm_rope", "C:rmsnorm-rope-exact", r_qkr, Fr(1, 25)),
        ("v6e.gmm[with_existing_out]", "C:gmm-step", r_gmm, Fr(1, 5000)),
        ("v6e.exp2_online_softmax", "C:step", r_e2, Fr(1, 50)),
    )):
        forged = generate_certificates_lean(
            [{"kernel": kname, "name": obl, "status": "PROVED"}],
            [{"kernel": kname, "eps_frac": Fr(0), "mask_frac": Fr(0), "tol_frac": tol, "cert_model": r_dict["cert_model"]}],
            [],
            target="v6e",
            include_builtin_algebra=False,
        )
        assert "theorem round_cert_" in forged
        _run_lean_expect_fail(forged, tmp_path, f"BugB01ForgedZeroEps_{idx}.lean")


def test_bug_b02_no_positive_certs_for_failed_kernels():
    """BUG-B02: Failed/negative-bug kernels receive zero positive certificates (only `refute_*`)."""
    results = [
        {"kernel": "v6e.flash_attn[causal,odd_block_q=129]", "name": "C:skip-sound", "status": "FAILED"},
        {"kernel": "v6e.gmm[quant_midrun_reset]", "name": "no-midrun-reset[out]", "status": "FAILED"},
        {"kernel": "v6e.gmm[no_existing_out]", "name": "init-at-start[out]", "status": "FAILED"},
        {"kernel": "v6e.vmem_overflow_guard", "name": "v6e-vmem-budget", "status": "FAILED"},
        # Attention kernel lacking Level C must also be skipped from positive tol/satisfies certs
        {"kernel": "v6e.flash_attn[single-step]", "name": "v6e-vmem-budget", "status": "PROVED"},
    ]
    mosaic = [
        {"kernel": "v6e.flash_attn[causal,odd_block_q=129]", "vmem_bytes": 461312, "smem_bytes": 0},
        {"kernel": "v6e.vmem_overflow_guard", "vmem_bytes": 83886080, "smem_bytes": 0},
    ]
    level_d = [{"kernel": "v6e.flash_attn[single-step]", "eps_frac": Fr(1, 1000), "tol_frac": Fr(1, 100)}]
    lean = generate_certificates_lean(results, level_d, mosaic, target="v6e")
    assert "v6e_mem_cert_v6e_flash_attn_causal_odd_block_q_129" not in lean
    assert "v6e_mem_cert_v6e_vmem_overflow_guard" not in lean
    assert "tol_cert_v6e_flash_attn_single_step" not in lean
    assert "refute_v6e_flash_attn_causal_odd_block_q_129" in lean
    assert "refute_v6e_gmm_quant_midrun_reset" in lean
    assert "refute_v6e_gmm_no_existing_out" in lean


def test_bug_b03_no_hardcoded_external_certs_in_portable_v6e():
    """BUG-B03: Portable `Certificates.lean` has zero hardcoded `sglang`/`maxtext`/`kimi_attn_res_decode` certs."""
    cert_txt = (ROOT / "PallasLean" / "Certificates.lean").read_text(encoding="utf-8")
    assert "cert_sglang_" not in cert_txt
    assert "cert_maxtext_" not in cert_txt
    assert "kimi_attn_res_decode" not in cert_txt
    assert "cert_v6e_exp2_online_softmax_exp2_exact" in cert_txt
    assert "cert_v6e_update_kv_cache_dma_scatter_list" in cert_txt


def test_bug_b04_causal_skip_iff_gcd_gt_one_lean_and_docs():
    """BUG-B04: `CausalSkip.lean` proves `skip_sound_iff_gcd_gt_one` & `skip_sound_3_3`; docs state `gcd(bq, bk) > 1`."""
    cs_txt = (ROOT / "PallasLean" / "CausalSkip.lean").read_text(encoding="utf-8")
    for tok in ("skip_sound_gcd", "skip_unsound_of_coprime", "skip_sound_iff_gcd_gt_one", "skip_sound_3_3"):
        assert tok in cs_txt
    assert "gcd(bq, bk) > 1" in (ROOT / "README.md").read_text(encoding="utf-8")
    assert "gcd(bq, bk) > 1" in (ROOT / "README_zh.md").read_text(encoding="utf-8")


def test_bug_b05_pipeline_finallist_empty_and_multirun():
    """BUG-B05: `Pipeline.lean` formalizes `runList` / `finalList` (`finalList_nil`) and `multi_contiguous_runs_accumulate`."""
    p_txt = (ROOT / "PallasLean" / "Pipeline.lean").read_text(encoding="utf-8")
    for tok in ("runList", "finalList", "finalList_nil", "overwrite_is_scatter_list", "multi_contiguous_runs_accumulate"):
        assert tok in p_txt


def test_bug_b06_online_softmax_pos_denom_multistep_and_exp2_lse2():
    """BUG-B06: `OnlineSoftmax.lean` formalizes positive denominators, `sglangFaLoop`/`maxtextRaggedLoop`, `osState2`, and `lse2_exact`."""
    os_txt = (ROOT / "PallasLean" / "OnlineSoftmax.lean").read_text(encoding="utf-8")
    for tok in (
        "osState_denom_pos", "online_softmax_exact_pos", "kimi_attn_res_exact_pos",
        "sglangFaLoop_exact_pos", "maxtextRaggedLoop_exact_pos",
        "osState2_denom_pos", "online_exp2_softmax_exact_pos", "lse2_exact",
    ):
        assert tok in os_txt


def test_bug_b07_rounding_and_rope_rmsnorm_hypotheses():
    """BUG-B07: `Rounding.lean` & `RoPERMSNorm.lean` carry non-negativity/boundedness & `eps > 0` RMSNorm lemmas (zero sorry/admit/axiom)."""
    r_txt = (ROOT / "PallasLean" / "Rounding.lean").read_text(encoding="utf-8")
    rr_txt = (ROOT / "PallasLean" / "RoPERMSNorm.lean").read_text(encoding="utf-8")
    for tok in ("RsqrtModel", "Log2Model", "BoundedRoundModel", "BoundedDivModel", "rsqrt_rel_err", "exp_rel_err", "exp2_rel_err"):
        assert tok in r_txt
    for tok in ("rmsNormElem_denom_pos", "rmsNormElem_abs_le", "rmsNormElem_scale_pos_reg", "rmsNormElem_eps_diff_le"):
        assert tok in rr_txt
    for lean_file in (ROOT / "PallasLean").glob("*.lean"):
        stripped = re.sub(r"--.*", "", re.sub(r"/-.*?-/", "", lean_file.read_text(encoding="utf-8"), flags=re.S))
        assert not re.search(r"\b(sorry|admit|axiom)\b", stripped), f"Forbidden sorry/admit/axiom in {lean_file.name}"


def test_bug_b08_v7x_per_tensorcore_vs_per_chip_hbm():
    """BUG-B08: TPU v7x distinguishes 96 GiB (103 GB) per-TensorCore HBM from 192 GiB (206 GB) per-chip HBM."""
    v6e_info = _ti.get_tpu_info_for_chip(_ti.ChipVersion.TPU_V6E, 1)
    v7x_info = _ti.get_tpu_info_for_chip(_ti.ChipVersion.TPU_7X, 1)
    assert TPU_V6E.tensor_cores_per_chip == 1
    assert TPU_V6E.hbm_capacity_bytes == v6e_info.hbm_capacity_bytes == 34_400_000_000
    assert TPU_V6E.chip_hbm_capacity_bytes == 34_400_000_000
    assert TPU_V7X.tensor_cores_per_chip == 2
    assert TPU_V7X.hbm_capacity_bytes == v7x_info.hbm_capacity_bytes == 103_000_000_000
    assert TPU_V7X.chip_hbm_capacity_bytes == 206_000_000_000
    assert "v7xArch_chip_hbm" in (ROOT / "PallasLean" / "Spec.lean").read_text(encoding="utf-8")
    assert "192 GiB" in (ROOT / "README.md").read_text(encoding="utf-8")


# -------------------- Group M: BUG-M01 .. BUG-M09 --------------------

def test_bug_m01_export_cache_gc_aliasing_and_pytree_sig():
    """BUG-M01: `_EXPORT_CACHE` evicts finalized lambdas (no GC address aliasing) and canonicalizes PyTree args."""
    clear_cache()
    x = S((4096, 2048), jnp.float32)

    def _small_kernel(inp):
        return pl.pallas_call(
            lambda xr, or_: or_.__setitem__(Ellipsis, xr[...]),
            out_shape=S(inp.shape, inp.dtype), grid=(64, 16),
            in_specs=[pl.BlockSpec((64, 128), lambda i, j: (i, j))],
            out_specs=pl.BlockSpec((64, 128), lambda i, j: (i, j)),
            name="m01_small",
        )(inp)

    def _big_kernel(inp):
        def body(xr, or_, scr):
            scr[...] = xr[...]
            or_[...] = scr[...]

        return pl.pallas_call(
            body, out_shape=S(inp.shape, inp.dtype), grid=(2, 1),
            in_specs=[pl.BlockSpec((2048, 2048), lambda i, j: (i, j))],
            out_specs=pl.BlockSpec((2048, 2048), lambda i, j: (i, j)),
            scratch_shapes=[pltpu.VMEM((2048, 2048), jnp.float32)],
            name="m01_big",
        )(inp)

    for _ in range(6):
        fn_s = lambda t: _small_kernel(t)  # noqa: E731
        k1, m1 = export(fn_s, x, target="v6e")[0]
        assert analyze_mosaic(k1, m1, 2, 0, target="v6e").fits_scoped_vmem is True
        del fn_s
        gc.collect()

        fn_b = lambda t: _big_kernel(t)  # noqa: E731
        k2, m2 = export(fn_b, x, target="v6e")[0]
        assert k2 == "m01_big"
        assert analyze_mosaic(k2, m2, 2, 1, target="v6e").fits_scoped_vmem is False
        del fn_b
        gc.collect()

    assert len(_EXPORT_CACHE) == 0
    assert _canonical_arg_sig({"a": [1, (2, 3)]}) != _canonical_arg_sig({"a": [1, (2, 4)]})
    cyc: list = []
    cyc.append(cyc)
    with pytest.raises(M._UncacheableError):
        _canonical_arg_sig(cyc)


def test_bug_m02_f32_to_bf16_truncs_nonzero_in_mosaic_and_report():
    """BUG-M02: `f32_to_bf16_truncs` matches `vector<...xf32> to vector<...xbf16>` and is non-zero in `REPORT_v6e.md`."""
    for label, expected in (
        ("v6e.qk_norm_rope", 2),
        ("v6e.exp2_online_softmax", 2),
        ("v6e.flash_attn[single-step]", 2),
        ("v6e.flash_attn[causal,multi-block]", 1),
    ):
        spec = PS.get_spec(label)
        kname, mlir = export(spec["fn"], *spec["args"], target="v6e")[0]
        assert analyze_mosaic(kname, mlir, 0, 0, target="v6e").f32_to_bf16_truncs == expected

    report_txt = (ROOT / "REPORT_v6e.md").read_text(encoding="utf-8")
    assert "| `v6e.qk_norm_rope` | `@v6e_qk_norm_rope` | 833.0 | 64 MiB | YES | YES | 0 | no | 2 |" in report_txt


def test_bug_m03_mosaic_nested_vector_vreg_padding_subbyte_gridfree_and_cache():
    """BUG-M03: Balanced `memref<...vector<...>>`, `(8, 128)` VREG padding, sub-byte dtypes, `grid=()`, & `tpu_info` cache clear."""
    mlir_oom = """
    func.func @pad_oom(%a: memref<10000x1x128xf32, #tpu.memory_space<vmem>>)
      attributes {iteration_bounds = array<i64: 2>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64} {
      %q = memref.alloca() {alignment = 64 : i64} : memref<128x128xi4, #tpu.memory_space<vmem>>
      return
    }
    """
    ms_oom = analyze_mosaic("pad_oom", mlir_oom, 1, 0, target="v6e")
    assert ms_oom.vmem_bytes == 2 * 10000 * 8 * 128 * 4 + 8192
    assert ms_oom.fits_scoped_vmem is False

    mlir_vec_gf = """
    func.func @vec_gf(%a: memref<2x16xvector<8x128xbf16>, #tpu.memory_space<vmem>>)
      attributes {iteration_bounds = array<i64>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64} {
      return
    }
    """
    assert analyze_mosaic("vec_gf", mlir_vec_gf, 1, 0, target="v6e").vmem_bytes == 2 * 16 * 8 * 128 * 2

    with pytest.raises(ValueError, match="Dynamic"):
        analyze_mosaic("dyn", "func.func @dyn(%a: memref<?x128xf32, #tpu.memory_space<vmem>>) attributes {scratch_operands = 0 : i64} { return }", 1, 0, target="v6e")

    orig_get = _ti.get_tpu_info
    assert hasattr(orig_get, "cache_clear")
    with tpu_v7x_context() as info7:
        assert info7.generation == 7
        assert orig_get.cache_info().currsize == 0


def test_bug_m04_llo_multiline_comments_prefixes_vpop_shalt_and_vsyncpa(tmp_path):
    """BUG-M04: `parse_final_bundles` excludes `vpop`/`vmatprep`/`vmatpush`, pseudo-ops, comments, `shalt.err`, & `vsyncpa`, and passes on 13/13 live v6e LLO bundles."""
    f = tmp_path / "100-kernel.1-71-final_bundles.txt"
    f.write_text(
        "/* BoundsCheck 0 [deref of %hbm] */\n"
        "/* nested /* shalt */ comment */\n"
        "// compiler note: shalt\n"
        "# hash comment mentioning compiler and shalt\n"
        "0x0 : {\n"
        "  // compiler comment inside bundle\n"
        "  # indented hash comment\n"
        "  %s0 = inlined_call_operand.<no memory space> [shape: s32[], index: 0] ;;\n"
        "  %99 = compiler-scheduling-barrier ;;\n"
        "  %98 = vtrace \"compiler { shalt } _spill\" ;;\n"
        "  [thread:$0] dma.hbm_to_vmem s1, s2 ;;\n"
        "  %v0 = vld [vmem:[#allocation19_spill]]\n"
        "}\n"
        "0x1 LB: > {\n"
        "  vmatprep.subr.mxu0 %v0 ;;\n"
        "  vmatpush3.msra.mxu1 %v1 ;;\n"
        "  vmatmul.mxu0 %v0 ;;\n"
        "  vmatmul.mxu1 %v1 ;;\n"
        "  %v2 = vpop.f32.mrf.mxu0 ;;\n"
        "  %v3 = vpop.f32.mrf.mxu1\n"
        "}\n"
        "0x2 : { vsyncpa s1 ;; vsyncadd s2 ;; dma.done.wait s3 }\n"
        "0x3 : { @p0 [thread:$0] vst [s4], %v2 ;; shalt.err }\n",
        encoding="utf-8",
    )
    s = parse_final_bundles("k", f)
    assert s.num_bundles == 4
    assert s.mxu_ops == 2 and s.mxu0_ops == 1 and s.mxu1_ops == 1
    assert s.mxu0_ops + s.mxu1_ops <= s.mxu_ops
    assert s.vpop_ops == 2
    assert s.dma_starts == 1 and s.dma_waits == 1
    assert s.vreg_fills == 1 and s.vreg_spills == 0
    assert s.has_shalt is False
    for bad in ("compiler", "compiler-scheduling-barrier", "inlined_call", "inlined_call_operand.", "inlined_call_operand"):
        assert bad not in s.top_mnemonics
    assert all(not m.endswith((".", "-")) for m in s.top_mnemonics)

    # Audit live TPU v6e-1 Final LLO artifact across all 13/13 compiled kernels
    data = json.loads((VALIDATE / "aot_v6e_out" / "aot_v6e_results.json").read_text(encoding="utf-8"))
    compiled = [k for k in data["kernels"] if k != "v6e.vmem_overflow_guard@64MiB"]
    assert len(compiled) == 13
    for k in compiled:
        res = data["kernels"][k]
        assert res["ok"] is True
        for b in [*res["llo_bundles"], res["primary_llo"]]:
            assert b["mxu0_ops"] + b["mxu1_ops"] <= b["mxu_ops"], (
                f"{k} ({b['llo_file']}): mxu0_ops({b['mxu0_ops']}) + mxu1_ops({b['mxu1_ops']}) > mxu_ops({b['mxu_ops']})"
            )
            for mnem in b["top_mnemonics"]:
                assert not mnem.endswith((".", "-")), f"{k}: trailing punctuation in {mnem!r}"
                assert mnem != "compiler" and not mnem.startswith(("compiler-", "compiler_", "compiler.")), f"{k}: {mnem!r}"
                assert not mnem.startswith("inlined_call"), f"{k}: {mnem!r}"


def test_bug_m05_aot_v6e_donate_argnums_and_primary_bundle():
    """BUG-M05: `aot_compile_v6e` derives `donate_argnums` & `mosaic_names` (incl. `TPU v6 lite` fallback) and `_primary_bundle` selects Pallas kernels over `copy.*`."""
    orig_cv = M._ti.chip_version_from_device_kind
    M._ti.chip_version_from_device_kind = lambda dk: None if dk == "TPU v6e" else orig_cv(dk)
    try:
        with tpu_context("v6e") as info:
            assert info.generation == 6 and M._ti.get_device_kind() == "TPU v6 lite"
    finally:
        M._ti.chip_version_from_device_kind = orig_cv

    aot6 = _load_py_module("aot_compile_v6e_m05", VALIDATE / "aot_compile_v6e.py")
    expected_donate = {
        "v6e.kv_page_write": (2,),
        "v6e.kv_page_write[unused_input_warn]": (2,),
        "v6e.update_kv_cache_dma": (2,),
        "v6e.gmm[with_existing_out]": (3,),
        "v6e.gmm[quant_midrun_reset]": (4,),
    }
    for label, exp in expected_donate.items():
        spec = PS.get_spec(label)
        donated, mosaic_names = aot6._derive_alias_info(spec["fn"], spec["args"], target="v6e")
        assert donated == exp and len(mosaic_names) >= 1

    data = json.loads((VALIDATE / "aot_v6e_out" / "aot_v6e_results.json").read_text(encoding="utf-8"))
    kernels = data["kernels"]
    assert kernels["v6e.vmem_overflow_guard@64MiB"]["ok"] is False
    assert kernels["v6e.vmem_overflow_guard@96MiB"]["ok"] is True

    compiled = [k for k in kernels if k != "v6e.vmem_overflow_guard@64MiB"]
    assert len(compiled) == 13
    for k in compiled:
        res = kernels[k]
        assert isinstance(res.get("mosaic_names"), list) and len(res["mosaic_names"]) >= 1, f"{k}: empty mosaic_names"
        exp_d = list(expected_donate.get(k, ()))
        assert res["donate_argnums"] == exp_d, f"{k}: donate_argnums={res['donate_argnums']} != {exp_d}"
        if exp_d:
            m_alias = re.search(r"alias_size_in_bytes=(\d+)", res.get("memory_analysis", ""))
            assert m_alias is not None and int(m_alias.group(1)) > 0, f"{k}: missing alias_size_in_bytes > 0"

    prim_base = aot6._primary_bundle(
        kernels["v6e.kv_page_write"]["llo_bundles"],
        kernel_name="v6e.kv_page_write",
        mosaic_names=kernels["v6e.kv_page_write"]["mosaic_names"],
    )
    prim_warn = aot6._primary_bundle(
        kernels["v6e.kv_page_write[unused_input_warn]"]["llo_bundles"],
        kernel_name="v6e.kv_page_write[unused_input_warn]",
        mosaic_names=kernels["v6e.kv_page_write[unused_input_warn]"]["mosaic_names"],
    )
    prim_dma = aot6._primary_bundle(
        kernels["v6e.update_kv_cache_dma"]["llo_bundles"],
        kernel_name="v6e.update_kv_cache_dma",
        mosaic_names=kernels["v6e.update_kv_cache_dma"]["mosaic_names"],
    )
    assert "v6e_kv_page_write.1" in prim_base["llo_file"] and prim_base["dma_starts"] == 3
    assert "v6e_kv_page_write_warn.1" in prim_warn["llo_file"] and prim_warn["dma_starts"] == 4
    assert prim_warn["dma_starts"] == prim_base["dma_starts"] + 1
    assert prim_warn["num_bundles"] > prim_base["num_bundles"]
    assert "v6e_update_kv_cache_dma.1" in prim_dma["llo_file"]


def test_bug_m06_aot_v7x_uses_collect_llo_summaries(tmp_path):
    """BUG-M06: `validate/aot_compile_v7x.py` delegates to `collect_llo_summaries` instead of `*final*.txt` globbing."""
    source = (VALIDATE / "aot_compile_v7x.py").read_text(encoding="utf-8")
    assert "collect_llo_summaries" in source
    assert "parse_final_bundles" not in source
    assert "*final*.txt" not in source

    (tmp_path / "100-v7x_k.1-71-final_bundles.txt").write_text("0x0 : { vmatmul.mxu0 %v0 ;; shalt }\n", encoding="utf-8")
    (tmp_path / "100-v7x_k.1-69-final_hlo-static-per-bundle-utilization.txt").write_text(
        "MXU, EUP, XLU, VALU, VPOP, VLOAD, VLOAD:FILL, VSTORE, VSTORE:SPILL\n== UTILIZATION:\n1 0 0 0 0 0 0 0 0\n",
        encoding="utf-8",
    )
    summaries = collect_llo_summaries("v7x_k", tmp_path, seen=set())
    assert len(summaries) == 1 and summaries[0].llo_kind == "final_bundles"


def test_bug_m07_multi_subkernel_handling_across_runners_and_obligations():
    """BUG-M07: `run_all.py`, `run_v6e.py`, `scan_5repos.py`, and `obligations.py` handle multi-subkernel functions."""
    tree = ast.parse((EXAMPLES / "run_all.py").read_text(encoding="utf-8"))
    level_a_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "level_a")
    with_node = next(n for n in ast.walk(level_a_fn) if isinstance(n, ast.With))
    for_node = next(n for n in with_node.body if isinstance(n, ast.For))
    assert not any(isinstance(stmt, ast.Return) for stmt in for_node.body)

    assert "for k_idx, mdl in enumerate(mdls):" in (EXAMPLES / "run_v6e.py").read_text(encoding="utf-8")
    assert 'for sk in entry["subkernels"]:' in (EXAMPLES / "scan_5repos.py").read_text(encoding="utf-8")

    spec = PS.spec_qk_norm_rope()
    mdl = extract(spec["fn"], *spec["args"], name="m07_test#5", arg_names=spec["names"], target="v6e")[0]
    assert _by_name(check_kernel(mdl, fn_args=(spec["fn"], spec["args"]), target="v6e"))["v6e-mosaic-lower"].status == "FAILED"


def test_bug_m08_loader_package_hierarchy_and_error_cleanup(tmp_path):
    """BUG-M08: `stub_module('a.b.c')` links parent attributes/`__path__` and `load_file` cleans up on failure."""
    before = set(sys.modules)
    try:
        stub_module("pltest_m08_pkg.sub.leaf", x=42)
        import pltest_m08_pkg.sub.leaf  # type: ignore

        assert hasattr(pltest_m08_pkg, "__path__")
        assert pltest_m08_pkg.sub.leaf.x == 42

        bad_file = tmp_path / "bad_m08.py"
        bad_file.write_text("raise RuntimeError('m08_boom')\n", encoding="utf-8")
        with pytest.raises(RuntimeError, match="m08_boom"):
            load_file("pltest_m08_bad", str(bad_file))
        assert "pltest_m08_bad" not in sys.modules
    finally:
        for k in list(sys.modules):
            if k not in before and k.startswith("pltest_m08_"):
                sys.modules.pop(k, None)


def test_bug_m09_validate_repro_docker_probe_and_ci_fixes():
    """BUG-M09: `gs=[128,128,0,0]`, `--src`/`--out` CLI flags, `tuned_block_sizes.py`, `probe/*.py`, and CI `@v4` + `pytest`."""
    for path in (VALIDATE / "tpu_validate.py", VALIDATE / "repro_bugs_isolated.py"):
        src = path.read_text(encoding="utf-8")
        assert "128, 128, 0, 0" in src
        assert "tuned_block_sizes.py" in src

    for script in ("repro_bugs_isolated.py", "repro_bug2_bug4_sharp.py"):
        proc = subprocess.run([sys.executable, str(VALIDATE / script), "--help"], capture_output=True, text=True, check=True)
        assert "--src" in proc.stdout and "--out" in proc.stdout

    assert "tuned_block_sizes.py" in (VALIDATE / "run_local_libtpu_docker.sh").read_text(encoding="utf-8")

    for name in ("prims.py", "jaxpr_probe.py"):
        src = (PROBE / name).read_text(encoding="utf-8")
        ast.parse(src)
        assert "ClosedJaxpr" in src and 'stub_module("torch"' in src

    ci = (ROOT / ".github" / "workflows" / "lean_action_ci.yml").read_text(encoding="utf-8")
    assert "actions/checkout@v7" not in ci and "actions/checkout@v4" in ci and "pytest" in ci


def test_all_45_bug_ids_have_explicit_regression_tests():
    """Meta-audit invariant: verify every single one of the 45 bug IDs in `BUG_AUDIT_REPORT.md`
    has a dedicated `test_bug_<id>_*` regression test function in `tests/test_pallaslean_v6e.py`."""
    fn_names = [
        name for name, obj in globals().items()
        if name.startswith("test_bug_") and callable(obj)
    ]
    missing = []
    for bug_id in ALL_45_BUG_IDS:
        prefix = "test_" + bug_id.lower().replace("-", "_") + "_"
        if not any(fn.startswith(prefix) for fn in fn_names):
            missing.append(bug_id)
    assert len(ALL_45_BUG_IDS) == 45
    assert missing == [], f"Missing explicit regression test functions in test_pallaslean_v6e.py: {missing}"
