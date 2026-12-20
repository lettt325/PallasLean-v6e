"""Comprehensive regression tests for all 18 Lean 4 & Level D round-off bugs
(BUG-D01..BUG-D10 and BUG-B01..BUG-B08).
"""
from __future__ import annotations

from fractions import Fraction as Fr
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
from jax import lax
import jax.numpy as jnp
from jax.experimental import pallas as pl
import pytest

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
if str(FRONTEND) not in sys.path:
    sys.path.insert(0, str(FRONTEND))

from tpuverify.cert_gen import generate_certificates_lean  # noqa: E402
from tpuverify.extract import extract  # noqa: E402
from tpuverify.roundoff import (  # noqa: E402
    DEFAULT_EXP_UE,
    ETA,
    U,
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


# ============================================================================
# BUG-D01: Implicit MXU BF16 truncation (Precision.DEFAULT) & dtype_chain
# ============================================================================

def test_bug_d01_dtype_chain_implicit_mxu_bf16_and_counterexamples():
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
            return pl.pallas_call(
                _kern,
                out_shape=jax.ShapeDtypeStruct((8, 128), jnp.float32),
            )(q, k, v)
        return _fn

    q = jax.ShapeDtypeStruct((8, 128), jnp.float32)
    k = jax.ShapeDtypeStruct((16, 128), jnp.bfloat16)
    v = jax.ShapeDtypeStruct((16, 128), jnp.bfloat16)

    mdl_def = extract(_make_attn_kernel(lax.Precision.DEFAULT), q, k, v, name="d01_def")[0]
    dc_def = dtype_chain(mdl_def)
    assert len(dc_def["implicit_mxu_bf16"]) == 4  # q, k, p, v all f32 -> bf16 on DEFAULT
    assert dc_def["q_cast"] == "bfloat16"
    assert dc_def["k_cast"] == "bfloat16"
    assert dc_def["p_cast"] == "bfloat16"
    assert dc_def["v_cast"] == "bfloat16"
    assert dc_def["qk_precision"] == "default"
    assert dc_def["pv_precision"] == "default"
    assert dc_def["out_dtype"] == "float32"

    mdl_high = extract(_make_attn_kernel(lax.Precision.HIGH), q, k, v, name="d01_high")[0]
    dc_high = dtype_chain(mdl_high)
    assert dc_high["implicit_mxu_bf16"] == []
    assert dc_high["q_cast"] == "bf16x3"
    assert dc_high["p_cast"] == "bf16x3"
    assert dc_high["qk_precision"] == "high"

    mdl_hi = extract(_make_attn_kernel(lax.Precision.HIGHEST), q, k, v, name="d01_hi")[0]
    dc_hi = dtype_chain(mdl_hi)
    assert dc_hi["implicit_mxu_bf16"] == []
    assert dc_hi["q_cast"] == "float32"
    assert dc_hi["p_cast"] == "float32"
    assert dc_hi["qk_precision"] == "highest"
    assert dc_hi["pv_precision"] == "highest"

    cal = load_v6e_calibration(ROOT / "validate" / "results_v6e.json")
    em, dm = cal["exp_model"], cal["div_model"]

    # Counterexample 1: ragged_mqa (Precision.DEFAULT) measured err = 0.03101127
    sh_rm_def = AttnShape(
        4096, 128, Fr(1, 8), Fr(1), Fr(1), Fr(1),
        "bfloat16", "float32",
        q_cast="bfloat16", k_cast="bfloat16", v_cast="bfloat16",
        q_in_dtype="float32", k_in_dtype="float32", v_in_dtype="float32",
        qk_precision="default", pv_precision="default",
    )
    r_rm_def = online_normalized(sh_rm_def, em, 16, 256, div_model=dm)
    assert r_rm_def["eps_abs"] > Fr(3101127, 10**8)
    assert r_rm_def["eps_abs"] > Fr(1, 1000)  # catches spec_tol violation!

    # Counterexample 1 with Precision.HIGHEST passes <= 1/1000
    sh_rm_hi = AttnShape(
        4096, 128, Fr(1, 8), Fr(1), Fr(1), Fr(1),
        "float32", "float32",
        q_cast="float32", k_cast="float32", v_cast="float32",
        q_in_dtype="float32", k_in_dtype="float32", v_in_dtype="float32",
        qk_precision="highest", pv_precision="highest",
    )
    r_rm_hi = online_normalized(sh_rm_hi, em, 16, 256, div_model=dm)
    assert r_rm_hi["eps_abs"] <= Fr(1, 1000)

    # Counterexample 2: flash_attn causal multi-block (Precision.DEFAULT) measured err = 0.005825
    sh_fa_def = AttnShape(
        512, 128, Fr(1), Fr(1), Fr(1), Fr(1, 8),
        "bfloat16", "bfloat16",
        q_cast="bfloat16", k_cast="bfloat16", v_cast="bfloat16",
        q_in_dtype="bfloat16", k_in_dtype="bfloat16", v_in_dtype="float32",
        qk_precision="default", pv_precision="default",
    )
    r_fa_def = online_normalized(sh_fa_def, em, 4, 128, div_model=dm)
    assert r_fa_def["eps_abs"] > Fr(5825, 10**6)


# ============================================================================
# BUG-D02: qk_norm_rope_roundoff
# ============================================================================

def test_bug_d02_qk_norm_rope_roundoff():
    # Backward-compatible checks
    r_bf16 = qk_norm_rope_roundoff(128, Fr(1), Fr(1), Fr(1), "bfloat16")
    assert r_bf16["eps_abs"] <= Fr(1, 50)

    # Captures bf16 cos_sin quantization even when out_dtype == "float32" (> 0.003751)
    r_f32 = qk_norm_rope_roundoff(128, Fr(1), Fr(1), Fr(1), "float32")
    assert r_f32["eps_abs"] > Fr(3751, 10**6)

    # Realistic min_rms = 1/2 stays <= 1/25
    r_half = qk_norm_rope_roundoff(128, Fr(1), Fr(1), Fr(1, 2), "bfloat16")
    assert r_half["eps_abs"] <= Fr(1, 25)

    # rsqrt_u is actively used (not dead!)
    r_rsq_lo = qk_norm_rope_roundoff(128, Fr(1), Fr(1), Fr(1), "float32", cs_dtype=None, rsqrt_u=Fr(1, 2**24))
    r_rsq_hi = qk_norm_rope_roundoff(128, Fr(1), Fr(1), Fr(1), "float32", cs_dtype=None, rsqrt_u=Fr(1, 2**16))
    assert r_rsq_hi["eps_abs"] > r_rsq_lo["eps_abs"]

    # eps is actively accounted for (fl32(1e-6) != 1e-6)
    r_eps0 = qk_norm_rope_roundoff(128, Fr(1, 1000), Fr(1), Fr(1, 1000), "float32", cs_dtype=None, eps=Fr(0))
    r_eps = qk_norm_rope_roundoff(128, Fr(1, 1000), Fr(1), Fr(1, 1000), "float32", cs_dtype=None, eps=Fr(1, 1_000_000))
    assert r_eps["terms"]["rho_denom"] != r_eps0["terms"]["rho_denom"]

    # Invalid inputs rejected
    for kwargs in [
        dict(hd=0, x_abs=Fr(1), w_abs=Fr(1), min_rms=Fr(1)),
        dict(hd=128, x_abs=Fr(1), w_abs=Fr(1), min_rms=Fr(0)),
        dict(hd=128, x_abs=Fr(1), w_abs=Fr(1), min_rms=Fr(1), eps=Fr(-1)),
        dict(hd=128, x_abs=Fr(1), w_abs=Fr(1), min_rms=Fr(1), rsqrt_u=Fr(-1)),
    ]:
        with pytest.raises(ValueError):
            qk_norm_rope_roundoff(**kwargs)


# ============================================================================
# BUG-D03: rho_l / rho_L >= 1 raises ValueError; cert_gen rejects negatives
# ============================================================================

def test_bug_d03_unchecked_rho_and_negative_certs():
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
    with pytest.raises(ValueError):
        generate_certificates_lean([], [{"kernel": "k", "eps_frac": Fr(0), "mask_frac": Fr(-1, 10), "tol_frac": Fr(1)}], [])


# ============================================================================
# BUG-D04: exp_rel / exp2_rel domain checks & active etae / etae2 propagation
# ============================================================================

def test_bug_d04_exp_domain_and_etae_propagation():
    with pytest.raises(ValueError):
        exp_rel(Fr(2), ExpModel(Fr(0), Fr(0)))
    with pytest.raises(ValueError):
        exp_rel(Fr(-1, 10), ExpModel(Fr(0), Fr(0)))
    with pytest.raises(ValueError):
        exp2_rel(Fr(2), Exp2Model(Fr(0), Fr(0)))
    with pytest.raises(ValueError):
        exp_rel(Fr(1, 10), ExpModel(Fr(-1, 100), Fr(0)))
    with pytest.raises(ValueError):
        exp2_rel(Fr(1, 10), Exp2Model(Fr(0), Fr(-1, 100)))

    sh = AttnShape(16, 8, Fr(1, 2), Fr(1, 2), Fr(1), Fr(1, 8), "bfloat16", "float32")
    em0 = ExpModel(ue=Fr(0), etae=Fr(0))
    em1 = ExpModel(ue=Fr(0), etae=Fr(1, 10000))
    assert softmax_then_pv(sh, em1)["eps_abs"] > softmax_then_pv(sh, em0)["eps_abs"]
    assert online_normalized(sh, em1, 2, 8)["eps_abs"] > online_normalized(sh, em0, 2, 8)["eps_abs"]

    em2_0 = Exp2Model(ue2=Fr(0), etae2=Fr(0))
    em2_1 = Exp2Model(ue2=Fr(0), etae2=Fr(1, 10000))
    assert online_exp2_normalized(sh, em2_1, 2, 8)["eps_abs"] > online_exp2_normalized(sh, em2_0, 2, 8)["eps_abs"]


# ============================================================================
# BUG-D05: bf16 * bf16 FTZ leaf underflow
# ============================================================================

def test_bug_d05_bf16_ftz_leaf_underflow():
    # Counterexample: a = (255/256)*2^-63, b = 2^-63 -> exact sum = 127.5 * 2^-126, FTZ gives 0.0
    r = gmm_roundoff(128, 1, Fr(2) ** -63, Fr(2) ** -63)
    assert r["eps_abs"] > Fr(255, 2) * (Fr(2) ** -126)

    # _score_err also includes head_dim * ETA["float32"] leaf FTZ underflow
    sh = AttnShape(16, 128, Fr(2) ** -63, Fr(2) ** -63, Fr(1), Fr(1), "bfloat16", "float32")
    e_s, _ = _score_err(sh)
    assert e_s >= 128 * ETA["float32"]


# ============================================================================
# BUG-D06: fl32(scale) / fl32(scale * LOG2E) representation error & s_comp_abs
# ============================================================================

def test_bug_d06_scale_rep_err_and_s_comp_abs():
    sh_exact = AttnShape(16, 128, Fr(1), Fr(1), Fr(1), Fr(1, 8), "bfloat16", "float32")
    sh_nonpow2 = AttnShape(16, 128, Fr(1), Fr(1), Fr(1), Fr(1, 3), "bfloat16", "float32")
    e_s1, s_comp1 = _score_err(sh_exact)
    e_s2, s_comp2 = _score_err(sh_nonpow2)
    assert s_comp1 > Fr(1, 8) * 128
    assert s_comp2 > Fr(1, 3) * 128
    # Non-power-of-2 scale carries nonzero |fl32(1/3) - 1/3| error
    assert e_s2 - Fr(1, 3) * (e_s1 * 8) > 0


# ============================================================================
# BUG-D07 & BUG-D08: separated FTZ, DivModel, p_cast, cross terms, LSE, quant GMM
# ============================================================================

def test_bug_d07_and_d08():
    em = ExpModel(ue=Fr(1, 125_000), etae=ETA["float32"])
    # BUG-D07: v_abs = 2^-126 must NOT shrink additive FTZ floor below 0.5 * 2^-126
    sh_tiny = AttnShape(2, 1, Fr(1), Fr(1), Fr(2) ** -126, Fr(1, 8), "bfloat16", "float32")
    r_tiny = softmax_then_pv(sh_tiny, em)
    assert r_tiny["eps_abs"] >= Fr(1, 2) * (Fr(2) ** -126)

    # DivModel actively impacts softmax_then_pv and online_normalized
    sh = AttnShape(32, 16, Fr(1), Fr(1), Fr(1), Fr(1, 8), "float32", "float32")
    dm_lo = DivModel(u_div=Fr(1, 2**24), eta=ETA["float32"])
    dm_hi = DivModel(u_div=Fr(1, 2**16), eta=ETA["float32"])
    assert softmax_then_pv(sh, em, dm_hi)["eps_abs"] > softmax_then_pv(sh, em, dm_lo)["eps_abs"]
    assert online_normalized(sh, em, 2, 16, dm_hi)["eps_abs"] > online_normalized(sh, em, 2, 16, dm_lo)["eps_abs"]

    # online_normalized respects p_cast="bfloat16" vs "float32"
    sh_bf = sh._replace(p_cast="bfloat16")
    assert online_normalized(sh_bf, em, 2, 16, dm_lo)["eps_abs"] > online_normalized(sh, em, 2, 16, dm_lo)["eps_abs"]

    # Multi-block FTZ adds per block (not once)
    em_zero = ExpModel(ue=Fr(0), etae=Fr(0))
    r1 = online_normalized(sh, em_zero, 1, 16, dm_lo)
    r4 = online_normalized(sh, em_zero, 4, 16, dm_lo)
    assert r4["terms"]["e_L_add"] > 4 * r1["terms"]["e_L_add"]

    # online_exp2_normalized returns lse_eps_abs and strictly includes mul rounding (u32)
    em2 = Exp2Model(ue2=Fr(1, 2**21), etae2=ETA["float32"])
    r_e2 = online_exp2_normalized(sh_bf._replace(out_dtype="bfloat16"), em2, 2, 16, div_model=dm_lo)
    assert "lse_eps_abs" in r_e2 and r_e2["lse_eps_abs"] > 0

    # quant_gmm_roundoff strictly exceeds unscaled gmm_roundoff for num_q_blocks >= 2
    r_g = gmm_roundoff(256, 2, Fr(1), Fr(1, 16), "float32")
    r_qg = quant_gmm_roundoff(256, 2, 2, Fr(1), Fr(1, 16), scale_abs=Fr(1), existing_abs=Fr(1), out_dtype="float32")
    assert r_qg["eps_abs"] > r_g["eps_abs"]


# ============================================================================
# BUG-D09: Uncalibrated fallback & nested results_v6e1.json schema
# ============================================================================

def test_bug_d09_calibration_fallback_and_nested_schema(tmp_path):
    empty = tmp_path / "empty.json"
    empty.write_text("{}", encoding="utf-8")
    cal_fb = load_v6e_calibration(empty)
    assert cal_fb["exp_model"].ue == DEFAULT_EXP_UE
    assert cal_fb["exp_model"].ue >= Fr(8, 10**6)  # > 2 * 3.8543e-6

    cal_main = load_v6e_calibration(ROOT / "validate" / "results_v6e.json")
    cal_nested = load_v6e_calibration(ROOT / "validate" / "results_v6e1.json")
    assert cal_nested["exp_model"].ue == cal_main["exp_model"].ue
    assert cal_nested["exp_model"].ue > Fr(77, 10**7)
    assert cal_nested["exp2_model"].ue2 == cal_main["exp2_model"].ue2
    assert cal_nested["div_model"].u_div == cal_main["div_model"].u_div
    assert cal_nested["device_kind"] == "TPU v6 lite"


# ============================================================================
# BUG-D10: finite_mask_error
# ============================================================================

def test_bug_d10_finite_mask_error():
    m_e = finite_mask_error(512, Fr(16), Fr(1), base2=False)
    assert m_e == 2 * Fr(1) * 512 * (Fr(3) ** 32) / (1 + Fr(238 * 10**36))
    assert m_e > 0

    m_2 = finite_mask_error(512, Fr(33, 2), Fr(2), base2=True)
    assert m_2 == 2 * Fr(2) * 512 * (Fr(2) ** 33) / (1 + Fr(238 * 10**36) / 2)
    assert m_2 > 0

    with pytest.raises(ValueError):
        finite_mask_error(0, Fr(1), Fr(1))
    with pytest.raises(ValueError):
        finite_mask_error(16, Fr(1), Fr(1), mask_abs=Fr(0))


# ============================================================================
# BUG-B01, BUG-B02, BUG-B03: Certificate generation soundness & Lean check
# ============================================================================

def test_bug_b01_b02_b03_cert_gen_and_lean_typecheck(tmp_path):
    em = ExpModel(ue=Fr(1, 125_000), etae=ETA["float32"])
    em2 = Exp2Model(ue2=Fr(1, 2**21), etae2=ETA["float32"])
    dm = DivModel(u_div=Fr(1, 2**23), eta=ETA["float32"])

    r_e2 = online_exp2_normalized(
        AttnShape(512, 128, Fr(1), Fr(1), Fr(1), Fr(1, 8), "bfloat16", "bfloat16"),
        em2, 4, 128, div_model=dm,
    )
    r_gmm = gmm_roundoff(256, 2, Fr(1), Fr(1, 16), "float32")
    r_qkr = qk_norm_rope_roundoff(128, Fr(1), Fr(1), Fr(1, 2), "bfloat16")
    mask_e2 = finite_mask_error(512, Fr(24), Fr(1), base2=True)

    results = [
        {"kernel": "v6e.exp2_online_softmax", "name": "v6e-vmem-budget", "status": "PROVED"},
        {"kernel": "v6e.exp2_online_softmax", "name": "C:step", "status": "PROVED"},
        {"kernel": "v6e.update_kv_cache_dma", "name": "dma-bounds", "status": "PROVED"},
        {"kernel": "v6e.gmm[with_existing_out]", "name": "C:gmm-step", "status": "PROVED"},
        {"kernel": "v6e.qk_norm_rope", "name": "C:rmsnorm-rope-exact", "status": "PROVED"},
        # Attention kernel WITHOUT Level C must NOT receive positive tol_cert / satisfies_cert!
        {"kernel": "v6e.flash_attn[single-step]", "name": "v6e-vmem-budget", "status": "PROVED"},
        # Negative bug kernels MUST NOT receive positive certs; emit refute_* instead!
        {"kernel": "v6e.flash_attn[causal,odd_block_q=129]", "name": "C:skip-sound", "status": "FAILED"},
        {"kernel": "v6e.gmm[quant_midrun_reset]", "name": "no-midrun-reset[out]", "status": "FAILED"},
        {"kernel": "v6e.gmm[no_existing_out]", "name": "init-at-start[out]", "status": "FAILED"},
        {"kernel": "v6e.vmem_overflow_guard", "name": "v6e-vmem-budget", "status": "FAILED"},
    ]
    mosaic = [
        {"kernel": "v6e.exp2_online_softmax", "vmem_bytes": 589824, "smem_bytes": 0},
        {"kernel": "v6e.update_kv_cache_dma", "vmem_bytes": 32768, "smem_bytes": 32},
        {"kernel": "v6e.flash_attn[causal,odd_block_q=129]", "vmem_bytes": 461312, "smem_bytes": 0},
        {"kernel": "v6e.vmem_overflow_guard", "vmem_bytes": 83886080, "smem_bytes": 0},
    ]
    level_d = [
        {
            "kernel": "v6e.exp2_online_softmax",
            "eps_frac": r_e2["eps_abs"],
            "mask_frac": mask_e2,
            "tol_frac": Fr(1, 50),
            "cert_model": r_e2["cert_model"],
        },
        {
            "kernel": "v6e.gmm[with_existing_out]",
            "eps_frac": r_gmm["eps_abs"],
            "tol_frac": Fr(1, 5000),
            "cert_model": r_gmm["cert_model"],
        },
        {
            "kernel": "v6e.qk_norm_rope",
            "eps_frac": r_qkr["eps_abs"],
            "tol_frac": Fr(1, 25),
            "cert_model": r_qkr["cert_model"],
        },
        {
            "kernel": "v6e.flash_attn[single-step]",
            "eps_frac": softmax_then_pv(
                AttnShape(1024, 128, Fr(1), Fr(1), Fr(1), Fr(1, 8), "bfloat16", "bfloat16"), em, dm
            )["eps_abs"],
            "tol_frac": Fr(1, 100),
        },
    ]

    lean = generate_certificates_lean(results, level_d, mosaic, target="v6e")

    # BUG-B02 assertions
    assert "v6e_mem_cert_v6e_flash_attn_causal_odd_block_q_129" not in lean
    assert "v6e_mem_cert_v6e_vmem_overflow_guard" not in lean
    assert "tol_cert_v6e_flash_attn_single_step" not in lean
    assert "satisfies_cert_v6e_flash_attn_single_step" not in lean
    assert "refute_v6e_flash_attn_causal_odd_block_q_129" in lean
    assert "refute_v6e_gmm_quant_midrun_reset" in lean
    assert "refute_v6e_gmm_no_existing_out" in lean

    # BUG-B03 assertions: no external sglang/maxtext or absent kimi_attn_res_decode
    assert "cert_sglang_" not in lean
    assert "cert_maxtext_" not in lean
    assert "kimi_attn_res_decode" not in lean
    assert "cert_v6e_exp2_online_softmax_exp2_exact" in lean
    assert "cert_v6e_exp2_online_softmax_lse2_exact" in lean
    assert "cert_v6e_update_kv_cache_dma_scatter_list" in lean

    # BUG-B01 assertions: KernelSpec, SatisfiesSpec, concrete round_cert_*, zero dead _hue/_heta/_hud/_hed
    assert "def kernel_spec_v6e_exp2_online_softmax" in lean
    assert "theorem round_cert_v6e_exp2_online_softmax" in lean
    assert "theorem round_cert_v6e_gmm_with_existing_out" in lean
    assert "theorem round_cert_v6e_qk_norm_rope" in lean
    assert "theorem satisfies_cert_v6e_exp2_online_softmax" in lean
    assert "satisfiesSpec_of_triangle" in lean
    assert "theorem exp2_model_sound_v6e_exp2_online_softmax" in lean
    assert "theorem div_model_sound_v6e_exp2_online_softmax" in lean
    assert "theorem mask_cert_v6e_exp2_online_softmax" in lean
    assert "theorem gmm_tile_sound_v6e_gmm_with_existing_out" in lean
    assert "theorem rmsnorm_elem_sound_v6e_qk_norm_rope" in lean
    for dead_tok in ("_hue", "_heta", "_hud", "_hed"):
        assert dead_tok not in lean, f"Dead unused hypothesis {dead_tok} remained in certificate"

    # Actually type-check generated Lean 4 certificates!
    _run_lean_check(lean, tmp_path, "GenCertificates.lean")


def _run_lean_expect_fail(code: str, tmp_path: Path, name: str) -> None:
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
        f"VACUOUS CERTIFICATE BUG: Lean 4 accepted forged zero/unsound bound in {name}!\n"
        f"Code:\n{code}"
    )


def test_bug_b01_non_vacuity_forged_zero_eps_rejected_by_lean(tmp_path):
    """BUG-B01 Anti-Vacuity: Passing `eps_frac = Fr(0)` for EACH of the 6 Level D kernels
    (with `cert_model`) into `generate_certificates_lean` MUST fail `lake env lean` (`returncode != 0`).
    """
    cal = load_v6e_calibration(ROOT / "validate" / "results_v6e.json")
    em, em2, dm, rsqrt_u = cal["exp_model"], cal["exp2_model"], cal["div_model"], cal["rsqrt_u"]

    r_ss = softmax_then_pv(
        AttnShape(1024, 128, Fr(1), Fr(1), Fr(1), Fr(1, 8), "bfloat16", "bfloat16"),
        em, div_model=dm,
    )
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
    r_qkr = qk_norm_rope_roundoff(
        128, Fr(1), Fr(1), Fr(1, 2), "bfloat16",
        eps=Fr(1, 1_000_000), rsqrt_u=rsqrt_u, cs_abs=Fr(1), cs_dtype="bfloat16",
    )
    r_gmm = gmm_roundoff(256, 2, Fr(1), Fr(1, 16), "float32")
    r_e2 = online_exp2_normalized(
        AttnShape(512, 128, Fr(1), Fr(1), Fr(1), Fr(1, 8), "bfloat16", "bfloat16"),
        em2, 4, 128, div_model=dm,
    )

    six_kernels = [
        (
            "v6e.flash_attn[single-step]",
            "C:single-step-attn",
            dict(
                kernel="v6e.flash_attn[single-step]",
                eps_frac=r_ss["eps_abs"],
                mask_frac=Fr(0),
                tol_frac=Fr(1, 100),
                cert_model=r_ss["cert_model"],
            ),
        ),
        (
            "v6e.flash_attn[causal,multi-block]",
            "C:step",
            dict(
                kernel="v6e.flash_attn[causal,multi-block]",
                eps_frac=r_mb["eps_abs"],
                mask_frac=finite_mask_error(512, Fr(16), Fr(1), base2=False),
                s_abs=Fr(16),
                tol_frac=Fr(1, 100),
                cert_model=r_mb["cert_model"],
            ),
        ),
        (
            "v6e.ragged_mqa[requires_len>=256]",
            "C:step",
            dict(
                kernel="v6e.ragged_mqa[requires_len>=256]",
                eps_frac=r_rm["eps_abs"],
                mask_frac=finite_mask_error(4096, Fr(16), Fr(1), base2=False),
                s_abs=Fr(16),
                tol_frac=Fr(1, 1000),
                cert_model=r_rm["cert_model"],
            ),
        ),
        (
            "v6e.qk_norm_rope",
            "C:rmsnorm-rope-exact",
            dict(
                kernel="v6e.qk_norm_rope",
                eps_frac=r_qkr["eps_abs"],
                mask_frac=Fr(0),
                tol_frac=Fr(1, 25),
                cert_model=r_qkr["cert_model"],
            ),
        ),
        (
            "v6e.gmm[with_existing_out]",
            "C:gmm-step",
            dict(
                kernel="v6e.gmm[with_existing_out]",
                eps_frac=r_gmm["eps_abs"],
                mask_frac=Fr(0),
                tol_frac=Fr(1, 5000),
                cert_model=r_gmm["cert_model"],
            ),
        ),
        (
            "v6e.exp2_online_softmax",
            "C:step",
            dict(
                kernel="v6e.exp2_online_softmax",
                eps_frac=r_e2["eps_abs"],
                mask_frac=finite_mask_error(512, Fr(24), Fr(1), base2=True),
                s_abs=Fr(24),
                tol_frac=Fr(1, 50),
                cert_model=r_e2["cert_model"],
            ),
        ),
    ]

    # Every single one of the 6 Level D kernels MUST fail Lean 4 when eps_frac = Fr(0)!
    for idx, (kname, obl_name, d_valid) in enumerate(six_kernels):
        res_one = [{"kernel": kname, "name": obl_name, "status": "PROVED"}]
        d_forged = {**d_valid, "eps_frac": Fr(0)}
        forged_lean = generate_certificates_lean(
            res_one, [d_forged], [], target="v6e", include_builtin_algebra=False
        )
        assert "theorem round_cert_" in forged_lean
        _run_lean_expect_fail(forged_lean, tmp_path, f"ForgedZeroEps_{idx}.lean")


# ============================================================================
# BUG-B04..BUG-B08: Lean 4 formal library invariants (zero sorry/admit/axiom)
# ============================================================================

def test_bug_b04_to_b08_lean_library_rigor():
    lean_dir = ROOT / "PallasLean"
    required = {
        "Spec.lean": ["tensorCoresPerChip", "chipHbmCapacityBytes", "v7xArch_chip_hbm"],
        "CausalSkip.lean": ["skip_sound_gcd", "skip_unsound_of_coprime", "skip_sound_iff_gcd_gt_one", "skip_sound_3_3"],
        "Pipeline.lean": ["runList", "finalList", "finalList_nil", "overwrite_is_scatter_list", "two_contiguous_runs_accumulate", "multi_contiguous_runs_accumulate"],
        "OnlineSoftmax.lean": ["osState_denom_pos", "online_softmax_exact_pos", "kimi_attn_res_exact_pos", "sglangFaLoop_exact_pos", "maxtextRaggedLoop_exact_pos", "osState2_closed", "osState2_denom_pos", "online_exp2_softmax_exact_pos", "lse2_exact"],
        "Rounding.lean": ["exp_rel_bound", "exp_rel_err", "exp2_rel_bound", "exp2_rel_err", "RsqrtModel", "Log2Model", "BoundedRoundModel", "BoundedDivModel", "rsqrt_rel_err", "finiteMaskBound_sound", "finiteMaskBound2_sound", "gmm_tile_err_sound", "gmmErrFormula_le_fast", "qkNormRopeErrFormula_le_fast", "softmaxThenPvErrFormula_le_fast", "onlineNormalizedErrFormula_le_fast", "onlineExp2NormalizedErrFormula_le_fast", "div_err_bound"],
        "RoPERMSNorm.lean": ["rmsNormElem_denom_pos", "rmsNormElem_abs_le", "rmsNormElem_scale_pos_reg", "rmsNormElem_eps_diff_le"],
        "Certificates.lean": ["round_cert_v6e_flash_attn_single_step", "round_cert_v6e_flash_attn_causal_multi_block", "round_cert_v6e_ragged_mqa_requires_len_256", "round_cert_v6e_qk_norm_rope", "round_cert_v6e_gmm_with_existing_out", "round_cert_v6e_exp2_online_softmax"],
    }
    for fname, tokens in required.items():
        text = (lean_dir / fname).read_text(encoding="utf-8")
        # Strip line/block comments before scanning for forbidden tokens
        stripped = re.sub(r"/-.*?-/", "", text, flags=re.S)
        stripped = re.sub(r"--.*", "", stripped)
        assert not re.search(r"\b(sorry|admit|axiom)\b", stripped), f"Forbidden sorry/admit/axiom in {fname}"
        for tok in tokens:
            assert tok in text, f"Missing {tok} in {fname}"
