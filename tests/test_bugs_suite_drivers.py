"""Regression tests for Child 4 owned bugs: BUG-S01, BUG-M07, BUG-M09,
plus suite/driver/doc checks for BUG-B04, BUG-B08, BUG-D01, BUG-D02, BUG-D05, BUG-D08, BUG-D09, BUG-D10.
"""
from __future__ import annotations

import ast
from fractions import Fraction as Fr
import json
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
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
from tpuverify.extract import extract  # noqa: E402
from tpuverify.obligations import check_kernel  # noqa: E402
from tpuverify.roundoff import (  # noqa: E402
    AttnShape,
    DivModel,
    Exp2Model,
    ExpModel,
    dtype_chain,
    finite_mask_error,
    online_normalized,
    qk_norm_rope_roundoff,
)


# ============================================================================
# BUG-S01: gmm_fn input_output_aliases + non-contradictory _gmm_requires
# ============================================================================

def test_bug_s01_gmm_preserves_existing_out_on_unvisited_tiles():
    M, K, N, G = 256, 256, 256, 4
    lhs = jnp.ones((M, K), jnp.bfloat16)
    rhs = jnp.ones((G, K, N), jnp.bfloat16)
    gs = jnp.array([64, 0, 0, 0], jnp.int32)
    ex = jnp.full((M, N), 42.0, jnp.float32)

    out = np.asarray(
        PS.gmm_fn(lhs, rhs, gs, existing_out=ex, tiling=(128, 128, 128), interpret=True),
        np.float32,
    )
    assert not np.isnan(out).any(), "unvisited M-tiles produced NaN instead of preserving existing_out"
    np.testing.assert_array_equal(out[:64], 256.0)
    np.testing.assert_array_equal(out[64:128], 42.0)
    np.testing.assert_array_equal(out[128:256], 42.0)


def test_bug_s01_gmm_4d_quant_preserves_existing_out_on_unvisited_tiles():
    M, K, N, G = 256, 512, 256, 4
    lhs = jnp.ones((M, K), jnp.bfloat16)
    rhs = jnp.ones((G, K, N), jnp.bfloat16)
    gs = jnp.array([64, 0, 0, 0], jnp.int32)
    rs = jnp.ones((G, 2, 1, N), jnp.float32)
    ex = jnp.full((M, N), 42.0, jnp.float32)

    out = np.asarray(
        PS.gmm_fn(
            lhs, rhs, gs, existing_out=ex, rhs_scale=rs,
            tiling=(128, 128, 128), quant_midrun_reset_bug=False, interpret=True,
        ),
        np.float32,
    )
    assert not np.isnan(out).any()
    np.testing.assert_array_equal(out[:64], 42.0 + 512.0)
    np.testing.assert_array_equal(out[64:128], 42.0)
    np.testing.assert_array_equal(out[128:256], 42.0)


def test_bug_s01_gmm_aliases_and_requires_allow_shared_and_partial_tiles():
    s_pos = PS.spec_gmm(with_existing_out=True)
    m_pos = extract(s_pos["fn"], *s_pos["args"], name=s_pos["label"], arg_names=s_pos["names"], target="v6e")[0]
    assert len(m_pos.aliases) == 1, "3D existing_out GMM must alias existing_out -> out"

    s_q = PS.spec_gmm_quant_midrun_reset()
    m_q = extract(s_q["fn"], *s_q["args"], name=s_q["label"], arg_names=s_q["names"], target="v6e")[0]
    assert len(m_q.aliases) == 1, "4D quantized existing_out GMM must alias existing_out -> out"

    # Shared & partial tile schedules (e.g. pf2=[0, 0, 1, 1, 1], G[1]=4 and G[1]=1) must satisfy _gmm_requires.
    class _FakeCtx:
        def __init__(self, g1, pf2):
            self.G = [2, g1, 2]
            self.pf = [
                [0, 64, 128, 224, 256],
                [0, 1, 2, 3, 3],
                pf2,
                [0],
            ]

        def pf_values(self, idx, pred):
            return z3.And(*[pred(i, z3.IntVal(v)) for i, v in enumerate(self.pf[idx])])

    req = PS._gmm_requires(256, 4, 128)
    s = z3.Solver()
    s.add(req(_FakeCtx(4, [0, 0, 1, 1, 1])))
    assert s.check() == z3.sat, "_gmm_requires rejected valid shared-tile schedule [0,0,1,1,1]"
    s2 = z3.Solver()
    s2.add(req(_FakeCtx(1, [0, 0, 0, 0, 0])))
    assert s2.check() == z3.sat, "_gmm_requires rejected valid partial-coverage schedule G[1]=1"

    # Negative GMM bug kernels must still be caught!
    s_no = PS.spec_gmm(with_existing_out=False)
    m_no = extract(s_no["fn"], *s_no["args"], name=s_no["label"], arg_names=s_no["names"], target="v6e")[0]
    by_no = {r.name: r for r in check_kernel(m_no, s_no["requires"], fn_args=(s_no["fn"], s_no["args"]), target="v6e")}
    assert by_no["init-at-start[out]"].status == "FAILED"

    by_q = {r.name: r for r in check_kernel(m_q, s_q["requires"], fn_args=(s_q["fn"], s_q["args"]), target="v6e")}
    assert by_q["no-midrun-reset[out]"].status == "FAILED"
    assert by_q["no-midrun-reset[out]"].cex["grid"][2] == 1


# ============================================================================
# BUG-D01 & BUG-D10: _dot_fp32 Precision.HIGHEST + jnp.where masking
# ============================================================================

def test_bug_d01_dot_fp32_precision_and_ragged_adversarial():
    # ragged_mqa & flash_attn[causal,multi-block] use Precision.HIGHEST on f32 matmuls.
    s_rm = PS.spec_ragged_mqa(min_len=256)
    m_rm = extract(s_rm["fn"], *s_rm["args"], name=s_rm["label"], arg_names=s_rm["names"], target="v6e")[0]
    dc_rm = dtype_chain(m_rm)
    assert dc_rm["q_cast"] == "float32"
    assert dc_rm["k_cast"] == "float32"
    assert dc_rm["p_cast"] == "float32"
    assert dc_rm["v_cast"] == "float32"

    # Single-step & exp2 keep bf16 MXU when both operands are bfloat16.
    s_ss = PS.spec_flash_single_step()
    m_ss = extract(s_ss["fn"], *s_ss["args"], name=s_ss["label"], arg_names=s_ss["names"], target="v6e")[0]
    dc_ss = dtype_chain(m_ss)
    assert dc_ss["p_cast"] == "bfloat16"

    # BUG-D01 Counterexample 1 (511/4096, 509/4096) passes with tiny error under Precision.HIGHEST.
    q_adv = np.empty((1, 8, 128), np.float32)
    q_adv[:, :, :64] = np.float32(511.0 / 4096.0)
    q_adv[:, :, 64:] = np.float32(509.0 / 4096.0)
    k_adv = np.empty((1, 4096, 128), np.float32)
    k_adv[:, :2048, :64] = 1.0
    k_adv[:, :2048, 64:] = -1.0
    k_adv[:, 2048:, :64] = -1.0
    k_adv[:, 2048:, 64:] = 1.0
    v_adv = np.empty((1, 4096, 128), np.float32)
    v_adv[:, :2048, :] = 1.0
    v_adv[:, 2048:, :] = -1.0
    kb = jnp.asarray(k_adv, jnp.bfloat16)
    vb = jnp.asarray(v_adv, jnp.bfloat16)
    lens = jnp.asarray([4096], jnp.int32)
    o, _, _ = PS.ragged_mqa_fn(jnp.asarray(q_adv), kb, vb, lens, block_size=256, interpret=True)
    # FP64 reference
    qf = q_adv.astype(np.float64)
    kf = np.asarray(kb.astype(jnp.float32), np.float64)
    vf = np.asarray(vb.astype(jnp.float32), np.float64)
    s = np.einsum("bhd,btd->bht", qf, kf)
    s -= s.max(-1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(-1, keepdims=True)
    ref = np.einsum("bht,btd->bhd", p, vf)
    assert float(np.abs(np.asarray(o, np.float64) - ref).max()) < 1e-4


def test_bug_d10_flash_ab_plus_causal_no_nan_overflow():
    # Fully masked causal row with ab = F32_MASK must NOT overflow (-1.4 * fmax -> -inf -> NaN).
    B, H, Q, KV, D = 1, 1, 128, 256, 128
    q = jnp.zeros((B, H, Q, D), jnp.bfloat16)
    k = jnp.zeros((B, H, KV, D), jnp.bfloat16)
    v = jnp.ones((B, H, KV, D), jnp.bfloat16)
    ab = jnp.full((B, H, Q, KV), PS.F32_MASK, jnp.float32)
    out = np.asarray(
        PS.flash_attn_fn(q, k, v, ab, causal=True, block_q=128, block_k=128, sm_scale=0.125, interpret=True),
        np.float32,
    )
    assert not np.isnan(out).any(), "jnp.where mask fix must prevent F32_MASK + F32_MASK -> -inf -> NaN"


def test_bug_d02_d05_d08_d09_tpu_validate_v6e_helpers():
    import importlib.util

    spec = importlib.util.spec_from_file_location("tpu_validate_v6e", VALIDATE / "tpu_validate_v6e.py")
    tv = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(tv)

    # div_calibration uses dynamic 2-input a / b over varied exponents
    div_res = tv.run_single_test("div_calibration", interpret=True)
    assert div_res["div_exp_range"] == [-30, 30]
    assert div_res["div_max_rel"] < 1e-5

    # qk_norm_rope_bound enforces rms >= 0.5 and compares against unquantized FP64 cos/sin
    qkr_res = tv.run_single_test("qk_norm_rope_bound", interpret=True)
    assert min(qkr_res["min_q_rms"], qkr_res["min_k_rms"]) >= 0.5
    assert qkr_res["within_bound"] is True

    # exp2_online_softmax_bound verifies both output and lse2 bounds
    e2_res = tv.run_single_test("exp2_online_softmax_bound", interpret=True)
    assert "lse2_eps_bound" in e2_res
    assert e2_res["lse2_within_bound"] is True
    assert e2_res["within_bound"] is True

    # gmm_with_existing_out_bound verifies BUG-S01 partial coverage
    gmm_res = tv.run_single_test("gmm_with_existing_out_bound", interpret=True)
    assert gmm_res["partial_unvisited_has_nan"] is False
    assert gmm_res["partial_unvisited_max_abs_err"] == 0.0
    assert gmm_res["within_bound"] is True

    # mxu_256x256_calibration uses FTZ esum = 256 * 2^-126
    tv_src = (VALIDATE / "tpu_validate_v6e.py").read_text(encoding="utf-8")
    assert "256 * Fr(2) ** -126" in tv_src


# ============================================================================
# BUG-M07: multi-subkernel handling in run_all.py, run_v6e.py, scan_5repos.py
# ============================================================================

def test_bug_m07_run_all_return_outside_loop():
    tree = ast.parse((EXAMPLES / "run_all.py").read_text(encoding="utf-8"))
    level_a_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "level_a")
    with_node = next(n for n in ast.walk(level_a_fn) if isinstance(n, ast.With))
    for_node = next(n for n in with_node.body if isinstance(n, ast.For))
    assert not any(isinstance(stmt, ast.Return) for stmt in for_node.body), (
        "BUG-M07 regression: return statement must be outside the subkernel loop in run_all.py"
    )
    assert any(isinstance(stmt, ast.Return) for stmt in with_node.body)


def test_bug_m07_run_v6e_and_scan_5repos_handle_all_subkernels():
    rv_src = (EXAMPLES / "run_v6e.py").read_text(encoding="utf-8")
    assert "for k_idx, mdl in enumerate(mdls):" in rv_src
    assert "k_idx=k_idx" in rv_src

    sc_src = (EXAMPLES / "scan_5repos.py").read_text(encoding="utf-8")
    assert "if idx == 0 else None" not in sc_src
    assert "for sk in entry[\"subkernels\"]:" in sc_src


# ============================================================================
# BUG-M09: validate scripts, Docker script, probe scripts, & GitHub CI
# ============================================================================

def test_bug_m09_repro_scripts_gs_and_cli_flags():
    for path in (VALIDATE / "tpu_validate.py", VALIDATE / "repro_bugs_isolated.py"):
        src = path.read_text(encoding="utf-8")
        assert "128, 128, 0, 0" in src, f"{path.name} must use gs = [128, 128, 0, 0] for Bug 5"
        assert "tuned_block_sizes.py" in src, f"{path.name} must handle tuned_block_sizes.py"

    for script in ("repro_bugs_isolated.py", "repro_bug2_bug4_sharp.py"):
        p = subprocess.run(
            [sys.executable, str(VALIDATE / script), "--help"],
            capture_output=True, text=True, check=True,
        )
        assert "--src" in p.stdout
        assert "--out" in p.stdout

    docker_sh = (VALIDATE / "run_local_libtpu_docker.sh").read_text(encoding="utf-8")
    assert "tuned_block_sizes.py" in docker_sh


def test_bug_m09_probe_scripts_and_ci_workflow():
    for name in ("prims.py", "jaxpr_probe.py"):
        src = (PROBE / name).read_text(encoding="utf-8")
        ast.parse(src)
        assert "ClosedJaxpr" in src
        assert 'stub_module("torch"' in src
        assert '"sglang_tpu.pallas_jax_op"' in src
        # Ensure duplicate elif isinstance(v, jc.Jaxpr) bug is gone
        assert src.count("isinstance(v, jc.Jaxpr)") == 0

    ci = (ROOT / ".github" / "workflows" / "lean_action_ci.yml").read_text(encoding="utf-8")
    assert "actions/checkout@v7" not in ci
    assert "actions/checkout@v4" in ci
    assert "pytest" in ci


# ============================================================================
# BUG-B04 & BUG-B08: README mathematical and hardware spec accuracy
# ============================================================================

def test_bug_b04_b08_docs_fixed():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    readme_zh = (ROOT / "README_zh.md").read_text(encoding="utf-8")
    assert "gcd(bq, bk) > 1" in readme
    assert "192 GiB" in readme and "96 GiB" in readme
    assert "gcd(bq, bk) > 1" in readme_zh
    assert "192 GiB" in readme_zh and "96 GiB" in readme_zh
