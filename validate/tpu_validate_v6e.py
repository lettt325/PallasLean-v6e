#!/usr/bin/env python3
"""Real Cloud TPU v6e (`v6e-1` & `v6e-8`) hardware validation for PallasLean-v6e.

100% self-contained: imports kernels only from `examples/portable_v6e_suite.py`
(zero external repositories required). Runs on real TPU `v6e-1` (1 chip) or
`v6e-8` (8 chips with automatic multi-chip `pmap` + ICI `psum` + cross-chip
determinism tests), and also supports `--interpret` for CPU dry-run testing.

What this validates on real TPU v6e silicon:
  1. Hardware arithmetic calibration (feeds directly into `tpuverify.roundoff.load_v6e_calibration`):
     - `exp_calibration`       : EUP `exp` relative error & FTZ on `[-104, 0]`
     - `exp2_calibration`      : EUP `exp2` relative error & FTZ on `[-150, 0]`
     - `div_calibration`       : VPU reciprocal & f32 division relative error
     - `rsqrt_calibration`     : EUP `rsqrt` relative error
     - `ftz_calibration`       : subnormal Flush-To-Zero confirmation (`eta = 2^-126`)
     - `mxu_256x256_calibration`: 256x256 BF16 MXU matmul vs FP64 & Lean `STree.err_bound`
  2. Positive portable v6e kernels vs FP64 references & Level D exact rational bounds:
     - `kv_page_write_duplicates`, `update_kv_cache_dma`, `qk_norm_rope_bound`,
       `flash_single_step_bound`, `flash_causal_multiblock_bound`,
       `exp2_online_softmax_bound`, `ragged_mqa_bound`, `gmm_with_existing_out_bound`
  3. Negative bug reproductions on real TPU v6e hardware (run in isolated subprocesses
     when `--isolated` is set so hardware `BoundsCheck` halts never poison other tests):
     - `bug_flash_odd_block_q`, `bug_gmm_no_existing_out`, `bug_gmm_quant_midrun_reset`,
       `bug_flash_ab_oob`, `bug_ragged_negative_block`
  4. Multi-chip `v6e-8` validation (automatic whenever `jax.device_count() > 1`):
     - `multichip_pmap_pallas_ici`: per-chip Pallas kernel + ICI `lax.psum` + determinism check

Usage:
    # Real TPU v6e-1 or v6e-8 (recommended: --isolated protects against BoundsCheck halts)
    python3 validate/tpu_validate_v6e.py --isolated --out validate/results_v6e.json

    # Fast in-process mode (skip hardware-halting OOB tests)
    python3 validate/tpu_validate_v6e.py --skip-oob-halts --out validate/results_v6e.json

    # CPU interpret dry-run (no TPU needed)
    JAX_PLATFORMS=cpu python3 validate/tpu_validate_v6e.py --interpret --skip-oob-halts --out /tmp/dry.json
"""
from __future__ import annotations

import argparse
from fractions import Fraction as Fr
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FRONTEND = ROOT / "frontend"
EXAMPLES = ROOT / "examples"


def _setup_paths() -> None:
    for p in (str(FRONTEND), str(EXAMPLES)):
        if p not in sys.path:
            sys.path.insert(0, p)


# ---------------------------------------------------------------- FP64 references

def _ref_attn(q, k, v, causal: bool, scale: float):
    qf, kf, vf = (np.asarray(t, np.float64) for t in (q, k, v))
    s = np.einsum("bhqd,bhkd->bhqk", qf, kf) * scale
    if causal:
        qi = np.arange(s.shape[2])[:, None]
        ki = np.arange(s.shape[3])[None, :]
        s = np.where(ki <= qi, s, -np.inf)
    m = s.max(-1, keepdims=True)
    p = np.exp(s - m)
    l = p.sum(-1, keepdims=True)
    lse2 = (m[..., 0] + np.log(l[..., 0])) / np.log(2.0)
    return np.einsum("bhqk,bhkd->bhqd", p / l, vf), lse2


def _ref_ragged_mqa(q, k, v, lengths):
    qf, kf, vf = (np.asarray(t, np.float64) for t in (q, k, v))
    s = np.einsum("bhd,btd->bht", qf, kf)
    mask = np.arange(kf.shape[1])[None, :] < np.asarray(lengths)[:, None]
    s = np.where(mask[:, None, :], s, -np.inf)
    s = s - s.max(-1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(-1, keepdims=True)
    return np.einsum("bht,btd->bhd", p, vf)


def _ref_gmm(lhs, rhs, group_sizes, existing_out=None):
    lf = np.asarray(lhs, np.float64)
    rf = np.asarray(rhs, np.float64)
    out = np.zeros((lf.shape[0], rf.shape[2]), np.float64) if existing_out is None else np.asarray(existing_out, np.float64).copy()
    off = 0
    for g, sz in enumerate(group_sizes):
        sz = int(sz)
        if sz > 0:
            out[off : off + sz] = lf[off : off + sz] @ rf[g]
            off += sz
    return out


# ---------------------------------------------------------------- test implementations

ALL_TESTS = [
    "exp_calibration",
    "exp2_calibration",
    "div_calibration",
    "rsqrt_calibration",
    "ftz_calibration",
    "mxu_256x256_calibration",
    "kv_page_write_duplicates",
    "update_kv_cache_dma",
    "qk_norm_rope_bound",
    "flash_single_step_bound",
    "flash_causal_multiblock_bound",
    "exp2_online_softmax_bound",
    "ragged_mqa_bound",
    "gmm_with_existing_out_bound",
    "multichip_pmap_pallas_ici",
    "bug_flash_odd_block_q",
    "bug_gmm_no_existing_out",
    "bug_gmm_quant_midrun_reset",
    "bug_flash_ab_oob",
    "bug_ragged_negative_block",
]

OOB_HALT_TESTS = {"bug_flash_ab_oob", "bug_ragged_negative_block"}


def run_single_test(
    test_name: str,
    *,
    interpret: bool = False,
    calibration_path: Path | None = None,
) -> dict[str, Any]:
    """Execute one validation test and return a JSON-serializable result dict."""
    _setup_paths()
    import jax
    from jax import lax
    from jax.experimental import pallas as pl
    import jax.numpy as jnp
    import portable_v6e_suite as PS
    from tpuverify.roundoff import (
        DEFAULT_EXP_UE,
        AttnShape,
        DivModel,
        Exp2Model,
        ExpModel,
        gmm_roundoff,
        load_v6e_calibration,
        online_exp2_normalized,
        online_normalized,
        qk_norm_rope_roundoff,
        softmax_then_pv,
        tree_sum,
    )

    def _get_cal() -> dict[str, Any]:
        if calibration_path is not None and Path(calibration_path).is_file():
            return load_v6e_calibration(calibration_path)
        return {
            "exp_model": ExpModel(ue=DEFAULT_EXP_UE, etae=Fr(2) ** -126),
            "exp2_model": Exp2Model(ue2=Fr(1, 2**21), etae2=Fr(2) ** -126),
            "div_model": DivModel(u_div=Fr(1, 2**22), eta=Fr(2) ** -126),
            "rsqrt_u": Fr(1, 2**22),
            "source": "conservative default (not yet calibrated)",
        }

    rng = np.random.default_rng(0)

    def _pallas_ew(f, x):
        rows = int(x.shape[0])
        blk = min(512, rows)

        def _k(x_ref, o_ref):
            o_ref[...] = f(x_ref[...])

        return pl.pallas_call(
            _k,
            out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
            grid=(rows // blk,),
            in_specs=[pl.BlockSpec((blk, 128), lambda i: (i, 0))],
            out_specs=pl.BlockSpec((blk, 128), lambda i: (i, 0)),
            interpret=interpret,
        )(x)

    def _pallas_ew2(f, a, b):
        rows = int(a.shape[0])
        blk = min(512, rows)

        def _k(a_ref, b_ref, o_ref):
            o_ref[...] = f(a_ref[...], b_ref[...])

        return pl.pallas_call(
            _k,
            out_shape=jax.ShapeDtypeStruct(a.shape, a.dtype),
            grid=(rows // blk,),
            in_specs=[
                pl.BlockSpec((blk, 128), lambda i: (i, 0)),
                pl.BlockSpec((blk, 128), lambda i: (i, 0)),
            ],
            out_specs=pl.BlockSpec((blk, 128), lambda i: (i, 0)),
            interpret=interpret,
        )(a, b)

    # ---------- 1. Hardware arithmetic calibration ----------
    if test_name == "exp_calibration":
        rows = 256 if interpret else 4096
        x = np.linspace(-104.0, 0.0, rows * 128, dtype=np.float32).reshape(-1, 128)
        y = np.asarray(_pallas_ew(jnp.exp, jnp.asarray(x))).astype(np.float64)
        ref = np.exp(x.astype(np.float64))
        normal = ref >= 2.0 ** -126
        rel = np.abs(y - ref)[normal] / ref[normal]
        absr = np.abs(y - ref)[~normal]
        return {
            "ue_max_rel": float(rel.max()),
            "ue_in_ulps_2^-24": float(rel.max() * 2**24),
            "etae_max_abs_below_normal": float(absr.max()) if absr.size else 0.0,
            "ftz": bool(np.all(y[~normal] == 0.0)) if absr.size else None,
            "exp0_exact": bool(y[-1, -1] == 1.0),
        }

    if test_name == "exp2_calibration":
        rows = 256 if interpret else 4096
        x = np.linspace(-150.0, 0.0, rows * 128, dtype=np.float32).reshape(-1, 128)
        y = np.asarray(_pallas_ew(jnp.exp2, jnp.asarray(x))).astype(np.float64)
        ref = np.exp2(x.astype(np.float64))
        normal = ref >= 2.0 ** -126
        rel = np.abs(y - ref)[normal] / ref[normal]
        absr = np.abs(y - ref)[~normal]
        return {
            "ue2_max_rel": float(rel.max()),
            "ue2_in_ulps_2^-24": float(rel.max() * 2**24),
            "etae2_max_abs_below_normal": float(absr.max()) if absr.size else 0.0,
            "ftz": bool(np.all(y[~normal] == 0.0)) if absr.size else None,
            "exp2_0_exact": bool(y[-1, -1] == 1.0),
        }

    if test_name == "div_calibration":
        # Dynamic two-input a / b across varied exponent ranges so XLA cannot strength-reduce
        # division into multiplication by a compile-time reciprocal constant (BUG-D09).
        rows = 256 if interpret else 4096
        exp_a = rng.integers(-30, 31, size=(rows, 128))
        exp_b = rng.integers(-30, 31, size=(rows, 128))
        sign_a = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(rows, 128))
        sign_b = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(rows, 128))
        a = (sign_a * rng.uniform(1.0, 2.0, (rows, 128)) * np.ldexp(1.0, exp_a)).astype(np.float32)
        b = (sign_b * rng.uniform(1.0, 2.0, (rows, 128)) * np.ldexp(1.0, exp_b)).astype(np.float32)
        # Keep the first 64 rows in [1.0, 2.0] as well so unit-range accuracy is always covered.
        a[:64] = rng.uniform(1.0, 2.0, (64, 128)).astype(np.float32)
        b[:64] = rng.uniform(1.0, 2.0, (64, 128)).astype(np.float32)
        y = np.asarray(_pallas_ew(lambda v: 1.0 / v, jnp.asarray(b))).astype(np.float64)
        ref_recip = 1.0 / b.astype(np.float64)
        rel_recip = np.abs(y - ref_recip) / np.abs(ref_recip)
        z = np.asarray(_pallas_ew2(lambda u, v: u / v, jnp.asarray(a), jnp.asarray(b))).astype(np.float64)
        ref_div = a.astype(np.float64) / b.astype(np.float64)
        rel_div = np.abs(z - ref_div) / np.abs(ref_div)
        return {
            "recip_max_rel": float(rel_recip.max()),
            "recip_in_ulps_2^-24": float(rel_recip.max() * 2**24),
            "div_max_rel": float(rel_div.max()),
            "div_in_ulps_2^-24": float(rel_div.max() * 2**24),
            "div_exp_range": [-30, 30],
            "u_f32": 2.0 ** -24,
        }

    if test_name == "rsqrt_calibration":
        rows = 256 if interpret else 4096
        x = np.exp(rng.uniform(np.log(1e-6), np.log(1e4), (rows, 128))).astype(np.float32)
        y = np.asarray(_pallas_ew(lax.rsqrt, jnp.asarray(x))).astype(np.float64)
        ref = 1.0 / np.sqrt(x.astype(np.float64))
        rel = np.abs(y - ref) / ref
        return {
            "rsqrt_max_rel": float(rel.max()),
            "rsqrt_in_ulps_2^-24": float(rel.max() * 2**24),
            "u_f32": 2.0 ** -24,
        }

    if test_name == "ftz_calibration":
        # 2^-126 * 0.5 = 2^-127 is subnormal in f32; TPU v6e VPU flushes subnormals to 0.
        a = np.full((128, 128), np.float32(2.0 ** -126), dtype=np.float32)
        y = np.asarray(_pallas_ew(lambda v: v * np.float32(0.5), jnp.asarray(a)))
        flushed = bool(np.all(y == 0.0))
        return {
            "input_smallest_normal": float(2.0 ** -126),
            "output_absmax": float(np.abs(y).max()),
            "subnormal_flushed_to_zero": flushed,
            "expected_eta_f32": float(2.0 ** -126),
            "within_eta": bool(float(np.abs(y.astype(np.float64) - 2.0 ** -127).max()) <= 2.0 ** -126),
        }

    if test_name == "mxu_256x256_calibration":
        # 256x256 BF16 MXU matmul accumulated to f32 vs FP64 reference and Lean STree.err_bound
        def _mm_k(a_ref, b_ref, o_ref):
            o_ref[...] = lax.dot_general(
                a_ref[...], b_ref[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32
            )

        a = jnp.asarray(rng.uniform(-1.0, 1.0, (256, 256)), jnp.bfloat16)
        b = jnp.asarray(rng.uniform(-1.0, 1.0, (256, 256)), jnp.bfloat16)
        out = pl.pallas_call(
            _mm_k,
            out_shape=jax.ShapeDtypeStruct((256, 256), jnp.float32),
            grid=(1,),
            in_specs=[
                pl.BlockSpec((256, 256), lambda i: (0, 0)),
                pl.BlockSpec((256, 256), lambda i: (0, 0)),
            ],
            out_specs=pl.BlockSpec((256, 256), lambda i: (0, 0)),
            interpret=interpret,
        )(a, b)
        af = np.asarray(a.astype(jnp.float32), np.float64)
        bf = np.asarray(b.astype(jnp.float32), np.float64)
        ref = af @ bf
        err = float(np.abs(np.asarray(out, np.float64) - ref).max())
        # STree.err_bound for n=256 bf16*bf16 leaves with FTZ leaf underflow esum = 256 * 2^-126 (BUG-D05)
        stree_bound = float(tree_sum(256, Fr(256), 256 * Fr(2) ** -126, "float32"))
        return {
            "shape": [256, 256],
            "max_abs_err": err,
            "stree_err_bound": stree_bound,
            "within_stree_bound": bool(err <= stree_bound),
        }

    # ---------- 2. Positive portable v6e kernels ----------
    if test_name == "kv_page_write_duplicates":
        ids = jnp.asarray([5, 7, 5, 9, 7], jnp.int32)
        pages = jnp.asarray(
            (np.arange(5)[:, None, None, None] + 1.0) * np.ones((5, 16, 8, 128)),
            jnp.bfloat16,
        )
        kv = jnp.zeros((16, 16, 8, 128), jnp.bfloat16)
        out = np.asarray(PS.kv_page_write_fn(ids, pages, kv, interpret=interpret).astype(jnp.float32))
        got = {b: float(out[b].mean()) for b in (5, 7, 9, 0)}
        want = {5: 3.0, 7: 5.0, 9: 4.0, 0: 0.0}
        return {"block_means": got, "expected_last_write_wins": want, "matches": got == want}

    if test_name == "update_kv_cache_dma":
        dst = jnp.asarray([3, 1, 3, 5, 0, 2, 5, 4], jnp.int32)
        new_kv = jnp.asarray(
            (np.arange(8)[:, None, None, None] + 1.0) * np.ones((8, 16, 8, 128)),
            jnp.bfloat16,
        )
        kv = jnp.zeros((16, 16, 8, 128), jnp.bfloat16)
        out = np.asarray(PS.update_kv_cache_dma_fn(dst, new_kv, kv, interpret=interpret).astype(jnp.float32))
        ref = np.zeros((16, 16, 8, 128), np.float32)
        for i, d in enumerate([3, 1, 3, 5, 0, 2, 5, 4]):
            ref[d] = float(i + 1)
        err = float(np.abs(out - ref).max())
        return {"max_abs_err": err, "exact_match": bool(err == 0.0)}

    if test_name == "qk_norm_rope_bound":
        cal = _get_cal()
        T, HQ, HKV, D = 512, 4, 2, 128
        # Enforce rms >= 0.5 on every Q and K head vector (BUG-D02).
        qkv_f = rng.uniform(-1.0, 1.0, (T, (HQ + 2 * HKV) * D)).astype(np.float32)
        qkv_heads = qkv_f[:, : (HQ + HKV) * D].reshape(T, HQ + HKV, D)
        for ti in range(T):
            for hi in range(HQ + HKV):
                while float(np.sqrt(np.mean(qkv_heads[ti, hi].astype(np.float64) ** 2))) < 0.5:
                    qkv_heads[ti, hi] = rng.uniform(-1.0, 1.0, (D,)).astype(np.float32)
        qkv_f[:, : (HQ + HKV) * D] = qkv_heads.reshape(T, (HQ + HKV) * D)
        angles = rng.uniform(-np.pi, np.pi, (T, D // 2)).astype(np.float32)
        angles64 = angles.astype(np.float64)
        c_exact = np.cos(angles64)[:, None, :]
        s_exact = np.sin(angles64)[:, None, :]
        cs_f = np.concatenate([np.cos(angles), np.sin(angles)], axis=-1)
        qw_f = rng.uniform(0.5, 1.0, (D,)).astype(np.float32)
        kw_f = rng.uniform(0.5, 1.0, (D,)).astype(np.float32)
        qkv_b = jnp.asarray(qkv_f, jnp.bfloat16)
        cs_b = jnp.asarray(cs_f, jnp.bfloat16)
        qw_b = jnp.asarray(qw_f, jnp.bfloat16)
        kw_b = jnp.asarray(kw_f, jnp.bfloat16)
        qo, ko = PS.qk_norm_rope_fn(qkv_b, cs_b, qw_b, kw_b, num_q=HQ, num_kv=HKV, hd=D, eps=1e-6, interpret=interpret)

        # Reference uses quantized kernel inputs qkv_b, qw_b, kw_b, but UNQUANTIZED FP64 cos(angles)/sin(angles)!
        qkv64 = np.asarray(qkv_b.astype(jnp.float32), np.float64)
        qw64 = np.asarray(qw_b.astype(jnp.float32), np.float64)
        kw64 = np.asarray(kw_b.astype(jnp.float32), np.float64)

        qf = qkv64[:, : HQ * D].reshape(T, HQ, D)
        min_q_rms = float(np.sqrt(np.mean(qf * qf, axis=-1)).min())
        qn = (qf / np.sqrt(np.mean(qf * qf, axis=-1, keepdims=True) + 1e-6)) * qw64
        q_ref = np.concatenate(
            [qn[..., : D // 2] * c_exact - qn[..., D // 2 :] * s_exact, qn[..., D // 2 :] * c_exact + qn[..., : D // 2] * s_exact],
            axis=-1,
        ).reshape(T, HQ * D)

        kf = qkv64[:, HQ * D : (HQ + HKV) * D].reshape(T, HKV, D)
        min_k_rms = float(np.sqrt(np.mean(kf * kf, axis=-1)).min())
        kn = (kf / np.sqrt(np.mean(kf * kf, axis=-1, keepdims=True) + 1e-6)) * kw64
        k_ref = np.concatenate(
            [kn[..., : D // 2] * c_exact - kn[..., D // 2 :] * s_exact, kn[..., D // 2 :] * c_exact + kn[..., : D // 2] * s_exact],
            axis=-1,
        ).reshape(T, HKV * D)

        err_q = float(np.abs(np.asarray(qo.astype(jnp.float32), np.float64) - q_ref).max())
        err_k = float(np.abs(np.asarray(ko.astype(jnp.float32), np.float64) - k_ref).max())
        bound = float(
            qk_norm_rope_roundoff(
                hd=D,
                x_abs=Fr(1),
                w_abs=Fr(1),
                min_rms=Fr(1, 2),
                out_dtype="bfloat16",
                eps=Fr(1, 1_000_000),
                rsqrt_u=cal["rsqrt_u"],
                cs_abs=Fr(1),
                cs_dtype="bfloat16",
            )["eps_abs"]
        )
        return {
            "q_max_abs_err": err_q,
            "k_max_abs_err": err_k,
            "min_q_rms": min_q_rms,
            "min_k_rms": min_k_rms,
            "eps_bound": bound,
            "rsqrt_u": float(cal["rsqrt_u"]),
            "cal_source": cal.get("source", ""),
            "within_bound": bool(max(err_q, err_k) <= bound and min(min_q_rms, min_k_rms) >= 0.5),
        }

    if test_name == "flash_single_step_bound":
        cal = _get_cal()
        B, H, Q, KV, D = (1, 1, 256, 256, 128) if interpret else (1, 2, 1024, 1024, 128)
        em = cal["exp_model"]
        dm = cal["div_model"]
        bound = float(
            softmax_then_pv(
                AttnShape(KV, D, Fr(1), Fr(1), Fr(1), Fr(1, 8), "bfloat16", "bfloat16"),
                em,
                div_model=dm,
            )["eps_abs"]
        )
        out = {}
        for case in ("uniform", "peaked"):
            k = rng.uniform(-1.0, 1.0, (B, H, KV, D))
            q = rng.uniform(-1.0, 1.0, (B, H, Q, D)) if case == "uniform" else np.sign(k[:, :, :Q])
            v = rng.choice([-1.0, 1.0], (B, H, KV, D))
            qb, kb, vb = (jnp.asarray(t, jnp.bfloat16) for t in (q, k, v))
            o = PS.flash_attn_fn(qb, kb, vb, causal=False, block_q=128, block_k=KV, sm_scale=0.125, interpret=interpret)
            ref, _ = _ref_attn(*(np.asarray(t.astype(jnp.float32)) for t in (qb, kb, vb)), False, 0.125)
            out[case] = {"max_abs_err": float(np.abs(np.asarray(o.astype(jnp.float32), np.float64) - ref).max())}
        out["eps_bound"] = bound
        out["cal_source"] = cal.get("source", "")
        out["within_bound"] = all(out[c]["max_abs_err"] <= bound for c in ("uniform", "peaked"))
        return out

    if test_name == "flash_causal_multiblock_bound":
        cal = _get_cal()
        em = cal["exp_model"]
        dm = cal["div_model"]
        B, H, Q, KV, D = (1, 1, 256, 256, 128) if interpret else (1, 2, 512, 512, 128)
        q = jnp.asarray(rng.uniform(-1.0, 1.0, (B, H, Q, D)), jnp.bfloat16)
        k = jnp.asarray(rng.uniform(-1.0, 1.0, (B, H, KV, D)), jnp.bfloat16)
        v = jnp.asarray(rng.choice([-1.0, 1.0], (B, H, KV, D)), jnp.bfloat16)
        o = PS.flash_attn_fn(q, k, v, causal=True, block_q=128, block_k=128, sm_scale=0.125, interpret=interpret)
        ref, _ = _ref_attn(*(np.asarray(t.astype(jnp.float32)) for t in (q, k, v)), True, 0.125)
        err = float(np.abs(np.asarray(o.astype(jnp.float32), np.float64) - ref).max())
        bound = float(
            online_normalized(
                AttnShape(
                    KV, D, Fr(1), Fr(1), Fr(1), Fr(1, 8), "float32", "bfloat16",
                    q_cast="bfloat16", k_cast="bfloat16", v_cast="float32",
                    v_in_dtype="float32", qk_precision="default", pv_precision="highest",
                ),
                em,
                n_blocks=KV // 128,
                block=128,
                div_model=dm,
            )["eps_abs"]
        )
        # Adversarial BUG-D01 Counterexample 2 on row 511 (KV=512).
        q_adv = jnp.ones((1, 1, 512, 128), jnp.bfloat16)
        k_adv_np = np.zeros((1, 1, 512, 128), np.float32)
        k_adv_np[0, 0, 1:, :11] = -0.5
        k_adv_np[0, 0, 1:, 11] = -0.013916015625
        k_adv_np[0, 0, 1:, 12] = 8.0 * math.log(257.0 / 512.0) + 5.5 + 0.013916015625 + 1e-6
        v_adv_np = np.ones((1, 1, 512, 128), np.float32)
        v_adv_np[0, 0, 0, :] = -0.5
        k_adv = jnp.asarray(k_adv_np, jnp.bfloat16)
        v_adv = jnp.asarray(v_adv_np, jnp.bfloat16)
        o_adv = PS.flash_attn_fn(q_adv, k_adv, v_adv, causal=True, block_q=128, block_k=128, sm_scale=0.125, interpret=interpret)
        ref_adv, _ = _ref_attn(*(np.asarray(t.astype(jnp.float32)) for t in (q_adv, k_adv, v_adv)), True, 0.125)
        adv_err = float(np.abs(np.asarray(o_adv[0, 0, 511].astype(jnp.float32), np.float64) - ref_adv[0, 0, 511]).max())
        adv_bound = float(
            online_normalized(
                AttnShape(
                    512, 128, Fr(1), Fr(1), Fr(1), Fr(1, 8), "float32", "bfloat16",
                    q_cast="bfloat16", k_cast="bfloat16", v_cast="float32",
                    v_in_dtype="float32", qk_precision="default", pv_precision="highest",
                ),
                em,
                n_blocks=4,
                block=128,
                div_model=dm,
            )["eps_abs"]
        )
        return {
            "max_abs_err": err,
            "eps_bound": bound,
            "adv_row511_err": adv_err,
            "adv_eps_bound": adv_bound,
            "cal_source": cal.get("source", ""),
            "within_bound": bool(err <= bound and adv_err <= adv_bound <= 0.01),
        }

    if test_name == "exp2_online_softmax_bound":
        cal = _get_cal()
        em2 = cal["exp2_model"]
        dm = cal["div_model"]
        B, H, Q, KV, D = (1, 1, 256, 256, 128) if interpret else (1, 2, 512, 512, 128)
        q = jnp.asarray(rng.uniform(-1.0, 1.0, (B, H, Q, D)), jnp.bfloat16)
        k = jnp.asarray(rng.uniform(-1.0, 1.0, (B, H, KV, D)), jnp.bfloat16)
        v = jnp.asarray(rng.choice([-1.0, 1.0], (B, H, KV, D)), jnp.bfloat16)
        o, lse = PS.exp2_online_softmax_fn(q, k, v, block_q=128, block_k=128, sm_scale=0.125, interpret=interpret)
        ref_o, ref_lse2 = _ref_attn(*(np.asarray(t.astype(jnp.float32)) for t in (q, k, v)), True, 0.125)
        err_o = float(np.abs(np.asarray(o.astype(jnp.float32), np.float64) - ref_o).max())
        err_lse = float(np.abs(np.asarray(lse, np.float64) - ref_lse2).max())
        r_e2 = online_exp2_normalized(
            AttnShape(KV, D, Fr(1), Fr(1), Fr(1), Fr(1, 8), "bfloat16", "bfloat16"),
            em2,
            n_blocks=KV // 128,
            block=128,
            div_model=dm,
        )
        bound = float(r_e2["eps_abs"])
        lse_bound = float(r_e2["lse_eps_abs"])
        return {
            "max_abs_err": err_o,
            "lse2_max_abs_err": err_lse,
            "eps_bound": bound,
            "lse2_eps_bound": lse_bound,
            "lse2_within_bound": bool(err_lse <= lse_bound),
            "cal_source": cal.get("source", ""),
            "within_bound": bool(err_o <= bound and err_lse <= lse_bound),
        }

    if test_name == "ragged_mqa_bound":
        cal = _get_cal()
        em = cal["exp_model"]
        dm = cal["div_model"]
        B, H, T, D = (4, 8, 1024, 128) if interpret else (8, 8, 4096, 128)
        q = rng.uniform(-1 / 8, 1 / 8, (B, H, D)).astype(np.float32)
        k = jnp.asarray(rng.uniform(-1.0, 1.0, (B, T, D)), jnp.bfloat16)
        v = jnp.asarray(rng.choice([-1.0, 1.0], (B, T, D)), jnp.bfloat16)
        lens = np.array([T, 256, 257, 512] if interpret else [4096, 256, 257, 512, 1024, 2048, 3000, 4095], np.int32)
        o, _, _ = PS.ragged_mqa_fn(jnp.asarray(q), k, v, jnp.asarray(lens), block_size=256, interpret=interpret)
        ref = _ref_ragged_mqa(q, np.asarray(k.astype(jnp.float32)), np.asarray(v.astype(jnp.float32)), lens)
        err = float(np.abs(np.asarray(o, np.float64) - ref).max())
        bound = float(
            online_normalized(
                AttnShape(
                    T, D, Fr(1, 8), Fr(1), Fr(1), Fr(1), "float32", "float32",
                    q_cast="float32", k_cast="float32", v_cast="float32",
                    q_in_dtype="float32", k_in_dtype="float32", v_in_dtype="float32",
                    qk_precision="highest", pv_precision="highest",
                ),
                em,
                n_blocks=T // 256,
                block=256,
                div_model=dm,
            )["eps_abs"]
        )
        # Adversarial BUG-D01 Counterexample 1: 511/4096 and 509/4096 on T=4096.
        q_adv = np.empty((1, 8, 128), dtype=np.float32)
        q_adv[:, :, :64] = np.float32(511.0 / 4096.0)
        q_adv[:, :, 64:] = np.float32(509.0 / 4096.0)
        k_adv_np = np.empty((1, 4096, 128), dtype=np.float32)
        k_adv_np[:, :2048, :64] = 1.0
        k_adv_np[:, :2048, 64:] = -1.0
        k_adv_np[:, 2048:, :64] = -1.0
        k_adv_np[:, 2048:, 64:] = 1.0
        v_adv_np = np.empty((1, 4096, 128), dtype=np.float32)
        v_adv_np[:, :2048, :] = 1.0
        v_adv_np[:, 2048:, :] = -1.0
        k_adv = jnp.asarray(k_adv_np, jnp.bfloat16)
        v_adv = jnp.asarray(v_adv_np, jnp.bfloat16)
        lens_adv = np.array([4096], dtype=np.int32)
        o_adv, _, _ = PS.ragged_mqa_fn(jnp.asarray(q_adv), k_adv, v_adv, jnp.asarray(lens_adv), block_size=256, interpret=interpret)
        ref_adv = _ref_ragged_mqa(q_adv, np.asarray(k_adv.astype(jnp.float32)), np.asarray(v_adv.astype(jnp.float32)), lens_adv)
        adv_err = float(np.abs(np.asarray(o_adv, np.float64) - ref_adv).max())
        adv_bound = float(
            online_normalized(
                AttnShape(
                    4096, 128, Fr(1, 8), Fr(1), Fr(1), Fr(1), "float32", "float32",
                    q_cast="float32", k_cast="float32", v_cast="float32",
                    q_in_dtype="float32", k_in_dtype="float32", v_in_dtype="float32",
                    qk_precision="highest", pv_precision="highest",
                ),
                em,
                n_blocks=16,
                block=256,
                div_model=dm,
            )["eps_abs"]
        )
        return {
            "max_abs_err": err,
            "eps_bound": bound,
            "adv_511_509_err": adv_err,
            "adv_eps_bound": adv_bound,
            "cal_source": cal.get("source", ""),
            "within_bound": bool(err <= bound and adv_err <= adv_bound <= 0.001),
        }

    if test_name == "gmm_with_existing_out_bound":
        M, K, N, G = 256, 256, 256, 4
        lhs = jnp.asarray(rng.uniform(-1.0, 1.0, (M, K)), jnp.bfloat16)
        rhs = jnp.asarray(rng.uniform(-1 / 16, 1 / 16, (G, K, N)), jnp.bfloat16)
        gs = np.array([64, 64, 96, 32], np.int32)
        ex = jnp.zeros((M, N), jnp.float32)
        o = PS.gmm_fn(lhs, rhs, jnp.asarray(gs), existing_out=ex, tiling=(128, 128, 128), interpret=interpret)
        ref = _ref_gmm(np.asarray(lhs.astype(jnp.float32)), np.asarray(rhs.astype(jnp.float32)), gs)
        err = float(np.abs(np.asarray(o, np.float64) - ref).max())
        bound = float(gmm_roundoff(k_dim=K, tiles_k=2, lhs_abs=Fr(1), rhs_abs=Fr(1, 16), out_dtype="float32")["eps_abs"])
        # BUG-S01 partial-coverage test: gs = [64, 0, 0, 0], existing_out = full(42.0)
        ex_p = jnp.full((M, N), 42.0, jnp.float32)
        lhs_p = jnp.ones((M, K), jnp.bfloat16)
        rhs_p = jnp.ones((G, K, N), jnp.bfloat16)
        gs_p = np.array([64, 0, 0, 0], np.int32)
        o_p = np.asarray(
            PS.gmm_fn(lhs_p, rhs_p, jnp.asarray(gs_p), existing_out=ex_p, tiling=(128, 128, 128), interpret=interpret),
            np.float32,
        )
        unvisited = o_p[128:256]
        unvisited_has_nan = bool(np.isnan(unvisited).any())
        unvisited_err = float(np.abs(unvisited.astype(np.float64) - 42.0).max()) if not unvisited_has_nan else float("inf")
        tail_err = float(np.abs(o_p[64:128].astype(np.float64) - 42.0).max())
        active_err = float(np.abs(o_p[0:64].astype(np.float64) - float(K)).max())
        return {
            "max_abs_err": err,
            "eps_bound": bound,
            "partial_unvisited_has_nan": unvisited_has_nan,
            "partial_unvisited_max_abs_err": unvisited_err,
            "partial_tile0_tail_max_abs_err": tail_err,
            "partial_tile0_active_max_abs_err": active_err,
            "within_bound": bool(
                err <= bound and not unvisited_has_nan and unvisited_err == 0.0 and tail_err == 0.0 and active_err == 0.0
            ),
        }

    # ---------- 3. Negative bug reproductions on real TPU v6e hardware ----------
    if test_name == "bug_flash_odd_block_q":
        B, H, Q, KV, D = 1, 1, 129, 256, 128
        q = jnp.asarray(rng.uniform(-1.0, 1.0, (B, H, Q, D)), jnp.bfloat16)
        k = jnp.asarray(rng.uniform(-1.0, 1.0, (B, H, KV, D)), jnp.bfloat16)
        v = jnp.asarray(rng.choice([-1.0, 1.0], (B, H, KV, D)), jnp.bfloat16)
        # Boost alignment of q[128] with k[128] so dropping col 128 causes a sharp error
        q = q.at[0, 0, 128].set(jnp.sign(k[0, 0, 128]))
        v = v.at[0, 0, 128].set(1.0)
        v = v.at[0, 0, :128].set(-1.0)
        o = np.asarray(
            PS.flash_attn_fn(q, k, v, causal=True, block_q=129, block_k=128, sm_scale=0.125, interpret=interpret).astype(jnp.float32),
            np.float64,
        )
        qf, kf, vf = (np.asarray(t.astype(jnp.float32), np.float64) for t in (q, k, v))
        ref, _ = _ref_attn(qf, kf, vf, True, 0.125)
        ref_drop, _ = _ref_attn(qf[:, :, 128:129], kf[:, :, :128], vf[:, :, :128], False, 0.125)
        err = np.abs(o - ref)
        row128_spec = float(err[0, 0, 128].max())
        row128_drop = float(np.abs(o[0, 0, 128] - ref_drop[0, 0, 0]).max())
        return {
            "row128_err_vs_spec": row128_spec,
            "row128_err_vs_dropped_col128": row128_drop,
            "rows0_127_max_err": float(err[0, 0, :128].max()),
            "bug_reproduced": bool(row128_spec > 0.1 and row128_drop < 0.02),
        }

    if test_name == "bug_gmm_no_existing_out":
        M, K, N, G = 256, 256, 256, 4
        lhs = jnp.ones((M, K), jnp.bfloat16)
        rhs = jnp.zeros((G, K, N), jnp.bfloat16).at[0].set(1.0).at[1].set(2.0)
        gs = jnp.array([128, 32, 0, 0], jnp.int32)
        out_no_ex = np.asarray(PS.gmm_fn(lhs, rhs, gs, existing_out=None, tiling=(128, 128, 128), interpret=interpret), np.float32)
        out_ex = np.asarray(
            PS.gmm_fn(lhs, rhs, gs, existing_out=jnp.zeros((M, N), jnp.float32), tiling=(128, 128, 128), interpret=interpret),
            np.float32,
        )
        tail_max_no = float(np.abs(out_no_ex[160:]).max())
        tail_max_ex = float(np.abs(out_ex[160:]).max())
        return {
            "tile0_mean": float(out_no_ex[:128].mean()),
            "tile1_active_mean": float(out_no_ex[128:160].mean()),
            "tile1_unmasked_tail_mean": float(out_no_ex[160:].mean()),
            "tile1_unmasked_tail_max": tail_max_no,
            "with_existing_out_tail_max": tail_max_ex,
            # Note: on real TPU hardware, stale VMEM from tile 0 leaks into rows 160..255;
            # under CPU interpret=True, uninitialized refs may be filled with NaN or 0.
            "bug_reproduced": bool((tail_max_no > 1.0 or np.isnan(tail_max_no)) and tail_max_ex == 0.0),
        }

    if test_name == "bug_gmm_quant_midrun_reset":
        M, K, N, G = 256, 512, 256, 4
        lhs_np = np.zeros((M, K), np.float32)
        lhs_np[:, :256] = 1.0  # b_i = 0 contributes 256.0
        lhs_np[:, 256:] = 0.0  # b_i = 1 contributes 0.0
        out = np.asarray(
            PS.gmm_fn(
                jnp.asarray(lhs_np, jnp.bfloat16),
                jnp.ones((G, K, N), jnp.bfloat16),
                jnp.array([128, 128, 0, 0], jnp.int32),
                existing_out=jnp.full((M, N), 10.0, jnp.float32),
                rhs_scale=jnp.ones((G, 2, 1, N), jnp.float32),
                tiling=(128, 128, 128),
                quant_midrun_reset_bug=True,
                interpret=interpret,
            ),
            np.float32,
        )
        got_mean = float(out.mean())
        return {
            "expected": 266.0,
            "got_mean": got_mean,
            "got_min": float(out.min()),
            "got_max": float(out.max()),
            "b0_wiped_bug_reproduced": bool(abs(got_mean - 10.0) < 1e-3),
        }

    if test_name == "bug_flash_ab_oob":
        B, H, Q, KV, D = 1, 2, 200, 512, 128
        q = jnp.asarray(rng.uniform(-1.0, 1.0, (B, H, Q, D)), jnp.bfloat16)
        k = jnp.asarray(rng.uniform(-1.0, 1.0, (B, H, KV, D)), jnp.bfloat16)
        v = jnp.asarray(rng.uniform(-1.0, 1.0, (B, H, KV, D)), jnp.bfloat16)
        ab = jnp.zeros((B, H, Q, KV), jnp.float32)
        try:
            o = PS.flash_attn_fn(q, k, v, ab, causal=True, block_q=128, block_k=128, sm_scale=0.125, ab_oob_bug=True, interpret=interpret)
            o.block_until_ready()
            return {"ran": True, "shape": list(o.shape)}
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            return {"ran": False, "hardware_bounds_check_halt": "BoundsCheck" in msg, "error": msg[:800]}

    if test_name == "bug_ragged_negative_block":
        T, D = 4096, 128
        q = jnp.asarray(rng.uniform(-1 / 8, 1 / 8, (1, 8, D)), jnp.float32)
        k = jnp.asarray(rng.uniform(-1.0, 1.0, (1, T, D)), jnp.bfloat16)
        v = jnp.asarray(rng.choice([-1.0, 1.0], (1, T, D)), jnp.bfloat16)
        try:
            o, _, _ = PS.ragged_mqa_fn(q, k, v, jnp.asarray([100], jnp.int32), block_size=256, interpret=interpret)
            o.block_until_ready()
            return {"ran": True, "shape": list(o.shape)}
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            return {"ran": False, "hardware_bounds_check_halt": "BoundsCheck" in msg, "error": msg[:800]}

    # ---------- 4. Multi-chip v6e-8 pmap + ICI psum + cross-chip determinism ----------
    if test_name == "multichip_pmap_pallas_ici":
        n_dev = jax.local_device_count()
        if n_dev < 2:
            return {
                "skipped": True,
                "reason": f"single-device host ({n_dev} device); multi-chip check runs on v6e-8 (n_devices >= 2)",
                "device_count": n_dev,
            }
        H, Q, KV, D = 2, 256, 256, 128
        q0 = rng.uniform(-1.0, 1.0, (1, H, Q, D)).astype(np.float32)
        k0 = rng.uniform(-1.0, 1.0, (1, H, KV, D)).astype(np.float32)
        v0 = rng.choice([-1.0, 1.0], (1, H, KV, D)).astype(np.float32)
        q_rep = jnp.asarray(np.broadcast_to(q0, (n_dev, *q0.shape)), jnp.bfloat16)
        k_rep = jnp.asarray(np.broadcast_to(k0, (n_dev, *k0.shape)), jnp.bfloat16)
        v_rep = jnp.asarray(np.broadcast_to(v0, (n_dev, *v0.shape)), jnp.bfloat16)

        def _step(q, k, v):
            o, lse = PS.exp2_online_softmax_fn(q, k, v, block_q=128, block_k=128, sm_scale=0.125, interpret=interpret)
            o_f32 = o.astype(jnp.float32)
            o_sum = lax.psum(o_f32, axis_name="chip")
            return o_f32, o_sum, lse

        o_all, o_sum_all, lse_all = jax.pmap(_step, axis_name="chip")(q_rep, k_rep, v_rep)
        o_np = np.asarray(o_all, np.float64)
        s_np = np.asarray(o_sum_all, np.float64)
        lse_np = np.asarray(lse_all, np.float64)

        cross_chip_diff = float(np.abs(o_np - o_np[0:1]).max())
        lse_chip_diff = float(np.abs(lse_np - lse_np[0:1]).max())
        psum_err = float(np.abs(s_np - n_dev * o_np[0:1]).max())
        return {
            "skipped": False,
            "device_count": n_dev,
            "cross_chip_output_max_diff": cross_chip_diff,
            "cross_chip_lse_max_diff": lse_chip_diff,
            "ici_psum_max_err": psum_err,
            "deterministic_across_chips": bool(cross_chip_diff == 0.0 and lse_chip_diff == 0.0),
            "ici_psum_exact": bool(psum_err < 1e-4),
        }

    raise ValueError(f"Unknown test: {test_name}")


def _env_summary() -> dict[str, Any]:
    import jax

    devs = jax.devices()
    return {
        "jax": jax.__version__,
        "device_count": len(devs),
        "local_device_count": jax.local_device_count(),
        "devices": [str(d) for d in devs[:8]],
        "device_kind": devs[0].device_kind if devs else "unknown",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=HERE / "results_v6e.json", help="Output JSON path")
    ap.add_argument("--calibration", type=Path, default=None, help="Optional TPU calibration JSON fed into Level D bounds")
    ap.add_argument("--isolated", action="store_true", help="Run each test in its own subprocess (protects against BoundsCheck halts)")
    ap.add_argument("--skip-oob-halts", action="store_true", help="Skip OOB tests that may trigger TPU hardware BoundsCheck core halts")
    ap.add_argument("--interpret", action="store_true", help="Run Pallas kernels in CPU interpret mode (dry-run without TPU)")
    ap.add_argument("--tests", default="", help="Optional comma-separated subset of tests to run")
    # Internal worker flags
    ap.add_argument("--one", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--env-only", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.env_only:
        print("__ENV_JSON__" + json.dumps(_env_summary(), default=str), flush=True)
        return

    if args.one is not None:
        try:
            payload = {
                "ok": True,
                **run_single_test(args.one, interpret=args.interpret, calibration_path=args.calibration),
            }
        except Exception as e:
            payload = {
                "ok": False,
                "error": f"{type(e).__name__}: {e}"[:2000],
                "trace": traceback.format_exc()[-2000:],
            }
        print("__VAL_JSON__" + json.dumps(payload, default=str), flush=True)
        return

    selected = [t.strip() for t in args.tests.split(",") if t.strip()] if args.tests else list(ALL_TESTS)
    if args.skip_oob_halts:
        selected = [t for t in selected if t not in OOB_HALT_TESTS]

    t0 = time.monotonic()
    if args.isolated:
        # Never import jax / acquire libtpu lock in the parent process when spawning --one workers!
        env_p = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--env-only"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        env_info: dict[str, Any] = {"device_kind": "unknown", "device_count": 0}
        for line in reversed(env_p.stdout.splitlines()):
            if line.startswith("__ENV_JSON__"):
                env_info = json.loads(line[len("__ENV_JSON__") :])
                break
    else:
        env_info = _env_summary()

    results: dict[str, Any] = {
        "env": env_info,
        "mode": "isolated" if args.isolated else "in-process",
        "interpret": bool(args.interpret),
    }

    # If no explicit --calibration is passed, persist live calibration tests as they run and feed them
    # into all subsequent Level D bound checks within the same invocation (BUG-D09).
    cal_keys = {"exp_calibration", "exp2_calibration", "div_calibration", "rsqrt_calibration"}
    active_cal: Path | None = args.calibration
    tmp_cal_file: Path | None = None
    if active_cal is None and any(k in selected for k in cal_keys):
        fd, tmp_name = tempfile.mkstemp(prefix="pallaslean_live_cal_", suffix=".json")
        os.close(fd)
        tmp_cal_file = Path(tmp_name)
        active_cal = tmp_cal_file
        tmp_cal_file.write_text(json.dumps(results, indent=2, default=str) + "\n")

    print(
        f"=== TPU v6e Hardware Validation ({results['env']['device_kind']} x{results['env']['device_count']}, "
        f"mode={results['mode']}, interpret={args.interpret}, {len(selected)} tests) ===",
        flush=True,
    )

    try:
        for tname in selected:
            tt0 = time.monotonic()
            if args.isolated:
                cmd = [sys.executable, str(Path(__file__).resolve()), "--one", tname]
                if args.interpret:
                    cmd.append("--interpret")
                if active_cal is not None and active_cal.is_file():
                    cmd.extend(["--calibration", str(active_cal)])
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                parsed = None
                for line in reversed(p.stdout.splitlines()):
                    if line.startswith("__VAL_JSON__"):
                        parsed = json.loads(line[len("__VAL_JSON__") :])
                        break
                if parsed is None:
                    parsed = {
                        "ok": False,
                        "rc": p.returncode,
                        "error": (p.stderr.strip() or p.stdout.strip())[-1200:],
                    }
                parsed["seconds"] = round(time.monotonic() - tt0, 2)
                results[tname] = parsed
            else:
                try:
                    results[tname] = {
                        "ok": True,
                        **run_single_test(tname, interpret=args.interpret, calibration_path=active_cal),
                        "seconds": round(time.monotonic() - tt0, 2),
                    }
                except Exception as e:
                    results[tname] = {
                        "ok": False,
                        "error": f"{type(e).__name__}: {e}"[:2000],
                        "trace": traceback.format_exc()[-2000:],
                        "seconds": round(time.monotonic() - tt0, 2),
                    }
            if tmp_cal_file is not None and tname in cal_keys:
                tmp_cal_file.write_text(json.dumps(results, indent=2, default=str) + "\n")
            print(f"  {tname:32s} {json.dumps(results[tname], default=str)[:450]}", flush=True)
    finally:
        if tmp_cal_file is not None and tmp_cal_file.exists():
            tmp_cal_file.unlink()

    results["total_seconds"] = round(time.monotonic() - t0, 2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2, default=str) + "\n")
    print(f"Wrote {args.out} ({results['total_seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
