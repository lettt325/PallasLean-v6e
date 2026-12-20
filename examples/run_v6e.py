#!/usr/bin/env python3
"""Run the 100% portable TPU v6e formal verification suite (Levels A, B, C, D).

Zero external repositories required: traces and verifies all 15 real Pallas
kernels in `examples/portable_v6e_suite.py` targeting **TPU v6e (Trillium)**
by default (also supports `--target v7x`).

Levels verified:
  A  Z3 index / pipeline / termination / DMA / TPU v6e Mosaic MLIR,
     scoped (64 MiB default) & physical (128 MiB) VMEM, SMEM (1 MiB),
     and zero-accumulator checks
  C  SymPy + Z3 algebraic step recurrence, score/mask equivalence,
     causal/ragged skip soundness, RMSNorm+RoPE, and GMM partial-tile step
  D  Exact outward-rounded rational round-off bounds (incl. `exp2` + `DivModel`)
  B  Auto-generated Lean 4 proof certificates (`PallasLean/Certificates.lean`)
     machine-checked by `lake env lean`

Usage:
    .venv/bin/python examples/run_v6e.py
    .venv/bin/python examples/run_v6e.py --target v6e --scoped-vmem-mib 64
    .venv/bin/python examples/run_v6e.py --skip-lean --json-out /tmp/r.json
"""
from __future__ import annotations

import argparse
from fractions import Fraction as Fr
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import z3

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "frontend"))

import portable_v6e_suite as PS  # noqa: E402
from tpuverify.arch import DEFAULT_TARGET, get_arch  # noqa: E402
from tpuverify.cert_gen import generate_certificates_lean  # noqa: E402
from tpuverify.extract import extract  # noqa: E402
from tpuverify.level_c import (  # noqa: E402
    check_gmm_step,
    check_qk_norm_rope,
    check_scores,
    check_single_step_attn,
    check_skip,
    check_step,
)
from tpuverify.mosaic import analyze_mosaic, export  # noqa: E402
from tpuverify.obligations import Result, check_kernel  # noqa: E402
from tpuverify.roundoff import (  # noqa: E402
    DEFAULT_EXP_UE,
    AttnShape,
    DivModel,
    Exp2Model,
    ExpModel,
    dtype_chain,
    finite_mask_error,
    gmm_roundoff,
    load_v6e_calibration,
    online_exp2_normalized,
    online_normalized,
    qk_norm_rope_roundoff,
    softmax_then_pv,
)


def _with_dc_cert_model(cm: dict[str, Any], dc: dict[str, Any]) -> dict[str, Any]:
    return {
        **cm,
        "q_in_dtype": dc["q_in_dtype"],
        "k_in_dtype": dc["k_in_dtype"],
        "v_in_dtype": dc["v_in_dtype"],
        "qk_precision": dc["qk_precision"],
        "pv_precision": dc["pv_precision"],
    }


def _attn_shape_from_dc(
    dc: dict[str, Any],
    *,
    n_kv: int,
    head_dim: int,
    q_abs: Fr,
    k_abs: Fr,
    v_abs: Fr,
    scale: Fr,
    out_dtype: str | None = None,
) -> AttnShape:
    return AttnShape(
        n_kv=n_kv,
        head_dim=head_dim,
        q_abs=q_abs,
        k_abs=k_abs,
        v_abs=v_abs,
        scale=scale,
        p_cast=dc["p_cast"],
        out_dtype=dc["out_dtype"] if out_dtype is None else out_dtype,
        q_cast=dc["q_cast"],
        k_cast=dc["k_cast"],
        v_cast=dc["v_cast"],
        q_in_dtype=dc["q_in_dtype"],
        k_in_dtype=dc["k_in_dtype"],
        v_in_dtype=dc["v_in_dtype"],
        qk_precision=dc["qk_precision"],
        pv_precision=dc["pv_precision"],
    )


def _run_level_a(
    rows: list[Result],
    mosaic_list: list[dict[str, Any]],
    spec: dict[str, Any],
    *,
    target: str,
    scoped_vmem_bytes: int,
    label_override: str | None = None,
):
    label = label_override or spec["label"]
    mdls = extract(spec["fn"], *spec["args"], name=label, arg_names=spec["names"], target=target)
    exported: list[tuple[str, str]] = []
    try:
        exported = export(spec["fn"], *spec["args"], target=target)
    except Exception:
        exported = []
    for k_idx, mdl in enumerate(mdls):
        rows.extend(
            check_kernel(
                mdl,
                spec["requires"],
                fn_args=(spec["fn"], spec["args"]),
                target=target,
                scoped_vmem_bytes=scoped_vmem_bytes,
                k_idx=k_idx,
            )
        )
        if k_idx < len(exported):
            try:
                k_name, mlir_txt = exported[k_idx]
                ms = analyze_mosaic(
                    k_name,
                    mlir_txt,
                    len(mdl.blocks),
                    len(mdl.scratch_avals),
                    target=target,
                    scoped_vmem_bytes=scoped_vmem_bytes,
                )
                mosaic_list.append({
                    "kernel": label if len(mdls) == 1 else f"{label}#{k_idx}",
                    "target": ms.target,
                    "mosaic_name": ms.kernel_name,
                    "vmem_bytes": ms.vmem_bytes,
                    "smem_bytes": ms.smem_bytes,
                    "vmem_capacity_bytes": ms.vmem_capacity_bytes,
                    "scoped_vmem_bytes": ms.scoped_vmem_bytes,
                    "smem_capacity_bytes": ms.smem_capacity_bytes,
                    "fits_vmem": ms.fits_vmem,
                    "fits_scoped_vmem": ms.fits_scoped_vmem,
                    "fits_smem": ms.fits_smem,
                    "uses_accumulator": ms.uses_accumulator,
                    "op_counts": ms.op_counts,
                    "transform_funcs": ms.transform_funcs,
                    "f32_to_bf16_truncs": ms.f32_to_bf16_truncs,
                })
            except Exception:
                pass
    return mdls


def run_suite(
    *,
    target: str = DEFAULT_TARGET,
    scoped_vmem_bytes: int | None = None,
    calibration_path: Path | None = None,
    cert_out: Path | None = None,
    skip_lean: bool = False,
) -> dict[str, Any]:
    """Run Levels A, B, C, D on the full portable TPU v6e suite."""
    t0 = time.time()
    arch = get_arch(target)
    scoped = arch.scoped_vmem_default_bytes if scoped_vmem_bytes is None else int(scoped_vmem_bytes)

    rows: list[Result] = []
    mosaic_list: list[dict[str, Any]] = []
    models: dict[str, Any] = {}

    # ---------------- Level A + Level C across all 15 portable specs
    for spec in PS.all_specs():
        lbl = spec["label"]
        mdls = _run_level_a(rows, mosaic_list, spec, target=arch.key, scoped_vmem_bytes=scoped)
        mdl = mdls[0]
        models[lbl] = mdl

        if lbl == "v6e.qk_norm_rope":
            p = spec["params"]
            rows += check_qk_norm_rope(mdl, num_q=p["num_q"], num_kv=p["num_kv"], hd=p["hd"], eps=p["eps"])

        elif lbl == "v6e.flash_attn[single-step]":
            p = spec["params"]
            rows += check_single_step_attn(
                mdl, score_shape=(p["block_q"], p["kv_len"]), dh=p["dh"], scale=p["scale"]
            )

        elif lbl == "v6e.flash_attn[causal,multi-block]":
            p = spec["params"]
            bq, bk, dh = p["block_q"], p["block_k"], p["dh"]
            rows += check_step(mdl, PS.flash_roles(bq, bk, dh), (0, 1, 3, 1), None)
            rows += check_step(mdl, PS.flash_roles(bq, bk, dh), (0, 1, 3, 3), None, final=True)
            rows += check_step(mdl, PS.flash_roles(bq, bk, dh), (0, 1, 3, 0), None, init=True)
            res, cuts, ctx, pt, pre = check_scores(
                mdl, PS.flash_score_spec(bq, bk, dh, p["scale"], True), (bq, bk), None, {"q": 1, "k": 1}
            )
            rows += res
            q_len = p["q_len"]
            keep = lambda _ctx, _p, gi, gj, ql=q_len: z3.And(gj <= gi, gi < ql)
            rows.append(check_skip(mdl, cuts, ctx, pt, pre, keep, lambda gp: (gp[2] * bq, gp[3] * bk), (bq, bk)))

        elif lbl == "v6e.flash_attn[causal,odd_block_q=129]":
            p = spec["params"]
            bq, bk, dh = p["block_q"], p["block_k"], p["dh"]
            res, cuts, ctx, pt, pre = check_scores(
                mdl, PS.flash_score_spec(bq, bk, dh, p["scale"], True), (bq, bk), None, {"q": 1, "k": 1}
            )
            rows += res
            q_len = p["q_len"]
            keep = lambda _ctx, _p, gi, gj, ql=q_len: z3.And(gj <= gi, gi < ql)
            rows.append(check_skip(mdl, cuts, ctx, pt, pre, keep, lambda gp: (gp[2] * bq, gp[3] * bk), (bq, bk)))

        elif lbl == "v6e.ragged_mqa[requires_len>=256]":
            p = spec["params"]
            pf = {0: np.full((p["batch"],), p["seq"], np.int32)}
            last_k = p["seq"] // p["block"] - 1
            rows += check_step(mdl, PS.ragged_roles(p["heads"], p["block"], p["dh"]), (3, 5), pf)
            rows += check_step(mdl, PS.ragged_roles(p["heads"], p["block"], p["dh"]), (3, last_k), pf, final=True)
            rows += check_step(mdl, PS.ragged_roles(p["heads"], p["block"], p["dh"]), (3, 0), pf, init=True)
            res, cuts, ctx, pt, pre = check_scores(
                mdl,
                PS.ragged_score_spec(p["block"], p["dh"]),
                (p["heads"], p["block"]),
                spec["requires"],
                {"q": 1, "k": 1},
            )
            rows += res
            rows.append(
                check_skip(
                    mdl, cuts, ctx, pt, pre, PS.ragged_keep, lambda gp: (0, gp[1] * p["block"]), (p["heads"], p["block"])
                )
            )

        elif lbl == "v6e.gmm[with_existing_out]":
            tm, tk, tn = spec["params"]["tiling"]
            rows += check_gmm_step(mdl, tm=tm, tk=tk, tn=tn)

        elif lbl == "v6e.exp2_online_softmax":
            p = spec["params"]
            bq, bk, dh = p["block_q"], p["block_k"], p["dh"]
            e2_roles = PS.exp2_roles(bq, bk, dh)
            rows += check_step(mdl, e2_roles, (0, 1, 3, 0), None, init=True, base="exp2", unnormalized_acc=True)
            rows += check_step(mdl, e2_roles, (0, 1, 3, 1), None, base="exp2", unnormalized_acc=True)
            rows += check_step(mdl, e2_roles, (0, 1, 3, 3), None, final=True, base="exp2", unnormalized_acc=True)
            res, cuts, ctx, pt, pre = check_scores(
                mdl, PS.exp2_score_spec(bq, bk, dh, p["scale"]), (bq, bk), None, {"q": 1, "k": 1}
            )
            rows += res
            q_len = p["q_len"]
            keep = lambda _ctx, _p, gi, gj, ql=q_len: z3.And(gj <= gi, gi < ql)
            rows.append(check_skip(mdl, cuts, ctx, pt, pre, keep, lambda gp: (gp[2] * bq, gp[3] * bk), (bq, bk)))

        elif lbl == "v6e.vmem_overflow_guard" and arch.key == "v6e" and scoped < 96 * 1024 * 1024:
            # Also verify that raising scoped VMEM to 96 MiB (<= 128 MiB physical v6e VMEM) proves it!
            _run_level_a(
                rows,
                mosaic_list,
                spec,
                target=arch.key,
                scoped_vmem_bytes=96 * 1024 * 1024,
                label_override="v6e.vmem_overflow_guard[scoped=96MiB]",
            )

    # ---------------- Level D: exact rational rounding bounds
    cal_file = calibration_path
    if cal_file is None:
        cand = ROOT / "validate" / f"results_{arch.key}.json"
        if cand.is_file():
            cal_file = cand
    if cal_file is not None and cal_file.is_file():
        cal = load_v6e_calibration(cal_file)
        em = cal["exp_model"]
        em2 = cal["exp2_model"]
        dm = cal["div_model"]
        rsqrt_u = cal["rsqrt_u"]
        cal_source = f"TPU-measured ({cal_file.name}, {cal.get('device_kind', arch.device_kind)})"
    else:
        em = ExpModel(ue=DEFAULT_EXP_UE, etae=Fr(2) ** -126)
        em2 = Exp2Model(ue2=Fr(1, 2**21), etae2=Fr(2) ** -126)
        dm = DivModel(u_div=Fr(1, 2**22), eta=Fr(2) ** -126)
        rsqrt_u = Fr(1, 2**22)
        cal_source = "conservative default (not yet hardware-calibrated)"

    d_rows: list[dict[str, Any]] = []

    # 1) v6e.flash_attn[single-step]
    dc_ss = dtype_chain(models["v6e.flash_attn[single-step]"])
    r_ss = softmax_then_pv(
        _attn_shape_from_dc(
            dc_ss, n_kv=1024, head_dim=128, q_abs=Fr(1), k_abs=Fr(1), v_abs=Fr(1), scale=Fr(1, 8), out_dtype="bfloat16"
        ),
        em,
        div_model=dm,
    )
    d_rows.append(dict(
        kernel="v6e.flash_attn[single-step]",
        requires="|q|,|k|,|v|<=1, kv=1024, d=128, scale=1/8",
        f32_to_bf16_casts=[list(c[2]) for c in dc_ss["f32_to_bf16"]],
        implicit_mxu_bf16=list(dc_ss["implicit_mxu_bf16"]),
        eps_abs=float(r_ss["eps_abs"]),
        mask_abs_err=0.0,
        spec_tol=float(Fr(1, 100)),
        eps_frac=r_ss["eps_abs"],
        mask_frac=Fr(0),
        tol_frac=Fr(1, 100),
        cert_model=_with_dc_cert_model(r_ss["cert_model"], dc_ss),
        terms={k: float(v) for k, v in r_ss["terms"].items()},
    ))

    # 2) v6e.flash_attn[causal,multi-block]
    dc_mb = dtype_chain(models["v6e.flash_attn[causal,multi-block]"])
    r_mb = online_normalized(
        _attn_shape_from_dc(
            dc_mb, n_kv=512, head_dim=128, q_abs=Fr(1), k_abs=Fr(1), v_abs=Fr(1), scale=Fr(1, 8), out_dtype="bfloat16"
        ),
        em,
        n_blocks=4,
        block=128,
        div_model=dm,
    )
    mf_mb = finite_mask_error(512, Fr(16), Fr(1), base2=False)
    d_rows.append(dict(
        kernel="v6e.flash_attn[causal,multi-block]",
        requires="|q|,|k|,|v|<=1, kv=512 (4x128), d=128, scale=1/8",
        f32_to_bf16_casts=[list(c[2]) for c in dc_mb["f32_to_bf16"]],
        implicit_mxu_bf16=list(dc_mb["implicit_mxu_bf16"]),
        eps_abs=float(r_mb["eps_abs"]),
        mask_abs_err=float(mf_mb),
        spec_tol=float(Fr(1, 100)),
        eps_frac=r_mb["eps_abs"],
        mask_frac=mf_mb,
        s_abs=Fr(16),
        tol_frac=Fr(1, 100),
        cert_model=_with_dc_cert_model(r_mb["cert_model"], dc_mb),
        terms={k: float(v) for k, v in r_mb["terms"].items()},
    ))

    # 3) v6e.ragged_mqa[requires_len>=256]
    dc_rm = dtype_chain(models["v6e.ragged_mqa[requires_len>=256]"])
    r_rm = online_normalized(
        _attn_shape_from_dc(
            dc_rm, n_kv=4096, head_dim=128, q_abs=Fr(1, 8), k_abs=Fr(1), v_abs=Fr(1), scale=Fr(1), out_dtype="float32"
        ),
        em,
        n_blocks=16,
        block=256,
        div_model=dm,
    )
    mf_rm = finite_mask_error(4096, Fr(16), Fr(1), base2=False)
    d_rows.append(dict(
        kernel="v6e.ragged_mqa[requires_len>=256]",
        requires="|q|<=1/8, |k|,|v|<=1, T=4096 (16x256), d=128",
        f32_to_bf16_casts=[list(c[2]) for c in dc_rm["f32_to_bf16"]],
        implicit_mxu_bf16=list(dc_rm["implicit_mxu_bf16"]),
        eps_abs=float(r_rm["eps_abs"]),
        mask_abs_err=float(mf_rm),
        spec_tol=float(Fr(1, 1000)),
        eps_frac=r_rm["eps_abs"],
        mask_frac=mf_rm,
        s_abs=Fr(16),
        tol_frac=Fr(1, 1000),
        cert_model=_with_dc_cert_model(r_rm["cert_model"], dc_rm),
        terms={k: float(v) for k, v in r_rm["terms"].items()},
    ))

    # 4) v6e.qk_norm_rope
    dc_qkr = dtype_chain(models["v6e.qk_norm_rope"])
    r_qkr = qk_norm_rope_roundoff(
        hd=128,
        x_abs=Fr(1),
        w_abs=Fr(1),
        min_rms=Fr(1, 2),
        out_dtype="bfloat16",
        eps=Fr(1, 1_000_000),
        rsqrt_u=rsqrt_u,
        cs_abs=Fr(1),
        cs_dtype="bfloat16",
    )
    d_rows.append(dict(
        kernel="v6e.qk_norm_rope",
        requires="|qkv|<=1, |w|<=1, |cos_sin|<=1, rms>=1/2, hd=128",
        f32_to_bf16_casts=[list(c[2]) for c in dc_qkr["f32_to_bf16"]],
        implicit_mxu_bf16=list(dc_qkr["implicit_mxu_bf16"]),
        eps_abs=float(r_qkr["eps_abs"]),
        mask_abs_err=0.0,
        spec_tol=float(Fr(1, 25)),
        eps_frac=r_qkr["eps_abs"],
        mask_frac=Fr(0),
        tol_frac=Fr(1, 25),
        cert_model=r_qkr["cert_model"],
        terms={k: float(v) for k, v in r_qkr["terms"].items()},
    ))

    # 5) v6e.gmm[with_existing_out]
    dc_gmm = dtype_chain(models["v6e.gmm[with_existing_out]"])
    r_gmm = gmm_roundoff(k_dim=256, tiles_k=2, lhs_abs=Fr(1), rhs_abs=Fr(1, 16), out_dtype="float32")
    d_rows.append(dict(
        kernel="v6e.gmm[with_existing_out]",
        requires="|lhs|<=1, |rhs|<=1/16, K=256 (2x128), acc=f32",
        f32_to_bf16_casts=[list(c[2]) for c in dc_gmm["f32_to_bf16"]],
        implicit_mxu_bf16=list(dc_gmm["implicit_mxu_bf16"]),
        eps_abs=float(r_gmm["eps_abs"]),
        mask_abs_err=0.0,
        spec_tol=float(Fr(1, 5000)),
        eps_frac=r_gmm["eps_abs"],
        mask_frac=Fr(0),
        tol_frac=Fr(1, 5000),
        cert_model=r_gmm["cert_model"],
        terms={k: float(v) for k, v in r_gmm["terms"].items()},
    ))

    # 6) v6e.exp2_online_softmax (exp2 + LOG2E)
    dc_e2 = dtype_chain(models["v6e.exp2_online_softmax"])
    r_e2 = online_exp2_normalized(
        _attn_shape_from_dc(
            dc_e2, n_kv=512, head_dim=128, q_abs=Fr(1), k_abs=Fr(1), v_abs=Fr(1), scale=Fr(1, 8), out_dtype="bfloat16"
        ),
        em2,
        n_blocks=4,
        block=128,
        div_model=dm,
    )
    mf_e2 = finite_mask_error(512, Fr(24), Fr(1), base2=True)
    d_rows.append(dict(
        kernel="v6e.exp2_online_softmax",
        requires="|q|,|k|,|v|<=1, kv=512 (4x128), d=128, scale=1/8, exp2+LOG2E+bf16 PV",
        f32_to_bf16_casts=[list(c[2]) for c in dc_e2["f32_to_bf16"]],
        implicit_mxu_bf16=list(dc_e2["implicit_mxu_bf16"]),
        eps_abs=float(r_e2["eps_abs"]),
        lse_eps_abs=float(r_e2["lse_eps_abs"]),
        mask_abs_err=float(mf_e2),
        spec_tol=float(Fr(1, 50)),
        eps_frac=r_e2["eps_abs"],
        mask_frac=mf_e2,
        s_abs=Fr(24),
        tol_frac=Fr(1, 50),
        cert_model=_with_dc_cert_model(r_e2["cert_model"], dc_e2),
        terms={k: float(v) for k, v in r_e2["terms"].items()},
    ))

    # ---------------- Level B: Lean 4 certificate generation & machine check
    cert_path = cert_out if cert_out is not None else (ROOT / "PallasLean" / "Certificates.lean")
    cert_lean = generate_certificates_lean(
        [r._asdict() for r in rows],
        d_rows,
        mosaic_list,
        target=arch.key,
        scoped_vmem_bytes=scoped,
        include_builtin_algebra=True,
    )
    cert_path.parent.mkdir(parents=True, exist_ok=True)
    cert_path.write_text(cert_lean, encoding="utf-8")

    lean_status = "SKIPPED"
    lean_sec = 0.0
    lean_stderr = ""
    if not skip_lean:
        env = os.environ.copy()
        elan_bin = os.path.expanduser("~/.elan/bin")
        if os.path.isdir(elan_bin):
            env["PATH"] = f"{elan_bin}:{env.get('PATH', '')}"
        lt0 = time.time()
        try:
            proc = subprocess.run(
                ["lake", "env", "lean", str(cert_path)],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=300,
            )
            lean_status = "PROVED" if proc.returncode == 0 else "FAILED"
            combined = "\n".join(x for x in (proc.stdout.strip(), proc.stderr.strip()) if x)
            lean_stderr = combined[-1200:] if proc.returncode != 0 else ""
        except FileNotFoundError:
            lean_status = "SKIPPED (lake not installed)"
        lean_sec = round(time.time() - lt0, 1)

    d_json = [
        {k: v for k, v in d.items() if k not in ("eps_frac", "tol_frac", "mask_frac", "s_abs", "cert_model")}
        for d in d_rows
    ]
    counts: dict[str, int] = {}
    for r in rows:
        counts[r.status] = counts.get(r.status, 0) + 1

    return {
        "meta": {
            "suite": "portable_v6e_suite",
            "target": f"TPU {arch.key} ({arch.device_kind})",
            "arch": arch.key,
            "vmem_capacity_bytes": arch.vmem_capacity_bytes,
            "scoped_vmem_bytes": scoped,
            "smem_capacity_bytes": arch.smem_capacity_bytes,
            "num_accumulators": arch.num_accumulators,
        },
        "seconds": round(time.time() - t0, 1),
        "counts": counts,
        "lean_certificates": {
            "status": lean_status,
            "file": str(cert_path.relative_to(ROOT)) if cert_path.is_relative_to(ROOT) else str(cert_path),
            "seconds": lean_sec,
            "stderr": lean_stderr,
        },
        "results": [r._asdict() for r in rows],
        "level_d": d_json,
        "mosaic": mosaic_list,
        "calibration": {
            "exp_ue": float(em.ue),
            "exp2_ue2": float(em2.ue2),
            "div_u": float(dm.u_div),
            "rsqrt_u": float(rsqrt_u),
            "eta": float(em.etae),
            "source": cal_source,
        },
    }


def write_report(out: dict[str, Any], report_path: Path) -> None:
    meta = out["meta"]
    lines = [
        f"# PallasLean-v6e Verification Report (Target: {meta['target']})",
        "",
        f"Portable zero-external-repo suite (`examples/portable_v6e_suite.py`), "
        f"scoped VMEM limit `{meta['scoped_vmem_bytes'] // (1024 * 1024)} MiB` "
        f"(physical `{meta['vmem_capacity_bytes'] // (1024 * 1024)} MiB`, "
        f"SMEM `{meta['smem_capacity_bytes'] // 1024} KiB`, "
        f"accumulators `{meta['num_accumulators']}`), "
        f"{out['seconds']} s total.",
        "",
        f"- **Obligation counts**: `{json.dumps(out['counts'])}`",
        f"- **Lean 4 certificate check** (`{out['lean_certificates']['file']}`): "
        f"**{out['lean_certificates']['status']}** ({out['lean_certificates']['seconds']} s)",
        f"- **Level D hardware model**: `ue={out['calibration']['exp_ue']:.3g}`, "
        f"`ue2={out['calibration']['exp2_ue2']:.3g}`, `u_div={out['calibration']['div_u']:.3g}`, "
        f"`rsqrt_u={out['calibration'].get('rsqrt_u', 0.0):.3g}` "
        f"({out['calibration']['source']})",
        "",
        "## Mosaic MLIR Memory & Hardware Profile",
        "",
        "| kernel | Mosaic `@fn` | VMEM (KiB) | scoped limit | fits scoped | fits physical | SMEM (B) | accum? | f32->bf16 |",
        "|---|---|---:|---:|---|---|---:|---|---:|",
    ]
    for ms in out["mosaic"]:
        lines.append(
            f"| `{ms['kernel']}` | `@{ms['mosaic_name']}` | {ms['vmem_bytes'] / 1024:.1f} | "
            f"{ms['scoped_vmem_bytes'] // (1024 * 1024)} MiB | "
            f"{'YES' if ms['fits_scoped_vmem'] else 'NO'} | "
            f"{'YES' if ms['fits_vmem'] else 'NO'} | "
            f"{ms['smem_bytes']} | {'YES' if ms['uses_accumulator'] else 'no'} | {ms['f32_to_bf16_truncs']} |"
        )

    lines += [
        "",
        "## Level D: Exact Rational Floating-Point Rounding Bounds",
        "",
        "| kernel | requires | f32->bf16 casts | eps (abs) | spec_tol | status |",
        "|---|---|---|---:|---:|---|",
    ]
    for d in out["level_d"]:
        total_err = d["eps_abs"] + d.get("mask_abs_err", 0.0)
        st = "PROVED" if total_err <= d["spec_tol"] else "FAILED"
        req_cell = str(d["requires"]).replace("|", "\\|")
        lines.append(
            f"| `{d['kernel']}` | {req_cell} | `{d['f32_to_bf16_casts']}` | "
            f"{d['eps_abs']:.4g} | {d['spec_tol']:.4g} | **{st}** |"
        )

    lines += ["", "## Level A & Level C Per-Kernel Obligations"]
    cur = None
    for r in out["results"]:
        if r["kernel"] != cur:
            cur = r["kernel"]
            lines += ["", f"### `{cur}`", "", "| status | obligation | detail |", "|---|---|---|"]
        det = (r["detail"] or "").replace("|", "/")
        if r["cex"]:
            det += f" — counterexample `{json.dumps(r['cex'])}`"
        lines.append(f"| **{r['status']}** | `{r['name']}` | {det} |")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", default=DEFAULT_TARGET, help="TPU target arch: v6e (default) or v7x")
    ap.add_argument("--scoped-vmem-mib", type=int, default=None, help="Scoped VMEM limit in MiB (default: 64)")
    ap.add_argument("--calibration", type=Path, default=None, help="Optional TPU calibration JSON (e.g. validate/results_v6e.json)")
    ap.add_argument("--cert-out", type=Path, default=ROOT / "PallasLean" / "Certificates.lean", help="Lean 4 certificate output path")
    ap.add_argument("--json-out", type=Path, default=HERE / "results_v6e.json", help="JSON results output path")
    ap.add_argument("--report-out", type=Path, default=ROOT / "REPORT_v6e.md", help="Markdown report output path")
    ap.add_argument("--skip-lean", action="store_true", help="Skip `lake env lean` certificate type-check")
    args = ap.parse_args()

    scoped = args.scoped_vmem_mib * 1024 * 1024 if args.scoped_vmem_mib is not None else None
    out = run_suite(
        target=args.target,
        scoped_vmem_bytes=scoped,
        calibration_path=args.calibration,
        cert_out=args.cert_out,
        skip_lean=args.skip_lean,
    )
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")
    write_report(out, args.report_out)

    print(
        f"Verified {len(out['results'])} obligations across {len(out['mosaic'])} kernels "
        f"(target={out['meta']['arch']}) in {out['seconds']}s: {out['counts']} | "
        f"Lean cert: {out['lean_certificates']['status']} ({out['lean_certificates']['seconds']}s)"
    )
    if out["lean_certificates"]["status"] == "FAILED":
        print("Lean stderr:\n" + out["lean_certificates"]["stderr"], file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
