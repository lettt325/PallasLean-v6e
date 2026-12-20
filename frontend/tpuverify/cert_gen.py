"""Generate machine-checked Lean 4 proof certificates (`PallasLean/Certificates.lean`)
for verified Cloud TPU Pallas/Mosaic kernels (TPU v6e default, TPU v7x compatible).

Key soundness invariants enforced here (fixing BUG-B01, BUG-B02, BUG-B03, BUG-D03, BUG-D10):
* **BUG-B02**: `results` is actively inspected. When `results` is non-empty, positive
  memory / tolerance / `SatisfiesSpec` / algebraic certificates are emitted ONLY for
  kernels with >= 1 `PROVED` obligation and ZERO `FAILED` or `UNKNOWN` obligations
  (and attention kernels additionally require >= 1 `PROVED` `C:*` obligation).
  Failed negative-bug kernels receive explicit `refute_*` theorems instead of positive
  certificates. Passing `results=[]` remains backward-compatible for standalone unit tests.
* **BUG-B03**: No hardcoded external-repo `sglang.*` / `maxtext.*` or nonexistent
  `kimi_attn_res_decode` theorems are emitted into portable `v6e` certificates. Section 3
  is generated dynamically from the verified/refuted kernels actually in `results`.
* **BUG-B01 (Non-Vacuous Concrete Rounding Proofs)**:
  - For every proved Level D kernel with `cert_model`, emits `theorem round_cert_<kid>`
    proving `<ExactFormula>(concrete kernel & calibrated hw params) ≤ eps_rat` inside
    Lean 4 with ZERO unproven hypotheses (chaining `<Formula>_le_fast` with `norm_num`
    on the polynomial `<Formula>Fast` bound; passing `eps_frac = Fr(0)` or any
    `eps_frac < <ExactFormula>(...)` FAILS Lean 4 type-checking!).
  - Emits `theorem satisfies_cert_<kid>` and `theorem tol_cert_<kid>` whose rounding
    and finite-mask hypotheses bind `<ExactFormula>(...)` and `finiteMaskBound(...)`
    directly and chain `round_cert_<kid>` and `mask_bound_cert_<kid>` into
    `satisfiesSpec_of_triangle` / `triangle`.
  - Every hardware calibration equality (`hue`, `heta`, `hud`, `hed`) in model grounding
    theorems is actively substituted (zero unused `_hue`/`_heta`/`_hud`/`_hed` binders).
* **BUG-D03 / BUG-D10**: Rejects negative `eps_frac`, `mask_frac`, or `tol_frac`
  with `ValueError`; enforces non-vacuous `finiteMaskBound` / `finiteMaskBound2` proofs.
"""
from __future__ import annotations

from fractions import Fraction as Fr
import math
import re
from typing import Any, NamedTuple

from .arch import DEFAULT_TARGET, TPUArchSpec, get_arch
from .roundoff import (
    DEFAULT_DIV_U,
    DEFAULT_EXP2_UE,
    DEFAULT_EXP_UE,
    DEFAULT_RSQRT_U,
    ETA,
    U,
    _LN2_UP,
    _LOG2E_LO,
    _LOG2E_UP,
    _f32_bracket_err_and_abs,
    _f32_rep_err,
    _operand_cast_err,
)


def _ident(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_]", "_", name)
    s = re.sub(r"_+", "_", s).strip("_")
    if s and s[0].isdigit():
        s = f"k_{s}"
    return s.lower()


def _outward_rat(q: Fr, denom: int = 10**9) -> Fr:
    """Outward-rounded rational upper bound `q_up >= q` with denominator `<= denom`."""
    if q < 0:
        raise ValueError(f"Expected non-negative rational error bound, got {q}")
    num_ceil = (q.numerator * denom + q.denominator - 1) // q.denominator
    return Fr(num_ceil, denom)


def _fmt_mib(num_bytes: int) -> str:
    mib = 1024 * 1024
    if num_bytes % mib == 0:
        return f"{num_bytes // mib} MiB"
    return f"{num_bytes / mib:.1f} MiB"


def _fmt_rat_lean(q: Fr) -> str:
    if q == 0:
        return "0"
    if q.denominator == 1:
        return f"({q.numerator} : ℝ)"
    return f"(({q.numerator} : ℝ) / {q.denominator})"


def _is_attention_kernel(d: dict) -> bool:
    model = d.get("cert_model") or d.get("model") or {}
    kind = str(model.get("kind", ""))
    if kind in ("softmax_then_pv", "online_normalized", "online_exp2_normalized"):
        return True
    name = str(d.get("kernel", "")).lower()
    return any(tok in name for tok in ("flash_attn", "ragged_mqa", "exp2_online_softmax"))


def _classify_results(results: list[dict]) -> tuple[set[str], set[str], dict[str, list[dict]]]:
    """Partition kernels in `results` into `(certified, failed, by_kernel)`."""
    by_kernel: dict[str, list[dict]] = {}
    for r in results:
        k = r.get("kernel")
        if not k:
            continue
        by_kernel.setdefault(str(k), []).append(r)

    certified: set[str] = set()
    failed: set[str] = set()
    for k, rs in by_kernel.items():
        statuses = {str(r.get("status", "")) for r in rs}
        has_bad = bool(statuses & {"FAILED", "UNKNOWN"})
        has_proved = "PROVED" in statuses
        if has_bad:
            failed.add(k)
        elif has_proved:
            certified.add(k)
    return certified, failed, by_kernel


def _has_level_c_proved(rs: list[dict]) -> bool:
    return any(
        str(r.get("status", "")) == "PROVED" and str(r.get("name", "")).startswith("C:")
        for r in rs
    )


# ---------------------------------------------------------------------------
# Exact & Fast Polynomial Mirrors of `PallasLean/Rounding.lean` Formulas
# ---------------------------------------------------------------------------

def _pow_cubic(m: int, u: Fr) -> Fr:
    return 1 + m * u + Fr(m * (m - 1), 2) * (u ** 2) + (m * u) ** 3


def _tree_sum_exact(n: int, u: Fr, eta: Fr, asum: Fr, esum: Fr) -> Fr:
    g = (1 + u) ** (n - 1)
    return g * esum + (g - 1) * asum + (n - 1) * g * eta


def _tree_sum_fast(n: int, u: Fr, eta: Fr, asum: Fr, esum: Fr) -> Fr:
    g = _pow_cubic(n - 1, u)
    return g * esum + (g - 1) * asum + (n - 1) * g * eta


def _rel_sum_rel_exact(n: int, u: Fr, rho: Fr) -> Fr:
    g = (1 + u) ** (n - 1)
    return g * rho + (g - 1)


def _rel_sum_eta_exact(n: int, u: Fr, eta: Fr, e_leaf: Fr) -> Fr:
    g = (1 + u) ** (n - 1)
    return g * (n * e_leaf + (n - 1) * eta)


def _rel_sum_rel_fast(n: int, u: Fr, rho: Fr) -> Fr:
    g = _pow_cubic(n - 1, u)
    return g * rho + (g - 1)


def _rel_sum_eta_fast(n: int, u: Fr, eta: Fr, e_leaf: Fr) -> Fr:
    g = _pow_cubic(n - 1, u)
    return g * (n * e_leaf + (n - 1) * eta)


def _mul_pair_rel(r1: Fr, r2: Fr, u: Fr) -> Fr:
    return (1 + r1) * (1 + r2) * (1 + u) - 1


def _mul_pair_add(r1: Fr, e1: Fr, r2: Fr, e2: Fr, max1: Fr, max2: Fr, u: Fr, eta: Fr) -> Fr:
    return (1 + u) * ((1 + r2) * max2 * e1 + (1 + r1) * max1 * e2 + e1 * e2) + eta


def _rnd_b(u: Fr, eta: Fr, x_abs: Fr) -> Fr:
    return u * x_abs + eta


def _cond_rnd_b(u_out: Fr, eta_out: Fr, x_abs: Fr) -> Fr:
    return Fr(0) if u_out == 0 else _rnd_b(u_out, eta_out, x_abs)


def _online_iter_exact(k: int, A: Fr, B: Fr, C: Fr, D: Fr, R0: Fr, e0: Fr) -> tuple[Fr, Fr]:
    rk = R0 - 1
    ek = e0
    for _ in range(k):
        Rk = rk + 1
        rk = A * Rk - 1
        ek = B * ek + C * Rk + D
    return rk, ek


def _online_iter_fast(k: int, A: Fr, B: Fr, C: Fr, D: Fr, R0: Fr, e0: Fr) -> tuple[Fr, Fr]:
    gA = _pow_cubic(k, A - 1)
    gB = _pow_cubic(k, B - 1)
    return gA * R0 - 1, gB * e0 + k * gB * (C * R0 + D)


def _attn_cast_params(model: dict[str, Any]) -> tuple[Fr, Fr, Fr, Fr, Fr, Fr, Fr, Fr, Fr, Fr, Fr, Fr]:
    """Extract `(r_q, e_q, r_k, e_k, u_qk_mul, r_pc, e_pc, r_v, e_v, u_pv_mul, u_out, eta_out)`."""
    u32 = U["float32"]
    q_cast = str(model.get("q_cast", "bfloat16"))
    k_cast = str(model.get("k_cast", "bfloat16"))
    p_cast = str(model.get("p_cast", "bfloat16"))
    v_cast = str(model.get("v_cast", "bfloat16"))
    out_dtype = str(model.get("out_dtype", "float32"))

    q_in = str(model.get("q_in_dtype", "float32" if q_cast in ("float32", "bf16x3") else q_cast))
    k_in = str(model.get("k_in_dtype", "float32" if k_cast in ("float32", "bf16x3") else k_cast))
    v_in = str(model.get("v_in_dtype", "float32" if v_cast in ("float32", "bf16x3") else v_cast))
    qk_prec = str(
        model.get(
            "qk_precision",
            "highest"
            if ("float32" in (q_cast, k_cast))
            else ("high" if ("bf16x3" in (q_cast, k_cast)) else "default"),
        )
    )
    pv_prec = str(
        model.get(
            "pv_precision",
            "highest"
            if ("float32" in (p_cast, v_cast))
            else ("high" if ("bf16x3" in (p_cast, v_cast)) else "default"),
        )
    )

    r_q, e_q = _operand_cast_err(q_in, q_cast, qk_prec)
    r_k, e_k = _operand_cast_err(k_in, k_cast, qk_prec)
    needs_qk_mul = (
        (qk_prec in ("high", "highest") and ("float32" in (q_in, k_in)))
        or (q_cast == "float32" or k_cast == "float32")
    )
    u_qk_mul = u32 if needs_qk_mul else Fr(0)

    if p_cast != "float32":
        r_pc, e_pc = _operand_cast_err("float32", p_cast, pv_prec)
    else:
        r_pc, e_pc = Fr(0), Fr(0)
    r_v, e_v = _operand_cast_err(v_in, v_cast, pv_prec)
    u_pv_mul = (
        u32
        if (p_cast == "float32" or v_cast == "float32" or pv_prec in ("high", "highest"))
        else Fr(0)
    )
    u_out = Fr(0) if out_dtype == "float32" else U[out_dtype]
    eta_out = Fr(0) if out_dtype == "float32" else ETA[out_dtype]
    return r_q, e_q, r_k, e_k, u_qk_mul, r_pc, e_pc, r_v, e_v, u_pv_mul, u_out, eta_out


class _FormulaCertSpec(NamedTuple):
    exact_val: Fr
    fast_val: Fr
    exact_expr: str
    fast_expr: str
    round_cert_lines: list[str]


def _build_formula_cert_spec(kid: str, kname: str, model: dict[str, Any], eps_fr: Fr) -> _FormulaCertSpec | None:
    """Build exact & fast rational values and Lean 4 `round_cert_<kid>` proof lines."""
    kind = str(model.get("kind", ""))
    u32 = U["float32"]
    eta32 = ETA["float32"]
    f = _fmt_rat_lean
    eps_lean = f(eps_fr)

    if kind == "gmm":
        tiles_k = int(model.get("tiles_k", 2))
        tk = int(model["tk"]) if "tk" in model else int(model.get("k_dim", 256)) // tiles_k
        lhs_abs = Fr(model["lhs_abs"])
        rhs_abs = Fr(model["rhs_abs"])
        out_dt = str(model.get("out_dtype", "float32"))
        u_out = Fr(0) if out_dt == "float32" else U[out_dt]
        eta_out = Fr(0) if out_dt == "float32" else ETA[out_dt]

        tile_asum = tk * lhs_abs * rhs_abs
        e_tile_e = _tree_sum_exact(tk, u32, eta32, tile_asum, tk * eta32)
        e_acc_e = _tree_sum_exact(tiles_k, u32, eta32, tiles_k * tile_asum, tiles_k * e_tile_e)
        exact_val = e_acc_e + _cond_rnd_b(u_out, eta_out, tiles_k * tile_asum + e_acc_e)

        e_tile_f = _tree_sum_fast(tk, u32, eta32, tile_asum, tk * eta32)
        e_acc_f = _tree_sum_fast(tiles_k, u32, eta32, tiles_k * tile_asum, tiles_k * e_tile_f)
        fast_val = e_acc_f + _cond_rnd_b(u_out, eta_out, tiles_k * tile_asum + e_acc_f)

        args_s = f"{tk} {tiles_k} {f(u32)} {f(eta32)} {f(lhs_abs)} {f(rhs_abs)} {f(u_out)} {f(eta_out)}"
        exact_expr = f"gmmErrFormula {args_s}"
        fast_expr = f"gmmErrFormulaFast {args_s}"
        proof = [
            f"/-- `{kname}`: machine-checked Lean 4 concrete round-off certificate (`gmmErrFormula ≤ {eps_fr}`). -/",
            f"theorem round_cert_{kid} :",
            f"    {exact_expr} ≤ {eps_lean} := by",
            f"  have hfast : {exact_expr} ≤ {fast_expr} :=",
            f"    gmmErrFormula_le_fast {tk} {tiles_k} " + " ".join(["(by norm_num)"] * 7),
            f"  have hbound : {fast_expr} ≤ {eps_lean} := by",
            "    norm_num [gmmErrFormulaFast, treeSumBoundFast, powUpBinomCubic, rndBound]",
            "  exact hfast.trans hbound",
            "",
        ]
        return _FormulaCertSpec(exact_val, fast_val, exact_expr, fast_expr, proof)

    if kind == "quant_gmm":
        tiles_k = int(model.get("tiles_k", 2))
        tk = int(model["tk"]) if "tk" in model else int(model.get("k_dim", 256)) // tiles_k
        num_q = int(model.get("num_q_blocks", 1))
        lhs_abs = Fr(model["lhs_abs"])
        rhs_abs = Fr(model["rhs_abs"])
        scale_abs = Fr(model.get("scale_abs", Fr(1)))
        existing_abs = Fr(model.get("existing_abs", Fr(0)))
        out_dt = str(model.get("out_dtype", "float32"))
        u_out = Fr(0) if out_dt == "float32" else U[out_dt]
        eta_out = Fr(0) if out_dt == "float32" else ETA[out_dt]

        tile_asum = tk * lhs_abs * rhs_abs
        blk_abs = (tk * tiles_k) * lhs_abs * rhs_abs
        scaled_abs = blk_abs * scale_abs
        n_leaves = num_q + (0 if existing_abs == 0 else 1)
        total_asum = num_q * scaled_abs + existing_abs

        e_tile_e = _tree_sum_exact(tk, u32, eta32, tile_asum, tk * eta32)
        e_blk_e = _tree_sum_exact(tiles_k, u32, eta32, tiles_k * tile_asum, tiles_k * e_tile_e)
        e_sc_e = e_blk_e * scale_abs + _rnd_b(u32, eta32, scaled_abs + e_blk_e * scale_abs)
        e_acc_e = _tree_sum_exact(n_leaves, u32, eta32, total_asum, num_q * e_sc_e)
        exact_val = e_acc_e + _cond_rnd_b(u_out, eta_out, total_asum + e_acc_e)

        e_tile_f = _tree_sum_fast(tk, u32, eta32, tile_asum, tk * eta32)
        e_blk_f = _tree_sum_fast(tiles_k, u32, eta32, tiles_k * tile_asum, tiles_k * e_tile_f)
        e_sc_f = e_blk_f * scale_abs + _rnd_b(u32, eta32, scaled_abs + e_blk_f * scale_abs)
        e_acc_f = _tree_sum_fast(n_leaves, u32, eta32, total_asum, num_q * e_sc_f)
        fast_val = e_acc_f + _cond_rnd_b(u_out, eta_out, total_asum + e_acc_f)

        args_s = (
            f"{tk} {tiles_k} {num_q} {f(u32)} {f(eta32)} {f(lhs_abs)} {f(rhs_abs)} "
            f"{f(scale_abs)} {f(existing_abs)} {f(u_out)} {f(eta_out)}"
        )
        exact_expr = f"quantGmmErrFormula {args_s}"
        fast_expr = f"quantGmmErrFormulaFast {args_s}"
        proof = [
            f"/-- `{kname}`: machine-checked Lean 4 concrete round-off certificate (`quantGmmErrFormula ≤ {eps_fr}`). -/",
            f"theorem round_cert_{kid} :",
            f"    {exact_expr} ≤ {eps_lean} := by",
            f"  have hfast : {exact_expr} ≤ {fast_expr} :=",
            f"    quantGmmErrFormula_le_fast {tk} {tiles_k} {num_q} " + " ".join(["(by norm_num)"] * 10),
            f"  have hbound : {fast_expr} ≤ {eps_lean} := by",
            "    norm_num [quantGmmErrFormulaFast, gmmErrFormulaFast, treeSumBoundFast, powUpBinomCubic, rndBound]",
            "  exact hfast.trans hbound",
            "",
        ]
        return _FormulaCertSpec(exact_val, fast_val, exact_expr, fast_expr, proof)

    if kind == "qk_norm_rope":
        hd = int(model.get("hd", 128))
        x_abs = Fr(model["x_abs"])
        w_abs = Fr(model["w_abs"])
        min_rms = Fr(model["min_rms"])
        eps = Fr(model.get("eps", Fr(1, 1_000_000)))
        eps_err = _f32_rep_err(eps)
        rsqrt_u = Fr(model.get("rsqrt_u", DEFAULT_RSQRT_U))
        cs_abs = Fr(model.get("cs_abs", Fr(1)))
        u_cs = Fr(model.get("u_cs", U["bfloat16"]))
        eta_cs = Fr(model.get("eta_cs", ETA["bfloat16"]))
        out_dt = str(model.get("out_dtype", "bfloat16"))
        u_out = Fr(0) if out_dt == "float32" else U[out_dt]
        eta_out = Fr(0) if out_dt == "float32" else ETA[out_dt]
        is_pow2 = hd != 0 and (hd & (hd - 1)) == 0
        u_div_hd = Fr(0) if is_pow2 else u32

        def _eval_qkr(g_val: Fr) -> Fr:
            rho_sum = (g_val - 1) * (x_abs / min_rms) ** 2
            e_sum_add = g_val * (2 * hd - 1) * eta32
            rho_ms = (1 + rho_sum) * (1 + u_div_hd) - 1
            e_ms_add = (1 + u_div_hd) * (e_sum_add / hd) + eta32
            denom_lo = min_rms ** 2 + eps
            rho_d = (1 + u32) * (1 + rho_ms + (e_ms_add + eps_err) / denom_lo) - 1 + eta32 / denom_lo
            rho_rsq = rho_d / (2 * (1 - rho_d))
            rho_rstd = (1 + rho_rsq) * (1 + rsqrt_u) - 1
            r1 = (1 + rho_rstd) * (1 + u32) - 1
            e1 = (1 + u32) * x_abs * eta32 + eta32
            rho_norm = (1 + r1) * (1 + u32) - 1
            e_norm_add = (1 + u32) * w_abs * e1 + eta32
            norm_abs = (x_abs / min_rms) * w_abs
            e_norm = rho_norm * norm_abs + e_norm_add
            e_cs = Fr(0) if u_cs == 0 else u_cs * cs_abs + eta_cs
            prod_comp = (norm_abs + e_norm) * (cs_abs + e_cs)
            e_mul = norm_abs * e_cs + cs_abs * e_norm + e_norm * e_cs + _rnd_b(u32, eta32, prod_comp)
            rope_abs = 2 * norm_abs * cs_abs
            e_rope = 2 * e_mul + _rnd_b(u32, eta32, 2 * (prod_comp + _rnd_b(u32, eta32, prod_comp)))
            return e_rope + _cond_rnd_b(u_out, eta_out, rope_abs + e_rope)

        exact_val = _eval_qkr((1 + u32) ** (hd - 1))
        fast_val = _eval_qkr(_pow_cubic(hd - 1, u32))

        args_s = (
            f"{hd} {f(x_abs)} {f(w_abs)} {f(min_rms)} {f(eps)} {f(eps_err)} "
            f"{f(u32)} {f(eta32)} {f(rsqrt_u)} {f(cs_abs)} {f(u_cs)} {f(eta_cs)} {f(u_out)} {f(eta_out)}"
        )
        exact_expr = f"qkNormRopeErrFormula {args_s}"
        fast_expr = f"qkNormRopeErrFormulaFast {args_s}"
        pow2_bool = "true" if is_pow2 else "false"
        proof = [
            f"/-- `{kname}`: machine-checked Lean 4 concrete round-off certificate (`qkNormRopeErrFormula ≤ {eps_fr}`). -/",
            f"theorem round_cert_{kid} :",
            f"    {exact_expr} ≤ {eps_lean} := by",
            f"  have hpow2 : isPow2Nat {hd} = {pow2_bool} := by decide",
            f"  have hfast : {exact_expr} ≤ {fast_expr} :=",
            f"    qkNormRopeErrFormula_le_fast {hd} (by decide) "
            + " ".join(["(by norm_num)"] * 14)
            + " (by norm_num [qkNormRopeRhoDenomFast, qkNormRopeDenomFromG, powUpBinomCubic, hpow2])",
            f"  have hbound : {fast_expr} ≤ {eps_lean} := by",
            "    norm_num [qkNormRopeErrFormulaFast, qkNormRopeDenomFromG, qkNormRopeNormFromDenom, "
            "qkNormRopeOutFromNorm, powUpBinomCubic, rndBound, condRndBound, hpow2]",
            "  exact hfast.trans hbound",
            "",
        ]
        return _FormulaCertSpec(exact_val, fast_val, exact_expr, fast_expr, proof)

    if kind == "softmax_then_pv":
        n_kv = int(model["n_kv"])
        hd = int(model["head_dim"])
        q_abs = Fr(model["q_abs"])
        k_abs = Fr(model["k_abs"])
        v_abs = Fr(model["v_abs"])
        scale = Fr(model["scale"])
        scale_rep = _f32_rep_err(scale)
        ue = Fr(model.get("ue", DEFAULT_EXP_UE))
        etae = Fr(model.get("etae", eta32))
        u_div = Fr(model.get("u_div", DEFAULT_DIV_U))
        eta_div = Fr(model.get("eta_div", eta32))
        r_q, e_q, r_k, e_k, u_qk, r_pc, e_pc, r_v, e_v, u_pv, u_out, eta_out = _attn_cast_params(model)

        def _eval_ss(is_fast: bool) -> Fr:
            ts = _tree_sum_fast if is_fast else _tree_sum_exact
            rsr = _rel_sum_rel_fast if is_fast else _rel_sum_rel_exact
            rse = _rel_sum_eta_fast if is_fast else _rel_sum_eta_exact
            lr_qk = _mul_pair_rel(r_q, r_k, u_qk)
            le_qk = _mul_pair_add(r_q, e_q, r_k, e_k, q_abs, k_abs, u_qk, eta32)
            qk = hd * q_abs * k_abs
            e_dot = ts(hd, u32, eta32, qk, lr_qk * qk + hd * le_qk)
            e_s = (scale * e_dot + scale_rep * qk + scale_rep * e_dot) + _rnd_b(u32, eta32, (scale + scale_rep) * (qk + e_dot))
            s_comp = scale * qk + e_s
            e_arg = 2 * e_s + _rnd_b(u32, eta32, 2 * s_comp)
            lip = e_arg * (1 + e_arg)
            rho_p = lip + ue * (1 + lip)
            rho_l = rsr(n_kv, u32, rho_p) + rse(n_kv, u32, eta32, etae)
            rho_w0 = (1 + rho_p) * (1 + u_div) / (1 - rho_l) - 1
            e_w0 = (1 + u_div) * (etae / (1 - rho_l)) + eta_div
            rho_w = (1 + rho_w0) * (1 + r_pc) - 1
            e_w = (1 + r_pc) * e_w0 + e_pc
            lr_pv = _mul_pair_rel(rho_w, r_v, u_pv)
            la_pv = _mul_pair_add(rho_w, e_w, r_v, e_v, Fr(1), v_abs, u_pv, eta32)
            e_o = rsr(n_kv, u32, lr_pv) * v_abs + rse(n_kv, u32, eta32, la_pv)
            return e_o + _cond_rnd_b(u_out, eta_out, v_abs + e_o)

        exact_val = _eval_ss(False)
        fast_val = _eval_ss(True)
        args_s = (
            f"{n_kv} {hd} {f(q_abs)} {f(k_abs)} {f(v_abs)} {f(scale)} {f(scale_rep)} "
            f"{f(r_q)} {f(e_q)} {f(r_k)} {f(e_k)} {f(u_qk)} {f(r_pc)} {f(e_pc)} {f(r_v)} {f(e_v)} {f(u_pv)} "
            f"{f(u32)} {f(eta32)} {f(ue)} {f(etae)} {f(u_div)} {f(eta_div)} {f(u_out)} {f(eta_out)}"
        )
        exact_expr = f"softmaxThenPvErrFormula {args_s}"
        fast_expr = f"softmaxThenPvErrFormulaFast {args_s}"
        proof = [
            f"/-- `{kname}`: machine-checked Lean 4 concrete round-off certificate (`softmaxThenPvErrFormula ≤ {eps_fr}`). -/",
            f"theorem round_cert_{kid} :",
            f"    {exact_expr} ≤ {eps_lean} := by",
            f"  have hfast : {exact_expr} ≤ {fast_expr} :=",
            f"    softmaxThenPvErrFormula_le_fast {n_kv} {hd} "
            + " ".join(["(by norm_num)"] * 24)
            + " (by norm_num [softmaxThenPvRhoLFast, scoreErrFast, mulPairRel, mulPairAdd, "
            "treeSumBoundFast, powUpBinomCubic, rndBound, expRelFactor, relSumRelFast, relSumEtaFast])",
            f"  have hbound : {fast_expr} ≤ {eps_lean} := by",
            "    norm_num [softmaxThenPvErrFormulaFast, scoreErrFast, mulPairRel, mulPairAdd, "
            "treeSumBoundFast, powUpBinomCubic, rndBound, expRelFactor, relSumRelFast, relSumEtaFast]",
            "  exact hfast.trans hbound",
            "",
        ]
        return _FormulaCertSpec(exact_val, fast_val, exact_expr, fast_expr, proof)

    if kind == "online_normalized":
        hd = int(model["head_dim"])
        nb = int(model["n_blocks"])
        blk = int(model["block"])
        q_abs = Fr(model["q_abs"])
        k_abs = Fr(model["k_abs"])
        v_abs = Fr(model["v_abs"])
        scale = Fr(model["scale"])
        scale_rep = _f32_rep_err(scale)
        ue = Fr(model.get("ue", DEFAULT_EXP_UE))
        etae = Fr(model.get("etae", eta32))
        u_div = Fr(model.get("u_div", DEFAULT_DIV_U))
        eta_div = Fr(model.get("eta_div", eta32))
        r_q, e_q, r_k, e_k, u_qk, r_pc, e_pc, r_v, e_v, u_pv, u_out, eta_out = _attn_cast_params(model)

        def _eval_on(is_fast: bool) -> Fr:
            ts = _tree_sum_fast if is_fast else _tree_sum_exact
            rsr = _rel_sum_rel_fast if is_fast else _rel_sum_rel_exact
            rse = _rel_sum_eta_fast if is_fast else _rel_sum_eta_exact
            it = _online_iter_fast if is_fast else _online_iter_exact
            lr_qk = _mul_pair_rel(r_q, r_k, u_qk)
            le_qk = _mul_pair_add(r_q, e_q, r_k, e_k, q_abs, k_abs, u_qk, eta32)
            qk = hd * q_abs * k_abs
            e_dot = ts(hd, u32, eta32, qk, lr_qk * qk + hd * le_qk)
            e_s = (scale * e_dot + scale_rep * qk + scale_rep * e_dot) + _rnd_b(u32, eta32, (scale + scale_rep) * (qk + e_dot))
            s_comp = scale * qk + e_s
            d_p = 2 * e_s + _rnd_b(u32, eta32, 2 * s_comp)
            rho_p = d_p * (1 + d_p) + ue * (1 + d_p * (1 + d_p))
            d_ab = _rnd_b(u32, eta32, 2 * s_comp)
            rho_ab = d_ab * (1 + d_ab) + ue * (1 + d_ab * (1 + d_ab))
            r_l0 = _mul_pair_rel(rho_p, rho_ab, u32)
            e_l0 = _mul_pair_add(rho_p, etae, rho_ab, etae, Fr(1), Fr(1), u32, eta32)
            c3 = (1 + u32) ** 3 * (1 + u_div)
            A = (1 + rho_ab) * c3
            B = (1 + rho_ab + etae) * c3
            D = (1 + u32) ** 2 * (1 + u_div) * eta32 + (1 + u32) * (1 + u_div) * eta32 + (1 + u_div) * eta32 + eta_div
            rl, el = it(nb - 1, A, B, c3 * 1 * etae, D, 1 + r_l0, e_l0)
            g_b = _pow_cubic(nb, u32) if is_fast else (1 + u32) ** nb
            rho_L_rel = (1 + rsr(blk, u32, rl)) * g_b - 1
            e_L_add = g_b * (nb * rse(blk, u32, eta32, el) + (nb - 1) * eta32)
            rho_L = rho_L_rel + e_L_add
            r_p_pv = (1 + rho_p) * (1 + r_pc) - 1
            e_p_pv = (1 + r_pc) * etae + e_pc
            r_u0 = _mul_pair_rel(r_p_pv, r_v, u_pv)
            e_u_raw = _mul_pair_add(r_p_pv, e_p_pv, r_v, e_v, Fr(1), v_abs, u_pv, eta32)
            r_u1 = _mul_pair_rel(r_u0, rho_ab, u32)
            e_u1 = _mul_pair_add(r_u0, e_u_raw, rho_ab, etae, v_abs, Fr(1), u32, eta32)
            ru, eu = it(nb - 1, A, B, c3 * v_abs * etae, D, 1 + r_u1, e_u1)
            rho_U_rel = (1 + rsr(blk, u32, ru)) * g_b - 1
            e_U_add = g_b * (nb * rse(blk, u32, eta32, eu) + (nb - 1) * eta32)
            q_err = (rho_U_rel * v_abs + e_U_add + v_abs * rho_L) / (1 - rho_L)
            e_o = (1 + u_div) * q_err + u_div * v_abs + eta_div
            return e_o + _cond_rnd_b(u_out, eta_out, v_abs + e_o)

        exact_val = _eval_on(False)
        fast_val = _eval_on(True)
        args_s = (
            f"{hd} {nb} {blk} {f(q_abs)} {f(k_abs)} {f(v_abs)} {f(scale)} {f(scale_rep)} "
            f"{f(r_q)} {f(e_q)} {f(r_k)} {f(e_k)} {f(u_qk)} {f(r_pc)} {f(e_pc)} {f(r_v)} {f(e_v)} {f(u_pv)} "
            f"{f(u32)} {f(eta32)} {f(ue)} {f(etae)} {f(u_div)} {f(eta_div)} {f(u_out)} {f(eta_out)}"
        )
        exact_expr = f"onlineNormalizedErrFormula {args_s}"
        fast_expr = f"onlineNormalizedErrFormulaFast {args_s}"
        proof = [
            f"/-- `{kname}`: machine-checked Lean 4 concrete round-off certificate (`onlineNormalizedErrFormula ≤ {eps_fr}`). -/",
            f"theorem round_cert_{kid} :",
            f"    {exact_expr} ≤ {eps_lean} := by",
            f"  have hfast : {exact_expr} ≤ {fast_expr} :=",
            f"    onlineNormalizedErrFormula_le_fast {hd} {nb} {blk} "
            + " ".join(["(by norm_num)"] * 25)
            + " (by norm_num [onlineNormAFast, scoreErrFast, mulPairRel, mulPairAdd, treeSumBoundFast, powUpBinomCubic, rndBound, expRelFactor])"
            + " (by norm_num [onlineNormBFast, scoreErrFast, mulPairRel, mulPairAdd, treeSumBoundFast, powUpBinomCubic, rndBound, expRelFactor])"
            + " (by norm_num [onlineNormRhoLFast, scoreErrFast, mulPairRel, mulPairAdd, treeSumBoundFast, powUpBinomCubic, rndBound, expRelFactor, onlineLinearIterFast, relSumRelFast, relSumEtaFast])",
            f"  have hbound : {fast_expr} ≤ {eps_lean} := by",
            "    norm_num [onlineNormalizedErrFormulaFast, scoreErrFast, mulPairRel, mulPairAdd, "
            "treeSumBoundFast, powUpBinomCubic, rndBound, expRelFactor, onlineLinearIterFast, relSumRelFast, relSumEtaFast]",
            "  exact hfast.trans hbound",
            "",
        ]
        return _FormulaCertSpec(exact_val, fast_val, exact_expr, fast_expr, proof)

    if kind == "online_exp2_normalized":
        n_kv = int(model["n_kv"])
        hd = int(model["head_dim"])
        nb = int(model["n_blocks"])
        blk = int(model["block"])
        q_abs = Fr(model["q_abs"])
        k_abs = Fr(model["k_abs"])
        v_abs = Fr(model["v_abs"])
        scale = Fr(model["scale"])
        c_lo = scale * _LOG2E_LO
        c_up = scale * _LOG2E_UP
        c_rep, c_comp = _f32_bracket_err_and_abs(c_lo, c_up)
        ue2 = Fr(model.get("ue2", DEFAULT_EXP2_UE))
        etae2 = Fr(model.get("etae2", eta32))
        u_div = Fr(model.get("u_div", DEFAULT_DIV_U))
        eta_div = Fr(model.get("eta_div", eta32))
        r_q, e_q, r_k, e_k, u_qk, r_pc, e_pc, r_v, e_v, u_pv, u_out, eta_out = _attn_cast_params(model)

        def _eval_e2(is_fast: bool) -> Fr:
            ts = _tree_sum_fast if is_fast else _tree_sum_exact
            rsr = _rel_sum_rel_fast if is_fast else _rel_sum_rel_exact
            rse = _rel_sum_eta_fast if is_fast else _rel_sum_eta_exact
            it = _online_iter_fast if is_fast else _online_iter_exact
            lr_qk = _mul_pair_rel(r_q, r_k, u_qk)
            le_qk = _mul_pair_add(r_q, e_q, r_k, e_k, q_abs, k_abs, u_qk, eta32)
            qk = hd * q_abs * k_abs
            e_dot = ts(hd, u32, eta32, qk, lr_qk * qk + hd * le_qk)
            e_s2 = (c_up * e_dot + c_rep * qk + c_rep * e_dot) + _rnd_b(u32, eta32, c_comp * (qk + e_dot))
            s2_comp = c_up * qk + e_s2
            dl_p = (2 * e_s2 + _rnd_b(u32, eta32, 2 * s2_comp)) * _LN2_UP
            rho_p = dl_p * (1 + dl_p) + ue2 * (1 + dl_p * (1 + dl_p))
            dl_ab = _rnd_b(u32, eta32, 2 * s2_comp) * _LN2_UP
            rho_ab = dl_ab * (1 + dl_ab) + ue2 * (1 + dl_ab * (1 + dl_ab))
            A2 = (1 + rho_ab) * (1 + u32)
            B2 = (1 + rho_ab + etae2) * (1 + u32)
            rl, el = it(nb - 1, A2, B2, (1 + u32) * 1 * etae2, eta32, 1 + rho_p, etae2)
            g_b = _pow_cubic(nb, u32) if is_fast else (1 + u32) ** nb
            rho_L_rel = (1 + rsr(blk, u32, rl)) * g_b - 1
            e_L_add = g_b * (nb * rse(blk, u32, eta32, el) + (nb - 1) * eta32)
            rho_L = rho_L_rel + e_L_add
            r_p_pv = (1 + rho_p) * (1 + r_pc) - 1
            e_p_pv = (1 + r_pc) * etae2 + e_pc
            r_u0 = _mul_pair_rel(r_p_pv, r_v, u_pv)
            e_u0 = _mul_pair_add(r_p_pv, e_p_pv, r_v, e_v, Fr(1), v_abs, u_pv, eta32)
            ru, eu = it(nb - 1, A2, B2, (1 + u32) * v_abs * etae2, eta32, 1 + r_u0, e_u0)
            rho_U_rel = (1 + rsr(blk, u32, ru)) * g_b - 1
            e_U_add = g_b * (nb * rse(blk, u32, eta32, eu) + (nb - 1) * eta32)
            q_err = (rho_U_rel * v_abs + e_U_add + v_abs * rho_L) / (1 - rho_L)
            o_scr_abs = (1 + rho_U_rel) * v_abs * n_kv + e_U_add
            err_pre = q_err + u_div * (v_abs + q_err) + eta_div * o_scr_abs
            e_o = (1 + u32) * err_pre + u32 * v_abs + eta32
            return e_o + _cond_rnd_b(u_out, eta_out, v_abs + e_o)

        exact_val = _eval_e2(False)
        fast_val = _eval_e2(True)
        args_s = (
            f"{n_kv} {hd} {nb} {blk} {f(q_abs)} {f(k_abs)} {f(v_abs)} {f(c_up)} {f(c_rep)} {f(c_comp)} "
            f"{f(r_q)} {f(e_q)} {f(r_k)} {f(e_k)} {f(u_qk)} {f(r_pc)} {f(e_pc)} {f(r_v)} {f(e_v)} {f(u_pv)} "
            f"{f(u32)} {f(eta32)} {f(ue2)} {f(etae2)} {f(u_div)} {f(eta_div)} {f(u_out)} {f(eta_out)}"
        )
        exact_expr = f"onlineExp2NormalizedErrFormula {args_s}"
        fast_expr = f"onlineExp2NormalizedErrFormulaFast {args_s}"
        proof = [
            f"/-- `{kname}`: machine-checked Lean 4 concrete round-off certificate (`onlineExp2NormalizedErrFormula ≤ {eps_fr}`). -/",
            f"theorem round_cert_{kid} :",
            f"    {exact_expr} ≤ {eps_lean} := by",
            f"  have hfast : {exact_expr} ≤ {fast_expr} :=",
            f"    onlineExp2NormalizedErrFormula_le_fast {n_kv} {hd} {nb} {blk} "
            + " ".join(["(by norm_num)"] * 26)
            + " (by norm_num [onlineExp2AFast, score2ErrFast, mulPairRel, mulPairAdd, treeSumBoundFast, powUpBinomCubic, rndBound, exp2RelFactor, ln2UpRat])"
            + " (by norm_num [onlineExp2BFast, score2ErrFast, mulPairRel, mulPairAdd, treeSumBoundFast, powUpBinomCubic, rndBound, exp2RelFactor, ln2UpRat])"
            + " (by norm_num [onlineExp2RhoLFast, score2ErrFast, mulPairRel, mulPairAdd, treeSumBoundFast, powUpBinomCubic, rndBound, exp2RelFactor, ln2UpRat, onlineLinearIterFast, relSumRelFast, relSumEtaFast])",
            f"  have hbound : {fast_expr} ≤ {eps_lean} := by",
            "    norm_num [onlineExp2NormalizedErrFormulaFast, score2ErrFast, mulPairRel, mulPairAdd, "
            "treeSumBoundFast, powUpBinomCubic, rndBound, exp2RelFactor, ln2UpRat, onlineLinearIterFast, relSumRelFast, relSumEtaFast]",
            "  exact hfast.trans hbound",
            "",
        ]
        return _FormulaCertSpec(exact_val, fast_val, exact_expr, fast_expr, proof)

    return None


class _MaskCertSpec(NamedTuple):
    mb_val: Fr
    mask_fr: Fr
    mask_expr: str
    lines: list[str]


def _build_mask_cert_spec(kid: str, d: dict, model: dict[str, Any], mask_raw: Fr) -> _MaskCertSpec | None:
    """Build non-vacuous `mask_bound_cert_<kid>` and `mask_cert_<kid>` when finite masking applies."""
    kind = str(model.get("kind", ""))
    has_mask = (
        kind in ("online_normalized", "online_exp2_normalized", "softmax_then_pv")
        and (mask_raw > 0 or "s_abs" in d or "mask_abs" in d or "s_abs" in model or "mask_abs" in model)
    )
    if not has_mask:
        return None

    n_kv = int(model.get("n_kv", 1))
    v_abs = Fr(model.get("v_abs", Fr(1)))
    mask_abs = Fr(d.get("mask_abs", model.get("mask_abs", Fr(238 * 10**36))))
    if "s_abs" in d:
        s_abs = Fr(d["s_abs"])
    elif "s_abs" in model:
        s_abs = Fr(model["s_abs"])
    else:
        q_abs = Fr(model.get("q_abs", Fr(1)))
        k_abs = Fr(model.get("k_abs", Fr(1)))
        scale = Fr(model.get("scale", Fr(1)))
        hd = int(model.get("head_dim", 128))
        raw_s = scale * hd * q_abs * k_abs
        s_abs = raw_s * _LOG2E_UP if kind == "online_exp2_normalized" else raw_s

    k_ceil = math.ceil(2 * s_abs)
    is_base2 = kind == "online_exp2_normalized"
    if is_base2:
        mb_val = 2 * v_abs * n_kv * (Fr(2) ** k_ceil) / (1 + mask_abs / 2)
        fn_name, thm_name, base_expr = "finiteMaskBound2", "finiteMaskBound2_sound", "(2 : ℝ) ^ (-s_abs)"
        hi_expr = f"({n_kv} : ℝ) * (2 : ℝ) ^ (s_abs - {_fmt_rat_lean(mask_abs)})"
    else:
        mb_val = 2 * v_abs * n_kv * (Fr(3) ** k_ceil) / (1 + mask_abs)
        fn_name, thm_name, base_expr = "finiteMaskBound", "finiteMaskBound_sound", "Real.exp (-s_abs)"
        hi_expr = f"({n_kv} : ℝ) * Real.exp (s_abs - {_fmt_rat_lean(mask_abs)})"

    # Never bump an unsoundly small mask_raw (< mb_val) up to mb_val so Lean rejects forged mask_frac=0!
    mask_fr = mask_raw if mask_raw < mb_val else _outward_rat(mask_raw)
    mask_expr = f"{fn_name} {n_kv} {k_ceil} {_fmt_rat_lean(v_abs)} {_fmt_rat_lean(mask_abs)}"
    lines = [
        f"/-- `{d['kernel']}`: concrete rational finite-mask bound (`{fn_name} ≤ {mask_fr}`). -/",
        f"theorem mask_bound_cert_{kid} :",
        f"    {mask_expr} ≤ {_fmt_rat_lean(mask_fr)} := by",
        f"  unfold {fn_name}; norm_num",
        "",
        f"/-- `{d['kernel']}`: machine-checked finite-mask bound via `PallasLean.{thm_name}` (`mask_rat = {mask_fr}`). -/",
        f"theorem mask_cert_{kid} {{A B a b s_abs : ℝ}}",
        f"    (hB_lo : {base_expr} ≤ B) (hb_nn : 0 ≤ b)",
        f"    (hb_hi : b ≤ {hi_expr})",
        f"    (hA : |A| ≤ {_fmt_rat_lean(v_abs)} * B) (ha : |a| ≤ {_fmt_rat_lean(v_abs)} * b)",
        f"    (hs : 2 * s_abs ≤ ({k_ceil} : ℝ)) :",
        f"    |(A + a) / (B + b) - A / B| ≤ {_fmt_rat_lean(mask_fr)} := by",
        f"  have hm := {thm_name} (n_kv := {n_kv}) (k := {k_ceil}) hB_lo hb_nn hb_hi hA ha hs (by norm_num)",
        f"  exact hm.trans mask_bound_cert_{kid}",
        "",
    ]
    return _MaskCertSpec(mb_val, mask_fr, mask_expr, lines)


def _emit_model_lemmas(kid: str, d: dict) -> list[str]:
    """Emit formal `Rounding.lean` bridge theorems with actively substituted calibration equalities."""
    lines: list[str] = []
    model = d.get("cert_model") or d.get("model")
    if not isinstance(model, dict) or not model.get("kind"):
        return lines

    u32 = U["float32"]
    eta32 = ETA["float32"]
    f = _fmt_rat_lean
    kind = str(model["kind"])

    if kind in ("gmm", "quant_gmm"):
        tiles_k = int(model.get("tiles_k", 2))
        tk = int(model["tk"]) if "tk" in model else int(model.get("k_dim", 256)) // tiles_k
        lhs_abs = Fr(model["lhs_abs"])
        rhs_abs = Fr(model["rhs_abs"])
        lines += [
            f"/-- `{d['kernel']}`: formal `STree.err_bound` tile & 2-level K-accumulation derivation (`tk = {tk}`, `tiles_k = {tiles_k}`). -/",
            f"theorem gmm_tile_sound_{kid} (R : RoundModel) (x y : ℕ → ℝ) (T : STree)",
            f"    (hu : R.u = {f(u32)}) (heta : R.eta = {f(eta32)})",
            f"    (hsize : T.size = {tk}) (hleaf : ∀ i, |y i - x i| ≤ {f(eta32)})",
            f"    (ha : T.asum x ≤ ({tk} : ℝ) * {f(lhs_abs)} * {f(rhs_abs)}) :",
            f"    |T.fl R y - T.real x| ≤",
            f"      treeSumBound {tk} {f(u32)} {f(eta32)} (({tk} : ℝ) * {f(lhs_abs)} * {f(rhs_abs)}) (({tk} : ℝ) * {f(eta32)}) := by",
            f"  have hleaf' : ∀ i, |y i - x i| ≤ R.eta := by simpa only [heta] using hleaf",
            f"  have h := gmm_tile_err_sound R {tk} x y T hsize {f(lhs_abs)} {f(rhs_abs)} hleaf' (by simpa using ha)",
            f"  simpa [hu, heta] using h",
            "",
            f"theorem gmm_f32_sound_{kid} (R : RoundModel)",
            f"    (hu : R.u = {f(u32)}) (heta : R.eta = {f(eta32)})",
            f"    (x y : ℕ → ℕ → ℝ) (T_tile : ℕ → STree) (T_acc : STree)",
            f"    (hsize_tile : ∀ k, (T_tile k).size = {tk}) (hsize_acc : T_acc.size = {tiles_k})",
            f"    (hleaf : ∀ k i, |y k i - x k i| ≤ {f(eta32)})",
            f"    (ha_tile : ∀ k, (T_tile k).asum (x k) ≤ ({tk} : ℝ) * {f(lhs_abs)} * {f(rhs_abs)}) :",
            f"    |T_acc.fl R (fun k => (T_tile k).fl R (y k)) - T_acc.real (fun k => (T_tile k).real (x k))| ≤",
            f"      gmmErrFormula {tk} {tiles_k} {f(u32)} {f(eta32)} {f(lhs_abs)} {f(rhs_abs)} 0 0 := by",
            f"  have hleaf' : ∀ k i, |y k i - x k i| ≤ R.eta := by simpa only [heta] using hleaf",
            f"  have h := gmmErrFormula_f32_sound R {tk} {tiles_k} x y T_tile T_acc hsize_tile hsize_acc {f(lhs_abs)} {f(rhs_abs)} hleaf' (fun k => by simpa using ha_tile k)",
            f"  simpa only [hu, heta] using h",
            "",
        ]
    elif kind == "qk_norm_rope":
        hd = int(model.get("hd", 128))
        x_abs = Fr(model["x_abs"])
        w_abs = Fr(model["w_abs"])
        min_rms = Fr(model["min_rms"])
        eps = Fr(model.get("eps", Fr(1, 1_000_000)))
        rsqrt_u = Fr(model.get("rsqrt_u", DEFAULT_RSQRT_U))
        lines += [
            f"/-- `{d['kernel']}`: regularized RMSNorm element & calibrated `RsqrtModel` (`rsqrt_u = {float(rsqrt_u):.4g}`) bounds (`hd = {hd}`). -/",
            f"theorem rmsnorm_elem_sound_{kid} {{xi ms wi : ℝ}}",
            f"    (hx : |xi| ≤ {f(x_abs)}) (hw : |wi| ≤ {f(w_abs)})",
            f"    (hms : ({f(min_rms)}) ^ 2 ≤ ms) :",
            f"    |RoPERMSNorm.rmsNormElem xi ms {f(eps)} wi| ≤ ({f(x_abs)} / {f(min_rms)}) * {f(w_abs)} :=",
            f"  RoPERMSNorm.rmsNormElem_abs_le hx hw (by norm_num) hms (by norm_num)",
            "",
            f"theorem rmsnorm_rstd_sound_{kid} (rm : RsqrtModel)",
            f"    (hu : rm.u_rsqrt = {f(rsqrt_u)}) (heta : rm.eta = {f(eta32)})",
            f"    {{d_val d_comp rho_d : ℝ}} (hd_pos : 0 < d_val) (hr0 : 0 ≤ rho_d) (hr1 : rho_d < 1)",
            f"    (hdd : |d_comp - d_val| ≤ rho_d * d_val) :",
            f"    |rm.frsqrt d_comp - (Real.sqrt d_val)⁻¹| ≤",
            f"      ((1 + rho_d / (2 * (1 - rho_d))) * (1 + {f(rsqrt_u)}) - 1) * (Real.sqrt d_val)⁻¹ + {f(eta32)} := by",
            f"  simpa only [hu, heta] using qkNormRope_rstd_sound rm hd_pos hr0 hr1 hdd",
            "",
        ]
    elif kind in ("softmax_then_pv", "online_normalized"):
        ue = Fr(model.get("ue", DEFAULT_EXP_UE))
        etae = Fr(model.get("etae", eta32))
        u_div = Fr(model.get("u_div", DEFAULT_DIV_U))
        eta_div = Fr(model.get("eta_div", eta32))
        v_abs = Fr(model.get("v_abs", Fr(1)))
        lines += [
            f"/-- `{d['kernel']}`: calibrated `ExpModel` (`ue = {float(ue):.4g}`) & `DivModel` (`u_div = {float(u_div):.4g}`) grounding. -/",
            f"theorem exp_model_sound_{kid} (em : ExpModel)",
            f"    (hue : em.ue = {f(ue)}) (heta : em.etae = {f(etae)})",
            f"    {{a a' arg_d : ℝ}} (ha : a ≤ 0) (ha' : a' ≤ 0) (had : |a' - a| ≤ arg_d)",
            f"    (hd0 : 0 ≤ arg_d) (hd1 : arg_d ≤ 1) :",
            f"    |em.fexp a' - Real.exp a| ≤",
            f"      (arg_d * (1 + arg_d) + {f(ue)} * (1 + arg_d * (1 + arg_d))) * Real.exp a + {f(etae)} := by",
            f"  simpa only [hue, heta] using exp_rel_err em ha ha' had hd0 hd1",
            "",
            f"theorem div_model_sound_{kid} (dm : DivModel)",
            f"    (hud : dm.u_div = {f(u_div)}) (hed : dm.eta = {f(eta_div)})",
            f"    {{U L U' L' rhoU rhoL EU EL : ℝ}}",
            f"    (hL : 1 ≤ L) (hU : |U| ≤ {f(v_abs)} * L)",
            f"    (hEU : 0 ≤ EU) (hEL : 0 ≤ EL) (hrU : 0 ≤ rhoU) (hrL : 0 ≤ rhoL)",
            f"    (hUe : |U' - U| ≤ rhoU * ({f(v_abs)} * L) + EU)",
            f"    (hLe : |L' - L| ≤ rhoL * L + EL) (hrL1 : rhoL + EL < 1) :",
            f"    |dm.fdiv U' L' - U / L| ≤",
            f"      (1 + {f(u_div)}) * ((rhoU * {f(v_abs)} + EU + {f(v_abs)} * (rhoL + EL)) / (1 - (rhoL + EL))) +",
            f"        {f(u_div)} * {f(v_abs)} + {f(eta_div)} := by",
            f"  simpa only [hud, hed] using div_err_bound dm hL (by norm_num) hU hEU hEL hrU hrL hUe hLe hrL1",
            "",
        ]
    elif kind == "online_exp2_normalized":
        ue2 = Fr(model.get("ue2", DEFAULT_EXP2_UE))
        etae2 = Fr(model.get("etae2", eta32))
        u_div = Fr(model.get("u_div", DEFAULT_DIV_U))
        eta_div = Fr(model.get("eta_div", eta32))
        v_abs = Fr(model.get("v_abs", Fr(1)))
        lines += [
            f"/-- `{d['kernel']}`: calibrated `Exp2Model` (`ue2 = {float(ue2):.4g}`) & `DivModel` (`u_div = {float(u_div):.4g}`) grounding. -/",
            f"theorem exp2_model_sound_{kid} (em2 : Exp2Model)",
            f"    (hue : em2.ue2 = {f(ue2)}) (heta : em2.etae2 = {f(etae2)})",
            f"    {{a a' arg_d : ℝ}} (ha : a ≤ 0) (ha' : a' ≤ 0) (had : |a' - a| ≤ arg_d)",
            f"    (hd0 : 0 ≤ arg_d) (hd1 : arg_d * ((693147181 : ℝ) / 1000000000) ≤ 1) :",
            f"    |em2.fexp2 a' - (2 : ℝ) ^ a| ≤",
            f"      ((arg_d * ((693147181 : ℝ) / 1000000000)) * (1 + arg_d * ((693147181 : ℝ) / 1000000000)) +",
            f"        {f(ue2)} * (1 + (arg_d * ((693147181 : ℝ) / 1000000000)) * (1 + arg_d * ((693147181 : ℝ) / 1000000000)))) * (2 : ℝ) ^ a + {f(etae2)} := by",
            f"  simpa only [hue, heta] using exp2_rel_err em2 ha ha' had (le_of_lt (lt_trans Real.log_two_lt_d9 (by norm_num))) hd0 hd1",
            "",
            f"theorem div_model_sound_{kid} (dm : DivModel)",
            f"    (hud : dm.u_div = {f(u_div)}) (hed : dm.eta = {f(eta_div)})",
            f"    {{U L U' L' rhoU rhoL EU EL : ℝ}}",
            f"    (hL : 1 ≤ L) (hU : |U| ≤ {f(v_abs)} * L)",
            f"    (hEU : 0 ≤ EU) (hEL : 0 ≤ EL) (hrU : 0 ≤ rhoU) (hrL : 0 ≤ rhoL)",
            f"    (hUe : |U' - U| ≤ rhoU * ({f(v_abs)} * L) + EU)",
            f"    (hLe : |L' - L| ≤ rhoL * L + EL) (hrL1 : rhoL + EL < 1) :",
            f"    |dm.fdiv U' L' - U / L| ≤",
            f"      (1 + {f(u_div)}) * ((rhoU * {f(v_abs)} + EU + {f(v_abs)} * (rhoL + EL)) / (1 - (rhoL + EL))) +",
            f"        {f(u_div)} * {f(v_abs)} + {f(eta_div)} := by",
            f"  simpa only [hud, hed] using div_err_bound dm hL (by norm_num) hU hEU hEL hrU hrL hUe hLe hrL1",
            "",
        ]
    return lines


def _emit_dynamic_section3(
    certified: set[str],
    failed: set[str],
    level_d_by_kernel: dict[str, dict],
) -> list[str]:
    """Emit Section 3 algebraic/pipeline/refutation certificates strictly for kernels in `results`."""
    lines: list[str] = []
    emitted: set[str] = set()

    for k in sorted(certified):
        kid = _ident(k)
        kl = k.lower()
        model = (level_d_by_kernel.get(k, {}).get("cert_model") or level_d_by_kernel.get(k, {}).get("model") or {})
        if "kv_page_write" in kl and f"scatter_{kid}" not in emitted:
            emitted.add(f"scatter_{kid}")
            lines += [
                f"/-- `{k}`: full-block HBM overwrites satisfy last-write-wins scatter semantics (incl. empty dynamic schedules). -/",
                f"theorem cert_{kid}_scatter {{α : Type*}} (ob : ℕ → ℕ) (g : α) (val : ℕ → α) (h0 : ℕ → α) (n : ℕ) :",
                "    Pipeline.final ob g (fun t _ _ => val t) h0 n = Pipeline.lastWrite ob val h0 n :=",
                "  Pipeline.overwrite_is_scatter ob g val h0 n",
                "",
                f"theorem cert_{kid}_scatter_list {{α : Type*}} (g : α) (val : ℕ → α) (h0 : ℕ → α) (sched : List ℕ) :",
                "    Pipeline.finalList g (fun t _ _ => val t) h0 sched = Pipeline.lastWriteList val h0 sched :=",
                "  Pipeline.overwrite_is_scatter_list g val h0 sched",
                "",
            ]
        elif "update_kv_cache_dma" in kl and f"dma_{kid}" not in emitted:
            emitted.add(f"dma_{kid}")
            lines += [
                f"/-- `{k}`: explicit HBM DMA scatter updates satisfy last-write-wins semantics for any finite schedule (incl. `[]`). -/",
                f"theorem cert_{kid}_scatter_list {{α : Type*}} (g : α) (val : ℕ → α) (h0 : ℕ → α) (sched : List ℕ) :",
                "    Pipeline.finalList g (fun t _ _ => val t) h0 sched = Pipeline.lastWriteList val h0 sched :=",
                "  Pipeline.overwrite_is_scatter_list g val h0 sched",
                "",
            ]
        elif "qk_norm_rope" in kl and f"qkr_{kid}" not in emitted:
            emitted.add(f"qkr_{kid}")
            lines += [
                f"/-- `{k}`: V-slice isolation, RoPE pair isometry, and regularized RMSNorm bound. -/",
                f"theorem cert_{kid}_v_isolated {{q_size kv_size col : ℕ}} (hv : q_size + kv_size ≤ col) :",
                "    ¬ (col < q_size + kv_size) :=",
                "  RoPERMSNorm.qkv_v_slice_disjoint hv",
                "",
                f"theorem cert_{kid}_rope_isometry (x1 x2 c s : ℝ) (hcs : c ^ 2 + s ^ 2 = 1) :",
                "    (RoPERMSNorm.rope1 x1 x2 c s) ^ 2 + (RoPERMSNorm.rope2 x1 x2 c s) ^ 2 = x1 ^ 2 + x2 ^ 2 :=",
                "  RoPERMSNorm.ropePair_norm_sq x1 x2 c s hcs",
                "",
            ]
        elif "exp2_online_softmax" in kl and f"e2_{kid}" not in emitted:
            emitted.add(f"e2_{kid}")
            nb = int(model.get("n_blocks", 4))
            lines += [
                f"/-- `{k}`: non-vacuous base-2 online softmax and `lse2` exactness over `{nb}` blocks. -/",
                f"theorem cert_{kid}_exp2_exact (c : ℕ → ℕ) (skip : ℕ → Prop) [DecidablePred skip]",
                f"    (x v mu : ℕ → ℝ) (hne : ∃ k < {nb}, ¬ skip k ∧ c k < c (k + 1)) :",
                f"    0 < osState2 c skip x (fun _ => 1) mu {nb} ∧",
                f"      0 < procSum c skip (fun j => (2 : ℝ) ^ (x j) * 1) {nb} ∧",
                f"      osState2 c skip x v mu {nb} / osState2 c skip x (fun _ => 1) mu {nb} =",
                f"        procSum c skip (fun j => (2 : ℝ) ^ (x j) * v j) {nb} /",
                f"          procSum c skip (fun j => (2 : ℝ) ^ (x j) * 1) {nb} :=",
                f"  online_exp2_softmax_exact_pos c skip x v mu {nb} hne",
                "",
                f"theorem cert_{kid}_lse2_exact (c : ℕ → ℕ) (skip : ℕ → Prop) [DecidablePred skip]",
                f"    (x mu : ℕ → ℝ) (hne : ∃ k < {nb}, ¬ skip k ∧ c k < c (k + 1)) :",
                f"    mu {nb} + Real.logb 2 (osState2 c skip x (fun _ => 1) mu {nb}) = lse2 c skip x {nb} :=",
                f"  lse2_exact c skip x mu {nb} hne",
                "",
            ]
        elif "flash" in kl and "single" in kl and f"fass_{kid}" not in emitted:
            emitted.add(f"fass_{kid}")
            lines += [
                f"/-- `{k}`: single-step dense softmax exactness with strictly positive denominator. -/",
                f"theorem cert_{kid}_exact (c : ℕ → ℕ) (skip : ℕ → Prop) [DecidablePred skip]",
                "    (x v mu : ℕ → ℝ) (hne : ∃ k < 1, ¬ skip k ∧ c k < c (k + 1)) :",
                "    0 < osState c skip x (fun _ => 1) mu 1 ∧",
                "      0 < procSum c skip (fun j => Real.exp (x j) * 1) 1 ∧",
                "      osState c skip x v mu 1 / osState c skip x (fun _ => 1) mu 1 =",
                "        procSum c skip (fun j => Real.exp (x j) * v j) 1 /",
                "          procSum c skip (fun j => Real.exp (x j) * 1) 1 :=",
                "  online_softmax_exact_pos c skip x v mu 1 hne",
                "",
            ]
        elif "flash" in kl and "causal" in kl and f"famb_{kid}" not in emitted:
            emitted.add(f"famb_{kid}")
            nb = int(model.get("n_blocks", 4))
            bq = int(model.get("block_q", model.get("block", 128)))
            bk = int(model.get("block_k", model.get("block", 128)))
            lines += [
                f"/-- `{k}`: causal block skipping (`gcd({bq}, {bk}) > 1`) and {nb}-step normalized accumulator exactness. -/",
                f"theorem cert_{kid}_causal_skip {{r c i j : ℕ}}",
                f"    (hskip : ¬ CausalSkip.runs r {bq} c {bk}) (hi : i < {bq}) (hj : j < {bk}) :",
                f"    c * {bk} + j > r * {bq} + i :=",
                f"  CausalSkip.skip_sound_gcd (by decide) hskip i j hi hj",
                "",
                f"theorem cert_{kid}_online_softmax (c : ℕ → ℕ) (skip : ℕ → Prop) [DecidablePred skip]",
                f"    (x v mu : ℕ → ℝ) (hne : ∃ k < {nb}, ¬ skip k ∧ c k < c (k + 1)) :",
                f"    0 < (sglangFaLoop c skip x v mu {nb}).2 ∧",
                f"      (sglangFaLoop c skip x v mu {nb}).1 =",
                f"        procSum c skip (fun j => Real.exp (x j) * v j) {nb} /",
                f"          procSum c skip (fun j => Real.exp (x j) * 1) {nb} :=",
                f"  sglangFaLoop_exact_pos c skip x v mu {nb} hne",
                "",
            ]
        elif "ragged_mqa" in kl and f"rmqa_{kid}" not in emitted:
            emitted.add(f"rmqa_{kid}")
            nb = int(model.get("n_blocks", 16))
            lines += [
                f"/-- `{k}`: {nb}-block ragged online softmax with per-block re-centring `beta = exp(mc - mn)`. -/",
                f"theorem cert_{kid}_online_softmax (c : ℕ → ℕ) (skip : ℕ → Prop) [DecidablePred skip]",
                f"    (x v mc mu : ℕ → ℝ) (hne : ∃ k < {nb}, ¬ skip k ∧ c k < c (k + 1)) :",
                f"    0 < (maxtextRaggedLoop c skip x v mc mu {nb}).2 ∧",
                f"      (maxtextRaggedLoop c skip x v mc mu {nb}).1 =",
                f"        procSum c skip (fun j => Real.exp (x j) * v j) {nb} /",
                f"          procSum c skip (fun j => Real.exp (x j) * 1) {nb} :=",
                f"  maxtextRaggedLoop_exact_pos c skip x v mc mu {nb} hne",
                "",
            ]
        elif "gmm" in kl and ("with_existing_out" in kl or "existing_out" in kl) and f"gmm_{kid}" not in emitted:
            emitted.add(f"gmm_{kid}")
            tiles_k = int(model.get("tiles_k", 2))
            lines += [
                f"/-- `{k}`: accumulating `{tiles_k}` K-tiles from zero equals the exact sum of tile products. -/",
                f"theorem cert_{kid}_k_tiles (tileProd : ℕ → ℝ) :",
                f"    GroupedMM.gmmAcc tileProd {tiles_k} = ∑ k ∈ range {tiles_k}, tileProd k :=",
                f"  GroupedMM.gmmAcc_closed tileProd {tiles_k}",
                "",
            ]
        elif "kimi_attn_res" in kl and f"kimi_{kid}" not in emitted:
            emitted.add(f"kimi_{kid}")
            n_src = int(model.get("n_sources", 5))
            lines += [
                f"/-- `{k}`: non-vacuous shift-invariant softmax mixture over `{n_src}` sources. -/",
                f"theorem cert_{kid}_mixture (s v : ℕ → ℝ) (m : ℝ) :",
                f"    0 < (∑ j ∈ range {n_src}, Real.exp (s j - m)) ∧",
                f"      0 < (∑ j ∈ range {n_src}, Real.exp (s j)) ∧",
                f"      (∑ j ∈ range {n_src}, Real.exp (s j - m) * v j) / (∑ j ∈ range {n_src}, Real.exp (s j - m)) =",
                f"        (∑ j ∈ range {n_src}, Real.exp (s j) * v j) / (∑ j ∈ range {n_src}, Real.exp (s j)) :=",
                f"  kimi_attn_res_exact_pos s v m (by decide)",
                "",
            ]

    # Explicit negative-bug refutation theorems (NEVER positive certs!)
    for k in sorted(failed):
        kid = _ident(k)
        kl = k.lower()
        if ("odd_block_q" in kl or "block_q=129" in kl) and f"ref_{kid}" not in emitted:
            emitted.add(f"ref_{kid}")
            lines += [
                f"/-- **REFUTATION** for `{k}`: `block_q = 129, block_k = 128` (`gcd = 1`) skips tile `(0, 1)` containing `(128, 128)`. -/",
                f"theorem refute_{kid} :",
                "    ¬ CausalSkip.runs 0 129 1 128 ∧ ¬ (1 * 128 + 0 > 0 * 129 + 128) :=",
                "  CausalSkip.skip_unsound_odd_block_q",
                "",
            ]
        elif ("quant_midrun_reset" in kl or "quant_b2" in kl) and f"ref_{kid}" not in emitted:
            emitted.add(f"ref_{kid}")
            lines += [
                f"/-- **REFUTATION** for `{k}`: mid-run reset drops prior quantization block `b0 ≠ 0`. -/",
                f"theorem refute_{kid} (existing_out b0 b1 : ℝ) (hb0 : b0 ≠ 0) :",
                "    existing_out + b1 ≠ existing_out + b0 + b1 :=",
                "  GroupedMM.gmm_quant_midrun_reset_loses_prior_block existing_out b0 b1 hb0",
                "",
            ]
        elif "no_existing_out" in kl and f"ref_{kid}" not in emitted:
            emitted.add(f"ref_{kid}")
            lines += [
                f"/-- **REFUTATION** for `{k}`: omitted `existing_out` leaks uninitialized VMEM garbage on padded rows. -/",
                f"theorem refute_{kid} (inG : ℕ → Bool) (acc garbage : ℕ → ℝ) (r : ℕ) (hpad : inG r = false) :",
                "    GroupedMM.maskedStore inG acc garbage r = garbage r :=",
                "  GroupedMM.gmm_uninit_vmem_leak inG acc garbage r hpad",
                "",
            ]
    return lines


def generate_certificates_lean(
    results: list[dict],
    level_d: list[dict],
    mosaic_summaries: list[dict],
    target: str | TPUArchSpec = DEFAULT_TARGET,
    scoped_vmem_bytes: int | None = None,
    include_builtin_algebra: bool = True,
    extra_theorems: list[str] | None = None,
) -> str:
    """Generate a self-contained, Lean 4 type-checkable `PallasLean/Certificates.lean`."""
    arch = get_arch(target)
    scoped_limit = (
        arch.scoped_vmem_default_bytes
        if scoped_vmem_bytes is None
        else int(scoped_vmem_bytes)
    )
    phys_mib = _fmt_mib(arch.vmem_capacity_bytes)
    scoped_mib = _fmt_mib(scoped_limit)
    smem_mib = _fmt_mib(arch.smem_capacity_bytes)

    filter_by_results = bool(results)
    certified, failed, by_kernel = _classify_results(results) if filter_by_results else (set(), set(), {})
    level_d_by_kernel = {str(d["kernel"]): d for d in level_d if "kernel" in d}

    lines = [
        "import PallasLean.Spec",
        "import PallasLean.Recurrence",
        "import PallasLean.OnlineSoftmax",
        "import PallasLean.Rounding",
        "import PallasLean.Pipeline",
        "import PallasLean.CausalSkip",
        "import PallasLean.RoPERMSNorm",
        "import PallasLean.GroupedMM",
        "",
        "/-!",
        "# Auto-Generated Machine-Checked Lean 4 Proof Certificates",
        "",
        "Generated by `tpuverify` from traced Pallas/Mosaic kernels",
        f"targeting **{arch.device_kind} (`{arch.key}`)**.",
        "Positive certificates are emitted strictly for kernels passing all Level A/C/D",
        "obligations (zero `FAILED`/`UNKNOWN`); failed negative-bug kernels receive",
        "explicit `refute_*` theorems only. Every Level D certificate machine-checks",
        "`round_cert_<kid> : <Formula>(concrete params) ≤ eps_rat` inside Lean 4.",
        "-/",
        "",
        "noncomputable section",
        "",
        "namespace PallasLean.Certificates",
        "",
        "open Finset",
        "",
        f"/-! ## 1. {arch.device_kind} VMEM ({scoped_mib} scoped / {phys_mib} physical) & SMEM ({smem_mib}) Hardware Footprint Certificates -/",
        "",
    ]

    seen_ids: set[str] = set()
    for ms in mosaic_summaries:
        kname = str(ms["kernel"])
        if filter_by_results and kname not in certified:
            continue
        kid = _ident(kname)
        if not kid or kid in seen_ids:
            continue
        seen_ids.add(kid)
        vb = int(ms["vmem_bytes"])
        sb = int(ms["smem_bytes"])
        mname = ms.get("mosaic_name", kname)
        ms_scoped = int(ms.get("scoped_vmem_bytes", scoped_limit))

        if arch.key == "v6e":
            if (
                vb <= ms_scoped
                and vb <= arch.vmem_capacity_bytes
                and sb <= arch.smem_capacity_bytes
            ):
                lines += [
                    f"/-- `{kname}` (Mosaic `@{mname}`): VMEM = {vb} B ≤ {ms_scoped} B scoped "
                    f"(≤ {arch.vmem_capacity_bytes} B physical), SMEM = {sb} B fit on one TPU v6e TensorCore. -/",
                    f"theorem v6e_scoped_mem_cert_{kid} : fitsV6eScopedMemory {ms_scoped} {vb} {sb} := by decide",
                    "",
                    f"/-- `{kname}`: physical TPU v6e memory footprint certificate (derived from scoped certificate). -/",
                    f"theorem v6e_mem_cert_{kid} : fitsV6eMemory {vb} {sb} :=",
                    f"  fitsV6eMemory_of_scoped v6e_scoped_mem_cert_{kid}",
                    "",
                ]
            elif vb <= arch.vmem_capacity_bytes and sb <= arch.smem_capacity_bytes:
                lines += [
                    f"/-- `{kname}` (Mosaic `@{mname}`): VMEM = {vb} B ≤ {arch.vmem_capacity_bytes} B physical, "
                    f"SMEM = {sb} B fit on one TPU v6e TensorCore. -/",
                    f"theorem v6e_mem_cert_{kid} : fitsV6eMemory {vb} {sb} := by decide",
                    "",
                ]
        elif arch.key == "v7x":
            if vb <= arch.vmem_capacity_bytes and sb <= arch.smem_capacity_bytes:
                lines += [
                    f"/-- `{kname}` (Mosaic `@{mname}`): VMEM = {vb} B, SMEM = {sb} B fit on one TPU v7x TensorCore. -/",
                    f"theorem v7x_mem_cert_{kid} : fitsV7xMemory {vb} {sb} := by decide",
                    "",
                ]
        else:
            if vb <= arch.vmem_capacity_bytes and sb <= arch.smem_capacity_bytes:
                lines += [
                    f"/-- `{kname}` (Mosaic `@{mname}`): VMEM = {vb} B, SMEM = {sb} B fit on `{arch.device_kind}`. -/",
                    f"theorem {arch.key}_mem_cert_{kid} : {arch.lean_mem_pred} {vb} {sb} := by decide",
                    "",
                ]

    lines += [
        "/-! ## 2. Level D `KernelSpec`, Concrete `round_cert_*`, `SatisfiesSpec`, & Grounded Rounding Certificates -/",
        "",
    ]
    seen_d_ids: set[str] = set()
    for d in level_d:
        kname = str(d["kernel"])
        eps_raw: Fr = Fr(d["eps_frac"])
        mask_raw: Fr = Fr(d.get("mask_frac", Fr(0)))
        tol_fr: Fr = Fr(d["tol_frac"])
        if eps_raw < 0:
            raise ValueError(f"{kname}: negative eps_frac {eps_raw} is invalid (BUG-D03)")
        if mask_raw < 0:
            raise ValueError(f"{kname}: negative mask_frac {mask_raw} is invalid (BUG-D10)")
        if tol_fr < 0:
            raise ValueError(f"{kname}: negative tol_frac {tol_fr} is invalid")

        if filter_by_results:
            if kname not in certified:
                continue
            if _is_attention_kernel(d) and not _has_level_c_proved(by_kernel.get(kname, [])):
                lines += [
                    f"-- Skipped `{kname}`: attention kernel lacks a PROVED Level C (`C:*`) obligation.",
                    "",
                ]
                continue

        kid = _ident(kname)
        if not kid or kid in seen_d_ids:
            continue
        seen_d_ids.add(kid)

        model = d.get("cert_model") or d.get("model")
        has_model = isinstance(model, dict) and bool(model.get("kind"))

        # Compute exact & fast formula values when cert_model is provided so we NEVER
        # bump an unsound `eps_raw < exact_val` above `eps_raw` (preserving anti-vacuity!).
        prelim_eps = _outward_rat(eps_raw)
        fspec = _build_formula_cert_spec(kid, kname, model, prelim_eps) if has_model else None
        if fspec is not None:
            if eps_raw < fspec.exact_val:
                eps_fr = eps_raw
            else:
                eps_fr = _outward_rat(max(eps_raw, fspec.fast_val))
            fspec = _build_formula_cert_spec(kid, kname, model, eps_fr)
        else:
            eps_fr = prelim_eps

        mspec = _build_mask_cert_spec(kid, d, model, mask_raw) if has_model else None
        if mspec is not None:
            mask_fr = mspec.mask_fr
        else:
            mask_fr = _outward_rat(mask_raw) if mask_raw > 0 else Fr(0)

        if eps_fr + mask_fr > tol_fr:
            continue

        lines += _emit_model_lemmas(kid, d)
        if fspec is not None:
            lines += fspec.round_cert_lines
        if mspec is not None:
            lines += mspec.lines

        round_rhs = fspec.exact_expr if fspec is not None else _fmt_rat_lean(eps_fr)
        mask_rhs = mspec.mask_expr if mspec is not None else _fmt_rat_lean(mask_fr)
        round_tri_arg = (
            f"(fun s inp hreq i => (hround s inp hreq i).trans round_cert_{kid})"
            if fspec is not None
            else "hround"
        )
        mask_tri_arg = (
            f"(fun s inp hreq i => (hmask s inp hreq i).trans mask_bound_cert_{kid})"
            if mspec is not None
            else "hmask"
        )

        lines += [
            f"/-- `{kname}`: 5-tuple `KernelSpec` binding tolerance `{tol_fr.numerator}/{tol_fr.denominator}` (≈ {float(tol_fr):.4g}). -/",
            f"def kernel_spec_{kid} {{State Input ι : Type*}}",
            "    (spec_math : State → Input → ι → ℝ) (spec_mut : State → Input → State)",
            "    (spec_layout : ι → ℕ) (req : State → Input → Prop) : KernelSpec State Input ι :=",
            "  { spec_math := spec_math",
            "    spec_mut := spec_mut",
            "    spec_layout := spec_layout",
            f"    spec_tol := {_fmt_rat_lean(tol_fr)}",
            "    requires := req }",
            "",
            f"/-- `{kname}`: `SatisfiesSpec` discharged via `PallasLean.satisfiesSpec_of_triangle`",
            f"chaining concrete `round_cert_{kid}` (`≤ {eps_fr.numerator}/{eps_fr.denominator}`) and mask bound (`≤ {mask_fr.numerator}/{mask_fr.denominator}`). -/",
            f"theorem satisfies_cert_{kid} {{State Input ι : Type*}}",
            "    (spec_math : State → Input → ι → ℝ) (spec_mut : State → Input → State)",
            "    (spec_layout : ι → ℕ) (req : State → Input → Prop)",
            "    (execOut realOut maskOut : State → Input → ι → ℝ) (execMut : State → Input → State)",
            f"    (hround : ∀ s inp, req s inp → ∀ i, |execOut s inp i - realOut s inp i| ≤ {round_rhs})",
            f"    (hmask : ∀ s inp, req s inp → ∀ i, |realOut s inp i - maskOut s inp i| ≤ {mask_rhs})",
            "    (halg : ∀ s inp, req s inp → ∀ i, maskOut s inp i = spec_math s inp i)",
            "    (hmut : ∀ s inp, req s inp → execMut s inp = spec_mut s inp) :",
            f"    SatisfiesSpec (kernel_spec_{kid} spec_math spec_mut spec_layout req) execOut execMut :=",
            f"  satisfiesSpec_of_triangle (kernel_spec_{kid} spec_math spec_mut spec_layout req)",
            f"    execOut realOut maskOut execMut {_fmt_rat_lean(eps_fr)} {_fmt_rat_lean(mask_fr)}",
            f"    {round_tri_arg}",
            f"    {mask_tri_arg}",
            f"    halg (by norm_num [kernel_spec_{kid}]) hmut",
            "",
            f"/-- `{kname}`: concrete round-off formula and finite-mask bound satisfy `{tol_fr.numerator}/{tol_fr.denominator}` (≈ {float(tol_fr):.4g}). -/",
            f"theorem tol_cert_{kid} {{kf kr km spec : ℝ}}",
            f"    (hr : |kf - kr| ≤ {round_rhs})",
            f"    (hm : |kr - km| ≤ {mask_rhs})",
            "    (ha : km = spec) :",
            f"    |kf - spec| ≤ {_fmt_rat_lean(tol_fr)} := by",
            (
                f"  have hr' : |kf - kr| ≤ {_fmt_rat_lean(eps_fr)} := hr.trans round_cert_{kid}"
                if fspec is not None
                else f"  have hr' : |kf - kr| ≤ {_fmt_rat_lean(eps_fr)} := hr"
            ),
            (
                f"  have hm' : |kr - km| ≤ {_fmt_rat_lean(mask_fr)} := hm.trans mask_bound_cert_{kid}"
                if mspec is not None
                else f"  have hm' : |kr - km| ≤ {_fmt_rat_lean(mask_fr)} := hm"
            ),
            "  have htri := triangle hr' hm' ha",
            "  linarith",
            "",
        ]

    if include_builtin_algebra and filter_by_results:
        sec3 = _emit_dynamic_section3(certified, failed, level_d_by_kernel)
        if sec3:
            lines += [
                "/-! ## 3. Verified Kernel Algebraic/Pipeline Certificates & Negative-Bug Refutations -/",
                "",
            ]
            lines += sec3

    if extra_theorems:
        lines += [
            "/-! ## 4. Additional Kernel-Specific Certificates -/",
            "",
        ]
        for thm in extra_theorems:
            cleaned = thm.strip()
            if cleaned:
                lines.append(cleaned)
                lines.append("")

    lines += [
        "end PallasLean.Certificates",
        "",
        "end",
        "",
    ]
    return "\n".join(lines)
