"""Level D: the rounding edge of the triangle, |kernel_Float - kernel_Real| <= eps.

Every rule is a Lean lemma in `PallasLean/Rounding.lean` (and `OnlineSoftmax.lean`),
evaluated with outward rounding in exact rationals:

* sums and dot products: `STree.err_bound` (any summation tree, so the MXU /
  cross-lane reduction order is not trusted), always including subnormal FTZ
  leaf underflow `ETA["float32"]` (TPU flushes subnormals to zero; bf16 shares
  f32's [-126, +127] exponent range)
* products: `mul_err`
* exp / exp2: `exp_rel_err` / `exp2_rel_err` (valid strictly for 0 <= d <= 1 /
  0 <= d * _LN2_UP <= 1) plus hardware terms `ExpModel` / `Exp2Model` (actively
  propagating FTZ additive errors `etae` / `etae2`!)
* division / rsqrt / log2: `DivModel` / `RsqrtModel` / `Log2Model`
* finite masking: `finite_mask_error` matching `finiteMaskBound_sound` /
  `finiteMaskBound2_sound` in `PallasLean/Rounding.lean`
* casts and MXU operand precision: `dtype_chain` reads both explicit
  `convert_element_type` casts AND implicit `dot_general` `Precision.DEFAULT`
  f32 -> bf16 MXU truncations (`Precision.HIGH` -> `bf16x3`, `HIGHEST` -> `f32`).
"""
from __future__ import annotations

from fractions import Fraction as Fr
import json
import math
from pathlib import Path
import struct
from typing import NamedTuple

U = {"float32": Fr(1, 2**24), "bfloat16": Fr(1, 2**8)}
ETA = {"float32": Fr(2) ** -126, "bfloat16": Fr(2) ** -126}

# bf16x3 decomposition error bound per operand pair (3 * 2^-16 + 2^-32 < (1 + 2^-15)^2 - 1)
_U_BF16X3_OP = Fr(1, 2**15)

# Outward-rounded rational bracket for ln(2) and log2(e) = 1/ln(2)
_LN2_UP = Fr(693_147_181, 10**9)       # > ln(2)   ≈ 0.69314718056
_LOG2E_LO = Fr(1_442_695_040, 10**9)   # < 1/ln(2) ≈ 1.44269504089
_LOG2E_UP = Fr(1_442_695_041, 10**9)   # > 1/ln(2)

# Conservative uncalibrated hardware fallbacks (TPU v6e measured ~3.8543e-6 exp rel err;
# 1/125_000 = 8e-6 > 2 * 3.8543e-6).
DEFAULT_EXP_UE = Fr(1, 125_000)
DEFAULT_EXP2_UE = Fr(1, 2**21)
DEFAULT_DIV_U = Fr(1, 2**23)
DEFAULT_RSQRT_U = Fr(1, 2**22)
DEFAULT_LOG2_U = Fr(1, 2**22)


def gamma(u: Fr, n: int) -> Fr:
    """(1+u)^n - 1, the factor in `STree.err_bound`."""
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    return (1 + u) ** n - 1


def tree_sum(n: int, asum: Fr, esum: Fr, dt: str = "float32") -> Fr:
    """`STree.err_bound` for n >= 1 leaves with sum|x| <= asum, sum e <= esum."""
    if n < 1:
        raise ValueError(f"tree_sum requires n >= 1, got {n}")
    u, eta = U[dt], ETA[dt]
    g = (1 + u) ** (n - 1)
    return g * esum + (g - 1) * asum + (n - 1) * g * eta


def rnd(x_abs: Fr, dt: str = "float32") -> Fr:
    """One rounding of a value with |x| <= x_abs (`RoundModel.err`)."""
    if x_abs < 0:
        raise ValueError(f"x_abs must be >= 0, got {x_abs}")
    return U[dt] * x_abs + ETA[dt]


def _f32_rep_err(q: Fr) -> Fr:
    """Exact rational `|fl32(q) - q|` for finite float32-range rationals."""
    f64 = float(q)
    if not math.isfinite(f64):
        return rnd(abs(q), "float32")
    try:
        f32 = struct.unpack("<f", struct.pack("<f", f64))[0]
    except OverflowError:
        return rnd(abs(q), "float32")
    if not math.isfinite(f32):
        return rnd(abs(q), "float32")
    return abs(Fr(f32) - q)


def _f32_bracket_err_and_abs(lo: Fr, up: Fr) -> tuple[Fr, Fr]:
    """For true constant `c in [lo, up]`, return `(err_bound, c_abs)` where
    `err_bound >= |fl32(c) - c|` and `c_abs >= max(|c|, |fl32(c)|)`."""
    mid = (lo + up) / 2
    f64 = float(mid)
    if not math.isfinite(f64):
        c_abs = max(abs(lo), abs(up))
        return (up - lo) + rnd(c_abs, "float32"), c_abs
    try:
        f32 = struct.unpack("<f", struct.pack("<f", f64))[0]
    except OverflowError:
        c_abs = max(abs(lo), abs(up))
        return (up - lo) + rnd(c_abs, "float32"), c_abs
    if not math.isfinite(f32):
        c_abs = max(abs(lo), abs(up))
        return (up - lo) + rnd(c_abs, "float32"), c_abs
    c_f32 = Fr(f32)
    return max(abs(c_f32 - lo), abs(c_f32 - up)), max(abs(c_f32), abs(lo), abs(up))


class ExpModel(NamedTuple):
    """Hardware `exp` error model on `(-inf, 0]` (matches Lean `PallasLean.ExpModel`)."""

    ue: Fr  # relative error of hardware exp on (-inf, 0]
    etae: Fr  # absolute FTZ error


class Exp2Model(NamedTuple):
    """Hardware `exp2` (`vexp2.f32`) error model on `(-inf, 0]`
    (matches Lean `PallasLean.Exp2Model`)."""

    ue2: Fr  # relative error of hardware exp2 on (-inf, 0]
    etae2: Fr = ETA["float32"]  # absolute FTZ error below normal


class DivModel(NamedTuple):
    """Hardware floating-point division error model (matches Lean `PallasLean.DivModel`)."""

    u_div: Fr = DEFAULT_DIV_U  # conservative ~2 ULP default for TPU reciprocal division
    eta: Fr = ETA["float32"]   # subnormal FTZ floor


def exp_rel(arg_err: Fr, em: ExpModel) -> Fr:
    """Relative error factor of `fexp(a~)` vs `exp(a)` for `|a~ - a| <= arg_err`, `a, a~ <= 0`.

    Matches Lean `PallasLean.exp_rel_err`: requires `0 <= arg_err <= 1` so that
    `exp(d) - 1 <= d * (1 + d)` holds rigorously. Callers MUST also propagate
    `em.etae` additively for subnormal FTZ underflow!
    """
    if arg_err < 0 or arg_err > 1:
        raise ValueError(f"exp_rel requires 0 <= arg_err <= 1, got {float(arg_err)} ({arg_err})")
    if em.ue < 0 or em.etae < 0:
        raise ValueError("ExpModel parameters ue and etae must be >= 0")
    lip = arg_err * (1 + arg_err)
    return lip + em.ue * (1 + lip)


def exp2_rel(arg_err: Fr, em2: Exp2Model | ExpModel) -> Fr:
    """Relative error factor of `fexp2(a~)` vs `2^a` for `|a~ - a| <= arg_err`, `a, a~ <= 0`.

    Matches Lean `PallasLean.exp2_rel_err`: requires `0 <= dl <= 1` where
    `dl = arg_err * _LN2_UP`. Callers MUST also propagate `etae2` (`etae`)
    additively for subnormal FTZ underflow!
    """
    if arg_err < 0:
        raise ValueError(f"exp2_rel requires arg_err >= 0, got {float(arg_err)} ({arg_err})")
    ue2 = em2.ue2 if hasattr(em2, "ue2") else em2.ue
    etae2 = em2.etae2 if hasattr(em2, "etae2") else em2.etae
    if ue2 < 0 or etae2 < 0:
        raise ValueError("Exp2Model parameters ue2 and etae2 must be >= 0")
    dl = arg_err * _LN2_UP
    if dl > 1:
        raise ValueError(f"exp2_rel requires arg_err * ln(2) <= 1, got {float(dl)} ({dl})")
    lip = dl * (1 + dl)
    return lip + ue2 * (1 + lip)


def _exp_eta(em: ExpModel | Exp2Model) -> Fr:
    return em.etae2 if hasattr(em, "etae2") else em.etae


class AttnShape(NamedTuple):
    n_kv: int  # keys per softmax row
    head_dim: int
    q_abs: Fr  # |q| bound (requires)
    k_abs: Fr
    v_abs: Fr
    scale: Fr
    p_cast: str  # effective dtype p enters PV matmul ("float32", "bfloat16", "bf16x3")
    out_dtype: str
    # Optional trailing fields (backward-compatible with 8-arg positional calls):
    q_cast: str = "bfloat16"       # effective MXU dtype for Q in QK^T
    k_cast: str = "bfloat16"       # effective MXU dtype for K in QK^T
    v_cast: str = "bfloat16"       # effective MXU dtype for V in PV
    q_in_dtype: str = "bfloat16"   # dtype of Q before MXU cast
    k_in_dtype: str = "bfloat16"   # dtype of K before MXU cast
    v_in_dtype: str = "bfloat16"   # dtype of V before MXU cast
    qk_precision: str = "default"  # "default", "high", "highest"
    pv_precision: str = "default"  # "default", "high", "highest"


def _operand_cast_err(in_dt: str, eff_dt: str, prec: str) -> tuple[Fr, Fr]:
    """Return `(rel_err, abs_err)` for casting one operand `in_dt -> eff_dt` on MXU."""
    if eff_dt == "bf16x3" or (prec == "high" and in_dt == "float32" and eff_dt != "float32"):
        return _U_BF16X3_OP, ETA["float32"]
    if in_dt == "float32" and eff_dt == "bfloat16":
        return U["bfloat16"], ETA["bfloat16"]
    return Fr(0), Fr(0)


def _dot_leaf_err(
    in1: str,
    eff1: str,
    in2: str,
    eff2: str,
    prec: str,
    max1: Fr,
    max2: Fr,
) -> tuple[Fr, Fr]:
    """Return `(leaf_rel, leaf_abs_eta)` for one dot-product leaf `x * y` in `f32`.

    Always includes `ETA["float32"]` for subnormal FTZ underflow (even for `bf16 * bf16`,
    because `bfloat16` shares `float32`'s `[-126, +127]` exponent range!).
    """
    eta32 = ETA["float32"]
    u32 = U["float32"]
    r1, e1 = _operand_cast_err(in1, eff1, prec)
    r2, e2 = _operand_cast_err(in2, eff2, prec)
    rel = (1 + r1) * (1 + r2) - 1
    abs_e = (1 + r2) * max2 * e1 + (1 + r1) * max1 * e2 + e1 * e2
    # f32 * f32 or f32 * bf16 leaf product is NOT exact in f32
    needs_mul_rnd = (
        (prec in ("high", "highest") and ("float32" in (in1, in2)))
        or (eff1 == "float32" or eff2 == "float32")
    )
    if needs_mul_rnd:
        rel = (1 + rel) * (1 + u32) - 1
        abs_e = (1 + u32) * abs_e
    return rel, abs_e + eta32


def _score_err(sh: AttnShape) -> tuple[Fr, Fr]:
    """Absolute error and **computed** score magnitude bound `s_comp_abs` for `s = scale * q.k`.

    Accounts for:
    * MXU operand cast error (`Precision.DEFAULT` implicit f32->bf16, `HIGH` -> bf16x3,
      `HIGHEST` -> f32 leaf rounding)
    * Subnormal FTZ leaf underflow (`head_dim * ETA["float32"]`)
    * `fl32(scale)` representation error
    * `s_comp_abs = s_abs + e_s` so callers bound `|s~ - m~|` subtraction rounding soundly!
    """
    if sh.head_dim < 1 or sh.n_kv < 1:
        raise ValueError("head_dim and n_kv must be >= 1")
    if sh.q_abs < 0 or sh.k_abs < 0 or sh.v_abs < 0 or sh.scale < 0:
        raise ValueError("q_abs, k_abs, v_abs, and scale must be >= 0")

    leaf_rel, leaf_eta = _dot_leaf_err(
        sh.q_in_dtype, sh.q_cast, sh.k_in_dtype, sh.k_cast, sh.qk_precision, sh.q_abs, sh.k_abs
    )
    qk = sh.head_dim * sh.q_abs * sh.k_abs
    esum = leaf_rel * qk + sh.head_dim * leaf_eta
    e_dot = tree_sum(sh.head_dim, qk, esum, "float32")
    dot_comp_abs = qk + e_dot

    scale_rep_err = _f32_rep_err(sh.scale)
    scale_comp_abs = sh.scale + scale_rep_err
    s_abs = sh.scale * qk
    # scale_f32 * dot_comp - scale * qk, then one f32 rounding
    e_scale_mul = (
        sh.scale * e_dot
        + scale_rep_err * qk
        + scale_rep_err * e_dot
    )
    s_pre_rnd_abs = scale_comp_abs * dot_comp_abs
    e_s = e_scale_mul + rnd(s_pre_rnd_abs, "float32")
    return e_s, s_abs + e_s


def _score2_err(sh: AttnShape) -> tuple[Fr, Fr]:
    """Absolute error and computed magnitude bound for `s2 = fl32(scale * log2(e)) * (q . k)`."""
    if sh.head_dim < 1 or sh.n_kv < 1:
        raise ValueError("head_dim and n_kv must be >= 1")
    if sh.q_abs < 0 or sh.k_abs < 0 or sh.v_abs < 0 or sh.scale < 0:
        raise ValueError("q_abs, k_abs, v_abs, and scale must be >= 0")

    leaf_rel, leaf_eta = _dot_leaf_err(
        sh.q_in_dtype, sh.q_cast, sh.k_in_dtype, sh.k_cast, sh.qk_precision, sh.q_abs, sh.k_abs
    )
    qk = sh.head_dim * sh.q_abs * sh.k_abs
    esum = leaf_rel * qk + sh.head_dim * leaf_eta
    e_dot = tree_sum(sh.head_dim, qk, esum, "float32")
    dot_comp_abs = qk + e_dot

    c_lo = sh.scale * _LOG2E_LO
    c_up = sh.scale * _LOG2E_UP
    c_rep_err, c_comp_abs = _f32_bracket_err_and_abs(c_lo, c_up)
    s2_abs = c_up * qk
    e_s2_mul = c_up * e_dot + c_rep_err * qk + c_rep_err * e_dot
    e_s2 = e_s2_mul + rnd(c_comp_abs * dot_comp_abs, "float32")
    return e_s2, s2_abs + e_s2


def _rel_sum_rel(n: int, rho: Fr) -> Fr:
    """Pure relative error of summing `n >= 1` positive leaves each with relative error `rho`."""
    if n < 1:
        raise ValueError(f"_rel_sum_rel requires n >= 1, got {n}")
    g = (1 + U["float32"]) ** (n - 1)
    return g * rho + (g - 1)


def _rel_sum_eta(n: int, e_leaf: Fr = Fr(0)) -> Fr:
    """Pure additive FTZ error of summing `n >= 1` leaves each with additive error `e_leaf`.

    NEVER multiplied by `v_abs` (fixes BUG-D07 127x undercount when `v_abs < 1`).
    """
    if n < 1:
        raise ValueError(f"_rel_sum_eta requires n >= 1, got {n}")
    g = (1 + U["float32"]) ** (n - 1)
    return g * (n * e_leaf + (n - 1) * ETA["float32"])


def _mul_pair(
    r1: Fr,
    e1: Fr,
    r2: Fr,
    e2: Fr,
    *,
    max1: Fr = Fr(1),
    max2: Fr = Fr(1),
    u: Fr | None = None,
    eta: Fr | None = None,
) -> tuple[Fr, Fr]:
    """Propagate `(relative, additive)` error through `fl(x1 * x2)`."""
    u_f = U["float32"] if u is None else u
    eta_f = ETA["float32"] if eta is None else eta
    rel = (1 + r1) * (1 + r2) * (1 + u_f) - 1
    add = (1 + u_f) * ((1 + r2) * max2 * e1 + (1 + r1) * max1 * e2 + e1 * e2) + eta_f
    return rel, add


def _validate_sh_positive(sh: AttnShape) -> None:
    if sh.n_kv < 1 or sh.head_dim < 1:
        raise ValueError("n_kv and head_dim must be >= 1")
    if sh.v_abs <= 0:
        raise ValueError("v_abs must be > 0 (eps_rel_V divides by v_abs)")


def softmax_then_pv(
    sh: AttnShape,
    em: ExpModel,
    div_model: DivModel | None = None,
) -> dict:
    """Single-step softmax + PV path:
    `p = exp(s - m); l = sum p; w = p / l; o = w.astype(p_cast) @ v; o.astype(out)`.
    """
    _validate_sh_positive(sh)
    dm = div_model if div_model is not None else DivModel()
    e_s, s_comp_abs = _score_err(sh)
    e_arg = 2 * e_s + rnd(2 * s_comp_abs)  # s - m (m is exact max of computed s)
    rho_p = exp_rel(e_arg, em)
    eta_p = _exp_eta(em)

    # l = sum p (exact L >= 1 because max_j (s_j - m) = 0)
    rho_l_rel = _rel_sum_rel(sh.n_kv, rho_p)
    e_l_add = _rel_sum_eta(sh.n_kv, eta_p)
    rho_l = rho_l_rel + e_l_add
    if rho_l < 0 or rho_l >= 1:
        raise ValueError(f"denominator relative error >= 1 ({float(rho_l):.6g}); bound invalid")

    # w~ = fl_div(p~, l~), then optional cast to p_cast
    # Note: since L >= 1, |w~ - w| <= ((1+rho_p)/(1-rho_l) - 1)*w + (1+dm.u_div)*eta_p/(1-rho_l) + dm.eta
    rho_w = (1 + rho_p) * (1 + dm.u_div) / (1 - rho_l) - 1
    e_w = (1 + dm.u_div) * (eta_p / (1 - rho_l)) + dm.eta
    if sh.p_cast != "float32":
        r_pc, e_pc = _operand_cast_err("float32", sh.p_cast, sh.pv_precision)
        rho_w = (1 + rho_w) * (1 + r_pc) - 1
        e_w = (1 + r_pc) * e_w + e_pc

    # v cast (if implicit f32->bf16 or bf16x3) + leaf PV product + FTZ
    r_v, e_v = _operand_cast_err(sh.v_in_dtype, sh.v_cast, sh.pv_precision)
    pv_mul_u = (
        U["float32"]
        if (sh.p_cast == "float32" or sh.v_cast == "float32" or sh.pv_precision in ("high", "highest"))
        else Fr(0)
    )
    leaf_rel, leaf_add_per_w = _mul_pair(
        rho_w, e_w, r_v, e_v, max1=Fr(1), max2=sh.v_abs, u=pv_mul_u, eta=ETA["float32"]
    )
    # Wait: _mul_pair multiplied e_w by max2 = v_abs (sound for w*v!), and leaf FTZ eta32 is unscaled!
    e_o = (
        _rel_sum_rel(sh.n_kv, leaf_rel) * sh.v_abs
        + _rel_sum_eta(sh.n_kv, leaf_add_per_w)
    )
    e_out = e_o + (rnd(sh.v_abs + e_o, sh.out_dtype) if sh.out_dtype != "float32" else Fr(0))
    return {
        "eps_abs": e_out,
        "eps_rel_V": e_out / sh.v_abs,
        "terms": {
            "score_abs": e_s,
            "s_comp_abs": s_comp_abs,
            "rho_p": rho_p,
            "eta_p": eta_p,
            "rho_l": rho_l,
            "rho_w": rho_w,
            "u_div": dm.u_div,
            "o_before_cast": e_o,
        },
        "cert_model": {
            "kind": "softmax_then_pv",
            "n_kv": sh.n_kv,
            "head_dim": sh.head_dim,
            "q_abs": sh.q_abs,
            "k_abs": sh.k_abs,
            "v_abs": sh.v_abs,
            "scale": sh.scale,
            "p_cast": sh.p_cast,
            "q_cast": sh.q_cast,
            "k_cast": sh.k_cast,
            "v_cast": sh.v_cast,
            "out_dtype": sh.out_dtype,
            "ue": em.ue,
            "etae": em.etae,
            "u_div": dm.u_div,
            "eta_div": dm.eta,
        },
    }


def online_normalized(
    sh: AttnShape,
    em: ExpModel,
    n_blocks: int,
    block: int,
    div_model: DivModel | None = None,
) -> dict:
    """Multi-block normalized online softmax (e.g. `flash_attn[causal,multi-block]`, `ragged_mqa`).

    Tracks both pure relative error AND separate additive FTZ error (never shrunk by
    `v_abs < 1`, summed across all `n_blocks`), uses exact multiplicative
    `(1 + r) * (1 + u32)^n_blocks - 1`, respects `sh.p_cast`/`sh.v_cast`, and models
    division via `div_model` (`DivModel`).
    """
    _validate_sh_positive(sh)
    if n_blocks < 1 or block < 1:
        raise ValueError("n_blocks and block must be >= 1")
    dm = div_model if div_model is not None else DivModel()
    u32 = U["float32"]
    eta32 = ETA["float32"]
    e_s, s_comp_abs = _score_err(sh)
    rho_p = exp_rel(2 * e_s + rnd(2 * s_comp_abs), em)
    eta_p = _exp_eta(em)
    # alpha / beta: exp of difference of two exact maxima, rounded once
    rho_ab = exp_rel(rnd(2 * s_comp_abs), em)
    eta_ab = _exp_eta(em)

    # Denominator weight entering at block k: p -> *beta -> (n_blocks-1) * (*alpha * l / l')
    # First: p * beta (rounded)
    r_l, e_l = _mul_pair(rho_p, eta_p, rho_ab, eta_ab, max1=Fr(1), max2=Fr(1), u=u32, eta=eta32)
    # Each later step: multiply by alpha (with u32 + eta32), plus *l, +add, /l' (dm.u_div + dm.eta)
    for _ in range(n_blocks - 1):
        r_l, e_l = _mul_pair(r_l, e_l, rho_ab, eta_ab, max1=Fr(1), max2=Fr(1), u=u32, eta=eta32)
        # Remaining 3 f32 ops: *l (u32, eta32), add (u32, eta32), /l' (dm.u_div, dm.eta)
        r_l = (1 + r_l) * (1 + u32) ** 2 * (1 + dm.u_div) - 1
        e_l = (
            (1 + u32) ** 2 * (1 + dm.u_div) * e_l
            + (1 + u32) * (1 + dm.u_div) * eta32
            + (1 + dm.u_div) * eta32
            + dm.eta
        )

    # Block sums (`block` leaves) then `n_blocks` sequential additions (exact multiplicative!)
    g_b = (1 + u32) ** n_blocks
    rho_L_rel = (1 + _rel_sum_rel(block, r_l)) * g_b - 1
    e_L_add = g_b * (n_blocks * _rel_sum_eta(block, e_l) + (n_blocks - 1) * eta32)
    rho_L = rho_L_rel + e_L_add
    if rho_L < 0 or rho_L >= 1:
        raise ValueError(f"denominator relative error >= 1 ({float(rho_L):.6g}); bound invalid")

    # Numerator weight: p -> optional p_cast -> *v (with v_cast & PV leaf rounding) -> *beta -> later steps
    if sh.p_cast != "float32":
        r_pc, e_pc = _operand_cast_err("float32", sh.p_cast, sh.pv_precision)
        r_p_pv = (1 + rho_p) * (1 + r_pc) - 1
        e_p_pv = (1 + r_pc) * eta_p + e_pc
    else:
        r_p_pv, e_p_pv = rho_p, eta_p
    r_v, e_v = _operand_cast_err(sh.v_in_dtype, sh.v_cast, sh.pv_precision)
    pv_mul_u = (
        u32
        if (sh.p_cast == "float32" or sh.v_cast == "float32" or sh.pv_precision in ("high", "highest"))
        else Fr(0)
    )
    r_u, e_u_raw = _mul_pair(
        r_p_pv, e_p_pv, r_v, e_v, max1=Fr(1), max2=sh.v_abs, u=pv_mul_u, eta=eta32
    )
    # * beta (rescaling unnormalized/weighted term)
    r_u, e_u = _mul_pair(r_u, e_u_raw, rho_ab, eta_ab, max1=sh.v_abs, max2=Fr(1), u=u32, eta=eta32)
    for _ in range(n_blocks - 1):
        r_u, e_u = _mul_pair(r_u, e_u, rho_ab, eta_ab, max1=sh.v_abs, max2=Fr(1), u=u32, eta=eta32)
        r_u = (1 + r_u) * (1 + u32) ** 2 * (1 + dm.u_div) - 1
        e_u = (
            (1 + u32) ** 2 * (1 + dm.u_div) * e_u
            + (1 + u32) * (1 + dm.u_div) * eta32
            + (1 + dm.u_div) * eta32
            + dm.eta
        )

    rho_U_rel = (1 + _rel_sum_rel(block, r_u)) * g_b - 1
    e_U_add = g_b * (n_blocks * _rel_sum_eta(block, e_u) + (n_blocks - 1) * eta32)

    # Final normalization error via `PallasLean.div_err_bound` (additive FTZ NOT scaled by v_abs!)
    q_err = (rho_U_rel * sh.v_abs + e_U_add + sh.v_abs * rho_L) / (1 - rho_L)
    e_o = (1 + dm.u_div) * q_err + dm.u_div * sh.v_abs + dm.eta
    e_out = e_o + (rnd(sh.v_abs + e_o, sh.out_dtype) if sh.out_dtype != "float32" else Fr(0))
    return {
        "eps_abs": e_out,
        "eps_rel_V": e_out / sh.v_abs,
        "terms": {
            "score_abs": e_s,
            "s_comp_abs": s_comp_abs,
            "rho_p": rho_p,
            "eta_p": eta_p,
            "rho_ab": rho_ab,
            "rho_wt": rho_L,
            "rho_U": rho_U_rel,
            "rho_L": rho_L,
            "e_U_add": e_U_add,
            "e_L_add": e_L_add,
            "u_div": dm.u_div,
            "o_before_cast": e_o,
        },
        "cert_model": {
            "kind": "online_normalized",
            "n_kv": sh.n_kv,
            "head_dim": sh.head_dim,
            "n_blocks": n_blocks,
            "block": block,
            "q_abs": sh.q_abs,
            "k_abs": sh.k_abs,
            "v_abs": sh.v_abs,
            "scale": sh.scale,
            "p_cast": sh.p_cast,
            "q_cast": sh.q_cast,
            "k_cast": sh.k_cast,
            "v_cast": sh.v_cast,
            "out_dtype": sh.out_dtype,
            "ue": em.ue,
            "etae": em.etae,
            "u_div": dm.u_div,
            "eta_div": dm.eta,
        },
    }


def online_exp2_normalized(
    sh: AttnShape,
    em2: Exp2Model | ExpModel,
    n_blocks: int,
    block: int,
    div_model: DivModel | None = None,
    *,
    log2_u: Fr = DEFAULT_LOG2_U,
) -> dict:
    """Level D rounding bound for TPU v6e `exp2`-based online softmax attention.

    Models `s2 = fl32(scale * log2e) * (q @ k)`, `p = exp2(s2 - m_next)`,
    `alpha = exp2(m_prev - m_next)`, `l' = alpha * l + sum(p)`,
    `o' = alpha * o + p.astype(p_cast) @ v`, final `o_scr * (1.0 / lv)` (including
    both `div_model` AND `(1 + u32) + eta32` multiplication rounding!), and
    returns `"lse_eps_abs"` bounding `|(m_scr + log2(lv)) - lse2_exact|`.
    """
    _validate_sh_positive(sh)
    if n_blocks < 1 or block < 1:
        raise ValueError("n_blocks and block must be >= 1")
    if log2_u < 0:
        raise ValueError("log2_u must be >= 0")
    dm = div_model if div_model is not None else DivModel()
    u32 = U["float32"]
    eta32 = ETA["float32"]
    e_s2, s2_comp_abs = _score2_err(sh)
    e_arg = 2 * e_s2 + rnd(2 * s2_comp_abs)
    rho_p = exp2_rel(e_arg, em2)
    eta_p = _exp_eta(em2)
    rho_ab = exp2_rel(rnd(2 * s2_comp_abs), em2)
    eta_ab = _exp_eta(em2)

    # Denominator accumulation: p -> (n_blocks - 1) * (*alpha + add), sum over block + n_blocks adds
    r_l, e_l = rho_p, eta_p
    for _ in range(n_blocks - 1):
        r_l, e_l = _mul_pair(r_l, e_l, rho_ab, eta_ab, max1=Fr(1), max2=Fr(1), u=u32, eta=eta32)
    g_b = (1 + u32) ** n_blocks
    rho_L_rel = (1 + _rel_sum_rel(block, r_l)) * g_b - 1
    e_L_add = g_b * (n_blocks * _rel_sum_eta(block, e_l) + (n_blocks - 1) * eta32)
    rho_L = rho_L_rel + e_L_add
    if rho_L < 0 or rho_L >= 1:
        raise ValueError(f"denominator relative error >= 1 ({float(rho_L):.6g}); bound invalid")

    # Numerator accumulation: p -> optional p_cast -> *v (with v_cast & PV leaf) -> (n_blocks - 1) * *alpha
    if sh.p_cast != "float32":
        r_pc, e_pc = _operand_cast_err("float32", sh.p_cast, sh.pv_precision)
        r_p_pv = (1 + rho_p) * (1 + r_pc) - 1
        e_p_pv = (1 + r_pc) * eta_p + e_pc
    else:
        r_p_pv, e_p_pv = rho_p, eta_p
    r_v, e_v = _operand_cast_err(sh.v_in_dtype, sh.v_cast, sh.pv_precision)
    pv_mul_u = (
        u32
        if (sh.p_cast == "float32" or sh.v_cast == "float32" or sh.pv_precision in ("high", "highest"))
        else Fr(0)
    )
    r_u, e_u = _mul_pair(
        r_p_pv, e_p_pv, r_v, e_v, max1=Fr(1), max2=sh.v_abs, u=pv_mul_u, eta=eta32
    )
    for _ in range(n_blocks - 1):
        r_u, e_u = _mul_pair(r_u, e_u, rho_ab, eta_ab, max1=sh.v_abs, max2=Fr(1), u=u32, eta=eta32)
    rho_U_rel = (1 + _rel_sum_rel(block, r_u)) * g_b - 1
    e_U_add = g_b * (n_blocks * _rel_sum_eta(block, e_u) + (n_blocks - 1) * eta32)

    # Final normalization `o_scr * (1.0 / lv)` (includes BOTH dm.u_div AND * (1 + u32) + eta32!)
    q_err = (rho_U_rel * sh.v_abs + e_U_add + sh.v_abs * rho_L) / (1 - rho_L)
    o_scr_abs = (1 + rho_U_rel) * sh.v_abs * sh.n_kv + e_U_add
    err_pre_mul = q_err + dm.u_div * (sh.v_abs + q_err) + dm.eta * o_scr_abs
    e_o = (1 + u32) * err_pre_mul + u32 * sh.v_abs + eta32
    e_out = e_o + (rnd(sh.v_abs + e_o, sh.out_dtype) if sh.out_dtype != "float32" else Fr(0))

    # LSE output bound: lse_ref = m_scr + log2(lv) vs lse2_exact = m_scr + log2(L_at_mscr)
    # Since e_s2 <= 1/2 (guaranteed by e_arg >= 2*e_s2 <= 1/_LN2_UP), L_at_mscr >= 2^-e_s2 >= 1/2.
    rho_L_lse = rho_L_rel + 2 * e_L_add
    if rho_L_lse >= 1:
        raise ValueError(f"LSE denominator relative error >= 1 ({float(rho_L_lse):.6g}); bound invalid")
    log2_abs = Fr(max(sh.n_kv.bit_length() + 1, 2))
    e_log2 = (rho_L_lse / (1 - rho_L_lse)) * _LOG2E_UP + log2_u * log2_abs + eta32
    lse_eps_abs = e_log2 + rnd(s2_comp_abs + log2_abs + e_log2, "float32")

    ue2 = em2.ue2 if hasattr(em2, "ue2") else em2.ue
    return {
        "eps_abs": e_out,
        "eps_rel_V": e_out / sh.v_abs,
        "lse_eps_abs": lse_eps_abs,
        "terms": {
            "score2_abs": e_s2,
            "s2_comp_abs": s2_comp_abs,
            "rho_p": rho_p,
            "eta_p": eta_p,
            "rho_ab": rho_ab,
            "rho_U": rho_U_rel,
            "rho_L": rho_L,
            "e_U_add": e_U_add,
            "e_L_add": e_L_add,
            "u_div": dm.u_div,
            "o_before_cast": e_o,
            "lse_eps_abs": lse_eps_abs,
        },
        "cert_model": {
            "kind": "online_exp2_normalized",
            "n_kv": sh.n_kv,
            "head_dim": sh.head_dim,
            "n_blocks": n_blocks,
            "block": block,
            "q_abs": sh.q_abs,
            "k_abs": sh.k_abs,
            "v_abs": sh.v_abs,
            "scale": sh.scale,
            "p_cast": sh.p_cast,
            "q_cast": sh.q_cast,
            "k_cast": sh.k_cast,
            "v_cast": sh.v_cast,
            "out_dtype": sh.out_dtype,
            "ue2": ue2,
            "etae2": eta_p,
            "u_div": dm.u_div,
            "eta_div": dm.eta,
            "log2_u": log2_u,
        },
    }


def finite_mask_error(
    n_kv: int,
    s_abs: Fr,
    v_abs: Fr,
    mask_abs: Fr = Fr(238 * 10**36),
    base2: bool = False,
) -> Fr:
    """Outward-rounded exact rational upper bound on finite-mask error `2 * V * b / B`.

    Matches `PallasLean.finiteMaskBound_sound` (`base2=False`) and
    `PallasLean.finiteMaskBound2_sound` (`base2=True`) directly:
    * `base2=False`: `2 * V * n_kv * 3^ceil(2 * s_abs) / (1 + mask_abs)`
      using `exp(2 * s_abs) <= 3^ceil(2 * s_abs)` and `exp(-M) <= 1 / (1 + M)`.
    * `base2=True`:  `2 * V * n_kv * 2^ceil(2 * s_abs) / (1 + mask_abs / 2)`
      using `2^(2 * s_abs) <= 2^ceil(2 * s_abs)` and `2^(-M) <= 1 / (1 + M / 2)`.
    """
    if n_kv < 1:
        raise ValueError(f"n_kv must be >= 1, got {n_kv}")
    if s_abs < 0 or v_abs < 0 or mask_abs <= 0:
        raise ValueError("s_abs >= 0, v_abs >= 0, and mask_abs > 0 required")
    k = math.ceil(2 * s_abs)
    if base2:
        return 2 * v_abs * n_kv * (Fr(2) ** k) / (1 + mask_abs / 2)
    return 2 * v_abs * n_kv * (Fr(3) ** k) / (1 + mask_abs)


def _safe_2x_rel(val: float, floor: Fr) -> Fr:
    """Apply a 2x outward safety factor to a measured relative error, floored at `floor`."""
    exact = Fr(float(val))
    approx = exact.limit_denominator(2**40)
    base = exact if approx < exact else approx
    return max(base * 2, floor)


def _safe_2x_abs(val: float, floor: Fr) -> Fr:
    """Apply a 2x safety factor to a measured subnormal/absolute error without underflow."""
    return max(Fr(float(val)) * 2, floor)


def load_v6e_calibration(json_path: str | Path) -> dict:
    """Load hardware EUP/VPU calibration JSON and apply a conservative 2x safety factor.

    Supports BOTH top-level schema (`validate/results_v6e.json`, `validate/results.json`)
    AND nested `data["checks"]` schema (`validate/results_v6e1.json`, `results_v6e8.json`),
    plus top-level `device_kind` or `env.device_kind`.
    Any missing or failed section falls back to conservative defaults (`ue = 1/125_000`).
    """
    p = Path(json_path)
    data = json.loads(p.read_text(encoding="utf-8"))
    checks = data.get("checks", {}) if isinstance(data.get("checks"), dict) else {}

    def _sec(name: str) -> dict:
        v = data.get(name)
        if isinstance(v, dict) and v:
            return v
        v2 = checks.get(name)
        return v2 if isinstance(v2, dict) else {}

    u32 = U["float32"]
    eta32 = ETA["float32"]

    exp_model = ExpModel(ue=DEFAULT_EXP_UE, etae=eta32)
    exp_cal = _sec("exp_calibration")
    if exp_cal.get("ok") and "ue_max_rel" in exp_cal:
        ue = _safe_2x_rel(exp_cal["ue_max_rel"], u32)
        etae = (
            _safe_2x_abs(exp_cal["etae_max_abs_below_normal"], eta32)
            if "etae_max_abs_below_normal" in exp_cal
            else eta32
        )
        exp_model = ExpModel(ue=ue, etae=etae)

    exp2_cal = _sec("exp2_calibration")
    if exp2_cal.get("ok") and (
        "ue2_max_rel" in exp2_cal or "ue_max_rel" in exp2_cal
    ):
        raw_ue2 = exp2_cal.get("ue2_max_rel", exp2_cal.get("ue_max_rel"))
        ue2 = _safe_2x_rel(raw_ue2, u32)
        raw_eta2 = exp2_cal.get(
            "etae2_max_abs_below_normal",
            exp2_cal.get("etae_max_abs_below_normal"),
        )
        etae2 = _safe_2x_abs(raw_eta2, eta32) if raw_eta2 is not None else eta32
        exp2_model = Exp2Model(ue2=ue2, etae2=etae2)
    else:
        exp2_model = Exp2Model(ue2=exp_model.ue, etae2=exp_model.etae)

    div_model = DivModel(u_div=DEFAULT_DIV_U, eta=eta32)
    div_cal = _sec("div_calibration")
    if div_cal.get("ok"):
        rels = [
            float(div_cal[k])
            for k in ("div_max_rel", "recip_max_rel")
            if k in div_cal and div_cal[k] is not None
        ]
        if rels:
            div_model = DivModel(u_div=_safe_2x_rel(max(rels), u32), eta=eta32)

    rsqrt_u = DEFAULT_RSQRT_U
    rsqrt_cal = _sec("rsqrt_calibration")
    if rsqrt_cal.get("ok"):
        for k in ("rsqrt_max_rel", "u_max_rel", "max_rel"):
            if k in rsqrt_cal and rsqrt_cal[k] is not None:
                rsqrt_u = _safe_2x_rel(rsqrt_cal[k], u32)
                break

    device_kind = (
        data.get("device_kind")
        or (data.get("env", {}) if isinstance(data.get("env"), dict) else {}).get("device_kind")
        or "TPU v6e"
    )

    return {
        "exp_model": exp_model,
        "exp2_model": exp2_model,
        "div_model": div_model,
        "rsqrt_u": rsqrt_u,
        "device_kind": device_kind,
        "source": str(p),
    }


def _norm_one_prec(p) -> str:
    if p is None:
        return "default"
    s = str(p).lower()
    if "highest" in s:
        return "highest"
    if "high" in s:
        return "high"
    if "default" in s:
        return "default"
    if "f32_f32_f32" in s or "fp32" in s:
        return "highest"
    if "bf16_bf16_f32_x3" in s or "bf16x3" in s:
        return "high"
    return "default"


def _norm_dot_prec(p) -> str:
    if isinstance(p, tuple):
        parts = [_norm_one_prec(x) for x in p]
        if "default" in parts:
            return "default"
        if "high" in parts:
            return "high"
        return "highest"
    return _norm_one_prec(p)


def _eff_mxu_dtype(in_dt: str, prec_norm: str) -> str:
    if in_dt == "float32":
        if prec_norm == "highest":
            return "float32"
        if prec_norm == "high":
            return "bf16x3"
        return "bfloat16"
    return in_dt


def dtype_chain(model) -> dict:
    """Inspect the traced jaxpr body for BOTH explicit `convert_element_type` casts
    AND implicit `dot_general` MXU precision truncations (`Precision.DEFAULT` f32->bf16,
    `HIGH` -> bf16x3, `HIGHEST` -> f32).
    """
    from jax._src import core as jc

    casts = []
    implicit_mxu_bf16 = []
    dot_precisions = []
    out_dtypes = []

    def walk(j):
        if hasattr(j, "jaxpr"):
            j = j.jaxpr
        for e in j.eqns:
            pname = e.primitive.name
            if pname == "convert_element_type":
                casts.append((
                    str(e.invars[0].aval.dtype),
                    str(e.params["new_dtype"]),
                    tuple(getattr(e.invars[0].aval, "shape", ())),
                ))
            elif pname == "dot_general":
                lhs_dt = str(e.invars[0].aval.dtype)
                rhs_dt = str(e.invars[1].aval.dtype)
                lhs_sh = tuple(getattr(e.invars[0].aval, "shape", ()))
                rhs_sh = tuple(getattr(e.invars[1].aval, "shape", ()))
                prec_norm = _norm_dot_prec(e.params.get("precision", None))
                lhs_mxu = _eff_mxu_dtype(lhs_dt, prec_norm)
                rhs_mxu = _eff_mxu_dtype(rhs_dt, prec_norm)
                if lhs_dt == "float32" and lhs_mxu == "bfloat16":
                    implicit_mxu_bf16.append(("float32", "bfloat16", lhs_sh))
                if rhs_dt == "float32" and rhs_mxu == "bfloat16":
                    implicit_mxu_bf16.append(("float32", "bfloat16", rhs_sh))
                dot_precisions.append({
                    "lhs_in": lhs_dt,
                    "rhs_in": rhs_dt,
                    "lhs_mxu": lhs_mxu,
                    "rhs_mxu": rhs_mxu,
                    "precision": prec_norm,
                    "preferred_element_type": str(e.params.get("preferred_element_type", "")),
                    "lhs_shape": lhs_sh,
                    "rhs_shape": rhs_sh,
                })
            elif pname in ("swap", "addupdate") and len(e.invars) >= 2:
                av = getattr(e.invars[1], "aval", None)
                if av is not None and hasattr(av, "dtype"):
                    out_dtypes.append(str(av.dtype))
            for v in e.params.values():
                for x in (v if isinstance(v, (tuple, list)) else (v,)):
                    if isinstance(x, jc.Jaxpr) or (hasattr(x, "jaxpr") and isinstance(x.jaxpr, jc.Jaxpr)):
                        walk(x)

    walk(model.body)
    f32_to_bf16 = [c for c in casts if c[0] == "float32" and c[1] == "bfloat16"]

    # Derive effective Q/K/P/V operand precisions from traced dot_general equations
    if len(dot_precisions) >= 2:
        d0, d1 = dot_precisions[0], dot_precisions[1]
        q_cast, k_cast = d0["lhs_mxu"], d0["rhs_mxu"]
        q_in, k_in = d0["lhs_in"], d0["rhs_in"]
        qk_prec = d0["precision"]
        p_cast, v_cast = d1["lhs_mxu"], d1["rhs_mxu"]
        p_in, v_in = d1["lhs_in"], d1["rhs_in"]
        pv_prec = d1["precision"]
    elif len(dot_precisions) == 1:
        d0 = dot_precisions[0]
        q_cast, k_cast = d0["lhs_mxu"], d0["rhs_mxu"]
        q_in, k_in = d0["lhs_in"], d0["rhs_in"]
        qk_prec = d0["precision"]
        p_cast = v_cast = q_cast
        p_in = v_in = q_in
        pv_prec = qk_prec
    else:
        q_cast = k_cast = p_cast = v_cast = "bfloat16" if (f32_to_bf16 or implicit_mxu_bf16) else "float32"
        q_in = k_in = p_in = v_in = q_cast
        qk_prec = pv_prec = "default"

    out_dt = "float32"
    if out_dtypes:
        out_dt = out_dtypes[-1]
    elif hasattr(model, "blocks"):
        outs = [getattr(b, "aval", None) for b in model.blocks if getattr(b, "is_out", False)]
        if outs and outs[0] is not None:
            out_dt = str(outs[0].dtype)

    return {
        "f32_to_bf16": f32_to_bf16,
        "implicit_mxu_bf16": implicit_mxu_bf16,
        "dot_precisions": dot_precisions,
        "q_cast": q_cast,
        "k_cast": k_cast,
        "p_cast": p_cast,
        "v_cast": v_cast,
        "q_in_dtype": q_in,
        "k_in_dtype": k_in,
        "p_in_dtype": p_in,
        "v_in_dtype": v_in,
        "qk_precision": qk_prec,
        "pv_precision": pv_prec,
        "out_dtype": out_dt,
        "all": casts,
    }


def gmm_roundoff(
    k_dim: int,
    tiles_k: int,
    lhs_abs: Fr,
    rhs_abs: Fr,
    out_dtype: str = "float32",
) -> dict:
    """Level D rounding bound for Grouped Matrix Multiply (`megablox_gmm`):
    each `tk = k_dim // tiles_k` tile multiplies `bf16 * bf16` in `f32` (including
    `tk * ETA["float32"]` subnormal FTZ leaf underflow!), sums via `STree.err_bound`,
    then accumulates `tiles_k` partial sums in `f32`.
    """
    if k_dim < 1 or tiles_k < 1 or k_dim % tiles_k != 0:
        raise ValueError(f"Invalid k_dim={k_dim}, tiles_k={tiles_k}")
    if lhs_abs < 0 or rhs_abs < 0:
        raise ValueError("lhs_abs and rhs_abs must be >= 0")
    tk = k_dim // tiles_k
    eta32 = ETA["float32"]
    tile_asum = tk * lhs_abs * rhs_abs
    e_tile = tree_sum(tk, tile_asum, tk * eta32, "float32")
    e_acc = tree_sum(tiles_k, tiles_k * tile_asum, tiles_k * e_tile, "float32")
    full_abs = tiles_k * tile_asum + e_acc
    e_out = e_acc + (rnd(full_abs, out_dtype) if out_dtype != "float32" else Fr(0))
    return {
        "eps_abs": e_out,
        "terms": {"tile_err": e_tile, "acc_err": e_acc},
        "cert_model": {
            "kind": "gmm",
            "tk": tk,
            "tiles_k": tiles_k,
            "k_dim": k_dim,
            "lhs_abs": lhs_abs,
            "rhs_abs": rhs_abs,
            "out_dtype": out_dtype,
        },
    }


def quant_gmm_roundoff(
    k_dim: int,
    tiles_k: int,
    num_q_blocks: int,
    lhs_abs: Fr,
    rhs_abs: Fr,
    scale_abs: Fr = Fr(1),
    existing_abs: Fr = Fr(0),
    out_dtype: str = "float32",
) -> dict:
    """Level D rounding bound for quantized Grouped Matrix Multiply:
    `existing_out + sum_{q=0}^{num_q_blocks-1} rhs_scale_q * gmm_block_q(lhs, rhs)`.
    """
    if num_q_blocks < 1:
        raise ValueError(f"num_q_blocks must be >= 1, got {num_q_blocks}")
    if scale_abs < 0 or existing_abs < 0:
        raise ValueError("scale_abs and existing_abs must be >= 0")
    r_gmm = gmm_roundoff(k_dim, tiles_k, lhs_abs, rhs_abs, out_dtype="float32")
    blk_abs = k_dim * lhs_abs * rhs_abs
    e_blk = r_gmm["eps_abs"]
    scaled_abs = blk_abs * scale_abs
    e_scaled = e_blk * scale_abs + rnd(scaled_abs + e_blk * scale_abs, "float32")
    n_leaves = num_q_blocks + (1 if existing_abs > 0 else 0)
    total_asum = num_q_blocks * scaled_abs + existing_abs
    total_esum = num_q_blocks * e_scaled
    e_acc = tree_sum(n_leaves, total_asum, total_esum, "float32")
    e_out = e_acc + (rnd(total_asum + e_acc, out_dtype) if out_dtype != "float32" else Fr(0))
    return {
        "eps_abs": e_out,
        "terms": {"block_err": e_blk, "scaled_err": e_scaled, "acc_err": e_acc},
        "cert_model": {
            "kind": "quant_gmm",
            "k_dim": k_dim,
            "tiles_k": tiles_k,
            "num_q_blocks": num_q_blocks,
            "lhs_abs": lhs_abs,
            "rhs_abs": rhs_abs,
            "scale_abs": scale_abs,
            "existing_abs": existing_abs,
            "out_dtype": out_dtype,
        },
    }


def qk_norm_rope_roundoff(
    hd: int,
    x_abs: Fr,
    w_abs: Fr,
    min_rms: Fr,
    out_dtype: str = "bfloat16",
    *,
    eps: Fr = Fr(1, 1_000_000),
    rsqrt_u: Fr = DEFAULT_RSQRT_U,
    cs_abs: Fr = Fr(1),
    cs_dtype: str | None = "bfloat16",
) -> dict:
    """Level D rounding bound for `qk_norm_rope` (regularized RMSNorm + NeoX RoPE).

    Soundly models:
    * `x^2` subnormal FTZ (`hd * ETA["float32"]`)
    * `tree_sum` reduction over `hd` + `/ hd` rounding (0 when power of 2, `u32` otherwise)
    * `+ fl32(eps)` representation & addition rounding against regularized `sqrt(ms + eps)`
    * `lax.rsqrt` with calibrated `rsqrt_u` (`PallasLean.RsqrtModel`) + `rsqrt_rel_err`
    * `* xh * w` with FTZ `ETA["float32"]`
    * `cos_sin` quantization `e_cs = rnd(cs_abs, cs_dtype) if cs_dtype else Fr(0)`
    * `e_rope` via `mul_err` using `norm_comp_abs = norm_abs + e_norm` and `cs_comp_abs = cs_abs + e_cs`.
    """
    if hd < 1:
        raise ValueError(f"hd must be >= 1, got {hd}")
    if min_rms <= 0:
        raise ValueError(f"min_rms must be > 0, got {min_rms}")
    if x_abs < 0 or w_abs < 0 or eps < 0 or rsqrt_u < 0 or cs_abs < 0:
        raise ValueError("x_abs, w_abs, eps, rsqrt_u, and cs_abs must be >= 0")

    u32 = U["float32"]
    eta32 = ETA["float32"]
    u_div_hd = Fr(0) if (hd & (hd - 1)) == 0 else u32
    g = (1 + u32) ** (hd - 1)
    # sum(x_i^2) has leaf FTZ hd * eta32 and tree rounding (g - 1) * asum + (hd - 1) * g * eta32
    rho_sum = (g - 1) * (x_abs / min_rms) ** 2
    e_sum_add = g * (2 * hd - 1) * eta32
    rho_ms = (1 + rho_sum) * (1 + u_div_hd) - 1
    e_ms_add = (1 + u_div_hd) * (e_sum_add / hd) + eta32

    denom_lo = min_rms ** 2 + eps
    eps_err = _f32_rep_err(eps)
    # ms~ + fl32(eps) rounded in f32
    rho_denom = (1 + u32) * (1 + rho_ms + (e_ms_add + eps_err) / denom_lo) - 1 + eta32 / denom_lo
    if rho_denom < 0 or rho_denom >= 1:
        raise ValueError(f"RMSNorm denominator relative error >= 1 ({float(rho_denom):.6g}); bound invalid")

    # rsqrt perturbation bound (exact rational proof in Lean: PallasLean.rsqrt_rel_err)
    rho_rsqrt_exact = rho_denom / (2 * (1 - rho_denom))
    rho_rstd = (1 + rho_rsqrt_exact) * (1 + rsqrt_u) - 1

    # xh * rstd * w in f32 (2 multiplies with FTZ)
    r1 = (1 + rho_rstd) * (1 + u32) - 1
    e1 = (1 + u32) * x_abs * eta32 + eta32
    rho_norm = (1 + r1) * (1 + u32) - 1
    e_norm_add = (1 + u32) * w_abs * e1 + eta32
    norm_abs = (x_abs / min_rms) * w_abs
    e_norm = rho_norm * norm_abs + e_norm_add
    norm_comp_abs = norm_abs + e_norm

    # cos_sin quantization + RoPE: x1 * c - x2 * s via `mul_err`
    e_cs = rnd(cs_abs, cs_dtype) if cs_dtype is not None else Fr(0)
    cs_comp_abs = cs_abs + e_cs
    prod_comp_abs = norm_comp_abs * cs_comp_abs
    e_mul_rnd = rnd(prod_comp_abs, "float32")
    e_mul = norm_abs * e_cs + cs_abs * e_norm + e_norm * e_cs + e_mul_rnd
    rope_abs = 2 * norm_abs * cs_abs
    e_rope = 2 * e_mul + rnd(2 * (prod_comp_abs + e_mul_rnd), "float32")
    e_out = e_rope + (rnd(rope_abs + e_rope, out_dtype) if out_dtype != "float32" else Fr(0))

    u_cs = U[cs_dtype] if cs_dtype is not None else Fr(0)
    eta_cs = ETA[cs_dtype] if cs_dtype is not None else Fr(0)
    return {
        "eps_abs": e_out,
        "terms": {
            "rho_denom": rho_denom,
            "rho_rstd": rho_rstd,
            "e_norm": e_norm,
            "e_cs": e_cs,
            "e_rope": e_rope,
            "rsqrt_u": rsqrt_u,
        },
        "cert_model": {
            "kind": "qk_norm_rope",
            "hd": hd,
            "x_abs": x_abs,
            "w_abs": w_abs,
            "min_rms": min_rms,
            "eps": eps,
            "rsqrt_u": rsqrt_u,
            "cs_abs": cs_abs,
            "u_cs": u_cs,
            "eta_cs": eta_cs,
            "out_dtype": out_dtype,
        },
    }
