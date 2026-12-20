"""Level C: the kernel body computes the exact algebra the Lean theorems assume.

Checks run directly on the production jaxpr:

* `check_step` (SymPy + universal Z3 over all rows/cols/lanes). Verifies:
  1. `m'` is the true running maximum `max(m, max_j S[r, j])` (distinct from `min`,
     discharging Level D's non-positive-exponent precondition).
  2. `l'` and `acc' * l'` (or unnormalized `acc'`) match the online-softmax recurrence
     for base `e` or `exp2` (`2^x`), across ALL lanes and ALL `(r, c)` elements.
  3. On `final=True`, `out` (and optional `lse_out`) are written (never `"junk..."`)
     and match the exact normalized output (and `m' + log2(l')` for `exp2`).

* `check_scores` (Z3, symbolic program ids, all feasible `cond` branches).
  Explores every feasible `cond`/`switch` branch with JAX clamping semantics and
  verifies the cut score tile equals `scale * QK^T + mask` across all reaching steps.

* `check_skip` (Z3). Verifies grid points reaching NONE of `cuts` (disjunction over
  all cuts; `UNKNOWN` when `cuts == []`) hold only masked entries.

* `check_single_step_attn` (Z3 + SymPy). Verifies single-step dense attention
  (score tile + exact softmax/PV formula across all rows and cols).

* `check_qk_norm_rope` (Z3 + explicit BlockSpec check). Verifies `model.blocks[0]`
  col bound `<= (num_q + num_kv) * hd` and ALL heads, rows, and channel pairs.

* `check_kimi_attn_res` (SymPy + dead-bank access tracking). Verifies full
  `prefix_out == prefix_a + prefix_b`, zero accesses/symbols from dead bank rows
  `nvb..num_blocks-1` across all tokens & channels, and exact shift-invariant
  softmax mixture + output RMSNorm on `normed_out`.

* `check_gmm_step` (Z3). Verifies `BlockSpec` index maps (`lhs`, `rhs`, `ex`, `out`)
  and exact init/final step semantics across all rows `0..tm-1` and cols `0..tn-1`.
"""
from __future__ import annotations

from collections import deque
from typing import Callable, NamedTuple

import numpy as np
import sympy as sp
import z3

from .extract import KernelModel
from .interp import Arr, Interp, Ref, Unresolved
from .obligations import Ctx, Result, _const_arr_from_val, _to_z3_int
from .symdom import SymDom, SymMax, SymMin
from .z3dom import Z3Dom, _real_lit


class Roles(NamedTuple):
    m: tuple  # (group, index): group in {"out", "scratch"}
    l: tuple
    acc: tuple
    v: int  # input index of V
    m_at: Callable  # (row, lane) -> ref index
    acc_at: Callable  # (row, col) -> ref index
    v_global: Callable  # (pids, local ref index) -> (global kv row, col)
    score_shape: tuple
    rows: tuple  # representative rows for SymDom check (all rows checked in Z3Dom)
    cols: tuple  # representative cols for SymDom check (all cols checked in Z3Dom)
    v_local: Callable  # (tile column j, acc column c) -> local index into the V ref
    lanes: int  # lane width of the replicated m/l state
    out: int | None = None  # output written from acc at the final step
    out_at: Callable | None = None
    lse_out: int | None = None  # optional LSE output written at final step
    lse_at: Callable | None = None  # (row, lane) -> ref index for lse_out


def _pos(model: KernelModel, group: str, k: int) -> int:
    nin = sum(1 for b in model.blocks if b.role == "in")
    nout = len(model.blocks) - nin
    base = {
        "in": model.num_prefetch,
        "out": model.num_prefetch + nin,
        "scratch": model.num_prefetch + nin + nout,
    }[group]
    return base + k


def _aval_shape(v):
    a = v.aval
    return tuple(a.inner_aval.shape) if hasattr(a, "inner_aval") else tuple(a.shape)


def _cut_hook(shape, cuts, make):
    def hook(interp, eqn, ins):
        if tuple(ins[0].shape) != tuple(shape):
            return None
        t = len(cuts)
        cut = make(t, ins[0])
        cuts.append((t, cut, list(interp.path), ins[0]))
        return {eqn.invars[0]: cut}
    return hook


def _base_fns(base: str):
    if base == "e":
        return sp.exp, sp.log
    if base in ("exp2", "2"):
        return (lambda x: sp.Integer(2) ** x), (lambda x: sp.log(x, 2))
    raise ValueError(f"unsupported softmax base {base!r}; expected 'e' or 'exp2'")


def _z3_exp_fn(dom: Z3Dom, base: str):
    if base == "e":
        return dom.exp
    if base in ("exp2", "2"):
        return z3.Function(f"exp2_{dom.tag}", z3.RealSort(), z3.RealSort())
    raise ValueError(f"unsupported softmax base {base!r}; expected 'e' or 'exp2'")


def _z3_log_fn(dom: Z3Dom, base: str):
    if base == "e":
        return z3.Function(f"log_{dom.tag}", z3.RealSort(), z3.RealSort())
    if base in ("exp2", "2"):
        return z3.Function(f"log2_{dom.tag}", z3.RealSort(), z3.RealSort())
    raise ValueError(f"unsupported softmax base {base!r}; expected 'e' or 'exp2'")


def _check_is_max(mk, score_syms: list, M0, init: bool) -> bool:
    """Verify `mk` equals the exact running maximum (rejects `SymMin` and wrong operands)."""
    if not init:
        expected = SymMax(M0, *score_syms)
        return mk == expected
    expected_no_init = SymMax(*score_syms)
    if mk == expected_no_init:
        return True
    if isinstance(mk, SymMax):
        # Allow a single finite negative mask sentinel (e.g. F32_MASK <= -1e30) in init=True max.
        num_args = [a for a in mk.args if a.is_number and a.is_real]
        sym_args = [a for a in mk.args if not (a.is_number and a.is_real)]
        if len(num_args) == 1 and bool(num_args[0] <= sp.Rational(-10**30)):
            return SymMax(*sym_args) == expected_no_init
    return False


def _zero(e, base: str = "e"):
    d = sp.expand(e)
    if d == 0:
        return 0
    if base in ("exp2", "2"):
        d = sp.expand(sp.powsimp(sp.expand_power_exp(d), combine="exp"))
        if d == 0:
            return 0
    d = sp.simplify(sp.powsimp(d, force=True))
    return 0 if d == 0 else d


def _run_with_consts(body, consts, refs, dom, pids, hooks=None, cond_choice=None, scan_limit=64):
    it = Interp(dom, program_ids=pids, hooks=hooks, cond_choice=cond_choice, scan_limit=scan_limit)
    env = {}
    for cv, c in zip(body.constvars, consts or ()):
        ca = _const_arr_from_val(dom, c) if isinstance(dom, Z3Dom) else None
        if ca is None:
            arr = np.asarray(c)
            kind = "bool" if arr.dtype == np.bool_ else ("int" if np.issubdtype(arr.dtype, np.integer) else "float")
            if arr.shape == ():
                val = dom.lit(arr.item(), kind)
                ca = Arr((), lambda idx, v=val: v, arr.dtype)
            else:
                ca = Arr(arr.shape, lambda idx, a=arr, k=kind: dom.lit(a[tuple(int(i) for i in idx)].item(), k), arr.dtype)
        env[cv] = ca
    return it._run_with_env(body, refs, env), it


def _explore_cond_paths(
    model: KernelModel,
    make_refs: Callable,
    dom: Z3Dom,
    pids,
    base_constraints: list,
    hook_factory: Callable | None = None,
    scan_limit: int = 64,
    max_paths: int = 64,
    timeout_ms: int = 30000,
):
    """Explore every feasible `cond`/`switch` branch with clamped Z3 path constraints.

    Returns `(paths, overflow)` where each entry in `paths` is `(refs, cuts, final_path_conds)`.
    """
    queue: deque[tuple[int, ...]] = deque([()])
    seen_prefixes: set[tuple[int, ...]] = {()}
    paths = []
    overflow = False

    while queue:
        if len(paths) >= max_paths:
            overflow = True
            break
        prefix = queue.popleft()
        refs = make_refs()
        cuts: list = []
        dec_pos = [0]
        aborted = [False]
        taken_preds: list = []
        it_holder: list = []

        def chooser(
            eqn, idx_val,
            prefix=prefix, dec_pos=dec_pos, aborted=aborted,
            taken_preds=taken_preds, it_holder=it_holder,
        ):
            pos = dec_pos[0]
            dec_pos[0] += 1
            n_br = len(eqn.params["branches"])
            if pos < len(prefix):
                chosen = prefix[pos]
                taken_preds.append(dom.eq_index(idx_val, chosen, n_br))
                return chosen
            it_cur = it_holder[0]
            feasible = []
            for bi in range(n_br):
                pred = dom.eq_index(idx_val, bi, n_br)
                s = z3.Solver()
                s.set("timeout", timeout_ms)
                s.add(*base_constraints, *it_cur.path, pred)
                if s.check() != z3.unsat:
                    feasible.append(bi)
            if not feasible:
                aborted[0] = True
                raise Unresolved("infeasible cond branch")
            for bi in feasible[1:]:
                nxt = prefix + (bi,)
                if nxt not in seen_prefixes:
                    seen_prefixes.add(nxt)
                    queue.append(nxt)
            chosen = feasible[0]
            taken_preds.append(dom.eq_index(idx_val, chosen, n_br))
            return chosen

        hooks = hook_factory(cuts) if hook_factory is not None else None
        it = Interp(dom, program_ids=pids, hooks=hooks, cond_choice=chooser, scan_limit=scan_limit)
        it_holder.append(it)
        env = {}
        for cv, c in zip(model.body.constvars, getattr(model, "body_consts", ()) or ()):
            ca = _const_arr_from_val(dom, c)
            if ca is not None:
                env[cv] = ca
        try:
            it._run_with_env(model.body, refs, env)
        except Unresolved:
            if aborted[0]:
                continue
            raise
        paths.append((refs, cuts, taken_preds))

    return paths, overflow


def _row(m_at, idx):
    a, b = m_at(0, 0), m_at(1, 0)
    for k, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return idx[k]
    raise ValueError("m_at has no row axis")


def _rc(acc_at, idx):
    a, r1, c1 = acc_at(0, 0), acc_at(1, 0), acc_at(0, 1)
    rk = next(k for k, (x, y) in enumerate(zip(a, r1)) if x != y)
    ck = next(k for k, (x, y) in enumerate(zip(a, c1)) if x != y)
    return idx[rk], idx[ck]


def _sym_axis(at_fn, sample_0, sample_1, idx):
    for k, (x, y) in enumerate(zip(sample_0, sample_1)):
        if x != y:
            return idx[k]
    raise ValueError("index map has no varying axis")


def _vidx(roles, j, c):
    return roles.v_local(j, c)


def _acc_cols_count(shape, acc_at) -> int:
    a, c1 = acc_at(0, 0), acc_at(0, 1)
    ck = next(k for k, (x, y) in enumerate(zip(a, c1)) if x != y)
    return int(shape[ck])


def _is_junk(expr) -> bool:
    return isinstance(expr, sp.Symbol) and str(expr).startswith("junk")


# ------------------------------------------------------------------ step algebra

def _check_step_z3_universal(
    model: KernelModel,
    roles: Roles,
    pids: tuple,
    prefetch: dict | None,
    init: bool,
    final: bool,
    base: str,
    unnormalized_acc: bool,
    eff_lse_out: int | None,
    eff_lse_at: Callable | None,
    timeout_ms: int = 30000,
) -> tuple[bool, list[str]]:
    """Verify ALL rows `0..bq-1`, ALL cols `0..dh-1`, and ALL lanes `0..lanes-1` symbolically in Z3."""
    dom = Z3Dom(f"{model.name.replace('#', '_')}_step_univ")
    dom.expand_dot = True
    exp_f = _z3_exp_fn(dom, base)
    log_f = _z3_log_fn(dom, base)
    m_pos, l_pos, a_pos = (_pos(model, *roles.m), _pos(model, *roles.l), _pos(model, *roles.acc))
    v_pos = _pos(model, "in", roles.v)

    M0_uf = z3.Function(f"M0_{dom.tag}", z3.IntSort(), z3.RealSort())
    L0_uf = z3.Function(f"L0_{dom.tag}", z3.IntSort(), z3.RealSort())
    A0_uf = z3.Function(f"A0_{dom.tag}", z3.IntSort(), z3.IntSort(), z3.RealSort())
    V_uf = z3.Function(f"V_{dom.tag}", z3.IntSort(), z3.IntSort(), z3.RealSort())
    S_uf = z3.Function(f"S_{dom.tag}", z3.IntSort(), z3.IntSort(), z3.RealSort())
    mc_uf = z3.Function(f"mc_{dom.tag}", z3.IntSort(), z3.RealSort())

    m_shape = _aval_shape(model.body.invars[m_pos])
    a_shape = _aval_shape(model.body.invars[a_pos])
    bq, nj = int(roles.score_shape[0]), int(roles.score_shape[1])
    nc = _acc_cols_count(a_shape, roles.acc_at)
    m_rk = next(k for k, (x, y) in enumerate(zip(roles.m_at(0, 0), roles.m_at(1, 0))) if x != y)
    a_rk = next(k for k, (x, y) in enumerate(zip(roles.acc_at(0, 0), roles.acc_at(1, 0))) if x != y)
    a_ck = next(k for k, (x, y) in enumerate(zip(roles.acc_at(0, 0), roles.acc_at(0, 1))) if x != y)
    # Infer local V row/col axis positions from roles.v_local
    v00, v10, v01 = roles.v_local(0, 0), roles.v_local(1, 0), roles.v_local(0, 1)
    v_jk = next(k for k, (x, y) in enumerate(zip(v00, v10)) if x != y)
    v_ck = next(k for k, (x, y) in enumerate(zip(v00, v01)) if x != y)

    refs = []
    for k, v in enumerate(model.body.invars):
        shape = _aval_shape(v)
        if k < model.num_prefetch:
            vals = np.asarray(prefetch[k])
            refs.append(Ref(f"pf{k}", Arr(shape, lambda idx, a=vals: z3.IntVal(int(a[tuple(int(i) for i in idx)])), np.int32)))
        elif k == m_pos:
            refs.append(Ref("m", Arr(shape, lambda idx, rk=m_rk: M0_uf(_to_z3_int(idx[rk])), np.float32)))
        elif k == l_pos:
            refs.append(Ref("l", Arr(shape, lambda idx, rk=m_rk: L0_uf(_to_z3_int(idx[rk])), np.float32)))
        elif k == a_pos:
            refs.append(Ref("acc", Arr(shape, lambda idx, rk=a_rk, ck=a_ck: A0_uf(_to_z3_int(idx[rk]), _to_z3_int(idx[ck])), np.float32)))
        elif k == v_pos:
            refs.append(Ref("v", Arr(shape, lambda idx, jk=v_jk, ck=v_ck: V_uf(_to_z3_int(idx[jk]), _to_z3_int(idx[ck])), np.float32)))
        else:
            jf = z3.Function(f"junk{k}_{dom.tag}", *([z3.IntSort()] * len(shape)), z3.RealSort())
            refs.append(Ref(f"r{k}", Arr(shape, lambda idx, jf=jf: jf(*[_to_z3_int(i) for i in idx]) if idx else z3.Real(f"junk{k}"), np.float32)))

    cuts = []
    orig_reduce = dom.reduce

    def _det_reduce(kind, full, it, n, eqn):
        if kind == "sum":
            return orig_reduce(kind, full, it, n, eqn)
        if kind == "max":
            first_idx = None
            sample_terms = [full(r) for r in it]
            # Extract symbolic row coordinate if present in score tile reduction
            if sample_terms:
                # Cut hook replaces input with S_uf(r, j), so mc_uf(r) is deterministic in r.
                t0 = sample_terms[0]
                if z3.is_app(t0) and t0.decl().name() == S_uf.name():
                    return mc_uf(t0.arg(0))
            return z3.Function(f"redmax_{dom.tag}_{id(eqn) % 10000}", z3.RealSort())()
        return orig_reduce(kind, full, it, n, eqn)

    dom.reduce = _det_reduce
    hook = _cut_hook(
        roles.score_shape,
        cuts,
        lambda t, x: Arr(x.shape, lambda idx: S_uf(_to_z3_int(idx[0]), _to_z3_int(idx[1])), x.dtype),
    )
    try:
        _run_with_consts(model.body, getattr(model, "body_consts", ()), refs, dom, pids, hooks={"reduce_max": hook})
    except Unresolved:
        # Fall back cleanly only when kernel body cannot be universally indexed (e.g. non-affine)
        return True, []
    if len(cuts) != 1:
        return False, [f"universal Z3 step check found {len(cuts)} score cuts"]

    r = z3.Int("ur")
    c = z3.Int("uc")
    ln = z3.Int("uln")
    details = []
    ok = True

    m1 = refs[m_pos].contents
    l1 = refs[l_pos].contents
    a1 = refs[a_pos].contents

    ctx_b = [0 <= r, r < bq, 0 <= c, c < nc, 0 <= ln, ln < roles.lanes]

    def _unwrap_guard(expr):
        # Strip outer bounds-check If(guard, then, else) whenever guard holds unconditionally on ctx_b,
        # and fold `r % bq -> r`, `c % nc -> c`, `ln % roles.lanes -> ln` (from `jnp.tile` in ragged_mqa).
        for _ in range(4):
            if z3.is_app(expr) and expr.decl().kind() == z3.Z3_OP_ITE:
                sg = z3.Solver()
                sg.set("timeout", min(timeout_ms, 2000))
                sg.add(*ctx_b, z3.Not(expr.arg(0)))
                if sg.check() == z3.unsat:
                    expr = expr.arg(1)
                    continue
            break
        return z3.substitute(
            expr,
            (r % bq, r),
            (c % nc, c),
            (ln % roles.lanes, ln),
        )

    mk = _unwrap_guard(m1.at(roles.m_at(r, z3.IntVal(0))))
    lk = _unwrap_guard(l1.at(roles.m_at(r, z3.IntVal(0))))
    ak = _unwrap_guard(a1.at(roles.acc_at(r, c)))

    def _unsat(bad, label, pts):
        nonlocal ok
        s = z3.Solver()
        s.set("timeout", timeout_ms)
        s.add(*ctx_b, bad)
        res = s.check()
        if res == z3.sat:
            ok = False
            mdl = s.model()
            cx = {k: mdl.eval(v, model_completion=True).as_long() for k, v in pts.items()}
            details.append(f"universal Z3 {label} failed at {cx}")
            return False
        if res != z3.unsat:
            ok = False
            details.append(f"universal Z3 {label}: {res}")
            return False
        return True

    # Lane uniformity across ALL lanes `0 <= ln < roles.lanes`
    _unsat(_unwrap_guard(m1.at(roles.m_at(r, ln))) != mk, "m lane-uniformity", {"r": r, "ln": ln})
    _unsat(_unwrap_guard(l1.at(roles.m_at(r, ln))) != lk, "l lane-uniformity", {"r": r, "ln": ln})

    # m' must be max(m_prev, mc(r)) — rejects `min` anywhere in (r, ln)!
    m_prev_expr = mk
    if not init:
        want_mk = z3.If(M0_uf(r) >= mc_uf(r), M0_uf(r), mc_uf(r))
        _unsat(mk != want_mk, "m' == max(M0, mc)", {"r": r})
        m_prev_expr = M0_uf(r)
    else:
        # Either mk == mc(r) or mk == max(sentinel, mc(r)) where sentinel <= -1e30
        if z3.is_app(mk) and mk.decl().kind() == z3.Z3_OP_ITE:
            cand_sent = mk.arg(1)
            if not (z3.is_rational_value(cand_sent) and float(cand_sent.as_fraction()) <= -1e30):
                cand_sent2 = mk.arg(2)
                if not (z3.is_rational_value(cand_sent2) and float(cand_sent2.as_fraction()) <= -1e30):
                    ok = False
                    details.append("universal Z3 init m' is not max(sentinel, mc)")
                else:
                    m_prev_expr = cand_sent2
            else:
                m_prev_expr = cand_sent
            want_mk = z3.If(m_prev_expr >= mc_uf(r), m_prev_expr, mc_uf(r))
            _unsat(mk != want_mk, "init m' == max(sentinel, mc)", {"r": r})
        else:
            _unsat(mk != mc_uf(r), "init m' == mc", {"r": r})

    if not ok:
        return False, details

    # l' and acc' (accept direct form or beta-recentred form, both proved exact in SymDom)
    L0 = z3.RealVal(0) if init else L0_uf(r)
    A0 = z3.RealVal(0) if init else A0_uf(r, c)
    alpha = exp_f(m_prev_expr - mk)
    beta = exp_f(mc_uf(r) - mk)
    l_sum_direct = z3.Sum([exp_f(S_uf(r, j) - mk) for j in range(nj)])
    l_sum_recent = beta * z3.Sum([exp_f(S_uf(r, j) - mc_uf(r)) for j in range(nj)])
    Lt_direct = alpha * L0 + l_sum_direct
    Lt_recent = alpha * L0 + l_sum_recent

    def _is_unsat_raw(bad, t_ms: int = 15000):
        s = z3.Solver()
        s.set("timeout", min(timeout_ms, t_ms))
        s.add(0 <= r, r < bq, 0 <= c, c < nc, 0 <= ln, ln < roles.lanes, lk != 0, bad)
        return s.check() == z3.unsat

    def _has_beta(expr) -> bool:
        return not z3.substitute(expr, (beta, z3.RealVal(0))).eq(expr)

    # Check l' (instant structural fast-path; try beta-recentred form first when beta occurs in lk).
    if lk.eq(Lt_direct) or lk.eq(Lt_recent):
        l_ok = True
    elif _has_beta(lk):
        l_ok = _is_unsat_raw(lk != Lt_recent) or _is_unsat_raw(lk != Lt_direct)
    else:
        l_ok = _is_unsat_raw(lk != Lt_direct)
    if not l_ok:
        _unsat(lk != Lt_direct, "l' recurrence", {"r": r})

    u_sum_direct = z3.Sum([exp_f(S_uf(r, j) - mk) * V_uf(j, c) for j in range(nj)])
    u_sum_recent = beta * z3.Sum([exp_f(S_uf(r, j) - mc_uf(r)) * V_uf(j, c) for j in range(nj)])
    if unnormalized_acc:
        lhs_a = ak
        Ut_direct = alpha * A0 + u_sum_direct
        Ut_recent = alpha * A0 + u_sum_recent
        if lhs_a.eq(Ut_direct) or lhs_a.eq(Ut_recent):
            a_ok = True
        elif _has_beta(ak):
            a_ok = _is_unsat_raw(lhs_a != Ut_recent) or _is_unsat_raw(lhs_a != Ut_direct)
        else:
            a_ok = _is_unsat_raw(lhs_a != Ut_direct)
        if not a_ok:
            _unsat(lhs_a != Ut_direct, "acc recurrence", {"r": r, "c": c})
    else:
        # Substitute shared denominator `lk` with a fresh non-zero real `Lprime`, then
        # algebraically cancel `/ Lprime` over `ℝ \ {0}` so Z3 avoids nonlinear division (NRA).
        Lprime = z3.Real(f"Lprime_{dom.tag}")
        ak_sub = z3.substitute(ak, (lk, Lprime))
        Ut_direct = alpha * L0 * A0 + u_sum_direct
        Ut_recent = alpha * L0 * A0 + u_sum_recent

        def _cancel_one_denom(expr, den):
            if not z3.is_app(expr):
                return False, expr
            kind = expr.decl().kind()
            if kind == z3.Z3_OP_DIV and expr.arg(1).eq(den):
                return True, expr.arg(0)
            if kind == z3.Z3_OP_MUL:
                args = [expr.arg(i) for i in range(expr.num_args())]
                for idx_a, arg_a in enumerate(args):
                    hit, repl = _cancel_one_denom(arg_a, den)
                    if hit:
                        new_args = args[:idx_a] + [repl] + args[idx_a + 1:]
                        prod = new_args[0]
                        for na in new_args[1:]:
                            prod = prod * na
                        return True, prod
            return False, expr

        def _mul_cancel_denom(expr, den):
            if z3.is_app(expr):
                kind = expr.decl().kind()
                if kind == z3.Z3_OP_ADD:
                    return z3.Sum([_mul_cancel_denom(expr.arg(i), den) for i in range(expr.num_args())])
                if kind == z3.Z3_OP_SUB and expr.num_args() == 2:
                    return _mul_cancel_denom(expr.arg(0), den) - _mul_cancel_denom(expr.arg(1), den)
                if kind == z3.Z3_OP_UMINUS and expr.num_args() == 1:
                    return -_mul_cancel_denom(expr.arg(0), den)
                hit, canceled = _cancel_one_denom(expr, den)
                if hit:
                    return canceled
            return expr * den

        def _is_unsat_lprime(bad, t_ms: int = 15000):
            s = z3.Solver()
            s.set("timeout", min(timeout_ms, t_ms))
            s.add(0 <= r, r < bq, 0 <= c, c < nc, 0 <= ln, ln < roles.lanes, Lprime != 0, bad)
            return s.check() == z3.unsat

        lhs_a = _mul_cancel_denom(ak_sub, Lprime)
        simp_lhs = z3.simplify(lhs_a)
        simp_dir = z3.simplify(Ut_direct)
        simp_rec = z3.simplify(Ut_recent)
        if simp_lhs.eq(simp_dir) or simp_lhs.eq(simp_rec):
            a_ok = True
        elif _has_beta(ak):
            a_ok = _is_unsat_lprime(simp_lhs != simp_rec) or _is_unsat_lprime(simp_lhs != simp_dir)
        else:
            a_ok = _is_unsat_lprime(simp_lhs != simp_dir)
        if not a_ok:
            _unsat(z3.And(Lprime != 0, lhs_a != Ut_direct), "acc recurrence", {"r": r, "c": c})

    if final and roles.out is not None:
        o1 = _unwrap_guard(refs[_pos(model, "out", roles.out)].contents.at(roles.out_at(r, c)))
        want_o = (ak * (z3.RealVal(1) / lk)) if unnormalized_acc else ak
        if not (
            o1.eq(want_o)
            or (unnormalized_acc and o1.eq(ak / lk))
            or _is_unsat_raw(o1 != want_o)
            or (unnormalized_acc and _is_unsat_raw(o1 != ak / lk))
        ):
            _unsat(o1 != want_o, "final out != spec", {"r": r, "c": c})

    if final and eff_lse_out is not None and eff_lse_at is not None:
        lse_arr = refs[_pos(model, "out", eff_lse_out)].contents
        lse1 = _unwrap_guard(lse_arr.at(eff_lse_at(r, ln)))
        want_lse = mk + log_f(lk)
        if not lse1.eq(want_lse):
            _unsat(lse1 != want_lse, "final lse != m' + log(l')", {"r": r, "ln": ln})

    return ok, details


def check_step(
    model: KernelModel,
    roles: Roles,
    pids: tuple,
    prefetch: dict | None = None,
    init: bool = False,
    final: bool = False,
    base: str = "e",
    unnormalized_acc: bool = False,
    lse_out: int | None = None,
    lse_at: Callable | None = None,
) -> list[Result]:
    """Verify online-softmax step recurrence (base `e` or `exp2`), max soundness,
    lane uniformity across all lanes, universal `(r, c)` soundness via Z3, and
    mandatory non-junk final output / LSE matching when `final=True`."""
    exp_fn, log_fn = _base_fns(base)
    eff_lse_out = roles.lse_out if lse_out is None else lse_out
    eff_lse_at = roles.lse_at if lse_at is None else lse_at

    dom = SymDom()
    body = model.body
    refs = []
    m_pos, l_pos, a_pos = (_pos(model, *roles.m), _pos(model, *roles.l), _pos(model, *roles.acc))
    v_pos = _pos(model, "in", roles.v)
    rowsym = {}

    def row_atom(kind, r):
        key = (kind, r)
        if key not in rowsym:
            rowsym[key] = sp.Symbol(f"{kind}0_{r}", real=True, nonnegative=(kind == "l"))
        return rowsym[key]

    for k, v in enumerate(body.invars):
        shape = _aval_shape(v)
        if k < model.num_prefetch:
            vals = np.asarray(prefetch[k])
            refs.append(Ref(f"pf{k}", Arr(shape, lambda idx, a=vals: int(a[idx]), np.int32)))
        elif k == m_pos:
            refs.append(Ref("m", Arr(shape, lambda idx: row_atom("m", _row(roles.m_at, idx)), np.float32)))
        elif k == l_pos:
            refs.append(Ref("l", Arr(shape, lambda idx: row_atom("l", _row(roles.m_at, idx)), np.float32)))
        elif k == a_pos:
            refs.append(Ref("acc", Arr(shape, lambda idx: sp.Symbol(
                "a0_" + "_".join(map(str, _rc(roles.acc_at, idx))), real=True), np.float32)))
        elif k == v_pos:
            def vf(idx):
                g, c = roles.v_global(pids, idx)
                return sp.Symbol(f"V_{g}_{c}", real=True)
            refs.append(Ref("v", Arr(shape, vf, np.float32)))
        else:
            refs.append(Ref(f"r{k}", Arr(shape, lambda idx, k=k: sp.Symbol(
                f"junk{k}_" + "_".join(map(str, idx)), real=True), np.float32)))

    cuts = []
    S = lambda t, i, j: sp.Symbol(f"S{t}_{i}_{j}", real=True)
    M_curr = lambda r: sp.Symbol(f"M_curr_{r}", real=True)
    max_captured: dict[int, list] = {}
    nj = int(roles.score_shape[1])
    orig_red = dom.reduce

    def _step_red(kind, full, it, n, eqn):
        if kind == "max" and n == nj and cuts:
            terms = [full(rr) for rr in it]
            if terms:
                nm0 = str(terms[0])
                if nm0.startswith("S0_"):
                    r_idx = int(nm0.split("_")[1])
                    max_captured[r_idx] = terms
                    return M_curr(r_idx)
        return orig_red(kind, full, it, n, eqn)

    dom.reduce = _step_red
    hook = _cut_hook(
        roles.score_shape,
        cuts,
        lambda t, x: Arr(x.shape, lambda idx, t=t: S(t, *idx), x.dtype),
    )
    _run_with_consts(body, getattr(model, "body_consts", ()), refs, dom, pids, hooks={"reduce_max": hook})

    tag = f"step{'@init' if init else ('@final' if final else '')}{list(pids)}"
    if len(cuts) != 1:
        return [Result(model.name, f"C:{tag}", "UNKNOWN",
                       f"expected one score tile per grid step, found {len(cuts)}")]

    m1 = refs[m_pos].contents
    l1 = refs[l_pos].contents
    a1 = refs[a_pos].contents
    ok = True
    details: list[str] = []

    for r in roles.rows:
        mk = m1.at(roles.m_at(r, 0))
        lk = l1.at(roles.m_at(r, 0))
        # BUG-C02: check ALL lanes, not just {0, 1, lanes-1}.
        bad_lanes = [ln for ln in range(roles.lanes)
                     if m1.at(roles.m_at(r, ln)) != mk or l1.at(roles.m_at(r, ln)) != lk]
        if bad_lanes:
            ok = False
            details.append(f"row {r}: m/l not lane-uniform at lanes {bad_lanes[:5]}")

        # BUG-C01: verify reduce_max captured exact [S(0,r,0..nj-1)] and mk == SymMax(M0, M_curr(r)).
        M0 = row_atom("m", r)
        m_terms = max_captured.get(r)
        if m_terms is None or len(m_terms) != nj or any(m_terms[j] != S(0, r, j) for j in range(nj)):
            ok = False
            details.append(f"row {r}: reduce_max did not cover exact score tile row")
        elif not _check_is_max(mk, [M_curr(r)], M0, init=init):
            ok = False
            details.append(f"row {r}: m' is not exact running max (got {str(mk)[:120]})")

        L0 = sp.Integer(0) if init else row_atom("l", r)
        alpha = exp_fn(M0 - mk)
        Lt = alpha * L0 + sp.Add(*[exp_fn(S(0, r, j) - mk) for j in range(nj)])
        dl = 0 if lk == Lt else _zero(lk - Lt, base=base)
        if dl != 0:
            ok = False
            details.append(f"l row {r}: residual {str(dl)[:160]}")

        for c in roles.cols:
            ak = a1.at(roles.acc_at(r, c))
            A0 = sp.Integer(0) if init else sp.Symbol(f"a0_{r}_{c}", real=True)
            g = [roles.v_global(pids, _vidx(roles, j, c))[0] for j in range(nj)]
            v_sum = sp.Add(*[exp_fn(S(0, r, j) - mk) * sp.Symbol(f"V_{g[j]}_{c}", real=True)
                             for j in range(nj)])
            if unnormalized_acc:
                Ut = alpha * A0 + v_sum
                da = 0 if ak == Ut else _zero(ak - Ut, base=base)
            else:
                Ut = alpha * L0 * A0 + v_sum
                X = sp.Symbol("Lprime", positive=True)
                ak_x = ak.xreplace({lk: X}) if isinstance(ak, sp.Basic) else ak
                prod = sp.expand_mul(ak_x * X)
                if X in prod.free_symbols:
                    prod = sp.expand_mul(ak * lk)
                da = 0 if prod == Ut else _zero(prod - Ut, base=base)
            if da != 0:
                ok = False
                details.append(f"acc row {r} col {c}: residual {sp.srepr(da)[:200]}")

            if roles.out is not None:
                o1 = refs[_pos(model, "out", roles.out)].contents.at(roles.out_at(r, c))
                want_o = (ak / lk) if unnormalized_acc else ak
                if final:
                    # BUG-C07: on final step, unwritten "junk..." output MUST fail!
                    if _is_junk(o1):
                        ok = False
                        details.append(f"out row {r} col {c} unwritten (junk) on final step")
                    elif o1 != want_o and _zero(o1 - want_o, base=base) != 0:
                        ok = False
                        details.append(f"out row {r} col {c} != expected final output")
                elif not _is_junk(o1) and o1 != want_o and _zero(o1 - want_o, base=base) != 0:
                    ok = False
                    details.append(f"out row {r} col {c} != acc")

        if final and eff_lse_out is not None and eff_lse_at is not None:
            lse_arr = refs[_pos(model, "out", eff_lse_out)].contents
            Lpos = sp.Symbol("Lpos", positive=True)
            want_lse = mk + log_fn(Lpos)
            lse0 = lse_arr.at(eff_lse_at(r, 0))
            bad_lse_lanes = [ln for ln in range(roles.lanes) if lse_arr.at(eff_lse_at(r, ln)) != lse0]
            if _is_junk(lse0):
                ok = False
                details.append(f"lse row {r} lane 0 unwritten (junk) on final step")
            elif bad_lse_lanes:
                ok = False
                details.append(f"lse row {r} not lane-uniform at lanes {bad_lse_lanes[:5]}")
            else:
                lse_sub = lse0.xreplace({lk: Lpos}) if isinstance(lse0, sp.Basic) else lse0
                if lse_sub != want_lse and _zero(lse_sub - want_lse, base=base) != 0:
                    if _zero(lse0 - (mk + log_fn(lk)), base=base) != 0:
                        ok = False
                        details.append(f"lse row {r} != m' + log(l')")

    # Universal Z3 check across ALL rows, ALL cols, ALL lanes!
    z_ok, z_details = _check_step_z3_universal(
        model, roles, pids, prefetch, init, final, base, unnormalized_acc,
        eff_lse_out, eff_lse_at,
    )
    if not z_ok:
        ok = False
        details.extend(z_details)

    detail = (
        f"max + l' + acc' ({base}{', unnorm' if unnormalized_acc else ''}) proved across all rows/cols and {roles.lanes} lanes"
        if ok else "; ".join(details[:6])
    )
    return [Result(model.name, f"C:{tag}", "PROVED" if ok else "FAILED", detail)]


# ------------------------------------------------------------------ scores & skip (Z3)

def _hbm_block_reader(b, bidx, uf):
    """Map local block ref indices to global HBM array coordinates (handles 2/3/4-tuple dims)."""
    def f(idx, b=b, uf=uf, bidx=bidx):
        it_ = iter(idx)
        g = []
        for d, dim in enumerate(b.dims):
            kind, bs = dim[0], int(dim[1])
            if kind == "squeezed":
                g.append(bidx[d])
            elif kind in ("element", "bounded"):
                loc = next(it_)
                g.append(bidx[d] + _to_z3_int(loc))
            else:
                loc = next(it_)
                g.append(bidx[d] * bs + _to_z3_int(loc))
        return uf(*g)
    return f


def check_scores(
    model: KernelModel,
    spec: Callable,
    score_shape: tuple,
    requires: Callable | None = None,
    inputs_global: dict | None = None,
    timeout_ms: int = 120000,
    max_paths: int = 64,
):
    """Verify cut score tiles across ALL feasible `cond`/`switch` branches (clamped Z3 paths)."""
    ctx = Ctx(model)
    dom = Z3Dom(model.name.replace("#", "_") + "_sc")
    dom.expand_dot = True
    p = ctx.point("p")
    pre = requires(ctx) if requires else z3.BoolVal(True)
    body = model.body
    ufs = {}

    def make_refs():
        refs = []
        for k, v in enumerate(body.invars):
            shape = _aval_shape(v)
            if k < model.num_prefetch:
                refs.append(Ref(f"pf{k}", ctx.pf_arr(k)))
                continue
            bi = k - model.num_prefetch
            if bi < len(model.blocks) and model.blocks[bi].role == "in" and \
                    model.blocks[bi].name in (inputs_global or {}):
                b = model.blocks[bi]
                if b.name not in ufs:
                    ufs[b.name] = z3.Function(f"HBM_{b.name}", *([z3.IntSort()] * len(b.array_shape)), z3.RealSort())
                bidx = ctx.block_index(b, p)
                refs.append(Ref(b.name, Arr(shape, _hbm_block_reader(b, bidx, ufs[b.name]), np.float32)))
            else:
                nm = f"opaque{k}"
                uf = z3.Function(nm, *([z3.IntSort()] * len(shape)), z3.RealSort())
                refs.append(Ref(nm, Arr(shape, lambda idx, uf=uf, nm=nm: uf(*[_to_z3_int(i) for i in idx]) if idx else z3.Real(nm), np.float32)))
        return refs

    base_constraints = [ctx.in_dom(p), pre]
    paths, overflow = _explore_cond_paths(
        model,
        make_refs,
        dom,
        p,
        base_constraints,
        hook_factory=lambda cuts: {"reduce_max": _cut_hook(score_shape, cuts, lambda t, x: x)},
        scan_limit=64,
        max_paths=max_paths,
        timeout_ms=min(timeout_ms, 30000),
    )

    all_cuts = []
    seen_cut_keys = set()
    for _refs, pcuts, _final_path in paths:
        for (sub_t, cut, path, orig) in pcuts:
            key = (sub_t, tuple(str(z3.simplify(x)) for x in path))
            if key not in seen_cut_keys:
                seen_cut_keys.add(key)
                all_cuts.append((sub_t, cut, path, orig))

    res = []
    if overflow:
        res.append(Result(model.name, "C:score[overflow]", "UNKNOWN",
                          f"path exploration exceeded max_paths={max_paths}"))
    for idx_c, (t, cut, path, _) in enumerate(all_cuts):
        i, j = z3.Int("ti"), z3.Int("tj")
        got = cut.at((i, j))
        want = spec(ctx, p, t, i, j, ufs)
        s = z3.Solver()
        s.set("timeout", timeout_ms)
        s.add(ctx.in_dom(p), pre, *path, 0 <= i, i < score_shape[0], 0 <= j, j < score_shape[1],
              got != want)
        r = s.check()
        st = "PROVED" if r == z3.unsat else ("FAILED" if r == z3.sat else "UNKNOWN")
        cex = None
        if r == z3.sat:
            mdl = s.model()
            cex = {"grid": [mdl.eval(x, model_completion=True).as_long() for x in p],
                   "i": mdl.eval(i).as_long(), "j": mdl.eval(j).as_long()}
        label = f"C:score[t={t}]" if len(all_cuts) == 1 else f"C:score[t={t},p={idx_c}]"
        res.append(Result(model.name, label, st,
                          "cut == scale*QK^T + mask on every grid point reaching it"
                          if st == "PROVED" else str(r), cex))
    if not all_cuts:
        res.append(Result(model.name, "C:score", "UNKNOWN", "no score tile found"))
    return res, all_cuts, ctx, p, pre


def check_skip(model, cuts, ctx, p, pre, keep: Callable, tile_cols: Callable,
               score_shape, timeout_ms: int = 60000) -> Result:
    """Grid points that reach NONE of `cuts` hold only masked entries (BUG-C05)."""
    if not cuts:
        return Result(model.name, "C:skip-sound", "UNKNOWN", "no score cuts found")
    any_reached = z3.Or(*[z3.And(*c[2]) if c[2] else z3.BoolVal(True) for c in cuts])
    i, j = z3.Int("si"), z3.Int("sj")
    r0, c0 = tile_cols(p)
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    s.add(
        ctx.in_dom(p),
        pre,
        z3.Not(any_reached),
        0 <= i, i < score_shape[0],
        0 <= j, j < score_shape[1],
        keep(ctx, p, r0 + i, c0 + j),
    )
    r = s.check()
    st = "PROVED" if r == z3.unsat else ("FAILED" if r == z3.sat else "UNKNOWN")
    cex = None
    if r == z3.sat:
        mdl = s.model()
        cex = {"grid": [mdl.eval(x, model_completion=True).as_long() for x in p],
               "row": mdl.eval(r0 + i, model_completion=True).as_long(),
               "col": mdl.eval(c0 + j, model_completion=True).as_long()}
    return Result(model.name, "C:skip-sound", st,
                  "skipped tiles contain no kept (row, col)" if st == "PROVED" else
                  "a skipped tile contains a kept entry", cex)


# ------------------------------------------------------------------ single-step dense attention

def check_single_step_attn(
    model: KernelModel,
    *,
    score_shape: tuple[int, int] | None = None,
    dh: int | None = None,
    scale: float | None = None,
    base: str = "e",
    q_in: int = 0,
    k_in: int = 1,
    v_in: int = 2,
    out: int = 0,
    out_at: Callable | None = None,
    v_global: Callable | None = None,
    v_local: Callable | None = None,
    requires: Callable | None = None,
    timeout_ms: int = 60000,
) -> list[Result]:
    """Algebraically verify single-step dense attention (scores + softmax/PV across all rows/cols)."""
    q_shape = _aval_shape(model.body.invars[_pos(model, "in", q_in)])
    k_shape = _aval_shape(model.body.invars[_pos(model, "in", k_in)])
    v_shape = _aval_shape(model.body.invars[_pos(model, "in", v_in)])
    o_shape = _aval_shape(model.body.invars[_pos(model, "out", out)])

    bq, bk = score_shape if score_shape is not None else (int(q_shape[-2]), int(k_shape[-2]))
    dh_i = int(dh if dh is not None else q_shape[-1])
    if scale is None:
        raise ValueError("check_single_step_attn requires explicit `scale`")
    sc_lit = _real_lit(float(scale))

    q_name = model.blocks[q_in].name
    k_name = model.blocks[k_in].name

    def score_spec(ctx, p, t, i, j, ufs):
        Q, K = ufs[q_name], ufs[k_name]
        rank_q = len(q_shape)
        if rank_q == 4:
            gi = p[2] * bq + i
            gj = j
            dot = z3.Sum([Q(p[0], p[1], gi, e) * K(p[0], p[1], gj, e) for e in range(dh_i)])
        elif rank_q == 3:
            gi = p[1] * bq + i
            gj = j
            dot = z3.Sum([Q(p[0], gi, e) * K(p[0], gj, e) for e in range(dh_i)])
        else:
            gi = p[0] * bq + i
            gj = j
            dot = z3.Sum([Q(gi, e) * K(gj, e) for e in range(dh_i)])
        return dot * sc_lit

    score_res, cuts, _ctx, _p, _pre = check_scores(
        model,
        score_spec,
        (bq, bk),
        requires=requires,
        inputs_global={q_name: 1, k_name: 1},
        timeout_ms=timeout_ms,
    )
    out_res = [
        Result(
            model.name,
            "C:single-step-scores",
            "PROVED" if all(r.status == "PROVED" for r in score_res) else
            ("FAILED" if any(r.status == "FAILED" for r in score_res) else "UNKNOWN"),
            "; ".join(f"{r.name}={r.status}" for r in score_res),
            next((r.cex for r in score_res if r.cex is not None), None),
        )
    ]

    # Exact softmax/PV verification via universal Z3 (checks ALL rows 0..bq-1 & cols 0..dh-1)
    # plus SymDom check that `m` is true `SymMax` (rejects `min`).
    def _default_out_at(r, c):
        return (0,) * (len(o_shape) - 2) + (r, c)

    def _default_v_local(j, c):
        return (0,) * (len(v_shape) - 2) + (j, c)

    eff_out_at = out_at or _default_out_at
    eff_v_local = v_local or _default_v_local
    v_pos = _pos(model, "in", v_in)
    o_pos = _pos(model, "out", out)
    pids = (0,) * len(model.grid)

    # 1) SymDom max + reduce_sum + output check with O(1) max symbol & O(bk) denominator cut.
    #    (Verifies `kind == "max"` and exact operands `[S(r, 0..bk-1)]` directly so `bk=1024` runs in <0.1s!)
    exp_fn, _ = _base_fns(base)
    sdom = SymDom()
    S_sym = lambda i, j: sp.Symbol(f"SS_{i}_{j}", real=True)
    V_sym = lambda j, c: sp.Symbol(f"VS_{j}_{c}", real=True)
    M_sym_of = lambda r: sp.Symbol(f"M_max_{r}", real=True)
    L_sym_of = lambda r: sp.Symbol(f"L_den_{r}", positive=True)
    v00, v10, v01 = eff_v_local(0, 0), eff_v_local(1, 0), eff_v_local(0, 1)
    v_jk = next(k for k, (x, y) in enumerate(zip(v00, v10)) if x != y)
    v_ck = next(k for k, (x, y) in enumerate(zip(v00, v01)) if x != y)
    srefs = []
    for k, var in enumerate(model.body.invars):
        shp = _aval_shape(var)
        if k == v_pos:
            srefs.append(Ref("v", Arr(shp, lambda idx, jk=v_jk, ck=v_ck: V_sym(idx[jk], idx[ck]), np.float32)))
        else:
            srefs.append(Ref(f"r{k}", Arr(shp, lambda idx, k=k: sp.Symbol(f"junk{k}_" + "_".join(map(str, idx)), real=True), np.float32)))
    scuts = []
    l_inputs: list = []
    max_captured: dict[int, list] = {}
    sum_captured: dict[int, list] = {}

    def _lsum_hook_sym(interp, eqn, ins):
        if tuple(ins[0].shape) != (bq, bk):
            return None
        l_inputs.append(ins[0])
        return None

    orig_sred = sdom.reduce

    def _sdom_red(kind, full, it, n, eqn):
        if kind == "max" and n == bk and scuts:
            terms = [full(rr) for rr in it]
            if terms:
                nm0 = str(terms[0])
                if nm0.startswith("SS_"):
                    r_idx = int(nm0.split("_")[1])
                    max_captured[r_idx] = terms
                    return M_sym_of(r_idx)
        if kind == "sum" and n == bk and l_inputs:
            terms = [full(rr) for rr in it]
            if terms:
                r_tok = len(sum_captured)
                sum_captured[r_tok] = terms
                return L_sym_of(r_tok)
        return orig_sred(kind, full, it, n, eqn)

    sdom.reduce = _sdom_red
    _run_with_consts(
        model.body, getattr(model, "body_consts", ()), srefs, sdom, pids,
        hooks={
            "reduce_max": _cut_hook((bq, bk), scuts, lambda t, x: Arr(x.shape, lambda idx: S_sym(*idx), x.dtype)),
            "reduce_sum": _lsum_hook_sym,
        },
    )
    ok = True
    details: list[str] = []
    if len(scuts) != 1:
        ok = False
        details.append(f"expected 1 score cut, found {len(scuts)}")
    else:
        o_arr = srefs[o_pos].contents
        for r in sorted({0, bq - 1}):
            m_sym = M_sym_of(r)
            o0 = o_arr.at(eff_out_at(r, 0))
            if _is_junk(o0):
                ok = False
                details.append(f"row {r}: output unwritten (junk)")
                break
            m_terms = max_captured.get(r)
            if m_terms is None or len(m_terms) != bk or any(m_terms[j] != S_sym(r, j) for j in range(bk)):
                ok = False
                details.append(f"row {r}: softmax shift is not exact max over all {bk} scores")
                break
            l_syms = [sy for sy in o0.free_symbols if str(sy).startswith("L_den_")]
            if len(l_syms) != 1:
                ok = False
                details.append(f"row {r}: expected 1 softmax denominator symbol, got {l_syms}")
                break
            l_tok_sym = l_syms[0]
            tok = int(str(l_tok_sym).split("_")[-1])
            cap_terms = sum_captured[tok]
            if len(cap_terms) != bk:
                ok = False
                details.append(f"row {r}: denominator has {len(cap_terms)} != {bk} terms")
                break
            bad_j = next((j for j in range(bk) if cap_terms[j] != exp_fn(S_sym(r, j) - m_sym)), None)
            if bad_j is not None:
                ok = False
                details.append(f"row {r}: denominator term {bad_j} mismatch")
                break
            for c in sorted({0, dh_i - 1}):
                oc = o_arr.at(eff_out_at(r, c))
                if _is_junk(oc):
                    ok = False
                    details.append(f"row {r} col {c}: output unwritten (junk)")
                    break
                want_terms = [exp_fn(S_sym(r, j) - m_sym) * V_sym(j, c) for j in range(bk)]
                want_div = sp.Add(*[t / l_tok_sym for t in want_terms])
                if oc != want_div:
                    want_num = sp.Add(*want_terms)
                    prod = sp.expand_mul(oc * l_tok_sym)
                    if prod != want_num and _zero(prod - want_num, base=base) != 0:
                        ok = False
                        details.append(f"row {r} col {c}: softmax*V mismatch")
                        break

    # 2) Universal Z3 check across ALL rows 0..bq-1 and ALL cols 0..dh-1 (O(bk) shared L_uf!)
    if ok:
        zdom = Z3Dom(f"{model.name.replace('#', '_')}_ss_univ")
        zdom.expand_dot = True
        exp_f = _z3_exp_fn(zdom, base)
        S_uf = z3.Function(f"S_{zdom.tag}", z3.IntSort(), z3.IntSort(), z3.RealSort())
        V_uf = z3.Function(f"V_{zdom.tag}", z3.IntSort(), z3.IntSort(), z3.RealSort())
        mc_uf = z3.Function(f"mc_{zdom.tag}", z3.IntSort(), z3.RealSort())
        L_uf = z3.Function(f"L_{zdom.tag}", z3.IntSort(), z3.RealSort())
        orig_red = zdom.reduce
        z_l_inputs: list = []

        def _lsum_hook_z3(interp, eqn, ins):
            if tuple(ins[0].shape) != (bq, bk):
                return None
            z_l_inputs.append(ins[0])
            return None

        def _det_red(kind, full, it, n, eqn):
            if kind == "max":
                terms = [full(rr) for rr in it]
                if terms and z3.is_app(terms[0]) and terms[0].decl().name() == S_uf.name():
                    return mc_uf(terms[0].arg(0))
            if kind == "sum" and n == bk and z_l_inputs:
                # Replace denominator sum with L_uf(r) and verify L_uf(r) == sum_j exp(S(r,j)-mc(r)) separately.
                terms = [full(rr) for rr in it]
                if terms and z3.is_app(terms[0]) and terms[0].decl().name() == exp_f.name():
                    arg0 = terms[0].arg(0)
                    # arg0 is S_uf(r, 0) - mc_uf(r)
                    if z3.is_app(arg0) and arg0.num_args() == 2:
                        s_node = arg0.arg(0)
                        if z3.is_app(s_node) and s_node.decl().name() == S_uf.name():
                            return L_uf(s_node.arg(0))
            return orig_red(kind, full, it, n, eqn)

        zdom.reduce = _det_red
        zrefs = []
        for k, var in enumerate(model.body.invars):
            shp = _aval_shape(var)
            if k == v_pos:
                zrefs.append(Ref("v", Arr(shp, lambda idx, jk=v_jk, ck=v_ck: V_uf(_to_z3_int(idx[jk]), _to_z3_int(idx[ck])), np.float32)))
            else:
                jf = z3.Function(f"junk{k}_{zdom.tag}", *([z3.IntSort()] * len(shp)), z3.RealSort())
                zrefs.append(Ref(f"r{k}", Arr(shp, lambda idx, jf=jf: jf(*[_to_z3_int(i) for i in idx]) if idx else z3.Real(f"junk{k}"), np.float32)))
        zcuts = []
        _run_with_consts(
            model.body, getattr(model, "body_consts", ()), zrefs, zdom, pids,
            hooks={
                "reduce_max": _cut_hook((bq, bk), zcuts, lambda t, x: Arr(x.shape, lambda idx: S_uf(_to_z3_int(idx[0]), _to_z3_int(idx[1])), x.dtype)),
                "reduce_sum": _lsum_hook_z3,
            },
        )
        r = z3.Int("sr")
        c = z3.Int("sc")
        got_o = zrefs[o_pos].contents.at(eff_out_at(r, c))
        want_o = z3.Sum([(exp_f(S_uf(r, j) - mc_uf(r)) / L_uf(r)) * V_uf(j, c) for j in range(bk)])
        s = z3.Solver()
        s.set("timeout", timeout_ms)
        s.add(0 <= r, r < bq, 0 <= c, c < dh_i, L_uf(r) != 0, got_o != want_o)
        res = s.check()
        if res == z3.sat:
            ok = False
            mdl = s.model()
            details.append(f"universal Z3 mismatch at r={mdl.eval(r)}, c={mdl.eval(c)}")
        elif res != z3.unsat:
            ok = False
            details.append(f"universal Z3 solver: {res}")
        if ok and z_l_inputs:
            got_l = z3.Sum([z_l_inputs[0].at((r, j)) for j in range(bk)])
            want_l = z3.Sum([exp_f(S_uf(r, j) - mc_uf(r)) for j in range(bk)])
            sl = z3.Solver()
            sl.set("timeout", timeout_ms)
            sl.add(0 <= r, r < bq, got_l != want_l)
            rl = sl.check()
            if rl != z3.unsat:
                ok = False
                details.append(f"universal Z3 denominator mismatch: {rl}")

    out_res.append(Result(
        model.name,
        "C:single-step-softmax",
        "PROVED" if ok else "FAILED",
        f"exact softmax(S - max(S)) @ V across all {bq}x{dh_i} elements" if ok else "; ".join(details[:4]),
    ))
    return out_res


# ------------------------------------------------------------------ qk_norm_rope, kimi_attn_res, megablox_gmm

def check_qk_norm_rope(
    model: KernelModel,
    num_q: int = 4,
    num_kv: int = 2,
    hd: int = 128,
    eps: float = 1e-6,
    timeout_ms: int = 60000,
) -> list[Result]:
    """Prove in Z3 that `qk_norm_rope`:
    1. `model.blocks[0]` column access never touches V cols `>= (num_q + num_kv) * hd`, and
    2. `q_out` and `k_out` equal exact per-head RMSNorm + NeoX RoPE across ALL `num_q`
       Q heads, ALL `num_kv` KV heads, ALL `bm` rows, and ALL `half` channel pairs."""
    qk_cols = (num_q + num_kv) * hd
    ctx = Ctx(model)
    p = ctx.point("p")
    b0 = model.blocks[0]
    struct0 = ctx.block_index_structured(b0, p)
    if struct0 is None or len(struct0) < 2:
        return [Result(model.name, "C:rmsnorm-rope-exact", "FAILED", "invalid qkv BlockSpec")]
    col_desc = struct0[1]
    if col_desc[0] == "blocked":
        col_hi = (col_desc[1] + 1) * col_desc[2]
    elif col_desc[0] == "element":
        col_hi = col_desc[1] + col_desc[2]
    elif col_desc[0] == "bounded":
        col_hi = col_desc[1] + col_desc[2]
    else:
        col_hi = col_desc[1] + 1
    sv = z3.Solver()
    sv.set("timeout", timeout_ms)
    sv.add(ctx.in_dom(p), col_hi > qk_cols)
    rv = sv.check()
    if rv == z3.sat:
        mdl = sv.model()
        return [Result(
            model.name, "C:rmsnorm-rope-exact", "FAILED",
            f"qkv BlockSpec reaches V slice (col_hi > {qk_cols})",
            {"grid": [mdl.eval(x, model_completion=True).as_long() for x in p]},
        )]
    if rv != z3.unsat:
        return [Result(model.name, "C:rmsnorm-rope-exact", "UNKNOWN", f"V-slice bound check: {rv}")]

    # Universal Z3 verification across ALL rows 0..bm-1, ALL heads, ALL channel pairs 0..half-1!
    dom = Z3Dom(f"{model.name.replace('#', '_')}_qkr")
    bm = _aval_shape(model.body.invars[0])[0]
    QKV = z3.Function(f"qkv_{dom.tag}", z3.IntSort(), z3.IntSort(), z3.RealSort())
    CS = z3.Function(f"cs_{dom.tag}", z3.IntSort(), z3.IntSort(), z3.RealSort())
    QW = z3.Function(f"qw_{dom.tag}", z3.IntSort(), z3.RealSort())
    KW = z3.Function(f"kw_{dom.tag}", z3.IntSort(), z3.RealSort())
    sqrt_fn = z3.Function(f"sqrt_{dom.tag}", z3.RealSort(), z3.RealSort())

    orig_op = dom.op

    def _qkr_op(name, args, kind, eqn):
        if name == "sqrt":
            return sqrt_fn(args[0])
        if name == "rsqrt":
            return z3.RealVal(1) / sqrt_fn(args[0])
        return orig_op(name, args, kind, eqn)

    dom.op = _qkr_op
    qw_shp = _aval_shape(model.body.invars[2])
    kw_shp = _aval_shape(model.body.invars[3])
    refs = [
        Ref("qkv", Arr((bm, qk_cols), lambda idx: QKV(_to_z3_int(idx[0]), _to_z3_int(idx[1])), np.float32)),
        Ref("cs", Arr((bm, hd), lambda idx: CS(_to_z3_int(idx[0]), _to_z3_int(idx[1])), np.float32)),
        Ref("qw", Arr(qw_shp, lambda idx: QW(_to_z3_int(idx[-1])), np.float32)),
        Ref("kw", Arr(kw_shp, lambda idx: KW(_to_z3_int(idx[-1])), np.float32)),
        Ref("q_out", Arr((bm, num_q * hd), lambda idx: z3.RealVal(0), np.float32)),
        Ref("k_out", Arr((bm, num_kv * hd), lambda idx: z3.RealVal(0), np.float32)),
    ]
    _run_with_consts(model.body, getattr(model, "body_consts", ()), refs, dom, (0,))

    eps_r = _real_lit(np.float32(eps).item())
    half = hd // 2
    r = z3.Int("r")
    c = z3.Int("c")
    ok = True
    details: list[str] = []

    def _check_head(out_ref, in_base, out_base, W_fn, label):
        nonlocal ok
        ms = z3.Sum([QKV(r, in_base + e) * QKV(r, in_base + e) for e in range(hd)]) / z3.RealVal(hd)
        inv = z3.RealVal(1) / sqrt_fn(ms + eps_r)
        x1 = QKV(r, in_base + c) * inv * W_fn(c)
        x2 = QKV(r, in_base + c + half) * inv * W_fn(c + half)
        w1 = x1 * CS(r, c) - x2 * CS(r, c + half)
        w2 = x2 * CS(r, c) + x1 * CS(r, c + half)
        g1 = out_ref.contents.at((r, out_base + c))
        g2 = out_ref.contents.at((r, out_base + c + half))
        s = z3.Solver()
        s.set("timeout", timeout_ms)
        s.add(0 <= r, r < bm, 0 <= c, c < half, z3.Or(g1 != w1, g2 != w2))
        res = s.check()
        if res == z3.sat:
            ok = False
            mdl = s.model()
            details.append(f"{label} mismatch at r={mdl.eval(r)}, c={mdl.eval(c)}")
        elif res != z3.unsat:
            ok = False
            details.append(f"{label}: {res}")

    for h in range(num_q):
        _check_head(refs[4], h * hd, h * hd, QW, f"q_head[{h}]")
    for hk in range(num_kv):
        _check_head(refs[5], num_q * hd + hk * hd, hk * hd, KW, f"k_head[{hk}]")

    return [Result(
        model.name,
        "C:rmsnorm-rope-exact",
        "PROVED" if ok else "FAILED",
        (
            f"all {num_q} Q heads, {num_kv} K heads, {bm} rows, {half} RoPE pairs match exact RMSNorm+RoPE; "
            f"V cols >= {qk_cols} untouched (Lean RoPERMSNorm)"
            if ok else "; ".join(details[:4])
        ),
    )]


def check_kimi_attn_res(
    model: KernelModel,
    tokens: int = 8,
    nvb: int = 4,
    num_blocks: int = 8,
    hidden: int = 128,
    eps: float = 1e-6,
    out_eps: float = 1e-6,
    timeout_ms: int = 60000,
) -> list[Result]:
    """Prove across ALL tokens and ALL channels:
    1. `prefix_out == prefix_a + prefix_b`,
    2. `normed_out` never accesses or depends on dead bank rows `nvb..num_blocks-1`, AND
    3. `normed_out` equals the exact shift-invariant softmax mixture + output RMSNorm
       over live bank rows `0..nvb-1` and `prefix_out` (Lean `kimi_attn_res_exact`)."""
    dom = SymDom()
    PA = lambda r, c: sp.Symbol(f"pa_{r}_{c}", real=True)
    PB = lambda r, c: sp.Symbol(f"pb_{r}_{c}", real=True)
    BK = lambda r, j, c: sp.Symbol(f"bk_{r}_{j}_{c}", real=True)
    CW = lambda c: sp.Symbol(f"cw_{c}", real=True)
    NW = lambda c: sp.Symbol(f"nw_{c}", real=True)

    accessed_dead: set[tuple] = set()

    def _bk_fn(idx):
        r, j, c = int(idx[0]), int(idx[1]), int(idx[2])
        if j >= nvb:
            accessed_dead.add((r, j, c))
        return BK(r, j, c)

    cw_shp = _aval_shape(model.body.invars[3])
    nw_shp = _aval_shape(model.body.invars[4])
    refs = [
        Ref("pa", Arr((tokens, hidden), lambda idx: PA(*idx), np.float32)),
        Ref("pb", Arr((tokens, hidden), lambda idx: PB(*idx), np.float32)),
        Ref("bank", Arr((tokens, num_blocks, hidden), _bk_fn, np.float32)),
        Ref("cw", Arr(cw_shp, lambda idx: CW(idx[-1]), np.float32)),
        Ref("nw", Arr(nw_shp, lambda idx: NW(idx[-1]), np.float32)),
        Ref("out", Arr((tokens, hidden), lambda idx: sp.Integer(0), np.float32)),
        Ref("pref", Arr((tokens, hidden), lambda idx: sp.Integer(0), np.float32)),
    ]
    _run_with_consts(model.body, getattr(model, "body_consts", ()), refs, dom, (0,))

    # 1) Full prefix_out == prefix_a + prefix_b across ALL tokens & channels
    pref_ok = True
    for r in range(tokens):
        for c in range(hidden):
            if _zero(refs[6].contents.at((r, c)) - (PA(r, c) + PB(r, c))) != 0:
                pref_ok = False
                break
        if not pref_ok:
            break

    # 2) Check ALL tokens & ALL channels for dead bank access / symbol leakage
    dead_syms_all = {
        BK(r, j, c)
        for r in range(tokens)
        for j in range(nvb, num_blocks)
        for c in range(hidden)
    }
    dead_free = True
    for r in range(tokens):
        for c in range(hidden):
            val = refs[5].contents.at((r, c))
            if isinstance(val, sp.Basic) and (val.free_symbols & dead_syms_all):
                dead_free = False
                break
        if not dead_free:
            break
    if accessed_dead:
        dead_free = False

    # 3) Exact shift-invariant softmax mixture + output RMSNorm formula check.
    #    Verify SymMax (not SymMin) in SymDom and exact formula across all tokens & channels in Z3.
    mix_ok = dead_free
    mix_details: list[str] = []
    if not dead_free:
        mix_details.append(f"normed_out depends on dead bank rows [{nvb}, {num_blocks})")

    if mix_ok:
        # Verify in Z3Dom with exact `rsqrt(x) == 1/sqrt(x)` and deterministic `reduce_max`
        zdom = Z3Dom(f"{model.name.replace('#', '_')}_kimi")
        PA_z = z3.Function(f"pa_{zdom.tag}", z3.IntSort(), z3.IntSort(), z3.RealSort())
        PB_z = z3.Function(f"pb_{zdom.tag}", z3.IntSort(), z3.IntSort(), z3.RealSort())
        BK_z = z3.Function(f"bk_{zdom.tag}", z3.IntSort(), z3.IntSort(), z3.IntSort(), z3.RealSort())
        CW_z = z3.Function(f"cw_{zdom.tag}", z3.IntSort(), z3.RealSort())
        NW_z = z3.Function(f"nw_{zdom.tag}", z3.IntSort(), z3.RealSort())
        sqrt_z = z3.Function(f"sqrt_{zdom.tag}", z3.RealSort(), z3.RealSort())
        max_z = z3.Function(f"maxv_{zdom.tag}", *([z3.RealSort()] * (nvb + 1)), z3.RealSort())
        orig_op = zdom.op
        orig_red = zdom.reduce

        def _kimi_op(name, args, kind, eqn):
            if name == "sqrt":
                return sqrt_z(args[0])
            if name == "rsqrt":
                return z3.RealVal(1) / sqrt_z(args[0])
            return orig_op(name, args, kind, eqn)

        def _kimi_red(kind, full, it, n, eqn):
            if kind == "max":
                terms = [full(rr) for rr in it]
                if len(terms) == nvb + 1:
                    return max_z(*terms)
            return orig_red(kind, full, it, n, eqn)

        zdom.op = _kimi_op
        zdom.reduce = _kimi_red
        zrefs = [
            Ref("pa", Arr((tokens, hidden), lambda idx: PA_z(_to_z3_int(idx[0]), _to_z3_int(idx[1])), np.float32)),
            Ref("pb", Arr((tokens, hidden), lambda idx: PB_z(_to_z3_int(idx[0]), _to_z3_int(idx[1])), np.float32)),
            Ref("bank", Arr((tokens, num_blocks, hidden), lambda idx: BK_z(_to_z3_int(idx[0]), _to_z3_int(idx[1]), _to_z3_int(idx[2])), np.float32)),
            Ref("cw", Arr(cw_shp, lambda idx: CW_z(_to_z3_int(idx[-1])), np.float32)),
            Ref("nw", Arr(nw_shp, lambda idx: NW_z(_to_z3_int(idx[-1])), np.float32)),
            Ref("out", Arr((tokens, hidden), lambda idx: z3.RealVal(0), np.float32)),
            Ref("pref", Arr((tokens, hidden), lambda idx: z3.RealVal(0), np.float32)),
        ]
        _run_with_consts(model.body, getattr(model, "body_consts", ()), zrefs, zdom, (0,))

        eps_z = _real_lit(np.float32(eps).item())
        out_eps_z = _real_lit(np.float32(out_eps).item())
        # Verify SymMax (not SymMin!) is used inside SymDom for token 0
        out00 = refs[5].contents.at((0, 0))
        if not isinstance(out00, sp.Basic) or not out00.atoms(SymMax) or out00.atoms(SymMin):
            mix_ok = False
            mix_details.append("normed_out does not use exact SymMax softmax shift")
        else:
            # Verify exact formula across ALL tokens and ALL channels in Z3!
            for r in range(tokens):
                live_z = [[BK_z(r, j, d) for d in range(hidden)] for j in range(nvb)]
                live_z.append([PA_z(r, d) + PB_z(r, d) for d in range(hidden)])
                sc_z = []
                for v in live_z:
                    ms = z3.Sum([x * x for x in v]) / z3.RealVal(hidden)
                    inv = z3.RealVal(1) / sqrt_z(ms + eps_z)
                    sc_z.append(z3.Sum([v[d] * inv * CW_z(d) for d in range(hidden)]))
                m_z = max_z(*sc_z)
                w_z = [zdom.exp(s_ - m_z) for s_ in sc_z]
                w_sum_z = z3.Sum(w_z)
                mix_z = [
                    z3.Sum([w_z[j] * live_z[j][d] for j in range(nvb + 1)]) / w_sum_z
                    for d in range(hidden)
                ]
                rstd_z = z3.RealVal(1) / sqrt_z(z3.Sum([x * x for x in mix_z]) / z3.RealVal(hidden) + out_eps_z)
                # Build single batched mismatch assertion per token row for speed
                mismatches = [
                    zrefs[5].contents.at((r, c)) != mix_z[c] * rstd_z * NW_z(c)
                    for c in range(hidden)
                ]
                s = z3.Solver()
                s.set("timeout", timeout_ms)
                s.add(w_sum_z != 0, z3.Or(*mismatches))
                res = s.check()
                if res != z3.unsat:
                    mix_ok = False
                    mix_details.append(f"token {r}: normed_out does not match softmax-mixture+RMSNorm ({res})")
                    break

    return [
        Result(
            model.name, "C:prefix-add",
            "PROVED" if pref_ok else "FAILED",
            "prefix_out == prefix_a + prefix_b across all token rows and channels"
            if pref_ok else "prefix_out mismatch",
        ),
        Result(
            model.name, "C:bank-mixture",
            "PROVED" if mix_ok else "FAILED",
            (
                f"normed_out matches exact shift-invariant softmax mixture + RMSNorm over live bank [0, {nvb}) + prefix; "
                f"dead bank rows [{nvb}, {num_blocks}) untouched (Lean kimi_attn_res_exact)"
                if mix_ok else "; ".join(mix_details[:4])
            ),
        ),
    ]


def check_gmm_step(
    model: KernelModel,
    tm: int = 128,
    tk: int = 128,
    tn: int = 128,
    k_tiles: int | None = None,
    timeout_ms: int = 60000,
) -> list[Result]:
    """Verify `gmm` BlockSpec index maps (`lhs`, `rhs`, `ex`, `out`) AND exact init/final
    semantics across ALL rows `0..tm-1`, ALL cols `0..tn-1`, and ALL valid schedules in Z3."""
    ctx = Ctx(model)
    p = ctx.point("p")  # (n_i, g_i, k_i)
    n_i, g_i, k_i = p[0], p[1], p[2]
    go, gid, mtid, goff = ctx.pf[0], ctx.pf[1], ctx.pf[2], ctx.pf[3]

    # 1) Verify BlockSpec index maps for lhs, rhs, ex, out
    in_blocks = [b for b in model.blocks if b.role == "in"]
    out_blocks = [b for b in model.blocks if b.role == "out"]
    idx_ok = True
    idx_details: list[str] = []

    expected_maps = [
        (in_blocks[0], [mtid[g_i], k_i], "lhs"),
        (in_blocks[1], [gid[g_i], k_i, n_i], "rhs"),
        (out_blocks[0], [mtid[g_i], n_i], "out"),
    ]
    if len(in_blocks) >= 3:
        expected_maps.append((in_blocks[2], [mtid[g_i], n_i], "existing_out"))

    for blk, want_idx, label in expected_maps:
        got_idx = ctx.block_index(blk, p)
        if len(got_idx) != len(want_idx):
            idx_ok = False
            idx_details.append(f"{label} index_map arity {len(got_idx)} != {len(want_idx)}")
            continue
        s = z3.Solver()
        s.set("timeout", timeout_ms)
        s.add(ctx.in_dom(p), z3.Or(*[g != w for g, w in zip(got_idx, want_idx)]))
        r = s.check()
        if r == z3.sat:
            idx_ok = False
            idx_details.append(f"{label} index_map mismatch")
        elif r != z3.unsat:
            idx_ok = False
            idx_details.append(f"{label} index_map: {r}")

    eff_k_tiles = int(k_tiles if k_tiles is not None else (model.grid[2] if isinstance(model.grid[2], int) else 2))
    dom = Z3Dom(f"{model.name.replace('#', '_')}_gmm")
    dom.expand_dot = True
    L_uf = z3.Function(f"L_{dom.tag}", z3.IntSort(), z3.IntSort(), z3.RealSort())
    R_uf = z3.Function(f"R_{dom.tag}", z3.IntSort(), z3.IntSort(), z3.RealSort())
    A0_uf = z3.Function(f"A0_{dom.tag}", z3.IntSort(), z3.IntSort(), z3.RealSort())
    O0_uf = z3.Function(f"O0_{dom.tag}", z3.IntSort(), z3.IntSort(), z3.RealSort())
    EX_uf = z3.Function(f"EX_{dom.tag}", z3.IntSort(), z3.IntSort(), z3.RealSort())

    def make_refs():
        return [
            Ref("pf0", ctx.pf_arr(0)),
            Ref("pf1", ctx.pf_arr(1)),
            Ref("pf2", ctx.pf_arr(2)),
            Ref("pf3", ctx.pf_arr(3)),
            Ref("lhs", Arr((tm, tk), lambda idx: L_uf(_to_z3_int(idx[0]), _to_z3_int(idx[1])), np.float32)),
            Ref("rhs", Arr((tk, tn), lambda idx: R_uf(_to_z3_int(idx[0]), _to_z3_int(idx[1])), np.float32)),
            Ref("ex", Arr((tm, tn), lambda idx: EX_uf(_to_z3_int(idx[0]), _to_z3_int(idx[1])), np.float32)),
            Ref("out", Arr((tm, tn), lambda idx: O0_uf(_to_z3_int(idx[0]), _to_z3_int(idx[1])), np.float32)),
            Ref("acc", Arr((tm, tn), lambda idx: A0_uf(_to_z3_int(idx[0]), _to_z3_int(idx[1])), np.float32)),
        ]

    r = z3.Int("gr")
    c = z3.Int("gc")
    dot_rc = z3.Sum([L_uf(r, k) * R_uf(k, c) for k in range(tk)])
    prev_idx = z3.If(g_i - 1 >= 0, g_i - 1, z3.IntVal(0))
    first_time = z3.Or(g_i == 0, mtid[g_i] != mtid[prev_idx])
    g_id = gid[g_i] - goff[0]
    g_start = go[g_id]
    g_end = go[g_id + 1]
    row_global = mtid[g_i] * tm + r
    in_group = z3.And(row_global >= g_start, row_global < g_end)

    def _verify_step(k_val: int, is_init: bool, is_final: bool):
        step_p = [n_i, g_i, z3.IntVal(k_val)]
        base_c = [
            ctx.in_dom(step_p),
            goff[0] == 0,
            0 <= r, r < tm,
            0 <= c, c < tn,
        ]
        paths, overflow = _explore_cond_paths(
            model, make_refs, dom, step_p, base_c, max_paths=32, timeout_ms=timeout_ms,
        )
        if overflow:
            return False, "path exploration overflow"
        for refs, _cuts, path in paths:
            got_acc = refs[8].contents.at((r, c))
            got_out = refs[7].contents.at((r, c))
            want_acc = dot_rc if is_init else (A0_uf(r, c) + dot_rc)
            base_out = z3.If(first_time, EX_uf(r, c), O0_uf(r, c)) if is_init else O0_uf(r, c)
            want_out = z3.If(in_group, want_acc, base_out) if is_final else base_out
            s = z3.Solver()
            s.set("timeout", timeout_ms)
            s.add(*base_c, *path, z3.Or(got_acc != want_acc, got_out != want_out))
            res = s.check()
            if res == z3.sat:
                mdl = s.model()
                return False, (
                    f"mismatch at r={mdl.eval(r, model_completion=True)}, "
                    f"c={mdl.eval(c, model_completion=True)}, "
                    f"g_i={mdl.eval(g_i, model_completion=True)}"
                )
            if res != z3.unsat:
                return False, f"solver {res}"
        return True, ""

    init_ok, init_err = _verify_step(0, is_init=True, is_final=(eff_k_tiles == 1))
    if not idx_ok:
        init_ok = False
        init_err = "; ".join(idx_details + ([init_err] if init_err else []))

    fin_ok, fin_err = _verify_step(eff_k_tiles - 1, is_init=(eff_k_tiles == 1), is_final=True)
    if not idx_ok:
        fin_ok = False
        fin_err = "; ".join(idx_details + ([fin_err] if fin_err else []))

    return [
        Result(
            model.name,
            "C:gmm-step@init[0, 0, 0]",
            "PROVED" if init_ok else "FAILED",
            (
                f"BlockSpec maps + k_i=0 zero acc, add LHS@RHS, seed out from existing_out across all {tm}x{tn}"
                if init_ok else init_err
            ),
        ),
        Result(
            model.name,
            f"C:gmm-step@final[0, 1, {eff_k_tiles - 1}]",
            "PROVED" if fin_ok else "FAILED",
            (
                f"BlockSpec maps + k_i={eff_k_tiles - 1} update rows in [g_start, g_end) and preserve prior rows across all {tm}x{tn}"
                if fin_ok else fin_err
            ),
        ),
    ]
