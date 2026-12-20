"""Index-level, pipeline, termination, and Cloud TPU Mosaic obligations for one `KernelModel`.

These are fully automatic and run on the production jaxpr and lowered Mosaic MLIR
at production shapes for **TPU v6e** (default) or **TPU v7x**. Each obligation is
the TPU analogue of a TensorLean check:

* in-bounds            every block index / element window / bounded slice any
                       grid step can produce lies inside the HBM array
* prefetch-bounds      scalar-prefetch reads (index maps + body, 0D + vector)
                       stay inside the SMEM array
* dma-bounds           every explicit `dma_start` (src and dst, static + dynamic)
                       stays within ref bounds under path conditions
* parallel-race        blocks written from different `parallel` grid coordinates
                       are disjoint across TensorCores, including element-interval
                       overlaps and cross-core `input_output_aliases` read-write races
* contiguity           an output block's visits form one run of consecutive grid
                       steps (Pallas never reloads an output from HBM; Lean
                       `Pipeline.noncontiguous_accumulator_loses`)
* init-at-start        an accumulator (read before written) is initialised at
                       the first step of each run and never reset mid-run
                       (`no-midrun-reset`, tracked via SSA self-dependency taint)
* write-at-end         a conditionally written output is written at the last
                       step of each run (path-sensitive live writes for `pl.ANY`)
* coverage             every output block is produced (gated by live write pred),
                       unless the output aliases an input (`input_output_aliases`)
* termination          every grid dimension and loop (`scan`/`while`) terminates
                       and DMA / regular semaphores are path- and loop-balanced
* <arch>-mosaic-lower  lowers cleanly to target Mosaic MLIR (`#tpu.core_type<tc>`)
* <arch>-vmem-budget   pipelined + scratch VMEM fits scoped & physical limits
                       and SMEM <= 1 MiB (Lean `fitsV6eScopedMemory` / `fitsV7xMemory`)
* <arch>-no-accumulator on architectures with 0 dedicated accumulators (v6e),
                       verifies Mosaic IR uses no accumulator memory space
* unused-input         a pipelined input whose block is never read (wasted DMA)
"""
from __future__ import annotations

import re
from typing import Any, Callable, NamedTuple

import numpy as np
import z3
from jax._src import core as jc

from .arch import DEFAULT_TARGET, TPUArchSpec, get_arch
from .extract import KernelModel
from .interp import Arr, Interp, Unresolved
from .mosaic import analyze_mosaic, export
from .z3dom import Z3Dom


class Result(NamedTuple):
    kernel: str
    name: str
    status: str  # PROVED | FAILED | UNKNOWN | WARN | N/A
    detail: str
    cex: dict | None = None


# ---------------------------------------------------------------- helpers

def _to_z3_int(x) -> z3.ArithRef:
    if isinstance(x, (int, np.integer)):
        return z3.IntVal(int(x))
    if isinstance(x, bool):
        return z3.IntVal(1 if x else 0)
    return x


def _const_int(x) -> int | None:
    if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
        return int(x)
    if isinstance(x, jc.Literal) and isinstance(x.val, (int, np.integer)) and not isinstance(x.val, bool):
        return int(x.val)
    return None


def _isv(v, pos) -> bool:
    return isinstance(v, jc.Var) and v in pos


def _used_vars(jaxpr) -> set:
    used = set()
    for e in jaxpr.eqns:
        for v in e.invars:
            if isinstance(v, jc.Var):
                used.add(v)
    for v in jaxpr.outvars:
        if isinstance(v, jc.Var):
            used.add(v)
    return used


def _unwrap_jaxpr(j):
    consts = tuple(getattr(j, "consts", ()) or ())
    raw = j.jaxpr if hasattr(j, "jaxpr") else j
    return raw, consts


def _const_arr_from_val(dom: Z3Dom, c) -> Arr | None:
    if isinstance(c, jc.Tracer) or isinstance(c, jc.Var):
        return None
    try:
        arr = np.asarray(c)
    except Exception:
        return None
    dt = arr.dtype
    if dt == np.bool_:
        kind = "bool"
    elif np.issubdtype(dt, np.integer):
        kind = "int"
    elif np.issubdtype(dt, np.floating):
        kind = "float"
    else:
        return None
    if arr.shape == ():
        try:
            v = dom.lit(arr.item(), kind)
        except Unresolved:
            return None
        return Arr((), lambda idx, v=v: v, dt)

    def _at(idx, a=arr, kind=kind, dom=dom):
        return dom.lit(a[tuple(int(i) for i in idx)].item(), kind)

    return Arr(arr.shape, _at, dt)


def _transforms_cover_full(ref_aval, transforms) -> bool:
    """Return True iff `transforms` definitely cover every element of `ref_aval`."""
    from jax._src.state import indexing as stix

    if not hasattr(ref_aval, "inner_aval"):
        return False
    cur_shape = [int(s) for s in ref_aval.inner_aval.shape]
    for t in transforms or ():
        if not isinstance(t, stix.NDIndexer):
            return False
        if len(t.indices) > len(cur_shape):
            return False
        next_shape = []
        for d, ix in enumerate(t.indices):
            size = cur_shape[d]
            if isinstance(ix, stix.Slice):
                st = _const_int(ix.start)
                sz = _const_int(ix.size)
                sr = _const_int(ix.stride)
                if st is None or sz is None or sr is None:
                    return False
                if not (st == 0 and sz == size and sr == 1):
                    return False
                next_shape.append(size)
            else:
                if size != 1:
                    return False
                val = _const_int(ix)
                if val is None or val != 0:
                    return False
                # Integer index squeezes out this dimension.
        next_shape.extend(cur_shape[len(t.indices):])
        cur_shape = next_shape
    return True


def _covers_full(ref_aval, idx_vals, tree) -> bool:
    from jax import tree_util

    transforms = tree_util.tree_unflatten(tree, list(idx_vals))
    return _transforms_cover_full(ref_aval, transforms)


def _dma_items(eqn):
    """Return unflattened `(src_item, dst_item, sem_item, ...)` for `dma_start`/`dma_wait`."""
    from jax import tree_util

    try:
        items = tree_util.tree_unflatten(eqn.params["tree"], list(eqn.invars))
        return items
    except Exception:
        return tuple(eqn.invars)


def _dma_refs(eqn):
    """Return `(src_var, dst_var)` for a Pallas `dma_start` equation."""
    items = _dma_items(eqn)
    src = getattr(items[0], "ref", items[0]) if len(items) >= 1 else None
    dst = getattr(items[1], "ref", items[1]) if len(items) >= 2 else None
    return src, dst


def _dma_sem_item(eqn):
    items = _dma_items(eqn)
    return items[2] if len(items) >= 3 else None


def _ref_and_transforms(item):
    ref = getattr(item, "ref", item)
    transforms = getattr(item, "transforms", ()) or ()
    return ref, transforms


def _eval_idx_sym(ix, env, it, dom):
    val = _const_int(ix)
    if val is not None:
        return z3.IntVal(val)
    if isinstance(ix, jc.Var):
        if ix in env and env[ix] is not None:
            return _to_z3_int(env[ix].scalar())
        raise Unresolved(f"unresolved index var {ix}")
    if isinstance(ix, jc.Literal):
        return _to_z3_int(it.read(env, ix).scalar())
    raise Unresolved(f"unresolved index {ix!r}")


# ---------------------------------------------------------------- effects

class Eff:
    __slots__ = ("reads", "writes_some", "writes_all", "rbw", "resets")

    def __init__(self):
        self.reads = False
        self.writes_some = False
        self.writes_all = False
        self.rbw = False  # a read that may precede any definite write
        self.resets = False  # may perform a non-self-dependent full overwrite

    def seq(self, e: "Eff"):
        if e.reads and not self.writes_all:
            self.rbw = True
        self.reads |= e.reads
        self.writes_some |= e.writes_some
        self.writes_all |= e.writes_all
        self.resets |= e.resets
        return self


def _rbw_first(e: Eff) -> Eff:
    """Collapse a compound effect into one op for sequencing."""
    x = Eff()
    x.reads = e.rbw or (e.reads and not e.writes_all)
    x.writes_some = e.writes_some
    x.writes_all = e.writes_all
    x.resets = e.resets
    if e.reads and not e.rbw and e.writes_all:
        x.reads = False  # reads only after its own definite write
    return x


def _while_arg_lists(eqn):
    cond_nc = int(eqn.params.get("cond_nconsts", 0))
    body_nc = int(eqn.params.get("body_nconsts", 0))
    inv = list(eqn.invars)
    cond_consts = inv[:cond_nc]
    body_consts = inv[cond_nc : cond_nc + body_nc]
    init_carry = inv[cond_nc + body_nc :]
    return cond_consts, body_consts, init_carry


def _scan_arg_lists(eqn):
    p = eqn.params
    if "num_consts" in p:
        nc, ncar = int(p["num_consts"]), int(p["num_carry"])
    else:
        groups = p["ft_in"].elts
        nc, ncar = (len(list(g.vals)) for g in groups[:2])
    inv = list(eqn.invars)
    return inv[:nc], inv[nc : nc + ncar], inv[nc + ncar :]


def effects(jaxpr, tracked_vars=None) -> dict:
    """Per tracked-var position: `Eff` of the whole jaxpr on that ref, in program order."""
    jaxpr, _ = _unwrap_jaxpr(jaxpr)
    vars_to_track = jaxpr.invars if tracked_vars is None else tracked_vars
    pos = {v: i for i, v in enumerate(vars_to_track)}
    used = _used_vars(jaxpr)
    out: dict[int, Eff] = {}
    taint: dict[jc.Var, set[int]] = {}
    pending_dma: dict[Any, list[tuple[int, bool]]] = {}

    def acc(i, e):
        out.setdefault(i, Eff()).seq(e)

    def _sem_key_eff(item):
        ref, transforms = _ref_and_transforms(item)
        rid = pos[ref] if _isv(ref, pos) else id(ref)
        tkey = []
        for t in transforms:
            ixs = getattr(t, "indices", ())
            tkey.append(tuple(str(ix) for ix in ixs))
        return (rid, tuple(tkey))

    for eqn in jaxpr.eqns:
        name = eqn.primitive.name
        if name == "dma_start":
            items = _dma_items(eqn)
            src_item = items[0] if len(items) >= 1 else None
            dst_item = items[1] if len(items) >= 2 else None
            sem_item = items[2] if len(items) >= 3 else None
            src, _ = _ref_and_transforms(src_item) if src_item is not None else (None, ())
            dst, dst_tr = _ref_and_transforms(dst_item) if dst_item is not None else (None, ())
            if _isv(src, pos):
                e = Eff()
                e.reads = True
                acc(pos[src], e)
            if _isv(dst, pos) and sem_item is not None:
                full_dst = _transforms_cover_full(dst.aval, dst_tr)
                is_add = bool(eqn.params.get("add", False))
                same_ref = _isv(src, pos) and pos[src] == pos[dst]
                pending_dma.setdefault(_sem_key_eff(sem_item), []).append(
                    (pos[dst], full_dst, is_add or same_ref)
                )
            elif _isv(dst, pos):
                e = Eff()
                e.writes_some = True
                acc(pos[dst], e)
            continue
        if name == "dma_wait":
            sem_item = _dma_sem_item(eqn)
            if sem_item is not None:
                for di, full_dst, self_dep in pending_dma.pop(_sem_key_eff(sem_item), []):
                    e = Eff()
                    e.writes_some = True
                    e.writes_all = full_dst
                    e.resets = full_dst and not self_dep
                    acc(di, e)
            continue
        if name in ("get", "swap") and _isv(eqn.invars[0], pos):
            i = pos[eqn.invars[0]]
            e = Eff()
            if name == "get":
                e.reads = True
                idx_t = set().union(*(taint.get(v, set()) for v in eqn.invars[1:] if isinstance(v, jc.Var)))
                for ov in eqn.outvars:
                    if not isinstance(ov, jc.DropVar):
                        taint[ov] = idx_t | {i}
            else:
                swap_reads = isinstance(eqn.outvars[0], jc.Var) and eqn.outvars[0] in used
                val_t = set()
                for v in eqn.invars[1:]:
                    if isinstance(v, jc.Var):
                        val_t |= taint.get(v, set())
                full_now = _covers_full(eqn.invars[0].aval, eqn.invars[2:], eqn.params["tree"])
                e.reads = swap_reads
                e.writes_some = True
                e.writes_all = full_now
                e.resets = full_now and (i not in val_t)
                if swap_reads:
                    taint[eqn.outvars[0]] = {i}
            acc(i, e)
            continue
        if name == "cond":
            ops = eqn.invars[1:]
            per = [effects(b) for b in eqn.params["branches"]]
            for k, v in enumerate(ops):
                if not _isv(v, pos):
                    continue
                e = Eff()
                bs = [p.get(k, Eff()) for p in per]
                e.reads = any(b.reads for b in bs)
                e.rbw = any(b.rbw for b in bs)
                e.writes_some = any(b.writes_some for b in bs)
                e.writes_all = all(b.writes_all for b in bs)
                e.resets = any(b.resets for b in bs)
                if e.rbw:
                    e.reads = True
                acc(pos[v], _rbw_first(e))
            t_in = set().union(*(taint.get(v, set()) for v in eqn.invars if isinstance(v, jc.Var)))
            if t_in:
                for ov in eqn.outvars:
                    if not isinstance(ov, jc.DropVar):
                        taint[ov] = set(t_in)
            continue
        if name == "run_scoped":
            sub_j, _ = _unwrap_jaxpr(eqn.params["jaxpr"])
            se = effects(sub_j, tracked_vars=sub_j.constvars)
            for k, v in enumerate(eqn.invars):
                if _isv(v, pos) and k in se:
                    acc(pos[v], _rbw_first(se[k]))
            continue
        if name == "while":
            cond_consts, body_consts, init_carry = _while_arg_lists(eqn)
            cond_j, _ = _unwrap_jaxpr(eqn.params["cond_jaxpr"])
            body_j, _ = _unwrap_jaxpr(eqn.params["body_jaxpr"])
            ce = effects(cond_j, tracked_vars=cond_j.invars)
            for k, v in enumerate(cond_consts + init_carry):
                if _isv(v, pos) and k in ce:
                    acc(pos[v], _rbw_first(ce[k]))
            be = effects(body_j, tracked_vars=body_j.invars)
            for k, v in enumerate(body_consts + init_carry):
                if _isv(v, pos) and k in be:
                    me = Eff()
                    me.reads = be[k].reads
                    me.rbw = be[k].rbw or be[k].reads
                    me.writes_some = be[k].writes_some
                    me.writes_all = False  # 0-trip while cannot guarantee definite write
                    me.resets = be[k].resets
                    acc(pos[v], _rbw_first(me))
            continue
        if name == "scan":
            length = int(eqn.params.get("length", 0))
            if length <= 0:
                continue  # 0-trip scan never executes its body
            sub = eqn.params["jaxpr"]
            se = effects(sub)
            for k, v in enumerate(eqn.invars):
                if _isv(v, pos) and k in se:
                    acc(pos[v], _rbw_first(se[k]))
            t_in = set().union(*(taint.get(v, set()) for v in eqn.invars if isinstance(v, jc.Var)))
            if t_in:
                for ov in eqn.outvars:
                    if not isinstance(ov, jc.DropVar):
                        taint[ov] = set(t_in)
            continue
        if name in ("jit", "pjit", "closed_call"):
            sub = eqn.params.get("jaxpr") or eqn.params.get("call_jaxpr")
            if sub is not None:
                se = effects(sub)
                for k, v in enumerate(eqn.invars):
                    if _isv(v, pos) and k in se:
                        acc(pos[v], _rbw_first(se[k]))
        t_in = set().union(*(taint.get(v, set()) for v in eqn.invars if isinstance(v, jc.Var)))
        if t_in:
            for ov in eqn.outvars:
                if not isinstance(ov, jc.DropVar):
                    taint[ov] = set(t_in)
    return out


# ---------------------------------------------------------------- context

class Ctx:
    """Symbolic grid point(s) and scalar-prefetch arrays for one kernel."""

    def __init__(self, model: KernelModel):
        self.m = model
        self.G = [
            int(g) if isinstance(g, int) else z3.Int(f"dyn_G{d}")
            for d, g in enumerate(model.grid)
        ]
        # BUG-A08: dynamic grid dimensions may be 0 (e.g. empty group_sizes) or > 65536.
        self.dyn_bounds = [
            g >= 0 for g, raw in zip(self.G, model.grid) if not isinstance(raw, int)
        ]
        self.dom = Z3Dom(model.name.replace("#", "_"))
        self.pf = [
            z3.Array(f"pf{k}", z3.IntSort(), z3.IntSort())
            for k in range(model.num_prefetch)
        ]
        self.pf_reads: list[tuple[int, Any, int]] = []  # (k, flat index term, size)
        self.pf_read_conds: list[Any] = []  # matching path condition per entry
        self.pf_dim_reads: list[tuple[int, Any, Any, int, Any]] = []  # (k, start, size, dim, cond)
        self._n = 0

    def point(self, tag):
        return [z3.Int(f"{tag}_g{d}") for d in range(len(self.G))]

    def in_dom(self, p):
        return z3.And(*self.dyn_bounds, *[z3.And(0 <= x, x < g) for x, g in zip(p, self.G)])

    def record_pf_read(self, k: int, flat, size: int, cond=None):
        self.pf_reads.append((k, _to_z3_int(flat), int(size)))
        self.pf_read_conds.append(z3.BoolVal(True) if cond is None else cond)

    def record_pf_dim_read(self, k: int, start, size, dim: int, cond=None):
        self.pf_dim_reads.append(
            (k, _to_z3_int(start), _to_z3_int(size), int(dim), z3.BoolVal(True) if cond is None else cond)
        )

    def pf_arr(self, k, cond=None):
        aval = self.m.prefetch_avals[k]
        shape = tuple(aval.inner_aval.shape) if hasattr(aval, "inner_aval") else tuple(aval.shape)
        size = int(np.prod(shape)) if shape else 1
        A = self.pf[k]

        def f(idx, A=A, shape=shape, size=size, k=k, cond=cond):
            flat = 0
            stride = 1
            for i, s in zip(reversed(idx), reversed(shape)):
                flat = flat + _to_z3_int(i) * stride
                stride *= s
            flat = _to_z3_int(flat)
            self.record_pf_read(k, flat, size, cond)
            return A[flat]

        return Arr(shape, f, np.int32)

    def pf_values(self, k, pred: Callable):
        """`pred(i, value)` for every element of prefetch operand `k`."""
        aval = self.m.prefetch_avals[k]
        shape = tuple(aval.inner_aval.shape) if hasattr(aval, "inner_aval") else tuple(aval.shape)
        size = int(np.prod(shape)) if shape else 1
        return z3.And(*[pred(i, self.pf[k][i]) for i in range(size)])

    def _eval_index_map_items(self, b, p) -> list:
        it = Interp(self.dom)
        args = [Arr((), lambda idx, x=x: x, np.int32) for x in p]
        args += [self.pf_arr(k) for k in range(self.m.num_prefetch)]
        env = {}
        for cv, c in zip(b.index_map.constvars, getattr(b, "index_map_consts", ()) or ()):
            ca = _const_arr_from_val(self.dom, c)
            if ca is not None:
                env[cv] = ca
        outs = it._run_with_env(b.index_map, args, env)
        scalars = [o.scalar() for o in outs]
        out_tree = getattr(b, "index_map_out_tree", None)
        if out_tree is not None:
            from jax import tree_util

            unflat = tree_util.tree_unflatten(out_tree, scalars)
            if isinstance(unflat, (tuple, list)):
                return list(unflat)
            return [unflat]
        return scalars

    def block_index_structured(self, b, p) -> list[tuple] | None:
        """Return one structured descriptor per array dim, preserving `BoundedSlice`/`Element`."""
        items = self._eval_index_map_items(b, p)
        if not b.dims and not items:
            return []
        if len(items) != len(b.dims):
            return None
        out = []
        for dim, item in zip(b.dims, items):
            kind = dim[0]
            bs = int(dim[1])
            if kind == "squeezed":
                out.append(("squeezed", _to_z3_int(item)))
            elif kind == "blocked":
                out.append(("blocked", _to_z3_int(item), bs))
            elif kind == "element":
                if len(dim) >= 4:
                    pad_lo, pad_hi = int(dim[2]), int(dim[3])
                elif len(dim) == 3:
                    pad_lo, pad_hi = 0, int(dim[2])
                else:
                    pad_lo, pad_hi = 0, 0
                out.append(("element", _to_z3_int(item), bs, pad_lo, pad_hi))
            elif kind == "bounded":
                if hasattr(item, "start") and hasattr(item, "size"):
                    st = _to_z3_int(item.start)
                    sz = _to_z3_int(item.size)
                else:
                    st = _to_z3_int(item)
                    sz = z3.IntVal(bs)
                out.append(("bounded", st, sz, bs))
            else:
                return None
        return out

    def block_index(self, b, p):
        struct = self.block_index_structured(b, p)
        if struct is not None:
            return [d[1] for d in struct]
        return [_to_z3_int(getattr(x, "start", x)) for x in self._eval_index_map_items(b, p)]

    def out_key(self, p, outs=None):
        outs = outs if outs is not None else [b for b in self.m.blocks if b.role == "out"]
        key = []
        for b in outs:
            key.extend(self.block_index(b, p))
        return key


def _nblocks(b):
    out = []
    for dim, n in zip(b.dims, b.array_shape):
        kind, bs = dim[0], int(dim[1])
        if kind == "squeezed":
            out.append(n)
        elif kind == "element":
            if len(dim) >= 4:
                pad_lo, pad_hi = int(dim[2]), int(dim[3])
            elif len(dim) == 3:
                pad_lo, pad_hi = 0, int(dim[2])
            else:
                pad_lo, pad_hi = 0, 0
            # Exact number of valid element starts (negative if bs > n + pad_lo + pad_hi).
            out.append(n + pad_lo + pad_hi - bs + 1)
        elif kind == "bounded":
            out.append(n)
        else:
            out.append(-(-n // bs))
    return out


def _blocks_overlap(sa: list[tuple] | None, sb: list[tuple] | None):
    """Return Z3 predicate saying structured block accesses `sa` and `sb` share an element."""
    if sa is None or sb is None:
        return z3.BoolVal(True)
    if len(sa) != len(sb):
        return z3.BoolVal(True)
    if not sa:
        return z3.BoolVal(False)
    conds = []
    for da, db in zip(sa, sb):
        ka, kb = da[0], db[0]
        if ka == "squeezed" and kb == "squeezed":
            conds.append(da[1] == db[1])
        elif ka == "blocked" and kb == "blocked" and da[2] == db[2]:
            conds.append(da[1] == db[1])
        else:
            def _interval(d):
                k = d[0]
                if k == "squeezed":
                    return d[1], z3.IntVal(1)
                if k == "blocked":
                    return d[1] * d[2], z3.IntVal(d[2])
                if k == "element":
                    return d[1], z3.IntVal(d[2])
                if k == "bounded":
                    return d[1], d[2]
                return None

            ia, ib = _interval(da), _interval(db)
            if ia is None or ib is None:
                return z3.BoolVal(True)
            sa0, sza = ia
            sb0, szb = ib
            conds.append(z3.And(sza > 0, szb > 0, sa0 < sb0 + szb, sb0 < sa0 + sza))
    return z3.And(*conds)


def lex_lt(p, q):
    terms = []
    for k in range(len(p)):
        terms.append(z3.And(*([p[j] == q[j] for j in range(k)] + [p[k] < q[k]])))
    return z3.Or(*terms)


def succ(G, p, q):
    """`q` is the step right after `p` in grid (row-major) order."""
    n = len(G)
    terms = []
    for k in range(n):
        same = [p[j] == q[j] for j in range(k)]
        carry = [z3.And(p[j] == G[j] - 1, q[j] == 0) for j in range(k + 1, n)]
        terms.append(z3.And(*(same + [q[k] == p[k] + 1] + carry)))
    return z3.Or(*terms)


def _keys_eq(a, b):
    return z3.And(*[x == y for x, y in zip(a, b)]) if a else z3.BoolVal(True)


# ---------------------------------------------------------------- slice boxes

def _static_slice_box(ref_aval, idx_vals, tree):
    """Return a tuple of (lo, hi) integer bounds per original dim if static, else None."""
    from jax import tree_util
    from jax._src.state import indexing as stix

    try:
        transforms = tree_util.tree_unflatten(tree, list(idx_vals))
        if not hasattr(ref_aval, "inner_aval"):
            return None
        shape = ref_aval.inner_aval.shape
        box = [(0, int(s)) for s in shape]
        active = list(range(len(shape)))
        for t in transforms or ():
            if not isinstance(t, stix.NDIndexer):
                return None
            if len(t.indices) > len(active):
                return None
            new_active = []
            for d, ix in enumerate(t.indices):
                orig_ax = active[d]
                lo, hi = box[orig_ax]
                if isinstance(ix, stix.Slice):
                    st = _const_int(ix.start)
                    sz = _const_int(ix.size)
                    sr = _const_int(ix.stride)
                    if st is None or sz is None or sr != 1:
                        return None
                    if st < 0 or sz < 0 or lo + st + sz > hi:
                        return None
                    box[orig_ax] = (lo + st, lo + st + sz)
                    new_active.append(orig_ax)
                else:
                    st = _const_int(ix)
                    if st is None or st < 0 or lo + st + 1 > hi:
                        return None
                    box[orig_ax] = (lo + st, lo + st + 1)
                    # Integer index squeezes this axis out of `active`.
            new_active.extend(active[len(t.indices):])
            active = new_active
        return tuple(box)
    except Exception:
        return None


def _box_covered(box, written_boxes) -> bool:
    """Return True if static slice `box` is covered by the union of `written_boxes` along one axis."""
    if not box or not written_boxes:
        return False
    for wb in written_boxes:
        if len(wb) == len(box) and all(
            wlo <= blo and bhi <= whi for (blo, bhi), (wlo, whi) in zip(box, wb)
        ):
            return True
    ndim = len(box)
    for ax in range(ndim):
        matching = [
            wb[ax]
            for wb in written_boxes
            if len(wb) == ndim
            and all(
                d == ax or (wb[d][0] <= box[d][0] and box[d][1] <= wb[d][1])
                for d in range(ndim)
            )
        ]
        if not matching:
            continue
        matching.sort()
        cur_lo, cur_hi = matching[0]
        if cur_lo > box[ax][0]:
            continue
        for mlo, mhi in matching[1:]:
            if mlo <= cur_hi:
                cur_hi = max(cur_hi, mhi)
        if cur_hi >= box[ax][1]:
            return True
    return False


# ---------------------------------------------------------------- body predicates

class BodyPreds(NamedTuple):
    reads: dict         # pos -> z3 Bool (any read on that ref)
    writes: dict        # pos -> z3 Bool (definite full waited write)
    inits: dict         # pos -> z3 Bool (full waited non-self-dep write before any prior read on path)
    effects: dict
    resets: dict        # pos -> z3 Bool (full waited overwrite not depending on prior ref contents)
    writes_some: dict   # pos -> z3 Bool (any waited write, partial or full)
    dma_events: list    # list of (src_tref, dst_tref, env_snapshot, path_cond)
    dma_dst_slices: dict  # dst_pos -> list of (transforms, env_snapshot, eff_cond)
    scoped_refs: list   # list of (scoped_pos, aval, alloc_cond)
    out_flush_conds: dict  # ref_pos -> list of z3 Bool conds where ref flows into an out ref


def _cond_merge(d_dst, d_src):
    for k, v in d_src.items():
        if z3.is_false(v):
            continue
        if k not in d_dst:
            d_dst[k] = v
        elif not d_dst[k].eq(v):
            d_dst[k] = z3.Or(d_dst[k], v)


def _pf_transforms_record(ctx: Ctx, pf_idx: int, ref_aval, transforms, env, it, path_cond):
    """Eagerly record symbolic bounds for a list of `NDIndexer` transforms on a prefetch ref."""
    from jax._src.state import indexing as stix

    if not hasattr(ref_aval, "inner_aval"):
        return
    cur_shape = [int(s) for s in ref_aval.inner_aval.shape]
    if not transforms:
        return
    for t in transforms:
        if not isinstance(t, stix.NDIndexer):
            ctx.record_pf_dim_read(pf_idx, z3.IntVal(-1), z3.IntVal(1), 0, path_cond)
            return
        if len(t.indices) > len(cur_shape):
            ctx.record_pf_dim_read(pf_idx, z3.IntVal(-1), z3.IntVal(1), 0, path_cond)
            return
        next_shape = []
        for d, ix in enumerate(t.indices):
            dim = cur_shape[d]
            if isinstance(ix, stix.Slice):
                try:
                    st = _eval_idx_sym(ix.start, env, it, ctx.dom)
                    sz = _eval_idx_sym(ix.size, env, it, ctx.dom)
                    sr = _const_int(ix.stride)
                except (Unresolved, KeyError, TypeError, AttributeError):
                    ctx.record_pf_dim_read(pf_idx, z3.IntVal(-1), z3.IntVal(1), dim, path_cond)
                    return
                if sr is None or sr <= 0:
                    ctx.record_pf_dim_read(pf_idx, z3.IntVal(-1), z3.IntVal(1), dim, path_cond)
                    return
                span = z3.If(sz > 0, (sz - 1) * sr + 1, z3.IntVal(0))
                ctx.record_pf_dim_read(pf_idx, st, span, dim, path_cond)
                sz_c = _const_int(ix.size)
                next_shape.append(sz_c if sz_c is not None else dim)
            else:
                try:
                    val = _eval_idx_sym(ix, env, it, ctx.dom)
                except (Unresolved, KeyError, TypeError, AttributeError):
                    ctx.record_pf_dim_read(pf_idx, z3.IntVal(-1), z3.IntVal(1), dim, path_cond)
                    return
                ctx.record_pf_dim_read(pf_idx, val, z3.IntVal(1), dim, path_cond)
        next_shape.extend(cur_shape[len(t.indices):])
        cur_shape = next_shape


def _pf_get_record(ctx: Ctx, pf_idx: int, ref_aval, idx_vals, tree, env, it, path_cond):
    """Eagerly record symbolic bounds for every `get`/`swap` on a scalar-prefetch ref."""
    from jax import tree_util

    try:
        transforms = tree_util.tree_unflatten(tree, list(idx_vals))
    except Exception:
        ctx.record_pf_dim_read(pf_idx, z3.IntVal(-1), z3.IntVal(1), 0, path_cond)
        return
    _pf_transforms_record(ctx, pf_idx, ref_aval, transforms, env, it, path_cond)


def body_preds(ctx: Ctx, p) -> BodyPreds:
    """Recursively extract path-sensitive read/write/init/reset/DMA predicates over body invars."""
    m = ctx.m
    body = m.body
    it = Interp(ctx.dom, program_ids=p)
    root_env: dict[jc.Var, Any] = {}
    root_pos: dict[jc.Var, int] = {}
    T = z3.BoolVal(True)
    F = z3.BoolVal(False)

    nin = sum(1 for b in m.blocks if b.role == "in")
    nout = sum(1 for b in m.blocks if b.role == "out")
    out_positions = {m.num_prefetch + nin + k for k in range(nout)}

    for k, v in enumerate(body.invars):
        root_pos[v] = k
        if k < m.num_prefetch:
            root_env[v] = ctx.pf_arr(k)
        else:
            root_env[v] = None

    reads: dict[int, Any] = {}
    writes: dict[int, Any] = {}
    writes_some: dict[int, Any] = {}
    inits: dict[int, Any] = {}
    resets: dict[int, Any] = {}
    dma_events: list[tuple] = []
    dma_dst_slices: dict[int, list] = {}
    scoped_refs: list[tuple[int, Any, Any]] = []
    out_flush_conds: dict[int, list] = {}
    used_cache: dict[int, set] = {}
    next_scoped = [m.num_prefetch + len(m.blocks) + len(m.scratch_avals) + 1000]
    next_sem_uid = [1]

    def add(d, i, c):
        if z3.is_false(c):
            return
        if i not in d:
            d[i] = c
        elif not d[i].eq(c):
            d[i] = z3.Or(d[i], c)

    def _sem_key(item, pos_map, env, path_cond):
        ref, transforms = _ref_and_transforms(item)
        rid = pos_map[ref] if _isv(ref, pos_map) else ("obj", id(ref))
        tkey = []
        for t in transforms:
            ixs = getattr(t, "indices", ())
            tk = []
            for ix in ixs:
                c = _const_int(ix)
                if c is not None:
                    tk.append(("int", c))
                elif isinstance(ix, jc.Var):
                    try:
                        val = _eval_idx_sym(ix, env, it, ctx.dom)
                        tk.append(("sym", str(z3.simplify(val))))
                    except Exception:
                        tk.append(("var", id(ix)))
                else:
                    tk.append(("raw", repr(ix)))
            tkey.append(tuple(tk))
        return (rid, tuple(tkey))

    def _record_env_consts(raw_j, consts, env):
        for cv, c in zip(raw_j.constvars, consts):
            if cv in env:
                continue
            ca = _const_arr_from_val(ctx.dom, c)
            if ca is not None:
                env[cv] = ca

    def _bind_pf_arr_cond(env, pos_map, path_cond):
        out = dict(env)
        for v, k in pos_map.items():
            if k < m.num_prefetch:
                out[v] = ctx.pf_arr(k, cond=path_cond)
        return out

    def _env_snapshot(env):
        # Shallow copy of scalar/known entries for later symbolic DMA evaluation
        return dict(env)

    def _propagate_taint(eqn, dep_map):
        t = set()
        for v in eqn.invars:
            if isinstance(v, jc.Var) and v in dep_map:
                t |= dep_map[v]
        for ov in eqn.outvars:
            if not isinstance(ov, jc.DropVar):
                if t:
                    dep_map[ov] = set(t)
                else:
                    dep_map.pop(ov, None)

    def _record_flush(src_taint: set[int], dst_pos: int, path_cond):
        if dst_pos in out_positions:
            for src_i in src_taint:
                if src_i != dst_pos:
                    out_flush_conds.setdefault(src_i, []).append(path_cond)

    def walk(
        j,
        env,
        pos_map,
        path_cond,
        local_reads,
        written_boxes,
        reset_boxes,
        dep_map,
        pending_dmas,
        *,
        initial_consts=(),
        may_skip: bool = False,
    ):
        raw_j, inner_consts = _unwrap_jaxpr(j)
        consts = inner_consts or initial_consts
        if consts:
            _record_env_consts(raw_j, consts, env)
        if id(raw_j) not in used_cache:
            used_cache[id(raw_j)] = _used_vars(raw_j)
        used = used_cache[id(raw_j)]
        cur_env = _bind_pf_arr_cond(env, pos_map, path_cond)

        for eqn in raw_j.eqns:
            name = eqn.primitive.name
            if name == "cond":
                try:
                    idx = _to_z3_int(it.read(cur_env, eqn.invars[0]).scalar())
                except Exception:
                    idx = ctx.dom.fresh("cidx", z3.IntSort())
                nb = len(eqn.params["branches"])
                clamped = z3.If(idx < 0, 0, z3.If(idx > nb - 1, nb - 1, idx))
                ops = eqn.invars[1:]
                br_reads_list = []
                br_pending_list = []
                br_dep_outs = [set() for _ in eqn.outvars]
                for bi, br in enumerate(eqn.params["branches"]):
                    b_raw, b_consts = _unwrap_jaxpr(br)
                    taken = z3.And(path_cond, clamped == bi)
                    b_env = {}
                    b_pos = {}
                    b_dep = {}
                    for bv, ov in zip(b_raw.invars, ops):
                        if isinstance(ov, jc.Var):
                            if ov in pos_map:
                                b_pos[bv] = pos_map[ov]
                            if ov in cur_env:
                                b_env[bv] = cur_env[ov]
                            if ov in dep_map:
                                b_dep[bv] = set(dep_map[ov])
                        elif isinstance(ov, jc.Literal):
                            try:
                                b_env[bv] = it.read(cur_env, ov)
                            except Unresolved:
                                pass
                    b_reads = dict(local_reads)
                    b_wboxes = {k: list(v) for k, v in written_boxes.items()}
                    b_rboxes = {k: list(v) for k, v in reset_boxes.items()}
                    b_pend = {k: list(v) for k, v in pending_dmas.items()}
                    walk(
                        b_raw,
                        b_env,
                        b_pos,
                        taken,
                        b_reads,
                        b_wboxes,
                        b_rboxes,
                        b_dep,
                        b_pend,
                        initial_consts=b_consts,
                        may_skip=may_skip,
                    )
                    br_reads_list.append(b_reads)
                    br_pending_list.append(b_pend)
                    for ok_idx, ov in enumerate(b_raw.outvars):
                        if isinstance(ov, jc.Var) and ov in b_dep:
                            br_dep_outs[ok_idx] |= b_dep[ov]
                # Merge reads across branches
                for br_r in br_reads_list:
                    _cond_merge(local_reads, br_r)
                # Merge newly queued pending DMAs conservatively (preserve existing if not consumed in all)
                all_sem_keys = set(pending_dmas.keys())
                for bp in br_pending_list:
                    all_sem_keys |= set(bp.keys())
                new_pend = {}
                for sk in all_sem_keys:
                    orig_entries = pending_dmas.get(sk, [])
                    orig_ids = {id(e) for e in orig_entries}
                    br_id_sets = [{id(e) for e in bp.get(sk, [])} for bp in br_pending_list]
                    # Wait only considered guaranteed if popped in every branch
                    common = [
                        entry for entry in orig_entries
                        if all(id(entry) in id_set for id_set in br_id_sets)
                    ]
                    extras = []
                    seen_e = {id(e) for e in common}
                    for bp in br_pending_list:
                        for entry in bp.get(sk, []):
                            if id(entry) not in seen_e and id(entry) not in orig_ids:
                                seen_e.add(id(entry))
                                extras.append(entry)
                    if common or extras:
                        new_pend[sk] = common + extras
                pending_dmas.clear()
                pending_dmas.update(new_pend)
                for ov, td in zip(eqn.outvars, br_dep_outs):
                    if not isinstance(ov, jc.DropVar):
                        if td:
                            dep_map[ov] = td
                        else:
                            dep_map.pop(ov, None)
                continue

            if name == "dma_start":
                items = _dma_items(eqn)
                src_item = items[0] if len(items) >= 1 else None
                dst_item = items[1] if len(items) >= 2 else None
                sem_item = items[2] if len(items) >= 3 else None
                src_ref, src_tr = _ref_and_transforms(src_item) if src_item is not None else (None, ())
                dst_ref, dst_tr = _ref_and_transforms(dst_item) if dst_item is not None else (None, ())
                dma_events.append((src_item, dst_item, _env_snapshot(cur_env), path_cond))
                src_i = pos_map[src_ref] if _isv(src_ref, pos_map) else None
                dst_i = pos_map[dst_ref] if _isv(dst_ref, pos_map) else None
                if src_i is not None and 0 <= src_i < m.num_prefetch:
                    _pf_transforms_record(ctx, src_i, src_ref.aval, src_tr, cur_env, it, path_cond)
                elif src_i is not None and cur_env.get(src_ref) is None:
                    add(reads, src_i, path_cond)
                    add(local_reads, src_i, path_cond)
                if dst_i is not None and cur_env.get(dst_ref) is None:
                    is_add = bool(eqn.params.get("add", False))
                    self_dep = is_add or (src_i == dst_i)
                    src_taint = ({src_i} if src_i is not None else set())
                    if sem_item is not None:
                        sk = _sem_key(sem_item, pos_map, cur_env, path_cond)
                        entry = (
                            dst_i,
                            dst_ref.aval,
                            dst_tr,
                            _env_snapshot(cur_env),
                            path_cond,
                            self_dep,
                            src_taint,
                        )
                        pending_dmas.setdefault(sk, []).append(entry)
                    else:
                        # No semaphore: mark partial write only
                        if not may_skip:
                            add(writes_some, dst_i, path_cond)
                continue

            if name == "dma_wait":
                sem_item = _dma_sem_item(eqn)
                if sem_item is not None:
                    sk = _sem_key(sem_item, pos_map, cur_env, path_cond)
                    for entry in pending_dmas.pop(sk, []):
                        dst_i, dst_aval, dst_tr, env_snap, start_cond, self_dep, src_taint = entry
                        eff_cond = z3.And(start_cond, path_cond)
                        add(writes_some, dst_i, eff_cond)
                        dma_dst_slices.setdefault(dst_i, []).append((dst_tr, env_snap, eff_cond))
                        if src_taint:
                            _record_flush(src_taint, dst_i, eff_cond)
                        if not may_skip and _transforms_cover_full(dst_aval, dst_tr):
                            prior_r = local_reads.get(dst_i, F)
                            if not self_dep:
                                add(inits, dst_i, z3.And(eff_cond, z3.Not(prior_r)))
                                add(resets, dst_i, eff_cond)
                            add(writes, dst_i, eff_cond)
                        elif may_skip and not self_dep and _transforms_cover_full(dst_aval, dst_tr):
                            add(resets, dst_i, eff_cond)
                continue

            if name == "run_scoped":
                sub_raw, sub_consts = _unwrap_jaxpr(eqn.params["jaxpr"])
                s_env = {}
                s_pos = {}
                s_dep = {}
                for cv, iv in zip(sub_raw.constvars, eqn.invars):
                    if isinstance(iv, jc.Var):
                        if iv in pos_map:
                            s_pos[cv] = pos_map[iv]
                        if iv in cur_env:
                            s_env[cv] = cur_env[iv]
                        if iv in dep_map:
                            s_dep[cv] = set(dep_map[iv])
                    elif isinstance(iv, jc.Literal):
                        try:
                            s_env[cv] = it.read(cur_env, iv)
                        except Unresolved:
                            pass
                for alloc_v in sub_raw.invars:
                    aval = alloc_v.aval
                    inner = getattr(aval, "inner_aval", aval)
                    dt = getattr(inner, "dtype", None)
                    # Only track numeric VMEM/SMEM buffers (skip semaphores).
                    if dt is not None and (
                        np.issubdtype(np.dtype(dt), np.number) or np.dtype(dt) == np.bool_
                    ):
                        sid = next_scoped[0]
                        next_scoped[0] += 1
                        s_pos[alloc_v] = sid
                        s_env[alloc_v] = None
                        scoped_refs.append((sid, aval, path_cond))
                    else:
                        s_pos[alloc_v] = next_sem_uid[0] * -1
                        next_sem_uid[0] += 1
                walk(
                    sub_raw,
                    s_env,
                    s_pos,
                    path_cond,
                    local_reads,
                    written_boxes,
                    reset_boxes,
                    s_dep,
                    pending_dmas,
                    initial_consts=sub_consts,
                    may_skip=may_skip,
                )
                continue

            if name == "while":
                cond_consts, body_consts, init_carry = _while_arg_lists(eqn)
                cond_raw, c_consts = _unwrap_jaxpr(eqn.params["cond_jaxpr"])
                body_raw, b_consts = _unwrap_jaxpr(eqn.params["body_jaxpr"])
                # Analyze cond_jaxpr with fresh carry values (runs at least once).
                c_env, c_pos, c_dep = {}, {}, {}
                for cv, ov in zip(cond_raw.invars, cond_consts + init_carry):
                    if isinstance(ov, jc.Var):
                        if ov in pos_map:
                            c_pos[cv] = pos_map[ov]
                        if ov in cur_env:
                            c_env[cv] = cur_env[ov]
                        if ov in dep_map:
                            c_dep[cv] = set(dep_map[ov])
                walk(
                    cond_raw,
                    c_env,
                    c_pos,
                    path_cond,
                    dict(local_reads),
                    {k: list(v) for k, v in written_boxes.items()},
                    {k: list(v) for k, v in reset_boxes.items()},
                    c_dep,
                    {k: list(v) for k, v in pending_dmas.items()},
                    initial_consts=c_consts,
                    may_skip=True,
                )
                # Merge reads from cond_jaxpr into local_reads
                ce = effects(cond_raw, tracked_vars=cond_raw.invars)
                for k, ov in enumerate(cond_consts + init_carry):
                    if _isv(ov, pos_map) and k in ce and ce[k].reads:
                        add(reads, pos_map[ov], path_cond)
                        add(local_reads, pos_map[ov], path_cond)
                # Analyze body_jaxpr with body_consts + fresh carry (0-trip possible -> may_skip=True).
                b_env, b_pos, b_dep = {}, {}, {}
                for bv, ov in zip(body_raw.invars, body_consts + init_carry):
                    if isinstance(ov, jc.Var):
                        if ov in pos_map:
                            b_pos[bv] = pos_map[ov]
                        if ov in cur_env and ov not in init_carry:
                            b_env[bv] = cur_env[ov]
                        if ov in dep_map:
                            b_dep[bv] = set(dep_map[ov])
                b_reads = dict(local_reads)
                walk(
                    body_raw,
                    b_env,
                    b_pos,
                    path_cond,
                    b_reads,
                    {k: list(v) for k, v in written_boxes.items()},
                    {k: list(v) for k, v in reset_boxes.items()},
                    b_dep,
                    {k: list(v) for k, v in pending_dmas.items()},
                    initial_consts=b_consts,
                    may_skip=True,
                )
                _cond_merge(local_reads, b_reads)
                continue

            if name == "scan":
                length = int(eqn.params.get("length", 0))
                if length <= 0:
                    continue
                sub_raw, s_consts = _unwrap_jaxpr(eqn.params["jaxpr"])
                s_consts_in, s_carry_in, _ = _scan_arg_lists(eqn)
                s_env, s_pos, s_dep = {}, {}, {}
                for sv, ov in zip(sub_raw.invars, s_consts_in + s_carry_in):
                    if isinstance(ov, jc.Var):
                        if ov in pos_map:
                            s_pos[sv] = pos_map[ov]
                        if ov in cur_env and ov in s_consts_in:
                            s_env[sv] = cur_env[ov]
                        if ov in dep_map:
                            s_dep[sv] = set(dep_map[ov])
                s_reads = dict(local_reads)
                walk(
                    sub_raw,
                    s_env,
                    s_pos,
                    path_cond,
                    s_reads,
                    {k: list(v) for k, v in written_boxes.items()},
                    {k: list(v) for k, v in reset_boxes.items()},
                    s_dep,
                    {k: list(v) for k, v in pending_dmas.items()},
                    initial_consts=s_consts,
                    may_skip=may_skip,
                )
                _cond_merge(local_reads, s_reads)
                continue

            if name in ("jit", "pjit", "closed_call") and any(_isv(v, pos_map) for v in eqn.invars):
                sub_j = eqn.params.get("jaxpr") or eqn.params.get("call_jaxpr")
                if sub_j is not None:
                    sub_raw, s_consts = _unwrap_jaxpr(sub_j)
                    s_env, s_pos, s_dep = {}, {}, {}
                    for sv, ov in zip(sub_raw.invars, eqn.invars):
                        if isinstance(ov, jc.Var):
                            if ov in pos_map:
                                s_pos[sv] = pos_map[ov]
                            if ov in cur_env:
                                s_env[sv] = cur_env[ov]
                            if ov in dep_map:
                                s_dep[sv] = set(dep_map[ov])
                    walk(
                        sub_raw,
                        s_env,
                        s_pos,
                        path_cond,
                        local_reads,
                        written_boxes,
                        reset_boxes,
                        s_dep,
                        pending_dmas,
                        initial_consts=s_consts,
                        may_skip=may_skip,
                    )
                    continue

            if name in ("get", "swap") and _isv(eqn.invars[0], pos_map):
                i = pos_map[eqn.invars[0]]
                idx_vals = eqn.invars[2:] if name == "swap" else eqn.invars[1:]
                # BUG-A06: eagerly record bounds for EVERY prefetch read (0D and vector slices).
                if 0 <= i < m.num_prefetch:
                    _pf_get_record(ctx, i, eqn.invars[0].aval, idx_vals, eqn.params["tree"], cur_env, it, path_cond)
                    if name == "get" and all(getattr(o.aval, "shape", None) == () for o in eqn.outvars):
                        try:
                            ins = [it.read(cur_env, v) for v in eqn.invars]
                            if all(x is not None for x in ins):
                                outs = it.eval_eqn(eqn, ins)
                                for v, o in zip(eqn.outvars, outs):
                                    cur_env[v] = o
                        except (Unresolved, NotImplementedError, KeyError, TypeError, AttributeError):
                            pass
                    _propagate_taint(eqn, dep_map)
                    continue

                if cur_env.get(eqn.invars[0]) is None:
                    box = _static_slice_box(eqn.invars[0].aval, idx_vals, eqn.params["tree"])
                    if name == "get":
                        if not _box_covered(box, written_boxes.get(i, [])):
                            add(reads, i, path_cond)
                            add(local_reads, i, path_cond)
                        idx_t = set().union(*(dep_map.get(v, set()) for v in idx_vals if isinstance(v, jc.Var)))
                        for ov in eqn.outvars:
                            if not isinstance(ov, jc.DropVar):
                                dep_map[ov] = idx_t | {i}
                    else:
                        swap_reads = isinstance(eqn.outvars[0], jc.Var) and eqn.outvars[0] in used
                        if swap_reads and not _box_covered(box, written_boxes.get(i, [])):
                            add(reads, i, path_cond)
                            add(local_reads, i, path_cond)
                        val_t = set()
                        for v in eqn.invars[1:]:
                            if isinstance(v, jc.Var) and v in dep_map:
                                val_t |= dep_map[v]
                        self_dep = i in val_t
                        if val_t:
                            _record_flush(val_t, i, path_cond)
                        if box is not None:
                            written_boxes.setdefault(i, []).append(box)
                            if not self_dep:
                                reset_boxes.setdefault(i, []).append(box)
                        full_now = _covers_full(eqn.invars[0].aval, idx_vals, eqn.params["tree"])
                        full_box = (
                            tuple((0, int(s)) for s in eqn.invars[0].aval.inner_aval.shape)
                            if hasattr(eqn.invars[0].aval, "inner_aval")
                            else None
                        )
                        if not full_now and full_box is not None:
                            full_now = _box_covered(full_box, written_boxes.get(i, []))
                        full_reset = (
                            _covers_full(eqn.invars[0].aval, idx_vals, eqn.params["tree"])
                            and not self_dep
                        )
                        if not full_reset and full_box is not None:
                            full_reset = _box_covered(full_box, reset_boxes.get(i, []))
                        # Partial or full swap counts as writes_some (for HBM/race checks)
                        add(writes_some, i, path_cond)
                        if full_now and not may_skip:
                            prior_r = local_reads.get(i, F)
                            if not swap_reads and not self_dep:
                                add(inits, i, z3.And(path_cond, z3.Not(prior_r)))
                            add(writes, i, path_cond)
                        if full_reset:
                            # BUG-A01: reset tracked regardless of prior_r!
                            add(resets, i, path_cond)
                        if swap_reads:
                            dep_map[eqn.outvars[0]] = {i}
                    continue

            _propagate_taint(eqn, dep_map)
            if all(getattr(o.aval, "shape", None) == () for o in eqn.outvars):
                try:
                    ins = [it.read(cur_env, v) for v in eqn.invars]
                    if any(x is None for x in ins):
                        continue
                    outs = it.eval_eqn(eqn, ins)
                    for v, o in zip(eqn.outvars, outs):
                        cur_env[v] = o
                except (Unresolved, NotImplementedError, KeyError, TypeError, AttributeError):
                    pass

    walk(
        body,
        root_env,
        root_pos,
        T,
        {},
        {},
        {},
        {},
        {},
        initial_consts=getattr(m, "body_consts", ()) or (),
        may_skip=False,
    )
    return BodyPreds(
        reads=reads,
        writes=writes,
        inits=inits,
        effects=effects(body),
        resets=resets,
        writes_some=writes_some,
        dma_events=dma_events,
        dma_dst_slices=dma_dst_slices,
        scoped_refs=scoped_refs,
        out_flush_conds=out_flush_conds,
    )


# ---------------------------------------------------------------- DMA bounds

def _check_dma_bounds(ctx: Ctx, model: KernelModel, bp: BodyPreds, base: list, timeout_ms: int) -> Result | None:
    """Symbolically check static and dynamic slice bounds on every `dma_start` (src and dst)."""
    from jax._src.state import indexing as stix

    if not bp.dma_events:
        return None

    it = Interp(ctx.dom)
    checked = 0
    violations = []
    unknowns = []
    first_cex = None

    def check_item(item, role, env, path_cond):
        nonlocal checked, first_cex
        ref, transforms = _ref_and_transforms(item)
        aval = getattr(ref, "aval", None)
        if aval is None or not hasattr(aval, "inner_aval"):
            return
        cur_shape = [int(s) for s in aval.inner_aval.shape]
        for t in transforms:
            if not isinstance(t, stix.NDIndexer):
                unknowns.append(f"{role}: non-NDIndexer transform {type(t).__name__}")
                return
            if len(t.indices) > len(cur_shape):
                violations.append(f"{role}: rank mismatch ({len(t.indices)} > {len(cur_shape)})")
                return
            next_shape = []
            for d, ix in enumerate(t.indices):
                dim = cur_shape[d]
                if isinstance(ix, stix.Slice):
                    try:
                        st = _eval_idx_sym(ix.start, env, it, ctx.dom)
                        sz = _eval_idx_sym(ix.size, env, it, ctx.dom)
                    except (Unresolved, KeyError, TypeError, AttributeError) as exc:
                        unknowns.append(f"{role} dim {d}: unresolved slice ({exc})")
                        return
                    checked += 1
                    bad = z3.Or(st < 0, sz < 0, st + sz > dim)
                    s = z3.Solver()
                    s.add(*base, path_cond, bad)
                    r = _check(s, timeout_ms)
                    if r == z3.sat:
                        mdl = s.model()
                        sv = mdl.eval(st, model_completion=True).as_long()
                        szv = mdl.eval(sz, model_completion=True).as_long()
                        violations.append(f"{role} dim {d}: [{sv}:{sv + szv}] out of [0:{dim}]")
                        if first_cex is None:
                            first_cex = {"dim": d, "start": sv, "size": szv, "bound": dim}
                    elif r != z3.unsat:
                        unknowns.append(f"{role} dim {d}: solver {r}")
                    sz_c = _const_int(ix.size)
                    next_shape.append(sz_c if sz_c is not None else dim)
                else:
                    try:
                        val = _eval_idx_sym(ix, env, it, ctx.dom)
                    except (Unresolved, KeyError, TypeError, AttributeError) as exc:
                        unknowns.append(f"{role} dim {d}: unresolved index ({exc})")
                        return
                    checked += 1
                    bad = z3.Or(val < 0, val >= dim)
                    s = z3.Solver()
                    s.add(*base, path_cond, bad)
                    r = _check(s, timeout_ms)
                    if r == z3.sat:
                        mdl = s.model()
                        vv = mdl.eval(val, model_completion=True).as_long()
                        violations.append(f"{role} dim {d}: idx={vv} out of [0:{dim})")
                        if first_cex is None:
                            first_cex = {"dim": d, "index": vv, "bound": dim}
                    elif r != z3.unsat:
                        unknowns.append(f"{role} dim {d}: solver {r}")
                    # Integer index squeezes dim out of cur_shape.
            next_shape.extend(cur_shape[len(t.indices):])
            cur_shape = next_shape

    for src_item, dst_item, env_snap, path_cond in bp.dma_events:
        if src_item is not None:
            check_item(src_item, "dma_src", env_snap, path_cond)
        if dst_item is not None:
            check_item(dst_item, "dma_dst", env_snap, path_cond)

    if violations:
        return Result(model.name, "dma-bounds", "FAILED", "; ".join(violations[:3]), first_cex)
    if unknowns:
        return Result(model.name, "dma-bounds", "UNKNOWN", "; ".join(unknowns[:3]))
    if checked > 0:
        return Result(model.name, "dma-bounds", "PROVED", f"{checked} static+dynamic DMA slice bounds verified")
    return None


# ---------------------------------------------------------------- termination

def _check_termination(model: KernelModel) -> Result:
    """Check bounded loops and per-semaphore control-flow-sensitive balance."""
    scans: list[int] = []
    whiles = 0
    errors: list[str] = []
    total_dma_starts = 0

    def _add_bal(dst: dict, key, ds: int, dw: int):
        ps, pw = dst.get(key, (0, 0))
        dst[key] = (ps + ds, pw + dw)

    def _merge_bal(dst: dict, src: dict, mult: int = 1):
        for k, (ds, dw) in src.items():
            _add_bal(dst, k, ds * mult, dw * mult)

    def _net_map(bal: dict) -> dict:
        return {k: s - w for k, (s, w) in bal.items() if s - w != 0}

    def _sem_id(item, alias_map):
        ref, tr = _ref_and_transforms(item)
        base = alias_map.get(ref, ref) if isinstance(ref, jc.Var) else ref
        tkey = tuple(
            tuple(str(ix) for ix in getattr(t, "indices", ()))
            for t in tr
        )
        return (base, tkey)

    def _sem_delta(eqn) -> int | None:
        # `semaphore_signal sem_ref val` / `semaphore_wait sem_ref val`
        for v in reversed(eqn.invars):
            c = _const_int(v)
            if c is not None:
                return c
        return None

    uid = [0]

    def walk(j, alias_map: dict, local_sems: set | None = None) -> dict:
        nonlocal whiles, total_dma_starts
        raw_j, _ = _unwrap_jaxpr(j)
        bal: dict[Any, tuple[int, int]] = {}
        for e in raw_j.eqns:
            nm = e.primitive.name
            if nm == "dma_start":
                total_dma_starts += 1
                sem = _dma_sem_item(e)
                key = _sem_id(sem, alias_map) if sem is not None else ("unknown", id(e))
                _add_bal(bal, key, 1, 0)
            elif nm == "dma_wait":
                sem = _dma_sem_item(e)
                key = _sem_id(sem, alias_map) if sem is not None else ("unknown", id(e))
                _add_bal(bal, key, 0, 1)
            elif nm == "semaphore_signal":
                delta = _sem_delta(e)
                if delta is None:
                    errors.append("dynamic semaphore_signal increment")
                else:
                    ref = e.invars[0]
                    if hasattr(e, "params") and "tree" in e.params:
                        try:
                            items = _dma_items(e)
                            ref = items[0]
                        except Exception:
                            pass
                    _add_bal(bal, _sem_id(ref, alias_map), delta, 0)
            elif nm == "semaphore_wait":
                delta = _sem_delta(e)
                if delta is None:
                    errors.append("dynamic semaphore_wait decrement")
                else:
                    ref = e.invars[0]
                    if hasattr(e, "params") and "tree" in e.params:
                        try:
                            items = _dma_items(e)
                            ref = items[0]
                        except Exception:
                            pass
                    _add_bal(bal, _sem_id(ref, alias_map), 0, delta)
            elif nm == "cond":
                ops = e.invars[1:]
                br_bals = []
                for br in e.params["branches"]:
                    br_raw, _ = _unwrap_jaxpr(br)
                    b_alias = {
                        bv: alias_map.get(ov, ov)
                        for bv, ov in zip(br_raw.invars, ops)
                        if isinstance(ov, jc.Var)
                    }
                    br_bals.append(walk(br_raw, b_alias))
                nets = [_net_map(bb) for bb in br_bals]
                if any(n != nets[0] for n in nets[1:]):
                    errors.append("unbalanced semaphores across cond branches")
                elif br_bals:
                    _merge_bal(bal, br_bals[0], 1)
            elif nm == "scan":
                length = int(e.params.get("length", 0))
                scans.append(length)
                sub_raw, _ = _unwrap_jaxpr(e.params["jaxpr"])
                sc_in, scar_in, _ = _scan_arg_lists(e)
                s_alias = {
                    sv: alias_map.get(ov, ov)
                    for sv, ov in zip(sub_raw.invars, sc_in + scar_in)
                    if isinstance(ov, jc.Var)
                }
                sb = walk(sub_raw, s_alias)
                _merge_bal(bal, sb, length)
            elif nm == "while":
                whiles += 1
                cond_consts, body_consts, init_carry = _while_arg_lists(e)
                cond_raw, _ = _unwrap_jaxpr(e.params["cond_jaxpr"])
                body_raw, _ = _unwrap_jaxpr(e.params["body_jaxpr"])
                c_alias = {
                    cv: alias_map.get(ov, ov)
                    for cv, ov in zip(cond_raw.invars, cond_consts + init_carry)
                    if isinstance(ov, jc.Var)
                }
                b_alias = {
                    bv: alias_map.get(ov, ov)
                    for bv, ov in zip(body_raw.invars, body_consts + init_carry)
                    if isinstance(ov, jc.Var)
                }
                cb = walk(cond_raw, c_alias)
                bb = walk(body_raw, b_alias)
                if _net_map(cb):
                    errors.append("unbalanced semaphores in while cond")
                if _net_map(bb):
                    errors.append("unbalanced semaphores in while body")
            elif nm == "run_scoped":
                sub_raw, _ = _unwrap_jaxpr(e.params["jaxpr"])
                s_alias = {
                    cv: alias_map.get(ov, ov)
                    for cv, ov in zip(sub_raw.constvars, e.invars)
                    if isinstance(ov, jc.Var)
                }
                s_local = set()
                for iv in sub_raw.invars:
                    uid[0] += 1
                    tok = f"scoped_sem_{uid[0]}"
                    s_alias[iv] = tok
                    s_local.add(tok)
                sb = walk(sub_raw, s_alias, local_sems=s_local)
                for k, (st, wt) in list(sb.items()):
                    if isinstance(k[0], str) and k[0] in s_local:
                        if st != wt:
                            errors.append(f"unbalanced run_scoped semaphore: {st} starts vs {wt} waits")
                        sb.pop(k)
                _merge_bal(bal, sb, 1)
            elif nm in ("jit", "pjit", "closed_call"):
                sub_j = e.params.get("jaxpr") or e.params.get("call_jaxpr")
                if sub_j is not None:
                    sub_raw, _ = _unwrap_jaxpr(sub_j)
                    s_alias = {
                        sv: alias_map.get(ov, ov)
                        for sv, ov in zip(sub_raw.invars, e.invars)
                        if isinstance(ov, jc.Var)
                    }
                    _merge_bal(bal, walk(sub_raw, s_alias), 1)
        return bal

    top_bal = walk(model.body, {})
    for k, (st, wt) in top_bal.items():
        if st != wt:
            errors.append(f"unbalanced DMA/semaphore: {st} starts vs {wt} waits")

    if errors:
        return Result(model.name, "termination", "FAILED", "; ".join(errors[:3]))
    if whiles:
        return Result(
            model.name,
            "termination",
            "WARN",
            f"contains data-dependent while loop ({whiles}); semaphores balanced",
        )
    g_desc = [str(g) for g in model.grid]
    s_desc = f", scan_lengths={scans}" if scans else ""
    d_desc = f", dma_pairs={total_dma_starts}" if total_dma_starts else ""
    return Result(
        model.name,
        "termination",
        "PROVED",
        f"bounded grid [{', '.join(g_desc)}]{s_desc}{d_desc}",
    )


# ---------------------------------------------------------------- driver

def _status(r) -> str:
    if r == z3.unsat:
        return "PROVED"
    if r == z3.sat:
        return "FAILED"
    return "UNKNOWN"


def _check(s: z3.Solver, timeout_ms=60000):
    s.set("timeout", timeout_ms)
    return s.check()


def _cex(ctx, model, pts: dict):
    out = {}
    for tag, p in pts.items():
        out[tag] = [model.eval(x, model_completion=True).as_long() for x in p]
    for k, A in enumerate(ctx.pf):
        vals = {}
        for kk, flat, size in ctx.pf_reads:
            if kk != k:
                continue
            try:
                fi = model.eval(flat, model_completion=True).as_long()
            except Exception:
                continue
            vals[fi] = model.eval(A[fi], model_completion=True).as_long()
        if vals:
            out[f"prefetch{k}"] = dict(sorted(vals.items()))
    return out


def _fmt_mib(num_bytes: int) -> str:
    mib = 1024 * 1024
    if num_bytes % mib == 0:
        return f"{num_bytes // mib} MiB"
    return f"{num_bytes / mib:.1f} MiB"


def _grid_vars_in(expr, p) -> set[int]:
    """Return set of grid axis indices `d` whose Z3 variable `p[d]` occurs in `expr`."""
    p_ids = {v.get_id(): d for d, v in enumerate(p)}
    found = set()
    try:
        from z3 import z3util

        for v in z3util.get_vars(expr):
            d = p_ids.get(v.get_id())
            if d is not None:
                found.add(d)
    except Exception:
        pass
    return found


def _scratch_partition(ctx: Ctx, bp: BodyPreds, scr_i: int, p, qv):
    """Infer lifetime partition `(Kp, Kq)` of scratch ref `scr_i` from its flush dependencies."""
    flush_conds = bp.out_flush_conds.get(scr_i, [])
    if not flush_conds:
        # Transitively follow output flush conditions from any downstream accumulator
        flush_conds = [c for conds in bp.out_flush_conds.values() for c in conds]
    if flush_conds and not any(z3.is_true(z3.simplify(c)) for c in flush_conds):
        axes = set()
        for c in flush_conds:
            axes |= _grid_vars_in(c, p)
        if axes:
            cut = min(axes)
            if 0 < cut < len(p):
                return p[:cut], qv[:cut]
    return ctx.out_key(p), ctx.out_key(qv)


def _hbm_dma_coverage(ctx: Ctx, b, out_pos_i: int, bp: BodyPreds, pre, timeout_ms: int) -> Result:
    """Verify an unaliased `pl.ANY` HBM output is covered by waited DMA destination slices."""
    slices = bp.dma_dst_slices.get(out_pos_i, [])
    if not slices:
        return Result(ctx.m.name, f"coverage[{b.name}]", "FAILED",
                      "unaliased HBM output has no waited DMA writes")
    from jax._src.state import indexing as stix

    it = Interp(ctx.dom)
    shape = tuple(int(s) for s in b.array_shape)
    tgt = [z3.Int(f"hcov{d}") for d in range(len(shape))]
    p = ctx.point("cv")
    # Build coverage predicate: exists (p in dom) such that some waited DMA dst covers `tgt`.
    cover_options = []
    for transforms, env_snap, eff_cond in slices:
        if not transforms:
            cover_options.append(eff_cond)
            continue
        cur_conds = [eff_cond]
        cur_axes = list(range(len(shape)))
        ok = True
        for t in transforms:
            if not isinstance(t, stix.NDIndexer) or len(t.indices) > len(cur_axes):
                ok = False
                break
            next_axes = []
            for d, ix in enumerate(t.indices):
                orig = cur_axes[d]
                if isinstance(ix, stix.Slice):
                    try:
                        st = _eval_idx_sym(ix.start, env_snap, it, ctx.dom)
                        sz = _eval_idx_sym(ix.size, env_snap, it, ctx.dom)
                        sr = _const_int(ix.stride)
                    except (Unresolved, KeyError, TypeError, AttributeError):
                        ok = False
                        break
                    if sr is None or sr <= 0:
                        ok = False
                        break
                    off = tgt[orig] - st
                    cur_conds.extend([off >= 0, off < sz * sr])
                    if sr != 1:
                        cur_conds.append(off % sr == 0)
                    next_axes.append(orig)
                else:
                    try:
                        val = _eval_idx_sym(ix, env_snap, it, ctx.dom)
                    except (Unresolved, KeyError, TypeError, AttributeError):
                        ok = False
                        break
                    cur_conds.append(tgt[orig] == val)
            if not ok:
                break
            next_axes.extend(cur_axes[len(t.indices):])
            cur_axes = next_axes
        if ok:
            cover_options.append(z3.And(*cur_conds))
    if not cover_options:
        return Result(ctx.m.name, f"coverage[{b.name}]", "UNKNOWN",
                      "could not resolve symbolic DMA destination slices")
    s = z3.Solver()
    tgt_bounds = [z3.And(0 <= t, t < n) for t, n in zip(tgt, shape)]
    if p:
        s.add(
            *ctx.dyn_bounds,
            pre,
            *tgt_bounds,
            z3.ForAll(p, z3.Implies(ctx.in_dom(p), z3.Not(z3.Or(*cover_options)))),
        )
    else:
        s.add(*ctx.dyn_bounds, pre, *tgt_bounds, z3.Not(z3.Or(*cover_options)))
    r = _check(s, timeout_ms)
    if r == z3.unsat:
        return Result(ctx.m.name, f"coverage[{b.name}]", "PROVED", "DMA destination slices cover HBM output")
    if r == z3.sat:
        mdl = s.model()
        return Result(ctx.m.name, f"coverage[{b.name}]", "FAILED", "HBM output element never written by DMA",
                      {"element": [mdl.eval(t, model_completion=True).as_long() for t in tgt]})
    return Result(ctx.m.name, f"coverage[{b.name}]", "UNKNOWN", str(r))


def check_kernel(
    model: KernelModel,
    requires: Callable | None = None,
    timeout_ms: int = 60000,
    fn_args: tuple[Callable, tuple] | None = None,
    target: str | TPUArchSpec = DEFAULT_TARGET,
    scoped_vmem_bytes: int | None = None,
    k_idx: int | None = None,
) -> list[Result]:
    """Run all Level A Z3, termination, DMA, and target-specific Mosaic obligations."""
    arch = get_arch(target)
    ctx = Ctx(model)
    pre = requires(ctx) if requires else z3.BoolVal(True)
    res: list[Result] = []
    name = model.name
    p = ctx.point("p")
    base = [ctx.in_dom(p), pre]

    # in-bounds (supports Squeezed, Blocked, Element with pad_lo/pad_hi, and BoundedSlice)
    for b in model.blocks:
        struct = ctx.block_index_structured(b, p)
        if struct is None:
            res.append(Result(name, f"in-bounds[{b.name}]", "FAILED",
                              "index_map output arity/kind mismatch with block dims"))
            continue
        if len(struct) != len(b.array_shape):
            res.append(Result(name, f"in-bounds[{b.name}]", "FAILED",
                              f"index_map rank {len(struct)} != array rank {len(b.array_shape)}"))
            continue
        bad_terms = []
        for desc, n in zip(struct, b.array_shape):
            kind = desc[0]
            if kind == "squeezed":
                idx = desc[1]
                bad_terms.append(z3.Or(idx < 0, idx >= n))
            elif kind == "blocked":
                blk, bs = desc[1], desc[2]
                nbl = -(-n // bs)
                bad_terms.append(z3.Or(blk < 0, blk >= nbl))
            elif kind == "element":
                st, bs, pad_lo, pad_hi = desc[1], desc[2], desc[3], desc[4]
                bad_terms.append(z3.Or(st < -pad_lo, st + bs > n + pad_hi))
            elif kind == "bounded":
                st, sz, bs = desc[1], desc[2], desc[3]
                bad_terms.append(z3.Or(st < 0, sz < 0, sz > bs, st + sz > n))
        if not bad_terms:
            res.append(Result(name, f"in-bounds[{b.name}]", "PROVED", "0-d block"))
            continue
        s = z3.Solver()
        s.add(*base, z3.Or(*bad_terms))
        r = _check(s, timeout_ms)
        nbl = _nblocks(b)
        if r == z3.unsat:
            res.append(Result(name, f"in-bounds[{b.name}]", "PROVED", f"blocks {nbl}"))
        elif r == z3.sat:
            mdl = s.model()
            cx = _cex(ctx, mdl, {"grid": p})
            cx["block_index"] = [mdl.eval(d[1], model_completion=True).as_long() for d in struct]
            cx["num_blocks"] = nbl
            if any(d[0] == "bounded" for d in struct):
                cx["block_sizes"] = [
                    mdl.eval(d[2], model_completion=True).as_long() if d[0] == "bounded" else d[2]
                    for d in struct
                ]
            res.append(Result(name, f"in-bounds[{b.name}]", "FAILED",
                              "block index / slice out of range", cx))
        else:
            res.append(Result(name, f"in-bounds[{b.name}]", "UNKNOWN", str(r)))

    # body predicates (also collects body prefetch reads & DMA events)
    bp = body_preds(ctx, p)

    # prefetch reads (index maps + body, 0D and vector slices)
    for k in range(model.num_prefetch):
        bad_pf = []
        n_reads = 0
        for (kk, flat, size), cond in zip(ctx.pf_reads, ctx.pf_read_conds):
            if kk != k:
                continue
            n_reads += 1
            bad_pf.append(z3.And(cond, z3.Or(flat < 0, flat >= size)))
        for kk, st, sz, dim, cond in ctx.pf_dim_reads:
            if kk != k:
                continue
            n_reads += 1
            bad_pf.append(z3.And(cond, z3.Or(st < 0, sz < 0, st + sz > dim)))
        if not bad_pf:
            continue
        s = z3.Solver()
        s.add(*base, z3.Or(*bad_pf))
        r = _check(s, timeout_ms)
        st = _status(r)
        res.append(Result(name, f"prefetch-bounds[{k}]", st, f"{n_reads} reads",
                          _cex(ctx, s.model(), {"grid": p}) if r == z3.sat else None))

    outs = [b for b in model.blocks if b.role == "out"]
    nin = sum(1 for b in model.blocks if b.role == "in")
    out_pos = {b.pos: model.num_prefetch + nin + b.pos for b in outs}
    aliased = {o for (_, o) in model.aliases}

    # parallel race across cores (element-interval overlap + cross-core alias RW + no vacuous [])
    par = [d for d, s_ in enumerate(model.dim_sem) if s_ == "parallel"]
    for b in outs:
        if not par:
            res.append(Result(name, f"parallel-race[{b.name}]", "N/A", "no parallel dims"))
            continue
        i = out_pos[b.pos]
        if b.memory_space in ("any", "hbm"):
            res.append(Result(name, f"parallel-race[{b.name}]", "N/A",
                              f"explicit HBM ref (memory_space={b.memory_space})"))
            continue
        q = ctx.point("q")
        sa = ctx.block_index_structured(b, p)
        sb = ctx.block_index_structured(b, q)
        if sa == [] or sb == []:
            res.append(Result(name, f"parallel-race[{b.name}]", "UNKNOWN", "empty index map"))
            continue
        bp_q = body_preds(ctx, q)
        Wp = bp.writes_some.get(i, z3.BoolVal(False))
        Wq = bp_q.writes_some.get(i, z3.BoolVal(False))
        # Write-write race on `b`
        race_terms = [z3.And(Wp, Wq, _blocks_overlap(sa, sb))]
        # Cross-core read-write race with any aliased input operand
        for in_op, out_op in model.aliases:
            if out_op != b.pos:
                continue
            in_b_idx = in_op - model.num_prefetch
            if 0 <= in_b_idx < len(model.blocks):
                in_b = model.blocks[in_b_idx]
                in_sb = ctx.block_index_structured(in_b, q)
                Rq = bp_q.reads.get(in_op, z3.BoolVal(False))
                if in_sb != []:
                    race_terms.append(z3.And(Wp, Rq, _blocks_overlap(sa, in_sb)))
        s = z3.Solver()
        s.add(
            *base,
            ctx.in_dom(q),
            z3.Or(*[p[d] != q[d] for d in par]),
            z3.Or(*race_terms),
        )
        r = _check(s, timeout_ms)
        st = _status(r)
        res.append(Result(name, f"parallel-race[{b.name}]", st,
                          f"parallel dims {par}",
                          _cex(ctx, s.model(), {"p": p, "q": q}) if r == z3.sat else None))

    # per-output pipeline obligations
    G = ctx.G
    zero = z3.And(*[x == 0 for x in p])
    last = z3.And(*[x == g - 1 for x, g in zip(p, G)])
    for b in outs:
        i = out_pos[b.pos]
        R = bp.reads.get(i)
        W = bp.writes.get(i)
        Ws = bp.writes_some.get(i)
        I = bp.inits.get(i)
        Rp = bp.resets.get(i)
        is_hbm_ref = b.memory_space in ("any", "hbm")
        unconditional_overwrite = (
            R is None and W is not None and z3.is_true(z3.simplify(W))
        )
        if is_hbm_ref:
            res.append(Result(name, f"contiguity[{b.name}]", "N/A",
                              f"explicit HBM ref (memory_space={b.memory_space}): no VMEM output pipeline"))
            live_conds = []
            if Ws is not None:
                live_conds.append(Ws)
            for in_op, out_op in model.aliases:
                if out_op == b.pos and in_op in bp.writes_some:
                    live_conds.append(bp.writes_some[in_op])
            if live_conds:
                s = z3.Solver()
                s.add(*base, z3.Or(*live_conds))
                rw = _check(s, timeout_ms)
                if rw == z3.sat:
                    res.append(Result(name, f"write-at-end[{b.name}]", "PROVED",
                                      f"live explicit HBM DMA write (memory_space={b.memory_space})"))
                elif rw == z3.unsat:
                    res.append(Result(name, f"write-at-end[{b.name}]", "FAILED",
                                      f"explicit HBM ref (memory_space={b.memory_space}) write is unreachable"))
                else:
                    res.append(Result(name, f"write-at-end[{b.name}]", "UNKNOWN", str(rw)))
            else:
                res.append(Result(name, f"write-at-end[{b.name}]", "FAILED",
                                  f"explicit HBM ref (memory_space={b.memory_space}) is never written (waited)"))
            if b.pos in aliased:
                res.append(Result(name, f"coverage[{b.name}]", "N/A",
                                  "aliased to an input: unvisited blocks keep their value"))
            else:
                res.append(_hbm_dma_coverage(ctx, b, i, bp, pre, timeout_ms))
            continue
        if unconditional_overwrite:
            res.append(Result(name, f"contiguity[{b.name}]", "N/A",
                              "unconditional full overwrite: scatter semantics "
                              "(Lean Pipeline.overwrite_is_scatter)"))
        else:
            res.extend(_contiguity(ctx, b, base, p, timeout_ms))
        Kp = ctx.block_index(b, p)
        qv = ctx.point("pred")
        Kq = ctx.block_index(b, qv)
        if R is not None:
            # Accumulator: init at run start, never reset mid-run (including after prior read!)
            first = z3.Or(zero, z3.And(ctx.in_dom(qv), succ(G, qv, p), z3.Not(_keys_eq(Kp, Kq))))
            Ip = I if I is not None else z3.BoolVal(False)
            reset_p = z3.Or(Ip, Rp) if Rp is not None else Ip
            res.append(_sat_obl(ctx, name, f"init-at-start[{b.name}]",
                                [*base, first, z3.Not(Ip)], {"grid": p, "pred": qv}, timeout_ms,
                                "accumulator read without init at run start"))
            res.append(_sat_obl(ctx, name, f"no-midrun-reset[{b.name}]",
                                [*base, reset_p, z3.Not(zero), ctx.in_dom(qv), succ(G, qv, p),
                                 _keys_eq(Kp, Kq)], {"grid": p, "pred": qv}, timeout_ms,
                                "accumulator re-initialised mid-run"))
        elif not unconditional_overwrite:
            nx = ctx.point("next")
            Kn = ctx.block_index(b, nx)
            lastrun = z3.Or(last, z3.And(ctx.in_dom(nx), succ(G, p, nx), z3.Not(_keys_eq(Kp, Kn))))
            Wp = W if W is not None else z3.BoolVal(False)
            res.append(_sat_obl(ctx, name, f"write-at-end[{b.name}]",
                                [*base, lastrun, z3.Not(Wp)], {"grid": p, "next": nx}, timeout_ms,
                                "run ends without writing the output block"))
        if b.pos in aliased:
            res.append(Result(name, f"coverage[{b.name}]", "N/A",
                              "aliased to an input: unvisited blocks keep their value"))
        else:
            res.append(_coverage(ctx, b, i, pre, timeout_ms))

    # scratch accumulators (lifetime inferred from output flush conditions, not brittle p[:-1])
    nscr = len(model.scratch_avals)
    scr0 = model.num_prefetch + len(model.blocks)
    for j in range(nscr):
        i = scr0 + j
        R = bp.reads.get(i)
        if R is None:
            continue
        I = bp.inits.get(i, z3.BoolVal(False))
        Rp = bp.resets.get(i, z3.BoolVal(False))
        if z3.is_true(z3.simplify(I)):
            res.append(Result(name, f"init-at-start[scratch{j}]", "PROVED",
                              "per-step staging buffer: written before read on every grid step"))
            res.append(Result(name, f"no-midrun-reset[scratch{j}]", "N/A",
                              "per-step staging buffer (not a cross-step accumulator)"))
            continue
        qv = ctx.point("pred")
        Kp, Kq = _scratch_partition(ctx, bp, i, p, qv)
        first = z3.Or(zero, z3.And(ctx.in_dom(qv), succ(G, qv, p), z3.Not(_keys_eq(Kp, Kq))))
        reset_p = z3.Or(I, Rp)
        res.append(_sat_obl(ctx, name, f"init-at-start[scratch{j}]",
                            [*base, first, z3.Not(I)], {"grid": p, "pred": qv}, timeout_ms,
                            "scratch read without init at output-run start"))
        res.append(_sat_obl(ctx, name, f"no-midrun-reset[scratch{j}]",
                            [*base, reset_p, z3.Not(zero), ctx.in_dom(qv), succ(G, qv, p),
                             _keys_eq(Kp, Kq)], {"grid": p, "pred": qv}, timeout_ms,
                            "scratch re-initialised mid-run"))

    # BUG-A07: check init-at-start on run_scoped allocated VMEM buffers
    for s_idx, (sid, _aval, alloc_cond) in enumerate(bp.scoped_refs):
        R = bp.reads.get(sid)
        if R is None:
            continue
        I = bp.inits.get(sid, z3.BoolVal(False))
        res.append(_sat_obl(ctx, name, f"init-at-start[scoped{s_idx}]",
                            [*base, alloc_cond, R, z3.Not(I)], {"grid": p}, timeout_ms,
                            "run_scoped VMEM buffer read without prior initialization"))

    # termination & symbolic DMA bounds obligations
    res.append(_check_termination(model))
    dma_res = _check_dma_bounds(ctx, model, bp, base, timeout_ms)
    if dma_res is not None:
        res.append(dma_res)

    # Target TPU Mosaic MLIR lowering + VMEM/SMEM capacity & accumulator verification
    if fn_args is not None:
        fn, args = fn_args
        try:
            lowered = export(fn, *args, target=arch)
            if k_idx is not None:
                eff_idx = int(k_idx)
            else:
                m_idx = re.search(r"#(\d+)$", name)
                eff_idx = int(m_idx.group(1)) if m_idx else 0
            if eff_idx < 0 or eff_idx >= len(lowered):
                res.append(
                    Result(
                        name,
                        f"{arch.key}-mosaic-lower",
                        "FAILED",
                        f"subkernel index {eff_idx} out of range (lowered {len(lowered)} kernel(s))",
                    )
                )
            else:
                k_name, mlir_txt = lowered[eff_idx]
                ms = analyze_mosaic(
                    k_name,
                    mlir_txt,
                    len(model.blocks),
                    len(model.scratch_avals),
                    target=arch,
                    scoped_vmem_bytes=scoped_vmem_bytes,
                )
                ops_str = ", ".join(f"{k}={v}" for k, v in ms.op_counts.items())
                res.append(
                    Result(
                        name,
                        f"{arch.key}-mosaic-lower",
                        "PROVED",
                        f"{arch.device_kind} TC module @{ms.kernel_name} ({ops_str})",
                    )
                )
                st_mem = (
                    "PROVED"
                    if (ms.fits_vmem and ms.fits_scoped_vmem and ms.fits_smem)
                    else "FAILED"
                )
                lean_pred = (
                    arch.lean_scoped_pred
                    if (arch.key == "v6e" or ms.scoped_vmem_bytes != arch.vmem_capacity_bytes)
                    else arch.lean_mem_pred
                )
                res.append(
                    Result(
                        name,
                        f"{arch.key}-vmem-budget",
                        st_mem,
                        f"VMEM {ms.vmem_bytes / 1024:.1f} KiB / {_fmt_mib(ms.scoped_vmem_bytes)} scoped "
                        f"({_fmt_mib(arch.vmem_capacity_bytes)} physical), "
                        f"SMEM {ms.smem_bytes} B / {arch.smem_capacity_bytes // 1024} KiB "
                        f"(Lean PallasLean.{lean_pred})",
                    )
                )
                if arch.num_accumulators == 0:
                    acc_ok = not ms.uses_accumulator
                    res.append(
                        Result(
                            name,
                            f"{arch.key}-no-accumulator",
                            "PROVED" if acc_ok else "FAILED",
                            (
                                f"{arch.device_kind} has 0 dedicated accumulator registers; "
                                "kernel uses no accumulator memory space"
                                if acc_ok
                                else f"{arch.device_kind} has 0 dedicated accumulator registers, "
                                "but Mosaic IR references accumulator space/ops"
                            ),
                        )
                    )
        except Exception as e:
            res.append(Result(name, f"{arch.key}-mosaic-lower", "FAILED", str(e)[:200]))

    # unused pipelined inputs
    for b in model.blocks:
        if b.role != "in":
            continue
        if b.memory_space in ("any", "hbm"):
            continue
        i = model.num_prefetch + b.pos
        if not bp.effects.get(i, Eff()).reads:
            res.append(Result(name, f"unused-input[{b.name}]", "WARN",
                              "block is DMA'd HBM->VMEM every step but never read; "
                              "pass it with memory_space=pl.ANY"))
    return res


def _sat_obl(ctx, kname, oname, constraints, pts, timeout_ms, msg):
    s = z3.Solver()
    s.add(*constraints)
    r = _check(s, timeout_ms)
    if r == z3.unsat:
        return Result(kname, oname, "PROVED", "")
    if r == z3.sat:
        return Result(kname, oname, "FAILED", msg, _cex(ctx, s.model(), pts))
    return Result(kname, oname, "UNKNOWN", str(r))


def _contiguity(ctx, b, base, p, timeout_ms):
    q, r_ = ctx.point("q"), ctx.point("r")
    Kp, Kq, Kr = (ctx.block_index(b, x) for x in (p, q, r_))
    s = z3.Solver()
    s.add(*base, ctx.in_dom(q), ctx.in_dom(r_), lex_lt(p, r_), lex_lt(r_, q),
          _keys_eq(Kp, Kq), z3.Not(_keys_eq(Kp, Kr)))
    r = _check(s, timeout_ms)
    st = _status(r)
    return [Result(ctx.m.name, f"contiguity[{b.name}]", st,
                   "" if r != z3.sat else "block revisited after another block",
                   _cex(ctx, s.model(), {"first": p, "between": r_, "again": q}) if r == z3.sat else None)]


def _coverage(ctx, b, out_pos_i: int, pre, timeout_ms):
    nbl = _nblocks(b)
    tgt = [z3.Int(f"cov{d}") for d in range(len(nbl))]
    p = ctx.point("cv")
    K = ctx.block_index(b, p)
    bp_cv = body_preds(ctx, p)
    Wp = bp_cv.writes.get(out_pos_i, z3.BoolVal(False))
    s = z3.Solver()
    if p:
        s.add(
            *ctx.dyn_bounds,
            pre,
            *[z3.And(0 <= t, t < n) for t, n in zip(tgt, nbl)],
            z3.ForAll(p, z3.Implies(ctx.in_dom(p), z3.Not(z3.And(Wp, _keys_eq(K, tgt))))),
        )
    else:
        s.add(
            *ctx.dyn_bounds,
            pre,
            *[z3.And(0 <= t, t < n) for t, n in zip(tgt, nbl)],
            z3.Not(z3.And(Wp, _keys_eq(K, tgt))),
        )
    r = _check(s, timeout_ms)
    if r == z3.unsat:
        return Result(ctx.m.name, f"coverage[{b.name}]", "PROVED", "")
    if r == z3.sat:
        mdl = s.model()
        return Result(ctx.m.name, f"coverage[{b.name}]", "FAILED", "output block never written",
                      {"block": [mdl.eval(t, model_completion=True).as_long() for t in tgt]})
    return Result(ctx.m.name, f"coverage[{b.name}]", "UNKNOWN", str(r))
