"""Extract the Pallas Cloud TPU kernels a function launches into `KernelModel`s.

Works on any CPU or TPU host: `tpu_context(target)` binds `pltpu.get_tpu_info()`
to the requested TPU architecture (default TPU v6e, or TPU v7x) and
`jax.make_jaxpr` traces `pallas_call`, so grid (including `DynamicGridDim`),
`BlockSpec`s, `PrefetchScalarGridSpec` index maps, and the kernel body all come
directly from the production code path unmodified.
"""
from __future__ import annotations

from typing import Any, NamedTuple

import jax
import numpy as np
from jax._src import core as jc
from jax._src.pallas import core as plcore

from .arch import DEFAULT_TARGET, TPUArchSpec
from .mosaic import tpu_context


class Block(NamedTuple):
    """Metadata and index map for one Pallas `BlockSpec` operand."""

    role: str  # "in" | "out"
    pos: int  # operand position within its role
    name: str
    dims: tuple  # ("squeezed", 1) | ("blocked", bs) | ("element", bs, pad_lo, pad_hi) | ("bounded", bs)
    array_shape: tuple
    dtype: Any
    index_map: jc.Jaxpr  # (grid indices..., prefetch refs...) -> block indices
    memory_space: str = "vmem"
    index_map_out_tree: Any = None
    index_map_consts: tuple = ()


class KernelModel(NamedTuple):
    """Formal intermediate model extracted from one `pallas_call` equation."""

    name: str
    grid: tuple  # int | "dynamic" per grid dim
    dim_sem: tuple  # "parallel" | "arbitrary" per grid dim
    num_prefetch: int
    prefetch_avals: tuple
    blocks: tuple  # inputs then outputs
    aliases: tuple  # (input operand index incl. prefetch, output index)
    scratch_avals: tuple
    body: jc.Jaxpr  # invars: prefetch, inputs, outputs, scratch refs
    eqn: Any
    body_consts: tuple = ()


def _sub_jaxprs(eqn):
    for v in eqn.params.values():
        items = v if isinstance(v, (tuple, list)) else (v,)
        for x in items:
            if isinstance(x, jc.Jaxpr):
                yield x
            elif hasattr(x, "jaxpr") and isinstance(x.jaxpr, jc.Jaxpr):
                yield x.jaxpr


def find_pallas_calls(jaxpr: jc.Jaxpr) -> list:
    """Recursively collect every `pallas_call` equation inside `jaxpr`."""
    if hasattr(jaxpr, "jaxpr"):
        jaxpr = jaxpr.jaxpr
    found = []
    for e in jaxpr.eqns:
        if e.primitive.name == "pallas_call":
            found.append(e)
        else:
            for sub in _sub_jaxprs(e):
                found.extend(find_pallas_calls(sub))
    return found


def _dims(block_shape) -> tuple:
    bounded_cls = getattr(plcore, "BoundedSlice", None)
    out = []
    for d in block_shape:
        if isinstance(d, plcore.Squeezed):
            out.append(("squeezed", 1))
        elif isinstance(d, plcore.Blocked):
            out.append(("blocked", int(d.block_size)))
        elif isinstance(d, plcore.Element):
            pad = getattr(d, "padding", None)
            pad_lo = int(pad[0]) if pad else 0
            pad_hi = int(pad[1]) if pad else 0
            out.append(("element", int(d.block_size), pad_lo, pad_hi))
        elif bounded_cls is not None and isinstance(d, bounded_cls):
            out.append(("bounded", int(d.block_size)))
        else:
            raise NotImplementedError(f"block dim kind {type(d).__name__}")
    return tuple(out)


def _grid_dim(g):
    if isinstance(g, (int, np.integer)):
        return int(g)
    return "dynamic"


def _dim_semantics(cp, rank: int) -> tuple[str, ...]:
    raw_sem = None
    if isinstance(cp, dict):
        mosaic_cp = cp.get("mosaic", cp)
        if isinstance(mosaic_cp, dict):
            raw_sem = mosaic_cp.get("dimension_semantics")
        else:
            raw_sem = getattr(mosaic_cp, "dimension_semantics", None)
    elif cp is not None:
        raw_sem = getattr(cp, "dimension_semantics", None)
    if raw_sem:
        return tuple(str(s).lower().split(".")[-1] for s in raw_sem)
    return ("arbitrary",) * rank  # Mosaic default


def _memory_space(block_aval) -> str:
    raw = getattr(block_aval, "memory_space", None)
    if raw is None:
        return "vmem"
    mem = str(raw).lower().split(".")[-1]
    return "vmem" if mem in ("default", "none", "") else mem


def model_from_eqn(eqn, name: str, arg_names=()) -> KernelModel:
    """Build a `KernelModel` from a single traced `pallas_call` Jaxpr equation."""
    gm = eqn.params["grid_mapping"]
    cp = eqn.params.get("compiler_params")
    grid = tuple(_grid_dim(g) for g in gm.grid)
    dim_sem = _dim_semantics(cp, len(grid))
    nin = gm.num_inputs
    blocks = []
    for k, bm in enumerate(gm.block_mappings):
        role, pos = ("in", k) if k < nin else ("out", k - nin)
        label = arg_names[k] if k < len(arg_names) else f"{role}{pos}"
        mem = _memory_space(bm.block_aval)
        index_map = bm.index_map_jaxpr
        index_map_consts = tuple(getattr(index_map, "consts", ()) or ())
        if hasattr(index_map, "jaxpr"):
            index_map = index_map.jaxpr
        out_tree = getattr(bm, "index_map_out_tree", None)
        blocks.append(
            Block(
                role,
                pos,
                label,
                _dims(bm.block_shape),
                tuple(bm.array_aval.shape),
                bm.array_aval.dtype,
                index_map,
                mem,
                out_tree,
                index_map_consts,
            )
        )
    body = eqn.params["jaxpr"]
    body_consts = tuple(getattr(body, "consts", ()) or ())
    if hasattr(body, "jaxpr"):
        body = body.jaxpr
    npf = gm.num_index_operands
    return KernelModel(
        name=name,
        grid=grid,
        dim_sem=dim_sem,
        num_prefetch=npf,
        prefetch_avals=tuple(v.aval for v in body.invars[:npf]),
        blocks=tuple(blocks),
        aliases=tuple(eqn.params.get("input_output_aliases", ())),
        scratch_avals=tuple(gm.scratch_avals),
        body=body,
        eqn=eqn,
        body_consts=body_consts,
    )


def extract(
    fn,
    *args,
    name: str,
    arg_names=(),
    target: str | TPUArchSpec = DEFAULT_TARGET,
) -> list[KernelModel]:
    """Trace `fn(*args)` under `tpu_context(target)` and extract all `KernelModel`s."""
    with tpu_context(target):
        jaxpr = jax.make_jaxpr(fn)(*args)
    eqns = find_pallas_calls(jaxpr)
    if not eqns:
        raise ValueError(f"{name}: no pallas_call reached")
    return [
        model_from_eqn(e, f"{name}#{i}" if len(eqns) > 1 else name, arg_names)
        for i, e in enumerate(eqns)
    ]
