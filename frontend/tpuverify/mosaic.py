"""Capture and verify the Cloud TPU Mosaic MLIR module of every `pallas_call`.

Mosaic IR (dialects `tpu`/`vector`/`arith`/`math`/`memref`/`scf`/`func`) is
the TPU analogue of PTX for TensorLean: the machine-targeted IR right before
`libtpu`'s Mosaic compiler allocates physical VREGs and emits LLO bundles.

Supports **TPU v6e (Trillium, `ChipVersion.TPU_V6E`)** as the default target
while maintaining full backward compatibility with **TPU v7x (`TPU7x`)** via
`tpu_context(target=...)`, `tpu_v6e_context()`, and `tpu_v7x_context()`.
"""
from __future__ import annotations

import contextlib
import math
import re
from typing import NamedTuple

import jax
from jax._src import tpu_info as _ti
from jax._src.pallas.mosaic import pallas_call_registration as _reg
from jax._src.pallas.mosaic import tpu_info as _mti
from jax.experimental.pallas import tpu as pltpu

from .arch import DEFAULT_TARGET, TPU_V6E, TPU_V7X, TPUArchSpec, get_arch

# TPU v6e (Trillium) hardware limits per TensorCore (matches `PallasLean.v6e`)
V6E_SUBLANES = TPU_V6E.num_sublanes
V6E_LANES = TPU_V6E.num_lanes
V6E_MXU_SIZE = TPU_V6E.mxu_column_size
V6E_NUM_MXUS = TPU_V6E.num_mxus
V6E_NUM_ACCUMULATORS = TPU_V6E.num_accumulators
V6E_VMEM_CAPACITY_BYTES = TPU_V6E.vmem_capacity_bytes            # 128 MiB
V6E_SCOPED_VMEM_DEFAULT_BYTES = TPU_V6E.scoped_vmem_default_bytes  # 64 MiB
V6E_SMEM_CAPACITY_BYTES = TPU_V6E.smem_capacity_bytes            # 1 MiB

# TPU v7x hardware limits per TensorCore (matches `PallasLean.TPUv7xArch`)
V7X_SUBLANES = TPU_V7X.num_sublanes
V7X_LANES = TPU_V7X.num_lanes
V7X_MXU_SIZE = TPU_V7X.mxu_column_size
V7X_NUM_MXUS = TPU_V7X.num_mxus
V7X_NUM_ACCUMULATORS = TPU_V7X.num_accumulators
V7X_VMEM_CAPACITY_BYTES = TPU_V7X.vmem_capacity_bytes            # 64 MiB
V7X_SMEM_CAPACITY_BYTES = TPU_V7X.smem_capacity_bytes            # 1 MiB

_DTYPE_BYTES = {
    "f64": 8,
    "i64": 8,
    "f32": 4,
    "i32": 4,
    "ui32": 4,
    "bf16": 2,
    "f16": 2,
    "i16": 2,
    "ui16": 2,
    "i8": 1,
    "ui8": 1,
    "f8E4M3FN": 1,
    "f8E4M3B11FNUZ": 1,
    "f8E5M2": 1,
    "i4": 1,
    "i1": 1,
}


@contextlib.contextmanager
def tpu_context(target: str | TPUArchSpec = DEFAULT_TARGET, num_cores: int = 1):
    """Patch JAX / Pallas `tpu_info` to the requested Cloud TPU architecture.

    Allows deterministic CPU-hosted tracing and Mosaic MLIR lowering for any
    supported TPU generation (`"v6e"` default, or `"v7x"`).

    Args:
        target: Target architecture name or `TPUArchSpec` (default `"v6e"`).
        num_cores: TensorCore count reported by `tpu_info` (default `1`).

    Yields:
        The JAX `TpuInfo` object bound for the duration of the context.
    """
    arch = get_arch(target)
    chip = _ti.chip_version_from_device_kind(arch.device_kind)
    if chip is None:
        raise ValueError(
            f"JAX tpu_info does not recognize device_kind {arch.device_kind!r}"
        )
    info = _ti.get_tpu_info_for_chip(chip, num_cores)

    patches = [
        (_ti, "get_device_kind", lambda _k=arch.device_kind: _k),
        (_ti, "get_num_device_cores", lambda _n=num_cores: _n),
        (_ti, "is_tpu_device", lambda: True),
        (_ti, "get_tpu_info", lambda _i=info: _i),
        (_mti, "get_device_kind", lambda _k=arch.device_kind: _k),
        (_mti, "get_num_device_cores", lambda _n=num_cores: _n),
        (_mti, "is_tpu_device", lambda: True),
        (_mti, "get_tpu_info", lambda _i=info: _i),
        (pltpu, "get_tpu_info", lambda _i=info: _i),
    ]
    saved = []
    for mod, attr, replacement in patches:
        if hasattr(mod, attr):
            saved.append((mod, attr, getattr(mod, attr)))
            setattr(mod, attr, replacement)
    try:
        yield info
    finally:
        for mod, attr, orig in saved:
            setattr(mod, attr, orig)


def tpu_v6e_context(num_cores: int = 1):
    """Return a context manager binding JAX/Pallas `tpu_info` to TPU v6e."""
    return tpu_context(TPU_V6E, num_cores=num_cores)


def tpu_v7x_context(num_cores: int = 1):
    """Return a context manager binding JAX/Pallas `tpu_info` to TPU v7x."""
    return tpu_context(TPU_V7X, num_cores=num_cores)


@contextlib.contextmanager
def _capture(sink: list):
    orig = _reg._lower_to_custom_call

    def hook(ctx, *in_nodes, mosaic_module, name, **kw):
        sink.append((name, mosaic_module.operation.get_asm(enable_debug_info=False)))
        return orig(ctx, *in_nodes, mosaic_module=mosaic_module, name=name, **kw)

    _reg._lower_to_custom_call = hook
    try:
        yield
    finally:
        _reg._lower_to_custom_call = orig


_EXPORT_CACHE: dict[tuple, list[tuple[str, str]]] = {}


def clear_cache() -> None:
    """Clear the memoized Mosaic MLIR lowering cache."""
    _EXPORT_CACHE.clear()


def export(
    fn,
    *args,
    target: str | TPUArchSpec = DEFAULT_TARGET,
) -> list[tuple[str, str]]:
    """Lower `fn(*args)` to Mosaic MLIR for `target` and return `[(name, mlir_text)]`.

    Results are cached per `(arch.key, id(fn), arg_signature)`. Call
    `clear_cache()` to force fresh lowering.
    """
    arch = get_arch(target)
    arg_sig = tuple(
        (
            getattr(a, "shape", None),
            str(getattr(a, "dtype", None)),
            a if (not hasattr(a, "shape") and isinstance(a, (int, float, bool, str, type(None)))) else None,
        )
        for a in args
    )
    key = (arch.key, id(fn), arg_sig)
    if key in _EXPORT_CACHE:
        return _EXPORT_CACHE[key]
    sink: list[tuple[str, str]] = []
    with tpu_context(arch), _capture(sink):
        jax.jit(lambda *xs: fn(*xs)).trace(*args).lower(lowering_platforms=("tpu",))
    if not sink:
        raise ValueError(f"no pallas_call reached the {arch.device_kind} Mosaic lowering")
    _EXPORT_CACHE[key] = sink
    return sink


class MosaicSummary(NamedTuple):
    """Static memory footprint and instruction profile of a lowered Mosaic module."""

    target: str
    kernel_name: str
    mlir_text: str
    vmem_bytes: int
    smem_bytes: int
    vmem_capacity_bytes: int
    scoped_vmem_bytes: int
    smem_capacity_bytes: int
    fits_vmem: bool
    fits_scoped_vmem: bool
    fits_smem: bool
    uses_accumulator: bool
    op_counts: dict[str, int]
    transform_funcs: int
    f32_to_bf16_truncs: int

    @property
    def fits_v7x_vmem(self) -> bool:
        """Backward-compatible check against TPU v7x physical VMEM (64 MiB)."""
        return self.vmem_bytes <= V7X_VMEM_CAPACITY_BYTES

    @property
    def fits_v7x_smem(self) -> bool:
        """Backward-compatible check against TPU v7x SMEM (1 MiB)."""
        return self.smem_bytes <= V7X_SMEM_CAPACITY_BYTES

    @property
    def fits_v6e_vmem(self) -> bool:
        """Check against TPU v6e physical VMEM (128 MiB)."""
        return self.vmem_bytes <= V6E_VMEM_CAPACITY_BYTES

    @property
    def fits_v6e_smem(self) -> bool:
        """Check against TPU v6e SMEM (1 MiB)."""
        return self.smem_bytes <= V6E_SMEM_CAPACITY_BYTES


# Backward-compatible alias for legacy v7x callers
MosaicV7xSummary = MosaicSummary

_ARG_MEMREF_RE = re.compile(
    r"memref<([^>]+),\s*#tpu\.memory_space<([a-zA-Z0-9_]+)>>"
)
_ALLOCA_MEMREF_RE = re.compile(
    r"memref\.alloca\([^)]*\)\s*:\s*memref<([^>]+),\s*#tpu\.memory_space<(vmem|vmem_shared|smem)>>"
)
_ACCUMULATOR_RE = re.compile(
    r"#tpu\.memory_space<accumulator\b|\btpu\.matmul_acc\b"
)

_OPS_OF_INTEREST = (
    "tpu.matmul",
    "vector.contract",
    "math.exp",
    "math.exp2",
    "math.rsqrt",
    "arith.extf",
    "arith.truncf",
    "vector.load",
    "vector.store",
    "tpu.vector_store",
    "tpu.enqueue_dma",
    "tpu.wait_dma",
    "scf.for",
    "scf.if",
)
_OP_PATTERNS = {
    op: re.compile(rf"(?<![\w.]){re.escape(op)}(?![\w.])")
    for op in _OPS_OF_INTEREST
}


def _memref_bytes(spec_str: str) -> int:
    parts = spec_str.strip().split("x")
    dt = parts[-1]
    dims = [int(d) for d in parts[:-1] if d.isdigit()]
    elems = math.prod(dims) if dims else 1
    return elems * _DTYPE_BYTES.get(dt, 4)


def _window_param_entries(header: str) -> list[str] | None:
    m = re.search(r"window_params\s*=\s*\[(.*?)\](?:,|\s*\})", header)
    if not m:
        return None
    return re.findall(r"\{[^{}]*\}", m.group(1))


def analyze_mosaic(
    kernel_name: str,
    mlir_text: str,
    num_blocks: int,
    num_scratch: int,
    target: str | TPUArchSpec = DEFAULT_TARGET,
    scoped_vmem_bytes: int | None = None,
) -> MosaicSummary:
    """Analyze a lowered Mosaic MLIR module for memory footprint & instruction profile.

    Computes pipelined (double-buffered unless synchronous) plus scratch and
    scoped-`alloca` VMEM/SMEM usage, checks hardware capacity and scoped VMEM
    limits for `target`, detects accumulator-space usage (unsupported on v6e),
    and tallies key Mosaic/Vector/Math/SCF operations.
    """
    arch = get_arch(target)
    scoped_limit = (
        arch.scoped_vmem_default_bytes
        if scoped_vmem_bytes is None
        else int(scoped_vmem_bytes)
    )

    # Locate the main kernel function signature (skip @transform_N index helpers)
    main_header = mlir_text
    for line in mlir_text.splitlines():
        if "func.func @" in line and not re.search(r"func\.func @transform_\d+", line):
            main_header = line
            break

    if ") attributes" in main_header:
        arg_part = main_header.split(") attributes", 1)[0]
    elif ")" in main_header:
        arg_part = main_header.split(")", 1)[0]
    else:
        arg_part = main_header

    all_memrefs: list[tuple[int, str]] = []
    for m in _ARG_MEMREF_RE.finditer(arg_part):
        spec, space = m.group(1), m.group(2)
        nbytes = _memref_bytes(spec) if space in ("vmem", "vmem_shared", "smem") else 0
        all_memrefs.append((nbytes, space))

    m_scr = re.search(r"scratch_operands\s*=\s*(\d+)", main_header)
    scr_count = int(m_scr.group(1)) if m_scr else int(num_scratch)
    split_idx = max(0, len(all_memrefs) - scr_count)
    non_scratch = all_memrefs[:split_idx]
    scratch_refs = all_memrefs[split_idx:]

    pipelined_vmem = [b for b, sp in non_scratch if sp in ("vmem", "vmem_shared")]
    scratch_vmem = [b for b, sp in scratch_refs if sp in ("vmem", "vmem_shared")]
    smem_args = [b for b, sp in all_memrefs if sp == "smem"]

    # Account for scoped VMEM/SMEM allocations inside `tpu.region` / `pl.run_scoped`
    for m in _ALLOCA_MEMREF_RE.finditer(mlir_text):
        spec, space = m.group(1), m.group(2)
        b = _memref_bytes(spec)
        if space == "smem":
            smem_args.append(b)
        else:
            scratch_vmem.append(b)

    # Pipelined BlockSpec VMEM operands are double-buffered (2x), while synchronous
    # BlockSpecs and scratch/alloca VMEM operands are single-buffered (1x).
    vmem_bytes = sum(2 * b for b in pipelined_vmem) + sum(scratch_vmem)
    sync_count = main_header.count("#tpu.pipeline_mode<synchronous>")
    if sync_count > 0 and pipelined_vmem:
        wparams = _window_param_entries(main_header)
        m_pf = re.search(r"scalar_prefetch\s*=\s*(\d+)", main_header)
        pf_count = int(m_pf.group(1)) if m_pf else sum(1 for _, sp in non_scratch if sp == "smem")
        block_refs = non_scratch[pf_count:]
        if wparams is not None and len(wparams) == len(block_refs):
            for (b, sp), wp in zip(block_refs, wparams):
                if sp in ("vmem", "vmem_shared") and "#tpu.pipeline_mode<synchronous>" in wp:
                    vmem_bytes -= b
        else:
            for b in sorted(pipelined_vmem)[:sync_count]:
                vmem_bytes -= b

    smem_bytes = sum(smem_args)
    uses_accumulator = bool(_ACCUMULATOR_RE.search(mlir_text))

    op_counts = {}
    for op, pat in _OP_PATTERNS.items():
        cnt = len(pat.findall(mlir_text))
        if cnt > 0:
            op_counts[op] = cnt

    transform_funcs = len(re.findall(r"func\.func @transform_\d+", mlir_text))
    truncs = len(re.findall(r"arith\.truncf\b.*?\bf32\s+to\s+vector<[^>]+xbf16>", mlir_text))

    return MosaicSummary(
        target=arch.key,
        kernel_name=kernel_name,
        mlir_text=mlir_text,
        vmem_bytes=vmem_bytes,
        smem_bytes=smem_bytes,
        vmem_capacity_bytes=arch.vmem_capacity_bytes,
        scoped_vmem_bytes=scoped_limit,
        smem_capacity_bytes=arch.smem_capacity_bytes,
        fits_vmem=(vmem_bytes <= arch.vmem_capacity_bytes),
        fits_scoped_vmem=(vmem_bytes <= scoped_limit),
        fits_smem=(smem_bytes <= arch.smem_capacity_bytes),
        uses_accumulator=uses_accumulator,
        op_counts=op_counts,
        transform_funcs=transform_funcs,
        f32_to_bf16_truncs=truncs,
    )


def analyze_v7x_mosaic(
    kernel_name: str,
    mlir_text: str,
    num_blocks: int,
    num_scratch: int,
) -> MosaicSummary:
    """Backward-compatible wrapper analyzing a Mosaic MLIR module for TPU v7x."""
    return analyze_mosaic(
        kernel_name=kernel_name,
        mlir_text=mlir_text,
        num_blocks=num_blocks,
        num_scratch=num_scratch,
        target=TPU_V7X,
    )
