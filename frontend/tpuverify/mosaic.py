"""Capture and verify the Cloud TPU Mosaic MLIR module of every `pallas_call`.

Mosaic IR (dialects `tpu`/`vector`/`arith`/`math`/`memref`/`scf`/`func`) is
the TPU analogue of PTX for TensorLean: the machine-targeted IR right before
`libtpu`'s Mosaic compiler allocates physical VREGs and emits LLO bundles.

Supports **TPU v6e (Trillium, `ChipVersion.TPU_V6E`)** as the default target
while maintaining full backward compatibility with **TPU v7x (`TPU7x`)** via
`tpu_context(target=...)`, `tpu_v6e_context()`, and `tpu_v7x_context()`.
"""
from __future__ import annotations

from collections import OrderedDict
import contextlib
import dataclasses
import math
import re
from typing import Any, NamedTuple
import weakref

import jax
from jax._src.pallas.mosaic import pallas_call_registration as _reg
try:
    from jax._src import tpu_info as _ti
except ImportError:  # jax <= 0.10.x before tpu_info moved to jax._src
    from jax._src.pallas.mosaic import tpu_info as _ti
try:
    from jax._src.pallas.mosaic import tpu_info as _mti
except ImportError:
    _mti = _ti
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

# Bit-accurate element widths for MLIR scalar / vector element types.
_DTYPE_BITS: dict[str, int] = {
    "f64": 64,
    "i64": 64,
    "ui64": 64,
    "si64": 64,
    "f32": 32,
    "i32": 32,
    "ui32": 32,
    "si32": 32,
    "bf16": 16,
    "f16": 16,
    "i16": 16,
    "ui16": 16,
    "si16": 16,
    "i8": 8,
    "ui8": 8,
    "si8": 8,
    "f8E4M3FN": 8,
    "f8E4M3FNUZ": 8,
    "f8E4M3B11FNUZ": 8,
    "f8E5M2": 8,
    "f8E5M2FNUZ": 8,
    "i4": 4,
    "ui4": 4,
    "si4": 4,
    "f4E2M1FN": 4,
    "i2": 2,
    "ui2": 2,
    "si2": 2,
    "i1": 1,
}


def _clear_tpu_info_caches(objs: list[Any]) -> None:
    """Clear any `@jax_util.cache` attached to `get_tpu_info` callables."""
    seen: set[int] = set()
    for obj in objs:
        oid = id(obj)
        if oid in seen:
            continue
        seen.add(oid)
        cc = getattr(obj, "cache_clear", None)
        if callable(cc):
            cc()


@contextlib.contextmanager
def tpu_context(target: str | TPUArchSpec = DEFAULT_TARGET, num_cores: int = 1):
    """Patch JAX / Pallas `tpu_info` to the requested Cloud TPU architecture.

    Allows deterministic CPU-hosted tracing and Mosaic MLIR lowering for any
    supported TPU generation (`"v6e"` default, or `"v7x"`). Clears any
    `@jax_util.cache` on `get_tpu_info` on enter and exit so stale `TpuInfo`
    values can never leak across target switches.

    Args:
        target: Target architecture name or `TPUArchSpec` (default `"v6e"`).
        num_cores: TensorCore count reported by `tpu_info` (default `1`).

    Yields:
        The JAX `TpuInfo` object bound for the duration of the context.
    """
    arch = get_arch(target)
    candidate_kinds: tuple[str, ...] = (
        (arch.device_kind, "TPU v6 lite", "TPU v6e")
        if arch.key == "v6e"
        else (arch.device_kind, "TPU7x", "TPU7")
    )
    chip = None
    resolved_kind = arch.device_kind
    for dk in candidate_kinds:
        chip = _ti.chip_version_from_device_kind(dk)
        if chip is not None:
            resolved_kind = dk
            break
    if chip is None and hasattr(_ti, "ChipVersion"):
        chip_attr = "TPU_V6E" if arch.key == "v6e" else "TPU_7X"
        chip = getattr(_ti.ChipVersion, chip_attr, None)
    if chip is None:
        raise ValueError(
            f"JAX tpu_info does not recognize device_kind {arch.device_kind!r}"
        )
    info = _ti.get_tpu_info_for_chip(chip, num_cores)

    patches = [
        (_ti, "get_device_kind", lambda _k=resolved_kind: _k),
        (_ti, "get_num_device_cores", lambda _n=num_cores: _n),
        (_ti, "is_tpu_device", lambda: True),
        (_ti, "get_tpu_info", lambda _i=info: _i),
        (_mti, "get_device_kind", lambda _k=resolved_kind: _k),
        (_mti, "get_num_device_cores", lambda _n=num_cores: _n),
        (_mti, "is_tpu_device", lambda: True),
        (_mti, "get_tpu_info", lambda _i=info: _i),
        (pltpu, "get_tpu_info", lambda _i=info: _i),
    ]
    saved = []
    cached_fns = []
    for mod, attr, replacement in patches:
        if hasattr(mod, attr):
            orig = getattr(mod, attr)
            saved.append((mod, attr, orig))
            if attr == "get_tpu_info":
                cached_fns.append(orig)
            setattr(mod, attr, replacement)
    _clear_tpu_info_caches(cached_fns)
    try:
        yield info
    finally:
        for mod, attr, orig in reversed(saved):
            setattr(mod, attr, orig)
        _clear_tpu_info_caches(cached_fns)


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


class _UncacheableError(Exception):
    """Raised internally when a static argument cannot be safely canonicalized."""


# Weak-ref-validated cache: `key -> (weakref.ref(fn), sink)` prevents GC address-reuse aliasing.
_EXPORT_CACHE: dict[tuple, tuple[weakref.ref, list[tuple[str, str]]]] = {}
# Bounded strong-ref fallback for non-weakrefable callables (holds `fn` so `id(fn)` cannot recycle).
_NON_WEAKREF_CACHE: OrderedDict[tuple, tuple[Any, list[tuple[str, str]]]] = OrderedDict()
_NON_WEAKREF_MAX = 256


def _evict_cache_key(key: tuple, expected_ref: weakref.ref) -> None:
    cur = _EXPORT_CACHE.get(key)
    if cur is not None and cur[0] is expected_ref:
        _EXPORT_CACHE.pop(key, None)


def clear_cache() -> None:
    """Clear the memoized Mosaic MLIR lowering cache."""
    _EXPORT_CACHE.clear()
    _NON_WEAKREF_CACHE.clear()


def _canonical_arg_sig(a: Any, _seen: set[int] | None = None) -> tuple:
    """Recursively canonicalize array/PyTree/static arguments into a hashable cache key."""
    if isinstance(a, jax.ShapeDtypeStruct):
        return ("SDS", tuple(a.shape), str(a.dtype), bool(getattr(a, "weak_type", False)))
    if hasattr(a, "shape") and hasattr(a, "dtype"):
        return ("ARR", tuple(a.shape), str(a.dtype), bool(getattr(a, "weak_type", False)))
    if a is None or isinstance(a, (bool, int, str, bytes)):
        return (type(a).__name__, a)
    if isinstance(a, float):
        if math.isnan(a):
            return ("float", "nan")
        return ("float", a, math.copysign(1.0, a))
    if isinstance(a, complex):
        return ("complex", _canonical_arg_sig(a.real, _seen), _canonical_arg_sig(a.imag, _seen))
    if isinstance(a, slice):
        return (
            "slice",
            _canonical_arg_sig(a.start, _seen),
            _canonical_arg_sig(a.stop, _seen),
            _canonical_arg_sig(a.step, _seen),
        )

    if _seen is None:
        _seen = set()
    oid = id(a)
    if isinstance(a, (tuple, list, dict, set, frozenset)) or (
        dataclasses.is_dataclass(a) and not isinstance(a, type)
    ):
        if oid in _seen:
            raise _UncacheableError("cyclic container argument")
        _seen.add(oid)
        try:
            if isinstance(a, tuple) and hasattr(a, "_fields"):
                return (
                    "nt",
                    type(a).__qualname__,
                    tuple(_canonical_arg_sig(x, _seen) for x in a),
                )
            if isinstance(a, tuple):
                return ("tuple", tuple(_canonical_arg_sig(x, _seen) for x in a))
            if isinstance(a, list):
                return ("list", tuple(_canonical_arg_sig(x, _seen) for x in a))
            if isinstance(a, dict):
                items = [
                    (_canonical_arg_sig(k, _seen), _canonical_arg_sig(v, _seen))
                    for k, v in a.items()
                ]
                items.sort(key=lambda kv: repr(kv[0]))
                return ("dict", tuple(items))
            if isinstance(a, (set, frozenset)):
                elems = [_canonical_arg_sig(x, _seen) for x in a]
                elems.sort(key=repr)
                return (type(a).__name__, tuple(elems))
            return (
                "dc",
                type(a).__qualname__,
                tuple(
                    (f.name, _canonical_arg_sig(getattr(a, f.name), _seen))
                    for f in dataclasses.fields(a)
                ),
            )
        finally:
            _seen.discard(oid)

    raise _UncacheableError(f"unsupported static argument type: {type(a).__name__}")


def export(
    fn,
    *args,
    target: str | TPUArchSpec = DEFAULT_TARGET,
) -> list[tuple[str, str]]:
    """Lower `fn(*args)` to Mosaic MLIR for `target` and return `[(name, mlir_text)]`.

    Results are cached per `(arch.key, id(fn), canonical_arg_signature)` with
    weak-reference finalization (plus object-identity verification) so recycled
    `id(fn)` values after GC can never alias stale MLIR. Non-weakrefable
    callables are held in a bounded FIFO strong-ref cache. Call `clear_cache()`
    to force fresh lowering.
    """
    arch = get_arch(target)
    key: tuple | None
    try:
        arg_sig = tuple(_canonical_arg_sig(a) for a in args)
        key = (arch.key, id(fn), arg_sig)
    except _UncacheableError:
        key = None

    if key is not None:
        entry = _EXPORT_CACHE.get(key)
        if entry is not None:
            ref, cached_sink = entry
            if ref() is fn:
                return cached_sink
            _EXPORT_CACHE.pop(key, None)

        nw_entry = _NON_WEAKREF_CACHE.get(key)
        if nw_entry is not None:
            cached_fn, cached_sink = nw_entry
            if cached_fn is fn:
                _NON_WEAKREF_CACHE.move_to_end(key)
                return cached_sink
            _NON_WEAKREF_CACHE.pop(key, None)

    sink: list[tuple[str, str]] = []
    with tpu_context(arch), _capture(sink):
        jax.jit(lambda *xs: fn(*xs)).trace(*args).lower(lowering_platforms=("tpu",))
    if not sink:
        raise ValueError(f"no pallas_call reached the {arch.device_kind} Mosaic lowering")

    if key is not None:
        try:
            fn_ref = weakref.ref(fn)
        except TypeError:
            _NON_WEAKREF_CACHE[key] = (fn, sink)
            _NON_WEAKREF_CACHE.move_to_end(key)
            while len(_NON_WEAKREF_CACHE) > _NON_WEAKREF_MAX:
                _NON_WEAKREF_CACHE.popitem(last=False)
        else:
            _EXPORT_CACHE[key] = (fn_ref, sink)
            weakref.finalize(fn, _evict_cache_key, key, fn_ref)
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

_LINE_COMMENT_RE = re.compile(r"//[^\n]*")
_FUNC_START_RE = re.compile(r"func\.func\s+@(?!(?:transform_\d+)\s*\()([^\s(]+)\s*\(")
_TRANSFORM_FUNC_RE = re.compile(r"func\.func\s+@transform_\d+\s*\(")
_ALLOC_RE = re.compile(r"\bmemref\.alloca?\s*\(")
_MEMORY_SPACE_RE = re.compile(r"#tpu\.memory_space<([a-zA-Z0-9_]+)>")
_ACCUMULATOR_RE = re.compile(
    r"#tpu\.memory_space<accumulator\b|\btpu\.matmul_acc\b"
)
_F32_TO_BF16_TRUNC_RE = re.compile(
    r"arith\.truncf\b[^\n]*?(?:vector<[^>]*xf32>|\bf32)\s+to\s+(?:vector<[^>]*xbf16>|\bbf16)"
)
_ITERATION_BOUNDS_RE = re.compile(r"\biteration_bounds\s*=\s*array<i64(?:\s*:\s*([^>]*))?>")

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


def _strip_mlir_comments(text: str) -> str:
    return _LINE_COMMENT_RE.sub("", text)


def _extract_balanced(text: str, start: int, open_ch: str, close_ch: str) -> tuple[str, int]:
    """Extract balanced delimiter contents starting at `text[start] == open_ch`."""
    if start >= len(text) or text[start] != open_ch:
        raise ValueError(f"Expected {open_ch!r} at offset {start}")
    depth = 0
    in_str = False
    i = start
    n = len(text)
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == open_ch:
                depth += 1
            elif ch == close_ch:
                depth -= 1
                if depth == 0:
                    return text[start + 1 : i], i + 1
        i += 1
    raise ValueError(f"Unbalanced {open_ch!r}...{close_ch!r} starting at offset {start}")


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    """Split `text` on `sep` only outside `<...>`, `[...]`, `{...}`, `(...)`, and quotes."""
    parts: list[str] = []
    depth_angle = depth_brack = depth_brace = depth_paren = 0
    in_str = False
    start = 0
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if in_str:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch == "<":
                depth_angle += 1
            elif ch == ">" and depth_angle > 0:
                depth_angle -= 1
            elif ch == "[":
                depth_brack += 1
            elif ch == "]" and depth_brack > 0:
                depth_brack -= 1
            elif ch == "{":
                depth_brace += 1
            elif ch == "}" and depth_brace > 0:
                depth_brace -= 1
            elif ch == "(":
                depth_paren += 1
            elif ch == ")" and depth_paren > 0:
                depth_paren -= 1
            elif (
                ch == sep
                and depth_angle == 0
                and depth_brack == 0
                and depth_brace == 0
                and depth_paren == 0
            ):
                parts.append(text[start:i].strip())
                start = i + 1
        i += 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_memref_at(text: str, start: int) -> tuple[str, str, int] | None:
    """Parse one balanced `memref<...>` starting at `text[start:]` if prefixed by `memref<`."""
    if not text.startswith("memref<", start):
        return None
    inner, end = _extract_balanced(text, start + len("memref"), "<", ">")
    parts = _split_top_level(inner, ",")
    if not parts:
        return None
    spec = parts[0].strip()
    space = ""
    for part in parts[1:]:
        ms = _MEMORY_SPACE_RE.search(part)
        if ms:
            space = ms.group(1)
            break
    return spec, space, end


def _iter_memrefs(text: str) -> list[tuple[str, str]]:
    """Extract all `(spec, memory_space)` pairs from balanced `memref<...>` types in `text`."""
    out: list[tuple[str, str]] = []
    idx = 0
    while True:
        pos = text.find("memref<", idx)
        if pos == -1:
            break
        # Ensure `memref<` is not a suffix of an identifier.
        if pos > 0 and (text[pos - 1].isalnum() or text[pos - 1] in "_."):
            idx = pos + 1
            continue
        parsed = _parse_memref_at(text, pos)
        if parsed is None:
            idx = pos + len("memref<")
            continue
        spec, space, end = parsed
        if space:
            out.append((spec, space))
        idx = end
    return out


def _iter_alloc_memrefs(text: str) -> list[tuple[str, str]]:
    """Extract `(spec, space)` from `memref.alloca` and `memref.alloc` (with optional attrs)."""
    out: list[tuple[str, str]] = []
    n = len(text)
    for m in _ALLOC_RE.finditer(text):
        paren_pos = m.end() - 1
        try:
            _, pos = _extract_balanced(text, paren_pos, "(", ")")
        except ValueError:
            continue
        while pos < n and text[pos].isspace():
            pos += 1
        # Optional attribute dictionary, e.g. `{alignment = 64 : i64}`
        if pos < n and text[pos] == "{":
            try:
                _, pos = _extract_balanced(text, pos, "{", "}")
            except ValueError:
                continue
            while pos < n and text[pos].isspace():
                pos += 1
        if pos >= n or text[pos] != ":":
            continue
        pos += 1
        while pos < n and text[pos].isspace():
            pos += 1
        parsed = _parse_memref_at(text, pos)
        if parsed is not None:
            spec, space, _ = parsed
            if space in ("vmem", "vmem_shared", "smem"):
                out.append((spec, space))
    return out


def _extract_main_func_header(mlir_text: str) -> tuple[str, str, bool]:
    """Extract `(arg_part, header_attrs_and_sig, has_attrs)` for the main kernel function."""
    m = _FUNC_START_RE.search(mlir_text)
    if not m:
        return mlir_text, mlir_text, ("attributes" in mlir_text)
    open_paren = m.end() - 1
    try:
        arg_part, pos = _extract_balanced(mlir_text, open_paren, "(", ")")
    except ValueError:
        return mlir_text, mlir_text, ("attributes" in mlir_text)

    n = len(mlir_text)
    has_attrs = False
    header_end = pos
    while pos < n:
        while pos < n and mlir_text[pos].isspace():
            pos += 1
        if pos >= n:
            header_end = n
            break
        ch = mlir_text[pos]
        if ch == "{":
            header_end = pos
            break
        if mlir_text.startswith("attributes", pos) and (
            pos + 10 >= n or not (mlir_text[pos + 10].isalnum() or mlir_text[pos + 10] == "_")
        ):
            pos += 10
            while pos < n and mlir_text[pos].isspace():
                pos += 1
            if pos < n and mlir_text[pos] == "{":
                has_attrs = True
                try:
                    _, pos = _extract_balanced(mlir_text, pos, "{", "}")
                except ValueError:
                    header_end = n
                    break
                header_end = pos
                continue
        if ch == "(":
            try:
                _, pos = _extract_balanced(mlir_text, pos, "(", ")")
            except ValueError:
                header_end = n
                break
        elif ch == "<":
            try:
                _, pos = _extract_balanced(mlir_text, pos, "<", ">")
            except ValueError:
                header_end = n
                break
        elif ch == "[":
            try:
                _, pos = _extract_balanced(mlir_text, pos, "[", "]")
            except ValueError:
                header_end = n
                break
        else:
            pos += 1
        header_end = pos

    return arg_part, mlir_text[m.start() : header_end], has_attrs


def _window_param_entries(header: str) -> list[str] | None:
    """Parse balanced `{...}` entries inside `window_params = [...]`."""
    m = re.search(r"\bwindow_params\s*=\s*\[", header)
    if not m:
        return None
    bracket_pos = m.end() - 1
    try:
        inner, _ = _extract_balanced(header, bracket_pos, "[", "]")
    except ValueError:
        return None
    entries: list[str] = []
    pos = 0
    n = len(inner)
    while pos < n:
        brace_pos = inner.find("{", pos)
        if brace_pos == -1:
            break
        try:
            body, end = _extract_balanced(inner, brace_pos, "{", "}")
        except ValueError:
            break
        entries.append("{" + body + "}")
        pos = end
    return entries


def _is_grid_free(header: str, has_attrs: bool) -> bool:
    """Detect grid-free `pallas_call` (`grid=()`) which Mosaic compiles single-buffered."""
    m = _ITERATION_BOUNDS_RE.search(header)
    if m is not None:
        bounds_body = (m.group(1) or "").strip()
        return bounds_body == ""
    # In Mosaic lowering (`lowering.py`), grid-free pallas_call omits both
    # `iteration_bounds` and `window_params` from the emitted `attributes {...}`.
    return has_attrs and ("window_params" not in header)


def _parse_dims_and_dtype(spec_str: str) -> tuple[list[int], str, bool]:
    """Parse a memref shape+element string into `(dims, dtype, is_vector_elem)`."""
    s = spec_str.strip()
    vec_pos = s.find("vector<")
    if vec_pos != -1 and (vec_pos == 0 or s[vec_pos - 1] == "x"):
        outer_prefix = s[: vec_pos - 1] if vec_pos > 0 else ""
        vec_inner, vec_end = _extract_balanced(s, vec_pos + len("vector"), "<", ">")
        if vec_end != len(s):
            raise ValueError(f"Unexpected trailing text in vector memref type memref<{spec_str}>")
        outer_tokens = [t for t in outer_prefix.split("x") if t] if outer_prefix else []
        vec_parts = vec_inner.strip().split("x")
        if not vec_parts:
            raise ValueError(f"Empty vector element type in memref<{spec_str}>")
        vec_tokens = vec_parts[:-1]
        dt = vec_parts[-1]
        for tok in outer_tokens + vec_tokens:
            if tok == "?" or not tok.isdigit():
                raise ValueError(
                    f"Dynamic or non-integer memref dimension {tok!r} in memref<{spec_str}>"
                )
        dims = [int(t) for t in outer_tokens] + [int(t) for t in vec_tokens]
        return dims, dt, True

    parts = s.split("x")
    dt = parts[-1]
    dim_tokens = parts[:-1]
    for tok in dim_tokens:
        if tok == "?" or not tok.isdigit():
            raise ValueError(
                f"Dynamic or non-integer memref dimension {tok!r} in memref<{spec_str}>"
            )
    dims = [int(t) for t in dim_tokens]
    return dims, dt, False


def _memref_bytes(
    spec_str: str,
    space: str = "vmem",
    arch: TPUArchSpec = TPU_V6E,
) -> int:
    """Compute exact byte footprint of a memref in `space` for `arch`.

    * `smem`: scalar memory, no VREG tiling padding.
    * `vmem` / `vmem_shared`:
        - `vector<...xDT>` element types are already tiled (no double padding).
        - scalar `DT` element types receive TPU VREG tile alignment padding:
          `(num_sublanes, num_lanes)` = `(8, 128)` for rank >= 2, and
          `packing * num_lanes` for rank == 1 (matching `tpu_info.infer_tiling`).
    * Dynamic `?` (or non-integer) dimensions raise `ValueError`.
    """
    dims, dt, is_vector = _parse_dims_and_dtype(spec_str)
    bits = _DTYPE_BITS.get(dt, 32)

    if is_vector or space == "smem" or not dims:
        elems = math.prod(dims) if dims else 1
        return (elems * bits + 7) // 8

    if space in ("vmem", "vmem_shared"):
        padded = list(dims)
        if len(padded) >= 2:
            sub_align = arch.num_sublanes
            lane_align = arch.num_lanes
            padded[-2] = math.ceil(padded[-2] / sub_align) * sub_align
            padded[-1] = math.ceil(padded[-1] / lane_align) * lane_align
        else:
            packing = max(1, 32 // bits)
            align_1d = packing * arch.num_lanes
            padded[0] = math.ceil(padded[0] / align_1d) * align_1d
        elems = math.prod(padded)
        return (elems * bits + 7) // 8

    elems = math.prod(dims)
    return (elems * bits + 7) // 8


def analyze_mosaic(
    kernel_name: str,
    mlir_text: str,
    num_blocks: int,
    num_scratch: int,
    target: str | TPUArchSpec = DEFAULT_TARGET,
    scoped_vmem_bytes: int | None = None,
) -> MosaicSummary:
    """Analyze a lowered Mosaic MLIR module for memory footprint & instruction profile.

    Computes pipelined (double-buffered unless synchronous or grid-free) plus
    scratch and scoped-`alloca`/`alloc` VMEM/SMEM usage with bit-accurate dtypes
    and TPU VREG tile alignment padding, checks hardware capacity and scoped VMEM
    limits for `target`, detects accumulator-space usage (unsupported on v6e),
    and tallies key Mosaic/Vector/Math/SCF operations.
    """
    arch = get_arch(target)
    scoped_limit = (
        arch.scoped_vmem_default_bytes
        if scoped_vmem_bytes is None
        else int(scoped_vmem_bytes)
    )
    clean_mlir = _strip_mlir_comments(mlir_text)

    # Locate the full multi-line main kernel function header (skip @transform_N helpers)
    arg_part, main_header, has_attrs = _extract_main_func_header(clean_mlir)

    all_memrefs: list[tuple[int, str]] = []
    for spec, space in _iter_memrefs(arg_part):
        nbytes = _memref_bytes(spec, space, arch) if space in ("vmem", "vmem_shared", "smem") else 0
        all_memrefs.append((nbytes, space))

    m_scr = re.search(r"\bscratch_operands\s*=\s*(\d+)", main_header)
    scr_count = int(m_scr.group(1)) if m_scr else int(num_scratch)
    split_idx = max(0, len(all_memrefs) - scr_count)
    non_scratch = all_memrefs[:split_idx]
    scratch_refs = all_memrefs[split_idx:]

    pipelined_vmem = [b for b, sp in non_scratch if sp in ("vmem", "vmem_shared")]
    scratch_vmem = [b for b, sp in scratch_refs if sp in ("vmem", "vmem_shared")]
    smem_args = [b for b, sp in all_memrefs if sp == "smem"]

    # Account for scoped VMEM/SMEM allocations inside `tpu.region` / `pl.run_scoped`
    for spec, space in _iter_alloc_memrefs(clean_mlir):
        b = _memref_bytes(spec, space, arch)
        if space == "smem":
            smem_args.append(b)
        else:
            scratch_vmem.append(b)

    # Grid-free `pallas_call` (`grid=()`) is single-buffered (1x). Otherwise
    # pipelined BlockSpec VMEM operands are double-buffered (2x), while
    # synchronous BlockSpecs and scratch/alloc VMEM operands are single-buffered (1x).
    if _is_grid_free(main_header, has_attrs):
        vmem_bytes = sum(pipelined_vmem) + sum(scratch_vmem)
    else:
        vmem_bytes = sum(2 * b for b in pipelined_vmem) + sum(scratch_vmem)
        sync_count = main_header.count("#tpu.pipeline_mode<synchronous>")
        if sync_count > 0 and pipelined_vmem:
            wparams = _window_param_entries(main_header)
            m_pf = re.search(r"\bscalar_prefetch\s*=\s*(\d+)", main_header)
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
    uses_accumulator = bool(_ACCUMULATOR_RE.search(clean_mlir))

    op_counts = {}
    for op, pat in _OP_PATTERNS.items():
        cnt = len(pat.findall(clean_mlir))
        if cnt > 0:
            op_counts[op] = cnt

    transform_funcs = len(_TRANSFORM_FUNC_RE.findall(clean_mlir))
    truncs = len(_F32_TO_BF16_TRUNC_RE.findall(clean_mlir))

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
