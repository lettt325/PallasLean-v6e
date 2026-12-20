"""Regression tests for BUG-B08 and BUG-M01..BUG-M06 (+ aot_compile_v7x BUG-M09)."""
from __future__ import annotations

import ast
import gc
import importlib.util
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
try:
    from jax._src import tpu_info as _ti
except ImportError:
    from jax._src.pallas.mosaic import tpu_info as _ti
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import pytest

ROOT = Path(__file__).resolve().parent.parent
FRONTEND = ROOT / "frontend"
EXAMPLES = ROOT / "examples"
VALIDATE = ROOT / "validate"

for _p in (str(FRONTEND), str(EXAMPLES)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import portable_v6e_suite as PS  # noqa: E402
from tpuverify import mosaic as M  # noqa: E402
from tpuverify.arch import TPU_V6E, TPU_V7X  # noqa: E402
from tpuverify.llo_verify import collect_llo_summaries, parse_final_bundles  # noqa: E402
from tpuverify.mosaic import (  # noqa: E402
    _EXPORT_CACHE,
    _canonical_arg_sig,
    analyze_mosaic,
    clear_cache,
    export,
    tpu_context,
    tpu_v6e_context,
    tpu_v7x_context,
)


def _load_py_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ============================================================================
# BUG-B08: Per-TensorCore vs per-chip HBM capacity
# ============================================================================

def test_bug_b08_arch_per_tensorcore_vs_chip_hbm():
    v6e_info = _ti.get_tpu_info_for_chip(_ti.ChipVersion.TPU_V6E, 1)
    v7x_info = _ti.get_tpu_info_for_chip(_ti.ChipVersion.TPU_7X, 1)

    assert TPU_V6E.tensor_cores_per_chip == _ti.ChipVersion.TPU_V6E.num_physical_tensor_cores_per_chip == 1
    assert TPU_V6E.hbm_capacity_bytes == v6e_info.hbm_capacity_bytes == 34_400_000_000
    assert TPU_V6E.chip_hbm_capacity_bytes == 34_400_000_000

    assert TPU_V7X.tensor_cores_per_chip == _ti.ChipVersion.TPU_7X.num_physical_tensor_cores_per_chip == 2
    assert TPU_V7X.hbm_capacity_bytes == v7x_info.hbm_capacity_bytes == 103_000_000_000
    assert TPU_V7X.chip_hbm_capacity_bytes == 206_000_000_000


# ============================================================================
# BUG-M01: _EXPORT_CACHE GC aliasing & recursive PyTree arg canonicalization
# ============================================================================

def test_bug_m01_export_cache_no_gc_lambda_aliasing():
    clear_cache()
    x = jax.ShapeDtypeStruct((4096, 2048), jnp.float32)

    def _small_kernel(inp):
        def body(x_ref, o_ref):
            o_ref[...] = x_ref[...]

        return pl.pallas_call(
            body,
            out_shape=jax.ShapeDtypeStruct(inp.shape, inp.dtype),
            grid=(64, 16),
            in_specs=[pl.BlockSpec((64, 128), lambda i, j: (i, j))],
            out_specs=pl.BlockSpec((64, 128), lambda i, j: (i, j)),
            name="small_64x128",
        )(inp)

    def _big_kernel(inp):
        def body(x_ref, o_ref, scr_ref):
            scr_ref[...] = x_ref[...]
            o_ref[...] = scr_ref[...]

        return pl.pallas_call(
            body,
            out_shape=jax.ShapeDtypeStruct(inp.shape, inp.dtype),
            grid=(2, 1),
            in_specs=[pl.BlockSpec((2048, 2048), lambda i, j: (i, j))],
            out_specs=pl.BlockSpec((2048, 2048), lambda i, j: (i, j)),
            scratch_shapes=[pltpu.VMEM((2048, 2048), jnp.float32)],
            name="big_2048x2048",
        )(inp)

    small_ids: set[int] = set()
    reused = False
    for _ in range(16):
        fn_small = lambda t: _small_kernel(t)  # noqa: E731
        sid = id(fn_small)
        small_ids.add(sid)
        k1, mlir1 = export(fn_small, x, target="v6e")[0]
        ms1 = analyze_mosaic(k1, mlir1, 2, 0, target="v6e")
        assert ms1.vmem_bytes == 4 * 64 * 128 * 4
        assert ms1.fits_scoped_vmem is True
        del fn_small
        gc.collect()

        fn_big = lambda t: _big_kernel(t)  # noqa: E731
        if id(fn_big) in small_ids:
            reused = True
        k2, mlir2 = export(fn_big, x, target="v6e")[0]
        ms2 = analyze_mosaic(k2, mlir2, 2, 1, target="v6e")
        assert k2 == "big_2048x2048", f"GC cache aliasing returned {k2!r} (id reused={reused})"
        assert ms2.vmem_bytes == 80 * 1024 * 1024
        assert ms2.fits_scoped_vmem is False
        del fn_big
        gc.collect()
        if reused:
            break

    # Also verify directly that finalized weakref entries are evicted from _EXPORT_CACHE.
    assert len(_EXPORT_CACHE) == 0


def test_bug_m01_non_weakref_callable_and_pytree_arg_sig():
    clear_cache()

    class SlottedCallable:
        __slots__ = ("val",)

        def __init__(self, val: float):
            self.val = val

        def __call__(self, inp):
            def body(x_ref, o_ref):
                o_ref[...] = x_ref[...] + self.val

            return pl.pallas_call(
                body,
                out_shape=jax.ShapeDtypeStruct(inp.shape, inp.dtype),
                grid=(1,),
                in_specs=[pl.BlockSpec((8, 128), lambda i: (i, 0))],
                out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
                name=f"slotted_{int(self.val)}",
            )(inp)

    x = jax.ShapeDtypeStruct((8, 128), jnp.float32)
    c1 = SlottedCallable(1.0)
    k1, _ = export(c1, x, target="v6e")[0]
    k1_again, _ = export(c1, x, target="v6e")[0]
    assert k1 == k1_again == "slotted_1"
    clear_cache()

    # Recursive PyTree canonicalization distinguishes nested containers, bool vs int, -0.0 vs +0.0, NaN.
    s1 = _canonical_arg_sig({"a": [1, (2, jax.ShapeDtypeStruct((4, 8), jnp.float32))]})
    s2 = _canonical_arg_sig({"a": [1, (2, jax.ShapeDtypeStruct((4, 16), jnp.float32))]})
    assert s1 != s2
    assert _canonical_arg_sig((True, 1)) != _canonical_arg_sig((1, True))
    assert _canonical_arg_sig(0.0) != _canonical_arg_sig(-0.0)
    assert _canonical_arg_sig(float("nan")) == _canonical_arg_sig(float("nan"))

    # Cyclic containers raise _UncacheableError internally (export skips caching instead of crashing).
    cyc: list = []
    cyc.append(cyc)
    with pytest.raises(M._UncacheableError):
        _canonical_arg_sig(cyc)


def test_bug_m03_tpu_context_clears_tpu_info_cache():
    orig_get = _ti.get_tpu_info
    orig_dk = _ti.get_device_kind
    orig_nc = _ti.get_num_device_cores
    assert hasattr(orig_get, "cache_clear")

    # 1) Real StrongLRUCache: populate cache, enter/exit tpu_v7x_context, confirm currsize == 0.
    _ti.get_device_kind = lambda: "TPU v6e"
    _ti.get_num_device_cores = lambda: 1
    try:
        assert orig_get().generation == 6
        assert orig_get.cache_info().currsize >= 1
        with tpu_v7x_context() as info7:
            assert info7.generation == 7
            assert _ti.get_tpu_info().generation == 7
            assert orig_get.cache_info().currsize == 0
        assert orig_get.cache_info().currsize == 0
    finally:
        _ti.get_device_kind = orig_dk
        _ti.get_num_device_cores = orig_nc

    # 2) Spy callable confirms cache_clear() is called on both enter and exit.
    calls = 0

    def _spy_get():
        return orig_get()

    def _spy_cc():
        nonlocal calls
        calls += 1
        orig_get.cache_clear()

    _spy_get.cache_clear = _spy_cc  # type: ignore[attr-defined]
    _ti.get_tpu_info = _spy_get
    try:
        with tpu_context("v6e") as info6b:
            assert info6b.generation == 6
            assert calls == 1
        assert calls == 2
    finally:
        _ti.get_tpu_info = orig_get


# ============================================================================
# BUG-M02: f32_to_bf16_truncs regex matches vector and scalar truncations
# ============================================================================

def test_bug_m02_f32_to_bf16_truncs():
    for label, expected in (
        ("v6e.qk_norm_rope", 2),
        ("v6e.exp2_online_softmax", 2),
        ("v6e.flash_attn[single-step]", 2),
        ("v6e.flash_attn[causal,multi-block]", 1),
    ):
        spec = PS.get_spec(label)
        kname, mlir = export(spec["fn"], *spec["args"], target="v6e")[0]
        ms = analyze_mosaic(kname, mlir, 0, 0, target="v6e")
        assert ms.f32_to_bf16_truncs == expected, f"{label}: got {ms.f32_to_bf16_truncs}, expected {expected}"

    # Scalar f32->bf16 matches; f32->f16 does not.
    synth = """
    func.func @scalar_trunc(%a: f32) attributes {scalar_prefetch = 0 : i64, scratch_operands = 0 : i64} {
      %0 = arith.truncf %a : f32 to bf16
      %1 = arith.truncf %a : vector<8x128xf32> to vector<8x128xf16>
      %2 = arith.truncf %a : f32 to vector<8x128xbf16>
      return
    }
    """
    ms = analyze_mosaic("scalar_trunc", synth, 0, 0, target="v6e")
    assert ms.f32_to_bf16_truncs == 2


# ============================================================================
# BUG-M03: Balanced parsing, tiling padding, sub-byte dtypes, alloc, grid=()
# ============================================================================

def test_bug_m03_nested_vector_tiled_alloca_and_multiline_header():
    mlir = """
    module {
      // Ignored comment mentioning memref.alloca() : memref<1024x1024xf32, #tpu.memory_space<vmem>>
      // Ignored comment mentioning #tpu.memory_space<accumulator>
      func.func @nested_kernel(
          %arg0: memref<2x16xvector<8x128xbf16>, #tpu.memory_space<vmem>>,
          %arg1: memref<128x128xbf16, #tpu.tiled<[8, 128]>, #tpu.memory_space<vmem>>,
          %arg2: memref<16xi32, #tpu.memory_space<smem>>,
          %arg3: memref<8xi32, #tpu.memory_space<smem>>
      ) attributes {
          iteration_bounds = array<i64: 2>,
          scalar_prefetch = 0 : i64,
          scratch_operands = 0 : i64,
          window_params = [
            {window_kind = #tpu.element_window<[0, 0], [0, 0]>, pipeline_mode = #tpu.pipeline_mode<synchronous>, transform_indices = @transform_0},
            {transform_indices = @transform_1},
            {},
            {}
          ]
      } {
        %a = memref.alloca() {alignment = 64 : i64} : memref<128x128xi4, #tpu.memory_space<vmem>>
        %b = memref.alloc() {alignment = 64 : i64} : memref<16xi32, #tpu.memory_space<smem>>
        %c = memref.alloca() : memref<128x128xf8E4M3FNUZ, #tpu.memory_space<vmem>>
        %d = memref.alloca() : memref<128x128xf4E2M1FN, #tpu.memory_space<vmem>>
        %e = memref.alloca() : memref<128x128xi2, #tpu.memory_space<vmem>>
        %f = memref.alloca() : memref<128x128xi1, #tpu.memory_space<vmem>>
        return
      }
      func.func @transform_0(%i: i32) -> (i32, i32) { return %i, %i : i32, i32 }
      func.func @transform_1(%i: i32) -> (i32, i32) { return %i, %i : i32, i32 }
      func.func @transform_2_not_a_helper(%i: i32) -> i32 { return %i : i32 }
    }
    """
    ms = analyze_mosaic("nested_kernel", mlir, 2, 0, target="v6e")
    # arg0: vector<8x128xbf16> already tiled -> 2*16*8*128*2 = 65536 B, synchronous (1x)
    # arg1: 128*128*2 = 32768 B, double-buffered (2x) -> 65536 B
    # alloc a: 128*128*4/8 = 8192 B
    # alloc c: 128*128*8/8 = 16384 B
    # alloc d: 128*128*4/8 = 8192 B
    # alloc e: 128*128*2/8 = 4096 B
    # alloc f: 128*128*1/8 = 2048 B
    assert ms.vmem_bytes == 65536 + 65536 + 8192 + 16384 + 8192 + 4096 + 2048
    # smem: NO (8, 128) padding -> 16*4 + 8*4 + 16*4 = 160 B
    assert ms.smem_bytes == 64 + 32 + 64
    assert ms.uses_accumulator is False
    assert ms.transform_funcs == 2


def test_bug_m03_vreg_padding_dynamic_dim_and_grid_free():
    # (8, 128) padding on VMEM scalar memrefs: 129x128xbf16 -> 136*128*2 = 34816 B.
    mlir_129 = """
    func.func @pad129(%a: memref<129x128xbf16, #tpu.memory_space<vmem>>)
      attributes {iteration_bounds = array<i64>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64} {
      return
    }
    """
    ms_129 = analyze_mosaic("pad129", mlir_129, 1, 0, target="v6e")
    # Grid-free (`iteration_bounds = array<i64>`) is single-buffered (1x).
    assert ms_129.vmem_bytes == 136 * 128 * 2 == 34_816

    # 10000x1x128xf32 pads sublane dim 1 -> 8: double-buffered = 81,920,000 B (> 64 MiB scoped!).
    mlir_oom = """
    func.func @pad_oom(%a: memref<10000x1x128xf32, #tpu.memory_space<vmem>>)
      attributes {iteration_bounds = array<i64: 2>, scalar_prefetch = 0 : i64, scratch_operands = 0 : i64} {
      return
    }
    """
    ms_oom = analyze_mosaic("pad_oom", mlir_oom, 1, 0, target="v6e")
    assert ms_oom.vmem_bytes == 2 * 10000 * 8 * 128 * 4 == 81_920_000
    assert ms_oom.fits_scoped_vmem is False
    assert ms_oom.fits_vmem is True

    # Grid-free omission of iteration_bounds + window_params inside attributes {} is also 1x.
    mlir_gf = """
    func.func @gf(%a: memref<2048x2048xf32, #tpu.memory_space<vmem>>)
      attributes {dimension_semantics = [], scalar_prefetch = 0 : i64, scratch_operands = 0 : i64} {
      return
    }
    """
    ms_gf = analyze_mosaic("gf", mlir_gf, 1, 0, target="v6e")
    assert ms_gf.vmem_bytes == 2048 * 2048 * 4

    # Real v6e.vmem_overflow_guard stays exactly 80 MiB.
    spec_ov = PS.spec_vmem_overflow_guard()
    k_ov, m_ov = export(spec_ov["fn"], *spec_ov["args"], target="v6e")[0]
    ms_ov = analyze_mosaic(k_ov, m_ov, 2, 1, target="v6e")
    assert ms_ov.vmem_bytes == 80 * 1024 * 1024 == 83_886_080

    # Dynamic `?` dimension raises ValueError (scalar or vector).
    for dyn_mlir in (
        "func.func @dyn(%a: memref<?x128xf32, #tpu.memory_space<vmem>>) attributes {scratch_operands = 0 : i64} { return }",
        "func.func @dynv(%a: memref<?xvector<8x128xbf16>, #tpu.memory_space<vmem>>) attributes {scratch_operands = 0 : i64} { return }",
    ):
        with pytest.raises(ValueError, match="Dynamic"):
            analyze_mosaic("dyn", dyn_mlir, 1, 0, target="v6e")


# ============================================================================
# BUG-M04: LLO comment stripping, multi-line bundles, prefixes, vpop/vmatprep/vmatpush,
#          compiler-scheduling-barrier, inlined_call_operand, shalt, vsyncpa
# ============================================================================

def test_bug_m04_llo_multiline_comments_prefixes_vpop_shalt_and_vsyncpa(tmp_path):
    f = tmp_path / "100-kernel.1-71-final_bundles.txt"
    f.write_text(
        "/* BoundsCheck 0 [deref of %hbm] */\n"
        "/* nested /* shalt */ comment */\n"
        "// compiler note: shalt\n"
        "# top-level hash comment mentioning compiler and shalt\n"
        "0x0 : {\n"
        "  // compiler comment inside bundle\n"
        "  # hash comment inside bundle\n"
        "  %s0 = inlined_call_operand.<no memory space> [shape: s32[], index: 0] ;;\n"
        "  %s1 = inlined_call_operand.vmem [shape: s32[4], index: 1] ;;\n"
        "  %99 = compiler-scheduling-barrier ;;\n"
        "  %98 = vtrace \"compiler { shalt } _spill\" ;;\n"
        "  [thread:$0] dma.hbm_to_vmem s1, s2 ;;\n"
        "  %v0 = vld [vmem:[#allocation19_spill]]\n"
        "}\n"
        "0x1 LB: > {\n"
        "  vmatprep.subr.mxu0 %v0 ;;\n"
        "  vmatprep.mubr.msk.f32.mxu1 %v1 ;;\n"
        "  vmatpush3.msra.mxu0 %v0 ;;\n"
        "  vmatpush3.xpose.msra.mxu1 %v1 ;;\n"
        "  vmatmul.mxu0 %v0 ;;\n"
        "  vmatmul.mxu1 %v1 ;;\n"
        "  %v2 = vpop.f32.mrf.mxu0 ;;\n"
        "  %v3 = vpop.f32.mrf.mxu1\n"
        "}\n"
        "0x2 : { vsyncpa s1 ;; vsyncadd s2 ;; dma.done.wait s3 }\n"
        "0x3 : { @p0 [thread:$0] vst [s4], %v2 ;; shalt.err }\n",
        encoding="utf-8",
    )
    s = parse_final_bundles("k", f)
    assert s.llo_kind == "final_bundles"
    assert s.num_bundles == 4
    assert s.dma_bounds_checks == 1
    assert s.mxu_ops == 2
    assert s.mxu0_ops == 1
    assert s.mxu1_ops == 1
    assert s.mxu0_ops + s.mxu1_ops <= s.mxu_ops
    assert s.vpop_ops == 2
    assert s.dual_mxu_pct == 25.0
    assert s.dma_starts == 1
    assert s.dma_waits == 1  # vsyncpa & vsyncadd excluded
    assert s.vload_ops == 1
    assert s.vreg_fills == 1  # [#allocation19_spill] preserved, quoted "_spill" ignored
    assert s.vreg_spills == 0
    assert s.vstore_ops == 1
    assert s.has_shalt is False  # shalt.err, quoted shalt, & commented shalt excluded
    for bad in ("compiler", "compiler-scheduling-barrier", "inlined_call", "inlined_call_operand.", "inlined_call_operand", "inlined_call_operand.vmem"):
        assert bad not in s.top_mnemonics
    assert all(not m.endswith((".", "-")) for m in s.top_mnemonics)

    # Top-level LLO also strips // and # comments, directives, labels, pseudo-ops, and excludes shalt.err.
    ft = tmp_path / "200-tlp-71-final-top-level-llo.txt"
    ft.write_text(
        "// compiler: shalt\n"
        "  # indented hash comment: shalt\n"
        ".cfi_startproc\n"
        "region4:\n"
        "%1 = compiler-scheduling-barrier\n"
        "%2 = inlined_call %s0\n"
        "%s3 = inlined_call_operand.<no memory space> [shape: s32[]]\n"
        "%s4 = inlined_call_operand.hbm [shape: bf16[8,128]]\n"
        "[thread:$0] dma.hbm_to_vmem s0, s1\n"
        "shalt.err\n"
        "shalt\n",
        encoding="utf-8",
    )
    st = parse_final_bundles("kt", ft)
    assert st.llo_kind == "top_level_llo"
    assert st.has_shalt is True
    assert st.dma_starts == 1
    assert st.num_bundles == 3  # dma.hbm_to_vmem, shalt.err, shalt
    for bad in ("compiler", "compiler-scheduling-barrier", "inlined_call", "inlined_call_operand.", "inlined_call_operand", "inlined_call_operand.hbm", "region4"):
        assert bad not in st.top_mnemonics
    assert all(not m.endswith((".", "-")) for m in st.top_mnemonics)


# ============================================================================
# BUG-M05: tpu_context "TPU v6 lite" fallback, donate_argnums, _primary_bundle,
#          and full 13/13 + OOM guard audit of committed aot_v6e_results.json
# ============================================================================

def test_bug_m05_tpu_context_v6_lite_fallback():
    orig_cv = M._ti.chip_version_from_device_kind

    def _legacy_jax010_chip_from_dk(dk: str):
        # Simulate older JAX tpu_info where only "TPU v6 lite" is recognized for v6e.
        if dk == "TPU v6e":
            return None
        return orig_cv(dk)

    M._ti.chip_version_from_device_kind = _legacy_jax010_chip_from_dk
    try:
        with tpu_context("v6e") as info:
            assert info.generation == 6
            assert M._ti.get_device_kind() == "TPU v6 lite"
    finally:
        M._ti.chip_version_from_device_kind = orig_cv


def test_bug_m05_aot_v6e_donate_argnums_and_primary_bundle():
    import re

    aot6 = _load_py_module("aot_compile_v6e_test", VALIDATE / "aot_compile_v6e.py")

    expected_donate = {
        "v6e.kv_page_write": (2,),
        "v6e.kv_page_write[unused_input_warn]": (2,),
        "v6e.update_kv_cache_dma": (2,),
        "v6e.gmm[with_existing_out]": (3,),
        "v6e.gmm[quant_midrun_reset]": (4,),
    }
    for label, exp in expected_donate.items():
        spec = PS.get_spec(label)
        donated, mosaic_names = aot6._derive_alias_info(spec["fn"], spec["args"], target="v6e")
        assert donated == exp, f"{label}: got donate_argnums={donated}, expected {exp}"
        assert len(mosaic_names) >= 1

    # Synthetic regression: _primary_bundle picks the Pallas Mosaic kernel even when
    # XLA emits much larger copy.3.* / fusion / reduce-window / TLP thunks.
    synth_bundles = [
        {"llo_file": "100-TLP-73-final_bundles.txt", "mxu_ops": 0, "eup_ops": 0, "num_bundles": 318},
        {"llo_file": "101-copy.3-66-final_bundles.txt", "mxu_ops": 0, "eup_ops": 0, "num_bundles": 338},
        {"llo_file": "102-pad_add_fusion-66-final_bundles.txt", "mxu_ops": 0, "eup_ops": 0, "num_bundles": 200},
        {"llo_file": "103-reduce-window.7-66-final_bundles.txt", "mxu_ops": 0, "eup_ops": 0, "num_bundles": 150},
        {"llo_file": "104-v6e_kv_page_write.1-71-final_bundles.txt", "mxu_ops": 0, "eup_ops": 0, "num_bundles": 66},
    ]
    picked = aot6._primary_bundle(
        synth_bundles,
        kernel_name="v6e.kv_page_write",
        mosaic_names=["v6e_kv_page_write"],
    )
    assert picked is not None and picked["llo_file"] == "104-v6e_kv_page_write.1-71-final_bundles.txt"

    # Full audit of committed validate/aot_v6e_out/aot_v6e_results.json (real libtpu v6e compilation).
    data_path = VALIDATE / "aot_v6e_out" / "aot_v6e_results.json"
    data = json.loads(data_path.read_text(encoding="utf-8"))
    kernels = data["kernels"]
    assert len(kernels) == 14

    # 1) Scoped VMEM guard: fails at 64 MiB default, succeeds at 96 MiB (<= 128 MiB physical v6e VMEM).
    oom_64 = kernels["v6e.vmem_overflow_guard@64MiB"]
    ok_96 = kernels["v6e.vmem_overflow_guard@96MiB"]
    assert oom_64["ok"] is False and oom_64["vmem_kib"] == 65536
    assert "CompileTimeScopedVmemOom" in oom_64["error"] or "RESOURCE_EXHAUSTED" in oom_64["error"]
    assert ok_96["ok"] is True and ok_96["vmem_kib"] == 98304

    # 2) All 13/13 compiled workloads: mxu0_ops + mxu1_ops <= mxu_ops, clean top_mnemonics, non-empty mosaic_names.
    compiled_keys = [k for k in kernels if k != "v6e.vmem_overflow_guard@64MiB"]
    assert len(compiled_keys) == 13
    for k in compiled_keys:
        res = kernels[k]
        assert res["ok"] is True, f"{k} failed compilation: {res}"
        assert isinstance(res.get("mosaic_names"), list) and len(res["mosaic_names"]) >= 1, f"{k}: empty mosaic_names"
        expected_d = list(expected_donate.get(k, ()))
        assert res["donate_argnums"] == expected_d, f"{k}: donate_argnums={res['donate_argnums']} != {expected_d}"
        if expected_d:
            m_alias = re.search(r"alias_size_in_bytes=(\d+)", res.get("memory_analysis", ""))
            assert m_alias is not None and int(m_alias.group(1)) > 0, (
                f"{k}: expected alias_size_in_bytes > 0 in {res.get('memory_analysis')!r}"
            )
        bundles = res["llo_bundles"]
        assert len(bundles) >= 1
        for b in [*bundles, res["primary_llo"]]:
            assert b["mxu0_ops"] + b["mxu1_ops"] <= b["mxu_ops"], (
                f"{k} ({b['llo_file']}): mxu0_ops({b['mxu0_ops']}) + mxu1_ops({b['mxu1_ops']}) > mxu_ops({b['mxu_ops']})"
            )
            for mnem in b["top_mnemonics"]:
                assert not mnem.endswith((".", "-")), f"{k} ({b['llo_file']}): trailing punctuation in {mnem!r}"
                assert mnem != "compiler" and not mnem.startswith(("compiler-", "compiler_", "compiler.")), (
                    f"{k} ({b['llo_file']}): bogus compiler pseudo-op {mnem!r}"
                )
                assert not mnem.startswith("inlined_call"), (
                    f"{k} ({b['llo_file']}): bogus ABI pseudo-op {mnem!r}"
                )

    # 3) _primary_bundle picks the real Pallas kernel over copy.* / *fusion* / TLP on committed JSON.
    for label, expected_stem in (
        ("v6e.kv_page_write", "v6e_kv_page_write.1"),
        ("v6e.kv_page_write[unused_input_warn]", "v6e_kv_page_write_warn.1"),
        ("v6e.update_kv_cache_dma", "v6e_update_kv_cache_dma.1"),
        ("v6e.gmm[with_existing_out]", "v6e_gmm_with_existing_out.1"),
        ("v6e.gmm[quant_midrun_reset]", "v6e_gmm_quant_midrun_reset.1"),
    ):
        res = kernels[label]
        prim = aot6._primary_bundle(
            res["llo_bundles"],
            kernel_name=label,
            mosaic_names=res["mosaic_names"],
        )
        assert prim is not None
        assert expected_stem in prim["llo_file"], f"{label}: picked {prim['llo_file']!r}"
        assert expected_stem in res["primary_llo"]["llo_file"]

    # 4) Verify unused_input_warn's extra redundant VMEM input DMA is exposed in primary_llo.
    prim_base = kernels["v6e.kv_page_write"]["primary_llo"]
    prim_warn = kernels["v6e.kv_page_write[unused_input_warn]"]["primary_llo"]
    assert prim_warn["dma_starts"] == prim_base["dma_starts"] + 1
    assert prim_warn["num_bundles"] > prim_base["num_bundles"]


# ============================================================================
# BUG-M06 & BUG-M09: aot_compile_v7x uses collect_llo_summaries & handles tuned_block_sizes
# ============================================================================

def test_bug_m06_and_m09_aot_compile_v7x_static_and_stub(tmp_path):
    src_path = VALIDATE / "aot_compile_v7x.py"
    source = src_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    # Confirm collect_llo_summaries is imported and parse_final_bundles / *final*.txt glob are gone.
    assert "collect_llo_summaries" in source
    assert "parse_final_bundles" not in source
    assert "*final*.txt" not in source
    assert "tuned_block_sizes.py" in source
    assert any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "collect_llo_summaries" for n in ast.walk(tree))

    # Confirm collect_llo_summaries ignores utilization tables instead of parsing them as bundles.
    bf = tmp_path / "100-v7x_k.1-71-final_bundles.txt"
    uf = tmp_path / "100-v7x_k.1-69-final_hlo-static-per-bundle-utilization.txt"
    bf.write_text("0x0 : { vmatmul.mxu0 %v0 ;; shalt }\n", encoding="utf-8")
    uf.write_text(
        "MXU, EUP, XLU, VALU, VPOP, VLOAD, VLOAD:FILL, VSTORE, VSTORE:SPILL\n"
        "== UTILIZATION:\n"
        "1 0 0 0 0 0 0 0 0\n",
        encoding="utf-8",
    )
    summaries = collect_llo_summaries("v7x_k", tmp_path, seen=set())
    assert len(summaries) == 1
    assert summaries[0].llo_kind == "final_bundles"
    assert summaries[0].mxu_ops == 1

    # Confirm aot_compile_v7x.stub links parent attributes and __path__.
    aot7 = _load_py_module("aot_compile_v7x_test", src_path)
    pkg_name = "_test_aot7_pkg.sub.leaf"
    try:
        aot7.stub(pkg_name, answer=42)
        import _test_aot7_pkg  # type: ignore
        assert hasattr(_test_aot7_pkg, "__path__")
        assert _test_aot7_pkg.sub.leaf.answer == 42
    finally:
        for k in list(sys.modules):
            if k == "_test_aot7_pkg" or k.startswith("_test_aot7_pkg."):
                sys.modules.pop(k, None)
