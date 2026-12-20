"""Regression tests for Level A, Level C, Loader, Interp, Z3Dom, and SymDom bugs.

Covers every bug ID owned by Static Verifier Core:
  BUG-M08, BUG-A01..A09, BUG-M07 (obligations.py), BUG-C01..C08.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np
import pytest
import sympy as sp
import z3

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "frontend"), str(ROOT / "examples")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import portable_v6e_suite as PS  # noqa: E402
from tpuverify.extract import extract  # noqa: E402
from tpuverify.interp import Arr, Interp, Ref, Unresolved  # noqa: E402
from tpuverify.level_c import (  # noqa: E402
    Roles,
    _hbm_block_reader,
    check_gmm_step,
    check_kimi_attn_res,
    check_qk_norm_rope,
    check_scores,
    check_single_step_attn,
    check_skip,
    check_step,
)
from tpuverify.loader import load_file, stub_module  # noqa: E402
from tpuverify.obligations import (  # noqa: E402
    Ctx,
    _covers_full,
    _static_slice_box,
    check_kernel,
)
from tpuverify.symdom import SymDom, SymMax, SymMin  # noqa: E402
from tpuverify.z3dom import Z3Dom, _real_lit  # noqa: E402

S = jax.ShapeDtypeStruct


def _by(results):
    return {r.name: r for r in results}


# ============================================================================
# BUG-M08: loader.py
# ============================================================================

def test_bug_m08_loader_hierarchy_and_cleanup(tmp_path):
    added_before = set(sys.modules)
    try:
        stub_module("pltest_pkg_m08.sub.leaf", x=42)
        import pltest_pkg_m08
        from pltest_pkg_m08 import sub
        import pltest_pkg_m08.sub.leaf

        assert hasattr(pltest_pkg_m08, "__path__")
        assert hasattr(sub, "__path__")
        assert pltest_pkg_m08.sub.leaf.x == 42

        with pytest.raises(ImportError):
            load_file("pltest_missing_m08_ext", str(tmp_path / "does_not_exist.xyz"))
        with pytest.raises(FileNotFoundError):
            load_file("pltest_missing_m08_py", str(tmp_path / "does_not_exist.py"))
        assert "pltest_missing_m08_py" not in sys.modules

        bad_file = tmp_path / "bad_mod.py"
        bad_file.write_text("X = 1\nraise RuntimeError('boom')\n", encoding="utf-8")
        with pytest.raises(RuntimeError, match="boom"):
            load_file("pltest_bad_m08", str(bad_file))
        assert "pltest_bad_m08" not in sys.modules
    finally:
        for k in list(sys.modules):
            if k not in added_before and k.startswith("pltest_"):
                sys.modules.pop(k, None)


# ============================================================================
# BUG-A01: mid-run reset after prior read
# ============================================================================

def test_bug_a01_midrun_reset_after_prior_read():
    def buggy(x):
        def k(xr, or_):
            i = pl.program_id(0)

            @pl.when(i == 0)
            def _init():
                or_[...] = jnp.zeros_like(or_)

            or_[...] = or_[...] + xr[...]

            @pl.when(i == 2)
            def _wipe():
                or_[...] = jnp.zeros_like(or_)

        return pl.pallas_call(
            k, out_shape=S((8, 128), jnp.float32), grid=(4,),
            in_specs=[pl.BlockSpec((8, 128), lambda i: (0, 0))],
            out_specs=pl.BlockSpec((8, 128), lambda i: (0, 0)),
        )(x)

    mdl = extract(buggy, S((8, 128), jnp.float32), name="a01_buggy")[0]
    by = _by(check_kernel(mdl))
    assert by["init-at-start[out0]"].status == "PROVED"
    assert by["no-midrun-reset[out0]"].status == "FAILED"
    assert by["no-midrun-reset[out0]"].cex["grid"] == [2]


# ============================================================================
# BUG-A02: chained/squeezed NDIndexer & branch-scoped written_boxes
# ============================================================================

def test_bug_a02_chained_squeezed_ndindexer():
    def buggy(x):
        def k(xr, or_):
            or_.at[0].at[0:1][...] = xr[0, 0:1]
            or_[...] = or_[...] + 1.0

        return pl.pallas_call(
            k, out_shape=S((1, 128), jnp.float32), grid=(1,),
            in_specs=[pl.BlockSpec((1, 128), lambda i: (0, 0))],
            out_specs=pl.BlockSpec((1, 128), lambda i: (0, 0)),
        )(x)

    mdl = extract(buggy, S((1, 128), jnp.float32), name="a02_buggy")[0]
    by = _by(check_kernel(mdl))
    assert by["init-at-start[out0]"].status == "FAILED"

    # Directly verify _static_slice_box & _covers_full on the chained swap eqn
    swaps = [e for e in mdl.body.eqns if e.primitive.name == "swap"]
    sw0 = swaps[0]
    assert _covers_full(sw0.invars[0].aval, sw0.invars[2:], sw0.params["tree"]) is False
    assert _static_slice_box(sw0.invars[0].aval, sw0.invars[2:], sw0.params["tree"]) == ((0, 1), (0, 1))

    # Branch-scoped written_boxes: write-then-read inside @pl.when(i == 0) is NOT a stale read
    def branch_good(x):
        def k(xr, or_):
            i = pl.program_id(0)

            @pl.when(i == 0)
            def _init_and_use():
                or_[...] = jnp.zeros_like(or_)
                or_[...] = or_[...] + xr[...]

            @pl.when(i != 0)
            def _acc():
                or_[...] = or_[...] + xr[...]

        return pl.pallas_call(
            k, out_shape=S((8, 128), jnp.float32), grid=(2,),
            in_specs=[pl.BlockSpec((8, 128), lambda i: (0, 0))],
            out_specs=pl.BlockSpec((8, 128), lambda i: (0, 0)),
        )(x)

    mg = extract(branch_good, S((8, 128), jnp.float32), name="a02_branch_good")[0]
    byg = _by(check_kernel(mg))
    assert byg["init-at-start[out0]"].status == "PROVED"


# ============================================================================
# BUG-A03: partial / unwaited dma_start
# ============================================================================

def test_bug_a03_dma_partial_and_unwaited():
    def partial_dma(x):
        def k(xh, oh, scr, sem):
            rd = pltpu.make_async_copy(xh.at[0:8, :], scr.at[0:8, :], sem)
            rd.start()
            rd.wait()
            oh[...] = scr[...]

        return pl.pallas_call(
            k, out_shape=S((128, 128), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0, grid=(1,),
                in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
                out_specs=pl.BlockSpec((128, 128), lambda i: (0, 0)),
                scratch_shapes=[pltpu.VMEM((128, 128), jnp.float32), pltpu.SemaphoreType.DMA],
            ),
        )(x)

    m_part = extract(partial_dma, S((128, 128), jnp.float32), name="a03_partial")[0]
    by_part = _by(check_kernel(m_part))
    assert by_part["init-at-start[scratch0]"].status == "FAILED"

    def unwaited_dma(x):
        def k(xh, oh, scr, sem):
            rd = pltpu.make_async_copy(xh, scr, sem)
            rd.start()
            oh[...] = scr[...]
            rd.wait()

        return pl.pallas_call(
            k, out_shape=S((128, 128), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0, grid=(1,),
                in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
                out_specs=pl.BlockSpec((128, 128), lambda i: (0, 0)),
                scratch_shapes=[pltpu.VMEM((128, 128), jnp.float32), pltpu.SemaphoreType.DMA],
            ),
        )(x)

    m_unw = extract(unwaited_dma, S((128, 128), jnp.float32), name="a03_unwaited")[0]
    by_unw = _by(check_kernel(m_unw))
    assert by_unw["init-at-start[scratch0]"].status == "FAILED"


# ============================================================================
# BUG-A04: dynamic DMA OOB, dead HBM write, write-gated coverage
# ============================================================================

def test_bug_a04_dynamic_dma_oob_and_coverage():
    def oob_dma(dst_pages, new_kv, kv_cache):
        def k(dst_ref, src_hbm, kv_in_hbm, kv_out_hbm, stage_vmem, rd_sem, wr_sem):
            del kv_in_hbm
            i = pl.program_id(0)
            dst = dst_ref[i]
            rd = pltpu.make_async_copy(src_hbm.at[i + 99999, :, :, :], stage_vmem, rd_sem)
            rd.start()
            rd.wait()
            wr = pltpu.make_async_copy(stage_vmem, kv_out_hbm.at[dst + 99999, :, :, :], wr_sem)
            wr.start()
            wr.wait()

        return pl.pallas_call(
            k, out_shape=S(kv_cache.shape, kv_cache.dtype),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1, grid=(8,),
                in_specs=[pl.BlockSpec(memory_space=pl.ANY), pl.BlockSpec(memory_space=pl.ANY)],
                out_specs=pl.BlockSpec(memory_space=pl.ANY),
                scratch_shapes=[
                    pltpu.VMEM((16, 8, 128), new_kv.dtype),
                    pltpu.SemaphoreType.DMA,
                    pltpu.SemaphoreType.DMA,
                ],
            ),
            input_output_aliases={2: 0},
        )(dst_pages, new_kv, kv_cache)

    m_oob = extract(
        oob_dma,
        S((8,), jnp.int32),
        S((8, 16, 8, 128), jnp.bfloat16),
        S((64, 16, 8, 128), jnp.bfloat16),
        name="a04_oob_dma",
    )[0]
    by_oob = _by(check_kernel(m_oob))
    assert by_oob["dma-bounds"].status == "FAILED"

    def dead_hbm_write(x):
        def k(xh, oh, scr, sem):
            @pl.when(jnp.bool_(False))
            def _never():
                wr = pltpu.make_async_copy(xh, oh, sem)
                wr.start()
                wr.wait()
            del scr

        return pl.pallas_call(
            k, out_shape=S((128, 128), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0, grid=(1,),
                in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
                out_specs=pl.BlockSpec(memory_space=pl.ANY),
                scratch_shapes=[pltpu.VMEM((128, 128), jnp.float32), pltpu.SemaphoreType.DMA],
            ),
        )(x)

    m_dead = extract(dead_hbm_write, S((128, 128), jnp.float32), name="a04_dead_hbm")[0]
    by_dead = _by(check_kernel(m_dead))
    assert by_dead["write-at-end[out0]"].status == "FAILED"
    assert by_dead["coverage[out0]"].status == "FAILED"

    def partial_cov(x):
        def k(xr, or_):
            @pl.when(pl.program_id(0) == 0)
            def _only0():
                or_[...] = xr[...]

        return pl.pallas_call(
            k, out_shape=S((16, 128), jnp.float32), grid=(2,),
            in_specs=[pl.BlockSpec((8, 128), lambda i: (i, 0))],
            out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
        )(x)

    m_cov = extract(partial_cov, S((16, 128), jnp.float32), name="a04_partial_cov")[0]
    by_cov = _by(check_kernel(m_cov))
    assert by_cov["coverage[out0]"].status == "FAILED"
    assert by_cov["coverage[out0]"].cex["block"] == [1, 0]


# ============================================================================
# BUG-A05: BoundedSlice trailing OOB, Element overlap & pad_lo, alias RW race
# ============================================================================

def test_bug_a05_bounded_slice_element_and_alias_race():
    def bs_oob(x):
        def k(xr, or_):
            del xr
            or_[...] = jnp.zeros_like(or_)

        return pl.pallas_call(
            k, out_shape=S((256, 512), jnp.float32), grid=(2,),
            in_specs=[pl.BlockSpec((pl.BoundedSlice(128), 128), lambda i: (pl.ds(i * 16, i + 1), 99999))],
            out_specs=pl.BlockSpec((128, 512), lambda i: (i, 0)),
        )(x)

    m_bs = extract(bs_oob, S((256, 512), jnp.float32), name="a05_bs_oob")[0]
    by_bs = _by(check_kernel(m_bs))
    assert by_bs["in-bounds[in0]"].status == "FAILED"

    def elem_race(x):
        def k(xr, or_):
            or_[...] = xr[...]

        return pl.pallas_call(
            k, out_shape=S((256, 128), jnp.float32), grid=(2,),
            in_specs=[pl.BlockSpec((pl.Element(128), 128), lambda i: (i * 64, 0))],
            out_specs=pl.BlockSpec((pl.Element(128), 128), lambda i: (i * 64, 0)),
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        )(x)

    m_er = extract(elem_race, S((256, 128), jnp.float32), name="a05_elem_race")[0]
    by_er = _by(check_kernel(m_er))
    assert by_er["parallel-race[out0]"].status == "FAILED"

    def elem_pad_lo(x, start_off):
        def k(xr, or_):
            or_[...] = xr[...]

        return pl.pallas_call(
            k, out_shape=S((128, 128), jnp.float32), grid=(1,),
            in_specs=[pl.BlockSpec((pl.Element(128, (4, 0)), 128), lambda i: (start_off, 0))],
            out_specs=pl.BlockSpec((128, 128), lambda i: (0, 0)),
        )(x)

    m_ok = extract(lambda x: elem_pad_lo(x, -2), S((128, 128), jnp.float32), name="a05_pad_ok")[0]
    assert _by(check_kernel(m_ok))["in-bounds[in0]"].status == "PROVED"
    m_bad = extract(lambda x: elem_pad_lo(x, -5), S((128, 128), jnp.float32), name="a05_pad_bad")[0]
    assert _by(check_kernel(m_bad))["in-bounds[in0]"].status == "FAILED"

    def elem_too_big(x):
        def k(xr, or_):
            del xr
            or_[...] = jnp.zeros_like(or_)

        return pl.pallas_call(
            k, out_shape=S((128, 128), jnp.float32), grid=(1,),
            in_specs=[pl.BlockSpec((pl.Element(256), 128), lambda i: (0, 0))],
            out_specs=pl.BlockSpec((128, 128), lambda i: (0, 0)),
        )(x)

    m_big = extract(elem_too_big, S((128, 128), jnp.float32), name="a05_elem_big")[0]
    assert _by(check_kernel(m_big))["in-bounds[in0]"].status == "FAILED"

    # Cross-core input_output_aliases read-write race: core i writes block i while reading block 1 - i
    def alias_rw_race(x):
        def k(xr, or_):
            or_[...] = xr[...]

        return pl.pallas_call(
            k, out_shape=S((16, 128), jnp.float32), grid=(2,),
            in_specs=[pl.BlockSpec((8, 128), lambda i: (1 - i, 0))],
            out_specs=pl.BlockSpec((8, 128), lambda i: (i, 0)),
            input_output_aliases={0: 0},
            compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        )(x)

    m_ar = extract(alias_rw_race, S((16, 128), jnp.float32), name="a05_alias_rw")[0]
    assert _by(check_kernel(m_ar))["parallel-race[out0]"].status == "FAILED"


# ============================================================================
# BUG-A06: scalar-prefetch OOB reads in body (0D & vector)
# ============================================================================

def test_bug_a06_prefetch_body_oob():
    def pf_scalar_oob(pf, x):
        def k(pfr, xr, or_):
            or_[...] = xr[...] + pfr[99999].astype(jnp.float32)

        return pl.pallas_call(
            k, out_shape=S((8, 128), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1, grid=(1,),
                in_specs=[pl.BlockSpec((8, 128), lambda i, p: (0, 0))],
                out_specs=pl.BlockSpec((8, 128), lambda i, p: (0, 0)),
            ),
        )(pf, x)

    m1 = extract(pf_scalar_oob, S((4,), jnp.int32), S((8, 128), jnp.float32), name="a06_pf_scalar")[0]
    assert _by(check_kernel(m1))["prefetch-bounds[0]"].status == "FAILED"

    def pf_vec_oob(pf, x):
        def k(pfr, xr, or_):
            i = pl.program_id(0)
            v = pfr[pl.ds(i + 2, 4)]
            or_[...] = xr[...] + jnp.sum(v).astype(jnp.float32)

        return pl.pallas_call(
            k, out_shape=S((8, 128), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1, grid=(1,),
                in_specs=[pl.BlockSpec((8, 128), lambda i, p: (0, 0))],
                out_specs=pl.BlockSpec((8, 128), lambda i, p: (0, 0)),
            ),
        )(pf, x)

    m2 = extract(pf_vec_oob, S((4,), jnp.int32), S((8, 128), jnp.float32), name="a06_pf_vec")[0]
    assert _by(check_kernel(m2))["prefetch-bounds[0]"].status == "FAILED"


# ============================================================================
# BUG-A07: while cond_nconsts shift, 0-trip while/scan, run_scoped uninit
# ============================================================================

def test_bug_a07_while_scan0_and_run_scoped():
    def while_uninit_scr(x):
        def k(xr, or_, scr):
            ub = lax.convert_element_type(pl.program_id(0) + 1, jnp.int32)

            def cond_f(i):
                return i < ub

            def body_f(i):
                or_[...] = xr[...] + scr[...]
                return i + 1

            lax.while_loop(cond_f, body_f, 0)

        return pl.pallas_call(
            k, out_shape=S((8, 128), jnp.float32), grid=(1,),
            in_specs=[pl.BlockSpec((8, 128), lambda i: (0, 0))],
            out_specs=pl.BlockSpec((8, 128), lambda i: (0, 0)),
            scratch_shapes=[pltpu.VMEM((8, 128), jnp.float32)],
        )(x)

    mw = extract(while_uninit_scr, S((8, 128), jnp.float32), name="a07_while")[0]
    byw = _by(check_kernel(mw))
    assert byw["init-at-start[scratch0]"].status == "FAILED"
    assert byw["write-at-end[out0]"].status == "FAILED"

    def scan0_unwritten(x):
        def k(xr, or_):
            def step(carry, _):
                or_[...] = xr[...]
                return carry, None

            lax.scan(step, 0, None, length=0)

        return pl.pallas_call(
            k, out_shape=S((8, 128), jnp.float32), grid=(1,),
            in_specs=[pl.BlockSpec((8, 128), lambda i: (0, 0))],
            out_specs=pl.BlockSpec((8, 128), lambda i: (0, 0)),
        )(x)

    ms0 = extract(scan0_unwritten, S((8, 128), jnp.float32), name="a07_scan0")[0]
    assert _by(check_kernel(ms0))["write-at-end[out0]"].status == "FAILED"

    def scoped_uninit(x):
        def k(xr, or_):
            def inner(scr):
                or_[...] = xr[...] + scr[...]

            pl.run_scoped(inner, pltpu.VMEM((8, 128), jnp.float32))

        return pl.pallas_call(
            k, out_shape=S((8, 128), jnp.float32), grid=(1,),
            in_specs=[pl.BlockSpec((8, 128), lambda i: (0, 0))],
            out_specs=pl.BlockSpec((8, 128), lambda i: (0, 0)),
        )(x)

    msc = extract(scoped_uninit, S((8, 128), jnp.float32), name="a07_scoped")[0]
    assert _by(check_kernel(msc))["init-at-start[scoped0]"].status == "FAILED"

    # Interp initializes run_scoped VMEM refs with fresh garbage symbols (NOT 0)
    dom = SymDom()
    refs = [
        Ref("x", Arr((8, 128), lambda idx: sp.Symbol(f"x_{idx[0]}_{idx[1]}", real=True), np.float32)),
        Ref("o", Arr((8, 128), lambda idx: sp.Integer(0), np.float32)),
    ]
    Interp(dom, program_ids=(0,)).run(msc.body, refs)
    out00 = refs[1].contents.at((0, 0))
    assert any(str(sym).startswith("uninit_") for sym in out00.free_symbols)


# ============================================================================
# BUG-A08: dynamic grid >= 0 and 4D scratch mid-run reset
# ============================================================================

def test_bug_a08_dyn_grid_zero_and_4d_scratch_reset():
    # Dynamic grid dimension 0 allowed in Ctx.dyn_bounds
    def dyn_gmm(n, x):
        return pl.pallas_call(
            lambda xr, or_: or_.__setitem__(Ellipsis, xr[...]),
            out_shape=S((16, 128), jnp.float32),
            grid=(n,),
            in_specs=[pl.BlockSpec((8, 128), lambda i: (0, 0))],
            out_specs=pl.BlockSpec((8, 128), lambda i: (0, 0)),
        )(x)

    md = extract(dyn_gmm, S((), jnp.int32), S((16, 128), jnp.float32), name="a08_dyn0")[0]
    ctx = Ctx(md)
    s = z3.Solver()
    s.add(*ctx.dyn_bounds, ctx.G[0] == 0)
    assert s.check() == z3.sat
    assert _by(check_kernel(md))["coverage[out0]"].status == "FAILED"

    # 4D grid with scalar prefetch + accumulating output + scratch flushed at (b_i==1 & k_i==1)
    # but mistakenly reset at k_i==0 (missing b_i==0) -> must FAIL no-midrun-reset[scratch0]!
    def scr_4d_bug(pf, x):
        def k(pfr, xr, or_, scr):
            del pfr
            b_i = pl.program_id(2)
            k_i = pl.program_id(3)

            @pl.when(k_i == 0)
            def _reset():
                scr[...] = jnp.zeros_like(scr)

            scr[...] = scr[...] + xr[...]

            @pl.when((b_i == 1) & (k_i == 1))
            def _flush():
                or_[...] = or_[...] + scr[...]

            @pl.when((b_i == 0) & (k_i == 0))
            def _init_o():
                or_[...] = jnp.zeros_like(or_)

        return pl.pallas_call(
            k, out_shape=S((16, 128), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=1, grid=(2, 2, 2, 2),
                in_specs=[pl.BlockSpec((8, 128), lambda n, g, b, k_, pfr: (g, 0))],
                out_specs=pl.BlockSpec((8, 128), lambda n, g, b, k_, pfr: (g, 0)),
                scratch_shapes=[pltpu.VMEM((8, 128), jnp.float32)],
            ),
        )(pf, x)

    m4 = extract(scr_4d_bug, S((2,), jnp.int32), S((16, 128), jnp.float32), name="a08_4d_scr")[0]
    by4 = _by(check_kernel(m4))
    assert by4["no-midrun-reset[scratch0]"].status == "FAILED"


# ============================================================================
# BUG-A09: path/loop/semaphore-identity termination check
# ============================================================================

def test_bug_a09_termination_semaphore_balance():
    def cond_unbalanced(x):
        def k(xh, oh, scr, sem):
            rd = pltpu.make_async_copy(xh, scr, sem)
            lax.cond(pl.program_id(0) == 0, lambda: rd.start(), lambda: rd.wait())
            oh[...] = scr[...]

        return pl.pallas_call(
            k, out_shape=S((128, 128), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0, grid=(1,),
                in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
                out_specs=pl.BlockSpec((128, 128), lambda i: (0, 0)),
                scratch_shapes=[pltpu.VMEM((128, 128), jnp.float32), pltpu.SemaphoreType.DMA],
            ),
        )(x)

    mc = extract(cond_unbalanced, S((128, 128), jnp.float32), name="a09_cond")[0]
    assert _by(check_kernel(mc))["termination"].status == "FAILED"

    def scan_unbalanced(x):
        def k(xh, oh, scr, sem):
            rd = pltpu.make_async_copy(xh, scr, sem)

            def step(c, _):
                rd.start()
                return c, None

            lax.scan(step, 0, None, length=4)
            rd.wait()
            oh[...] = scr[...]

        return pl.pallas_call(
            k, out_shape=S((128, 128), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0, grid=(1,),
                in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
                out_specs=pl.BlockSpec((128, 128), lambda i: (0, 0)),
                scratch_shapes=[pltpu.VMEM((128, 128), jnp.float32), pltpu.SemaphoreType.DMA],
            ),
        )(x)

    msc = extract(scan_unbalanced, S((128, 128), jnp.float32), name="a09_scan")[0]
    assert _by(check_kernel(msc))["termination"].status == "FAILED"

    def sem_mismatch(x):
        def k(xh, oh, scr, sem_a, sem_b):
            pltpu.make_async_copy(xh, scr, sem_a).start()
            pltpu.make_async_copy(xh, scr, sem_b).wait()
            oh[...] = scr[...]

        return pl.pallas_call(
            k, out_shape=S((128, 128), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0, grid=(1,),
                in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
                out_specs=pl.BlockSpec((128, 128), lambda i: (0, 0)),
                scratch_shapes=[
                    pltpu.VMEM((128, 128), jnp.float32),
                    pltpu.SemaphoreType.DMA,
                    pltpu.SemaphoreType.DMA,
                ],
            ),
        )(x)

    mm = extract(sem_mismatch, S((128, 128), jnp.float32), name="a09_mismatch")[0]
    assert _by(check_kernel(mm))["termination"].status == "FAILED"

    def while_plus_unbalanced(x):
        def k(xh, oh, scr, sem):
            ub = lax.convert_element_type(pl.program_id(0) + 1, jnp.int32)
            lax.while_loop(lambda i: i < ub, lambda i: i + 1, 0)
            pltpu.make_async_copy(xh, scr, sem).start()
            oh[...] = scr[...]

        return pl.pallas_call(
            k, out_shape=S((128, 128), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0, grid=(1,),
                in_specs=[pl.BlockSpec(memory_space=pl.ANY)],
                out_specs=pl.BlockSpec((128, 128), lambda i: (0, 0)),
                scratch_shapes=[pltpu.VMEM((128, 128), jnp.float32), pltpu.SemaphoreType.DMA],
            ),
        )(x)

    mw = extract(while_plus_unbalanced, S((128, 128), jnp.float32), name="a09_while_unbal")[0]
    assert _by(check_kernel(mw))["termination"].status == "FAILED"


# ============================================================================
# BUG-M07: obligations.py subkernel index bounds
# ============================================================================

def test_bug_m07_obligations_k_idx_out_of_range():
    spec = PS.spec_qk_norm_rope()
    mdl = extract(spec["fn"], *spec["args"], name="m07_test#5", arg_names=spec["names"], target="v6e")[0]
    by = _by(check_kernel(mdl, fn_args=(spec["fn"], spec["args"]), target="v6e"))
    assert by["v6e-mosaic-lower"].status == "FAILED"
    assert "out of range" in by["v6e-mosaic-lower"].detail


# ============================================================================
# BUG-C01: SymMax vs SymMin & jnp.minimum online softmax bug
# ============================================================================

def test_bug_c01_symdom_max_vs_min_and_flash_minimum():
    a, b = sp.Symbol("a", real=True), sp.Symbol("b", real=True)
    assert SymMax(a, b) != SymMin(a, b)
    assert SymMax(b, SymMax(a, b)) == SymMax(a, b)

    bq, bk, dh = 8, 8, 8
    F32_MASK = PS.F32_MASK

    def bad_min_attn(q, k, v):
        def body(qr, kr, vr, or_, ms, ls, os_):
            kvi = pl.program_id(1)

            @pl.when(kvi == 0)
            def _init():
                ms[...] = jnp.full(ms.shape, F32_MASK, jnp.float32)
                ls[...] = jnp.zeros(ls.shape, jnp.float32)
                os_[...] = jnp.zeros(os_.shape, jnp.float32)

            s = lax.dot_general(qr[...], kr[...], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32) * 0.125
            mc = lax.broadcast_in_dim(jnp.max(s, axis=-1), (bq, 8), (0,))
            mn = jnp.minimum(ms[...], mc)  # BUG!
            p = jnp.exp(s - mn)
            lc = lax.broadcast_in_dim(jnp.sum(p, axis=-1), (bq, 8), (0,))
            alpha = jnp.exp(ms[...] - mn)
            ln = alpha * ls[...] + lc
            pv = lax.dot_general(p, vr[...].astype(jnp.float32), (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
            ms[...] = mn
            ls[...] = ln
            os_[...] = (alpha * ls[...] * os_[...] + pv) / ln
            or_[...] = os_[...]

        return pl.pallas_call(
            body, out_shape=S((bq, dh), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0, grid=(1, 2),
                in_specs=[
                    pl.BlockSpec((bq, dh), lambda q_, k_: (0, 0)),
                    pl.BlockSpec((bk, dh), lambda q_, k_: (k_, 0)),
                    pl.BlockSpec((bk, dh), lambda q_, k_: (k_, 0)),
                ],
                out_specs=pl.BlockSpec((bq, dh), lambda q_, k_: (0, 0)),
                scratch_shapes=[
                    pltpu.VMEM((bq, 8), jnp.float32),
                    pltpu.VMEM((bq, 8), jnp.float32),
                    pltpu.VMEM((bq, dh), jnp.float32),
                ],
            ),
        )(q, k, v)

    mdl = extract(bad_min_attn, S((bq, dh), jnp.bfloat16), S((2 * bk, dh), jnp.bfloat16), S((2 * bk, dh), jnp.bfloat16), name="c01_min")[0]
    roles = Roles(
        m=("scratch", 0), l=("scratch", 1), acc=("scratch", 2), v=2,
        m_at=lambda r, ln: (r, ln), acc_at=lambda r, c: (r, c),
        v_global=lambda pids, idx: (pids[1] * bk + idx[0], idx[1]),
        v_local=lambda j, c: (j, c), score_shape=(bq, bk),
        rows=(0, bq - 1), cols=(0, dh - 1), lanes=8, out=0, out_at=lambda r, c: (r, c),
    )
    res = check_step(mdl, roles, (0, 1))
    assert res[0].status == "FAILED"


# ============================================================================
# BUG-C02: corner spot-checks eliminated (Q heads 1&2, GMM col 7 & index map, flash lane/row/col)
# ============================================================================

def test_bug_c02_full_coverage_qkr_and_gmm():
    num_q, num_kv, hd, bm = 4, 2, 128, 128
    qk_cols = (num_q + num_kv) * hd

    def broken_qkr(qkv, cs, qw, kw):
        def k(qkv_ref, cs_ref, qw_ref, kw_ref, qo_ref, ko_ref):
            qkv_f32 = qkv_ref[...].astype(jnp.float32)
            cs_f32 = cs_ref[...].astype(jnp.float32)
            qw_f32 = qw_ref[...].astype(jnp.float32)
            kw_f32 = kw_ref[...].astype(jnp.float32)
            half = hd // 2
            c, s = cs_f32[:, :half], cs_f32[:, half:]
            qs = []
            for h in range(num_q):
                if h in (1, 2):
                    qs.append(jnp.zeros((bm, hd), jnp.float32))
                else:
                    xh = qkv_f32[:, h * hd : (h + 1) * hd]
                    rstd = lax.rsqrt(jnp.mean(xh * xh, axis=-1, keepdims=True) + 1e-6)
                    xn = xh * rstd * qw_f32[None, :]
                    x1, x2 = xn[:, :half], xn[:, half:]
                    qs.append(jnp.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1))
            qo_ref[...] = jnp.concatenate(qs, axis=-1).astype(qo_ref.dtype)
            ks = []
            for h in range(num_kv):
                b = num_q * hd + h * hd
                xh = qkv_f32[:, b : b + hd]
                rstd = lax.rsqrt(jnp.mean(xh * xh, axis=-1, keepdims=True) + 1e-6)
                xn = xh * rstd * kw_f32[None, :]
                x1, x2 = xn[:, :half], xn[:, half:]
                ks.append(jnp.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1))
            ko_ref[...] = jnp.concatenate(ks, axis=-1).astype(ko_ref.dtype)

        return pl.pallas_call(
            k, out_shape=[S((bm, num_q * hd), jnp.bfloat16), S((bm, num_kv * hd), jnp.bfloat16)],
            grid=(1,),
            in_specs=[
                pl.BlockSpec((bm, qk_cols), lambda i: (i, 0)),
                pl.BlockSpec((bm, hd), lambda i: (i, 0)),
                pl.BlockSpec((hd,), lambda i: (0,)),
                pl.BlockSpec((hd,), lambda i: (0,)),
            ],
            out_specs=[
                pl.BlockSpec((bm, num_q * hd), lambda i: (i, 0)),
                pl.BlockSpec((bm, num_kv * hd), lambda i: (i, 0)),
            ],
        )(qkv, cs, qw, kw)

    mq = extract(
        broken_qkr,
        S((bm, (num_q + 2 * num_kv) * hd), jnp.bfloat16),
        S((bm, hd), jnp.bfloat16),
        S((hd,), jnp.bfloat16),
        S((hd,), jnp.bfloat16),
        name="c02_broken_qkr",
    )[0]
    rq = check_qk_norm_rope(mq, num_q=num_q, num_kv=num_kv, hd=hd, eps=1e-6)
    assert rq[0].status == "FAILED"

    # GMM indexing rhs by mtid instead of gid must fail check_gmm_step
    tm = tk = tn = 128
    def broken_gmm_rhs(lhs, rhs, gs, ex):
        go, gid, mtid, goff, na = PS.make_gmm_metadata(gs, 256, tm)

        def k(go_r, gid_r, mtid_r, goff_r, l_r, r_r, e_r, o_r, a_r):
            g_i = pl.program_id(1)
            k_i = pl.program_id(2)
            group_id = gid_r[g_i] - goff_r[0]
            m_tile = mtid_r[g_i]
            prev = jnp.maximum(g_i - 1, 0)
            ft = (g_i == 0) | (mtid_r[g_i] != mtid_r[prev])

            @pl.when(k_i == 0)
            def _z():
                a_r[...] = jnp.zeros_like(a_r)

            @pl.when((k_i == 0) & ft)
            def _i():
                o_r[...] = e_r[...]

            a_r[...] = a_r[...] + lax.dot_general(l_r[...], r_r[...], (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)

            @pl.when(k_i == 1)
            def _s():
                rows = m_tile * tm + lax.broadcasted_iota(jnp.int32, (tm, tn), 0)
                mask = (rows >= go_r[group_id]) & (rows < go_r[group_id + 1])
                o_r[...] = jnp.where(mask, a_r[...], o_r[...])

        return pl.pallas_call(
            k, out_shape=S((256, 256), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=4, grid=(2, na, 2),
                in_specs=[
                    pl.BlockSpec((tm, tk), lambda n, g, kk, go, gid, mtid, goff: (mtid[g], kk)),
                    # BUG: mtid[g] instead of gid[g]
                    pl.BlockSpec((None, tk, tn), lambda n, g, kk, go, gid, mtid, goff: (mtid[g], kk, n)),
                    pl.BlockSpec((tm, tn), lambda n, g, kk, go, gid, mtid, goff: (mtid[g], n)),
                ],
                out_specs=pl.BlockSpec((tm, tn), lambda n, g, kk, go, gid, mtid, goff: (mtid[g], n)),
                scratch_shapes=[pltpu.VMEM((tm, tn), jnp.float32)],
            ),
        )(go, gid, mtid, goff, lhs, rhs, ex)

    mg = extract(
        broken_gmm_rhs,
        S((256, 256), jnp.bfloat16),
        S((4, 256, 256), jnp.bfloat16),
        S((4,), jnp.int32),
        S((256, 256), jnp.float32),
        name="c02_broken_gmm",
    )[0]
    rg = check_gmm_step(mg, tm=tm, tk=tk, tn=tn)
    assert all(r.status == "FAILED" for r in rg)


# ============================================================================
# BUG-C03: kimi_attn_res checks full formula & all dead bank entries
# ============================================================================

def test_bug_c03_kimi_attn_res_rejects_zero_and_dead_bank():
    tokens, nvb, num_blocks, hidden = 2, 2, 4, 8

    def zero_kimi(pa, pb, bank, cw, nw):
        def k(pa_r, pb_r, bk_r, cw_r, nw_r, out_r, pref_r):
            del bk_r, cw_r, nw_r
            pref_r[...] = pa_r[...] + pb_r[...]
            out_r[...] = jnp.zeros_like(out_r)

        return pl.pallas_call(
            k, out_shape=[S((tokens, hidden), jnp.float32), S((tokens, hidden), jnp.float32)],
            grid=(1,),
            in_specs=[
                pl.BlockSpec((tokens, hidden), lambda i: (0, 0)),
                pl.BlockSpec((tokens, hidden), lambda i: (0, 0)),
                pl.BlockSpec((tokens, num_blocks, hidden), lambda i: (0, 0, 0)),
                pl.BlockSpec((1, hidden), lambda i: (0, 0)),
                pl.BlockSpec((1, hidden), lambda i: (0, 0)),
            ],
            out_specs=[
                pl.BlockSpec((tokens, hidden), lambda i: (0, 0)),
                pl.BlockSpec((tokens, hidden), lambda i: (0, 0)),
            ],
        )(pa, pb, bank, cw, nw)

    m0 = extract(
        zero_kimi,
        S((tokens, hidden), jnp.float32), S((tokens, hidden), jnp.float32),
        S((tokens, num_blocks, hidden), jnp.float32),
        S((1, hidden), jnp.float32), S((1, hidden), jnp.float32),
        name="c03_zero",
    )[0]
    r0 = _by(check_kimi_attn_res(m0, tokens=tokens, nvb=nvb, num_blocks=num_blocks, hidden=hidden))
    assert r0["C:prefix-add"].status == "PROVED"
    assert r0["C:bank-mixture"].status == "FAILED"

    def good_kimi(pa, pb, bank, cw, nw):
        def k(pa_r, pb_r, bk_r, cw_r, nw_r, out_r, pref_r):
            pref = pa_r[...] + pb_r[...]
            pref_r[...] = pref
            live = jnp.concatenate([bk_r[:, :nvb, :], pref[:, None, :]], axis=1)
            rstd_k = lax.rsqrt(jnp.mean(live * live, axis=-1, keepdims=True) + 1e-6)
            scores = jnp.sum(live * rstd_k * cw_r[...][None, :, :], axis=-1)
            m = jnp.max(scores, axis=-1, keepdims=True)
            w = jnp.exp(scores - m)
            mix = jnp.sum(w[:, :, None] * live, axis=1) / jnp.sum(w, axis=-1, keepdims=True)
            rstd_o = lax.rsqrt(jnp.mean(mix * mix, axis=-1, keepdims=True) + 1e-6)
            out_r[...] = mix * rstd_o * nw_r[...]

        return pl.pallas_call(
            k, out_shape=[S((tokens, hidden), jnp.float32), S((tokens, hidden), jnp.float32)],
            grid=(1,),
            in_specs=[
                pl.BlockSpec((tokens, hidden), lambda i: (0, 0)),
                pl.BlockSpec((tokens, hidden), lambda i: (0, 0)),
                pl.BlockSpec((tokens, num_blocks, hidden), lambda i: (0, 0, 0)),
                pl.BlockSpec((1, hidden), lambda i: (0, 0)),
                pl.BlockSpec((1, hidden), lambda i: (0, 0)),
            ],
            out_specs=[
                pl.BlockSpec((tokens, hidden), lambda i: (0, 0)),
                pl.BlockSpec((tokens, hidden), lambda i: (0, 0)),
            ],
        )(pa, pb, bank, cw, nw)

    mg = extract(
        good_kimi,
        S((tokens, hidden), jnp.float32), S((tokens, hidden), jnp.float32),
        S((tokens, num_blocks, hidden), jnp.float32),
        S((1, hidden), jnp.float32), S((1, hidden), jnp.float32),
        name="c03_good",
    )[0]
    rg = _by(check_kimi_attn_res(mg, tokens=tokens, nvb=nvb, num_blocks=num_blocks, hidden=hidden))
    assert rg["C:prefix-add"].status == "PROVED"
    assert rg["C:bank-mixture"].status == "PROVED"


# ============================================================================
# BUG-C04 & BUG-C07: exp2_online_softmax, single-step attn, final=True junk check
# ============================================================================

def test_bug_c04_and_c07_exp2_single_step_and_final():
    s_e2 = PS.spec_exp2_online_softmax()
    m_e2 = extract(s_e2["fn"], *s_e2["args"], name=s_e2["label"], arg_names=s_e2["names"], target="v6e")[0]
    bq, bk, dh = 128, 128, 128
    e2_roles = Roles(
        m=("scratch", 0), l=("scratch", 1), acc=("scratch", 2), v=2,
        m_at=lambda r, ln: (0, 0, r, ln), acc_at=lambda r, c: (0, 0, r, c),
        v_global=lambda pids, idx: (f"b{pids[0]}h{pids[1]}r{pids[3] * bk + idx[2]}", idx[3]),
        v_local=lambda j, c: (0, 0, j, c),
        score_shape=(bq, bk), rows=(0, bq - 1), cols=(0, dh - 1), lanes=128,
        out=0, out_at=lambda r, c: (0, 0, r, c),
        lse_out=1, lse_at=lambda r, ln: (0, 0, r, ln),
    )
    assert check_step(m_e2, e2_roles, (0, 1, 3, 0), init=True, base="exp2", unnormalized_acc=True)[0].status == "PROVED"
    assert check_step(m_e2, e2_roles, (0, 1, 3, 1), base="exp2", unnormalized_acc=True)[0].status == "PROVED"
    assert check_step(m_e2, e2_roles, (0, 1, 3, 3), final=True, base="exp2", unnormalized_acc=True)[0].status == "PROVED"
    # BUG-C07: final=True on non-final step MUST fail due to unwritten junk output!
    r_junk = check_step(m_e2, e2_roles, (0, 1, 3, 1), final=True, base="exp2", unnormalized_acc=True)[0]
    assert r_junk.status == "FAILED"
    assert "junk" in r_junk.detail

    s_ss = PS.spec_flash_single_step()
    m_ss = extract(s_ss["fn"], *s_ss["args"], name=s_ss["label"], arg_names=s_ss["names"], target="v6e")[0]
    r_ss = check_single_step_attn(m_ss, score_shape=(128, 1024), dh=128, scale=0.125)
    assert all(r.status == "PROVED" for r in r_ss), r_ss

    # BUG-C07 on flash_attn[causal,multi-block]
    s_mb = PS.spec_flash_causal_multiblock()
    m_mb = extract(s_mb["fn"], *s_mb["args"], name=s_mb["label"], arg_names=s_mb["names"], target="v6e")[0]
    assert check_step(m_mb, PS.flash_roles(128, 128, 128), (0, 1, 3, 1), final=True)[0].status == "FAILED"
    assert check_step(m_mb, PS.flash_roles(128, 128, 128), (0, 1, 3, 3), final=True)[0].status == "PROVED"


# ============================================================================
# BUG-C05 & BUG-C06: check_skip empty/multi cuts, check_scores all branches & clamping
# ============================================================================

def test_bug_c05_and_c06_skip_and_all_branches():
    s_mb = PS.spec_flash_causal_multiblock()
    m_mb = extract(s_mb["fn"], *s_mb["args"], name=s_mb["label"], arg_names=s_mb["names"], target="v6e")[0]
    ctx = Ctx(m_mb)
    p = ctx.point("p")
    r_empty = check_skip(
        m_mb, [], ctx, p, z3.BoolVal(True),
        lambda _c, _p, gi, gj: gj <= gi, lambda gp: (gp[2] * 128, gp[3] * 128), (128, 128),
    )
    assert r_empty.status == "UNKNOWN"

    # Multiple cuts: disjunction of cuts[0] and cuts[1]
    cuts = [(0, None, [p[3] == 0], None), (1, None, [p[3] == 1], None)]
    assert check_skip(
        m_mb, cuts, ctx, p, z3.And(p[2] == 0, p[3] <= 1),
        lambda _c, _p, gi, gj: z3.BoolVal(True), lambda gp: (0, 0), (128, 128),
    ).status == "PROVED"
    assert check_skip(
        m_mb, cuts, ctx, p, z3.And(p[2] == 0, p[3] <= 2),
        lambda _c, _p, gi, gj: z3.BoolVal(True), lambda gp: (0, 0), (128, 128),
    ).status == "FAILED"

    # BUG-C06: shorter branch contains a score bug (+ 1.0) -> check_scores MUST catch it!
    def two_branch(q, k):
        def body(qr, kr, or_):
            qi = pl.program_id(0)

            def long_good():
                s = lax.dot_general(qr[...], kr[...], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                s = s * 0.5
                s = s + 0.0
                return jnp.max(s, axis=-1, keepdims=True)

            def short_buggy():
                s = lax.dot_general(qr[...], kr[...], (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
                return jnp.max(s * 0.5 + 1.0, axis=-1, keepdims=True)

            or_[...] = jnp.broadcast_to(lax.cond(qi == 0, long_good, short_buggy), or_.shape)

        return pl.pallas_call(
            body, out_shape=S((16, 8), jnp.float32), grid=(2,),
            in_specs=[
                pl.BlockSpec((8, 8), lambda i: (i, 0)),
                pl.BlockSpec((8, 8), lambda i: (0, 0)),
            ],
            out_specs=pl.BlockSpec((8, 8), lambda i: (i, 0)),
        )(q, k)

    mb = extract(two_branch, S((16, 8), jnp.float32), S((8, 8), jnp.float32), name="c06_2br", arg_names=("q", "k", "o"))[0]

    def spec(ctx_, p_, t, i, j, ufs):
        Q, K = ufs["q"], ufs["k"]
        return z3.Sum([Q(p_[0] * 8 + i, e) * K(j, e) for e in range(8)]) * z3.RealVal("0.5")

    rsc, *_ = check_scores(mb, spec, (8, 8), None, {"q": 1, "k": 1})
    assert any(r.status == "FAILED" for r in rsc)

    # Z3Dom eq_index JAX switch clamping
    dom = Z3Dom("clamp_t")
    v = z3.Int("idx")
    assert z3.Solver().check(dom.eq_index(v, 0, 3) != (v <= 0)) == z3.unsat
    assert z3.Solver().check(dom.eq_index(v, 1, 3) != (v == 1)) == z3.unsat
    assert z3.Solver().check(dom.eq_index(v, 2, 3) != (v >= 2)) == z3.unsat


# ============================================================================
# BUG-C08: Interp._swap symbolic reads, Z3Dom literals/ops, reshape/concat, 3/4-tuple dims
# ============================================================================

def test_bug_c08_interp_and_z3dom_fixes():
    # _real_lit rejects non-finite floats
    for bad in (float("inf"), float("-inf"), float("nan")):
        with pytest.raises(Unresolved):
            _real_lit(bad)

    dom = Z3Dom("c08")
    x = z3.Real("x")
    # integer_pow negative exponent
    inv_x = dom.op("integer_pow", [x, -1], "float", None)
    s = z3.Solver()
    s.add(x != 0, inv_x != z3.RealVal(1) / x)
    assert s.check() == z3.unsat
    assert z3.is_rational_value(z3.simplify(dom.op("integer_pow", [x, 0], "float", None)))

    # xor & shift ops do not raise sort mismatch
    ia, ib = z3.Int("ia"), z3.Int("ib")
    ba, bb = z3.Bool("ba"), z3.Bool("bb")
    assert dom.op("xor", [ba, bb], "bool", None).sort() == z3.BoolSort()
    assert dom.op("xor", [ia, ib], "int", None).sort() == z3.IntSort()
    for op_nm in ("shift_left", "shift_right_logical", "shift_right_arithmetic"):
        assert dom.op(op_nm, [ia, z3.IntVal(2)], "int", None).sort() == z3.IntSort()
        assert dom.op(op_nm, [ia, ib], "int", None).sort() == z3.IntSort()

    # Symbolic Z3 Interp._swap read
    def partial_swap(x_):
        def k(xr, or_):
            or_[0:4, :] = xr[0:4, :]

        return pl.pallas_call(
            k, out_shape=S((8, 4), jnp.float32), grid=(1,),
            in_specs=[pl.BlockSpec((8, 4), lambda i: (0, 0))],
            out_specs=pl.BlockSpec((8, 4), lambda i: (0, 0)),
        )(x_)

    msw = extract(partial_swap, S((8, 4), jnp.float32), name="c08_swap")[0]
    xf = z3.Function("xf", z3.IntSort(), z3.IntSort(), z3.RealSort())
    of = z3.Function("of", z3.IntSort(), z3.IntSort(), z3.RealSort())
    refs = [
        Ref("x", Arr((8, 4), lambda idx: xf(*idx), np.float32)),
        Ref("o", Arr((8, 4), lambda idx: of(*idx), np.float32)),
    ]
    Interp(dom, program_ids=(0,)).run(msw.body, refs)
    ti, tj = z3.Int("ti"), z3.Int("tj")
    sym_val = refs[1].contents.at((ti, tj))
    sw = z3.Solver()
    sw.add(0 <= ti, ti < 4, 0 <= tj, tj < 4, sym_val != xf(ti, tj))
    assert sw.check() == z3.unsat
    sw2 = z3.Solver()
    sw2.add(4 <= ti, ti < 8, 0 <= tj, tj < 4, sym_val != of(ti, tj))
    assert sw2.check() == z3.unsat

    # Symbolic Z3 reshape (with dimensions) and concatenate
    def reshape_concat(a_, b_):
        r = lax.reshape(a_, (4, 2), dimensions=(1, 0))
        return jnp.concatenate([r, b_], axis=0)

    jrc = jax.make_jaxpr(reshape_concat)(S((2, 4), jnp.float32), S((2, 2), jnp.float32))
    af = z3.Function("af", z3.IntSort(), z3.IntSort(), z3.RealSort())
    bf = z3.Function("bf", z3.IntSort(), z3.IntSort(), z3.RealSort())
    out_rc = Interp(dom).run(
        jrc,
        [Arr((2, 4), lambda idx: af(*idx), np.float32), Arr((2, 2), lambda idx: bf(*idx), np.float32)],
    )[0]
    ri, ci = z3.Int("ri"), z3.Int("ci")
    got_rc = out_rc.at((ri, ci))
    sc = z3.Solver()
    sc.add(0 <= ri, ri < 4, 0 <= ci, ci < 2, got_rc != af(ci, ri))
    assert sc.check() == z3.unsat
    sc2 = z3.Solver()
    sc2.add(4 <= ri, ri < 6, 0 <= ci, ci < 2, got_rc != bf(ri - 4, ci))
    assert sc2.check() == z3.unsat

    # _hbm_block_reader supports 3-tuple and 4-tuple element dims with bidx[d] + loc
    class _FakeBlock:
        def __init__(self, dims):
            self.dims = dims

    uf = z3.Function("el_hbm", z3.IntSort(), z3.IntSort(), z3.RealSort())
    f3 = _hbm_block_reader(_FakeBlock((("element", 128, 4), ("blocked", 128))), [z3.IntVal(7), z3.IntVal(2)], uf)
    f4 = _hbm_block_reader(_FakeBlock((("element", 128, 2, 4), ("blocked", 128))), [z3.IntVal(7), z3.IntVal(2)], uf)
    assert z3.simplify(f3((z3.IntVal(3), z3.IntVal(5)))).eq(uf(z3.IntVal(10), z3.IntVal(261)))
    assert z3.simplify(f4((z3.IntVal(3), z3.IntVal(5)))).eq(uf(z3.IntVal(10), z3.IntVal(261)))
