"""100% portable, self-contained TPU v6e Pallas kernel verification suite.

Zero external repository dependencies (`sglang-torchtpu`, `sglang-jax`, `maxtext`
are NOT required). Every kernel is a real, executable JAX/Pallas TPU kernel
compatible with `jax 0.12.0.1` + `libtpu 0.0.50` that can be:
  1. Formally verified on any CPU host (Levels A, B, C, D + Lean 4 certificates),
  2. Compiled offline (AOT) to real TPU v6e Final LLO via `libtpu` (`validate/aot_compile_v6e.py`),
  3. Executed and validated on real TPU `v6e-1` / `v6e-8` hardware (`validate/tpu_validate_v6e.py`).

Suite inventory (positive PROVED kernels + negative bug/limit tests):
  1. `v6e.kv_page_write`                      — clean scatter overwrite (`memory_space=pl.ANY` alias)
     `v6e.kv_page_write[unused_input_warn]`   — variant with VMEM input BlockSpec (`WARN: unused-input`)
  2. `v6e.qk_norm_rope`                       — per-head RMSNorm + NeoX RoPE on packed QKV, V untouched
  3. `v6e.flash_attn[single-step]`            — single-step dense FlashAttention (bf16 PV cast)
     `v6e.flash_attn[causal,multi-block]`     — multi-block causal FlashAttention (f32 online softmax)
  4. `v6e.flash_attn[causal,odd_block_q=129]` — NEGATIVE BUG: `C:skip-sound` FAILED (drops row 128, col 128)
  5. `v6e.flash_attn[causal,ab_oob]`          — NEGATIVE BUG: `in-bounds[ab]` FAILED (next_i=2 >= 2)
  6. `v6e.ragged_mqa[requires_len>=256]`      — PROVED ragged MQA under `256 <= lengths[b] <= seq`
     `v6e.ragged_mqa[weak_requires_len>=0]`   — NEGATIVE BUG: `in-bounds[k]/[v]` FAILED at block index -1
  7. `v6e.gmm[with_existing_out]`             — PROVED grouped matmul (Level A + C + D)
     `v6e.gmm[no_existing_out]`               — NEGATIVE BUG: `init-at-start[out]` stale VMEM leak
     `v6e.gmm[quant_midrun_reset]`            — NEGATIVE BUG: `no-midrun-reset[out]` mid-run wipe
  8. `v6e.update_kv_cache_dma`                — explicit `pl.ANY` HBM DMA staging (`make_async_copy`)
  9. `v6e.exp2_online_softmax`                — hardware EUP `exp2` + `LOG2E` causal online softmax
 10. `v6e.vmem_overflow_guard`                — NEGATIVE LIMIT: 80 MiB VMEM (>64 MiB scoped, <=96/128 MiB)
"""
from __future__ import annotations

from fractions import Fraction as Fr
import math
import os
import sys
from typing import Any

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np

try:
    import z3
except ImportError:  # air-gapped TPU VM executing kernels without Z3 installed
    z3 = None  # type: ignore[assignment]

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if os.path.join(ROOT, "frontend") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "frontend"))

try:
    from tpuverify.level_c import Roles  # noqa: E402
    from tpuverify.z3dom import _real_lit  # noqa: E402
except ImportError:
    Roles = None  # type: ignore[assignment]
    _real_lit = None  # type: ignore[assignment]

F32_MASK = -0.7 * float(np.finfo(np.float32).max)
LOG2E = float(1.0 / math.log(2.0))
V6E_SUBLANES = 8
V6E_LANES = 128


def S(shape: tuple[int, ...], dt: Any) -> jax.ShapeDtypeStruct:
    return jax.ShapeDtypeStruct(shape, dt)


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _dot_fp32(a, b, dims):
    # On TPU v6e, Precision.DEFAULT lowers to 1-pass BF16 MXU (truncating f32 operands to bf16).
    # Pass Precision.HIGHEST whenever either operand is float32 so f32 matmuls preserve f32 precision.
    prec = (
        lax.Precision.HIGHEST
        if (a.dtype == jnp.float32 or b.dtype == jnp.float32)
        else lax.Precision.DEFAULT
    )
    return lax.dot_general(
        a,
        b,
        dimension_numbers=(dims, ((), ())),
        precision=prec,
        preferred_element_type=jnp.float32,
    )


# ============================================================================
# 1. v6e.kv_page_write (clean `pl.ANY` alias + optional `unused-input` variant)
# ============================================================================

def kv_page_write_fn(
    page_ids,
    new_pages,
    kv_cache,
    *,
    unused_input_warn: bool = False,
    interpret: bool = False,
):
    """Scatter-write `new_pages[i]` into `kv_cache[page_ids[i]]`."""
    n_pages = int(page_ids.shape[0])
    page_shape = tuple(int(d) for d in new_pages.shape[1:])

    def _kernel(pids_ref, src_ref, kv_in_ref, kv_out_ref):
        del pids_ref, kv_in_ref
        kv_out_ref[...] = src_ref[...]

    kv_in_spec = (
        pl.BlockSpec((None, *page_shape), lambda i, p: (p[i], 0, 0, 0))
        if unused_input_warn
        else pl.BlockSpec(memory_space=pl.ANY)
    )
    return pl.pallas_call(
        _kernel,
        out_shape=S(kv_cache.shape, kv_cache.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(n_pages,),
            in_specs=[
                pl.BlockSpec((None, *page_shape), lambda i, p: (i, 0, 0, 0)),
                kv_in_spec,
            ],
            out_specs=pl.BlockSpec((None, *page_shape), lambda i, p: (p[i], 0, 0, 0)),
        ),
        input_output_aliases={2: 0},
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        interpret=interpret,
        name="v6e_kv_page_write_warn" if unused_input_warn else "v6e_kv_page_write",
    )(page_ids, new_pages, kv_cache)


def spec_kv_page_write(
    n_pages: int = 16,
    num_blocks: int = 4096,
    page: tuple[int, int, int] = (16, 8, 128),
    unused_input_warn: bool = False,
) -> dict[str, Any]:
    args = (
        S((n_pages,), jnp.int32),
        S((n_pages, *page), jnp.bfloat16),
        S((num_blocks, *page), jnp.bfloat16),
    )

    def requires(ctx):
        return ctx.pf_values(0, lambda i, v: z3.And(0 <= v, v < num_blocks))

    label = "v6e.kv_page_write[unused_input_warn]" if unused_input_warn else "v6e.kv_page_write"
    return {
        "label": label,
        "fn": lambda p, src, kv: kv_page_write_fn(p, src, kv, unused_input_warn=unused_input_warn),
        "args": args,
        "names": ("pages", "kv", "kv_out"),
        "requires": requires,
        "spec_tol": Fr(0),
        "category": "warn" if unused_input_warn else "positive",
        "expected_status": "WARN" if unused_input_warn else "PROVED",
        "aot_eligible": True,
        "description": (
            "KV page scatter with redundant VMEM input DMA (triggers WARN unused-input[kv])"
            if unused_input_warn
            else "Clean KV page scatter overwrite using memory_space=pl.ANY alias (Lean overwrite_is_scatter)"
        ),
    }


# ============================================================================
# 2. v6e.qk_norm_rope (per-head RMSNorm + NeoX RoPE on packed QKV, V untouched)
# ============================================================================

def qk_norm_rope_fn(
    qkv,
    cos_sin,
    q_w,
    k_w,
    *,
    num_q: int = 4,
    num_kv: int = 2,
    hd: int = 128,
    bm: int = 128,
    eps: float = 1e-6,
    interpret: bool = False,
):
    """Per-head RMSNorm + NeoX RoPE on packed QKV `[tokens, (num_q + 2*num_kv)*hd]`.

    The input `BlockSpec` only maps columns `[0, (num_q + num_kv)*hd)`, leaving the
    trailing V columns untouched in HBM (Lean `RoPERMSNorm.qkv_v_slice_disjoint`).
    Compatible with `jax 0.12.0.1` + `libtpu 0.0.50` without `_gather_lowering_rule`.
    """
    tokens = int(qkv.shape[0])
    half = hd // 2
    qk_cols = (num_q + num_kv) * hd

    def _kernel(qkv_ref, cs_ref, qw_ref, kw_ref, qo_ref, ko_ref):
        qkv_f32 = qkv_ref[...].astype(jnp.float32)
        cs_f32 = cs_ref[...].astype(jnp.float32)
        qw_f32 = qw_ref[...].astype(jnp.float32)
        kw_f32 = kw_ref[...].astype(jnp.float32)
        c = cs_f32[:, :half]
        s = cs_f32[:, half:]

        q_heads = []
        for h in range(num_q):
            xh = qkv_f32[:, h * hd : (h + 1) * hd]
            rstd = lax.rsqrt(jnp.mean(xh * xh, axis=-1, keepdims=True) + eps)
            xn = xh * rstd * qw_f32[None, :]
            x1, x2 = xn[:, :half], xn[:, half:]
            q_heads.append(jnp.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1))
        qo_ref[...] = jnp.concatenate(q_heads, axis=-1).astype(qo_ref.dtype)

        k_heads = []
        for h in range(num_kv):
            base = num_q * hd + h * hd
            xh = qkv_f32[:, base : base + hd]
            rstd = lax.rsqrt(jnp.mean(xh * xh, axis=-1, keepdims=True) + eps)
            xn = xh * rstd * kw_f32[None, :]
            x1, x2 = xn[:, :half], xn[:, half:]
            k_heads.append(jnp.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1))
        ko_ref[...] = jnp.concatenate(k_heads, axis=-1).astype(ko_ref.dtype)

    return pl.pallas_call(
        _kernel,
        out_shape=[
            S((tokens, num_q * hd), jnp.bfloat16),
            S((tokens, num_kv * hd), jnp.bfloat16),
        ],
        grid=(tokens // bm,),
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
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="v6e_qk_norm_rope",
    )(qkv, cos_sin, q_w, k_w)


def spec_qk_norm_rope(
    tokens: int = 512,
    num_q: int = 4,
    num_kv: int = 2,
    hd: int = 128,
    bm: int = 128,
    eps: float = 1e-6,
) -> dict[str, Any]:
    args = (
        S((tokens, (num_q + 2 * num_kv) * hd), jnp.bfloat16),
        S((tokens, hd), jnp.bfloat16),
        S((hd,), jnp.bfloat16),
        S((hd,), jnp.bfloat16),
    )
    return {
        "label": "v6e.qk_norm_rope",
        "fn": lambda qkv, cs, qw, kw: qk_norm_rope_fn(
            qkv, cs, qw, kw, num_q=num_q, num_kv=num_kv, hd=hd, bm=bm, eps=eps
        ),
        "args": args,
        "names": ("qkv", "cos_sin", "q_w", "k_w", "q_out", "k_out"),
        "requires": None,
        "spec_tol": Fr(1, 25),
        "category": "positive",
        "expected_status": "PROVED",
        "aot_eligible": True,
        "params": dict(tokens=tokens, num_q=num_q, num_kv=num_kv, hd=hd, bm=bm, eps=eps),
        "description": "Per-head RMSNorm + NeoX RoPE on packed QKV (|qkv|<=1, |w|<=1, |cos_sin|<=1, rms>=1/2); V slice untouched (Levels A/C/D)",
    }


# ============================================================================
# 3-5. v6e.flash_attn (single-step, causal multi-block, odd_block_q=129, ab_oob)
# ============================================================================

def flash_attn_fn(
    q,
    k,
    v,
    ab=None,
    *,
    causal: bool = True,
    block_q: int = 128,
    block_k: int = 128,
    sm_scale: float = 0.125,
    ab_oob_bug: bool = False,
    interpret: bool = False,
):
    """Pallas FlashAttention for TPU v6e.

    - Single-step path (`kv_len == block_k` and `not causal` and `ab is None`):
      computes softmax in f32, casts weights `p` to bf16 before PV matmul.
    - Multi-block path: online softmax in f32 scratch refs `(m_scr, l_scr, acc_scr)`
      with causal tile skipping `(q_i + 1) * block_q - 1 > kv_i * block_k`.
    - When `ab_oob_bug=True`, `ab_index_map` speculatively advances `q_i + 1` on
      skipped upper-triangular steps without clamping to `grid_q - 1`, triggering
      Level A `in-bounds[ab]` failure when `q_len` is not a multiple of `block_q`.
    """
    b, h, q_len, dh = (int(x) for x in q.shape)
    kv_len = int(k.shape[2])
    grid_q = _cdiv(q_len, block_q)
    grid_kv = _cdiv(kv_len, block_k)

    # Single-step dense FlashAttention (e.g. vision attention, 1 KV block)
    if grid_kv == 1 and not causal and ab is None:
        def _single_kernel(q_ref, k_ref, v_ref, o_ref):
            qt = q_ref[0, 0]
            kt = k_ref[0, 0]
            vt = v_ref[0, 0]
            s = _dot_fp32(qt, kt, ((1,), (1,))) * sm_scale
            m = jnp.max(s, axis=-1, keepdims=True)
            p = jnp.exp(s - m)
            l = jnp.sum(p, axis=-1, keepdims=True)
            p_norm = (p / l).astype(vt.dtype)
            o = _dot_fp32(p_norm, vt, ((1,), (0,)))
            o_ref[0, 0] = o.astype(o_ref.dtype)

        return pl.pallas_call(
            _single_kernel,
            out_shape=S((b, h, q_len, dh), q.dtype),
            grid=(b, h, grid_q),
            in_specs=[
                pl.BlockSpec((1, 1, block_q, dh), lambda bi, hi, qi: (bi, hi, qi, 0)),
                pl.BlockSpec((1, 1, block_k, dh), lambda bi, hi, qi: (bi, hi, 0, 0)),
                pl.BlockSpec((1, 1, block_k, dh), lambda bi, hi, qi: (bi, hi, 0, 0)),
            ],
            out_specs=pl.BlockSpec((1, 1, block_q, dh), lambda bi, hi, qi: (bi, hi, qi, 0)),
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "parallel", "arbitrary")
            ),
            interpret=interpret,
            name="v6e_flash_attn_single_step",
        )(q, k, v)

    # Multi-block online-softmax FlashAttention
    rep_k = block_k // V6E_LANES

    def _body_core(q_ref, k_ref, v_ref, ab_ref, o_ref, m_scr, l_scr, acc_scr):
        q_i = pl.program_id(2)
        kv_i = pl.program_id(3)

        @pl.when(kv_i == 0)
        def _init():
            m_scr[...] = jnp.full(m_scr.shape, F32_MASK, jnp.float32)
            l_scr[...] = jnp.zeros(l_scr.shape, jnp.float32)
            acc_scr[...] = jnp.zeros(acc_scr.shape, jnp.float32)

        def _step():
            qt = q_ref[0, 0]
            kt = k_ref[0, 0]
            vt = v_ref[0, 0].astype(jnp.float32)
            s = _dot_fp32(qt, kt, ((1,), (1,))) * sm_scale
            if ab_ref is not None:
                s = s + ab_ref[0, 0]
            if causal:
                q_pos = q_i * block_q + lax.broadcasted_iota(jnp.int32, (block_q, block_k), 0)
                k_pos = kv_i * block_k + lax.broadcasted_iota(jnp.int32, (block_q, block_k), 1)
                s = jnp.where(k_pos <= q_pos, s, F32_MASK)

            m_prev = m_scr[0, 0]
            l_prev = l_scr[0, 0]
            o_prev = acc_scr[0, 0]
            m_curr = lax.broadcast_in_dim(jnp.max(s, axis=-1), (block_q, V6E_LANES), (0,))
            m_next = jnp.maximum(m_prev, m_curr)
            m_next_k = m_next if rep_k == 1 else jnp.tile(m_next, (1, rep_k))
            p = jnp.exp(s - m_next_k)
            l_curr = lax.broadcast_in_dim(jnp.sum(p, axis=-1), (block_q, V6E_LANES), (0,))
            alpha = jnp.exp(m_prev - m_next)
            l_next = alpha * l_prev + l_curr
            pv = _dot_fp32(p, vt, ((1,), (0,)))
            o_next = (alpha * l_prev * o_prev + pv) / l_next
            m_scr[0, 0] = m_next
            l_scr[0, 0] = l_next
            acc_scr[0, 0] = o_next

        if causal:
            # Strict `>` matches PallasLean.CausalSkip.runs: sound iff gcd(block_q, block_k) > 1
            # (guaranteed when 8|block_q and 8|block_k), unsound when block_q=129, block_k=128
            # (skips (0, 1) dropping row 128, col 128).
            @pl.when((q_i + 1) * block_q - 1 > kv_i * block_k)
            def _guarded():
                _step()
        else:
            _step()

        @pl.when(kv_i == grid_kv - 1)
        def _finish():
            o_ref[0, 0] = acc_scr[0, 0].astype(o_ref.dtype)

    def _ab_index_map(bi, hi, qi, kvi):
        if causal and ab_oob_bug:
            run = (qi + 1) * block_q - 1 > kvi * block_k
            next_q = jnp.where(run, qi, qi + 1)
            next_kv = jnp.where(run, kvi, 0)
            return (bi, hi, next_q, next_kv)
        return (bi, hi, qi, kvi)

    in_specs = [
        pl.BlockSpec((1, 1, block_q, dh), lambda bi, hi, qi, kvi: (bi, hi, qi, 0)),
        pl.BlockSpec((1, 1, block_k, dh), lambda bi, hi, qi, kvi: (bi, hi, kvi, 0)),
        pl.BlockSpec((1, 1, block_k, dh), lambda bi, hi, qi, kvi: (bi, hi, kvi, 0)),
    ]
    call_args = [q, k, v]
    if ab is not None:
        in_specs.append(pl.BlockSpec((1, 1, block_q, block_k), _ab_index_map))
        call_args.append(ab)

        def _kernel_ab(q_ref, k_ref, v_ref, ab_ref, o_ref, m_scr, l_scr, acc_scr):
            _body_core(q_ref, k_ref, v_ref, ab_ref, o_ref, m_scr, l_scr, acc_scr)

        kernel_fn = _kernel_ab
    else:
        def _kernel_no_ab(q_ref, k_ref, v_ref, o_ref, m_scr, l_scr, acc_scr):
            _body_core(q_ref, k_ref, v_ref, None, o_ref, m_scr, l_scr, acc_scr)

        kernel_fn = _kernel_no_ab

    return pl.pallas_call(
        kernel_fn,
        out_shape=S((b, h, q_len, dh), q.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(b, h, grid_q, grid_kv),
            in_specs=in_specs,
            out_specs=pl.BlockSpec((1, 1, block_q, dh), lambda bi, hi, qi, kvi: (bi, hi, qi, 0)),
            scratch_shapes=[
                pltpu.VMEM((1, 1, block_q, V6E_LANES), jnp.float32),
                pltpu.VMEM((1, 1, block_q, V6E_LANES), jnp.float32),
                pltpu.VMEM((1, 1, block_q, dh), jnp.float32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary", "arbitrary")
        ),
        interpret=interpret,
        name="v6e_flash_attn_ab_oob" if ab_oob_bug else f"v6e_flash_attn_bq{block_q}",
    )(*call_args)


def flash_roles(block_q: int = 128, block_k: int = 128, dh: int = 128) -> Roles:
    return Roles(
        m=("scratch", 0),
        l=("scratch", 1),
        acc=("scratch", 2),
        v=2,
        m_at=lambda r, ln: (0, 0, r, ln),
        acc_at=lambda r, c: (0, 0, r, c),
        v_global=lambda pids, idx: (f"b{pids[0]}h{pids[1]}r{pids[3] * block_k + idx[2]}", idx[3]),
        v_local=lambda j, c: (0, 0, j, c),
        score_shape=(block_q, block_k),
        rows=(0, block_q - 1),
        cols=(0, dh - 1),
        lanes=V6E_LANES,
        out=0,
        out_at=lambda r, c: (0, 0, r, c),
    )


def flash_score_spec(
    block_q: int = 128,
    block_k: int = 128,
    dh: int = 128,
    scale: float = 0.125,
    causal: bool = True,
):
    sc = _real_lit(scale)

    def spec(ctx, p, t, i, j, ufs):
        del ctx, t
        Q, K = ufs["q"], ufs["k"]
        gi = p[2] * block_q + i
        gj = p[3] * block_k + j
        dot = z3.Sum([Q(p[0], p[1], gi, e) * K(p[0], p[1], gj, e) for e in range(dh)])
        s = dot * sc
        if not causal:
            return s
        return z3.If(gj <= gi, s, _real_lit(F32_MASK))

    return spec


def spec_flash_single_step(b: int = 1, h: int = 2, seq: int = 1024, dh: int = 128) -> dict[str, Any]:
    args = (
        S((b, h, seq, dh), jnp.bfloat16),
        S((b, h, seq, dh), jnp.bfloat16),
        S((b, h, seq, dh), jnp.bfloat16),
    )
    return {
        "label": "v6e.flash_attn[single-step]",
        "fn": lambda q, k, v: flash_attn_fn(
            q, k, v, causal=False, block_q=128, block_k=seq, sm_scale=0.125
        ),
        "args": args,
        "names": ("q", "k", "v", "o"),
        "requires": None,
        "spec_tol": Fr(1, 100),
        "category": "positive",
        "expected_status": "PROVED",
        "aot_eligible": True,
        "params": dict(b=b, h=h, q_len=seq, kv_len=seq, dh=dh, block_q=128, block_k=seq, scale=0.125),
        "description": "Single-step dense FlashAttention with bf16 PV cast (Levels A + D)",
    }


def spec_flash_causal_multiblock(
    b: int = 1, h: int = 2, q_len: int = 512, kv_len: int = 512, dh: int = 128
) -> dict[str, Any]:
    args = (
        S((b, h, q_len, dh), jnp.bfloat16),
        S((b, h, kv_len, dh), jnp.bfloat16),
        S((b, h, kv_len, dh), jnp.bfloat16),
    )
    return {
        "label": "v6e.flash_attn[causal,multi-block]",
        "fn": lambda q, k, v: flash_attn_fn(
            q, k, v, causal=True, block_q=128, block_k=128, sm_scale=0.125
        ),
        "args": args,
        "names": ("q", "k", "v", "o"),
        "requires": None,
        "spec_tol": Fr(1, 100),
        "category": "positive",
        "expected_status": "PROVED",
        "aot_eligible": True,
        "params": dict(b=b, h=h, q_len=q_len, kv_len=kv_len, dh=dh, block_q=128, block_k=128, scale=0.125),
        "description": "Multi-block causal FlashAttention (block_q=128, block_k=128; Levels A/B/C/D)",
    }


def spec_flash_odd_block_q() -> dict[str, Any]:
    args = (
        S((1, 1, 129, 128), jnp.bfloat16),
        S((1, 1, 256, 128), jnp.bfloat16),
        S((1, 1, 256, 128), jnp.bfloat16),
    )
    return {
        "label": "v6e.flash_attn[causal,odd_block_q=129]",
        "fn": lambda q, k, v: flash_attn_fn(
            q, k, v, causal=True, block_q=129, block_k=128, sm_scale=0.125
        ),
        "args": args,
        "names": ("q", "k", "v", "o"),
        "requires": None,
        "spec_tol": Fr(1, 100),
        "category": "negative_bug",
        "expected_status": "FAILED",
        "expected_failed_obligations": ["C:skip-sound"],
        "aot_eligible": True,
        "params": dict(b=1, h=1, q_len=129, kv_len=256, dh=128, block_q=129, block_k=128, scale=0.125),
        "description": "NEGATIVE BUG: odd block_q=129 fails C:skip-sound (drops row 128, col 128)",
    }


def spec_flash_ab_oob() -> dict[str, Any]:
    args = (
        S((1, 2, 200, 128), jnp.bfloat16),
        S((1, 2, 512, 128), jnp.bfloat16),
        S((1, 2, 512, 128), jnp.bfloat16),
        S((1, 2, 200, 512), jnp.float32),
    )
    return {
        "label": "v6e.flash_attn[causal,ab_oob]",
        "fn": lambda q, k, v, ab: flash_attn_fn(
            q, k, v, ab, causal=True, block_q=128, block_k=128, sm_scale=0.125, ab_oob_bug=True
        ),
        "args": args,
        "names": ("q", "k", "v", "ab", "o"),
        "requires": None,
        "spec_tol": Fr(1, 100),
        "category": "negative_bug",
        "expected_status": "FAILED",
        "expected_failed_obligations": ["in-bounds[ab]"],
        "aot_eligible": False,
        "params": dict(b=1, h=2, q_len=200, kv_len=512, dh=128, block_q=128, block_k=128, scale=0.125),
        "description": "NEGATIVE BUG: speculative ab_index_map advances next_q=2 >= 2 (fails in-bounds[ab])",
    }


# ============================================================================
# 6. v6e.ragged_mqa (PROVED len>=256 vs NEGATIVE weak requires len>=0)
# ============================================================================

def ragged_mqa_fn(q, k, v, lengths, *, block_size: int = 256, interpret: bool = False):
    """Ragged Multi-Query Attention with scalar-prefetch block parking.

    When `lengths[b] < block_size`, `lax.div(length, block_size) - 1 == -1`
    parks K/V block indices at `-1` (OOB), caught statically by Level A
    `in-bounds[k]`/`in-bounds[v]` and halting with a hardware `BoundsCheck` on TPU.
    """
    batch, heads, dh = (int(x) for x in q.shape)
    seq = int(k.shape[1])
    num_blocks = seq // block_size
    rep_k = block_size // V6E_LANES

    def _kv_index_map(b_i, k_i, lengths_ref):
        length = lengths_ref[b_i]
        last_good = lax.div(length, block_size) - 1
        k_blk = jnp.where(k_i * block_size < length, k_i, last_good)
        return (b_i, k_blk, 0)

    def _kernel(lengths_ref, q_ref, k_ref, v_ref, o_ref, m_ref, l_ref):
        b_i = pl.program_id(0)
        k_i = pl.program_id(1)
        length = lengths_ref[b_i]

        @pl.when(k_i == 0)
        def _init():
            o_ref[...] = jnp.zeros(o_ref.shape, jnp.float32)
            m_ref[...] = jnp.full(m_ref.shape, F32_MASK, jnp.float32)
            l_ref[...] = jnp.zeros(l_ref.shape, jnp.float32)

        @pl.when(k_i * block_size < length)
        def _step():
            qt = q_ref[...]
            kt = k_ref[...].astype(jnp.float32)
            vt = v_ref[...].astype(jnp.float32)
            qk = _dot_fp32(qt, kt, ((1,), (1,)))
            k_pos = k_i * block_size + lax.broadcasted_iota(jnp.int32, (heads, block_size), 1)
            qk = jnp.where(k_pos < length, qk, F32_MASK)

            m_prev = m_ref[...]
            l_prev = l_ref[...]
            o_prev = o_ref[...]
            m_curr = lax.broadcast_in_dim(jnp.max(qk, axis=-1), (heads, V6E_LANES), (0,))
            m_next = jnp.maximum(m_prev, m_curr)
            m_curr_k = m_curr if rep_k == 1 else jnp.tile(m_curr, (1, rep_k))
            s = jnp.exp(qk - m_curr_k)
            l_curr = lax.broadcast_in_dim(jnp.sum(s, axis=-1), (heads, V6E_LANES), (0,))
            o_curr = _dot_fp32(s, vt, ((1,), (0,)))
            alpha = jnp.exp(m_prev - m_next)
            beta = jnp.exp(m_curr - m_next)
            l_next = alpha * l_prev + beta * l_curr
            o_next = (alpha * l_prev * o_prev + beta * o_curr) / l_next
            m_ref[...] = m_next
            l_ref[...] = l_next
            o_ref[...] = o_next

    return pl.pallas_call(
        _kernel,
        out_shape=[
            S((batch, heads, dh), jnp.float32),
            S((batch, heads, V6E_LANES), jnp.float32),
            S((batch, heads, V6E_LANES), jnp.float32),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(batch, num_blocks),
            in_specs=[
                pl.BlockSpec((None, heads, dh), lambda b_i, k_i, l: (b_i, 0, 0)),
                pl.BlockSpec((None, block_size, dh), _kv_index_map),
                pl.BlockSpec((None, block_size, dh), _kv_index_map),
            ],
            out_specs=[
                pl.BlockSpec((None, heads, dh), lambda b_i, k_i, l: (b_i, 0, 0)),
                pl.BlockSpec((None, heads, V6E_LANES), lambda b_i, k_i, l: (b_i, 0, 0)),
                pl.BlockSpec((None, heads, V6E_LANES), lambda b_i, k_i, l: (b_i, 0, 0)),
            ],
        ),
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
        interpret=interpret,
        name="v6e_ragged_mqa",
    )(lengths, q, k, v)


def ragged_roles(heads: int = 8, block: int = 256, dh: int = 128) -> Roles:
    return Roles(
        m=("out", 1),
        l=("out", 2),
        acc=("out", 0),
        v=2,
        m_at=lambda r, ln: (r, ln),
        acc_at=lambda r, c: (r, c),
        v_global=lambda pids, idx: (f"b{pids[0]}r{pids[1] * block + idx[0]}", idx[1]),
        v_local=lambda j, c: (j, c),
        score_shape=(heads, block),
        rows=(0, heads - 1),
        cols=(0, dh - 1),
        lanes=V6E_LANES,
    )


def ragged_keep(ctx, p, gi, gj):
    del gi
    return gj < ctx.pf[0][p[0]]


def ragged_score_spec(block: int = 256, dh: int = 128):
    def spec(ctx, p, t, i, j, ufs):
        del t
        Q, K = ufs["q"], ufs["k"]
        gj = p[1] * block + j
        dot = z3.Sum([Q(p[0], i, e) * K(p[0], gj, e) for e in range(dh)])
        return z3.If(ragged_keep(ctx, p, i, gj), dot, _real_lit(F32_MASK))

    return spec


def spec_ragged_mqa(
    batch: int = 8, heads: int = 8, seq: int = 4096, dh: int = 128, block: int = 256, min_len: int = 256
) -> dict[str, Any]:
    args = (
        S((batch, heads, dh), jnp.float32),
        S((batch, seq, dh), jnp.bfloat16),
        S((batch, seq, dh), jnp.bfloat16),
        S((batch,), jnp.int32),
    )

    def requires(ctx):
        return ctx.pf_values(0, lambda i, v: z3.And(min_len <= v, v <= seq))

    is_weak = min_len < block
    label = (
        "v6e.ragged_mqa[weak_requires_len>=0]"
        if is_weak
        else f"v6e.ragged_mqa[requires_len>={min_len}]"
    )
    return {
        "label": label,
        "fn": lambda q, k, v, lengths: ragged_mqa_fn(q, k, v, lengths, block_size=block),
        "args": args,
        "names": ("q", "k", "v", "o", "m", "l"),
        "requires": requires,
        "spec_tol": Fr(1, 1000),
        "category": "negative_bug" if is_weak else "positive",
        "expected_status": "FAILED" if is_weak else "PROVED",
        "expected_failed_obligations": ["in-bounds[k]", "in-bounds[v]"] if is_weak else [],
        "aot_eligible": not is_weak,
        "params": dict(batch=batch, heads=heads, seq=seq, dh=dh, block=block, min_len=min_len),
        "description": (
            "NEGATIVE BUG: weak precondition 0<=len<=seq lets last_good_block=-1 (fails in-bounds[k]/[v])"
            if is_weak
            else "Ragged MQA proved under block_size<=len<=seq (Levels A/B/C/D)"
        ),
    }


# ============================================================================
# 7. v6e.gmm (with_existing_out, no_existing_out bug, quant_midrun_reset bug)
# ============================================================================

def make_gmm_metadata(group_sizes, m_rows: int, tm: int):
    """Build Megablox-style scalar-prefetch tile schedule `(group_offsets, group_ids, m_tile_ids, group_offset, num_active)`."""
    num_groups = int(group_sizes.shape[0])
    m_tiles = m_rows // tm
    max_tiles = m_tiles + num_groups - 1

    group_ends = jnp.cumsum(group_sizes, dtype=jnp.int32)
    group_offsets = jnp.concatenate([jnp.zeros((1,), jnp.int32), group_ends])
    start_tiles = group_offsets[:-1] // tm
    end_tiles = jnp.maximum(group_ends - 1, 0) // tm
    tiles_per_group = jnp.where(group_sizes > 0, end_tiles - start_tiles + 1, 0)
    num_active = jnp.sum(tiles_per_group, dtype=jnp.int32)

    tile_ends = jnp.cumsum(tiles_per_group, dtype=jnp.int32)
    tile_starts = tile_ends - tiles_per_group
    idx = jnp.arange(max_tiles, dtype=jnp.int32)
    group_ids = jnp.minimum(
        jnp.sum(tile_ends[:, None] <= idx[None, :], axis=0, dtype=jnp.int32),
        num_groups - 1,
    )
    m_tile_ids = jnp.minimum(
        start_tiles[group_ids] + (idx - tile_starts[group_ids]),
        m_tiles - 1,
    )
    group_offset = jnp.zeros((1,), jnp.int32)
    return group_offsets, group_ids, m_tile_ids, group_offset, num_active


def gmm_fn(
    lhs,
    rhs,
    group_sizes,
    existing_out=None,
    rhs_scale=None,
    *,
    tiling: tuple[int, int, int] = (128, 128, 128),
    quant_midrun_reset_bug: bool = False,
    interpret: bool = False,
):
    """Grouped Matrix Multiply (Megablox-style) for TPU v6e.

    - `existing_out` provided, `rhs_scale=None`: clean 3D grid `(n_tiles, num_active, k_tiles)`,
      PROVED at Levels A, C (`check_gmm_step`), and D (`gmm_roundoff`).
    - `existing_out=None`: omits `out_ref` initialization before masked select at `k_i == k_tiles - 1`,
      reproducing MaxText Bug 2 (`FAILED: init-at-start[out]` + stale VMEM leak on TPU).
    - `rhs_scale` provided with `num_quant_blocks >= 2` and `quant_midrun_reset_bug=True`:
      4D grid `(n_tiles, num_active, num_quant_blocks, k_tiles_per_blk)` where `_init_out` checks
      `(k_i == 0) & first_time_seeing_out` without `& (b_i == 0)`, reproducing sglang-jax Bug 5
      (`FAILED: no-midrun-reset[out]` + wipes out `b_i = 0` output on TPU).
    """
    m_rows, k_cols = (int(x) for x in lhs.shape)
    num_groups, _, n_cols = (int(x) for x in rhs.shape)
    tm, tk, tn = tiling
    n_tiles = n_cols // tn
    k_tiles = k_cols // tk

    group_offsets, group_ids, m_tile_ids, group_offset, num_active = make_gmm_metadata(
        group_sizes, m_rows, tm
    )

    if rhs_scale is not None:
        num_q_blocks = int(rhs_scale.shape[1])
        k_tiles_per_blk = k_tiles // num_q_blocks

        def _q_kernel(
            go_ref, gid_ref, mtid_ref, goff_ref,
            lhs_ref, rhs_ref, rscale_ref, ex_ref, out_ref, acc_scr,
        ):
            grid_id = pl.program_id(1)
            b_i = pl.program_id(2)
            k_i = pl.program_id(3)
            group_id = gid_ref[grid_id] - goff_ref[0]
            m_tile = mtid_ref[grid_id]
            prev_idx = jnp.maximum(grid_id - 1, 0)
            first_time = (grid_id == 0) | (mtid_ref[grid_id] != mtid_ref[prev_idx])

            @pl.when(k_i == 0)
            def _zero_acc():
                acc_scr[...] = jnp.zeros(acc_scr.shape, jnp.float32)

            init_cond = (
                (k_i == 0) & first_time
                if quant_midrun_reset_bug
                else (b_i == 0) & (k_i == 0) & first_time
            )

            @pl.when(init_cond)
            def _init_out():
                out_ref[...] = ex_ref[...]

            acc_scr[...] = acc_scr[...] + _dot_fp32(lhs_ref[...], rhs_ref[...], ((1,), (0,)))

            @pl.when(k_i == k_tiles_per_blk - 1)
            def _store():
                g_start = go_ref[group_id]
                g_end = go_ref[group_id + 1]
                rows = m_tile * tm + lax.broadcasted_iota(jnp.int32, (tm, tn), 0)
                mask = (rows >= g_start) & (rows < g_end)
                scale = lax.broadcast_in_dim(rscale_ref[0, :], (tm, tn), (1,))
                updated = out_ref[...] + acc_scr[...] * scale
                out_ref[...] = jnp.where(mask, updated, out_ref[...])

        q_call_args = (group_offsets, group_ids, m_tile_ids, group_offset, lhs, rhs, rhs_scale, existing_out)
        q_io_aliases = {len(q_call_args) - 1: 0} if existing_out is not None else {}
        return pl.pallas_call(
            _q_kernel,
            out_shape=S((m_rows, n_cols), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=4,
                grid=(n_tiles, num_active, num_q_blocks, k_tiles_per_blk),
                in_specs=[
                    pl.BlockSpec(
                        (tm, tk),
                        lambda n_i, g_i, b_i, k_i, go, gid, mtid, goff: (
                            mtid[g_i],
                            b_i * k_tiles_per_blk + k_i,
                        ),
                    ),
                    pl.BlockSpec(
                        (None, tk, tn),
                        lambda n_i, g_i, b_i, k_i, go, gid, mtid, goff: (
                            gid[g_i],
                            b_i * k_tiles_per_blk + k_i,
                            n_i,
                        ),
                    ),
                    pl.BlockSpec(
                        (None, None, 1, tn),
                        lambda n_i, g_i, b_i, k_i, go, gid, mtid, goff: (gid[g_i], b_i, 0, n_i),
                    ),
                    pl.BlockSpec(
                        (tm, tn),
                        lambda n_i, g_i, b_i, k_i, go, gid, mtid, goff: (mtid[g_i], n_i),
                    ),
                ],
                out_specs=pl.BlockSpec(
                    (tm, tn),
                    lambda n_i, g_i, b_i, k_i, go, gid, mtid, goff: (mtid[g_i], n_i),
                ),
                scratch_shapes=[pltpu.VMEM((tm, tn), jnp.float32)],
            ),
            input_output_aliases=q_io_aliases,
            compiler_params=pltpu.CompilerParams(
                dimension_semantics=("parallel", "arbitrary", "arbitrary", "arbitrary")
            ),
            interpret=interpret,
            name="v6e_gmm_quant_midrun_reset" if quant_midrun_reset_bug else "v6e_gmm_quant_clean",
        )(*q_call_args)

    # Standard 3D grid GMM (with or without existing_out)
    def _kernel_common(go_ref, gid_ref, mtid_ref, goff_ref, lhs_ref, rhs_ref, ex_ref, out_ref, acc_scr):
        grid_id = pl.program_id(1)
        k_i = pl.program_id(2)
        group_id = gid_ref[grid_id] - goff_ref[0]
        m_tile = mtid_ref[grid_id]
        prev_idx = jnp.maximum(grid_id - 1, 0)
        first_time = (grid_id == 0) | (mtid_ref[grid_id] != mtid_ref[prev_idx])

        @pl.when(k_i == 0)
        def _zero_acc():
            acc_scr[...] = jnp.zeros(acc_scr.shape, jnp.float32)

        if ex_ref is not None:
            @pl.when((k_i == 0) & first_time)
            def _init_out():
                out_ref[...] = ex_ref[...]

        acc_scr[...] = acc_scr[...] + _dot_fp32(lhs_ref[...], rhs_ref[...], ((1,), (0,)))

        @pl.when(k_i == k_tiles - 1)
        def _store():
            g_start = go_ref[group_id]
            g_end = go_ref[group_id + 1]
            rows = m_tile * tm + lax.broadcasted_iota(jnp.int32, (tm, tn), 0)
            mask = (rows >= g_start) & (rows < g_end)
            out_ref[...] = jnp.where(mask, acc_scr[...], out_ref[...])

    in_specs = [
        pl.BlockSpec((tm, tk), lambda n_i, g_i, k_i, go, gid, mtid, goff: (mtid[g_i], k_i)),
        pl.BlockSpec((None, tk, tn), lambda n_i, g_i, k_i, go, gid, mtid, goff: (gid[g_i], k_i, n_i)),
    ]
    call_args = [group_offsets, group_ids, m_tile_ids, group_offset, lhs, rhs]
    if existing_out is not None:
        in_specs.append(
            pl.BlockSpec((tm, tn), lambda n_i, g_i, k_i, go, gid, mtid, goff: (mtid[g_i], n_i))
        )
        call_args.append(existing_out)

        def _k_ex(go_ref, gid_ref, mtid_ref, goff_ref, lhs_ref, rhs_ref, ex_ref, out_ref, acc_scr):
            _kernel_common(go_ref, gid_ref, mtid_ref, goff_ref, lhs_ref, rhs_ref, ex_ref, out_ref, acc_scr)

        k_fn = _k_ex
    else:
        def _k_no_ex(go_ref, gid_ref, mtid_ref, goff_ref, lhs_ref, rhs_ref, out_ref, acc_scr):
            _kernel_common(go_ref, gid_ref, mtid_ref, goff_ref, lhs_ref, rhs_ref, None, out_ref, acc_scr)

        k_fn = _k_no_ex

    io_aliases = {len(call_args) - 1: 0} if existing_out is not None else {}
    return pl.pallas_call(
        k_fn,
        out_shape=S((m_rows, n_cols), jnp.float32),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=4,
            grid=(n_tiles, num_active, k_tiles),
            in_specs=in_specs,
            out_specs=pl.BlockSpec(
                (tm, tn), lambda n_i, g_i, k_i, go, gid, mtid, goff: (mtid[g_i], n_i)
            ),
            scratch_shapes=[pltpu.VMEM((tm, tn), jnp.float32)],
        ),
        input_output_aliases=io_aliases,
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "arbitrary", "arbitrary")
        ),
        interpret=interpret,
        name="v6e_gmm_with_existing_out" if existing_out is not None else "v6e_gmm_no_existing_out",
    )(*call_args)


def _gmm_requires(m_rows: int, num_groups: int, tm: int):
    m_tiles = m_rows // tm
    max_tiles = m_tiles + num_groups - 1

    def requires(ctx):
        c0 = ctx.pf_values(0, lambda i, v: z3.And(0 <= v, v <= m_rows))
        c1 = ctx.pf_values(1, lambda i, v: z3.And(0 <= v, v < num_groups))
        c2 = ctx.pf_values(2, lambda i, v: z3.And(0 <= v, v < m_tiles))
        mono = z3.And(*[ctx.pf[2][i] <= ctx.pf[2][i + 1] for i in range(max_tiles - 1)])
        # True make_gmm_metadata invariant: 0 <= num_active <= max_tiles (allows shared & partial M-tiles).
        grid_ok = z3.And(0 <= ctx.G[1], ctx.G[1] <= max_tiles)
        c3 = ctx.pf_values(3, lambda i, v: v == 0)
        return z3.And(c0, c1, c2, mono, grid_ok, c3)

    return requires


def spec_gmm(
    m_rows: int = 256,
    k_cols: int = 256,
    n_cols: int = 256,
    num_groups: int = 4,
    tiling: tuple[int, int, int] = (128, 128, 128),
    with_existing_out: bool = True,
) -> dict[str, Any]:
    lhs = S((m_rows, k_cols), jnp.bfloat16)
    rhs = S((num_groups, k_cols, n_cols), jnp.bfloat16)
    gs = S((num_groups,), jnp.int32)
    req = _gmm_requires(m_rows, num_groups, tiling[0])
    if with_existing_out:
        ex = S((m_rows, n_cols), jnp.float32)
        return {
            "label": "v6e.gmm[with_existing_out]",
            "fn": lambda l, r, g, e: gmm_fn(l, r, g, existing_out=e, tiling=tiling),
            "args": (lhs, rhs, gs, ex),
            "names": ("lhs", "rhs", "existing_out", "out"),
            "requires": req,
            "spec_tol": Fr(1, 5000),
            "category": "positive",
            "expected_status": "PROVED",
            "aot_eligible": True,
            "params": dict(m_rows=m_rows, k_cols=k_cols, n_cols=n_cols, num_groups=num_groups, tiling=tiling),
            "description": "Grouped MM with existing_out initialization (Levels A/B/C/D)",
        }
    return {
        "label": "v6e.gmm[no_existing_out]",
        "fn": lambda l, r, g: gmm_fn(l, r, g, existing_out=None, tiling=tiling),
        "args": (lhs, rhs, gs),
        "names": ("lhs", "rhs", "out"),
        "requires": req,
        "spec_tol": Fr(1, 5000),
        "category": "negative_bug",
        "expected_status": "FAILED",
        "expected_failed_obligations": ["init-at-start[out]"],
        "aot_eligible": True,
        "params": dict(m_rows=m_rows, k_cols=k_cols, n_cols=n_cols, num_groups=num_groups, tiling=tiling),
        "description": "NEGATIVE BUG: omitting existing_out leaks stale VMEM (fails init-at-start[out])",
    }


def spec_gmm_quant_midrun_reset(
    m_rows: int = 256,
    k_cols: int = 512,
    n_cols: int = 256,
    num_groups: int = 4,
    num_quant_blocks: int = 2,
    tiling: tuple[int, int, int] = (128, 128, 128),
) -> dict[str, Any]:
    lhs = S((m_rows, k_cols), jnp.bfloat16)
    rhs = S((num_groups, k_cols, n_cols), jnp.bfloat16)
    gs = S((num_groups,), jnp.int32)
    rs = S((num_groups, num_quant_blocks, 1, n_cols), jnp.float32)
    ex = S((m_rows, n_cols), jnp.float32)
    req = _gmm_requires(m_rows, num_groups, tiling[0])
    return {
        "label": "v6e.gmm[quant_midrun_reset]",
        "fn": lambda l, r, g, s, e: gmm_fn(
            l, r, g, existing_out=e, rhs_scale=s, tiling=tiling, quant_midrun_reset_bug=True
        ),
        "args": (lhs, rhs, gs, rs, ex),
        "names": ("lhs", "rhs", "rhs_scale", "existing_out", "out"),
        "requires": req,
        "spec_tol": Fr(1, 5000),
        "category": "negative_bug",
        "expected_status": "FAILED",
        "expected_failed_obligations": ["no-midrun-reset[out]"],
        "aot_eligible": True,
        "params": dict(
            m_rows=m_rows, k_cols=k_cols, n_cols=n_cols,
            num_groups=num_groups, num_quant_blocks=num_quant_blocks, tiling=tiling,
        ),
        "description": "NEGATIVE BUG: quant_blocks=2 re-inits out at b_i=1, k_i=0 (fails no-midrun-reset[out])",
    }


# ============================================================================
# 8. v6e.update_kv_cache_dma (explicit pl.ANY HBM DMA staging)
# ============================================================================

def update_kv_cache_dma_fn(dst_pages, new_kv, kv_cache, *, interpret: bool = False):
    """Explicit HBM->VMEM->HBM KV-cache scatter using `memory_space=pl.ANY` + `make_async_copy`."""
    num_updates = int(dst_pages.shape[0])
    page_size, num_heads, head_dim = (int(x) for x in new_kv.shape[1:])

    def _kernel(dst_ref, src_hbm, kv_in_hbm, kv_out_hbm, stage_vmem, rd_sem, wr_sem):
        del kv_in_hbm
        i = pl.program_id(0)
        dst = dst_ref[i]
        rd = pltpu.make_async_copy(src_hbm.at[i, :, :, :], stage_vmem, rd_sem)
        rd.start()
        rd.wait()
        wr = pltpu.make_async_copy(stage_vmem, kv_out_hbm.at[dst, :, :, :], wr_sem)
        wr.start()
        wr.wait()

    return pl.pallas_call(
        _kernel,
        out_shape=S(kv_cache.shape, kv_cache.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(num_updates,),
            in_specs=[
                pl.BlockSpec(memory_space=pl.ANY),
                pl.BlockSpec(memory_space=pl.ANY),
            ],
            out_specs=pl.BlockSpec(memory_space=pl.ANY),
            scratch_shapes=[
                pltpu.VMEM((page_size, num_heads, head_dim), new_kv.dtype),
                pltpu.SemaphoreType.DMA,
                pltpu.SemaphoreType.DMA,
            ],
        ),
        input_output_aliases={2: 0},
        compiler_params=pltpu.CompilerParams(dimension_semantics=("arbitrary",)),
        interpret=interpret,
        name="v6e_update_kv_cache_dma",
    )(dst_pages, new_kv, kv_cache)


def spec_update_kv_cache_dma(
    num_updates: int = 8,
    num_pages: int = 64,
    page_size: int = 16,
    num_heads: int = 8,
    head_dim: int = 128,
) -> dict[str, Any]:
    args = (
        S((num_updates,), jnp.int32),
        S((num_updates, page_size, num_heads, head_dim), jnp.bfloat16),
        S((num_pages, page_size, num_heads, head_dim), jnp.bfloat16),
    )

    def requires(ctx):
        return ctx.pf_values(0, lambda i, v: z3.And(0 <= v, v < num_pages))

    return {
        "label": "v6e.update_kv_cache_dma",
        "fn": update_kv_cache_dma_fn,
        "args": args,
        "names": ("new_kv", "kv_cache", "kv_out"),
        "requires": requires,
        "spec_tol": Fr(0),
        "category": "positive",
        "expected_status": "PROVED",
        "aot_eligible": True,
        "params": dict(
            num_updates=num_updates, num_pages=num_pages,
            page_size=page_size, num_heads=num_heads, head_dim=head_dim,
        ),
        "description": "Explicit pl.ANY HBM DMA staging with balanced async_copy semaphores (dma_pairs=2)",
    }


# ============================================================================
# 9. v6e.exp2_online_softmax (exp2 + LOG2E causal online softmax)
# ============================================================================

def exp2_online_softmax_fn(
    q,
    k,
    v,
    *,
    block_q: int = 128,
    block_k: int = 128,
    sm_scale: float = 0.125,
    interpret: bool = False,
):
    """Causal online softmax using hardware EUP `exp2` (`LOG2E` scaling)."""
    b, h, q_len, dh = (int(x) for x in q.shape)
    kv_len = int(k.shape[2])
    grid_q = q_len // block_q
    grid_kv = kv_len // block_k
    rep_k = block_k // V6E_LANES
    scale_log2e = float(sm_scale * LOG2E)

    def _kernel(q_ref, k_ref, v_ref, o_ref, lse_ref, m_scr, l_scr, o_scr):
        q_i = pl.program_id(2)
        kv_i = pl.program_id(3)

        @pl.when(kv_i == 0)
        def _init():
            m_scr[...] = jnp.full(m_scr.shape, F32_MASK, jnp.float32)
            l_scr[...] = jnp.zeros(l_scr.shape, jnp.float32)
            o_scr[...] = jnp.zeros(o_scr.shape, jnp.float32)

        @pl.when((q_i + 1) * block_q - 1 > kv_i * block_k)
        def _step():
            qt = q_ref[0, 0]
            kt = k_ref[0, 0]
            vt = v_ref[0, 0]
            qk = _dot_fp32(qt, kt, ((1,), (1,))) * scale_log2e
            q_pos = q_i * block_q + lax.broadcasted_iota(jnp.int32, (block_q, block_k), 0)
            k_pos = kv_i * block_k + lax.broadcasted_iota(jnp.int32, (block_q, block_k), 1)
            qk = jnp.where(q_pos >= k_pos, qk, F32_MASK)

            m_prev = m_scr[0, 0]
            l_prev = l_scr[0, 0]
            m_curr = lax.broadcast_in_dim(jnp.max(qk, axis=-1), (block_q, V6E_LANES), (0,))
            m_next = jnp.maximum(m_prev, m_curr)
            m_next_k = m_next if rep_k == 1 else jnp.tile(m_next, (1, rep_k))
            p = jnp.exp2(qk - m_next_k)
            l_curr = lax.broadcast_in_dim(jnp.sum(p, axis=-1), (block_q, V6E_LANES), (0,))
            alpha = jnp.exp2(m_prev - m_next)
            m_scr[0, 0] = m_next
            l_scr[0, 0] = alpha * l_prev + l_curr
            o_curr = _dot_fp32(p.astype(vt.dtype), vt, ((1,), (0,)))
            o_scr[0, 0] = alpha * o_scr[0, 0] + o_curr

        @pl.when(kv_i == grid_kv - 1)
        def _end():
            lv = l_scr[0, 0]
            o_ref[0, 0] = (o_scr[0, 0] * (1.0 / lv)).astype(o_ref.dtype)
            lse_ref[0, 0] = m_scr[0, 0] + jnp.log2(lv)

    out, lse = pl.pallas_call(
        _kernel,
        out_shape=[
            S((b, h, q_len, dh), q.dtype),
            S((b, h, q_len, V6E_LANES), jnp.float32),
        ],
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=0,
            grid=(b, h, grid_q, grid_kv),
            in_specs=[
                pl.BlockSpec((1, 1, block_q, dh), lambda bi, hi, qi, kvi: (bi, hi, qi, 0)),
                pl.BlockSpec((1, 1, block_k, dh), lambda bi, hi, qi, kvi: (bi, hi, kvi, 0)),
                pl.BlockSpec((1, 1, block_k, dh), lambda bi, hi, qi, kvi: (bi, hi, kvi, 0)),
            ],
            out_specs=[
                pl.BlockSpec((1, 1, block_q, dh), lambda bi, hi, qi, kvi: (bi, hi, qi, 0)),
                pl.BlockSpec((1, 1, block_q, V6E_LANES), lambda bi, hi, qi, kvi: (bi, hi, qi, 0)),
            ],
            scratch_shapes=[
                pltpu.VMEM((1, 1, block_q, V6E_LANES), jnp.float32),
                pltpu.VMEM((1, 1, block_q, V6E_LANES), jnp.float32),
                pltpu.VMEM((1, 1, block_q, dh), jnp.float32),
            ],
        ),
        compiler_params=pltpu.CompilerParams(
            dimension_semantics=("parallel", "parallel", "arbitrary", "arbitrary")
        ),
        interpret=interpret,
        name="v6e_exp2_online_softmax",
    )(q, k, v)
    return out, lse[..., 0]


def exp2_roles(block_q: int = 128, block_k: int = 128, dh: int = 128) -> Roles:
    return Roles(
        m=("scratch", 0),
        l=("scratch", 1),
        acc=("scratch", 2),
        v=2,
        m_at=lambda r, ln: (0, 0, r, ln),
        acc_at=lambda r, c: (0, 0, r, c),
        v_global=lambda pids, idx: (f"b{pids[0]}h{pids[1]}r{pids[3] * block_k + idx[2]}", idx[3]),
        v_local=lambda j, c: (0, 0, j, c),
        score_shape=(block_q, block_k),
        rows=(0, block_q - 1),
        cols=(0, dh - 1),
        lanes=V6E_LANES,
        out=0,
        out_at=lambda r, c: (0, 0, r, c),
        lse_out=1,
        lse_at=lambda r, ln: (0, 0, r, ln),
    )


def exp2_score_spec(
    block_q: int = 128,
    block_k: int = 128,
    dh: int = 128,
    scale: float = 0.125,
):
    # Match the float32-rounded scalar literal traced into the JAX kernel body (`mul l <f32>`).
    return flash_score_spec(block_q, block_k, dh, scale=float(np.float32(scale * LOG2E)), causal=True)


def spec_exp2_online_softmax(
    b: int = 1, h: int = 2, q_len: int = 512, kv_len: int = 512, dh: int = 128
) -> dict[str, Any]:
    args = (
        S((b, h, q_len, dh), jnp.bfloat16),
        S((b, h, kv_len, dh), jnp.bfloat16),
        S((b, h, kv_len, dh), jnp.bfloat16),
    )
    return {
        "label": "v6e.exp2_online_softmax",
        "fn": lambda q, k, v: exp2_online_softmax_fn(q, k, v, block_q=128, block_k=128, sm_scale=0.125),
        "args": args,
        "names": ("q", "k", "v", "o", "lse"),
        "requires": None,
        "spec_tol": Fr(1, 50),
        "category": "positive",
        "expected_status": "PROVED",
        "aot_eligible": True,
        "params": dict(b=b, h=h, q_len=q_len, kv_len=kv_len, dh=dh, block_q=128, block_k=128, scale=0.125),
        "description": "Hardware EUP exp2 + LOG2E causal online softmax (Level A + Level D online_exp2_normalized)",
    }


# ============================================================================
# 10. v6e.vmem_overflow_guard (80 MiB VMEM: fails 64 MiB scoped, fits 96/128 MiB)
# ============================================================================

def vmem_overflow_guard_fn(x, *, interpret: bool = False):
    """Intentionally allocates 80 MiB VMEM (2x16 MiB in + 2x16 MiB out + 16 MiB scratch).

    - Exceeds XLA default 64 MiB scoped VMEM limit (`v6e-vmem-budget` FAILED at 64 MiB,
      AND `libtpu 0.0.50` fails with XLA error_1001 at `--xla_tpu_scoped_vmem_limit_kib=65536`),
    - Fits TPU v6e physical 128 MiB VMEM when raised via `--xla_tpu_scoped_vmem_limit_kib=98304`
      (96 MiB — both `v6e-vmem-budget` and `libtpu` pass!),
    - Exceeds TPU v7x physical 64 MiB VMEM capacity entirely.
    """
    rows, cols = (int(d) for d in x.shape)
    tile_r = 2048

    def _kernel(x_ref, o_ref, s_ref):
        j = pl.program_id(1)

        @pl.when(j == 0)
        def _init():
            s_ref[...] = jnp.zeros(s_ref.shape, jnp.float32)

        s_ref[...] = s_ref[...] + x_ref[...]

        @pl.when(j == 1)
        def _end():
            o_ref[...] = s_ref[...]

    return pl.pallas_call(
        _kernel,
        out_shape=S((rows, cols), jnp.float32),
        grid=(rows // tile_r, 2),
        in_specs=[pl.BlockSpec((tile_r, cols), lambda i, j: (i, 0))],
        out_specs=pl.BlockSpec((tile_r, cols), lambda i, j: (i, 0)),
        scratch_shapes=[pltpu.VMEM((tile_r, cols), jnp.float32)],
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel", "arbitrary")),
        interpret=interpret,
        name="v6e_vmem_overflow_guard",
    )(x)


def spec_vmem_overflow_guard() -> dict[str, Any]:
    return {
        "label": "v6e.vmem_overflow_guard",
        "fn": vmem_overflow_guard_fn,
        "args": (S((4096, 2048), jnp.float32),),
        "names": ("x", "o"),
        "requires": None,
        "spec_tol": Fr(1, 10000),
        "category": "negative_limit",
        "expected_status": "FAILED",
        "expected_failed_obligations": ["v6e-vmem-budget"],
        "aot_eligible": True,
        "aot_vmem_kib": 98304,  # 96 MiB succeeds on v6e; 64 MiB default fails with XLA error_1001
        "description": "NEGATIVE LIMIT: 80 MiB VMEM (>64 MiB default scoped limit; fits v6e at 96/128 MiB)",
    }


# ============================================================================
# Suite registry
# ============================================================================

def all_specs() -> list[dict[str, Any]]:
    """Return the complete ordered list of 15 portable TPU v6e kernel specs."""
    return [
        spec_kv_page_write(unused_input_warn=False),
        spec_kv_page_write(unused_input_warn=True),
        spec_qk_norm_rope(),
        spec_flash_single_step(),
        spec_flash_causal_multiblock(),
        spec_flash_odd_block_q(),
        spec_flash_ab_oob(),
        spec_ragged_mqa(min_len=256),
        spec_ragged_mqa(min_len=0),
        spec_gmm(with_existing_out=True),
        spec_gmm(with_existing_out=False),
        spec_gmm_quant_midrun_reset(),
        spec_update_kv_cache_dma(),
        spec_exp2_online_softmax(),
        spec_vmem_overflow_guard(),
    ]


def get_spec(label: str) -> dict[str, Any]:
    for s in all_specs():
        if s["label"] == label:
            return s
    raise KeyError(f"Unknown portable v6e kernel spec: {label!r}")


def aot_specs() -> list[dict[str, Any]]:
    """Return specs suitable for offline `libtpu` v6e AOT compilation."""
    return [s for s in all_specs() if s.get("aot_eligible", True)]
