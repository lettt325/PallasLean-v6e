import os, sys, jax, jax.numpy as jnp
from jax.extend import core as jec
from jax._src import core as jc

sys.path.insert(0, "frontend")
from tpuverify.loader import load_file, stub_module

which = sys.argv[1]
stub_module("torch", dtype=object, Tensor=object, bfloat16=object, empty_like=lambda x: x)
stub_module(
    "sglang_tpu.pallas_jax_op",
    cpu_export_jax_op=lambda name, fn: type(
        "Op", (), {"register_fake": lambda self, f: None, "__call__": staticmethod(fn)}
    )(),
)
if which == "flash":
    fa = load_file(
        "fa",
        f'{os.environ.get("SGLANG_TPU_ROOT", "../sglang-torchtpu")}/sglang_tpu/kernels/flash_attention.py',
    )
    S = lambda *s: jax.ShapeDtypeStruct(s, jnp.bfloat16)
    fn = lambda q, k, v: fa.flash_attention(
        q, k, v, causal=True, sm_scale=0.125, block_sizes=fa.BlockSizes(128, 256, 128, 1), vmem_limit_bytes=None
    )
    args = (S(1, 2, 256, 128), S(1, 2, 512, 128), S(1, 2, 512, 128))
else:
    stub_module("maxtext.common.common_types", DEFAULT_MASK_VALUE=-0.7 * float(jnp.finfo(jnp.float32).max))
    ra = load_file(
        "ra",
        f'{os.environ.get("MAXTEXT_ROOT", "../maxtext")}/src/MaxText/kernels/attention/ragged_attention.py',
    )
    fn = lambda q, k, v, l: ra.ragged_mqa(q, k, v, l, block_size=256)
    args = (
        jax.ShapeDtypeStruct((4, 8, 128), jnp.float32),
        jax.ShapeDtypeStruct((4, 1024, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((4, 1024, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((4,), jnp.int32),
    )
cj = jax.make_jaxpr(fn)(*args)


def _unwrap_jaxpr(v):
    if isinstance(v, (jec.ClosedJaxpr, jc.ClosedJaxpr)):
        return v.jaxpr
    if isinstance(v, (jec.Jaxpr, jc.Jaxpr)):
        return v
    return None


def find(j):
    for e in j.eqns:
        if e.primitive.name == "pallas_call":
            return e
        for sub in jax.core.jaxprs_in_params(e.params) if hasattr(jax.core, "jaxprs_in_params") else []:
            r = find(sub)
            if r:
                return r
        for v in e.params.values():
            sub = _unwrap_jaxpr(v)
            if sub is not None:
                r = find(sub)
                if r:
                    return r
    return None


e = find(cj.jaxpr)
gm = e.params["grid_mapping"]
print("grid", gm.grid, "nsp", gm.num_index_operands, "scratch", gm.num_scratch_operands)
print("compiler_params", e.params["compiler_params"])
for bm in gm.block_mappings:
    print(bm.block_shape, bm.array_aval if hasattr(bm, "array_aval") else bm.array_shape_dtype, bm.index_map_jaxpr)
print(e.params["jaxpr"])
