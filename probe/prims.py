import os, sys, jax, jax.numpy as jnp
from jax.extend import core as jec
from jax._src import core as jc

sys.path.insert(0, "frontend")
from tpuverify.loader import load_file, stub_module

stub_module("torch", dtype=object, Tensor=object, bfloat16=object, empty_like=lambda x: x)
stub_module(
    "sglang_tpu.pallas_jax_op",
    cpu_export_jax_op=lambda name, fn: type(
        "Op", (), {"register_fake": lambda self, f: None, "__call__": staticmethod(fn)}
    )(),
)

fa = load_file(
    "fa",
    f'{os.environ.get("SGLANG_TPU_ROOT", "../sglang-torchtpu")}/sglang_tpu/kernels/flash_attention.py',
)
S = lambda *s: jax.ShapeDtypeStruct(s, jnp.bfloat16)
fn = lambda q, k, v: fa.flash_attention(
    q, k, v, causal=True, sm_scale=0.125, block_sizes=fa.BlockSizes(128, 256, 128, 1), vmem_limit_bytes=None
)
cj = jax.make_jaxpr(fn)(S(1, 2, 256, 128), S(1, 2, 512, 128), S(1, 2, 512, 128))


def _unwrap_jaxpr(v):
    if isinstance(v, (jec.ClosedJaxpr, jc.ClosedJaxpr)):
        return v.jaxpr
    if isinstance(v, (jec.Jaxpr, jc.Jaxpr)):
        return v
    return None


def walk(j, depth=0, acc=None):
    for e in j.eqns:
        acc.add(e.primitive.name)
        for v in e.params.values():
            sub = _unwrap_jaxpr(v)
            if sub is not None:
                walk(sub, depth + 1, acc)
            elif isinstance(v, (tuple, list)):
                for x in v:
                    sub_x = _unwrap_jaxpr(x)
                    if sub_x is not None:
                        walk(sub_x, depth + 1, acc)


s = set()
walk(cj.jaxpr, 0, s)
print(sorted(s))


def find(j):
    for e in j.eqns:
        if e.primitive.name == "pallas_call":
            return e
        for v in e.params.values():
            sub = _unwrap_jaxpr(v)
            if sub is not None:
                r = find(sub)
                if r is not None:
                    return r
            elif isinstance(v, (tuple, list)):
                for x in v:
                    sub_x = _unwrap_jaxpr(x)
                    if sub_x is not None:
                        r = find(sub_x)
                        if r is not None:
                            return r
    return None


e = find(cj.jaxpr)
print(e.params["compiler_params"])
body = e.params["jaxpr"]
for q in body.eqns:
    print(q.primitive.name, [str(v.aval) for v in q.invars][:4])
