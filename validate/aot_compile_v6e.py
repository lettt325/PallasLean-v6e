#!/usr/bin/env python3
"""Offline (CPU-hosted) TPU v6e `libtpu` AOT compilation & Final LLO verification.

Runs natively on `linux/amd64` with `jax`, `jaxlib`, and `libtpu` (e.g. `jax 0.12.0.1`
+ `libtpu 0.0.50`) — NO physical TPU and NO external sibling repositories required.

By default compiles the entire portable TPU v6e kernel suite (`examples/portable_v6e_suite.py`)
for topology `v6e=1x1` (also supports `v6e:2x4` / `v6e=2x4`), invoking each kernel in an
isolated subprocess with its own clean dump directory so `LIBTPU_INIT_ARGS` cleanly dumps:
  * `llo/*-final_bundles.txt`
  * `llo/*-final_hlo-static-per-bundle-utilization.txt`
  * `mosaic/*.txt`

and parses every Final LLO bundle stream through `tpuverify.llo_verify.collect_llo_summaries`.

Optional extras:
  * `--src <dir>`       : also AOT-compile optional external-repo kernels (sglang/maxtext)
  * `--vmem-kib <int>`  : override `--xla_tpu_scoped_vmem_limit_kib` (default 65536 = 64 MiB)
  * `--check-vmem-guard`: verify `v6e.vmem_overflow_guard` fails at 64 MiB and compiles at 96 MiB

Usage:
    .venv/bin/python validate/aot_compile_v6e.py --out validate/aot_v6e_out
    .venv/bin/python validate/aot_compile_v6e.py --target v6e:2x4 --kernels v6e.exp2_online_softmax,v6e.qk_norm_rope --out /tmp/aot_test
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FRONTEND = ROOT / "frontend"
EXAMPLES = ROOT / "examples"

# Keep the coordinator process strictly on CPU so it never opens libtpu or
# contends with worker subprocesses over /tmp/libtpu_lockfile.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("TPU_WORKER_HOSTNAMES", "localhost")


def _slug(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name).strip("_")


def _dump_flags(kdir: Path, vmem_kib: int) -> str:
    """Build `LIBTPU_INIT_ARGS` that dump both `*-final_bundles.txt`,
    `*-final_hlo-static-per-bundle-utilization.txt`, and `mosaic/*.txt`.

    Note: intentionally omits `--xla_jf_dump_llo_pass_label_regex` because on
    `libtpu 0.0.50` restricting the pass regex can suppress `*-final_bundles.txt`.
    """
    return (
        f"--xla_jf_dump_to={kdir / 'llo'} "
        f"--xla_jf_dump_llo_text=true "
        f"--xla_mosaic_dump_to={kdir / 'mosaic'} "
        f"--xla_tpu_scoped_vmem_limit_kib={int(vmem_kib)}"
    )


def _load_workload_by_name(
    suite: str,
    kernel_name: str,
    *,
    ext_src: Path | None = None,
):
    """Resolve `(fn, args)` for a single kernel inside the AOT worker subprocess."""
    sys.path.insert(0, str(FRONTEND))
    sys.path.insert(0, str(EXAMPLES))

    if suite == "portable":
        import portable_v6e_suite as PS

        spec = PS.get_spec(kernel_name)
        return spec["fn"], spec["args"]

    if suite == "external":
        if ext_src is None:
            raise ValueError("--src is required for external suite")
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from tpuverify.loader import load_file, stub_module

        S = jax.ShapeDtypeStruct
        F32_MASK = -0.7 * float(jnp.finfo(jnp.float32).max)
        if not hasattr(pltpu.MemorySpace, "ANY"):
            pltpu.MemorySpace.ANY = pl.ANY
        stub_module("torch", dtype=object, Tensor=object, bfloat16=object, empty_like=lambda x: x)
        stub_module(
            "sglang_tpu.pallas_jax_op",
            cpu_export_jax_op=lambda name, fn: type(
                "Op", (), {"register_fake": lambda self, f: None, "__call__": staticmethod(fn)}
            )(),
        )
        stub_module("maxtext.common.common_types", DEFAULT_MASK_VALUE=F32_MASK)

        class DummyQArray:
            pass

        stub_module("qwix")
        stub_module("qwix.pallas", QArray=DummyQArray, dot_general=jax.lax.dot_general, pallas_call=pl.pallas_call)
        stub_module("sgl_jax.srt.utils", cdiv=lambda a, b: (a + b - 1) // b)
        stub_module("sgl_jax.srt.utils.jax_utils", get_device_kind=lambda: "TPU v6e")

        if kernel_name == "sglang.kv_page_write":
            m = load_file("ext_kvw", str(ext_src / "sglang_tpu/kv_page_write.py"))
            return m.write_pages, (
                S((16,), jnp.int32),
                S((16, 16, 8, 128), jnp.bfloat16),
                S((4096, 16, 8, 128), jnp.bfloat16),
            )
        if kernel_name == "sglang.flash_causal_multi_block":
            m = load_file("ext_fa", str(ext_src / "sglang_tpu/kernels/flash_attention.py"))
            bs = m.BlockSizes(block_q=128, block_k_major=128, block_k=128, block_b=1)
            return (
                lambda q, k, v: m.flash_attention(q, k, v, causal=True, sm_scale=0.125, block_sizes=bs, vmem_limit_bytes=None),
                (S((1, 2, 512, 128), jnp.bfloat16),) * 3,
            )
        if kernel_name == "maxtext.ragged_mqa":
            m = load_file("ext_ra", str(ext_src / "src/MaxText/kernels/attention/ragged_attention.py"))
            return (
                lambda q, k, v, l: m.ragged_mqa(q, k, v, l, block_size=256),
                (S((8, 8, 128), jnp.float32), S((8, 4096, 128), jnp.bfloat16), S((8, 4096, 128), jnp.bfloat16), S((8,), jnp.int32)),
            )
        if kernel_name == "maxtext.megablox_gmm":
            m = load_file("ext_mb", str(ext_src / "src/MaxText/kernels/megablox/backend.py"))
            return (
                lambda l, r, g, e: m.gmm(l, r, g, existing_out=e, tiling=(128, 128, 128)),
                (S((256, 256), jnp.bfloat16), S((4, 256, 256), jnp.bfloat16), S((4,), jnp.int32), S((256, 256), jnp.float32)),
            )
        raise KeyError(f"Unknown external kernel: {kernel_name}")

    raise ValueError(f"Unknown suite: {suite}")


def _derive_alias_info(fn, inputs, target: str = "v6e") -> tuple[tuple[int, ...], list[str]]:
    """Dynamically map `pallas_call` `input_output_aliases` to outer `fn` `donate_argnums`.

    Accounts for leading `grid_mapping.num_dynamic_grid_bounds` vars in `eqn.invars`
    and collects the lowered Mosaic custom-call names for `_primary_bundle`.
    """
    import jax
    from tpuverify.extract import find_pallas_calls
    from tpuverify.mosaic import tpu_context

    with tpu_context(target):
        cj = jax.make_jaxpr(fn)(*inputs)
    eqns = find_pallas_calls(cj)
    outer_invars = {v: i for i, v in enumerate(cj.jaxpr.invars)}
    donated: set[int] = set()
    mosaic_names: list[str] = []

    for eq in eqns:
        kname = eq.params.get("name")
        if isinstance(kname, str) and kname:
            mosaic_names.append(kname)
        gm = eq.params.get("grid_mapping")
        n_dyn = int(getattr(gm, "num_dynamic_grid_bounds", 0)) if gm is not None else 0
        operand_invars = eq.invars[n_dyn:]
        raw_aliases = eq.params.get("input_output_aliases", ())
        alias_pairs = raw_aliases.items() if isinstance(raw_aliases, dict) else raw_aliases
        for in_idx, out_idx in alias_pairs:
            if in_idx < len(operand_invars) and out_idx < len(eq.outvars):
                var = operand_invars[in_idx]
                out_var = eq.outvars[out_idx]
                outer_i = outer_invars.get(var)
                if (
                    outer_i is not None
                    and getattr(var.aval, "shape", None) == getattr(out_var.aval, "shape", None)
                    and getattr(var.aval, "dtype", None) == getattr(out_var.aval, "dtype", None)
                ):
                    donated.add(outer_i)

    return tuple(sorted(donated)), mosaic_names


def _worker_compile_one(args: argparse.Namespace) -> None:
    """Subprocess entrypoint: configure `libtpu`, compile one kernel, parse LLO."""
    import libtpu

    libtpu.configure_library_path()
    import jax
    from jax.experimental import topologies
    import numpy as np

    sys.path.insert(0, str(FRONTEND))
    from tpuverify.llo_verify import collect_llo_summaries

    kdir = Path(args.kdir).resolve()
    llo_dir = kdir / "llo"
    mosaic_dir = kdir / "mosaic"

    topo = topologies.get_topology_desc(platform="tpu", topology_name=args.target)
    device = topo.devices[0]
    sharding = jax.sharding.SingleDeviceSharding(device)
    mesh = jax.sharding.Mesh(np.array([device]), ("tensor",))

    fn, inputs = _load_workload_by_name(
        args.suite,
        args.worker_kernel,
        ext_src=args.src,
    )

    t0 = time.monotonic()
    try:
        donate_argnums, mosaic_names = _derive_alias_info(fn, inputs, target=args.target)

        jit_kw: dict[str, Any] = {"in_shardings": (sharding,) * len(inputs)}
        if donate_argnums:
            jit_kw["donate_argnums"] = donate_argnums
        with jax.set_mesh(mesh):
            lowered = jax.jit(fn, **jit_kw).lower(*inputs)
            compiled = lowered.compile()
        dt = round(time.monotonic() - t0, 3)

        summaries = collect_llo_summaries(args.worker_kernel, llo_dir)
        mosaic_files = sorted(p.name for p in mosaic_dir.rglob("*.txt")) if mosaic_dir.exists() else []
        util_files = (
            sorted(p.name for p in llo_dir.rglob("*-final_hlo-static-per-bundle-utilization.txt"))
            if llo_dir.exists()
            else []
        )
        payload = {
            "ok": True,
            "suite": args.suite,
            "target": args.target,
            "vmem_kib": int(args.vmem_kib),
            "donate_argnums": list(donate_argnums),
            "mosaic_names": mosaic_names,
            "compile_seconds": dt,
            "memory_analysis": str(compiled.memory_analysis()),
            "mosaic_dump_count": len(mosaic_files),
            "utilization_files": util_files,
            "llo_bundles": [s._asdict() for s in summaries],
        }
    except Exception as e:
        payload = {
            "ok": False,
            "suite": args.suite,
            "target": args.target,
            "vmem_kib": int(args.vmem_kib),
            "compile_seconds": round(time.monotonic() - t0, 3),
            "error": f"{type(e).__name__}: {e}"[:1000],
        }

    print("__AOT_JSON__" + json.dumps(payload), flush=True)


def _run_kernel_subprocess(
    suite: str,
    kernel_name: str,
    kdir: Path,
    target: str,
    vmem_kib: int,
    *,
    ext_src: Path | None = None,
    timeout_s: int = 180,
) -> dict[str, Any]:
    """Spawn a clean worker subprocess with exact `LIBTPU_INIT_ARGS` for one kernel."""
    shutil.rmtree(kdir, ignore_errors=True)
    (kdir / "llo").mkdir(parents=True, exist_ok=True)
    (kdir / "mosaic").mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["JAX_PLATFORMS"] = "cpu"
    env["TPU_WORKER_HOSTNAMES"] = "localhost"
    env["LIBTPU_INIT_ARGS"] = _dump_flags(kdir, vmem_kib)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{FRONTEND}:{EXAMPLES}" + (f":{existing_pp}" if existing_pp else "")

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-kernel",
        kernel_name,
        "--suite",
        suite,
        "--kdir",
        str(kdir),
        "--target",
        target,
        "--vmem-kib",
        str(vmem_kib),
    ]
    if ext_src is not None:
        cmd.extend(["--src", str(ext_src)])

    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("__AOT_JSON__"):
            return json.loads(line[len("__AOT_JSON__") :])

    return {
        "ok": False,
        "suite": suite,
        "target": target,
        "vmem_kib": vmem_kib,
        "rc": proc.returncode,
        "error": (proc.stderr.strip() or proc.stdout.strip())[-800:],
    }


_BUNDLE_STEM_RE = re.compile(r"^\d+-(.+?)-\d+-final(?:_bundles|-top-level-llo)\.txt$")
_XLA_THUNK_RE = re.compile(
    r"^(?:copy(?:\.\d+)?(?:[._-]|$)|.*[-_]copy(?:\.\d+)?(?:[._-]|$)|"
    r"fusion(?:\.\d+)?(?:[._-]|$)|.*[-_]fusion(?:\.\d+)?(?:[._-]|$)|"
    r"reduce[-_]window(?:\.\d+)?(?:[._-]|$))"
)


def _bundle_hlo_stem(llo_file: str) -> str:
    m = _BUNDLE_STEM_RE.match(llo_file)
    return m.group(1) if m else llo_file


def _primary_bundle(
    bundles: list[dict[str, Any]],
    kernel_name: str | None = None,
    mosaic_names: list[str] | None = None,
) -> dict[str, Any] | None:
    """Pick the primary Pallas Mosaic kernel bundle over XLA copy/fusion/TLP thunks."""
    if not bundles:
        return None

    exact_names = {re.sub(r"\.\d+$", "", mn.lower()) for mn in (mosaic_names or []) if mn}
    norm_candidates: set[str] = set()
    if kernel_name:
        base_k = kernel_name.split("@", 1)[0]
        slug_full = re.sub(r"[^a-z0-9]+", "_", base_k.lower()).strip("_")
        slug_head = re.sub(r"[^a-z0-9]+", "_", base_k.split("[", 1)[0].lower()).strip("_")
        slug_tail = slug_head.split("_", 1)[1] if "_" in slug_head else slug_head
        norm_candidates.update(s for s in (slug_full, slug_head, slug_tail) if s)

    def _rank(b: dict[str, Any]) -> tuple[int, int, int]:
        fname = b.get("llo_file", "")
        if "-TLP-" in fname or "<late-finalization>" in fname or "<late-initialization>" in fname:
            tier = 0
        else:
            stem = _bundle_hlo_stem(fname).lower()
            stem_base = re.sub(r"\.\d+$", "", stem)
            if _XLA_THUNK_RE.match(stem):
                tier = 1
            elif stem_base in exact_names:
                tier = 4
            elif any(
                stem_base == c or stem_base.startswith(c + "_")
                for c in norm_candidates
            ):
                tier = 3
            else:
                tier = 2
        return (
            tier,
            int(b.get("mxu_ops", 0)) + int(b.get("eup_ops", 0)),
            int(b.get("num_bundles", 0)),
        )

    return max(bundles, key=_rank)


def _collect_versions() -> dict[str, str]:
    versions = {}
    for pkg in ("jax", "jaxlib", "libtpu", "numpy"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except Exception:
            versions[pkg] = "?"
    return versions


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=HERE / "aot_v6e_out", help="Output directory for LLO dumps and JSON")
    ap.add_argument("--target", default="v6e=1x1", help="TPU v6e topology (e.g. v6e=1x1, v6e:2x4)")
    ap.add_argument("--vmem-kib", type=int, default=65536, help="Scoped VMEM limit in KiB (default 65536 = 64 MiB)")
    ap.add_argument("--kernels", default="", help="Optional comma-separated kernel filter")
    ap.add_argument("--src", type=Path, default=None, help="Optional external repo root containing sglang_tpu/ and src/MaxText/")
    ap.add_argument("--no-vmem-guard-dual", action="store_true", help="Skip dual 64 MiB vs 96 MiB check on vmem_overflow_guard")
    # Internal worker arguments
    ap.add_argument("--worker-kernel", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--suite", default="portable", help=argparse.SUPPRESS)
    ap.add_argument("--kdir", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker_kernel is not None:
        _worker_compile_one(args)
        return

    sys.path.insert(0, str(FRONTEND))
    sys.path.insert(0, str(EXAMPLES))
    import portable_v6e_suite as PS

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    selected = {k.strip() for k in args.kernels.split(",") if k.strip()}

    plan: list[tuple[str, str, int, str]] = []  # (suite, kernel_name, vmem_kib, result_key)
    for spec in PS.aot_specs():
        lbl = spec["label"]
        if selected and lbl not in selected:
            continue
        if lbl == "v6e.vmem_overflow_guard" and not args.no_vmem_guard_dual:
            # Verify BOTH: fails at 64 MiB scoped default AND succeeds at 96 MiB (<= 128 MiB physical v6e)!
            plan.append(("portable", lbl, 65536, f"{lbl}@64MiB"))
            plan.append(("portable", lbl, 98304, f"{lbl}@96MiB"))
        else:
            kib = int(spec.get("aot_vmem_kib", args.vmem_kib))
            plan.append(("portable", lbl, kib, lbl))

    if args.src is not None:
        for lbl, rel in (
            ("sglang.kv_page_write", "sglang_tpu/kv_page_write.py"),
            ("sglang.flash_causal_multi_block", "sglang_tpu/kernels/flash_attention.py"),
            ("maxtext.ragged_mqa", "src/MaxText/kernels/attention/ragged_attention.py"),
            ("maxtext.megablox_gmm", "src/MaxText/kernels/megablox/backend.py"),
        ):
            if (args.src / rel).is_file() and (not selected or lbl in selected):
                plan.append(("external", lbl, args.vmem_kib, lbl))

    results: dict[str, Any] = {
        "target": args.target,
        "default_vmem_kib": args.vmem_kib,
        "versions": _collect_versions(),
        "kernels": {},
    }

    print(f"=== TPU v6e Offline libtpu AOT Compilation ({args.target}, {len(plan)} workloads) ===", flush=True)
    for suite, kernel_name, vmem_kib, res_key in plan:
        kdir = out / _slug(res_key)
        res = _run_kernel_subprocess(
            suite,
            kernel_name,
            kdir,
            args.target,
            vmem_kib,
            ext_src=args.src,
        )
        results["kernels"][res_key] = res
        if res.get("ok"):
            bundles = res.get("llo_bundles", [])
            b0 = _primary_bundle(
                bundles,
                kernel_name=kernel_name,
                mosaic_names=res.get("mosaic_names"),
            )
            if b0 is not None:
                res["primary_llo"] = b0
                print(
                    f"  OK   {res_key:40s} bundles={b0['num_bundles']:4d} "
                    f"MXU={b0['mxu_ops']:3d} (dual={b0['dual_mxu_pct']:4.1f}%) "
                    f"EUP={b0['eup_ops']:3d} VALU={b0['valu_ops']:4d} "
                    f"DMA={b0['dma_starts']}/{b0['dma_waits']} "
                    f"BC={b0['dma_bounds_checks']} shalt={b0['has_shalt']} "
                    f"({res['compile_seconds']:.2f}s)",
                    flush=True,
                )
            else:
                print(
                    f"  OK   {res_key:40s} (no final_bundles emitted; mosaic={res.get('mosaic_dump_count', 0)}, {res['compile_seconds']:.2f}s)",
                    flush=True,
                )
        else:
            err_short = str(res.get("error", "")).replace("\n", " ")[:140]
            print(f"  FAIL {res_key:40s} ({res.get('vmem_kib')} KiB): {err_short}", flush=True)

    out_json = out / "aot_v6e_results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
