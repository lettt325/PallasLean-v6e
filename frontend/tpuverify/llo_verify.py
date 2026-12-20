"""Cloud TPU Final LLO (`*-final_bundles.txt`) & Utilization Bundle Verifier.

When `libtpu` compiles a Pallas kernel offline (AOT) for TPU v6e (`v6e=1x1`) or
TPU v7x (`tpu7x:2x2x1`), it emits the actual VLIW instruction bundles
(`*-final_bundles.txt`) and static per-bundle hardware slot utilization tables
(`*-final_hlo-static-per-bundle-utilization.txt`).

This module parses those Final LLO bundles (the TPU machine-code analogue of
NVIDIA PTX/SASS) and extracts formal LLO-level obligations & hardware profiles:

* `llo-shalt-termination` : checks `shalt` (excluding `shalt.err` & comments)
* `llo-bounds-checks`     : extracts `BoundsCheck ... [deref of ...]` hardware DMA
                            bounds checks statically discharged by Level A `in-bounds`
* `llo-dma-sync-balance`  : tallies issued DMAs (`dma.hbm_to_vmem` / `dma.vmem_to_hbm`
                            / `dma.hbm_to_smem`) and completion waits (`dma.done.wait`
                            / `vsync*` excluding `vsyncpa`/`vsyncadd` / `sflag*`)
* `llo-ip-profile`        : extracts exact TPU hardware IP counts across MXU
                            (`mxu0`/`mxu1` systolic matmul/dot ops excluding
                            `vpop*`/`vmatprep*`/`vmatpush*`, dual-MXU occupancy %),
                            EUP (`vexp2`/`vexp`/`vrcp`/`vlog2`/`vrsqrt`), XLU, VALU,
                            VPOP, VLOAD/FILL, VSTORE/SPILL, and Scalar/Branch ops
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
from typing import NamedTuple


class LLOSummary(NamedTuple):
    """Hardware-level VLIW bundle summary parsed from a `libtpu` Final LLO dump."""

    kernel: str
    llo_file: str
    llo_kind: str  # "final_bundles" | "top_level_llo"
    num_bundles: int
    has_shalt: bool
    dma_bounds_checks: int
    mxu_ops: int
    mxu0_ops: int
    mxu1_ops: int
    dual_mxu_pct: float
    eup_ops: int
    xlu_ops: int
    valu_ops: int
    vpop_ops: int
    dma_starts: int
    dma_waits: int
    vload_ops: int
    vstore_ops: int
    vreg_fills: int
    vreg_spills: int
    branch_ops: int
    top_mnemonics: dict[str, int]


# Matches both plain (`0x1 : {`) and annotated (`0x21 LB: > {`, `0x9c PF: {`) VLIW bundles
_BUNDLE_RE = re.compile(r"^\s*(?:0x[0-9a-fA-F]+|\d+)[^:{\n]*:[^{\n]*\{(.*)")
# Strips leading `[thread:$0]`, `@p0`/`@!rp1`, `(!%p0)`/`(%p0)`, and `%v0, %v1 =` prefixes.
_INST_PREFIX_RE = re.compile(
    r"(?:\[[^\]]*\]\s*|@!?r?p\d+\s+|\(!?%[a-zA-Z0-9_]+\)\s*|%[a-zA-Z0-9_.,\s]*=\s*)"
)
# Matches lower/upper-case mnemonics including `.` and `-` interior separators,
# never ending on a trailing `.` or `-` (e.g. `inlined_call_operand.<no memory space>`).
_MNEMONIC_START_RE = re.compile(r"([a-zA-Z](?:[a-zA-Z0-9_.-]*[a-zA-Z0-9_])?)")
_PASS_STEM_RE = re.compile(r"^(\d+-.+?)-\d+-final(?:_bundles|_hlo-static-per-bundle-utilization)\.txt$")

# MRF push / prep / pop operations carry `.mxu0`/`.mxu1` unit suffixes in VLIW LLO
# but execute on XLU / VALU / VPOP slots rather than systolic MXU matmul slots.
_NON_MXU_SLOT_PREFIXES = (
    "vpop",
    "vmatprep",
    "vmatpush",
)

_VALU_PREFIXES = (
    "vadd",
    "vsub",
    "vmul",
    "vmax",
    "vmin",
    "vsel",
    "vcmp",
    "vpack",
    "vunpack",
    "vmov",
    "vmand",
    "vmor",
    "vmxor",
    "vsh",
    "vand",
    "vor",
    "vxor",
    "vcvt",
    "vnez",
    "vabs",
    "vneg",
    "vclamp",
)


def _strip_comments(text: str) -> str:
    """Strip nested `/* ... */`, `// ...`, full-line `# ...` comments, and quoted string contents.

    Preserves mid-line `#` operand symbols such as `[smem:[#allocation19_spill]]`
    and line breaks so bundle boundaries and `_spill` detection remain exact.
    """
    out: list[str] = []
    i = 0
    n = len(text)
    block_depth = 0
    at_line_start = True
    while i < n:
        if block_depth > 0:
            if text.startswith("/*", i):
                block_depth += 1
                i += 2
            elif text.startswith("*/", i):
                block_depth -= 1
                i += 2
            elif text[i] == "\n":
                # Preserve line breaks so bundle boundaries remain intact.
                out.append("\n")
                at_line_start = True
                i += 1
            else:
                i += 1
        elif text.startswith("/*", i):
            block_depth = 1
            at_line_start = False
            i += 2
        elif text.startswith("//", i) or (at_line_start and text[i] == "#"):
            nl = text.find("\n", i + 1)
            if nl == -1:
                break
            out.append("\n")
            at_line_start = True
            i = nl + 1
        elif text[i] == '"':
            # Replace string literal contents with `""` so annotations inside quotes
            # cannot be misparsed as mnemonics, braces, or instructions.
            out.append('"')
            at_line_start = False
            i += 1
            while i < n:
                ch = text[i]
                if ch == "\\":
                    if i + 1 < n and text[i + 1] == "\n":
                        out.append("\n")
                    i += 2
                    continue
                if ch == "\n":
                    out.append("\n")
                elif ch == '"':
                    i += 1
                    break
                i += 1
            out.append('"')
        else:
            ch = text[i]
            out.append(ch)
            if ch == "\n":
                at_line_start = True
            elif ch not in (" ", "\t", "\r"):
                at_line_start = False
            i += 1
    return "".join(out)


def _is_ignored_mnemonic(op: str) -> bool:
    """Return True for NOPs and non-hardware compiler scheduling / ABI pseudo-ops."""
    if op in ("snop", "vnop", "inlined_call", "inlined_call_operand", "compiler"):
        return True
    return op.startswith(
        (
            "inlined_call.",
            "inlined_call_operand.",
            "compiler-",
            "compiler_",
            "compiler.",
        )
    )


def _extract_mnemonic(inst: str) -> str | None:
    """Extract the lower-cased instruction mnemonic after stripping prefixes."""
    s = inst.strip()
    if not s or s.startswith(("$", "#", ".", "}")):
        return None
    while s:
        m_pre = _INST_PREFIX_RE.match(s)
        if not m_pre:
            break
        s = s[m_pre.end() :].lstrip()
    if not s or s.startswith(("$", "#", ".")):
        return None
    m = _MNEMONIC_START_RE.match(s)
    if not m:
        return None
    # Reject block labels like `region4:` in top-level LLO dumps.
    if s[m.end() :].lstrip().startswith(":"):
        return None
    return m.group(1).lower()


def _iter_bundle_instructions(body: str) -> list[str]:
    """Split a single- or multi-line VLIW bundle body into instruction strings."""
    insts: list[str] = []
    for chunk in body.split(";;"):
        for ln in chunk.splitlines():
            s = ln.strip()
            if s:
                insts.append(s)
    return insts


def _parse_utilization_table(utilization_path: Path) -> dict | None:
    """Parse a `*-final_hlo-static-per-bundle-utilization.txt` slot table."""
    if not utilization_path.is_file():
        return None
    lines = [
        ln.strip()
        for ln in utilization_path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if ln.strip()
    ]
    cap_idx = next((i for i, ln in enumerate(lines) if ln.startswith("MXU,")), None)
    util_idx = next((i for i, ln in enumerate(lines) if ln.startswith("== UTILIZATION:")), None)
    if cap_idx is None or util_idx is None:
        return None

    cols = [c.strip() for c in lines[cap_idx].split(",")]
    ncols = len(cols)
    rows: list[list[int]] = []
    for ln in lines[util_idx + 1 :]:
        parts = ln.split()
        if len(parts) != ncols:
            continue
        try:
            rows.append([int(x) for x in parts])
        except ValueError:
            continue
    if not rows:
        return None

    totals = {col: sum(row[i] for row in rows) for i, col in enumerate(cols)}
    n_bundles = len(rows)
    mxu_col = cols.index("MXU") if "MXU" in cols else None
    dual_mxu_pct = (
        100.0 * sum(1 for row in rows if row[mxu_col] >= 2) / n_bundles
        if mxu_col is not None and n_bundles > 0
        else 0.0
    )
    return {
        "num_bundles": n_bundles,
        "totals": totals,
        "dual_mxu_pct": round(dual_mxu_pct, 3),
    }


def _has_mxu_unit(mnemonic: str, unit: str) -> bool:
    return mnemonic.endswith(f".{unit}") or f".{unit}." in mnemonic


def _is_mxu_unit_op(mnemonic: str, unit: str) -> bool:
    """Return True iff `mnemonic` is a systolic MXU matmul/dot op on `unit` (`mxu0`/`mxu1`)."""
    return not mnemonic.startswith(_NON_MXU_SLOT_PREFIXES) and _has_mxu_unit(mnemonic, unit)


def _is_mxu_op(mnemonic: str) -> bool:
    """Return True iff `mnemonic` is a systolic MXU matmul/dot op (excluding MRF prep/push/pop)."""
    if mnemonic.startswith(_NON_MXU_SLOT_PREFIXES):
        return False
    return (
        mnemonic.startswith(("vdwg", "vmatmul", "vmxu", "vgmm"))
        or _has_mxu_unit(mnemonic, "mxu0")
        or _has_mxu_unit(mnemonic, "mxu1")
    )


def _consume_bundle_text(text: str, depth: int) -> tuple[str, int]:
    """Scan `text` updating `{}` nesting depth; stop when `depth` reaches 0."""
    for i, ch in enumerate(text):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[:i], 0
    return text, depth


def parse_final_bundles(
    kernel: str,
    path: str | Path,
    utilization_path: str | Path | None = None,
) -> LLOSummary:
    """Parse a `*-final_bundles.txt` (or `*-final-top-level-llo.txt`) dump into an `LLOSummary`.

    When `utilization_path` is provided (a paired
    `*-final_hlo-static-per-bundle-utilization.txt`), exact per-slot hardware
    totals (`MXU`, `EUP`, `XLU`, `VALU`, `VPOP`, `VLOAD`, `VLOAD:FILL`,
    `VSTORE`, `VSTORE:SPILL`) and `dual_mxu_pct` are taken from the compiler's
    utilization table while mnemonic-level metrics (`mxu0_ops`, `mxu1_ops`,
    `dma_starts`, `dma_waits`, `dma_bounds_checks`, `has_shalt`, `branch_ops`)
    are parsed from the comment-stripped bundle stream.
    """
    p = Path(path)
    raw_text = p.read_text(encoding="utf-8", errors="ignore")
    dma_bounds_checks = len(re.findall(r"BoundsCheck\s+\d+\s+\[deref of", raw_text))

    # Strip both /* ... */ and // ... comments before scanning bundles or mnemonics.
    clean = _strip_comments(raw_text)

    mnemonics: Counter[str] = Counter()
    bundle_bodies: list[str] = []
    in_bundle = False
    brace_depth = 0
    cur_parts: list[str] = []

    for line in clean.splitlines():
        if not in_bundle:
            bm = _BUNDLE_RE.match(line)
            if not bm:
                continue
            rest = bm.group(1)
            chunk, brace_depth = _consume_bundle_text(rest, 1)
            if brace_depth == 0:
                bundle_bodies.append(chunk)
            else:
                in_bundle = True
                cur_parts = [chunk]
        else:
            chunk, brace_depth = _consume_bundle_text(line, brace_depth)
            cur_parts.append(chunk)
            if brace_depth == 0:
                bundle_bodies.append("\n".join(cur_parts))
                cur_parts = []
                in_bundle = False

    if in_bundle and cur_parts:
        # Handle a truncated trailing bundle cleanly instead of silently dropping it.
        bundle_bodies.append("\n".join(cur_parts))

    bundle_count = len(bundle_bodies)
    dual_mxu_bundles = 0

    for body in bundle_bodies:
        has_m0 = False
        has_m1 = False
        for inst in _iter_bundle_instructions(body):
            op = _extract_mnemonic(inst)
            if op is None or _is_ignored_mnemonic(op):
                continue
            mnemonics[op] += 1
            if _is_mxu_unit_op(op, "mxu0"):
                has_m0 = True
            elif _is_mxu_unit_op(op, "mxu1"):
                has_m1 = True
        if has_m0 and has_m1:
            dual_mxu_bundles += 1

    if bundle_count > 0:
        llo_kind = "final_bundles"
        num_bundles = bundle_count
    else:
        llo_kind = "top_level_llo"
        for line in clean.splitlines():
            s = line.strip()
            if not s or s.startswith(("$", "#", ".", "}")):
                continue
            op = _extract_mnemonic(s)
            if op is not None and not _is_ignored_mnemonic(op):
                mnemonics[op] += 1
        num_bundles = sum(mnemonics.values())

    # Only match actual `shalt` instructions in comment-stripped code (never `shalt.err`).
    has_shalt = mnemonics.get("shalt", 0) > 0
    mxu0_ops = sum(v for k, v in mnemonics.items() if _is_mxu_unit_op(k, "mxu0"))
    mxu1_ops = sum(v for k, v in mnemonics.items() if _is_mxu_unit_op(k, "mxu1"))
    vpop_ops = sum(v for k, v in mnemonics.items() if k.startswith("vpop"))
    mxu_ops = sum(v for k, v in mnemonics.items() if _is_mxu_op(k))
    eup_ops = sum(
        v
        for k, v in mnemonics.items()
        if not k.startswith("vpop")
        and any(
            tok in k
            for tok in (
                "vexp",
                "eexp",
                "vpow2",
                "vrsqrt",
                "ersqrt",
                "vrcp",
                "vrecip",
                "vlog",
                "vtanh",
                "eup",
            )
        )
    )
    xlu_ops = sum(
        v for k, v in mnemonics.items() if "xlu" in k and not k.startswith("vpop")
    )
    valu_ops = sum(
        v
        for k, v in mnemonics.items()
        if k.startswith(_VALU_PREFIXES) and "xlane" not in k and "xlu" not in k
    )
    dma_starts = sum(
        v
        for k, v in mnemonics.items()
        if "dma" in k and "done" not in k and "wait" not in k
    )
    dma_waits = sum(
        v
        for k, v in mnemonics.items()
        if not k.startswith(("vsyncpa", "vsyncadd"))
        and ("dma.done" in k or "dma_done" in k or "vsync" in k or "sflag" in k)
    )
    vload_ops = sum(v for k, v in mnemonics.items() if k.startswith(("vld", "vload")))
    vstore_ops = sum(v for k, v in mnemonics.items() if k.startswith(("vst", "vstore")))
    vreg_fills = len(re.findall(r"\bvld\b[^\n;]*_spill", clean))
    vreg_spills = len(re.findall(r"\bvst\b[^\n;]*_spill", clean))
    branch_ops = sum(v for k, v in mnemonics.items() if k.startswith(("sbr", "scall")))
    dual_mxu_pct = (
        round(100.0 * dual_mxu_bundles / num_bundles, 3) if num_bundles > 0 else 0.0
    )

    if utilization_path is not None:
        util = _parse_utilization_table(Path(utilization_path))
        if util is not None:
            totals = util["totals"]
            if llo_kind == "final_bundles" and util["num_bundles"] > 0:
                num_bundles = util["num_bundles"]
            mxu_ops = totals.get("MXU", mxu_ops)
            eup_ops = totals.get("EUP", eup_ops)
            xlu_ops = totals.get("XLU", xlu_ops)
            valu_ops = totals.get("VALU", valu_ops)
            vpop_ops = totals.get("VPOP", vpop_ops)
            vload_ops = totals.get("VLOAD", vload_ops)
            vstore_ops = totals.get("VSTORE", vstore_ops)
            vreg_fills = totals.get("VLOAD:FILL", vreg_fills)
            vreg_spills = totals.get("VSTORE:SPILL", vreg_spills)
            dual_mxu_pct = util["dual_mxu_pct"]

    return LLOSummary(
        kernel=kernel,
        llo_file=p.name,
        llo_kind=llo_kind,
        num_bundles=num_bundles,
        has_shalt=has_shalt,
        dma_bounds_checks=dma_bounds_checks,
        mxu_ops=mxu_ops,
        mxu0_ops=mxu0_ops,
        mxu1_ops=mxu1_ops,
        dual_mxu_pct=dual_mxu_pct,
        eup_ops=eup_ops,
        xlu_ops=xlu_ops,
        valu_ops=valu_ops,
        vpop_ops=vpop_ops,
        dma_starts=dma_starts,
        dma_waits=dma_waits,
        vload_ops=vload_ops,
        vstore_ops=vstore_ops,
        vreg_fills=vreg_fills,
        vreg_spills=vreg_spills,
        branch_ops=branch_ops,
        top_mnemonics=dict(mnemonics.most_common(12)),
    )


def _pair_utilization_file(bundle_path: Path, util_files: list[Path]) -> Path | None:
    """Find the `*-final_hlo-static-per-bundle-utilization.txt` paired with `bundle_path`."""
    m = _PASS_STEM_RE.match(bundle_path.name)
    if m:
        stem = m.group(1)
        for uf in util_files:
            um = _PASS_STEM_RE.match(uf.name)
            if um and um.group(1) == stem:
                return uf

    prefix = bundle_path.name.split("-", 1)[0]
    candidates = [
        uf
        for uf in util_files
        if uf.name.split("-", 1)[0] == prefix and ("late-" in uf.name) == ("late-" in bundle_path.name)
    ]
    return candidates[0] if candidates else None


def collect_llo_summaries(
    kernel: str,
    llo_dir: str | Path,
    seen: set[Path] | None = None,
) -> list[LLOSummary]:
    """Collect newly emitted Final LLO bundle summaries from `llo_dir`.

    Prefers non-`late-` `*-final_bundles.txt` files (ignoring `schedule-analysis`
    reports) and pairs each with its matching
    `*-final_hlo-static-per-bundle-utilization.txt` by HLO stem / numeric prefix.
    Falls back to `late-` bundle files if no main bundle files exist, and to
    `*-final-top-level-llo.txt` only if no `final_bundles.txt` exists at all.

    If `seen` is provided, files already present in `seen` are skipped and newly
    discovered files are added to `seen` in place.
    """
    root = Path(llo_dir)
    if not root.exists():
        return []

    seen_set = seen if seen is not None else set()

    def _is_new(p: Path) -> bool:
        return p not in seen_set and p.resolve() not in seen_set

    all_bundles = sorted(
        f
        for f in root.rglob("*-final_bundles.txt")
        if "schedule-analysis" not in f.name and _is_new(f)
    )
    util_files = sorted(root.rglob("*-final_hlo-static-per-bundle-utilization.txt"))

    non_late_bundles = [f for f in all_bundles if "late-" not in f.name]
    chosen_bundles = non_late_bundles if non_late_bundles else all_bundles

    if chosen_bundles:
        summaries: list[LLOSummary] = []
        for bf in chosen_bundles:
            uf = _pair_utilization_file(bf, util_files)
            summaries.append(parse_final_bundles(kernel, bf, utilization_path=uf))
        if seen is not None:
            for f in all_bundles:
                seen.add(f)
                seen.add(f.resolve())
            for tf in root.rglob("*-final-top-level-llo.txt"):
                seen.add(tf)
                seen.add(tf.resolve())
        return summaries

    top_level = sorted(
        f for f in root.rglob("*-final-top-level-llo.txt") if _is_new(f)
    )
    summaries = [parse_final_bundles(kernel, tf) for tf in top_level]
    if seen is not None:
        for f in top_level:
            seen.add(f)
            seen.add(f.resolve())
    return summaries
