"""Cloud TPU hardware architecture specifications for PallasLean / `tpuverify`.

Mirrors the formal Lean 4 hardware models in `PallasLean/Spec.lean`
(`PallasLean.TPUArch`, `PallasLean.v6e`, `PallasLean.v7xArch`) so Mosaic
lowering, VMEM/SMEM capacity verification, LLO analysis, and Lean 4 certificate
generation all share a single authoritative architecture table.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TPUArchSpec:
    """Immutable per-TensorCore specification of a Cloud TPU target architecture.

    Attributes:
        key: Short canonical architecture key (e.g. `"v6e"`, `"v7x"`).
        device_kind: JAX `tpu_info` device kind string (e.g. `"TPU v6e"`, `"TPU7x"`).
        aot_topology: Default `libtpu` AOT topology string (e.g. `"v6e=1x1"`).
        generation: Hardware generation number (6 for v6e, 7 for v7x).
        num_cores: TensorCores per Pallas call context (default 1).
        num_sublanes: VREG sublane count (8).
        num_lanes: VREG lane count (128).
        mxu_column_size: Systolic MXU dimension (256 for v6e and v7x).
        num_mxus: Number of MXUs per TensorCore (2).
        num_accumulators: Dedicated accumulator registers (0 on v6e, 128 on v7x).
        vmem_capacity_bytes: Physical VMEM capacity per TensorCore in bytes.
        scoped_vmem_default_bytes: Default XLA scoped VMEM limit in bytes.
        smem_capacity_bytes: Physical SMEM capacity per TensorCore in bytes.
        hbm_capacity_bytes: HBM capacity per TensorCore in bytes (matches `jax._src.tpu_info`).
        lean_mem_pred: Lean 4 physical memory predicate name in `PallasLean`.
        lean_scoped_pred: Lean 4 scoped memory predicate name in `PallasLean`.
        tensor_cores_per_chip: Physical TensorCores per chip (1 on v6e, 2 on v7x Ironwood).
    """

    key: str
    device_kind: str
    aot_topology: str
    generation: int
    num_cores: int
    num_sublanes: int
    num_lanes: int
    mxu_column_size: int
    num_mxus: int
    num_accumulators: int
    vmem_capacity_bytes: int
    scoped_vmem_default_bytes: int
    smem_capacity_bytes: int
    hbm_capacity_bytes: int
    lean_mem_pred: str
    lean_scoped_pred: str
    tensor_cores_per_chip: int = 1

    @property
    def chip_hbm_capacity_bytes(self) -> int:
        """Total HBM capacity per physical chip across all TensorCores."""
        return self.hbm_capacity_bytes * self.tensor_cores_per_chip


TPU_V6E = TPUArchSpec(
    key="v6e",
    device_kind="TPU v6e",
    aot_topology="v6e=1x1",
    generation=6,
    num_cores=1,
    num_sublanes=8,
    num_lanes=128,
    mxu_column_size=256,
    num_mxus=2,
    num_accumulators=0,
    vmem_capacity_bytes=134_217_728,        # 128 MiB physical VMEM per TensorCore
    scoped_vmem_default_bytes=67_108_864,   # 64 MiB default XLA scoped VMEM
    smem_capacity_bytes=1_048_576,          # 1 MiB SMEM per TensorCore
    hbm_capacity_bytes=34_400_000_000,      # 32 GiB HBM per TensorCore & per chip
    lean_mem_pred="fitsV6eMemory",
    lean_scoped_pred="fitsV6eScopedMemory",
    tensor_cores_per_chip=1,
)

TPU_V7X = TPUArchSpec(
    key="v7x",
    device_kind="TPU7x",
    aot_topology="tpu7x:2x2x1",
    generation=7,
    num_cores=1,
    num_sublanes=8,
    num_lanes=128,
    mxu_column_size=256,
    num_mxus=2,
    num_accumulators=128,
    vmem_capacity_bytes=67_108_864,         # 64 MiB physical VMEM per TensorCore
    scoped_vmem_default_bytes=67_108_864,   # 64 MiB scoped VMEM
    smem_capacity_bytes=1_048_576,          # 1 MiB SMEM per TensorCore
    hbm_capacity_bytes=103_000_000_000,     # 96 GiB / 103 GB per TensorCore (192 GiB / 206 GB per chip)
    lean_mem_pred="fitsV7xMemory",
    lean_scoped_pred="fitsV7xMemory",
    tensor_cores_per_chip=2,
)

DEFAULT_TARGET: str = "v6e"

_V6E_ALIASES = frozenset({
    "v6e",
    "6e",
    "tpu6e",
    "tpuv6e",
    "tpu v6e",
    "tpu_v6e",
    "tpu-v6e",
    "tpu v6 lite",
    "tpu_v6_lite",
    "trillium",
})

_V7X_ALIASES = frozenset({
    "v7x",
    "7x",
    "tpu7x",
    "tpuv7x",
    "tpu v7x",
    "tpu_v7x",
    "tpu_7x",
    "tpu-v7x",
    "tpu-7x",
})


def get_arch(target: str | TPUArchSpec = DEFAULT_TARGET) -> TPUArchSpec:
    """Resolve a target name or `TPUArchSpec` into a canonical `TPUArchSpec`.

    Accepts canonical keys (`"v6e"`, `"v7x"`), JAX device kinds (`"TPU v6e"`,
    `"TPU v6 lite"`, `"TPU7x"`), chip aliases (`"tpu6e"`, `"tpu7x"`), and
    topology / slice variants (`"v6e-1"`, `"v6e-8"`, `"v6e=1x1"`,
    `"tpu7x:2x2x1"`).

    Raises:
        ValueError: If `target` does not match a supported TPU architecture.
    """
    if isinstance(target, TPUArchSpec):
        return target
    if not isinstance(target, str):
        raise ValueError(f"Unsupported TPU target architecture: {target!r}")

    norm = " ".join(target.strip().lower().split())
    if norm in _V6E_ALIASES or norm.startswith(("v6e-", "v6e=", "v6e:", "tpu6e-", "tpu6e:", "tpu v6e")):
        return TPU_V6E
    if norm in _V7X_ALIASES or norm.startswith(("v7x-", "v7x=", "v7x:", "tpu7x-", "tpu7x:", "tpu7x=", "tpu v7x")):
        return TPU_V7X

    raise ValueError(
        f"Unsupported TPU target architecture {target!r}; expected a v6e or v7x variant"
    )
