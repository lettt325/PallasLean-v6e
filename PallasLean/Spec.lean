import Mathlib

/-!
# TensorLean-Style 5-Tuple Kernel Specification & Cloud TPU Architecture Models

Following TensorLean (Qiang et al., 2026), a TPU kernel specification decouples
mathematical tensor computation over `ℝ` from machine memory layouts and
floating-point rounding via five components:

* `spec_math`   : mathematical computation `(State → Input → Output)` over `ℝ`
* `spec_mut`    : in-place HBM state update `(State → Input → State)`
* `spec_layout` : mapping from logical tensor coordinates to HBM block / VMEM tile offsets
* `spec_tol`    : allowed floating-point deviation `ε ≥ 0`
* `requires`    : precondition on `State` and `Input` (shapes, bounds, SMEM prefetch invariants)

We also formalize `assert_cut` (the cut rule for `pallaslean_assert` proof hints)
and parametric hardware models for **TPU v6e (Trillium, `ChipVersion.TPU_V6E`)**
and **TPU v7x (`ChipVersion.TPU_7X`)**, while retaining full backward compatibility
with the original `TPUv7xArch` / `v7x` / `fitsV7xMemory` definitions.
-/

noncomputable section

namespace PallasLean

/-- **Parametric Cloud TPU per-TensorCore hardware architecture model.** -/
structure TPUArch where
  name : String
  generation : ℕ
  tensorCoresPerChip : ℕ := 1
  numSublanes : ℕ := 8
  numLanes : ℕ := 128
  mxuColumnSize : ℕ := 256
  numMXUs : ℕ := 2
  numAccumulators : ℕ
  vmemCapacityBytes : ℕ
  scopedVmemCapacityBytes : ℕ
  smemCapacityBytes : ℕ := 1048576
  /-- HBM capacity **per TensorCore** in bytes (multiply by `tensorCoresPerChip` for per-chip HBM). -/
  hbmCapacityBytes : ℕ

/-- Total HBM capacity per physical chip (`tensorCoresPerChip * hbmCapacityBytes`). -/
def chipHbmCapacityBytes (arch : TPUArch) : ℕ :=
  arch.tensorCoresPerChip * arch.hbmCapacityBytes

/-- Canonical **TPU v6e (Trillium)** per-TensorCore hardware configuration (`ChipVersion.TPU_V6E`).
TPU v6e has 1 TensorCore/chip, 128 MiB physical VMEM (64 MiB default XLA scoped VMEM limit),
1 MiB SMEM, dual 256×256 MXUs, 0 dedicated accumulator registers, and 32 GB (34.4e9 B) HBM per chip. -/
def v6e : TPUArch := {
  name := "TPU v6e"
  generation := 6
  tensorCoresPerChip := 1
  numSublanes := 8
  numLanes := 128
  mxuColumnSize := 256
  numMXUs := 2
  numAccumulators := 0
  vmemCapacityBytes := 134217728       -- 128 MiB physical VMEM per TensorCore
  scopedVmemCapacityBytes := 67108864  -- 64 MiB default XLA scoped VMEM limit
  smemCapacityBytes := 1048576         -- 1 MiB SMEM per TensorCore
  hbmCapacityBytes := 34400000000      -- ~32 GiB HBM per TensorCore (= per chip)
}

/-- Canonical **TPU v7x (Ironwood, `TPU7x`)** per-TensorCore hardware configuration as a `TPUArch`.
TPU v7x has 2 independent TensorCores/chip, 64 MiB VMEM per TensorCore, 1 MiB SMEM per TensorCore,
128 accumulators, and **96 GiB (103 GB) HBM per TensorCore = 192 GiB (206 GB) HBM per chip**. -/
def v7xArch : TPUArch := {
  name := "TPU7x"
  generation := 7
  tensorCoresPerChip := 2
  numSublanes := 8
  numLanes := 128
  mxuColumnSize := 256
  numMXUs := 2
  numAccumulators := 128
  vmemCapacityBytes := 67108864        -- 64 MiB per TensorCore
  scopedVmemCapacityBytes := 67108864  -- 64 MiB scoped VMEM limit
  smemCapacityBytes := 1048576         -- 1 MiB per TensorCore
  hbmCapacityBytes := 103000000000     -- 96 GiB (103 GB) per TensorCore; 192 GiB (206 GB) per chip
}

theorem v6e_chip_hbm : chipHbmCapacityBytes v6e = 34400000000 := by decide

theorem v7xArch_chip_hbm : chipHbmCapacityBytes v7xArch = 206000000000 := by decide

/-- Check whether a kernel's VMEM and SMEM footprint fits within the physical memory
capacity of one TensorCore on `arch`. -/
def fitsArchMemory (arch : TPUArch) (vmemBytes smemBytes : ℕ) : Prop :=
  vmemBytes ≤ arch.vmemCapacityBytes ∧ smemBytes ≤ arch.smemCapacityBytes

instance (arch : TPUArch) (v s : ℕ) : Decidable (fitsArchMemory arch v s) := by
  unfold fitsArchMemory; infer_instance

/-- Check whether a kernel's VMEM and SMEM footprint fits within both an explicit XLA
scoped VMEM budget (`scopedLimitBytes`) and the physical memory capacity of `arch`. -/
def fitsArchScopedMemory (arch : TPUArch) (scopedLimitBytes vmemBytes smemBytes : ℕ) : Prop :=
  vmemBytes ≤ scopedLimitBytes ∧
    vmemBytes ≤ arch.vmemCapacityBytes ∧
    smemBytes ≤ arch.smemCapacityBytes

instance (arch : TPUArch) (lim v s : ℕ) : Decidable (fitsArchScopedMemory arch lim v s) := by
  unfold fitsArchScopedMemory; infer_instance

/-- Check whether a kernel's VMEM and SMEM footprint fits on one TPU v6e TensorCore
(128 MiB physical VMEM, 1 MiB SMEM). -/
def fitsV6eMemory (vmemBytes smemBytes : ℕ) : Prop :=
  fitsArchMemory v6e vmemBytes smemBytes

instance (v s : ℕ) : Decidable (fitsV6eMemory v s) := by
  unfold fitsV6eMemory; infer_instance

/-- Check whether a kernel's VMEM and SMEM footprint fits within a scoped TPU v6e VMEM
limit (e.g. 64 MiB default, 96 MiB, or 112 MiB) as well as physical v6e memory. -/
def fitsV6eScopedMemory (scopedLimitBytes vmemBytes smemBytes : ℕ) : Prop :=
  fitsArchScopedMemory v6e scopedLimitBytes vmemBytes smemBytes

instance (lim v s : ℕ) : Decidable (fitsV6eScopedMemory lim v s) := by
  unfold fitsV6eScopedMemory; infer_instance

/-- Any footprint satisfying a scoped TPU v6e memory budget also satisfies the physical
TPU v6e memory capacity constraint. -/
theorem fitsV6eMemory_of_scoped {limit v s : ℕ}
    (h : fitsV6eScopedMemory limit v s) : fitsV6eMemory v s :=
  ⟨h.2.1, h.2.2⟩

/-- **TPU v7x (`TPU7x`) per-TensorCore hardware architecture parameters**
(legacy structure retained for backward compatibility). -/
structure TPUv7xArch where
  tensorCoresPerChip : ℕ := 2
  numSublanes : ℕ := 8
  numLanes : ℕ := 128
  mxuColumnSize : ℕ := 256
  numMXUs : ℕ := 2
  numAccumulators : ℕ := 128
  vmemCapacityBytes : ℕ := 67108864   -- 64 MiB per TensorCore
  smemCapacityBytes : ℕ := 1048576    -- 1 MiB per TensorCore
  /-- Per-TensorCore HBM (96 GiB / 103 GB); per-chip HBM is `2 * 103 GB = 206 GB` (192 GiB). -/
  hbmCapacityBytes : ℕ := 103000000000

/-- Canonical TPU v7x TensorCore configuration (legacy definition). -/
def v7x : TPUv7xArch := {}

/-- Per-chip HBM capacity for legacy `TPUv7xArch` (`206 GB` / 192 GiB). -/
def TPUv7xArch.chipHbmCapacityBytes (arch : TPUv7xArch) : ℕ :=
  arch.tensorCoresPerChip * arch.hbmCapacityBytes

/-- Check whether a kernel's VMEM and SMEM footprint fits on one TPU v7x TensorCore. -/
def fitsV7xMemory (vmemBytes smemBytes : ℕ) : Prop :=
  vmemBytes ≤ v7x.vmemCapacityBytes ∧ smemBytes ≤ v7x.smemCapacityBytes

instance (v s : ℕ) : Decidable (fitsV7xMemory v s) := by
  unfold fitsV7xMemory; infer_instance

/-- **TensorLean 5-tuple specification** for a TPU kernel with read-only `Input`,
in-place mutable `State` (e.g. KV cache), and freshly written `Output` (indexed by `ι`). -/
structure KernelSpec (State Input : Type*) (ι : Type*) where
  /-- Pure mathematical computation over `ℝ` for each output index `i : ι`. -/
  spec_math : State → Input → ι → ℝ
  /-- In-place HBM state update (`State → Input → State`). -/
  spec_mut : State → Input → State
  /-- Logical-to-physical memory layout map `(output index → HBM flat address)`. -/
  spec_layout : ι → ℕ
  /-- Maximum allowed floating-point deviation `ε` per output element. -/
  spec_tol : ℝ
  /-- Precondition on `State` and `Input` (includes SMEM scalar-prefetch invariants). -/
  requires : State → Input → Prop

/-- Extensional correctness of a floating-point kernel execution `(execOut, execMut)`
against a `KernelSpec`: under `K.requires s inp`, every output element is within
`K.spec_tol` of `K.spec_math s inp i` and the mutated state equals `K.spec_mut s inp`. -/
def SatisfiesSpec {State Input ι : Type*} (K : KernelSpec State Input ι)
    (execOut : State → Input → ι → ℝ) (execMut : State → Input → State) : Prop :=
  ∀ s inp, K.requires s inp →
    (∀ i : ι, |execOut s inp i - K.spec_math s inp i| ≤ K.spec_tol) ∧
    execMut s inp = K.spec_mut s inp

/-- **Bridge theorem (Math-to-Machine Triangle for `KernelSpec`).**
If for every valid `(s, inp)` and index `i`:
1. `|execOut s inp i - realOut s inp i| ≤ εr` (Level D: round-off error bound),
2. `|realOut s inp i - maskOut s inp i| ≤ εm` (Level C/D: finite-mask error bound),
3. `maskOut s inp i = K.spec_math s inp i` (Level B/C: algebraic exactness over `ℝ`),
4. `εr + εm ≤ K.spec_tol`, and
5. `execMut s inp = K.spec_mut s inp` (Level A/B: pipeline scatter / state update),
then the kernel satisfies `K`. -/
theorem satisfiesSpec_of_triangle {State Input ι : Type*}
    (K : KernelSpec State Input ι)
    (execOut realOut maskOut : State → Input → ι → ℝ)
    (execMut : State → Input → State)
    (εr εm : ℝ)
    (hround : ∀ s inp, K.requires s inp → ∀ i, |execOut s inp i - realOut s inp i| ≤ εr)
    (hmask : ∀ s inp, K.requires s inp → ∀ i, |realOut s inp i - maskOut s inp i| ≤ εm)
    (halg : ∀ s inp, K.requires s inp → ∀ i, maskOut s inp i = K.spec_math s inp i)
    (htol : εr + εm ≤ K.spec_tol)
    (hmut : ∀ s inp, K.requires s inp → execMut s inp = K.spec_mut s inp) :
    SatisfiesSpec K execOut execMut := by
  intro s inp hreq
  refine ⟨fun i => ?_, hmut s inp hreq⟩
  have hr := hround s inp hreq i
  have hm := hmask s inp hreq i
  have ha := halg s inp hreq i
  rw [← ha]
  calc |execOut s inp i - maskOut s inp i|
      = |(execOut s inp i - realOut s inp i) + (realOut s inp i - maskOut s inp i)| := by ring_nf
    _ ≤ |execOut s inp i - realOut s inp i| + |realOut s inp i - maskOut s inp i| := abs_add_le _ _
    _ ≤ εr + εm := add_le_add hr hm
    _ ≤ K.spec_tol := htol

/-- **`pallaslean_assert` Cut Rule.**
Proving an intermediate assertion `P_assert` once from the kernel context `Γ`
allows every downstream verification condition `P_goal` to assume `P_assert`
instead of expanding the upstream computation tree. -/
theorem assert_cut {Γ P_assert P_goal : Prop}
    (h_assert : Γ → P_assert) (h_goal : Γ → P_assert → P_goal) :
    Γ → P_goal :=
  fun hγ => h_goal hγ (h_assert hγ)

end PallasLean

end
