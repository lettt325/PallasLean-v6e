import Mathlib

/-!
# Causal block skipping

`flash_attention` skips grid block `(r, c)` (q rows `[r bq, (r+1) bq)`, kv
columns `[c bk, (c+1) bk)`) unless `below_or_on_diag`:
`(r + 1) * bq - 1 > c * bk`. Skipping is sound iff every entry of a skipped
block is causally masked, `col > row`.

The test is strict, so the corner case `(r+1) bq - 1 = c bk` (an on-diagonal
entry) is skipped. By Bézout's identity, for positive `bq` and `bk` that corner
case is impossible **iff `gcd(bq, bk) > 1`** (in particular, Mosaic's 8-sublane
alignment `8 ∣ bq` and `8 ∣ bk` implies `8 ∣ gcd(bq, bk)` and hence suffices,
but is not necessary — e.g., `bq = bk = 3` and `bq = 130, bk = 128` are sound).
-/

namespace PallasLean.CausalSkip

/-- The kernel's run predicate, in ℕ (all operands are non-negative). -/
def runs (r bq c bk : ℕ) : Prop := (r + 1) * bq > c * bk + 1

instance (r bq c bk : ℕ) : Decidable (runs r bq c bk) := by unfold runs; infer_instance

/-- **Exact sufficiency criterion (`1 < Nat.gcd bq bk`).**
Whenever `Nat.gcd bq bk > 1`, `(r + 1) * bq - c * bk = 1` has no solution,
so every entry of a skipped block is strictly above the causal diagonal. -/
theorem skip_sound_gcd {r bq c bk : ℕ} (hg : 1 < Nat.gcd bq bk)
    (hskip : ¬ runs r bq c bk) (i j : ℕ) (hi : i < bq) (hj : j < bk) :
    c * bk + j > r * bq + i := by
  set g := Nat.gcd bq bk
  obtain ⟨a, ha⟩ := Nat.gcd_dvd_left bq bk
  obtain ⟨b, hb⟩ := Nat.gcd_dvd_right bq bk
  unfold runs at hskip
  have hle : (r + 1) * bq ≤ c * bk + 1 := Nat.le_of_not_lt hskip
  have hmul_le : (r + 1) * a ≤ c * b := by
    by_contra hgt
    have hge : c * b + 1 ≤ (r + 1) * a := Nat.succ_le_of_lt (Nat.lt_of_not_ge hgt)
    have h1 : g * (c * b + 1) ≤ g * ((r + 1) * a) := Nat.mul_le_mul_left g hge
    have e1 : (r + 1) * bq = g * ((r + 1) * a) := by rw [ha]; ring
    have e2 : c * bk = g * (c * b) := by rw [hb]; ring
    rw [← e1] at h1
    have h2 : g * (c * b + 1) = c * bk + g := by rw [mul_add, mul_one, ← e2]
    rw [h2] at h1
    omega
  have hblk : (r + 1) * bq ≤ c * bk := by
    calc (r + 1) * bq = g * ((r + 1) * a) := by rw [ha]; ring
      _ ≤ g * (c * b) := Nat.mul_le_mul_left g hmul_le
      _ = c * bk := by rw [hb]; ring
  have hr : r * bq + i < (r + 1) * bq := by
    calc r * bq + i < r * bq + bq := by omega
      _ = (r + 1) * bq := by ring
  omega

/-- **Sound under the TPU 8-sublane tiling constraint** (corollary of `skip_sound_gcd`). -/
theorem skip_sound {r bq c bk : ℕ} (hq : 8 ∣ bq) (hk : 8 ∣ bk) (hskip : ¬ runs r bq c bk)
    (i j : ℕ) (hi : i < bq) (hj : j < bk) : c * bk + j > r * bq + i := by
  have hdvd : 8 ∣ Nat.gcd bq bk := Nat.dvd_gcd hq hk
  have hpos : 0 < Nat.gcd bq bk := Nat.gcd_pos_of_pos_left bk (Nat.zero_lt_of_lt hi)
  have hge : 8 ≤ Nat.gcd bq bk := Nat.le_of_dvd hpos hdvd
  exact skip_sound_gcd (by omega) hskip i j hi hj

/-- **Bézout converse (`Nat.gcd bq bk = 1` is unsound).**
For any positive coprime tile sizes `bq`, `bk`, there exists a skipped grid tile
`(r, c)` containing an on-diagonal pair `(r * bq + i, c * bk + j)` with `j = i`
in global coordinates. -/
theorem skip_unsound_of_coprime {bq bk : ℕ} (hbq : 0 < bq) (hbk : 0 < bk)
    (hg : Nat.gcd bq bk = 1) :
    ∃ r c i j, ¬ runs r bq c bk ∧ i < bq ∧ j < bk ∧ ¬ (c * bk + j > r * bq + i) := by
  have hbez : (1 : ℤ) = (bq : ℤ) * Nat.gcdA bq bk + (bk : ℤ) * Nat.gcdB bq bk := by
    have h := Nat.gcd_eq_gcd_ab bq bk
    rw [hg] at h
    simpa using h
  set u : ℤ := Nat.gcdA bq bk
  set v : ℤ := -Nat.gcdB bq bk
  have huv : (bq : ℤ) * u - (bk : ℤ) * v = 1 := by linarith
  have hbk1 : (1 : ℤ) ≤ (bk : ℤ) := by exact_mod_cast hbk
  have hbq1 : (1 : ℤ) ≤ (bq : ℤ) := by exact_mod_cast hbq
  let k' : ℤ := max 0 (max (1 - u) (-v))
  have hk'0 : 0 ≤ k' := le_max_left _ _
  have hk'u : 1 - u ≤ k' := le_trans (le_max_left _ _) (le_max_right _ _)
  have hk'v : -v ≤ k' := le_trans (le_max_right _ _) (le_max_right _ _)
  let A : ℤ := u + k' * (bk : ℤ)
  let B : ℤ := v + k' * (bq : ℤ)
  have hA : 1 ≤ A := by nlinarith
  have hB : 0 ≤ B := by nlinarith
  have hAB : (bq : ℤ) * A - (bk : ℤ) * B = 1 := by
    dsimp only [A, B]
    linarith
  let r : ℕ := (A - 1).toNat
  let c : ℕ := B.toNat
  have hr_cast : ((r + 1 : ℕ) : ℤ) = A := by
    have : (r : ℤ) = A - 1 := Int.toNat_of_nonneg (by omega)
    omega
  have hc_cast : (c : ℤ) = B := Int.toNat_of_nonneg hB
  have hnat_eq : (r + 1) * bq = c * bk + 1 := by
    have hz : ((r + 1 : ℕ) : ℤ) * (bq : ℤ) = (c : ℤ) * (bk : ℤ) + 1 := by
      rw [hr_cast, hc_cast]
      linarith
    exact_mod_cast hz
  refine ⟨r, c, bq - 1, 0, ?_, Nat.sub_lt hbq Nat.one_pos, hbk, ?_⟩
  · unfold runs; omega
  · have hrow : r * bq + (bq - 1) = c * bk := by
      have : r * bq + bq = (r + 1) * bq := by ring
      omega
    omega

/-- **Exact iff characterization of strict causal block skipping.**
For positive tile dimensions `bq` and `bk`, strict causal skipping is sound
if and only if `1 < Nat.gcd bq bk`. -/
theorem skip_sound_iff_gcd_gt_one {bq bk : ℕ} (hbq : 0 < bq) (hbk : 0 < bk) :
    (∀ r c i j, ¬ runs r bq c bk → i < bq → j < bk → c * bk + j > r * bq + i) ↔
      1 < Nat.gcd bq bk := by
  constructor
  · intro h
    by_contra hle
    have hpos : 0 < Nat.gcd bq bk := Nat.gcd_pos_of_pos_left bk hbq
    have hg : Nat.gcd bq bk = 1 := by omega
    obtain ⟨r, c, i, j, hskip, hi, hj, hbad⟩ := skip_unsound_of_coprime hbq hbk hg
    exact hbad (h r c i j hskip hi hj)
  · intro hg r c i j hskip hi hj
    exact skip_sound_gcd hg hskip i j hi hj

/-- **Unsound without `gcd(bq, bk) > 1`.** `bq = 129` (a single q block covering
`q_seq_len = 129`, allowed because it equals the full dimension) and
`bk = 128`: block `(0, 1)` is skipped, yet row 128 attends column 128. -/
theorem skip_unsound_odd_block_q :
    ¬ runs 0 129 1 128 ∧ ¬ (1 * 128 + 0 > 0 * 129 + 128) := by decide

/-- Counterexample showing `8 ∣ bq ∧ 8 ∣ bk` is not necessary: `bq = bk = 3` is sound. -/
theorem skip_sound_3_3 {r c i j : ℕ} (hskip : ¬ runs r 3 c 3) (hi : i < 3) (hj : j < 3) :
    c * 3 + j > r * 3 + i :=
  skip_sound_gcd (by decide) hskip i j hi hj

end PallasLean.CausalSkip
