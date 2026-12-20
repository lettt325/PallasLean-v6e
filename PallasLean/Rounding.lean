import PallasLean.OnlineSoftmax

/-!
# Rounding error, propagated along the computation tree

The rounding model is mixed relative/absolute, `|fl x - x| <= u |x| + eta`.
A purely relative model is unsound on TPU: subnormal results are flushed to
zero (relative error 1), which `eta` (the smallest normal) absorbs.

Reductions are proven for an arbitrary binary summation tree, so the hardware
accumulation order (MXU, cross-lane `reduce_sum`) is not a trust assumption:
only "some tree of correctly rounded fp32 adds" is.
-/

noncomputable section

namespace PallasLean

structure RoundModel where
  u : ℝ
  eta : ℝ
  fl : ℝ → ℝ
  hu : 0 ≤ u
  heta : 0 ≤ eta
  err : ∀ x, |fl x - x| ≤ u * |x| + eta

/-- A summation order: any binary tree over leaf indices. -/
inductive STree
  | leaf (i : ℕ)
  | node (l r : STree)

namespace STree

def size : STree → ℕ
  | leaf _ => 1
  | node l r => l.size + r.size

/-- Number of additions on the longest possible chain is at most `size - 1`. -/
def d (T : STree) : ℕ := T.size - 1

def real (x : ℕ → ℝ) : STree → ℝ
  | leaf i => x i
  | node l r => l.real x + r.real x

/-- Floating evaluation: leaves are already-computed (possibly inexact) inputs `y`. -/
def fl (R : RoundModel) (y : ℕ → ℝ) : STree → ℝ
  | leaf i => y i
  | node l r => R.fl (l.fl R y + r.fl R y)

def asum (x : ℕ → ℝ) : STree → ℝ
  | leaf i => |x i|
  | node l r => l.asum x + r.asum x

def esum (e : ℕ → ℝ) : STree → ℝ
  | leaf i => e i
  | node l r => l.esum e + r.esum e

theorem size_pos : ∀ T : STree, 1 ≤ T.size
  | leaf _ => le_rfl
  | node l _ => le_add_right (size_pos l)

theorem d_node (l r : STree) : (node l r).d = l.d + r.d + 1 := by
  have := size_pos l; have := size_pos r
  simp only [d, size]; omega

theorem abs_real_le (x : ℕ → ℝ) : ∀ T : STree, |T.real x| ≤ T.asum x
  | leaf _ => le_rfl
  | node l r => (abs_add_le _ _).trans (add_le_add (abs_real_le x l) (abs_real_le x r))

theorem asum_nonneg (x : ℕ → ℝ) : ∀ T : STree, 0 ≤ T.asum x
  | leaf _ => abs_nonneg _
  | node l r => add_nonneg (asum_nonneg x l) (asum_nonneg x r)

theorem esum_nonneg (e : ℕ → ℝ) (he : ∀ i, 0 ≤ e i) : ∀ T : STree, 0 ≤ T.esum e
  | leaf i => he i
  | node l r => add_nonneg (esum_nonneg e he l) (esum_nonneg e he r)

/-- **Order-independent summation error.** With input errors `|y i - x i| <= e i`
and `g = (1+u)^(n-1)` for `n` leaves:
`|fl T - T| <= g * sum e + (g - 1) * sum |x| + (n-1) * g * eta`. -/
theorem err_bound (R : RoundModel) (x y e : ℕ → ℝ) (he : ∀ i, |y i - x i| ≤ e i) :
    ∀ T : STree, |T.fl R y - T.real x| ≤
      (1 + R.u) ^ T.d * T.esum e + ((1 + R.u) ^ T.d - 1) * T.asum x +
        T.d * (1 + R.u) ^ T.d * R.eta
  | leaf i => by simpa [fl, real, esum, asum, d, size] using he i
  | node l r => by
    have he0 : ∀ i, 0 ≤ e i := fun i => (abs_nonneg _).trans (he i)
    have hl := err_bound R x y e he l
    have hr := err_bound R x y e he r
    have hEL := esum_nonneg e he0 l; have hER := esum_nonneg e he0 r
    have hAL := asum_nonneg x l; have hAR := asum_nonneg x r
    have hLa := abs_real_le x l; have hRa := abs_real_le x r
    have h1u : 1 ≤ 1 + R.u := by linarith [R.hu]
    set gl := (1 + R.u) ^ l.d
    set gr := (1 + R.u) ^ r.d
    set g := (1 + R.u) ^ (l.d + r.d + 1)
    have hgl : gl * (1 + R.u) ≤ g := by
      rw [← pow_succ]; exact pow_le_pow_right₀ h1u (by omega)
    have hgr : gr * (1 + R.u) ≤ g := by
      rw [← pow_succ]; exact pow_le_pow_right₀ h1u (by omega)
    have hg1 : 1 ≤ g := one_le_pow₀ h1u
    have hgl1 : 1 ≤ gl := one_le_pow₀ h1u
    have hgr1 : 1 ≤ gr := one_le_pow₀ h1u
    set εl := |l.fl R y - l.real x|
    set εr := |r.fl R y - r.real x|
    have hz : |l.fl R y + r.fl R y| ≤ l.asum x + r.asum x + εl + εr := by
      have : l.fl R y + r.fl R y = l.real x + r.real x + (l.fl R y - l.real x) +
          (r.fl R y - r.real x) := by ring
      rw [this]
      calc _ ≤ |l.real x + r.real x + (l.fl R y - l.real x)| + εr := abs_add_le _ _
        _ ≤ |l.real x + r.real x| + εl + εr := by gcongr; exact abs_add_le _ _
        _ ≤ _ := by gcongr; exact (abs_add_le _ _).trans (add_le_add hLa hRa)
    have hround := R.err (l.fl R y + r.fl R y)
    have htot : |(node l r).fl R y - (node l r).real x| ≤
        R.u * (l.asum x + r.asum x) + R.eta + (1 + R.u) * (εl + εr) := by
      simp only [fl, real]
      have : R.fl (l.fl R y + r.fl R y) - (l.real x + r.real x) =
          (R.fl (l.fl R y + r.fl R y) - (l.fl R y + r.fl R y)) +
            ((l.fl R y - l.real x) + (r.fl R y - r.real x)) := by ring
      rw [this]
      calc _ ≤ |R.fl (l.fl R y + r.fl R y) - (l.fl R y + r.fl R y)| + (εl + εr) :=
            (abs_add_le _ _).trans (by gcongr; exact abs_add_le _ _)
        _ ≤ R.u * (l.asum x + r.asum x + εl + εr) + R.eta + (εl + εr) := by
            gcongr; exact hround.trans (by gcongr; exact R.hu)
        _ = _ := by ring
    rw [d_node]
    simp only [esum, asum]
    have hdl : (0 : ℝ) ≤ l.d := Nat.cast_nonneg _
    have hdr : (0 : ℝ) ≤ r.d := Nat.cast_nonneg _
    have f1 := mul_le_mul_of_nonneg_right hgl hEL
    have f2 := mul_le_mul_of_nonneg_right hgl hAL
    have f3 := mul_le_mul_of_nonneg_right hgl (mul_nonneg hdl R.heta)
    have f4 := mul_le_mul_of_nonneg_right hgr hER
    have f5 := mul_le_mul_of_nonneg_right hgr hAR
    have f6 := mul_le_mul_of_nonneg_right hgr (mul_nonneg hdr R.heta)
    have f7 : R.eta ≤ g * R.eta := le_mul_of_one_le_left R.heta hg1
    have hl' := mul_le_mul_of_nonneg_left hl (by linarith [R.hu] : (0:ℝ) ≤ 1 + R.u)
    have hr' := mul_le_mul_of_nonneg_left hr (by linarith [R.hu] : (0:ℝ) ≤ 1 + R.u)
    push_cast
    nlinarith [htot, hl', hr', f1, f2, f3, f4, f5, f6, f7]

end STree

/-- Products: `|x y - X Y| <= |X| ey + |Y| ex + ex ey`. -/
theorem mul_err {X Y x y ex ey : ℝ} (hx : |x - X| ≤ ex) (hy : |y - Y| ≤ ey) :
    |x * y - X * Y| ≤ |X| * ey + |Y| * ex + ex * ey := by
  have : x * y - X * Y = X * (y - Y) + Y * (x - X) + (x - X) * (y - Y) := by ring
  rw [this]
  calc _ ≤ |X * (y - Y)| + |Y * (x - X)| + |(x - X) * (y - Y)| :=
        (abs_add_le _ _).trans (by gcongr; exact abs_add_le _ _)
    _ = |X| * |y - Y| + |Y| * |x - X| + |x - X| * |y - Y| := by simp [abs_mul]
    _ ≤ _ := by gcongr; exact (abs_nonneg _).trans hx

/-- `exp` is `e^M`-Lipschitz below `M`: arguments that are both `<= M` (after
the running-max shift, `M = 0`) move `exp` by at most `e^M |a - b|`. -/
theorem exp_lipschitz {a b M : ℝ} (ha : a ≤ M) (hb : b ≤ M) :
    |Real.exp a - Real.exp b| ≤ Real.exp M * |a - b| := by
  wlog hab : b ≤ a generalizing a b
  · rw [abs_sub_comm, abs_sub_comm a]; exact this hb ha (le_of_lt (not_le.mp hab))
  have h1 : 1 - Real.exp (b - a) ≤ a - b := by linarith [Real.add_one_le_exp (b - a)]
  have : Real.exp a - Real.exp b = Real.exp a * (1 - Real.exp (b - a)) := by
    rw [mul_sub, mul_one, ← Real.exp_add]; ring_nf
  rw [this, abs_of_nonneg (by
      have := Real.exp_le_exp.mpr (show b - a ≤ 0 by linarith)
      rw [Real.exp_zero] at this; exact mul_nonneg (Real.exp_pos a).le (by linarith)),
    abs_of_nonneg (by linarith)]
  exact mul_le_mul (Real.exp_le_exp.mpr ha) h1 (by
    have := Real.exp_le_exp.mpr (show b - a ≤ 0 by linarith)
    rw [Real.exp_zero] at this; linarith) (Real.exp_pos M).le

/-- Hardware `exp` on non-positive arguments (EUP on TPU). `ue`, `etae` are
measured, not proven: this is the one transcendental trust assumption. -/
structure ExpModel where
  fexp : ℝ → ℝ
  ue : ℝ
  etae : ℝ
  hu : 0 ≤ ue
  heta : 0 ≤ etae
  err : ∀ x ≤ 0, |fexp x - Real.exp x| ≤ ue * Real.exp x + etae

/-- **Elementary relative exponential bound (`0 ≤ d ≤ 1`).**
Matches `roundoff.exp_rel` directly: `exp d - 1 ≤ d * (1 + d)` for `0 ≤ d ≤ 1`.
Derived from Mathlib's `Real.exp_bound` at order `n = 2` (`3 / 4 ≤ 1`). -/
theorem exp_rel_bound {d : ℝ} (h0 : 0 ≤ d) (h1 : d ≤ 1) :
    Real.exp d - 1 ≤ d * (1 + d) := by
  have hnorm : ‖d‖ ≤ 1 := by rwa [Real.norm_eq_abs, abs_of_nonneg h0]
  have hb := Real.exp_bound hnorm (n := 2) (by decide)
  rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_zero] at hb
  simp only [abs_of_nonneg h0] at hb
  norm_num [Nat.factorial] at hb
  have hup := (abs_le.mp hb).2
  nlinarith

/-- **Relative + FTZ error of hardware `fexp(a~)` vs `exp(a)`** for `a ≤ 0`, `a~ ≤ 0`,
`|a~ - a| ≤ d` with `0 ≤ d ≤ 1`. Explicitly propagates `em.etae` (no dead FTZ field). -/
theorem exp_rel_err (em : ExpModel) {a a' d : ℝ}
    (_ha : a ≤ 0) (ha' : a' ≤ 0) (had : |a' - a| ≤ d) (hd0 : 0 ≤ d) (hd1 : d ≤ 1) :
    |em.fexp a' - Real.exp a| ≤
      (d * (1 + d) + em.ue * (1 + d * (1 + d))) * Real.exp a + em.etae := by
  have hdiff : Real.exp a' - Real.exp a = Real.exp a * (Real.exp (a' - a) - 1) := by
    rw [mul_sub, mul_one, ← Real.exp_add]; ring_nf
  have hlip : |Real.exp a' - Real.exp a| ≤ d * (1 + d) * Real.exp a := by
    rw [hdiff, abs_mul, abs_of_pos (Real.exp_pos a), mul_comm]
    refine mul_le_mul_of_nonneg_right ?_ (Real.exp_pos a).le
    rw [abs_le]
    have hlo : -d ≤ a' - a := (abs_le.mp had).1
    have hhi : a' - a ≤ d := (abs_le.mp had).2
    have he_hi : Real.exp (a' - a) - 1 ≤ d * (1 + d) :=
      (sub_le_sub_right (Real.exp_le_exp.mpr hhi) 1).trans (exp_rel_bound hd0 hd1)
    have h1 := Real.add_one_le_exp (a' - a)
    constructor <;> nlinarith
  have hhw := em.err a' ha'
  have hea' : Real.exp a' ≤ (1 + d * (1 + d)) * Real.exp a := by
    have := (abs_le.mp hlip).2
    linarith
  have htri : |em.fexp a' - Real.exp a| ≤
      |em.fexp a' - Real.exp a'| + |Real.exp a' - Real.exp a| := by
    have : em.fexp a' - Real.exp a = (em.fexp a' - Real.exp a') + (Real.exp a' - Real.exp a) := by
      ring
    rw [this]; exact abs_add_le _ _
  calc |em.fexp a' - Real.exp a|
      ≤ (em.ue * Real.exp a' + em.etae) + d * (1 + d) * Real.exp a :=
        htri.trans (add_le_add hhw hlip)
    _ ≤ (em.ue * ((1 + d * (1 + d)) * Real.exp a) + em.etae) + d * (1 + d) * Real.exp a := by
        gcongr; exact em.hu
    _ = (d * (1 + d) + em.ue * (1 + d * (1 + d))) * Real.exp a + em.etae := by ring

/-- Base-2 exponential `2^x` is `(2^M * ln 2)`-Lipschitz below `M` (`M = 0` after
the running-max shift in `exp2`-based TPU v6e kernels). -/
theorem exp2_lipschitz {a b M : ℝ} (ha : a ≤ M) (hb : b ≤ M) :
    |(2 : ℝ) ^ a - (2 : ℝ) ^ b| ≤ (2 : ℝ) ^ M * Real.log 2 * |a - b| := by
  have h2 : (0 : ℝ) < 2 := by norm_num
  have hlog : 0 ≤ Real.log 2 := Real.log_nonneg (by norm_num)
  rw [Real.rpow_def_of_pos h2 a, Real.rpow_def_of_pos h2 b, Real.rpow_def_of_pos h2 M]
  have h1 := exp_lipschitz (mul_le_mul_of_nonneg_left ha hlog)
    (mul_le_mul_of_nonneg_left hb hlog)
  have hsub : Real.log 2 * a - Real.log 2 * b = Real.log 2 * (a - b) := by ring
  rw [hsub, abs_mul, abs_of_nonneg hlog, ← mul_assoc] at h1
  exact h1

/-- Hardware base-2 exponential (`vexp2.f32` on TPU EUP) on non-positive arguments.
`ue2`, `etae2` are empirically calibrated on hardware. -/
structure Exp2Model where
  fexp2 : ℝ → ℝ
  ue2 : ℝ
  etae2 : ℝ
  hu : 0 ≤ ue2
  heta : 0 ≤ etae2
  err : ∀ x ≤ 0, |fexp2 x - (2 : ℝ) ^ x| ≤ ue2 * (2 : ℝ) ^ x + etae2

/-- **Elementary relative base-2 exponential bound (`0 ≤ d * ln2_up ≤ 1`).** -/
theorem exp2_rel_bound {d ln2_up : ℝ} (hln : Real.log 2 ≤ ln2_up)
    (h0 : 0 ≤ d) (h1 : d * ln2_up ≤ 1) :
    (2 : ℝ) ^ d - 1 ≤ (d * ln2_up) * (1 + d * ln2_up) := by
  have h2 : (0 : ℝ) < 2 := by norm_num
  have hlog_nn : 0 ≤ Real.log 2 := Real.log_nonneg (by norm_num)
  rw [Real.rpow_def_of_pos h2 d]
  have hdlog_le : Real.log 2 * d ≤ d * ln2_up := by nlinarith
  have hdl0 : 0 ≤ d * ln2_up := mul_nonneg h0 (hlog_nn.trans hln)
  exact (sub_le_sub_right (Real.exp_le_exp.mpr hdlog_le) 1).trans (exp_rel_bound hdl0 h1)

/-- **Relative + FTZ error of hardware `fexp2(a~)` vs `2^a`** for `a ≤ 0`, `a~ ≤ 0`,
`|a~ - a| ≤ d`, `0 ≤ d`, `d * ln2_up ≤ 1`, `Real.log 2 ≤ ln2_up`. -/
theorem exp2_rel_err (em2 : Exp2Model) {a a' d ln2_up : ℝ}
    (_ha : a ≤ 0) (ha' : a' ≤ 0) (had : |a' - a| ≤ d)
    (hln : Real.log 2 ≤ ln2_up) (hd0 : 0 ≤ d) (hd1 : d * ln2_up ≤ 1) :
    |em2.fexp2 a' - (2 : ℝ) ^ a| ≤
      ((d * ln2_up) * (1 + d * ln2_up) +
        em2.ue2 * (1 + (d * ln2_up) * (1 + d * ln2_up))) * (2 : ℝ) ^ a + em2.etae2 := by
  have h2 : (0 : ℝ) < 2 := by norm_num
  have hlog_nn : 0 ≤ Real.log 2 := Real.log_nonneg (by norm_num)
  have hdl0 : 0 ≤ d * ln2_up := mul_nonneg hd0 (hlog_nn.trans hln)
  set dl := d * ln2_up
  set lip := dl * (1 + dl)
  have hdiff : (2 : ℝ) ^ a' - (2 : ℝ) ^ a = (2 : ℝ) ^ a * ((2 : ℝ) ^ (a' - a) - 1) := by
    rw [mul_sub, mul_one, ← Real.rpow_add h2]; ring_nf
  have hlip : |(2 : ℝ) ^ a' - (2 : ℝ) ^ a| ≤ lip * (2 : ℝ) ^ a := by
    rw [hdiff, abs_mul, abs_of_pos (Real.rpow_pos_of_pos h2 a), mul_comm]
    refine mul_le_mul_of_nonneg_right ?_ (Real.rpow_pos_of_pos h2 a).le
    have hlo : -d ≤ a' - a := (abs_le.mp had).1
    have hhi : a' - a ≤ d := (abs_le.mp had).2
    have he_hi : (2 : ℝ) ^ (a' - a) - 1 ≤ lip := by
      have hm : (2 : ℝ) ^ (a' - a) ≤ (2 : ℝ) ^ d :=
        Real.rpow_le_rpow_of_exponent_le (by norm_num) hhi
      exact (sub_le_sub_right hm 1).trans (exp2_rel_bound hln hd0 hd1)
    have he_lo : -lip ≤ (2 : ℝ) ^ (a' - a) - 1 := by
      rw [Real.rpow_def_of_pos h2 (a' - a)]
      have h1 := Real.add_one_le_exp (Real.log 2 * (a' - a))
      have h2' : Real.log 2 * (a' - a) ≥ -(d * ln2_up) := by nlinarith
      nlinarith
    exact abs_le.mpr ⟨he_lo, he_hi⟩
  have hhw := em2.err a' ha'
  have hea' : (2 : ℝ) ^ a' ≤ (1 + lip) * (2 : ℝ) ^ a := by
    have := (abs_le.mp hlip).2
    linarith
  have htri : |em2.fexp2 a' - (2 : ℝ) ^ a| ≤
      |em2.fexp2 a' - (2 : ℝ) ^ a'| + |(2 : ℝ) ^ a' - (2 : ℝ) ^ a| := by
    have : em2.fexp2 a' - (2 : ℝ) ^ a = (em2.fexp2 a' - (2 : ℝ) ^ a') + ((2 : ℝ) ^ a' - (2 : ℝ) ^ a) := by
      ring
    rw [this]; exact abs_add_le _ _
  calc |em2.fexp2 a' - (2 : ℝ) ^ a|
      ≤ (em2.ue2 * (2 : ℝ) ^ a' + em2.etae2) + lip * (2 : ℝ) ^ a :=
        htri.trans (add_le_add hhw hlip)
    _ ≤ (em2.ue2 * ((1 + lip) * (2 : ℝ) ^ a) + em2.etae2) + lip * (2 : ℝ) ^ a := by
        gcongr; exact em2.hu
    _ = (lip + em2.ue2 * (1 + lip)) * (2 : ℝ) ^ a + em2.etae2 := by ring

/-- Hardware floating-point division (`vrcp.f32` / `fdiv` on TPU VPU/EUP).
Captures calibrated reciprocal-division relative error `u_div` and subnormal FTZ
floor `eta`. -/
structure DivModel where
  fdiv : ℝ → ℝ → ℝ
  u_div : ℝ
  eta : ℝ
  hu : 0 ≤ u_div
  heta : 0 ≤ eta
  err : ∀ a b, b ≠ 0 → |fdiv a b - a / b| ≤ u_div * |a / b| + eta

/-- Hardware reciprocal square root (`vrsqrt.f32` on TPU EUP). -/
structure RsqrtModel where
  frsqrt : ℝ → ℝ
  u_rsqrt : ℝ
  eta : ℝ
  hu : 0 ≤ u_rsqrt
  heta : 0 ≤ eta
  err : ∀ x, 0 < x → |frsqrt x - (Real.sqrt x)⁻¹| ≤ u_rsqrt * (Real.sqrt x)⁻¹ + eta

/-- Hardware base-2 logarithm (`vlog2.f32` on TPU EUP) for LSE outputs. -/
structure Log2Model where
  flog2 : ℝ → ℝ
  u_log2 : ℝ
  eta : ℝ
  hu : 0 ≤ u_log2
  heta : 0 ≤ eta
  err : ∀ x, 0 < x → |flog2 x - Real.logb 2 x| ≤ u_log2 * |Real.logb 2 x| + eta

/-- Finite-range floating-point rounding model with explicit overflow guard `maxFinite`. -/
structure BoundedRoundModel where
  u : ℝ
  eta : ℝ
  maxFinite : ℝ
  fl : ℝ → ℝ
  hu : 0 ≤ u
  heta : 0 ≤ eta
  hmax : 0 ≤ maxFinite
  err : ∀ x, |x| ≤ maxFinite → |fl x - x| ≤ u * |x| + eta

/-- Every unbounded `RoundModel` embeds into a `BoundedRoundModel` for any `maxFinite ≥ 0`. -/
def BoundedRoundModel.ofRoundModel (R : RoundModel) (maxFinite : ℝ) (hmax : 0 ≤ maxFinite) :
    BoundedRoundModel :=
  { u := R.u, eta := R.eta, maxFinite := maxFinite, fl := R.fl,
    hu := R.hu, heta := R.heta, hmax := hmax, err := fun x _ => R.err x }

/-- Finite-range floating-point division model with explicit overflow guard `maxFinite`. -/
structure BoundedDivModel where
  u_div : ℝ
  eta : ℝ
  maxFinite : ℝ
  fdiv : ℝ → ℝ → ℝ
  hu : 0 ≤ u_div
  heta : 0 ≤ eta
  hmax : 0 ≤ maxFinite
  err : ∀ a b, b ≠ 0 → |a / b| ≤ maxFinite → |fdiv a b - a / b| ≤ u_div * |a / b| + eta

/-- Elementary rational upper bound on reciprocal square-root perturbation:
for `0 < d`, `|d' - d| ≤ r * d`, `0 ≤ r < 1`,
`|(sqrt d')⁻¹ - (sqrt d)⁻¹| ≤ (r / (2 * (1 - r))) * (sqrt d)⁻¹`. -/
theorem rsqrt_rel_err {d d' r : ℝ} (hd : 0 < d) (hr0 : 0 ≤ r) (hr1 : r < 1)
    (hdd : |d' - d| ≤ r * d) :
    |(Real.sqrt d')⁻¹ - (Real.sqrt d)⁻¹| ≤ (r / (2 * (1 - r))) * (Real.sqrt d)⁻¹ := by
  have h1mr : 0 < 1 - r := by linarith
  have hd'_lo : (1 - r) * d ≤ d' := by
    have := (abs_le.mp hdd).1; linarith
  have hd'_hi : d' ≤ (1 + r) * d := by
    have := (abs_le.mp hdd).2; linarith
  have hd'_pos : 0 < d' := lt_of_lt_of_le (mul_pos h1mr hd) hd'_lo
  have hsq_pos : 0 < Real.sqrt d := Real.sqrt_pos.mpr hd
  have hsq'_pos : 0 < Real.sqrt d' := Real.sqrt_pos.mpr hd'_pos
  have hq_nn : 0 ≤ r / (2 * (1 - r)) := div_nonneg hr0 (by linarith)
  have hup_sq : 1 ≤ (1 + r / (2 * (1 - r))) ^ 2 * (1 - r) := by
    have hne : 1 - r ≠ 0 := h1mr.ne'
    have hcalc : (1 + r / (2 * (1 - r))) ^ 2 * (1 - r) = 1 + r ^ 2 / (4 * (1 - r)) := by
      field_simp
      ring
    rw [hcalc]
    have : 0 ≤ r ^ 2 / (4 * (1 - r)) := div_nonneg (sq_nonneg r) (by linarith)
    linarith
  have hup : (Real.sqrt d')⁻¹ - (Real.sqrt d)⁻¹ ≤ (r / (2 * (1 - r))) * (Real.sqrt d)⁻¹ := by
    have hsqrt_lo : Real.sqrt ((1 - r) * d) ≤ Real.sqrt d' := Real.sqrt_le_sqrt hd'_lo
    have hinv_hi : (Real.sqrt d')⁻¹ ≤ (Real.sqrt ((1 - r) * d))⁻¹ :=
      inv_anti₀ (Real.sqrt_pos.mpr (mul_pos h1mr hd)) hsqrt_lo
    have h1_le : (Real.sqrt ((1 - r) * d))⁻¹ ≤ (1 + r / (2 * (1 - r))) * (Real.sqrt d)⁻¹ := by
      rw [inv_le_iff_one_le_mul₀ (Real.sqrt_pos.mpr (mul_pos h1mr hd))]
      have hsq : Real.sqrt ((1 - r) * d) = Real.sqrt (1 - r) * Real.sqrt d :=
        Real.sqrt_mul h1mr.le d
      rw [hsq]
      have hkey : 1 ≤ (1 + r / (2 * (1 - r))) * Real.sqrt (1 - r) := by
        nlinarith [Real.sq_sqrt h1mr.le, Real.sqrt_nonneg (1 - r), hup_sq,
          show 0 ≤ (1 + r / (2 * (1 - r))) * Real.sqrt (1 - r) by positivity]
      calc 1 ≤ (1 + r / (2 * (1 - r))) * Real.sqrt (1 - r) := hkey
        _ = (1 + r / (2 * (1 - r))) * (Real.sqrt d)⁻¹ * (Real.sqrt (1 - r) * Real.sqrt d) := by
            field_simp [hsq_pos.ne']
    linarith
  have hlo : -((r / (2 * (1 - r))) * (Real.sqrt d)⁻¹) ≤ (Real.sqrt d')⁻¹ - (Real.sqrt d)⁻¹ := by
    have hsqrt_hi : Real.sqrt d' ≤ Real.sqrt ((1 + r) * d) := Real.sqrt_le_sqrt hd'_hi
    have hinv_lo : (Real.sqrt ((1 + r) * d))⁻¹ ≤ (Real.sqrt d')⁻¹ :=
      inv_anti₀ hsq'_pos hsqrt_hi
    by_cases h1 : 1 ≤ r / (2 * (1 - r))
    · have : (1 - r / (2 * (1 - r))) * (Real.sqrt d)⁻¹ ≤ 0 :=
        mul_nonpos_of_nonpos_of_nonneg (by linarith) (inv_nonneg.mpr hsq_pos.le)
      linarith [inv_nonneg.mpr hsq'_pos.le]
    · have hf_pos : 0 < 1 - r / (2 * (1 - r)) := by linarith
      have hlt : r < 2 * (1 - r) := (div_lt_one (by linarith : (0 : ℝ) < 2 * (1 - r))).mp (not_le.mp h1)
      have hne : 1 - r ≠ 0 := h1mr.ne'
      have hdiff : 1 - (1 - r / (2 * (1 - r))) ^ 2 * (1 + r) =
          r ^ 2 * (7 - 9 * r) / (4 * (1 - r) ^ 2) := by
        field_simp; ring
      have hsq1 : (1 - r / (2 * (1 - r))) ^ 2 * (1 + r) ≤ 1 := by
        have : 0 ≤ r ^ 2 * (7 - 9 * r) / (4 * (1 - r) ^ 2) :=
          div_nonneg (mul_nonneg (sq_nonneg r) (by linarith)) (by positivity)
        linarith
      have hkey : (1 - r / (2 * (1 - r))) * Real.sqrt (1 + r) ≤ 1 := by
        nlinarith [Real.sq_sqrt (show (0 : ℝ) ≤ 1 + r by linarith),
          Real.sqrt_nonneg (1 + r), hsq1,
          show 0 ≤ (1 - r / (2 * (1 - r))) * Real.sqrt (1 + r) by positivity]
      have hden_pos : 0 < Real.sqrt (1 + r) * Real.sqrt d :=
        mul_pos (Real.sqrt_pos.mpr (by linarith)) hsq_pos
      have h1_ge : (1 - r / (2 * (1 - r))) * (Real.sqrt d)⁻¹ ≤ (Real.sqrt ((1 + r) * d))⁻¹ := by
        rw [Real.sqrt_mul (by linarith) d]
        calc (1 - r / (2 * (1 - r))) * (Real.sqrt d)⁻¹
            = ((1 - r / (2 * (1 - r))) * Real.sqrt (1 + r)) * (Real.sqrt (1 + r) * Real.sqrt d)⁻¹ := by
              field_simp [hsq_pos.ne', (Real.sqrt_pos.mpr (show (0 : ℝ) < 1 + r by linarith)).ne']
          _ ≤ 1 * (Real.sqrt (1 + r) * Real.sqrt d)⁻¹ :=
              mul_le_mul_of_nonneg_right hkey (inv_nonneg.mpr hden_pos.le)
          _ = (Real.sqrt (1 + r) * Real.sqrt d)⁻¹ := one_mul _
      linarith
  exact abs_le.mpr ⟨hlo, hup⟩

/-! ## Finite-mask rational upper bounds (matching `roundoff.finite_mask_error`) -/

/-- Elementary bound `exp x ≤ 3 ^ k` for `x ≤ k` (`k : ℕ`), via `Real.exp_one_lt_d9`. -/
theorem exp_le_three_pow {x : ℝ} {k : ℕ} (hx : x ≤ k) :
    Real.exp x ≤ (3 : ℝ) ^ k := by
  have he : Real.exp 1 ≤ 3 := le_of_lt (lt_trans Real.exp_one_lt_d9 (by norm_num))
  calc Real.exp x ≤ Real.exp (k : ℝ) := Real.exp_le_exp.mpr hx
    _ = Real.exp (k * 1) := by ring_nf
    _ = (Real.exp 1) ^ k := by rw [Real.exp_natCast_mul]
    _ ≤ (3 : ℝ) ^ k := pow_le_pow_left₀ (Real.exp_pos 1).le he k

/-- Elementary bound `exp (-M) ≤ 1 / (1 + M)` for `M ≥ 0`, via `Real.add_one_le_exp`. -/
theorem exp_neg_le_inv_one_add {M : ℝ} (hM : 0 ≤ M) :
    Real.exp (-M) ≤ 1 / (1 + M) := by
  have h1 : 1 + M ≤ Real.exp M := by linarith [Real.add_one_le_exp M]
  rw [Real.exp_neg, one_div]
  exact inv_anti₀ (by linarith) h1

/-- Elementary bound `2 ^ x ≤ 2 ^ k` for `x ≤ k` (`k : ℕ`). -/
theorem two_rpow_le_two_pow {x : ℝ} {k : ℕ} (hx : x ≤ k) :
    (2 : ℝ) ^ x ≤ (2 : ℝ) ^ k := by
  have h := Real.rpow_le_rpow_of_exponent_le (by norm_num : (1 : ℝ) ≤ 2) hx
  rwa [Real.rpow_natCast] at h

/-- Elementary bound `2 ^ (-M) ≤ 1 / (1 + M / 2)` for `M ≥ 0`, via `Real.log_two_gt_d9`. -/
theorem two_rpow_neg_le_inv {M : ℝ} (hM : 0 ≤ M) :
    (2 : ℝ) ^ (-M) ≤ 1 / (1 + M / 2) := by
  have h2 : (0 : ℝ) < 2 := by norm_num
  have hlog : (1 : ℝ) / 2 ≤ Real.log 2 := le_of_lt (lt_trans (by norm_num) Real.log_two_gt_d9)
  have h1 : 1 + M / 2 ≤ Real.exp (Real.log 2 * M) := by
    have := Real.add_one_le_exp (Real.log 2 * M)
    nlinarith
  rw [Real.rpow_def_of_pos h2 (-M), show Real.log 2 * (-M) = -(Real.log 2 * M) by ring,
    Real.exp_neg, one_div]
  exact inv_anti₀ (by linarith) h1

/-- Closed-form rational upper bound matching `roundoff.finite_mask_error(..., base2=False)`. -/
def finiteMaskBound (n_kv k : ℕ) (v_abs mask_abs : ℝ) : ℝ :=
  2 * v_abs * (n_kv : ℝ) * (3 : ℝ) ^ k / (1 + mask_abs)

/-- **Machine-checked finite-mask error theorem (base `e`).**
Chains `OnlineSoftmax.mask_approx` with `exp(2 * s_abs) ≤ 3^k` and `exp(-M) ≤ 1/(1 + M)`. -/
theorem finiteMaskBound_sound {A B a b V s_abs mask_abs : ℝ} {n_kv k : ℕ}
    (hB_lo : Real.exp (-s_abs) ≤ B)
    (hb_nn : 0 ≤ b)
    (hb_hi : b ≤ (n_kv : ℝ) * Real.exp (s_abs - mask_abs))
    (hA : |A| ≤ V * B)
    (ha : |a| ≤ V * b)
    (hs : 2 * s_abs ≤ (k : ℝ))
    (hM : 0 ≤ mask_abs) :
    |(A + a) / (B + b) - A / B| ≤ finiteMaskBound n_kv k V mask_abs := by
  have hB_pos : 0 < B := lt_of_lt_of_le (Real.exp_pos _) hB_lo
  have hV : 0 ≤ V := nonneg_of_mul_nonneg_left ((abs_nonneg A).trans hA) hB_pos
  have hm := mask_approx hB_pos hb_nn hA ha
  have hratio : b / B ≤ (n_kv : ℝ) * (3 : ℝ) ^ k / (1 + mask_abs) := by
    calc b / B ≤ ((n_kv : ℝ) * Real.exp (s_abs - mask_abs)) / Real.exp (-s_abs) := by
          exact div_le_div₀ (mul_nonneg (Nat.cast_nonneg _) (Real.exp_pos _).le) hb_hi
            (Real.exp_pos _) hB_lo
      _ = (n_kv : ℝ) * (Real.exp (2 * s_abs) * Real.exp (-mask_abs)) := by
          rw [mul_div_assoc, ← Real.exp_sub]
          have : s_abs - mask_abs - (-s_abs) = 2 * s_abs + (-mask_abs) := by ring
          rw [this, Real.exp_add]
      _ ≤ (n_kv : ℝ) * ((3 : ℝ) ^ k * (1 / (1 + mask_abs))) := by
          apply mul_le_mul_of_nonneg_left _ (Nat.cast_nonneg _)
          exact mul_le_mul (exp_le_three_pow hs) (exp_neg_le_inv_one_add hM)
            (Real.exp_pos _).le (by positivity)
      _ = (n_kv : ℝ) * (3 : ℝ) ^ k / (1 + mask_abs) := by ring
  calc |(A + a) / (B + b) - A / B|
      ≤ 2 * V * b / B := hm
    _ = 2 * V * (b / B) := by ring
    _ ≤ 2 * V * ((n_kv : ℝ) * (3 : ℝ) ^ k / (1 + mask_abs)) :=
        mul_le_mul_of_nonneg_left hratio (by linarith)
    _ = finiteMaskBound n_kv k V mask_abs := by unfold finiteMaskBound; ring

/-- Closed-form rational upper bound matching `roundoff.finite_mask_error(..., base2=True)`. -/
def finiteMaskBound2 (n_kv k : ℕ) (v_abs mask_abs : ℝ) : ℝ :=
  2 * v_abs * (n_kv : ℝ) * (2 : ℝ) ^ k / (1 + mask_abs / 2)

/-- **Machine-checked finite-mask error theorem (base `2`).** -/
theorem finiteMaskBound2_sound {A B a b V s_abs mask_abs : ℝ} {n_kv k : ℕ}
    (hB_lo : (2 : ℝ) ^ (-s_abs) ≤ B)
    (hb_nn : 0 ≤ b)
    (hb_hi : b ≤ (n_kv : ℝ) * (2 : ℝ) ^ (s_abs - mask_abs))
    (hA : |A| ≤ V * B)
    (ha : |a| ≤ V * b)
    (hs : 2 * s_abs ≤ (k : ℝ))
    (hM : 0 ≤ mask_abs) :
    |(A + a) / (B + b) - A / B| ≤ finiteMaskBound2 n_kv k V mask_abs := by
  have h2 : (0 : ℝ) < 2 := by norm_num
  have hB_pos : 0 < B := lt_of_lt_of_le (Real.rpow_pos_of_pos h2 _) hB_lo
  have hV : 0 ≤ V := nonneg_of_mul_nonneg_left ((abs_nonneg A).trans hA) hB_pos
  have hm := mask_approx hB_pos hb_nn hA ha
  have hratio : b / B ≤ (n_kv : ℝ) * (2 : ℝ) ^ k / (1 + mask_abs / 2) := by
    calc b / B ≤ ((n_kv : ℝ) * (2 : ℝ) ^ (s_abs - mask_abs)) / (2 : ℝ) ^ (-s_abs) := by
          exact div_le_div₀ (mul_nonneg (Nat.cast_nonneg _) (Real.rpow_pos_of_pos h2 _).le) hb_hi
            (Real.rpow_pos_of_pos h2 _) hB_lo
      _ = (n_kv : ℝ) * ((2 : ℝ) ^ (2 * s_abs) * (2 : ℝ) ^ (-mask_abs)) := by
          rw [mul_div_assoc, ← Real.rpow_sub h2]
          have : s_abs - mask_abs - (-s_abs) = 2 * s_abs + (-mask_abs) := by ring
          rw [this, Real.rpow_add h2]
      _ ≤ (n_kv : ℝ) * ((2 : ℝ) ^ k * (1 / (1 + mask_abs / 2))) := by
          apply mul_le_mul_of_nonneg_left _ (Nat.cast_nonneg _)
          exact mul_le_mul (two_rpow_le_two_pow hs) (two_rpow_neg_le_inv hM)
            (Real.rpow_pos_of_pos h2 _).le (by positivity)
      _ = (n_kv : ℝ) * (2 : ℝ) ^ k / (1 + mask_abs / 2) := by ring
  calc |(A + a) / (B + b) - A / B|
      ≤ 2 * V * b / B := hm
    _ = 2 * V * (b / B) := by ring
    _ ≤ 2 * V * ((n_kv : ℝ) * (2 : ℝ) ^ k / (1 + mask_abs / 2)) :=
        mul_le_mul_of_nonneg_left hratio (by linarith)
    _ = finiteMaskBound2 n_kv k V mask_abs := by unfold finiteMaskBound2; ring

/-! ## Composable formal rounding formulas (bridged directly by `Certificates.lean`) -/

/-- Exact rational formula matching `roundoff.tree_sum`. -/
def treeSumBound (n : ℕ) (u eta asum esum : ℝ) : ℝ :=
  let g := (1 + u) ^ (n - 1)
  g * esum + (g - 1) * asum + ((n - 1 : ℕ) : ℝ) * g * eta

/-- `STree.err_bound` instantiated in terms of `treeSumBound` for any binary tree of size `n`. -/
theorem stree_err_le_treeSumBound (R : RoundModel) (x y e : ℕ → ℝ) (T : STree)
    (he : ∀ i, |y i - x i| ≤ e i)
    {asum esum : ℝ} (ha : T.asum x ≤ asum) (hes : T.esum e ≤ esum) :
    |T.fl R y - T.real x| ≤ treeSumBound T.size R.u R.eta asum esum := by
  have hb := STree.err_bound R x y e he T
  have hg1 : 1 ≤ (1 + R.u) ^ (T.size - 1) := one_le_pow₀ (by linarith [R.hu])
  have hg0 : 0 ≤ (1 + R.u) ^ (T.size - 1) := by linarith
  simp only [STree.d] at hb
  unfold treeSumBound
  have h1 : (1 + R.u) ^ (T.size - 1) * T.esum e ≤ (1 + R.u) ^ (T.size - 1) * esum :=
    mul_le_mul_of_nonneg_left hes hg0
  have h2 : ((1 + R.u) ^ (T.size - 1) - 1) * T.asum x ≤
      ((1 + R.u) ^ (T.size - 1) - 1) * asum :=
    mul_le_mul_of_nonneg_left ha (by linarith)
  linarith

/-- One rounding step error `u * x_abs + eta`. -/
def rndBound (u eta x_abs : ℝ) : ℝ := u * x_abs + eta

/-- Conditional output-cast rounding error (`0` when `u_out = 0`, i.e., `out_dtype = float32`). -/
def condRndBound (u_out eta_out x_abs : ℝ) : ℝ :=
  if u_out = 0 then 0 else rndBound u_out eta_out x_abs

theorem rndBound_nonneg {u eta x_abs : ℝ} (hu : 0 ≤ u) (heta : 0 ≤ eta) (hx : 0 ≤ x_abs) :
    0 ≤ rndBound u eta x_abs := by
  unfold rndBound; positivity

theorem rndBound_mono {u eta x1 x2 : ℝ} (hu : 0 ≤ u) (hx : x1 ≤ x2) :
    rndBound u eta x1 ≤ rndBound u eta x2 := by
  unfold rndBound; nlinarith

theorem condRndBound_nonneg {u_out eta_out x_abs : ℝ}
    (hu : 0 ≤ u_out) (heta : 0 ≤ eta_out) (hx : 0 ≤ x_abs) :
    0 ≤ condRndBound u_out eta_out x_abs := by
  unfold condRndBound rndBound
  split_ifs <;> positivity

theorem condRndBound_mono {u_out eta_out x1 x2 : ℝ}
    (hu : 0 ≤ u_out) (hx : x1 ≤ x2) :
    condRndBound u_out eta_out x1 ≤ condRndBound u_out eta_out x2 := by
  unfold condRndBound rndBound
  split_ifs
  · exact le_rfl
  · nlinarith

/-- Soundness of optional output cast: either identity (`u_out = 0`) or `Rout.fl` (`Rout : RoundModel`). -/
theorem condRndBound_sound (Rout : RoundModel) {x X e : ℝ}
    (he : |x - X| ≤ e) {X_abs : ℝ} (hX : |X| ≤ X_abs) :
    |Rout.fl x - X| ≤ e + rndBound Rout.u Rout.eta (X_abs + e) := by
  have hx_abs : |x| ≤ X_abs + e := by
    have : x = X + (x - X) := by ring
    rw [this]; exact (abs_add_le _ _).trans (add_le_add hX he)
  have htri : |Rout.fl x - X| ≤ |Rout.fl x - x| + |x - X| := by
    have : Rout.fl x - X = (Rout.fl x - x) + (x - X) := by ring
    rw [this]; exact abs_add_le _ _
  have hr := Rout.err x
  unfold rndBound
  calc |Rout.fl x - X| ≤ (Rout.u * |x| + Rout.eta) + e := htri.trans (add_le_add hr he)
    _ ≤ (Rout.u * (X_abs + e) + Rout.eta) + e := by gcongr; exact Rout.hu
    _ = e + (Rout.u * (X_abs + e) + Rout.eta) := by ring

/-! ### Fast cubic binomial upper bound for `(1 + u)^m` (keeps `norm_num` certificates O(1)-degree) -/

/-- Exact degree-3 binomial upper bound `1 + m u + m(m-1)/2 u^2 + (m u)^3` for `(1 + u)^m`
when `0 ≤ u` and `m * u ≤ 1`. Eliminates 25,000-bit integer powers like `(1 + 2^-24)^1023`
while matching `(1 + u)^m` to `< (m u)^3` (`~10^-13` at `m = 1023, u = 2^-24`). -/
def powUpBinomCubic (m : ℕ) (u : ℝ) : ℝ :=
  1 + (m : ℝ) * u + (m : ℝ) * ((m : ℝ) - 1) / 2 * u ^ 2 + ((m : ℝ) * u) ^ 3

theorem one_add_pow_le_powUpBinomCubic {u : ℝ} (hu : 0 ≤ u) :
    ∀ m : ℕ, (m : ℝ) * u ≤ 1 → (1 + u) ^ m ≤ powUpBinomCubic m u
  | 0, _ => by unfold powUpBinomCubic; norm_num
  | m + 1, hmu1 => by
    have hmu : (m : ℝ) * u ≤ 1 := by
      have : (0 : ℝ) ≤ u := hu
      push_cast at hmu1
      linarith
    have ih := one_add_pow_le_powUpBinomCubic hu m hmu
    have hmul : (1 + u) ^ (m + 1) ≤ powUpBinomCubic m u * (1 + u) := by
      rw [pow_succ]
      exact mul_le_mul_of_nonneg_right ih (by linarith)
    have hdiff : powUpBinomCubic (m + 1) u - powUpBinomCubic m u * (1 + u) =
        u ^ 3 * ((5 / 2 : ℝ) * (m : ℝ) ^ 2 + (7 / 2 : ℝ) * (m : ℝ) + 1 -
          (m : ℝ) ^ 2 * ((m : ℝ) * u)) := by
      unfold powUpBinomCubic; push_cast; ring
    have hu3 : 0 ≤ u ^ 3 := pow_nonneg hu 3
    have hinner : 0 ≤ (5 / 2 : ℝ) * (m : ℝ) ^ 2 + (7 / 2 : ℝ) * (m : ℝ) + 1 -
        (m : ℝ) ^ 2 * ((m : ℝ) * u) := by
      have h1 : (m : ℝ) ^ 2 * ((m : ℝ) * u) ≤ (m : ℝ) ^ 2 * 1 :=
        mul_le_mul_of_nonneg_left hmu (sq_nonneg _)
      have h2 : (0 : ℝ) ≤ (m : ℝ) := Nat.cast_nonneg m
      nlinarith [sq_nonneg (m : ℝ)]
    have hge : 0 ≤ powUpBinomCubic (m + 1) u - powUpBinomCubic m u * (1 + u) := by
      rw [hdiff]; exact mul_nonneg hu3 hinner
    linarith

theorem one_le_powUpBinomCubic {u : ℝ} (m : ℕ) (hu : 0 ≤ u) (hmu : (m : ℝ) * u ≤ 1) :
    1 ≤ powUpBinomCubic m u :=
  (one_le_pow₀ (by linarith)).trans (one_add_pow_le_powUpBinomCubic hu m hmu)

/-- Fast polynomial upper bound for `treeSumBound`. -/
def treeSumBoundFast (n : ℕ) (u eta asum esum : ℝ) : ℝ :=
  let g := powUpBinomCubic (n - 1) u
  g * esum + (g - 1) * asum + ((n - 1 : ℕ) : ℝ) * g * eta

theorem treeSumBound_nonneg (n : ℕ) {u eta asum esum : ℝ}
    (hu : 0 ≤ u) (heta : 0 ≤ eta) (ha : 0 ≤ asum) (he : 0 ≤ esum) :
    0 ≤ treeSumBound n u eta asum esum := by
  unfold treeSumBound
  have hg1 : 1 ≤ (1 + u) ^ (n - 1) := one_le_pow₀ (by linarith)
  have hg0 : 0 ≤ (1 + u) ^ (n - 1) := by linarith
  have h1 : 0 ≤ (1 + u) ^ (n - 1) * esum := mul_nonneg hg0 he
  have h2 : 0 ≤ ((1 + u) ^ (n - 1) - 1) * asum := mul_nonneg (by linarith) ha
  have h3 : 0 ≤ ((n - 1 : ℕ) : ℝ) * (1 + u) ^ (n - 1) * eta := by positivity
  linarith

theorem treeSumBound_le_fast (n : ℕ) {u eta asum asum' esum esum' : ℝ}
    (hu : 0 ≤ u) (hnu : ((n - 1 : ℕ) : ℝ) * u ≤ 1) (heta : 0 ≤ eta)
    (ha0 : 0 ≤ asum) (he0 : 0 ≤ esum) (ha : asum ≤ asum') (he : esum ≤ esum') :
    treeSumBound n u eta asum esum ≤ treeSumBoundFast n u eta asum' esum' := by
  dsimp only [treeSumBound, treeSumBoundFast]
  set g := (1 + u) ^ (n - 1)
  set gf := powUpBinomCubic (n - 1) u
  have hg1 : 1 ≤ g := one_le_pow₀ (by linarith only [hu])
  have hgf : g ≤ gf := one_add_pow_le_powUpBinomCubic hu (n - 1) hnu
  have hgf0 : 0 ≤ gf := by linarith only [hg1, hgf]
  have h1 : g * esum ≤ gf * esum' := mul_le_mul hgf he he0 hgf0
  have h2 : (g - 1) * asum ≤ (gf - 1) * asum' :=
    mul_le_mul (by linarith only [hgf]) ha ha0 (by linarith only [hg1, hgf])
  have h3 : ((n - 1 : ℕ) : ℝ) * g * eta ≤ ((n - 1 : ℕ) : ℝ) * gf * eta :=
    mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hgf (Nat.cast_nonneg _)) heta
  exact add_le_add (add_le_add h1 h2) h3

/-! ### Family 1 & 1b: Grouped Matrix Multiply (`gmmErrFormula`, `quantGmmErrFormula`) -/

/-- Formal GMM error bound across `tiles_k` tiles of depth `tk = k_dim / tiles_k`
(including `tk * eta` leaf FTZ error for `bf16 * bf16` products!).
Exact match to `roundoff.gmm_roundoff`. -/
def gmmErrFormula (tk tiles_k : ℕ) (u eta lhs_abs rhs_abs u_out eta_out : ℝ) : ℝ :=
  let tile_asum := (tk : ℝ) * lhs_abs * rhs_abs
  let e_tile := treeSumBound tk u eta tile_asum ((tk : ℝ) * eta)
  let e_acc := treeSumBound tiles_k u eta ((tiles_k : ℝ) * tile_asum) ((tiles_k : ℝ) * e_tile)
  e_acc + (if u_out = 0 then 0 else rndBound u_out eta_out ((tiles_k : ℝ) * tile_asum + e_acc))

/-- Fast cubic upper bound for `gmmErrFormula`. -/
def gmmErrFormulaFast (tk tiles_k : ℕ) (u eta lhs_abs rhs_abs u_out eta_out : ℝ) : ℝ :=
  let tile_asum := (tk : ℝ) * lhs_abs * rhs_abs
  let e_tile := treeSumBoundFast tk u eta tile_asum ((tk : ℝ) * eta)
  let e_acc := treeSumBoundFast tiles_k u eta ((tiles_k : ℝ) * tile_asum) ((tiles_k : ℝ) * e_tile)
  e_acc + (if u_out = 0 then 0 else rndBound u_out eta_out ((tiles_k : ℝ) * tile_asum + e_acc))

theorem gmmErrFormula_nonneg (tk tiles_k : ℕ) {u eta lhs_abs rhs_abs u_out eta_out : ℝ}
    (hu : 0 ≤ u) (heta : 0 ≤ eta) (hl : 0 ≤ lhs_abs) (hr : 0 ≤ rhs_abs)
    (huo : 0 ≤ u_out) (heo : 0 ≤ eta_out) :
    0 ≤ gmmErrFormula tk tiles_k u eta lhs_abs rhs_abs u_out eta_out := by
  unfold gmmErrFormula
  have hta : 0 ≤ (tk : ℝ) * lhs_abs * rhs_abs := by positivity
  have het : 0 ≤ treeSumBound tk u eta ((tk : ℝ) * lhs_abs * rhs_abs) ((tk : ℝ) * eta) :=
    treeSumBound_nonneg tk hu heta hta (by positivity)
  have hea : 0 ≤ treeSumBound tiles_k u eta ((tiles_k : ℝ) * ((tk : ℝ) * lhs_abs * rhs_abs))
      ((tiles_k : ℝ) * treeSumBound tk u eta ((tk : ℝ) * lhs_abs * rhs_abs) ((tk : ℝ) * eta)) :=
    treeSumBound_nonneg tiles_k hu heta (by positivity) (by positivity)
  have hcr : 0 ≤ condRndBound u_out eta_out
      ((tiles_k : ℝ) * ((tk : ℝ) * lhs_abs * rhs_abs) +
        treeSumBound tiles_k u eta ((tiles_k : ℝ) * ((tk : ℝ) * lhs_abs * rhs_abs))
          ((tiles_k : ℝ) * treeSumBound tk u eta ((tk : ℝ) * lhs_abs * rhs_abs) ((tk : ℝ) * eta))) :=
    condRndBound_nonneg huo heo (by positivity)
  unfold condRndBound at hcr
  linarith

theorem gmmErrFormula_le_fast (tk tiles_k : ℕ) {u eta lhs_abs rhs_abs u_out eta_out : ℝ}
    (hu : 0 ≤ u) (htk : ((tk - 1 : ℕ) : ℝ) * u ≤ 1) (htiles : ((tiles_k - 1 : ℕ) : ℝ) * u ≤ 1)
    (heta : 0 ≤ eta) (hl : 0 ≤ lhs_abs) (hr : 0 ≤ rhs_abs) (huo : 0 ≤ u_out) :
    gmmErrFormula tk tiles_k u eta lhs_abs rhs_abs u_out eta_out ≤
      gmmErrFormulaFast tk tiles_k u eta lhs_abs rhs_abs u_out eta_out := by
  dsimp only [gmmErrFormula, gmmErrFormulaFast]
  have hta : 0 ≤ (tk : ℝ) * lhs_abs * rhs_abs := by positivity
  have het0 : 0 ≤ treeSumBound tk u eta ((tk : ℝ) * lhs_abs * rhs_abs) ((tk : ℝ) * eta) :=
    treeSumBound_nonneg tk hu heta hta (by positivity)
  have het : treeSumBound tk u eta ((tk : ℝ) * lhs_abs * rhs_abs) ((tk : ℝ) * eta) ≤
      treeSumBoundFast tk u eta ((tk : ℝ) * lhs_abs * rhs_abs) ((tk : ℝ) * eta) :=
    treeSumBound_le_fast tk hu htk heta hta (by positivity) le_rfl le_rfl
  have hea : treeSumBound tiles_k u eta ((tiles_k : ℝ) * ((tk : ℝ) * lhs_abs * rhs_abs))
        ((tiles_k : ℝ) * treeSumBound tk u eta ((tk : ℝ) * lhs_abs * rhs_abs) ((tk : ℝ) * eta)) ≤
      treeSumBoundFast tiles_k u eta ((tiles_k : ℝ) * ((tk : ℝ) * lhs_abs * rhs_abs))
        ((tiles_k : ℝ) * treeSumBoundFast tk u eta ((tk : ℝ) * lhs_abs * rhs_abs) ((tk : ℝ) * eta)) :=
    treeSumBound_le_fast tiles_k hu htiles heta (by positivity) (by positivity) le_rfl
      (mul_le_mul_of_nonneg_left het (Nat.cast_nonneg _))
  have hcr := condRndBound_mono (u_out := u_out) (eta_out := eta_out) huo
    (add_le_add le_rfl hea (a := (tiles_k : ℝ) * ((tk : ℝ) * lhs_abs * rhs_abs)))
  unfold condRndBound at hcr
  exact add_le_add hea hcr

/-- Formal tile-level derivation of `gmm_roundoff` from `STree.err_bound` and `RoundModel`. -/
theorem gmm_tile_err_sound (R : RoundModel) (tk : ℕ) (x y : ℕ → ℝ) (T : STree)
    (hsize : T.size = tk) (lhs_abs rhs_abs : ℝ)
    (hleaf : ∀ i, |y i - x i| ≤ R.eta)
    (ha : T.asum x ≤ (tk : ℝ) * lhs_abs * rhs_abs) :
    |T.fl R y - T.real x| ≤
      treeSumBound tk R.u R.eta ((tk : ℝ) * lhs_abs * rhs_abs) ((tk : ℝ) * R.eta) := by
  have hes : T.esum (fun _ => R.eta) ≤ (tk : ℝ) * R.eta := by
    have hconst : ∀ U : STree, U.esum (fun _ => R.eta) = (U.size : ℝ) * R.eta := by
      intro U; induction U with
      | leaf _ => simp [STree.esum, STree.size]
      | node l r ihl ihr => simp [STree.esum, STree.size, ihl, ihr]; ring
    rw [hconst, hsize]
  simpa [hsize] using stree_err_le_treeSumBound R x y (fun _ => R.eta) T hleaf ha hes

/-- Formal end-to-end 2-level `gmmErrFormula` soundness from `STree.err_bound` and `RoundModel`:
accumulating `tiles_k` K-tiles (each a binary tree of size `tk` with leaf FTZ error `≤ R.eta`)
via any outer binary tree `T_acc` of size `tiles_k` in `float32` (`u_out = 0`) has total
rounding error bounded by `gmmErrFormula tk tiles_k R.u R.eta lhs_abs rhs_abs 0 0`. -/
theorem gmmErrFormula_f32_sound (R : RoundModel) (tk tiles_k : ℕ)
    (x y : ℕ → ℕ → ℝ) (T_tile : ℕ → STree) (T_acc : STree)
    (hsize_tile : ∀ k, (T_tile k).size = tk)
    (hsize_acc : T_acc.size = tiles_k)
    (lhs_abs rhs_abs : ℝ)
    (hleaf : ∀ k i, |y k i - x k i| ≤ R.eta)
    (ha_tile : ∀ k, (T_tile k).asum (x k) ≤ (tk : ℝ) * lhs_abs * rhs_abs) :
    |T_acc.fl R (fun k => (T_tile k).fl R (y k)) -
        T_acc.real (fun k => (T_tile k).real (x k))| ≤
      gmmErrFormula tk tiles_k R.u R.eta lhs_abs rhs_abs 0 0 := by
  set tile_asum := (tk : ℝ) * lhs_abs * rhs_abs
  set e_tile := treeSumBound tk R.u R.eta tile_asum ((tk : ℝ) * R.eta)
  have htile_err : ∀ k, |(T_tile k).fl R (y k) - (T_tile k).real (x k)| ≤ e_tile :=
    fun k => gmm_tile_err_sound R tk (x k) (y k) (T_tile k) (hsize_tile k)
      lhs_abs rhs_abs (hleaf k) (ha_tile k)
  have hconst_esum : ∀ U : STree, U.esum (fun _ => e_tile) = (U.size : ℝ) * e_tile := by
    intro U; induction U with
    | leaf _ => simp [STree.esum, STree.size]
    | node l r ihl ihr => simp [STree.esum, STree.size, ihl, ihr]; ring
  have hconst_asum : ∀ U : STree, U.asum (fun k => (T_tile k).real (x k)) ≤
      (U.size : ℝ) * tile_asum := by
    intro U; induction U with
    | leaf k =>
      simp only [STree.asum, STree.size, Nat.cast_one, one_mul]
      exact (STree.abs_real_le (x k) (T_tile k)).trans (ha_tile k)
    | node l r ihl ihr =>
      simp only [STree.asum, STree.size, Nat.cast_add]
      linarith
  have ha_acc : T_acc.asum (fun k => (T_tile k).real (x k)) ≤ (tiles_k : ℝ) * tile_asum := by
    simpa [hsize_acc] using hconst_asum T_acc
  have hes_acc : T_acc.esum (fun _ => e_tile) ≤ (tiles_k : ℝ) * e_tile := by
    rw [hconst_esum, hsize_acc]
  have hmain := stree_err_le_treeSumBound R
    (fun k => (T_tile k).real (x k)) (fun k => (T_tile k).fl R (y k))
    (fun _ => e_tile) T_acc htile_err ha_acc hes_acc
  rw [hsize_acc] at hmain
  simpa [gmmErrFormula, tile_asum, e_tile] using hmain

/-- Quantized GMM rounding bound across `num_q_blocks` scaled blocks plus optional `existing_out`.
Exact match to `roundoff.quant_gmm_roundoff`. -/
def quantGmmErrFormula (tk tiles_k num_q_blocks : ℕ)
    (u32 eta32 lhs_abs rhs_abs scale_abs existing_abs u_out eta_out : ℝ) : ℝ :=
  let e_blk := gmmErrFormula tk tiles_k u32 eta32 lhs_abs rhs_abs 0 0
  let blk_abs := ((tk * tiles_k : ℕ) : ℝ) * lhs_abs * rhs_abs
  let scaled_abs := blk_abs * scale_abs
  let e_scaled := e_blk * scale_abs + rndBound u32 eta32 (scaled_abs + e_blk * scale_abs)
  let n_leaves := num_q_blocks + (if existing_abs = 0 then 0 else 1)
  let total_asum := (num_q_blocks : ℝ) * scaled_abs + existing_abs
  let total_esum := (num_q_blocks : ℝ) * e_scaled
  let e_acc := treeSumBound n_leaves u32 eta32 total_asum total_esum
  e_acc + (if u_out = 0 then 0 else rndBound u_out eta_out (total_asum + e_acc))

/-- Fast cubic upper bound for `quantGmmErrFormula`. -/
def quantGmmErrFormulaFast (tk tiles_k num_q_blocks : ℕ)
    (u32 eta32 lhs_abs rhs_abs scale_abs existing_abs u_out eta_out : ℝ) : ℝ :=
  let e_blk := gmmErrFormulaFast tk tiles_k u32 eta32 lhs_abs rhs_abs 0 0
  let blk_abs := ((tk * tiles_k : ℕ) : ℝ) * lhs_abs * rhs_abs
  let scaled_abs := blk_abs * scale_abs
  let e_scaled := e_blk * scale_abs + rndBound u32 eta32 (scaled_abs + e_blk * scale_abs)
  let n_leaves := num_q_blocks + (if existing_abs = 0 then 0 else 1)
  let total_asum := (num_q_blocks : ℝ) * scaled_abs + existing_abs
  let total_esum := (num_q_blocks : ℝ) * e_scaled
  let e_acc := treeSumBoundFast n_leaves u32 eta32 total_asum total_esum
  e_acc + (if u_out = 0 then 0 else rndBound u_out eta_out (total_asum + e_acc))

theorem quantGmmErrFormula_le_fast (tk tiles_k num_q_blocks : ℕ)
    {u32 eta32 lhs_abs rhs_abs scale_abs existing_abs u_out eta_out : ℝ}
    (hu : 0 ≤ u32) (htk : ((tk - 1 : ℕ) : ℝ) * u32 ≤ 1)
    (htiles : ((tiles_k - 1 : ℕ) : ℝ) * u32 ≤ 1)
    (hq : (((num_q_blocks + (if existing_abs = 0 then 0 else 1)) - 1 : ℕ) : ℝ) * u32 ≤ 1)
    (heta : 0 ≤ eta32) (hl : 0 ≤ lhs_abs) (hr : 0 ≤ rhs_abs)
    (hs : 0 ≤ scale_abs) (hex : 0 ≤ existing_abs) (huo : 0 ≤ u_out) :
    quantGmmErrFormula tk tiles_k num_q_blocks u32 eta32 lhs_abs rhs_abs scale_abs existing_abs u_out eta_out ≤
      quantGmmErrFormulaFast tk tiles_k num_q_blocks u32 eta32 lhs_abs rhs_abs scale_abs existing_abs u_out eta_out := by
  dsimp only [quantGmmErrFormula, quantGmmErrFormulaFast]
  have hblk0 : 0 ≤ gmmErrFormula tk tiles_k u32 eta32 lhs_abs rhs_abs 0 0 :=
    gmmErrFormula_nonneg tk tiles_k hu heta hl hr le_rfl le_rfl
  have hblk : gmmErrFormula tk tiles_k u32 eta32 lhs_abs rhs_abs 0 0 ≤
      gmmErrFormulaFast tk tiles_k u32 eta32 lhs_abs rhs_abs 0 0 :=
    gmmErrFormula_le_fast tk tiles_k hu htk htiles heta hl hr le_rfl
  have hmul_le : gmmErrFormula tk tiles_k u32 eta32 lhs_abs rhs_abs 0 0 * scale_abs ≤
      gmmErrFormulaFast tk tiles_k u32 eta32 lhs_abs rhs_abs 0 0 * scale_abs :=
    mul_le_mul_of_nonneg_right hblk hs
  set scaled_abs : ℝ := ((tk * tiles_k : ℕ) : ℝ) * lhs_abs * rhs_abs * scale_abs
  have hsa0 : 0 ≤ scaled_abs := by positivity
  have hrnd_le := rndBound_mono (u := u32) (eta := eta32) hu
    (add_le_add (le_rfl : scaled_abs ≤ scaled_abs) hmul_le)
  have hsc0 : 0 ≤ gmmErrFormula tk tiles_k u32 eta32 lhs_abs rhs_abs 0 0 * scale_abs +
      rndBound u32 eta32 (scaled_abs + gmmErrFormula tk tiles_k u32 eta32 lhs_abs rhs_abs 0 0 * scale_abs) :=
    add_nonneg (mul_nonneg hblk0 hs) (rndBound_nonneg hu heta (add_nonneg hsa0 (mul_nonneg hblk0 hs)))
  have hsc_le := add_le_add hmul_le hrnd_le
  set total_asum : ℝ := (num_q_blocks : ℝ) * scaled_abs + existing_abs
  have hta0 : 0 ≤ total_asum := add_nonneg (mul_nonneg (Nat.cast_nonneg num_q_blocks) hsa0) hex
  have hacc := treeSumBound_le_fast (num_q_blocks + (if existing_abs = 0 then 0 else 1))
    hu hq heta hta0 (mul_nonneg (Nat.cast_nonneg num_q_blocks) hsc0)
    (le_rfl : total_asum ≤ total_asum)
    (mul_le_mul_of_nonneg_left hsc_le (Nat.cast_nonneg num_q_blocks))
  have hcr := condRndBound_mono (u_out := u_out) (eta_out := eta_out) huo
    (add_le_add (le_rfl : total_asum ≤ total_asum) hacc)
  unfold condRndBound at hcr
  exact add_le_add hacc hcr

/-! ### Family 2: Regularized RMSNorm + NeoX RoPE (`qkNormRopeErrFormula`) -/

/-- Decidable power-of-two test on `ℕ` (reduces by `rfl` on concrete head dimensions like `128`). -/
def isPow2Nat (n : ℕ) : Bool :=
  n != 0 && (n &&& (n - 1)) == 0

/-- Stage 1 of `qkNormRopeErrFormula`: denominator relative error `rho_denom` as a function of `g`. -/
def qkNormRopeDenomFromG (hd : ℕ) (g x_abs min_rms eps eps_err u32 eta32 : ℝ) : ℝ :=
  let u_div_hd := if isPow2Nat hd then (0 : ℝ) else u32
  let rho_sum := (g - 1) * (x_abs / min_rms) ^ 2
  let e_sum_add := g * (2 * (hd : ℝ) - 1) * eta32
  let rho_ms := (1 + rho_sum) * (1 + u_div_hd) - 1
  let e_ms_add := (1 + u_div_hd) * (e_sum_add / (hd : ℝ)) + eta32
  let denom_lo := min_rms ^ 2 + eps
  (1 + u32) * (1 + rho_ms + (e_ms_add + eps_err) / denom_lo) - 1 + eta32 / denom_lo

/-- Stage 2 of `qkNormRopeErrFormula`: RMSNorm element absolute error `e_norm` from `rho_denom`. -/
def qkNormRopeNormFromDenom (rho_denom x_abs w_abs min_rms u32 eta32 rsqrt_u : ℝ) : ℝ :=
  let rho_rsqrt_exact := rho_denom / (2 * (1 - rho_denom))
  let rho_rstd := (1 + rho_rsqrt_exact) * (1 + rsqrt_u) - 1
  let r1 := (1 + rho_rstd) * (1 + u32) - 1
  let e1 := (1 + u32) * x_abs * eta32 + eta32
  let rho_norm := (1 + r1) * (1 + u32) - 1
  let e_norm_add := (1 + u32) * w_abs * e1 + eta32
  rho_norm * ((x_abs / min_rms) * w_abs) + e_norm_add

/-- Stage 3 of `qkNormRopeErrFormula`: NeoX RoPE rotation + output cast error from `e_norm`. -/
def qkNormRopeOutFromNorm (e_norm norm_abs u32 eta32 cs_abs u_cs eta_cs u_out eta_out : ℝ) : ℝ :=
  let e_cs := if u_cs = 0 then 0 else u_cs * cs_abs + eta_cs
  let prod_comp := (norm_abs + e_norm) * (cs_abs + e_cs)
  let e_mul := norm_abs * e_cs + cs_abs * e_norm + e_norm * e_cs + rndBound u32 eta32 prod_comp
  let rope_abs := 2 * norm_abs * cs_abs
  let e_rope := 2 * e_mul + rndBound u32 eta32 (2 * (prod_comp + rndBound u32 eta32 prod_comp))
  e_rope + condRndBound u_out eta_out (rope_abs + e_rope)

/-- Denominator relative error helper for `qkNormRopeErrFormulaFast`. -/
def qkNormRopeRhoDenomFast (hd : ℕ) (x_abs min_rms eps eps_err u32 eta32 : ℝ) : ℝ :=
  qkNormRopeDenomFromG hd (powUpBinomCubic (hd - 1) u32) x_abs min_rms eps eps_err u32 eta32

/-- Exact rational upper bound for `qk_norm_rope` (exact match to `roundoff.qk_norm_rope_roundoff`). -/
def qkNormRopeErrFormula (hd : ℕ)
    (x_abs w_abs min_rms eps eps_err u32 eta32 rsqrt_u cs_abs u_cs eta_cs u_out eta_out : ℝ) : ℝ :=
  let rho_d := qkNormRopeDenomFromG hd ((1 + u32) ^ (hd - 1)) x_abs min_rms eps eps_err u32 eta32
  let e_norm := qkNormRopeNormFromDenom rho_d x_abs w_abs min_rms u32 eta32 rsqrt_u
  qkNormRopeOutFromNorm e_norm ((x_abs / min_rms) * w_abs) u32 eta32 cs_abs u_cs eta_cs u_out eta_out

/-- Fast cubic upper bound for `qkNormRopeErrFormula`. -/
def qkNormRopeErrFormulaFast (hd : ℕ)
    (x_abs w_abs min_rms eps eps_err u32 eta32 rsqrt_u cs_abs u_cs eta_cs u_out eta_out : ℝ) : ℝ :=
  let rho_d := qkNormRopeDenomFromG hd (powUpBinomCubic (hd - 1) u32) x_abs min_rms eps eps_err u32 eta32
  let e_norm := qkNormRopeNormFromDenom rho_d x_abs w_abs min_rms u32 eta32 rsqrt_u
  qkNormRopeOutFromNorm e_norm ((x_abs / min_rms) * w_abs) u32 eta32 cs_abs u_cs eta_cs u_out eta_out

/-- Grounding of `qkNormRopeErrFormula`'s reciprocal-standard-deviation step in `RsqrtModel` and `rsqrt_rel_err`. -/
theorem qkNormRope_rstd_sound (rm : RsqrtModel) {d d' rho_denom : ℝ}
    (hd : 0 < d) (hr0 : 0 ≤ rho_denom) (hr1 : rho_denom < 1)
    (hdd : |d' - d| ≤ rho_denom * d) :
    |rm.frsqrt d' - (Real.sqrt d)⁻¹| ≤
      ((1 + rho_denom / (2 * (1 - rho_denom))) * (1 + rm.u_rsqrt) - 1) * (Real.sqrt d)⁻¹ + rm.eta := by
  have hd'_lo : (1 - rho_denom) * d ≤ d' := by have := (abs_le.mp hdd).1; linarith
  have hd'_pos : 0 < d' := lt_of_lt_of_le (mul_pos (by linarith) hd) hd'_lo
  have hrel := rsqrt_rel_err hd hr0 hr1 hdd
  have hhw := rm.err d' hd'_pos
  have hsq'_hi : (Real.sqrt d')⁻¹ ≤ (1 + rho_denom / (2 * (1 - rho_denom))) * (Real.sqrt d)⁻¹ := by
    have := (abs_le.mp hrel).2; linarith
  have htri : |rm.frsqrt d' - (Real.sqrt d)⁻¹| ≤
      |rm.frsqrt d' - (Real.sqrt d')⁻¹| + |(Real.sqrt d')⁻¹ - (Real.sqrt d)⁻¹| := by
    have : rm.frsqrt d' - (Real.sqrt d)⁻¹ =
        (rm.frsqrt d' - (Real.sqrt d')⁻¹) + ((Real.sqrt d')⁻¹ - (Real.sqrt d)⁻¹) := by ring
    rw [this]; exact abs_add_le _ _
  calc |rm.frsqrt d' - (Real.sqrt d)⁻¹|
      ≤ (rm.u_rsqrt * (Real.sqrt d')⁻¹ + rm.eta) +
          (rho_denom / (2 * (1 - rho_denom))) * (Real.sqrt d)⁻¹ :=
        htri.trans (add_le_add hhw hrel)
    _ ≤ (rm.u_rsqrt * ((1 + rho_denom / (2 * (1 - rho_denom))) * (Real.sqrt d)⁻¹) + rm.eta) +
          (rho_denom / (2 * (1 - rho_denom))) * (Real.sqrt d)⁻¹ := by
        gcongr; exact rm.hu
    _ = ((1 + rho_denom / (2 * (1 - rho_denom))) * (1 + rm.u_rsqrt) - 1) * (Real.sqrt d)⁻¹ + rm.eta := by
        ring

theorem qkNormRopeDenomFromG_mono (hd : ℕ) {g gf x_abs min_rms eps eps_err u32 eta32 : ℝ}
    (hhd : 1 ≤ hd) (hg1 : 1 ≤ g) (hgf : g ≤ gf) (hrms : 0 < min_rms)
    (heps : 0 ≤ eps) (heps_err : 0 ≤ eps_err) (hu : 0 ≤ u32) (heta : 0 ≤ eta32) :
    0 ≤ qkNormRopeDenomFromG hd g x_abs min_rms eps eps_err u32 eta32 ∧
    qkNormRopeDenomFromG hd g x_abs min_rms eps eps_err u32 eta32 ≤
      qkNormRopeDenomFromG hd gf x_abs min_rms eps eps_err u32 eta32 := by
  dsimp only [qkNormRopeDenomFromG]
  have hud : 0 ≤ (if isPow2Nat hd then (0 : ℝ) else u32) := by split_ifs <;> linarith
  have hhd_pos : (0 : ℝ) < (hd : ℝ) := Nat.cast_pos.mpr (by omega)
  have h2hd : (0 : ℝ) ≤ 2 * (hd : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (hd : ℝ) := Nat.one_le_cast.mpr hhd; linarith
  have hrs0 : 0 ≤ (g - 1) * (x_abs / min_rms) ^ 2 := mul_nonneg (by linarith) (sq_nonneg _)
  have hrs_le : (g - 1) * (x_abs / min_rms) ^ 2 ≤ (gf - 1) * (x_abs / min_rms) ^ 2 :=
    mul_le_mul_of_nonneg_right (by linarith) (sq_nonneg _)
  have hesa0 : 0 ≤ g * (2 * (hd : ℝ) - 1) * eta32 := by positivity
  have hesa_le : g * (2 * (hd : ℝ) - 1) * eta32 ≤ gf * (2 * (hd : ℝ) - 1) * eta32 :=
    mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hgf h2hd) heta
  have hden_pos : 0 < min_rms ^ 2 + eps := by positivity
  have hrms0 : 0 ≤ (1 + (g - 1) * (x_abs / min_rms) ^ 2) * (1 + if isPow2Nat hd then 0 else u32) - 1 := by
    nlinarith
  have hrms_le : (1 + (g - 1) * (x_abs / min_rms) ^ 2) * (1 + if isPow2Nat hd then 0 else u32) - 1 ≤
      (1 + (gf - 1) * (x_abs / min_rms) ^ 2) * (1 + if isPow2Nat hd then 0 else u32) - 1 := by
    nlinarith
  have hema0 : 0 ≤ (1 + if isPow2Nat hd then 0 else u32) * (g * (2 * (hd : ℝ) - 1) * eta32 / (hd : ℝ)) + eta32 := by
    have : 0 ≤ g * (2 * (hd : ℝ) - 1) * eta32 / (hd : ℝ) := div_nonneg hesa0 hhd_pos.le
    nlinarith
  have hema_le : (1 + if isPow2Nat hd then 0 else u32) * (g * (2 * (hd : ℝ) - 1) * eta32 / (hd : ℝ)) + eta32 ≤
      (1 + if isPow2Nat hd then 0 else u32) * (gf * (2 * (hd : ℝ) - 1) * eta32 / (hd : ℝ)) + eta32 := by
    have := div_le_div_of_nonneg_right hesa_le hhd_pos.le
    nlinarith
  have hq0 : 0 ≤ (((1 + if isPow2Nat hd then 0 else u32) * (g * (2 * (hd : ℝ) - 1) * eta32 / (hd : ℝ)) + eta32) + eps_err) /
      (min_rms ^ 2 + eps) := div_nonneg (by linarith) hden_pos.le
  have hq_le := div_le_div_of_nonneg_right (add_le_add hema_le (le_rfl : eps_err ≤ eps_err)) hden_pos.le
  have het_q : 0 ≤ eta32 / (min_rms ^ 2 + eps) := div_nonneg heta hden_pos.le
  exact ⟨by nlinarith, by nlinarith⟩

theorem qkNormRopeNormFromDenom_mono {rd rdf x_abs w_abs min_rms u32 eta32 rsqrt_u : ℝ}
    (hrd0 : 0 ≤ rd) (hrd_le : rd ≤ rdf) (hrdf1 : rdf < 1)
    (hx : 0 ≤ x_abs) (hw : 0 ≤ w_abs) (hrms : 0 < min_rms)
    (hu : 0 ≤ u32) (heta : 0 ≤ eta32) (hrs : 0 ≤ rsqrt_u) :
    0 ≤ qkNormRopeNormFromDenom rd x_abs w_abs min_rms u32 eta32 rsqrt_u ∧
    qkNormRopeNormFromDenom rd x_abs w_abs min_rms u32 eta32 rsqrt_u ≤
      qkNormRopeNormFromDenom rdf x_abs w_abs min_rms u32 eta32 rsqrt_u := by
  dsimp only [qkNormRopeNormFromDenom]
  have hrr0 : 0 ≤ rd / (2 * (1 - rd)) := div_nonneg hrd0 (by linarith only [hrd_le, hrdf1])
  have hrr_le : rd / (2 * (1 - rd)) ≤ rdf / (2 * (1 - rdf)) :=
    div_le_div₀ (by linarith only [hrd0, hrd_le]) hrd_le
      (by linarith only [hrdf1]) (by linarith only [hrd_le])
  have hrstd0 : 0 ≤ (1 + rd / (2 * (1 - rd))) * (1 + rsqrt_u) - 1 := by
    nlinarith only [hrr0, hrs]
  have hrstd_le : (1 + rd / (2 * (1 - rd))) * (1 + rsqrt_u) - 1 ≤
      (1 + rdf / (2 * (1 - rdf))) * (1 + rsqrt_u) - 1 := by
    nlinarith only [hrr_le, hrs]
  set r1 := (1 + ((1 + rd / (2 * (1 - rd))) * (1 + rsqrt_u) - 1)) * (1 + u32) - 1
  set r1_f := (1 + ((1 + rdf / (2 * (1 - rdf))) * (1 + rsqrt_u) - 1)) * (1 + u32) - 1
  have hr1_0 : 0 ≤ r1 := by nlinarith only [hrstd0, hu]
  have hr1_le : r1 ≤ r1_f := by nlinarith only [hrstd_le, hu]
  have hrn0 : 0 ≤ (1 + r1) * (1 + u32) - 1 := by nlinarith only [hr1_0, hu]
  have hrn_le : (1 + r1) * (1 + u32) - 1 ≤ (1 + r1_f) * (1 + u32) - 1 := by
    nlinarith only [hr1_le, hu]
  have hna0 : 0 ≤ (x_abs / min_rms) * w_abs := by positivity
  have hadd0 : 0 ≤ (1 + u32) * w_abs * ((1 + u32) * x_abs * eta32 + eta32) + eta32 := by positivity
  have hmul0 := mul_nonneg hrn0 hna0
  have hmul := mul_le_mul_of_nonneg_right hrn_le hna0
  exact ⟨add_nonneg hmul0 hadd0, add_le_add hmul le_rfl⟩

theorem qkNormRopeOutFromNorm_mono {en enf norm_abs u32 eta32 cs_abs u_cs eta_cs u_out eta_out : ℝ}
    (hen0 : 0 ≤ en) (hen_le : en ≤ enf) (hna0 : 0 ≤ norm_abs)
    (hu : 0 ≤ u32) (heta : 0 ≤ eta32) (hcs : 0 ≤ cs_abs)
    (hucs : 0 ≤ u_cs) (hecs : 0 ≤ eta_cs) (huo : 0 ≤ u_out) (heo : 0 ≤ eta_out) :
    0 ≤ qkNormRopeOutFromNorm en norm_abs u32 eta32 cs_abs u_cs eta_cs u_out eta_out ∧
    qkNormRopeOutFromNorm en norm_abs u32 eta32 cs_abs u_cs eta_cs u_out eta_out ≤
      qkNormRopeOutFromNorm enf norm_abs u32 eta32 cs_abs u_cs eta_cs u_out eta_out := by
  dsimp only [qkNormRopeOutFromNorm]
  have hecs0 : 0 ≤ (if u_cs = 0 then 0 else u_cs * cs_abs + eta_cs) := by split_ifs <;> positivity
  have hpc0 : 0 ≤ (norm_abs + en) * (cs_abs + if u_cs = 0 then 0 else u_cs * cs_abs + eta_cs) :=
    mul_nonneg (add_nonneg hna0 hen0) (add_nonneg hcs hecs0)
  have hpc_le : (norm_abs + en) * (cs_abs + if u_cs = 0 then 0 else u_cs * cs_abs + eta_cs) ≤
      (norm_abs + enf) * (cs_abs + if u_cs = 0 then 0 else u_cs * cs_abs + eta_cs) :=
    mul_le_mul_of_nonneg_right (by linarith only [hen_le]) (add_nonneg hcs hecs0)
  have hrnd1_0 := rndBound_nonneg hu heta hpc0
  have hrnd1_le := rndBound_mono (u := u32) (eta := eta32) hu hpc_le
  have hemul0 : 0 ≤ norm_abs * (if u_cs = 0 then 0 else u_cs * cs_abs + eta_cs) + cs_abs * en +
      en * (if u_cs = 0 then 0 else u_cs * cs_abs + eta_cs) +
      rndBound u32 eta32 ((norm_abs + en) * (cs_abs + if u_cs = 0 then 0 else u_cs * cs_abs + eta_cs)) := by
    positivity
  have hemul_le : norm_abs * (if u_cs = 0 then 0 else u_cs * cs_abs + eta_cs) + cs_abs * en +
        en * (if u_cs = 0 then 0 else u_cs * cs_abs + eta_cs) +
        rndBound u32 eta32 ((norm_abs + en) * (cs_abs + if u_cs = 0 then 0 else u_cs * cs_abs + eta_cs)) ≤
      norm_abs * (if u_cs = 0 then 0 else u_cs * cs_abs + eta_cs) + cs_abs * enf +
        enf * (if u_cs = 0 then 0 else u_cs * cs_abs + eta_cs) +
        rndBound u32 eta32 ((norm_abs + enf) * (cs_abs + if u_cs = 0 then 0 else u_cs * cs_abs + eta_cs)) := by
    have t1 := mul_le_mul_of_nonneg_left hen_le hcs
    have t2 := mul_le_mul_of_nonneg_right hen_le hecs0
    linarith only [t1, t2, hrnd1_le]
  have hrnd2_0 := rndBound_nonneg hu heta
    (show 0 ≤ 2 * ((norm_abs + en) * (cs_abs + if u_cs = 0 then 0 else u_cs * cs_abs + eta_cs) +
      rndBound u32 eta32 ((norm_abs + en) * (cs_abs + if u_cs = 0 then 0 else u_cs * cs_abs + eta_cs))) by
      linarith only [hpc0, hrnd1_0])
  have hrnd2_le := rndBound_mono (u := u32) (eta := eta32) hu
    (show 2 * ((norm_abs + en) * (cs_abs + if u_cs = 0 then 0 else u_cs * cs_abs + eta_cs) +
        rndBound u32 eta32 ((norm_abs + en) * (cs_abs + if u_cs = 0 then 0 else u_cs * cs_abs + eta_cs))) ≤
      2 * ((norm_abs + enf) * (cs_abs + if u_cs = 0 then 0 else u_cs * cs_abs + eta_cs) +
        rndBound u32 eta32 ((norm_abs + enf) * (cs_abs + if u_cs = 0 then 0 else u_cs * cs_abs + eta_cs))) by
      linarith only [hpc_le, hrnd1_le])
  have herope0 := add_nonneg (mul_nonneg (by norm_num : (0 : ℝ) ≤ 2) hemul0) hrnd2_0
  have herope_le := add_le_add (mul_le_mul_of_nonneg_left hemul_le (by norm_num : (0 : ℝ) ≤ 2)) hrnd2_le
  have hcr0 := condRndBound_nonneg (u_out := u_out) (eta_out := eta_out) huo heo
    (add_nonneg (show 0 ≤ 2 * norm_abs * cs_abs by positivity) herope0)
  have hcr_le := condRndBound_mono (u_out := u_out) (eta_out := eta_out) huo
    (add_le_add (le_rfl : 2 * norm_abs * cs_abs ≤ _) herope_le)
  exact ⟨add_nonneg herope0 hcr0, add_le_add herope_le hcr_le⟩

theorem qkNormRopeErrFormula_le_fast (hd : ℕ)
    {x_abs w_abs min_rms eps eps_err u32 eta32 rsqrt_u cs_abs u_cs eta_cs u_out eta_out : ℝ}
    (hhd : 1 ≤ hd) (hx : 0 ≤ x_abs) (hw : 0 ≤ w_abs) (hrms : 0 < min_rms)
    (heps : 0 ≤ eps) (heps_err : 0 ≤ eps_err) (hu : 0 ≤ u32)
    (hhdu : ((hd - 1 : ℕ) : ℝ) * u32 ≤ 1) (heta : 0 ≤ eta32)
    (hrsqrt : 0 ≤ rsqrt_u) (hcs : 0 ≤ cs_abs) (hucs : 0 ≤ u_cs) (hecs : 0 ≤ eta_cs)
    (huo : 0 ≤ u_out) (heo : 0 ≤ eta_out)
    (hrho_d : qkNormRopeRhoDenomFast hd x_abs min_rms eps eps_err u32 eta32 < 1) :
    qkNormRopeErrFormula hd x_abs w_abs min_rms eps eps_err u32 eta32 rsqrt_u cs_abs u_cs eta_cs u_out eta_out ≤
      qkNormRopeErrFormulaFast hd x_abs w_abs min_rms eps eps_err u32 eta32 rsqrt_u cs_abs u_cs eta_cs u_out eta_out := by
  dsimp only [qkNormRopeErrFormula, qkNormRopeErrFormulaFast]
  unfold qkNormRopeRhoDenomFast at hrho_d
  have h1 := qkNormRopeDenomFromG_mono hd (x_abs := x_abs) hhd (one_le_pow₀ (by linarith only [hu]))
    (one_add_pow_le_powUpBinomCubic hu (hd - 1) hhdu) hrms heps heps_err hu heta
  have h2 := qkNormRopeNormFromDenom_mono h1.1 h1.2 hrho_d hx hw hrms hu heta hrsqrt
  exact (qkNormRopeOutFromNorm_mono h2.1 h2.2 (by positivity) hu heta hcs hucs hecs huo heo).2

/-! ### Composable Attention Rounding Primitives (`mulPair`, `relSum`, `expRelFactor`, `scoreErr`, `onlineLinearIter`) -/

/-- Pure relative error factor of `fl(x1 * x2)` matching `roundoff._mul_pair`. -/
def mulPairRel (r1 r2 u : ℝ) : ℝ :=
  (1 + r1) * (1 + r2) * (1 + u) - 1

/-- Additive FTZ error of `fl(x1 * x2)` matching `roundoff._mul_pair`. -/
def mulPairAdd (r1 e1 r2 e2 max1 max2 u eta : ℝ) : ℝ :=
  (1 + u) * ((1 + r2) * max2 * e1 + (1 + r1) * max1 * e2 + e1 * e2) + eta

theorem mulPairRel_nonneg {r1 r2 u : ℝ} (hr1 : 0 ≤ r1) (hr2 : 0 ≤ r2) (hu : 0 ≤ u) :
    0 ≤ mulPairRel r1 r2 u := by
  unfold mulPairRel
  have h12 : 1 ≤ (1 + r1) * (1 + r2) := by nlinarith
  nlinarith

theorem mulPairRel_mono {r1 r1' r2 r2' u : ℝ}
    (hr1 : 0 ≤ r1) (hr2 : 0 ≤ r2) (hu : 0 ≤ u) (h1 : r1 ≤ r1') (h2 : r2 ≤ r2') :
    mulPairRel r1 r2 u ≤ mulPairRel r1' r2' u := by
  unfold mulPairRel
  have hmul : (1 + r1) * (1 + r2) ≤ (1 + r1') * (1 + r2') :=
    mul_le_mul (by linarith) (by linarith) (by linarith) (by linarith)
  exact sub_le_sub_right (mul_le_mul_of_nonneg_right hmul (by linarith)) 1

theorem mulPairAdd_nonneg {r1 e1 r2 e2 max1 max2 u eta : ℝ}
    (hr1 : 0 ≤ r1) (he1 : 0 ≤ e1) (hr2 : 0 ≤ r2) (he2 : 0 ≤ e2)
    (hm1 : 0 ≤ max1) (hm2 : 0 ≤ max2) (hu : 0 ≤ u) (heta : 0 ≤ eta) :
    0 ≤ mulPairAdd r1 e1 r2 e2 max1 max2 u eta := by
  unfold mulPairAdd
  have h1 : 0 ≤ 1 + u := by linarith only [hu]
  have h2 : 0 ≤ 1 + r1 := by linarith only [hr1]
  have h3 : 0 ≤ 1 + r2 := by linarith only [hr2]
  positivity

theorem mulPairAdd_mono {r1 r1' e1 e1' r2 r2' e2 e2' max1 max2 u eta : ℝ}
    (hr1 : 0 ≤ r1) (he1 : 0 ≤ e1) (hr2 : 0 ≤ r2) (he2 : 0 ≤ e2)
    (hm1 : 0 ≤ max1) (hm2 : 0 ≤ max2) (hu : 0 ≤ u)
    (h1 : r1 ≤ r1') (he1' : e1 ≤ e1') (h2 : r2 ≤ r2') (he2' : e2 ≤ e2') :
    mulPairAdd r1 e1 r2 e2 max1 max2 u eta ≤ mulPairAdd r1' e1' r2' e2' max1 max2 u eta := by
  unfold mulPairAdd
  have t1 : (1 + r2) * max2 * e1 ≤ (1 + r2') * max2 * e1' := by
    have : (1 + r2) * max2 ≤ (1 + r2') * max2 :=
      mul_le_mul_of_nonneg_right (by linarith only [h2]) hm2
    exact mul_le_mul this he1' he1 (mul_nonneg (by linarith only [hr2, h2]) hm2)
  have t2 : (1 + r1) * max1 * e2 ≤ (1 + r1') * max1 * e2' := by
    have : (1 + r1) * max1 ≤ (1 + r1') * max1 :=
      mul_le_mul_of_nonneg_right (by linarith only [h1]) hm1
    exact mul_le_mul this he2' he2 (mul_nonneg (by linarith only [hr1, h1]) hm1)
  have t3 : e1 * e2 ≤ e1' * e2' := mul_le_mul he1' he2' he2 (by linarith only [he1, he1'])
  have tsum : (1 + r2) * max2 * e1 + (1 + r1) * max1 * e2 + e1 * e2 ≤
      (1 + r2') * max2 * e1' + (1 + r1') * max1 * e2' + e1' * e2' := by
    linarith only [t1, t2, t3]
  have hmul := mul_le_mul_of_nonneg_left tsum (show 0 ≤ 1 + u by linarith only [hu])
  linarith only [hmul]

/-- Soundness of `(mulPairRel, mulPairAdd)` from `mul_err` and `RoundModel`. -/
theorem mulPair_sound (R : RoundModel) {X Y x y r1 e1 r2 e2 max1 max2 : ℝ}
    (hr1 : 0 ≤ r1) (he1 : 0 ≤ e1) (hr2 : 0 ≤ r2) (he2 : 0 ≤ e2)
    (hX : |X| ≤ max1) (hY : |Y| ≤ max2)
    (hx : |x - X| ≤ r1 * |X| + e1) (hy : |y - Y| ≤ r2 * |Y| + e2) :
    |R.fl (x * y) - X * Y| ≤
      mulPairRel r1 r2 R.u * |X * Y| + mulPairAdd r1 e1 r2 e2 max1 max2 R.u R.eta := by
  have hm := mul_err hx hy
  have hexp : |X| * (r2 * |Y| + e2) + |Y| * (r1 * |X| + e1) + (r1 * |X| + e1) * (r2 * |Y| + e2) =
      ((1 + r1) * (1 + r2) - 1) * (|X| * |Y|) + ((1 + r2) * |Y| * e1 + (1 + r1) * |X| * e2 + e1 * e2) := by
    ring
  rw [hexp, ← abs_mul] at hm
  have hadd_le : (1 + r2) * |Y| * e1 + (1 + r1) * |X| * e2 + e1 * e2 ≤
      (1 + r2) * max2 * e1 + (1 + r1) * max1 * e2 + e1 * e2 := by
    have t1 : (1 + r2) * |Y| * e1 ≤ (1 + r2) * max2 * e1 :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hY (by linarith only [hr2])) he1
    have t2 : (1 + r1) * |X| * e2 ≤ (1 + r1) * max1 * e2 :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hX (by linarith only [hr1])) he2
    linarith only [t1, t2]
  have hm2 : |x * y - X * Y| ≤
      ((1 + r1) * (1 + r2) - 1) * |X * Y| + ((1 + r2) * max2 * e1 + (1 + r1) * max1 * e2 + e1 * e2) := by
    linarith only [hm, hadd_le]
  have hxy_abs : |x * y| ≤ |X * Y| + |x * y - X * Y| := by
    have h1 := abs_add_le (X * Y) (x * y - X * Y)
    have h2 : X * Y + (x * y - X * Y) = x * y := by ring
    rwa [h2] at h1
  have htri : |R.fl (x * y) - X * Y| ≤ |R.fl (x * y) - x * y| + |x * y - X * Y| := by
    have h1 := abs_add_le (R.fl (x * y) - x * y) (x * y - X * Y)
    have h2 : (R.fl (x * y) - x * y) + (x * y - X * Y) = R.fl (x * y) - X * Y := by ring
    rwa [h2] at h1
  have hr := R.err (x * y)
  unfold mulPairRel mulPairAdd
  have hstep1 : |R.fl (x * y) - X * Y| ≤ (R.u * |x * y| + R.eta) + |x * y - X * Y| :=
    htri.trans (add_le_add hr (le_rfl : |x * y - X * Y| ≤ |x * y - X * Y|))
  have hstep2 : R.u * |x * y| ≤ R.u * (|X * Y| + |x * y - X * Y|) :=
    mul_le_mul_of_nonneg_left hxy_abs R.hu
  have hstep3 : (1 + R.u) * |x * y - X * Y| ≤
      (1 + R.u) * (((1 + r1) * (1 + r2) - 1) * |X * Y| +
        ((1 + r2) * max2 * e1 + (1 + r1) * max1 * e2 + e1 * e2)) :=
    mul_le_mul_of_nonneg_left hm2 (by linarith [R.hu])
  have hring : R.u * |X * Y| + (1 + R.u) * (((1 + r1) * (1 + r2) - 1) * |X * Y| +
        ((1 + r2) * max2 * e1 + (1 + r1) * max1 * e2 + e1 * e2)) + R.eta =
      ((1 + r1) * (1 + r2) * (1 + R.u) - 1) * |X * Y| +
        ((1 + R.u) * ((1 + r2) * max2 * e1 + (1 + r1) * max1 * e2 + e1 * e2) + R.eta) := by
    ring
  linarith only [hstep1, hstep2, hstep3, hring]

/-- Pure relative tree-summation factor matching `roundoff._rel_sum_rel`. -/
def relSumRel (n : ℕ) (u rho : ℝ) : ℝ :=
  let g := (1 + u) ^ (n - 1)
  g * rho + (g - 1)

/-- Pure additive FTZ tree-summation error matching `roundoff._rel_sum_eta`. -/
def relSumEta (n : ℕ) (u eta e_leaf : ℝ) : ℝ :=
  let g := (1 + u) ^ (n - 1)
  g * ((n : ℝ) * e_leaf + ((n - 1 : ℕ) : ℝ) * eta)

def relSumRelFast (n : ℕ) (u rho : ℝ) : ℝ :=
  let g := powUpBinomCubic (n - 1) u
  g * rho + (g - 1)

def relSumEtaFast (n : ℕ) (u eta e_leaf : ℝ) : ℝ :=
  let g := powUpBinomCubic (n - 1) u
  g * ((n : ℝ) * e_leaf + ((n - 1 : ℕ) : ℝ) * eta)

theorem relSumRel_nonneg (n : ℕ) {u rho : ℝ} (hu : 0 ≤ u) (hr : 0 ≤ rho) :
    0 ≤ relSumRel n u rho := by
  unfold relSumRel
  have hg1 : 1 ≤ (1 + u) ^ (n - 1) := one_le_pow₀ (by linarith)
  nlinarith

theorem relSumEta_nonneg (n : ℕ) {u eta e_leaf : ℝ}
    (hu : 0 ≤ u) (heta : 0 ≤ eta) (he : 0 ≤ e_leaf) :
    0 ≤ relSumEta n u eta e_leaf := by
  unfold relSumEta
  have hg0 : 0 ≤ (1 + u) ^ (n - 1) := pow_nonneg (by linarith) _
  positivity

theorem relSumRel_le_fast (n : ℕ) {u rho rho' : ℝ}
    (hu : 0 ≤ u) (hnu : ((n - 1 : ℕ) : ℝ) * u ≤ 1) (hr0 : 0 ≤ rho) (hr : rho ≤ rho') :
    relSumRel n u rho ≤ relSumRelFast n u rho' := by
  unfold relSumRel relSumRelFast
  have hgf : (1 + u) ^ (n - 1) ≤ powUpBinomCubic (n - 1) u :=
    one_add_pow_le_powUpBinomCubic hu (n - 1) hnu
  have hgf1 : 1 ≤ powUpBinomCubic (n - 1) u := one_le_powUpBinomCubic (n - 1) hu hnu
  have h1 : (1 + u) ^ (n - 1) * rho ≤ powUpBinomCubic (n - 1) u * rho' :=
    mul_le_mul hgf hr hr0 (by linarith)
  linarith

theorem relSumEta_le_fast (n : ℕ) {u eta e_leaf e_leaf' : ℝ}
    (hu : 0 ≤ u) (hnu : ((n - 1 : ℕ) : ℝ) * u ≤ 1) (heta : 0 ≤ eta)
    (he0 : 0 ≤ e_leaf) (he : e_leaf ≤ e_leaf') :
    relSumEta n u eta e_leaf ≤ relSumEtaFast n u eta e_leaf' := by
  unfold relSumEta relSumEtaFast
  have hgf : (1 + u) ^ (n - 1) ≤ powUpBinomCubic (n - 1) u :=
    one_add_pow_le_powUpBinomCubic hu (n - 1) hnu
  have hgf0 : 0 ≤ powUpBinomCubic (n - 1) u := by
    linarith [one_le_powUpBinomCubic (n - 1) hu hnu]
  have hinner0 : 0 ≤ (n : ℝ) * e_leaf + ((n - 1 : ℕ) : ℝ) * eta := by positivity
  have hinner : (n : ℝ) * e_leaf + ((n - 1 : ℕ) : ℝ) * eta ≤
      (n : ℝ) * e_leaf' + ((n - 1 : ℕ) : ℝ) * eta := by
    have := mul_le_mul_of_nonneg_left he (Nat.cast_nonneg n)
    linarith
  exact mul_le_mul hgf hinner hinner0 hgf0

/-- Exact soundness of `(relSumRel, relSumEta)` from `STree.err_bound`:
summing any binary tree `T` whose leaves satisfy `|y i - x i| ≤ rho * |x i| + e_leaf`
has error bounded by `relSumRel T.size R.u rho * asum + relSumEta T.size R.u R.eta e_leaf`. -/
theorem stree_rel_add_err_sound (R : RoundModel) (x y : ℕ → ℝ) (T : STree)
    {rho e_leaf asum : ℝ} (hrho : 0 ≤ rho)
    (hleaf : ∀ i, |y i - x i| ≤ rho * |x i| + e_leaf)
    (ha : T.asum x ≤ asum) :
    |T.fl R y - T.real x| ≤
      relSumRel T.size R.u rho * asum + relSumEta T.size R.u R.eta e_leaf := by
  have hesum_eq : ∀ U : STree, U.esum (fun i => rho * |x i| + e_leaf) =
      rho * U.asum x + (U.size : ℝ) * e_leaf := by
    intro U; induction U with
    | leaf i => simp [STree.esum, STree.asum, STree.size]
    | node l r ihl ihr => simp [STree.esum, STree.asum, STree.size, ihl, ihr]; ring
  have hes : T.esum (fun i => rho * |x i| + e_leaf) ≤ rho * asum + (T.size : ℝ) * e_leaf := by
    rw [hesum_eq]
    have := mul_le_mul_of_nonneg_left ha hrho
    linarith
  have hb := stree_err_le_treeSumBound R x y (fun i => rho * |x i| + e_leaf) T hleaf ha hes
  have hid : treeSumBound T.size R.u R.eta asum (rho * asum + (T.size : ℝ) * e_leaf) =
      relSumRel T.size R.u rho * asum + relSumEta T.size R.u R.eta e_leaf := by
    unfold treeSumBound relSumRel relSumEta; ring
  rwa [hid] at hb

/-- Relative exponential error factor matching `roundoff.exp_rel` and `exp_rel_err`. -/
def expRelFactor (d ue : ℝ) : ℝ :=
  let lip := d * (1 + d)
  lip + ue * (1 + lip)

/-- Outward rational upper bound on `Real.log 2` matching `roundoff._LN2_UP`. -/
def ln2UpRat : ℝ := (693147181 : ℝ) / 1000000000

/-- Relative base-2 exponential error factor matching `roundoff.exp2_rel` and `exp2_rel_err`. -/
def exp2RelFactor (d ue2 : ℝ) : ℝ :=
  let dl := d * ln2UpRat
  let lip := dl * (1 + dl)
  lip + ue2 * (1 + lip)

theorem expRelFactor_nonneg {d ue : ℝ} (hd : 0 ≤ d) (hue : 0 ≤ ue) :
    0 ≤ expRelFactor d ue := by
  unfold expRelFactor; positivity

theorem expRelFactor_mono {d d' ue : ℝ} (hd : 0 ≤ d) (hue : 0 ≤ ue) (hdd : d ≤ d') :
    expRelFactor d ue ≤ expRelFactor d' ue := by
  unfold expRelFactor
  have hlip : d * (1 + d) ≤ d' * (1 + d') :=
    mul_le_mul hdd (by linarith) (by linarith) (by linarith)
  nlinarith

theorem exp2RelFactor_nonneg {d ue2 : ℝ} (hd : 0 ≤ d) (hue : 0 ≤ ue2) :
    0 ≤ exp2RelFactor d ue2 := by
  unfold exp2RelFactor ln2UpRat; positivity

theorem exp2RelFactor_mono {d d' ue2 : ℝ} (hd : 0 ≤ d) (hue : 0 ≤ ue2) (hdd : d ≤ d') :
    exp2RelFactor d ue2 ≤ exp2RelFactor d' ue2 := by
  unfold exp2RelFactor ln2UpRat
  have hdl : d * ((693147181 : ℝ) / 1000000000) ≤ d' * ((693147181 : ℝ) / 1000000000) :=
    mul_le_mul_of_nonneg_right hdd (by norm_num)
  have hdl0 : 0 ≤ d * ((693147181 : ℝ) / 1000000000) := mul_nonneg hd (by norm_num)
  have hlip : (d * ((693147181 : ℝ) / 1000000000)) * (1 + d * ((693147181 : ℝ) / 1000000000)) ≤
      (d' * ((693147181 : ℝ) / 1000000000)) * (1 + d' * ((693147181 : ℝ) / 1000000000)) :=
    mul_le_mul hdl (by linarith) (by linarith) (by linarith)
  nlinarith

/-- Scaled dot-product score error `(e_s, s_comp_abs)` matching `roundoff._score_err`. -/
def scoreErr (head_dim : ℕ)
    (q_abs k_abs scale scale_rep_err r_q e_q r_k e_k u_qk_mul u32 eta32 : ℝ) : ℝ × ℝ :=
  let leaf_rel := mulPairRel r_q r_k u_qk_mul
  let leaf_eta := mulPairAdd r_q e_q r_k e_k q_abs k_abs u_qk_mul eta32
  let qk := (head_dim : ℝ) * q_abs * k_abs
  let esum := leaf_rel * qk + (head_dim : ℝ) * leaf_eta
  let e_dot := treeSumBound head_dim u32 eta32 qk esum
  let dot_comp_abs := qk + e_dot
  let scale_comp_abs := scale + scale_rep_err
  let s_abs := scale * qk
  let e_scale_mul := scale * e_dot + scale_rep_err * qk + scale_rep_err * e_dot
  let e_s := e_scale_mul + rndBound u32 eta32 (scale_comp_abs * dot_comp_abs)
  (e_s, s_abs + e_s)

def scoreErrFast (head_dim : ℕ)
    (q_abs k_abs scale scale_rep_err r_q e_q r_k e_k u_qk_mul u32 eta32 : ℝ) : ℝ × ℝ :=
  let leaf_rel := mulPairRel r_q r_k u_qk_mul
  let leaf_eta := mulPairAdd r_q e_q r_k e_k q_abs k_abs u_qk_mul eta32
  let qk := (head_dim : ℝ) * q_abs * k_abs
  let esum := leaf_rel * qk + (head_dim : ℝ) * leaf_eta
  let e_dot := treeSumBoundFast head_dim u32 eta32 qk esum
  let dot_comp_abs := qk + e_dot
  let scale_comp_abs := scale + scale_rep_err
  let s_abs := scale * qk
  let e_scale_mul := scale * e_dot + scale_rep_err * qk + scale_rep_err * e_dot
  let e_s := e_scale_mul + rndBound u32 eta32 (scale_comp_abs * dot_comp_abs)
  (e_s, s_abs + e_s)

theorem scoreErr_le_fast (head_dim : ℕ)
    {q_abs k_abs scale scale_rep_err r_q e_q r_k e_k u_qk_mul u32 eta32 : ℝ}
    (hq : 0 ≤ q_abs) (hk : 0 ≤ k_abs) (hs : 0 ≤ scale) (hsr : 0 ≤ scale_rep_err)
    (hrq : 0 ≤ r_q) (heq : 0 ≤ e_q) (hrk : 0 ≤ r_k) (hek : 0 ≤ e_k)
    (hum : 0 ≤ u_qk_mul) (hu : 0 ≤ u32) (hhdu : ((head_dim - 1 : ℕ) : ℝ) * u32 ≤ 1)
    (heta : 0 ≤ eta32) :
    0 ≤ (scoreErr head_dim q_abs k_abs scale scale_rep_err r_q e_q r_k e_k u_qk_mul u32 eta32).1 ∧
    0 ≤ (scoreErr head_dim q_abs k_abs scale scale_rep_err r_q e_q r_k e_k u_qk_mul u32 eta32).2 ∧
    (scoreErr head_dim q_abs k_abs scale scale_rep_err r_q e_q r_k e_k u_qk_mul u32 eta32).1 ≤
      (scoreErrFast head_dim q_abs k_abs scale scale_rep_err r_q e_q r_k e_k u_qk_mul u32 eta32).1 ∧
    (scoreErr head_dim q_abs k_abs scale scale_rep_err r_q e_q r_k e_k u_qk_mul u32 eta32).2 ≤
      (scoreErrFast head_dim q_abs k_abs scale scale_rep_err r_q e_q r_k e_k u_qk_mul u32 eta32).2 := by
  unfold scoreErr scoreErrFast
  have hlr : 0 ≤ mulPairRel r_q r_k u_qk_mul := mulPairRel_nonneg hrq hrk hum
  have hle : 0 ≤ mulPairAdd r_q e_q r_k e_k q_abs k_abs u_qk_mul eta32 :=
    mulPairAdd_nonneg hrq heq hrk hek hq hk hum heta
  set qk := (head_dim : ℝ) * q_abs * k_abs
  have hqk : 0 ≤ qk := by positivity
  set esum := mulPairRel r_q r_k u_qk_mul * qk +
      (head_dim : ℝ) * mulPairAdd r_q e_q r_k e_k q_abs k_abs u_qk_mul eta32
  have hesum : 0 ≤ esum := by positivity
  have hedot0 : 0 ≤ treeSumBound head_dim u32 eta32 qk esum :=
    treeSumBound_nonneg head_dim hu heta hqk hesum
  have hedot : treeSumBound head_dim u32 eta32 qk esum ≤ treeSumBoundFast head_dim u32 eta32 qk esum :=
    treeSumBound_le_fast head_dim hu hhdu heta hqk hesum le_rfl le_rfl
  have hmul1 : scale * treeSumBound head_dim u32 eta32 qk esum ≤
      scale * treeSumBoundFast head_dim u32 eta32 qk esum :=
    mul_le_mul_of_nonneg_left hedot hs
  have hmul2 : scale_rep_err * treeSumBound head_dim u32 eta32 qk esum ≤
      scale_rep_err * treeSumBoundFast head_dim u32 eta32 qk esum :=
    mul_le_mul_of_nonneg_left hedot hsr
  have hpre : (scale + scale_rep_err) * (qk + treeSumBound head_dim u32 eta32 qk esum) ≤
      (scale + scale_rep_err) * (qk + treeSumBoundFast head_dim u32 eta32 qk esum) :=
    mul_le_mul_of_nonneg_left (by linarith) (by linarith)
  have hrnd0 : 0 ≤ rndBound u32 eta32 ((scale + scale_rep_err) * (qk + treeSumBound head_dim u32 eta32 qk esum)) :=
    rndBound_nonneg hu heta (by positivity)
  have hrnd := rndBound_mono (u := u32) (eta := eta32) hu hpre
  refine ⟨by positivity, by positivity, by linarith, by linarith⟩

/-- Base-2 scaled dot-product score error `(e_s2, s2_comp_abs)` matching `roundoff._score2_err`. -/
def score2Err (head_dim : ℕ)
    (q_abs k_abs c_up c_rep_err c_comp_abs r_q e_q r_k e_k u_qk_mul u32 eta32 : ℝ) : ℝ × ℝ :=
  let leaf_rel := mulPairRel r_q r_k u_qk_mul
  let leaf_eta := mulPairAdd r_q e_q r_k e_k q_abs k_abs u_qk_mul eta32
  let qk := (head_dim : ℝ) * q_abs * k_abs
  let esum := leaf_rel * qk + (head_dim : ℝ) * leaf_eta
  let e_dot := treeSumBound head_dim u32 eta32 qk esum
  let dot_comp_abs := qk + e_dot
  let s2_abs := c_up * qk
  let e_s2_mul := c_up * e_dot + c_rep_err * qk + c_rep_err * e_dot
  let e_s2 := e_s2_mul + rndBound u32 eta32 (c_comp_abs * dot_comp_abs)
  (e_s2, s2_abs + e_s2)

def score2ErrFast (head_dim : ℕ)
    (q_abs k_abs c_up c_rep_err c_comp_abs r_q e_q r_k e_k u_qk_mul u32 eta32 : ℝ) : ℝ × ℝ :=
  let leaf_rel := mulPairRel r_q r_k u_qk_mul
  let leaf_eta := mulPairAdd r_q e_q r_k e_k q_abs k_abs u_qk_mul eta32
  let qk := (head_dim : ℝ) * q_abs * k_abs
  let esum := leaf_rel * qk + (head_dim : ℝ) * leaf_eta
  let e_dot := treeSumBoundFast head_dim u32 eta32 qk esum
  let dot_comp_abs := qk + e_dot
  let s2_abs := c_up * qk
  let e_s2_mul := c_up * e_dot + c_rep_err * qk + c_rep_err * e_dot
  let e_s2 := e_s2_mul + rndBound u32 eta32 (c_comp_abs * dot_comp_abs)
  (e_s2, s2_abs + e_s2)

theorem score2Err_le_fast (head_dim : ℕ)
    {q_abs k_abs c_up c_rep_err c_comp_abs r_q e_q r_k e_k u_qk_mul u32 eta32 : ℝ}
    (hq : 0 ≤ q_abs) (hk : 0 ≤ k_abs) (hc : 0 ≤ c_up) (hcr : 0 ≤ c_rep_err) (hcc : 0 ≤ c_comp_abs)
    (hrq : 0 ≤ r_q) (heq : 0 ≤ e_q) (hrk : 0 ≤ r_k) (hek : 0 ≤ e_k)
    (hum : 0 ≤ u_qk_mul) (hu : 0 ≤ u32) (hhdu : ((head_dim - 1 : ℕ) : ℝ) * u32 ≤ 1)
    (heta : 0 ≤ eta32) :
    0 ≤ (score2Err head_dim q_abs k_abs c_up c_rep_err c_comp_abs r_q e_q r_k e_k u_qk_mul u32 eta32).1 ∧
    0 ≤ (score2Err head_dim q_abs k_abs c_up c_rep_err c_comp_abs r_q e_q r_k e_k u_qk_mul u32 eta32).2 ∧
    (score2Err head_dim q_abs k_abs c_up c_rep_err c_comp_abs r_q e_q r_k e_k u_qk_mul u32 eta32).1 ≤
      (score2ErrFast head_dim q_abs k_abs c_up c_rep_err c_comp_abs r_q e_q r_k e_k u_qk_mul u32 eta32).1 ∧
    (score2Err head_dim q_abs k_abs c_up c_rep_err c_comp_abs r_q e_q r_k e_k u_qk_mul u32 eta32).2 ≤
      (score2ErrFast head_dim q_abs k_abs c_up c_rep_err c_comp_abs r_q e_q r_k e_k u_qk_mul u32 eta32).2 := by
  unfold score2Err score2ErrFast
  have hlr : 0 ≤ mulPairRel r_q r_k u_qk_mul := mulPairRel_nonneg hrq hrk hum
  have hle : 0 ≤ mulPairAdd r_q e_q r_k e_k q_abs k_abs u_qk_mul eta32 :=
    mulPairAdd_nonneg hrq heq hrk hek hq hk hum heta
  set qk := (head_dim : ℝ) * q_abs * k_abs
  have hqk : 0 ≤ qk := by positivity
  set esum := mulPairRel r_q r_k u_qk_mul * qk +
      (head_dim : ℝ) * mulPairAdd r_q e_q r_k e_k q_abs k_abs u_qk_mul eta32
  have hesum : 0 ≤ esum := by positivity
  have hedot0 : 0 ≤ treeSumBound head_dim u32 eta32 qk esum :=
    treeSumBound_nonneg head_dim hu heta hqk hesum
  have hedot : treeSumBound head_dim u32 eta32 qk esum ≤ treeSumBoundFast head_dim u32 eta32 qk esum :=
    treeSumBound_le_fast head_dim hu hhdu heta hqk hesum le_rfl le_rfl
  have hmul1 : c_up * treeSumBound head_dim u32 eta32 qk esum ≤
      c_up * treeSumBoundFast head_dim u32 eta32 qk esum :=
    mul_le_mul_of_nonneg_left hedot hc
  have hmul2 : c_rep_err * treeSumBound head_dim u32 eta32 qk esum ≤
      c_rep_err * treeSumBoundFast head_dim u32 eta32 qk esum :=
    mul_le_mul_of_nonneg_left hedot hcr
  have hpre : c_comp_abs * (qk + treeSumBound head_dim u32 eta32 qk esum) ≤
      c_comp_abs * (qk + treeSumBoundFast head_dim u32 eta32 qk esum) :=
    mul_le_mul_of_nonneg_left (by linarith) hcc
  have hrnd0 : 0 ≤ rndBound u32 eta32 (c_comp_abs * (qk + treeSumBound head_dim u32 eta32 qk esum)) :=
    rndBound_nonneg hu heta (by positivity)
  have hrnd := rndBound_mono (u := u32) (eta := eta32) hu hpre
  refine ⟨by positivity, by positivity, by linarith, by linarith⟩

/-- Linear 2x2 step recurrence `(r_k, e_k)` across `k = n_blocks - 1` online rescaling blocks,
matching the `for _ in range(n_blocks - 1):` loop in `roundoff.online_normalized` and
`roundoff.online_exp2_normalized` with 100% algebraic identity. -/
def onlineLinearIter : ℕ → ℝ → ℝ → ℝ → ℝ → ℝ → ℝ → ℝ × ℝ
  | 0, _, _, _, _, R0, e0 => (R0 - 1, e0)
  | k + 1, A, B, C, D, R0, e0 =>
      let prev := onlineLinearIter k A B C D R0 e0
      let Rk := prev.1 + 1
      let ek := prev.2
      (A * Rk - 1, B * ek + C * Rk + D)

/-- Fast polynomial upper bound for `onlineLinearIter`. -/
def onlineLinearIterFast (k : ℕ) (A B C D R0 e0 : ℝ) : ℝ × ℝ :=
  let gA := powUpBinomCubic k (A - 1)
  let gB := powUpBinomCubic k (B - 1)
  (gA * R0 - 1, gB * e0 + (k : ℝ) * gB * (C * R0 + D))

theorem onlineLinearIter_fst (k : ℕ) (A B C D R0 e0 : ℝ) :
    (onlineLinearIter k A B C D R0 e0).1 + 1 = A ^ k * R0 := by
  induction k with
  | zero => simp [onlineLinearIter]
  | succ k ih =>
    simp only [onlineLinearIter]
    rw [ih, pow_succ']
    ring

theorem onlineLinearIter_snd_nonneg (k : ℕ) {A B C D R0 e0 : ℝ}
    (hA : 0 ≤ A) (hB : 0 ≤ B) (hC : 0 ≤ C) (hD : 0 ≤ D) (hR0 : 0 ≤ R0) (he0 : 0 ≤ e0) :
    0 ≤ (onlineLinearIter k A B C D R0 e0).2 := by
  induction k with
  | zero => simpa [onlineLinearIter] using he0
  | succ k ih =>
    simp only [onlineLinearIter]
    rw [onlineLinearIter_fst]
    have hRk : 0 ≤ A ^ k * R0 := mul_nonneg (pow_nonneg hA k) hR0
    positivity

theorem onlineLinearIter_snd_le (k : ℕ) {A B C D R0 e0 : ℝ}
    (hA : 1 ≤ A) (hAB : A ≤ B) (hC : 0 ≤ C) (hD : 0 ≤ D) (hR0 : 0 ≤ R0) (_he0 : 0 ≤ e0) :
    (onlineLinearIter k A B C D R0 e0).2 ≤ B ^ k * e0 + (k : ℝ) * B ^ k * (C * R0 + D) := by
  induction k with
  | zero => simp [onlineLinearIter]
  | succ k ih =>
    have hB1 : 1 ≤ B := hA.trans hAB
    have hB0 : 0 ≤ B := by linarith
    have hAkBk : A ^ k ≤ B ^ k := pow_le_pow_left₀ (by linarith) hAB k
    have hBk_pos : 0 ≤ B ^ k := pow_nonneg hB0 k
    have hBk_succ : B ^ k ≤ B ^ (k + 1) := by
      rw [pow_succ]; exact le_mul_of_one_le_right hBk_pos hB1
    have h1_succ : 1 ≤ B ^ (k + 1) := one_le_pow₀ hB1
    simp only [onlineLinearIter]
    rw [onlineLinearIter_fst]
    have t1 : B * (onlineLinearIter k A B C D R0 e0).2 ≤
        B ^ (k + 1) * e0 + (k : ℝ) * B ^ (k + 1) * (C * R0 + D) := by
      have hm := mul_le_mul_of_nonneg_left ih hB0
      have heq : B * (B ^ k * e0 + (k : ℝ) * B ^ k * (C * R0 + D)) =
          B ^ (k + 1) * e0 + (k : ℝ) * B ^ (k + 1) * (C * R0 + D) := by
        rw [pow_succ']; ring
      rwa [heq] at hm
    have t2 : C * (A ^ k * R0) ≤ B ^ (k + 1) * (C * R0) := by
      have : A ^ k ≤ B ^ (k + 1) := hAkBk.trans hBk_succ
      have := mul_le_mul_of_nonneg_right this (mul_nonneg hC hR0)
      linarith
    have t3 : D ≤ B ^ (k + 1) * D := le_mul_of_one_le_left hD h1_succ
    push_cast
    linarith

theorem onlineLinearIter_mono (k : ℕ) {A A' B B' C C' D D' R0 R0' e0 e0' : ℝ}
    (hA : 1 ≤ A) (hAA : A ≤ A') (hB : 0 ≤ B) (hBB : B ≤ B')
    (hC : 0 ≤ C) (hCC : C ≤ C') (hD : 0 ≤ D) (hDD : D ≤ D')
    (hR0 : 1 ≤ R0) (hRR : R0 ≤ R0') (he0 : 0 ≤ e0) (hee : e0 ≤ e0') :
    (onlineLinearIter k A B C D R0 e0).1 ≤ (onlineLinearIter k A' B' C' D' R0' e0').1 ∧
    (onlineLinearIter k A B C D R0 e0).2 ≤ (onlineLinearIter k A' B' C' D' R0' e0').2 := by
  constructor
  · have h1 := onlineLinearIter_fst k A B C D R0 e0
    have h2 := onlineLinearIter_fst k A' B' C' D' R0' e0'
    have hp : A ^ k * R0 ≤ A' ^ k * R0' :=
      mul_le_mul (pow_le_pow_left₀ (by linarith) hAA k) hRR (by linarith)
        (pow_nonneg (by linarith) k)
    linarith
  · induction k with
    | zero => simpa [onlineLinearIter] using hee
    | succ k ih =>
      simp only [onlineLinearIter]
      rw [onlineLinearIter_fst, onlineLinearIter_fst]
      have hprev0 : 0 ≤ (onlineLinearIter k A B C D R0 e0).2 :=
        onlineLinearIter_snd_nonneg k (by linarith) hB hC hD (by linarith) he0
      have hRk0 : 0 ≤ A ^ k * R0 := mul_nonneg (pow_nonneg (by linarith) k) (by linarith)
      have hRk_le : A ^ k * R0 ≤ A' ^ k * R0' :=
        mul_le_mul (pow_le_pow_left₀ (by linarith) hAA k) hRR (by linarith)
          (pow_nonneg (by linarith) k)
      have t1 : B * (onlineLinearIter k A B C D R0 e0).2 ≤
          B' * (onlineLinearIter k A' B' C' D' R0' e0').2 :=
        mul_le_mul hBB ih hprev0 (by linarith)
      have t2 : C * (A ^ k * R0) ≤ C' * (A' ^ k * R0') :=
        mul_le_mul hCC hRk_le hRk0 (by linarith)
      linarith

theorem onlineLinearIter_le_fast (k : ℕ) {A A' B B' C C' D D' R0 R0' e0 e0' : ℝ}
    (hA : 1 ≤ A) (hAB : A ≤ B) (hAA : A ≤ A') (hA'B' : A' ≤ B') (hBB : B ≤ B')
    (hC : 0 ≤ C) (hCC : C ≤ C') (hD : 0 ≤ D) (hDD : D ≤ D')
    (hR0 : 1 ≤ R0) (hRR : R0 ≤ R0') (he0 : 0 ≤ e0) (hee : e0 ≤ e0')
    (hkA : (k : ℝ) * (A' - 1) ≤ 1) (hkB : (k : ℝ) * (B' - 1) ≤ 1) :
    0 ≤ (onlineLinearIter k A B C D R0 e0).1 ∧
    (onlineLinearIter k A B C D R0 e0).1 ≤ (onlineLinearIterFast k A' B' C' D' R0' e0').1 ∧
    0 ≤ (onlineLinearIter k A B C D R0 e0).2 ∧
    (onlineLinearIter k A B C D R0 e0).2 ≤ (onlineLinearIterFast k A' B' C' D' R0' e0').2 := by
  have hB0 : 0 ≤ B := by linarith
  have hmono := onlineLinearIter_mono k hA hAA hB0 hBB hC hCC hD hDD hR0 hRR he0 hee
  have hfst0 : 0 ≤ (onlineLinearIter k A B C D R0 e0).1 := by
    have hf := onlineLinearIter_fst k A B C D R0 e0
    have hp1 : 1 ≤ A ^ k := one_le_pow₀ hA
    have hp : 1 ≤ A ^ k * R0 := by nlinarith
    linarith
  have hsnd0 : 0 ≤ (onlineLinearIter k A B C D R0 e0).2 :=
    onlineLinearIter_snd_nonneg k (by linarith) hB0 hC hD (by linarith) he0
  have hA'1 : 1 ≤ A' := hA.trans hAA
  have hB'1 : 1 ≤ B' := hA'1.trans hA'B'
  have hgA : A' ^ k ≤ powUpBinomCubic k (A' - 1) := by
    simpa using one_add_pow_le_powUpBinomCubic (u := A' - 1) (by linarith) k hkA
  have hgB : B' ^ k ≤ powUpBinomCubic k (B' - 1) := by
    simpa using one_add_pow_le_powUpBinomCubic (u := B' - 1) (by linarith) k hkB
  have hfst_hi : (onlineLinearIter k A' B' C' D' R0' e0').1 ≤
      (onlineLinearIterFast k A' B' C' D' R0' e0').1 := by
    have hf := onlineLinearIter_fst k A' B' C' D' R0' e0'
    dsimp only [onlineLinearIterFast]
    have hmul := mul_le_mul_of_nonneg_right hgA (show 0 ≤ R0' by linarith only [hR0, hRR])
    linarith only [hf, hmul]
  have hsnd_hi : (onlineLinearIter k A' B' C' D' R0' e0').2 ≤
      (onlineLinearIterFast k A' B' C' D' R0' e0').2 := by
    have hs := onlineLinearIter_snd_le k (R0 := R0') hA'1 hA'B' (hC.trans hCC) (hD.trans hDD)
      (by linarith only [hR0, hRR]) (he0.trans hee)
    dsimp only [onlineLinearIterFast]
    have t1 : B' ^ k * e0' ≤ powUpBinomCubic k (B' - 1) * e0' :=
      mul_le_mul_of_nonneg_right hgB (he0.trans hee)
    have t2 : (k : ℝ) * B' ^ k * (C' * R0' + D') ≤
        (k : ℝ) * powUpBinomCubic k (B' - 1) * (C' * R0' + D') := by
      have hk0 : (0 : ℝ) ≤ k := Nat.cast_nonneg k
      have hcd0 : 0 ≤ C' * R0' + D' := by nlinarith
      exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hgB hk0) hcd0
    linarith only [hs, t1, t2]
  exact ⟨hfst0, hmono.1.trans hfst_hi, hsnd0, hmono.2.trans hsnd_hi⟩

/-! ### Family 3: Single-Step Softmax + PV (`softmaxThenPvErrFormula`) -/

/-- Fast denominator relative error helper for `softmaxThenPvErrFormulaFast`. -/
def softmaxThenPvRhoLFast (n_kv head_dim : ℕ)
    (q_abs k_abs scale scale_rep_err r_q e_q r_k e_k u_qk_mul u32 eta32 ue etae : ℝ) : ℝ :=
  let sc := scoreErrFast head_dim q_abs k_abs scale scale_rep_err r_q e_q r_k e_k u_qk_mul u32 eta32
  let e_arg := 2 * sc.1 + rndBound u32 eta32 (2 * sc.2)
  let rho_p := expRelFactor e_arg ue
  relSumRelFast n_kv u32 rho_p + relSumEtaFast n_kv u32 eta32 etae

/-- Exact closed-form rounding bound for single-step FlashAttention (`softmax_then_pv`),
matching `roundoff.softmax_then_pv` bit-for-bit. -/
def softmaxThenPvErrFormula (n_kv head_dim : ℕ)
    (q_abs k_abs v_abs scale scale_rep_err : ℝ)
    (r_q e_q r_k e_k u_qk_mul r_pc e_pc r_v e_v u_pv_mul : ℝ)
    (u32 eta32 ue etae u_div eta_div u_out eta_out : ℝ) : ℝ :=
  let sc := scoreErr head_dim q_abs k_abs scale scale_rep_err r_q e_q r_k e_k u_qk_mul u32 eta32
  let e_arg := 2 * sc.1 + rndBound u32 eta32 (2 * sc.2)
  let rho_p := expRelFactor e_arg ue
  let rho_l := relSumRel n_kv u32 rho_p + relSumEta n_kv u32 eta32 etae
  let rho_w0 := (1 + rho_p) * (1 + u_div) / (1 - rho_l) - 1
  let e_w0 := (1 + u_div) * (etae / (1 - rho_l)) + eta_div
  let rho_w := (1 + rho_w0) * (1 + r_pc) - 1
  let e_w := (1 + r_pc) * e_w0 + e_pc
  let leaf_rel := mulPairRel rho_w r_v u_pv_mul
  let leaf_add := mulPairAdd rho_w e_w r_v e_v 1 v_abs u_pv_mul eta32
  let e_o := relSumRel n_kv u32 leaf_rel * v_abs + relSumEta n_kv u32 eta32 leaf_add
  e_o + (if u_out = 0 then 0 else rndBound u_out eta_out (v_abs + e_o))

/-- Fast cubic upper bound for `softmaxThenPvErrFormula`. -/
def softmaxThenPvErrFormulaFast (n_kv head_dim : ℕ)
    (q_abs k_abs v_abs scale scale_rep_err : ℝ)
    (r_q e_q r_k e_k u_qk_mul r_pc e_pc r_v e_v u_pv_mul : ℝ)
    (u32 eta32 ue etae u_div eta_div u_out eta_out : ℝ) : ℝ :=
  let sc := scoreErrFast head_dim q_abs k_abs scale scale_rep_err r_q e_q r_k e_k u_qk_mul u32 eta32
  let e_arg := 2 * sc.1 + rndBound u32 eta32 (2 * sc.2)
  let rho_p := expRelFactor e_arg ue
  let rho_l := relSumRelFast n_kv u32 rho_p + relSumEtaFast n_kv u32 eta32 etae
  let rho_w0 := (1 + rho_p) * (1 + u_div) / (1 - rho_l) - 1
  let e_w0 := (1 + u_div) * (etae / (1 - rho_l)) + eta_div
  let rho_w := (1 + rho_w0) * (1 + r_pc) - 1
  let e_w := (1 + r_pc) * e_w0 + e_pc
  let leaf_rel := mulPairRel rho_w r_v u_pv_mul
  let leaf_add := mulPairAdd rho_w e_w r_v e_v 1 v_abs u_pv_mul eta32
  let e_o := relSumRelFast n_kv u32 leaf_rel * v_abs + relSumEtaFast n_kv u32 eta32 leaf_add
  e_o + (if u_out = 0 then 0 else rndBound u_out eta_out (v_abs + e_o))

/-- Soundness of per-weight division `w~ = dm.fdiv p~ l~` in `softmaxThenPvErrFormula`
from `DivModel` (`dm.err`) and `1 ≤ L`. -/
theorem softmax_weight_div_sound (dm : DivModel) {P L p' l' rho_p etae rho_l : ℝ}
    (hL : 1 ≤ L) (hP0 : 0 ≤ P) (hrp : 0 ≤ rho_p) (heta : 0 ≤ etae)
    (hrl0 : 0 ≤ rho_l) (hrl1 : rho_l < 1)
    (hp : |p' - P| ≤ rho_p * P + etae) (hl : |l' - L| ≤ rho_l * L) :
    |dm.fdiv p' l' - P / L| ≤
      ((1 + rho_p) * (1 + dm.u_div) / (1 - rho_l) - 1) * (P / L) +
        ((1 + dm.u_div) * (etae / (1 - rho_l)) + dm.eta) := by
  have hL_pos : 0 < L := by linarith
  have hl'_lo : (1 - rho_l) * L ≤ l' := by have := (abs_le.mp hl).1; linarith
  have hl'_pos : 0 < l' := lt_of_lt_of_le (mul_pos (by linarith) hL_pos) hl'_lo
  have hq : |p' / l' - P / L| ≤ (rho_p + rho_l) / (1 - rho_l) * (P / L) + etae / (1 - rho_l) := by
    rw [div_sub_div _ _ hl'_pos.ne' hL_pos.ne', abs_div, abs_of_pos (mul_pos hl'_pos hL_pos)]
    have hnum : |p' * L - l' * P| ≤ ((rho_p + rho_l) * P + etae * L) * L := by
      have : p' * L - l' * P = (p' - P) * L - (l' - L) * P := by ring
      rw [this]
      calc |(p' - P) * L - (l' - L) * P|
          ≤ |(p' - P) * L| + |(l' - L) * P| := abs_sub _ _
        _ = |p' - P| * L + |l' - L| * P := by
            rw [abs_mul, abs_mul, abs_of_pos hL_pos, abs_of_nonneg hP0]
        _ ≤ (rho_p * P + etae) * L + (rho_l * L) * P := add_le_add
            (mul_le_mul_of_nonneg_right hp hL_pos.le) (mul_le_mul_of_nonneg_right hl hP0)
        _ ≤ ((rho_p + rho_l) * P + etae * L) * L := by
            have : etae * L ≤ etae * (L * L) :=
              mul_le_mul_of_nonneg_left (le_mul_of_one_le_right hL_pos.le hL) heta
            linarith
    have hden : (1 - rho_l) * (L * L) ≤ l' * L := by nlinarith
    have hnum0 : 0 ≤ ((rho_p + rho_l) * P + etae * L) * L := by positivity
    calc |p' * L - l' * P| / (l' * L)
        ≤ (((rho_p + rho_l) * P + etae * L) * L) / ((1 - rho_l) * (L * L)) :=
          div_le_div₀ hnum0 hnum (mul_pos (by linarith) (mul_pos hL_pos hL_pos)) hden
      _ = (rho_p + rho_l) / (1 - rho_l) * (P / L) + etae / (1 - rho_l) := by
          field_simp [hL_pos.ne', (show (1 - rho_l) ≠ 0 by linarith)]
  have hPL0 : 0 ≤ P / L := div_nonneg hP0 hL_pos.le
  have hpl'_abs : |p' / l'| ≤ (1 + (rho_p + rho_l) / (1 - rho_l)) * (P / L) + etae / (1 - rho_l) := by
    have : p' / l' = P / L + (p' / l' - P / L) := by ring
    rw [this]
    calc |P / L + (p' / l' - P / L)| ≤ |P / L| + |p' / l' - P / L| := abs_add_le _ _
      _ = P / L + |p' / l' - P / L| := by rw [abs_of_nonneg hPL0]
      _ ≤ P / L + ((rho_p + rho_l) / (1 - rho_l) * (P / L) + etae / (1 - rho_l)) := add_le_add le_rfl hq
      _ = (1 + (rho_p + rho_l) / (1 - rho_l)) * (P / L) + etae / (1 - rho_l) := by ring
  have htri : |dm.fdiv p' l' - P / L| ≤ |dm.fdiv p' l' - p' / l'| + |p' / l' - P / L| := by
    have : dm.fdiv p' l' - P / L = (dm.fdiv p' l' - p' / l') + (p' / l' - P / L) := by ring
    rw [this]; exact abs_add_le _ _
  have hhw := dm.err p' l' hl'_pos.ne'
  have h1mr_ne : 1 - rho_l ≠ 0 := by linarith
  calc |dm.fdiv p' l' - P / L|
      ≤ (dm.u_div * |p' / l'| + dm.eta) +
          ((rho_p + rho_l) / (1 - rho_l) * (P / L) + etae / (1 - rho_l)) :=
        htri.trans (add_le_add hhw hq)
    _ ≤ (dm.u_div * ((1 + (rho_p + rho_l) / (1 - rho_l)) * (P / L) + etae / (1 - rho_l)) + dm.eta) +
          ((rho_p + rho_l) / (1 - rho_l) * (P / L) + etae / (1 - rho_l)) := by
        gcongr; exact dm.hu
    _ = ((1 + rho_p) * (1 + dm.u_div) / (1 - rho_l) - 1) * (P / L) +
          ((1 + dm.u_div) * (etae / (1 - rho_l)) + dm.eta) := by
        field_simp [h1mr_ne]; ring

theorem softmaxThenPvErrFormula_le_fast (n_kv head_dim : ℕ)
    {q_abs k_abs v_abs scale scale_rep_err r_q e_q r_k e_k u_qk_mul r_pc e_pc r_v e_v u_pv_mul
     u32 eta32 ue etae u_div eta_div u_out eta_out : ℝ}
    (hq : 0 ≤ q_abs) (hk : 0 ≤ k_abs) (hv : 0 ≤ v_abs) (hs : 0 ≤ scale) (hsr : 0 ≤ scale_rep_err)
    (hrq : 0 ≤ r_q) (heq : 0 ≤ e_q) (hrk : 0 ≤ r_k) (hek : 0 ≤ e_k) (huqk : 0 ≤ u_qk_mul)
    (hrpc : 0 ≤ r_pc) (hepc : 0 ≤ e_pc) (hrv : 0 ≤ r_v) (hev : 0 ≤ e_v) (hupv : 0 ≤ u_pv_mul)
    (hu : 0 ≤ u32) (hhdu : ((head_dim - 1 : ℕ) : ℝ) * u32 ≤ 1)
    (hnkvu : ((n_kv - 1 : ℕ) : ℝ) * u32 ≤ 1) (heta : 0 ≤ eta32)
    (hue : 0 ≤ ue) (hetae : 0 ≤ etae) (hudiv : 0 ≤ u_div) (hetadiv : 0 ≤ eta_div) (huo : 0 ≤ u_out)
    (hrho_l : softmaxThenPvRhoLFast n_kv head_dim q_abs k_abs scale scale_rep_err
      r_q e_q r_k e_k u_qk_mul u32 eta32 ue etae < 1) :
    softmaxThenPvErrFormula n_kv head_dim q_abs k_abs v_abs scale scale_rep_err
      r_q e_q r_k e_k u_qk_mul r_pc e_pc r_v e_v u_pv_mul u32 eta32 ue etae u_div eta_div u_out eta_out ≤
    softmaxThenPvErrFormulaFast n_kv head_dim q_abs k_abs v_abs scale scale_rep_err
      r_q e_q r_k e_k u_qk_mul r_pc e_pc r_v e_v u_pv_mul u32 eta32 ue etae u_div eta_div u_out eta_out := by
  dsimp only [softmaxThenPvErrFormula, softmaxThenPvErrFormulaFast]
  dsimp only [softmaxThenPvRhoLFast] at hrho_l
  have hsc := scoreErr_le_fast head_dim hq hk hs hsr hrq heq hrk hek huqk hu hhdu heta
  rcases hsc with ⟨hes0, hsc0, hes_le, hsc_le⟩
  set sc := scoreErr head_dim q_abs k_abs scale scale_rep_err r_q e_q r_k e_k u_qk_mul u32 eta32
  set sc_f := scoreErrFast head_dim q_abs k_abs scale scale_rep_err r_q e_q r_k e_k u_qk_mul u32 eta32
  set e_arg := 2 * sc.1 + rndBound u32 eta32 (2 * sc.2)
  set e_arg_f := 2 * sc_f.1 + rndBound u32 eta32 (2 * sc_f.2)
  have hrnd_sc0 : 0 ≤ rndBound u32 eta32 (2 * sc.2) := rndBound_nonneg hu heta (by linarith only [hsc0])
  have hearg0 : 0 ≤ e_arg := by linarith only [hes0, hrnd_sc0]
  have hearg_le : e_arg ≤ e_arg_f :=
    add_le_add (by linarith only [hes_le]) (rndBound_mono hu (by linarith only [hsc_le]))
  set rho_p := expRelFactor e_arg ue
  set rho_p_f := expRelFactor e_arg_f ue
  have hrp0 : 0 ≤ rho_p := expRelFactor_nonneg hearg0 hue
  have hrp_le : rho_p ≤ rho_p_f := expRelFactor_mono hearg0 hue hearg_le
  set rho_l := relSumRel n_kv u32 rho_p + relSumEta n_kv u32 eta32 etae
  set rho_l_f := relSumRelFast n_kv u32 rho_p_f + relSumEtaFast n_kv u32 eta32 etae
  have hrl0 : 0 ≤ rho_l :=
    add_nonneg (relSumRel_nonneg n_kv hu hrp0) (relSumEta_nonneg n_kv hu heta hetae)
  have hrl_le : rho_l ≤ rho_l_f :=
    add_le_add (relSumRel_le_fast n_kv hu hnkvu hrp0 hrp_le)
      (relSumEta_le_fast n_kv hu hnkvu heta hetae le_rfl)
  set rho_w0 := (1 + rho_p) * (1 + u_div) / (1 - rho_l) - 1
  set rho_w0_f := (1 + rho_p_f) * (1 + u_div) / (1 - rho_l_f) - 1
  have hrw0_nn : 0 ≤ rho_w0 := by
    have hnum1 : 1 - rho_l ≤ (1 + rho_p) * (1 + u_div) := by nlinarith only [hrp0, hudiv, hrl0]
    have hdiv1 : 1 ≤ (1 + rho_p) * (1 + u_div) / (1 - rho_l) :=
      (one_le_div (by linarith only [hrl_le, hrho_l])).mpr hnum1
    exact sub_nonneg.mpr hdiv1
  have hrw0_le : rho_w0 ≤ rho_w0_f := by
    have hnum_le : (1 + rho_p) * (1 + u_div) ≤ (1 + rho_p_f) * (1 + u_div) :=
      mul_le_mul_of_nonneg_right (by linarith only [hrp_le]) (by linarith only [hudiv])
    have hdiv : (1 + rho_p) * (1 + u_div) / (1 - rho_l) ≤
        (1 + rho_p_f) * (1 + u_div) / (1 - rho_l_f) :=
      div_le_div₀
        (mul_nonneg (by linarith only [hrp0, hrp_le]) (by linarith only [hudiv]))
        hnum_le (by linarith only [hrho_l]) (by linarith only [hrl_le])
    exact sub_le_sub_right hdiv 1
  set e_w0 := (1 + u_div) * (etae / (1 - rho_l)) + eta_div
  set e_w0_f := (1 + u_div) * (etae / (1 - rho_l_f)) + eta_div
  have hew0_nn : 0 ≤ e_w0 := by
    have hq : 0 ≤ etae / (1 - rho_l) := div_nonneg hetae (by linarith only [hrl_le, hrho_l])
    exact add_nonneg (mul_nonneg (by linarith only [hudiv]) hq) hetadiv
  have hew0_le : e_w0 ≤ e_w0_f := by
    have hdiv : etae / (1 - rho_l) ≤ etae / (1 - rho_l_f) :=
      div_le_div₀ hetae le_rfl (by linarith only [hrho_l]) (by linarith only [hrl_le])
    exact add_le_add (mul_le_mul_of_nonneg_left hdiv (by linarith only [hudiv])) le_rfl
  set rho_w := (1 + rho_w0) * (1 + r_pc) - 1
  set rho_w_f := (1 + rho_w0_f) * (1 + r_pc) - 1
  have hrw_nn : 0 ≤ rho_w := by nlinarith only [hrw0_nn, hrpc]
  have hrw_le : rho_w ≤ rho_w_f := by nlinarith only [hrw0_le, hrpc]
  set e_w := (1 + r_pc) * e_w0 + e_pc
  set e_w_f := (1 + r_pc) * e_w0_f + e_pc
  have hew_nn : 0 ≤ e_w := add_nonneg (mul_nonneg (by linarith only [hrpc]) hew0_nn) hepc
  have hew_le : e_w ≤ e_w_f := add_le_add (mul_le_mul_of_nonneg_left hew0_le (by linarith only [hrpc])) le_rfl
  set leaf_rel := mulPairRel rho_w r_v u_pv_mul
  set leaf_rel_f := mulPairRel rho_w_f r_v u_pv_mul
  have hlr0 : 0 ≤ leaf_rel := mulPairRel_nonneg hrw_nn hrv hupv
  have hlr_le : leaf_rel ≤ leaf_rel_f := mulPairRel_mono hrw_nn hrv hupv hrw_le le_rfl
  set leaf_add := mulPairAdd rho_w e_w r_v e_v 1 v_abs u_pv_mul eta32
  set leaf_add_f := mulPairAdd rho_w_f e_w_f r_v e_v 1 v_abs u_pv_mul eta32
  have hla0 : 0 ≤ leaf_add :=
    mulPairAdd_nonneg hrw_nn hew_nn hrv hev zero_le_one hv hupv heta
  have hla_le : leaf_add ≤ leaf_add_f :=
    mulPairAdd_mono hrw_nn hew_nn hrv hev zero_le_one hv hupv hrw_le hew_le le_rfl le_rfl
  set e_o := relSumRel n_kv u32 leaf_rel * v_abs + relSumEta n_kv u32 eta32 leaf_add
  set e_o_f := relSumRelFast n_kv u32 leaf_rel_f * v_abs + relSumEtaFast n_kv u32 eta32 leaf_add_f
  have heo_le : e_o ≤ e_o_f :=
    add_le_add (mul_le_mul_of_nonneg_right (relSumRel_le_fast n_kv hu hnkvu hlr0 hlr_le) hv)
      (relSumEta_le_fast n_kv hu hnkvu heta hla0 hla_le)
  have hcr := condRndBound_mono (u_out := u_out) (eta_out := eta_out) huo
    (add_le_add (le_rfl : v_abs ≤ v_abs) heo_le)
  unfold condRndBound at hcr
  exact add_le_add heo_le hcr

/-! ### Family 4: Multi-Block Normalized Online Softmax (`onlineNormalizedErrFormula`) -/

def onlineNormAFast (head_dim : ℕ)
    (q_abs k_abs scale scale_rep_err r_q e_q r_k e_k u_qk_mul u32 eta32 ue u_div : ℝ) : ℝ :=
  let sc := scoreErrFast head_dim q_abs k_abs scale scale_rep_err r_q e_q r_k e_k u_qk_mul u32 eta32
  let rho_ab := expRelFactor (rndBound u32 eta32 (2 * sc.2)) ue
  (1 + rho_ab) * ((1 + u32) ^ 3 * (1 + u_div))

def onlineNormBFast (head_dim : ℕ)
    (q_abs k_abs scale scale_rep_err r_q e_q r_k e_k u_qk_mul u32 eta32 ue etae u_div : ℝ) : ℝ :=
  let sc := scoreErrFast head_dim q_abs k_abs scale scale_rep_err r_q e_q r_k e_k u_qk_mul u32 eta32
  let rho_ab := expRelFactor (rndBound u32 eta32 (2 * sc.2)) ue
  (1 + rho_ab + etae) * ((1 + u32) ^ 3 * (1 + u_div))

def onlineNormRhoLFast (head_dim n_blocks block : ℕ)
    (q_abs k_abs scale scale_rep_err r_q e_q r_k e_k u_qk_mul u32 eta32 ue etae u_div eta_div : ℝ) : ℝ :=
  let sc := scoreErrFast head_dim q_abs k_abs scale scale_rep_err r_q e_q r_k e_k u_qk_mul u32 eta32
  let rho_p := expRelFactor (2 * sc.1 + rndBound u32 eta32 (2 * sc.2)) ue
  let rho_ab := expRelFactor (rndBound u32 eta32 (2 * sc.2)) ue
  let r_l0 := mulPairRel rho_p rho_ab u32
  let e_l0 := mulPairAdd rho_p etae rho_ab etae 1 1 u32 eta32
  let c3 := (1 + u32) ^ 3 * (1 + u_div)
  let A := (1 + rho_ab) * c3
  let B := (1 + rho_ab + etae) * c3
  let D := (1 + u32) ^ 2 * (1 + u_div) * eta32 + (1 + u32) * (1 + u_div) * eta32 + (1 + u_div) * eta32 + eta_div
  let rl_el := onlineLinearIterFast (n_blocks - 1) A B (c3 * 1 * etae) D (1 + r_l0) e_l0
  let g_b := powUpBinomCubic n_blocks u32
  let rho_L_rel := (1 + relSumRelFast block u32 rl_el.1) * g_b - 1
  let e_L_add := g_b * ((n_blocks : ℝ) * relSumEtaFast block u32 eta32 rl_el.2 + ((n_blocks - 1 : ℕ) : ℝ) * eta32)
  rho_L_rel + e_L_add

/-- Exact closed-form rounding bound for multi-block normalized online softmax
(`flash_attn[causal,multi-block]`, `ragged_mqa`), matching `roundoff.online_normalized` bit-for-bit. -/
def onlineNormalizedErrFormula (head_dim n_blocks block : ℕ)
    (q_abs k_abs v_abs scale scale_rep_err : ℝ)
    (r_q e_q r_k e_k u_qk_mul r_pc e_pc r_v e_v u_pv_mul : ℝ)
    (u32 eta32 ue etae u_div eta_div u_out eta_out : ℝ) : ℝ :=
  let sc := scoreErr head_dim q_abs k_abs scale scale_rep_err r_q e_q r_k e_k u_qk_mul u32 eta32
  let rho_p := expRelFactor (2 * sc.1 + rndBound u32 eta32 (2 * sc.2)) ue
  let rho_ab := expRelFactor (rndBound u32 eta32 (2 * sc.2)) ue
  let r_l0 := mulPairRel rho_p rho_ab u32
  let e_l0 := mulPairAdd rho_p etae rho_ab etae 1 1 u32 eta32
  let c3 := (1 + u32) ^ 3 * (1 + u_div)
  let A := (1 + rho_ab) * c3
  let B := (1 + rho_ab + etae) * c3
  let D := (1 + u32) ^ 2 * (1 + u_div) * eta32 + (1 + u32) * (1 + u_div) * eta32 + (1 + u_div) * eta32 + eta_div
  let rl_el := onlineLinearIter (n_blocks - 1) A B (c3 * 1 * etae) D (1 + r_l0) e_l0
  let g_b := (1 + u32) ^ n_blocks
  let rho_L_rel := (1 + relSumRel block u32 rl_el.1) * g_b - 1
  let e_L_add := g_b * ((n_blocks : ℝ) * relSumEta block u32 eta32 rl_el.2 + ((n_blocks - 1 : ℕ) : ℝ) * eta32)
  let rho_L := rho_L_rel + e_L_add
  let r_p_pv := (1 + rho_p) * (1 + r_pc) - 1
  let e_p_pv := (1 + r_pc) * etae + e_pc
  let r_u0 := mulPairRel r_p_pv r_v u_pv_mul
  let e_u_raw := mulPairAdd r_p_pv e_p_pv r_v e_v 1 v_abs u_pv_mul eta32
  let r_u1 := mulPairRel r_u0 rho_ab u32
  let e_u1 := mulPairAdd r_u0 e_u_raw rho_ab etae v_abs 1 u32 eta32
  let ru_eu := onlineLinearIter (n_blocks - 1) A B (c3 * v_abs * etae) D (1 + r_u1) e_u1
  let rho_U_rel := (1 + relSumRel block u32 ru_eu.1) * g_b - 1
  let e_U_add := g_b * ((n_blocks : ℝ) * relSumEta block u32 eta32 ru_eu.2 + ((n_blocks - 1 : ℕ) : ℝ) * eta32)
  let q_err := (rho_U_rel * v_abs + e_U_add + v_abs * rho_L) / (1 - rho_L)
  let e_o := (1 + u_div) * q_err + u_div * v_abs + eta_div
  e_o + (if u_out = 0 then 0 else rndBound u_out eta_out (v_abs + e_o))

/-- Fast cubic upper bound for `onlineNormalizedErrFormula`. -/
def onlineNormalizedErrFormulaFast (head_dim n_blocks block : ℕ)
    (q_abs k_abs v_abs scale scale_rep_err : ℝ)
    (r_q e_q r_k e_k u_qk_mul r_pc e_pc r_v e_v u_pv_mul : ℝ)
    (u32 eta32 ue etae u_div eta_div u_out eta_out : ℝ) : ℝ :=
  let sc := scoreErrFast head_dim q_abs k_abs scale scale_rep_err r_q e_q r_k e_k u_qk_mul u32 eta32
  let rho_p := expRelFactor (2 * sc.1 + rndBound u32 eta32 (2 * sc.2)) ue
  let rho_ab := expRelFactor (rndBound u32 eta32 (2 * sc.2)) ue
  let r_l0 := mulPairRel rho_p rho_ab u32
  let e_l0 := mulPairAdd rho_p etae rho_ab etae 1 1 u32 eta32
  let c3 := (1 + u32) ^ 3 * (1 + u_div)
  let A := (1 + rho_ab) * c3
  let B := (1 + rho_ab + etae) * c3
  let D := (1 + u32) ^ 2 * (1 + u_div) * eta32 + (1 + u32) * (1 + u_div) * eta32 + (1 + u_div) * eta32 + eta_div
  let rl_el := onlineLinearIterFast (n_blocks - 1) A B (c3 * 1 * etae) D (1 + r_l0) e_l0
  let g_b := powUpBinomCubic n_blocks u32
  let rho_L_rel := (1 + relSumRelFast block u32 rl_el.1) * g_b - 1
  let e_L_add := g_b * ((n_blocks : ℝ) * relSumEtaFast block u32 eta32 rl_el.2 + ((n_blocks - 1 : ℕ) : ℝ) * eta32)
  let rho_L := rho_L_rel + e_L_add
  let r_p_pv := (1 + rho_p) * (1 + r_pc) - 1
  let e_p_pv := (1 + r_pc) * etae + e_pc
  let r_u0 := mulPairRel r_p_pv r_v u_pv_mul
  let e_u_raw := mulPairAdd r_p_pv e_p_pv r_v e_v 1 v_abs u_pv_mul eta32
  let r_u1 := mulPairRel r_u0 rho_ab u32
  let e_u1 := mulPairAdd r_u0 e_u_raw rho_ab etae v_abs 1 u32 eta32
  let ru_eu := onlineLinearIterFast (n_blocks - 1) A B (c3 * v_abs * etae) D (1 + r_u1) e_u1
  let rho_U_rel := (1 + relSumRelFast block u32 ru_eu.1) * g_b - 1
  let e_U_add := g_b * ((n_blocks : ℝ) * relSumEtaFast block u32 eta32 ru_eu.2 + ((n_blocks - 1 : ℕ) : ℝ) * eta32)
  let q_err := (rho_U_rel * v_abs + e_U_add + v_abs * rho_L) / (1 - rho_L)
  let e_o := (1 + u_div) * q_err + u_div * v_abs + eta_div
  e_o + (if u_out = 0 then 0 else rndBound u_out eta_out (v_abs + e_o))

/-- Algebraic identity showing 1 step of `onlineLinearIter` in `onlineNormalizedErrFormula`
equals `mulPair` rescaling by `alpha` (`ExpModel`) followed by `*l`, `+add` (`RoundModel`)
and `/l'` (`DivModel`), matching `roundoff.online_normalized:478-486` identically. -/
theorem onlineNorm_step_eq (r e rho_ab etae M u32 eta32 u_div eta_div : ℝ) :
    let r1 := mulPairRel r rho_ab u32
    let e1 := mulPairAdd r e rho_ab etae M 1 u32 eta32
    let r2 := (1 + r1) * (1 + u32) ^ 2 * (1 + u_div) - 1
    let e2 := (1 + u32) ^ 2 * (1 + u_div) * e1 + (1 + u32) * (1 + u_div) * eta32 +
      (1 + u_div) * eta32 + eta_div
    let c3 := (1 + u32) ^ 3 * (1 + u_div)
    let A := (1 + rho_ab) * c3
    let B := (1 + rho_ab + etae) * c3
    let D := (1 + u32) ^ 2 * (1 + u_div) * eta32 + (1 + u32) * (1 + u_div) * eta32 +
      (1 + u_div) * eta32 + eta_div
    (r2, e2) = onlineLinearIter 1 A B (c3 * M * etae) D (1 + r) e := by
  simp only [onlineLinearIter, mulPairRel, mulPairAdd]
  ext <;> ring

theorem onlineNormalizedErrFormula_le_fast (head_dim n_blocks block : ℕ)
    {q_abs k_abs v_abs scale scale_rep_err r_q e_q r_k e_k u_qk_mul r_pc e_pc r_v e_v u_pv_mul
     u32 eta32 ue etae u_div eta_div u_out eta_out : ℝ}
    (hq : 0 ≤ q_abs) (hk : 0 ≤ k_abs) (hv : 0 ≤ v_abs) (hs : 0 ≤ scale) (hsr : 0 ≤ scale_rep_err)
    (hrq : 0 ≤ r_q) (heq : 0 ≤ e_q) (hrk : 0 ≤ r_k) (hek : 0 ≤ e_k) (huqk : 0 ≤ u_qk_mul)
    (hrpc : 0 ≤ r_pc) (hepc : 0 ≤ e_pc) (hrv : 0 ≤ r_v) (hev : 0 ≤ e_v) (hupv : 0 ≤ u_pv_mul)
    (hu : 0 ≤ u32) (hhdu : ((head_dim - 1 : ℕ) : ℝ) * u32 ≤ 1)
    (hblku : ((block - 1 : ℕ) : ℝ) * u32 ≤ 1) (hnbu : (n_blocks : ℝ) * u32 ≤ 1)
    (heta : 0 ≤ eta32) (hue : 0 ≤ ue) (hetae : 0 ≤ etae)
    (hudiv : 0 ≤ u_div) (hetadiv : 0 ≤ eta_div) (huo : 0 ≤ u_out)
    (hkA : ((n_blocks - 1 : ℕ) : ℝ) * (onlineNormAFast head_dim q_abs k_abs scale scale_rep_err
      r_q e_q r_k e_k u_qk_mul u32 eta32 ue u_div - 1) ≤ 1)
    (hkB : ((n_blocks - 1 : ℕ) : ℝ) * (onlineNormBFast head_dim q_abs k_abs scale scale_rep_err
      r_q e_q r_k e_k u_qk_mul u32 eta32 ue etae u_div - 1) ≤ 1)
    (hrho_L : onlineNormRhoLFast head_dim n_blocks block q_abs k_abs scale scale_rep_err
      r_q e_q r_k e_k u_qk_mul u32 eta32 ue etae u_div eta_div < 1) :
    onlineNormalizedErrFormula head_dim n_blocks block q_abs k_abs v_abs scale scale_rep_err
      r_q e_q r_k e_k u_qk_mul r_pc e_pc r_v e_v u_pv_mul u32 eta32 ue etae u_div eta_div u_out eta_out ≤
    onlineNormalizedErrFormulaFast head_dim n_blocks block q_abs k_abs v_abs scale scale_rep_err
      r_q e_q r_k e_k u_qk_mul r_pc e_pc r_v e_v u_pv_mul u32 eta32 ue etae u_div eta_div u_out eta_out := by
  dsimp only [onlineNormalizedErrFormula, onlineNormalizedErrFormulaFast]
  dsimp only [onlineNormAFast] at hkA
  dsimp only [onlineNormBFast] at hkB
  dsimp only [onlineNormRhoLFast] at hrho_L
  rcases scoreErr_le_fast head_dim hq hk hs hsr hrq heq hrk hek huqk hu hhdu heta with
    ⟨hes0, hsc0, hes_le, hsc_le⟩
  set sc := scoreErr head_dim q_abs k_abs scale scale_rep_err r_q e_q r_k e_k u_qk_mul u32 eta32
  set sc_f := scoreErrFast head_dim q_abs k_abs scale scale_rep_err r_q e_q r_k e_k u_qk_mul u32 eta32
  have hrnd_sc0 : 0 ≤ rndBound u32 eta32 (2 * sc.2) := rndBound_nonneg hu heta (by linarith only [hsc0])
  have hrnd_sc_le : rndBound u32 eta32 (2 * sc.2) ≤ rndBound u32 eta32 (2 * sc_f.2) :=
    rndBound_mono hu (by linarith only [hsc_le])
  set rho_p := expRelFactor (2 * sc.1 + rndBound u32 eta32 (2 * sc.2)) ue
  set rho_p_f := expRelFactor (2 * sc_f.1 + rndBound u32 eta32 (2 * sc_f.2)) ue
  have hrp0 : 0 ≤ rho_p := expRelFactor_nonneg (by linarith only [hes0, hrnd_sc0]) hue
  have hrp_le : rho_p ≤ rho_p_f :=
    expRelFactor_mono (by linarith only [hes0, hrnd_sc0]) hue (by linarith only [hes_le, hrnd_sc_le])
  set rho_ab := expRelFactor (rndBound u32 eta32 (2 * sc.2)) ue
  set rho_ab_f := expRelFactor (rndBound u32 eta32 (2 * sc_f.2)) ue
  have hrab0 : 0 ≤ rho_ab := expRelFactor_nonneg hrnd_sc0 hue
  have hrab_le : rho_ab ≤ rho_ab_f := expRelFactor_mono hrnd_sc0 hue hrnd_sc_le
  set r_l0 := mulPairRel rho_p rho_ab u32
  set r_l0_f := mulPairRel rho_p_f rho_ab_f u32
  have hrl0_0 : 0 ≤ r_l0 := mulPairRel_nonneg hrp0 hrab0 hu
  have hrl0_le : r_l0 ≤ r_l0_f := mulPairRel_mono hrp0 hrab0 hu hrp_le hrab_le
  set e_l0 := mulPairAdd rho_p etae rho_ab etae 1 1 u32 eta32
  set e_l0_f := mulPairAdd rho_p_f etae rho_ab_f etae 1 1 u32 eta32
  have hel0_0 : 0 ≤ e_l0 :=
    mulPairAdd_nonneg hrp0 hetae hrab0 hetae zero_le_one zero_le_one hu heta
  have hel0_le : e_l0 ≤ e_l0_f :=
    mulPairAdd_mono hrp0 hetae hrab0 hetae zero_le_one zero_le_one hu hrp_le le_rfl hrab_le le_rfl
  set c3 := (1 + u32) ^ 3 * (1 + u_div)
  have hc3_1 : 1 ≤ c3 := by
    have hp3 : 1 ≤ (1 + u32) ^ 3 := one_le_pow₀ (by linarith only [hu])
    nlinarith only [hp3, hudiv]
  have hc3_0 : 0 ≤ c3 := by linarith only [hc3_1]
  set A := (1 + rho_ab) * c3
  set A_f := (1 + rho_ab_f) * c3
  set B := (1 + rho_ab + etae) * c3
  set B_f := (1 + rho_ab_f + etae) * c3
  have hA1 : 1 ≤ A := by nlinarith only [hrab0, hc3_1]
  have hAB : A ≤ B := mul_le_mul_of_nonneg_right (by linarith only [hetae]) hc3_0
  have hAA : A ≤ A_f := mul_le_mul_of_nonneg_right (by linarith only [hrab_le]) hc3_0
  have hA'B' : A_f ≤ B_f := mul_le_mul_of_nonneg_right (by linarith only [hetae]) hc3_0
  have hBB : B ≤ B_f := mul_le_mul_of_nonneg_right (by linarith only [hrab_le]) hc3_0
  set D := (1 + u32) ^ 2 * (1 + u_div) * eta32 + (1 + u32) * (1 + u_div) * eta32 + (1 + u_div) * eta32 + eta_div
  have hD0 : 0 ≤ D := by
    have h1u : 0 ≤ 1 + u32 := by linarith only [hu]
    have h1d : 0 ≤ 1 + u_div := by linarith only [hudiv]
    positivity
  have hiter_l := onlineLinearIter_le_fast (n_blocks - 1)
    (R0 := 1 + r_l0) (R0' := 1 + r_l0_f)
    hA1 hAB hAA hA'B' hBB (mul_nonneg (mul_nonneg hc3_0 zero_le_one) hetae) le_rfl hD0 le_rfl
    (by linarith only [hrl0_0]) (by linarith only [hrl0_le]) hel0_0 hel0_le hkA hkB
  rcases hiter_l with ⟨hrl_nn, hrl_le, hel_nn, hel_le⟩
  set rl_el := onlineLinearIter (n_blocks - 1) A B (c3 * 1 * etae) D (1 + r_l0) e_l0
  set rl_el_f := onlineLinearIterFast (n_blocks - 1) A_f B_f (c3 * 1 * etae) D (1 + r_l0_f) e_l0_f
  set g_b := (1 + u32) ^ n_blocks
  set g_b_f := powUpBinomCubic n_blocks u32
  have hgb1 : 1 ≤ g_b := one_le_pow₀ (by linarith only [hu])
  have hgb_le : g_b ≤ g_b_f := one_add_pow_le_powUpBinomCubic hu n_blocks hnbu
  have hgb_f0 : 0 ≤ g_b_f := by linarith only [hgb1, hgb_le]
  have hrel_l0 : 0 ≤ relSumRel block u32 rl_el.1 := relSumRel_nonneg block hu hrl_nn
  have hrel_l_le : relSumRel block u32 rl_el.1 ≤ relSumRelFast block u32 rl_el_f.1 :=
    relSumRel_le_fast block hu hblku hrl_nn hrl_le
  have heta_l0 : 0 ≤ relSumEta block u32 eta32 rl_el.2 := relSumEta_nonneg block hu heta hel_nn
  have heta_l_le : relSumEta block u32 eta32 rl_el.2 ≤ relSumEtaFast block u32 eta32 rl_el_f.2 :=
    relSumEta_le_fast block hu hblku heta hel_nn hel_le
  set rho_L_rel := (1 + relSumRel block u32 rl_el.1) * g_b - 1
  set rho_L_rel_f := (1 + relSumRelFast block u32 rl_el_f.1) * g_b_f - 1
  have hrLr0 : 0 ≤ rho_L_rel := by nlinarith only [hrel_l0, hgb1]
  have hrLr_le : rho_L_rel ≤ rho_L_rel_f :=
    sub_le_sub_right (mul_le_mul (by linarith only [hrel_l_le]) hgb_le
      (by linarith only [hgb1]) (by linarith only [hrel_l0, hrel_l_le])) 1
  set e_L_add := g_b * ((n_blocks : ℝ) * relSumEta block u32 eta32 rl_el.2 + ((n_blocks - 1 : ℕ) : ℝ) * eta32)
  set e_L_add_f := g_b_f * ((n_blocks : ℝ) * relSumEtaFast block u32 eta32 rl_el_f.2 + ((n_blocks - 1 : ℕ) : ℝ) * eta32)
  have heLa0 : 0 ≤ e_L_add :=
    mul_nonneg (by linarith only [hgb1])
      (add_nonneg (mul_nonneg (Nat.cast_nonneg n_blocks) heta_l0)
        (mul_nonneg (Nat.cast_nonneg _) heta))
  have heLa_le : e_L_add ≤ e_L_add_f := by
    have hin := add_le_add (mul_le_mul_of_nonneg_left heta_l_le (Nat.cast_nonneg n_blocks))
      (le_rfl : ((n_blocks - 1 : ℕ) : ℝ) * eta32 ≤ _)
    exact mul_le_mul hgb_le hin
      (add_nonneg (mul_nonneg (Nat.cast_nonneg n_blocks) heta_l0) (mul_nonneg (Nat.cast_nonneg _) heta))
      hgb_f0
  set rho_L := rho_L_rel + e_L_add
  set rho_L_f := rho_L_rel_f + e_L_add_f
  have hrL0 : 0 ≤ rho_L := add_nonneg hrLr0 heLa0
  have hrL_le : rho_L ≤ rho_L_f := add_le_add hrLr_le heLa_le
  set r_p_pv := (1 + rho_p) * (1 + r_pc) - 1
  set r_p_pv_f := (1 + rho_p_f) * (1 + r_pc) - 1
  have hrppv0 : 0 ≤ r_p_pv := by nlinarith only [hrp0, hrpc]
  have hrppv_le : r_p_pv ≤ r_p_pv_f := by nlinarith only [hrp_le, hrpc]
  set e_p_pv := (1 + r_pc) * etae + e_pc
  have heppv0 : 0 ≤ e_p_pv := add_nonneg (mul_nonneg (by linarith only [hrpc]) hetae) hepc
  set r_u0 := mulPairRel r_p_pv r_v u_pv_mul
  set r_u0_f := mulPairRel r_p_pv_f r_v u_pv_mul
  have hru0_0 : 0 ≤ r_u0 := mulPairRel_nonneg hrppv0 hrv hupv
  have hru0_le : r_u0 ≤ r_u0_f := mulPairRel_mono hrppv0 hrv hupv hrppv_le le_rfl
  set e_u_raw := mulPairAdd r_p_pv e_p_pv r_v e_v 1 v_abs u_pv_mul eta32
  set e_u_raw_f := mulPairAdd r_p_pv_f e_p_pv r_v e_v 1 v_abs u_pv_mul eta32
  have heur0 : 0 ≤ e_u_raw :=
    mulPairAdd_nonneg hrppv0 heppv0 hrv hev zero_le_one hv hupv heta
  have heur_le : e_u_raw ≤ e_u_raw_f :=
    mulPairAdd_mono hrppv0 heppv0 hrv hev zero_le_one hv hupv hrppv_le le_rfl le_rfl le_rfl
  set r_u1 := mulPairRel r_u0 rho_ab u32
  set r_u1_f := mulPairRel r_u0_f rho_ab_f u32
  have hru1_0 : 0 ≤ r_u1 := mulPairRel_nonneg hru0_0 hrab0 hu
  have hru1_le : r_u1 ≤ r_u1_f := mulPairRel_mono hru0_0 hrab0 hu hru0_le hrab_le
  set e_u1 := mulPairAdd r_u0 e_u_raw rho_ab etae v_abs 1 u32 eta32
  set e_u1_f := mulPairAdd r_u0_f e_u_raw_f rho_ab_f etae v_abs 1 u32 eta32
  have heu1_0 : 0 ≤ e_u1 :=
    mulPairAdd_nonneg hru0_0 heur0 hrab0 hetae hv zero_le_one hu heta
  have heu1_le : e_u1 ≤ e_u1_f :=
    mulPairAdd_mono hru0_0 heur0 hrab0 hetae hv zero_le_one hu hru0_le heur_le hrab_le le_rfl
  have hiter_u := onlineLinearIter_le_fast (n_blocks - 1)
    (R0 := 1 + r_u1) (R0' := 1 + r_u1_f)
    hA1 hAB hAA hA'B' hBB (mul_nonneg (mul_nonneg hc3_0 hv) hetae) le_rfl hD0 le_rfl
    (by linarith only [hru1_0]) (by linarith only [hru1_le]) heu1_0 heu1_le hkA hkB
  rcases hiter_u with ⟨hru_nn, hru_le, heu_nn, heu_le⟩
  set ru_eu := onlineLinearIter (n_blocks - 1) A B (c3 * v_abs * etae) D (1 + r_u1) e_u1
  set ru_eu_f := onlineLinearIterFast (n_blocks - 1) A_f B_f (c3 * v_abs * etae) D (1 + r_u1_f) e_u1_f
  have hrel_u0 : 0 ≤ relSumRel block u32 ru_eu.1 := relSumRel_nonneg block hu hru_nn
  have hrel_u_le : relSumRel block u32 ru_eu.1 ≤ relSumRelFast block u32 ru_eu_f.1 :=
    relSumRel_le_fast block hu hblku hru_nn hru_le
  have heta_u0 : 0 ≤ relSumEta block u32 eta32 ru_eu.2 := relSumEta_nonneg block hu heta heu_nn
  have heta_u_le : relSumEta block u32 eta32 ru_eu.2 ≤ relSumEtaFast block u32 eta32 ru_eu_f.2 :=
    relSumEta_le_fast block hu hblku heta heu_nn heu_le
  set rho_U_rel := (1 + relSumRel block u32 ru_eu.1) * g_b - 1
  set rho_U_rel_f := (1 + relSumRelFast block u32 ru_eu_f.1) * g_b_f - 1
  have hrUr0 : 0 ≤ rho_U_rel := by nlinarith only [hrel_u0, hgb1]
  have hrUr_le : rho_U_rel ≤ rho_U_rel_f :=
    sub_le_sub_right (mul_le_mul (by linarith only [hrel_u_le]) hgb_le
      (by linarith only [hgb1]) (by linarith only [hrel_u0, hrel_u_le])) 1
  set e_U_add := g_b * ((n_blocks : ℝ) * relSumEta block u32 eta32 ru_eu.2 + ((n_blocks - 1 : ℕ) : ℝ) * eta32)
  set e_U_add_f := g_b_f * ((n_blocks : ℝ) * relSumEtaFast block u32 eta32 ru_eu_f.2 + ((n_blocks - 1 : ℕ) : ℝ) * eta32)
  have heUa0 : 0 ≤ e_U_add :=
    mul_nonneg (by linarith only [hgb1])
      (add_nonneg (mul_nonneg (Nat.cast_nonneg n_blocks) heta_u0)
        (mul_nonneg (Nat.cast_nonneg _) heta))
  have heUa_le : e_U_add ≤ e_U_add_f := by
    have hin := add_le_add (mul_le_mul_of_nonneg_left heta_u_le (Nat.cast_nonneg n_blocks))
      (le_rfl : ((n_blocks - 1 : ℕ) : ℝ) * eta32 ≤ _)
    exact mul_le_mul hgb_le hin
      (add_nonneg (mul_nonneg (Nat.cast_nonneg n_blocks) heta_u0) (mul_nonneg (Nat.cast_nonneg _) heta))
      hgb_f0
  set q_err := (rho_U_rel * v_abs + e_U_add + v_abs * rho_L) / (1 - rho_L)
  set q_err_f := (rho_U_rel_f * v_abs + e_U_add_f + v_abs * rho_L_f) / (1 - rho_L_f)
  have hq_le : q_err ≤ q_err_f := by
    have hnum0 : 0 ≤ rho_U_rel_f * v_abs + e_U_add_f + v_abs * rho_L_f :=
      add_nonneg (add_nonneg (mul_nonneg (hrUr0.trans hrUr_le) hv) (heUa0.trans heUa_le))
        (mul_nonneg hv (hrL0.trans hrL_le))
    have hnum_le : rho_U_rel * v_abs + e_U_add + v_abs * rho_L ≤
        rho_U_rel_f * v_abs + e_U_add_f + v_abs * rho_L_f :=
      add_le_add (add_le_add (mul_le_mul_of_nonneg_right hrUr_le hv) heUa_le)
        (mul_le_mul_of_nonneg_left hrL_le hv)
    exact div_le_div₀ hnum0 hnum_le (by linarith only [hrho_L]) (by linarith only [hrL_le])
  set e_o := (1 + u_div) * q_err + u_div * v_abs + eta_div
  set e_o_f := (1 + u_div) * q_err_f + u_div * v_abs + eta_div
  have heo_le : e_o ≤ e_o_f :=
    add_le_add (add_le_add (mul_le_mul_of_nonneg_left hq_le (by linarith only [hudiv])) le_rfl) le_rfl
  have hcr := condRndBound_mono (u_out := u_out) (eta_out := eta_out) huo
    (add_le_add (le_rfl : v_abs ≤ v_abs) heo_le)
  unfold condRndBound at hcr
  exact add_le_add heo_le hcr

/-! ### Family 5: Base-2 `exp2` Online Softmax (`onlineExp2NormalizedErrFormula`) -/

def onlineExp2AFast (head_dim : ℕ)
    (q_abs k_abs c_up c_rep_err c_comp_abs r_q e_q r_k e_k u_qk_mul u32 eta32 ue2 : ℝ) : ℝ :=
  let sc := score2ErrFast head_dim q_abs k_abs c_up c_rep_err c_comp_abs r_q e_q r_k e_k u_qk_mul u32 eta32
  let rho_ab := exp2RelFactor (rndBound u32 eta32 (2 * sc.2)) ue2
  (1 + rho_ab) * (1 + u32)

def onlineExp2BFast (head_dim : ℕ)
    (q_abs k_abs c_up c_rep_err c_comp_abs r_q e_q r_k e_k u_qk_mul u32 eta32 ue2 etae2 : ℝ) : ℝ :=
  let sc := score2ErrFast head_dim q_abs k_abs c_up c_rep_err c_comp_abs r_q e_q r_k e_k u_qk_mul u32 eta32
  let rho_ab := exp2RelFactor (rndBound u32 eta32 (2 * sc.2)) ue2
  (1 + rho_ab + etae2) * (1 + u32)

def onlineExp2RhoLFast (head_dim n_blocks block : ℕ)
    (q_abs k_abs c_up c_rep_err c_comp_abs r_q e_q r_k e_k u_qk_mul u32 eta32 ue2 etae2 : ℝ) : ℝ :=
  let sc := score2ErrFast head_dim q_abs k_abs c_up c_rep_err c_comp_abs r_q e_q r_k e_k u_qk_mul u32 eta32
  let rho_p := exp2RelFactor (2 * sc.1 + rndBound u32 eta32 (2 * sc.2)) ue2
  let rho_ab := exp2RelFactor (rndBound u32 eta32 (2 * sc.2)) ue2
  let A2 := (1 + rho_ab) * (1 + u32)
  let B2 := (1 + rho_ab + etae2) * (1 + u32)
  let rl_el := onlineLinearIterFast (n_blocks - 1) A2 B2 ((1 + u32) * 1 * etae2) eta32 (1 + rho_p) etae2
  let g_b := powUpBinomCubic n_blocks u32
  let rho_L_rel := (1 + relSumRelFast block u32 rl_el.1) * g_b - 1
  let e_L_add := g_b * ((n_blocks : ℝ) * relSumEtaFast block u32 eta32 rl_el.2 + ((n_blocks - 1 : ℕ) : ℝ) * eta32)
  rho_L_rel + e_L_add

/-- Exact closed-form rounding bound for TPU v6e `exp2`-based online softmax
(`v6e.exp2_online_softmax`), matching `roundoff.online_exp2_normalized` bit-for-bit. -/
def onlineExp2NormalizedErrFormula (n_kv head_dim n_blocks block : ℕ)
    (q_abs k_abs v_abs c_up c_rep_err c_comp_abs : ℝ)
    (r_q e_q r_k e_k u_qk_mul r_pc e_pc r_v e_v u_pv_mul : ℝ)
    (u32 eta32 ue2 etae2 u_div eta_div u_out eta_out : ℝ) : ℝ :=
  let sc := score2Err head_dim q_abs k_abs c_up c_rep_err c_comp_abs r_q e_q r_k e_k u_qk_mul u32 eta32
  let rho_p := exp2RelFactor (2 * sc.1 + rndBound u32 eta32 (2 * sc.2)) ue2
  let rho_ab := exp2RelFactor (rndBound u32 eta32 (2 * sc.2)) ue2
  let A2 := (1 + rho_ab) * (1 + u32)
  let B2 := (1 + rho_ab + etae2) * (1 + u32)
  let rl_el := onlineLinearIter (n_blocks - 1) A2 B2 ((1 + u32) * 1 * etae2) eta32 (1 + rho_p) etae2
  let g_b := (1 + u32) ^ n_blocks
  let rho_L_rel := (1 + relSumRel block u32 rl_el.1) * g_b - 1
  let e_L_add := g_b * ((n_blocks : ℝ) * relSumEta block u32 eta32 rl_el.2 + ((n_blocks - 1 : ℕ) : ℝ) * eta32)
  let rho_L := rho_L_rel + e_L_add
  let r_p_pv := (1 + rho_p) * (1 + r_pc) - 1
  let e_p_pv := (1 + r_pc) * etae2 + e_pc
  let r_u0 := mulPairRel r_p_pv r_v u_pv_mul
  let e_u0 := mulPairAdd r_p_pv e_p_pv r_v e_v 1 v_abs u_pv_mul eta32
  let ru_eu := onlineLinearIter (n_blocks - 1) A2 B2 ((1 + u32) * v_abs * etae2) eta32 (1 + r_u0) e_u0
  let rho_U_rel := (1 + relSumRel block u32 ru_eu.1) * g_b - 1
  let e_U_add := g_b * ((n_blocks : ℝ) * relSumEta block u32 eta32 ru_eu.2 + ((n_blocks - 1 : ℕ) : ℝ) * eta32)
  let q_err := (rho_U_rel * v_abs + e_U_add + v_abs * rho_L) / (1 - rho_L)
  let o_scr_abs := (1 + rho_U_rel) * v_abs * (n_kv : ℝ) + e_U_add
  let err_pre_mul := q_err + u_div * (v_abs + q_err) + eta_div * o_scr_abs
  let e_o := (1 + u32) * err_pre_mul + u32 * v_abs + eta32
  e_o + (if u_out = 0 then 0 else rndBound u_out eta_out (v_abs + e_o))

/-- Fast cubic upper bound for `onlineExp2NormalizedErrFormula`. -/
def onlineExp2NormalizedErrFormulaFast (n_kv head_dim n_blocks block : ℕ)
    (q_abs k_abs v_abs c_up c_rep_err c_comp_abs : ℝ)
    (r_q e_q r_k e_k u_qk_mul r_pc e_pc r_v e_v u_pv_mul : ℝ)
    (u32 eta32 ue2 etae2 u_div eta_div u_out eta_out : ℝ) : ℝ :=
  let sc := score2ErrFast head_dim q_abs k_abs c_up c_rep_err c_comp_abs r_q e_q r_k e_k u_qk_mul u32 eta32
  let rho_p := exp2RelFactor (2 * sc.1 + rndBound u32 eta32 (2 * sc.2)) ue2
  let rho_ab := exp2RelFactor (rndBound u32 eta32 (2 * sc.2)) ue2
  let A2 := (1 + rho_ab) * (1 + u32)
  let B2 := (1 + rho_ab + etae2) * (1 + u32)
  let rl_el := onlineLinearIterFast (n_blocks - 1) A2 B2 ((1 + u32) * 1 * etae2) eta32 (1 + rho_p) etae2
  let g_b := powUpBinomCubic n_blocks u32
  let rho_L_rel := (1 + relSumRelFast block u32 rl_el.1) * g_b - 1
  let e_L_add := g_b * ((n_blocks : ℝ) * relSumEtaFast block u32 eta32 rl_el.2 + ((n_blocks - 1 : ℕ) : ℝ) * eta32)
  let rho_L := rho_L_rel + e_L_add
  let r_p_pv := (1 + rho_p) * (1 + r_pc) - 1
  let e_p_pv := (1 + r_pc) * etae2 + e_pc
  let r_u0 := mulPairRel r_p_pv r_v u_pv_mul
  let e_u0 := mulPairAdd r_p_pv e_p_pv r_v e_v 1 v_abs u_pv_mul eta32
  let ru_eu := onlineLinearIterFast (n_blocks - 1) A2 B2 ((1 + u32) * v_abs * etae2) eta32 (1 + r_u0) e_u0
  let rho_U_rel := (1 + relSumRelFast block u32 ru_eu.1) * g_b - 1
  let e_U_add := g_b * ((n_blocks : ℝ) * relSumEtaFast block u32 eta32 ru_eu.2 + ((n_blocks - 1 : ℕ) : ℝ) * eta32)
  let q_err := (rho_U_rel * v_abs + e_U_add + v_abs * rho_L) / (1 - rho_L)
  let o_scr_abs := (1 + rho_U_rel) * v_abs * (n_kv : ℝ) + e_U_add
  let err_pre_mul := q_err + u_div * (v_abs + q_err) + eta_div * o_scr_abs
  let e_o := (1 + u32) * err_pre_mul + u32 * v_abs + eta32
  e_o + (if u_out = 0 then 0 else rndBound u_out eta_out (v_abs + e_o))

/-- Soundness of reciprocal-multiply final normalization `R.fl (U' * dm.fdiv 1 L') - U / L`
(`o_scr * (1.0 / lv)` in `v6e.exp2_online_softmax`) from `RoundModel` and `DivModel`,
matching lines 624–627 of `roundoff.online_exp2_normalized` identically. -/
theorem exp2_recip_mul_norm_sound (R : RoundModel) (dm : DivModel)
    {U L U' L' V rhoU EU rhoL : ℝ} {n_kv : ℕ}
    (hL_lo : 1 ≤ L) (hL_hi : L ≤ (n_kv : ℝ)) (hV : 0 ≤ V) (hU : |U| ≤ V * L)
    (hrU : 0 ≤ rhoU) (hEU : 0 ≤ EU) (hrL0 : 0 ≤ rhoL) (hrL1 : rhoL < 1)
    (hU_err : |U' - U| ≤ rhoU * (V * L) + EU)
    (hL_err : |L' - L| ≤ rhoL * L) :
    let q_err := (rhoU * V + EU + V * rhoL) / (1 - rhoL)
    let o_scr_abs := (1 + rhoU) * V * (n_kv : ℝ) + EU
    let err_pre_mul := q_err + dm.u_div * (V + q_err) + dm.eta * o_scr_abs
    |R.fl (U' * dm.fdiv 1 L') - U / L| ≤ (1 + R.u) * err_pre_mul + R.u * V + R.eta := by
  have hL_pos : 0 < L := by linarith
  have hL'_lo : (1 - rhoL) * L ≤ L' := by have := (abs_le.mp hL_err).1; linarith
  have hL'_pos : 0 < L' := lt_of_lt_of_le (mul_pos (by linarith) hL_pos) hL'_lo
  set q_err := (rhoU * V + EU + V * rhoL) / (1 - rhoL)
  set o_scr_abs := (1 + rhoU) * V * (n_kv : ℝ) + EU
  set err_pre_mul := q_err + dm.u_div * (V + q_err) + dm.eta * o_scr_abs
  have hq : |U' / L' - U / L| ≤ q_err := by
    rw [div_sub_div _ _ hL'_pos.ne' hL_pos.ne', abs_div, abs_of_pos (mul_pos hL'_pos hL_pos)]
    have hnum : |U' * L - L' * U| ≤ (rhoU * V + EU + V * rhoL) * (L * L) := by
      have : U' * L - L' * U = (U' - U) * L - (L' - L) * U := by ring
      rw [this]
      calc |(U' - U) * L - (L' - L) * U|
          ≤ |(U' - U) * L| + |(L' - L) * U| := abs_sub _ _
        _ = |U' - U| * L + |L' - L| * |U| := by rw [abs_mul, abs_mul, abs_of_pos hL_pos]
        _ ≤ (rhoU * (V * L) + EU) * L + (rhoL * L) * (V * L) :=
            add_le_add (mul_le_mul_of_nonneg_right hU_err hL_pos.le)
              (mul_le_mul hL_err hU (abs_nonneg _) (by positivity))
        _ ≤ (rhoU * V + EU + V * rhoL) * (L * L) := by
            have : EU * L ≤ EU * (L * L) :=
              mul_le_mul_of_nonneg_left (le_mul_of_one_le_right hL_pos.le hL_lo) hEU
            linarith
    have hden : (1 - rhoL) * (L * L) ≤ L' * L := by nlinarith
    calc |U' * L - L' * U| / (L' * L)
        ≤ ((rhoU * V + EU + V * rhoL) * (L * L)) / ((1 - rhoL) * (L * L)) :=
          div_le_div₀ (by positivity) hnum (mul_pos (by linarith) (mul_pos hL_pos hL_pos)) hden
      _ = q_err := by unfold q_err; field_simp [hL_pos.ne']
  have hU'_abs : |U'| ≤ o_scr_abs := by
    have : U' = U + (U' - U) := by ring
    rw [this]
    calc |U + (U' - U)| ≤ |U| + |U' - U| := abs_add_le _ _
      _ ≤ V * L + (rhoU * (V * L) + EU) := add_le_add hU hU_err
      _ = (1 + rhoU) * V * L + EU := by ring
      _ ≤ (1 + rhoU) * V * (n_kv : ℝ) + EU := by
          have := mul_le_mul_of_nonneg_left hL_hi (show 0 ≤ (1 + rhoU) * V by positivity)
          linarith
  have hUV : |U / L| ≤ V := by
    rw [abs_div, abs_of_pos hL_pos, div_le_iff₀ hL_pos]; exact hU
  have hU'L'_abs : |U' / L'| ≤ V + q_err := by
    have : U' / L' = U / L + (U' / L' - U / L) := by ring
    rw [this]; exact (abs_add_le _ _).trans (add_le_add hUV hq)
  have hrecip := dm.err 1 L' hL'_pos.ne'
  rw [abs_div, abs_one, abs_of_pos hL'_pos] at hrecip
  have hmul_rec : |U' * dm.fdiv 1 L' - U' / L'| ≤ dm.u_div * (V + q_err) + dm.eta * o_scr_abs := by
    have : U' * dm.fdiv 1 L' - U' / L' = U' * (dm.fdiv 1 L' - 1 / L') := by ring
    rw [this, abs_mul]
    calc |U'| * |dm.fdiv 1 L' - 1 / L'|
        ≤ |U'| * (dm.u_div * (1 / L') + dm.eta) := mul_le_mul_of_nonneg_left hrecip (abs_nonneg _)
      _ = dm.u_div * (|U'| / L') + dm.eta * |U'| := by ring
      _ = dm.u_div * |U' / L'| + dm.eta * |U'| := by rw [abs_div, abs_of_pos hL'_pos]
      _ ≤ dm.u_div * (V + q_err) + dm.eta * o_scr_abs :=
          add_le_add (mul_le_mul_of_nonneg_left hU'L'_abs dm.hu)
            (mul_le_mul_of_nonneg_left hU'_abs dm.heta)
  have hpre : |U' * dm.fdiv 1 L' - U / L| ≤ err_pre_mul := by
    have h1 : U' * dm.fdiv 1 L' - U / L =
        (U' / L' - U / L) + (U' * dm.fdiv 1 L' - U' / L') := by ring
    have h2 : err_pre_mul = q_err + (dm.u_div * (V + q_err) + dm.eta * o_scr_abs) := by
      unfold err_pre_mul; ring
    rw [h1, h2]
    exact (abs_add_le _ _).trans (add_le_add hq hmul_rec)
  have hprod_abs : |U' * dm.fdiv 1 L'| ≤ V + err_pre_mul := by
    have : U' * dm.fdiv 1 L' = U / L + (U' * dm.fdiv 1 L' - U / L) := by ring
    rw [this]; exact (abs_add_le _ _).trans (add_le_add hUV hpre)
  have htri : |R.fl (U' * dm.fdiv 1 L') - U / L| ≤
      |R.fl (U' * dm.fdiv 1 L') - U' * dm.fdiv 1 L'| + |U' * dm.fdiv 1 L' - U / L| := by
    have : R.fl (U' * dm.fdiv 1 L') - U / L =
        (R.fl (U' * dm.fdiv 1 L') - U' * dm.fdiv 1 L') + (U' * dm.fdiv 1 L' - U / L) := by ring
    rw [this]; exact abs_add_le _ _
  have hr := R.err (U' * dm.fdiv 1 L')
  calc |R.fl (U' * dm.fdiv 1 L') - U / L|
      ≤ (R.u * |U' * dm.fdiv 1 L'| + R.eta) + err_pre_mul := htri.trans (add_le_add hr hpre)
    _ ≤ (R.u * (V + err_pre_mul) + R.eta) + err_pre_mul := by gcongr; exact R.hu
    _ = (1 + R.u) * err_pre_mul + R.u * V + R.eta := by ring

theorem onlineExp2NormalizedErrFormula_le_fast (n_kv head_dim n_blocks block : ℕ)
    {q_abs k_abs v_abs c_up c_rep_err c_comp_abs r_q e_q r_k e_k u_qk_mul r_pc e_pc r_v e_v u_pv_mul
     u32 eta32 ue2 etae2 u_div eta_div u_out eta_out : ℝ}
    (hq : 0 ≤ q_abs) (hk : 0 ≤ k_abs) (hv : 0 ≤ v_abs)
    (hc : 0 ≤ c_up) (hcr : 0 ≤ c_rep_err) (hcc : 0 ≤ c_comp_abs)
    (hrq : 0 ≤ r_q) (heq : 0 ≤ e_q) (hrk : 0 ≤ r_k) (hek : 0 ≤ e_k) (huqk : 0 ≤ u_qk_mul)
    (hrpc : 0 ≤ r_pc) (hepc : 0 ≤ e_pc) (hrv : 0 ≤ r_v) (hev : 0 ≤ e_v) (hupv : 0 ≤ u_pv_mul)
    (hu : 0 ≤ u32) (hhdu : ((head_dim - 1 : ℕ) : ℝ) * u32 ≤ 1)
    (hblku : ((block - 1 : ℕ) : ℝ) * u32 ≤ 1) (hnbu : (n_blocks : ℝ) * u32 ≤ 1)
    (heta : 0 ≤ eta32) (hue2 : 0 ≤ ue2) (hetae2 : 0 ≤ etae2)
    (hudiv : 0 ≤ u_div) (hetadiv : 0 ≤ eta_div) (huo : 0 ≤ u_out)
    (hkA : ((n_blocks - 1 : ℕ) : ℝ) * (onlineExp2AFast head_dim q_abs k_abs c_up c_rep_err c_comp_abs
      r_q e_q r_k e_k u_qk_mul u32 eta32 ue2 - 1) ≤ 1)
    (hkB : ((n_blocks - 1 : ℕ) : ℝ) * (onlineExp2BFast head_dim q_abs k_abs c_up c_rep_err c_comp_abs
      r_q e_q r_k e_k u_qk_mul u32 eta32 ue2 etae2 - 1) ≤ 1)
    (hrho_L : onlineExp2RhoLFast head_dim n_blocks block q_abs k_abs c_up c_rep_err c_comp_abs
      r_q e_q r_k e_k u_qk_mul u32 eta32 ue2 etae2 < 1) :
    onlineExp2NormalizedErrFormula n_kv head_dim n_blocks block q_abs k_abs v_abs c_up c_rep_err c_comp_abs
      r_q e_q r_k e_k u_qk_mul r_pc e_pc r_v e_v u_pv_mul u32 eta32 ue2 etae2 u_div eta_div u_out eta_out ≤
    onlineExp2NormalizedErrFormulaFast n_kv head_dim n_blocks block q_abs k_abs v_abs c_up c_rep_err c_comp_abs
      r_q e_q r_k e_k u_qk_mul r_pc e_pc r_v e_v u_pv_mul u32 eta32 ue2 etae2 u_div eta_div u_out eta_out := by
  dsimp only [onlineExp2NormalizedErrFormula, onlineExp2NormalizedErrFormulaFast]
  dsimp only [onlineExp2AFast] at hkA
  dsimp only [onlineExp2BFast] at hkB
  dsimp only [onlineExp2RhoLFast] at hrho_L
  rcases score2Err_le_fast head_dim hq hk hc hcr hcc hrq heq hrk hek huqk hu hhdu heta with
    ⟨hes0, hsc0, hes_le, hsc_le⟩
  set sc := score2Err head_dim q_abs k_abs c_up c_rep_err c_comp_abs r_q e_q r_k e_k u_qk_mul u32 eta32
  set sc_f := score2ErrFast head_dim q_abs k_abs c_up c_rep_err c_comp_abs r_q e_q r_k e_k u_qk_mul u32 eta32
  have hrnd_sc0 : 0 ≤ rndBound u32 eta32 (2 * sc.2) := rndBound_nonneg hu heta (by linarith only [hsc0])
  have hrnd_sc_le : rndBound u32 eta32 (2 * sc.2) ≤ rndBound u32 eta32 (2 * sc_f.2) :=
    rndBound_mono hu (by linarith only [hsc_le])
  set rho_p := exp2RelFactor (2 * sc.1 + rndBound u32 eta32 (2 * sc.2)) ue2
  set rho_p_f := exp2RelFactor (2 * sc_f.1 + rndBound u32 eta32 (2 * sc_f.2)) ue2
  have hrp0 : 0 ≤ rho_p := exp2RelFactor_nonneg (by linarith only [hes0, hrnd_sc0]) hue2
  have hrp_le : rho_p ≤ rho_p_f :=
    exp2RelFactor_mono (by linarith only [hes0, hrnd_sc0]) hue2 (by linarith only [hes_le, hrnd_sc_le])
  set rho_ab := exp2RelFactor (rndBound u32 eta32 (2 * sc.2)) ue2
  set rho_ab_f := exp2RelFactor (rndBound u32 eta32 (2 * sc_f.2)) ue2
  have hrab0 : 0 ≤ rho_ab := exp2RelFactor_nonneg hrnd_sc0 hue2
  have hrab_le : rho_ab ≤ rho_ab_f := exp2RelFactor_mono hrnd_sc0 hue2 hrnd_sc_le
  have h1u0 : 0 ≤ 1 + u32 := by linarith only [hu]
  set A2 := (1 + rho_ab) * (1 + u32)
  set A2_f := (1 + rho_ab_f) * (1 + u32)
  set B2 := (1 + rho_ab + etae2) * (1 + u32)
  set B2_f := (1 + rho_ab_f + etae2) * (1 + u32)
  have hA1 : 1 ≤ A2 := by nlinarith only [hrab0, hu]
  have hAB : A2 ≤ B2 := mul_le_mul_of_nonneg_right (by linarith only [hetae2]) h1u0
  have hAA : A2 ≤ A2_f := mul_le_mul_of_nonneg_right (by linarith only [hrab_le]) h1u0
  have hA'B' : A2_f ≤ B2_f := mul_le_mul_of_nonneg_right (by linarith only [hetae2]) h1u0
  have hBB : B2 ≤ B2_f := mul_le_mul_of_nonneg_right (by linarith only [hrab_le]) h1u0
  have hiter_l := onlineLinearIter_le_fast (n_blocks - 1)
    (R0 := 1 + rho_p) (R0' := 1 + rho_p_f)
    hA1 hAB hAA hA'B' hBB (mul_nonneg (mul_nonneg h1u0 zero_le_one) hetae2) le_rfl heta le_rfl
    (by linarith only [hrp0]) (by linarith only [hrp_le]) hetae2 le_rfl hkA hkB
  rcases hiter_l with ⟨hrl_nn, hrl_le, hel_nn, hel_le⟩
  set rl_el := onlineLinearIter (n_blocks - 1) A2 B2 ((1 + u32) * 1 * etae2) eta32 (1 + rho_p) etae2
  set rl_el_f := onlineLinearIterFast (n_blocks - 1) A2_f B2_f ((1 + u32) * 1 * etae2) eta32 (1 + rho_p_f) etae2
  set g_b := (1 + u32) ^ n_blocks
  set g_b_f := powUpBinomCubic n_blocks u32
  have hgb1 : 1 ≤ g_b := one_le_pow₀ (by linarith only [hu])
  have hgb_le : g_b ≤ g_b_f := one_add_pow_le_powUpBinomCubic hu n_blocks hnbu
  have hgb_f0 : 0 ≤ g_b_f := by linarith only [hgb1, hgb_le]
  have hrel_l0 : 0 ≤ relSumRel block u32 rl_el.1 := relSumRel_nonneg block hu hrl_nn
  have hrel_l_le : relSumRel block u32 rl_el.1 ≤ relSumRelFast block u32 rl_el_f.1 :=
    relSumRel_le_fast block hu hblku hrl_nn hrl_le
  have heta_l0 : 0 ≤ relSumEta block u32 eta32 rl_el.2 := relSumEta_nonneg block hu heta hel_nn
  have heta_l_le : relSumEta block u32 eta32 rl_el.2 ≤ relSumEtaFast block u32 eta32 rl_el_f.2 :=
    relSumEta_le_fast block hu hblku heta hel_nn hel_le
  set rho_L_rel := (1 + relSumRel block u32 rl_el.1) * g_b - 1
  set rho_L_rel_f := (1 + relSumRelFast block u32 rl_el_f.1) * g_b_f - 1
  have hrLr0 : 0 ≤ rho_L_rel := by nlinarith only [hrel_l0, hgb1]
  have hrLr_le : rho_L_rel ≤ rho_L_rel_f :=
    sub_le_sub_right (mul_le_mul (by linarith only [hrel_l_le]) hgb_le
      (by linarith only [hgb1]) (by linarith only [hrel_l0, hrel_l_le])) 1
  set e_L_add := g_b * ((n_blocks : ℝ) * relSumEta block u32 eta32 rl_el.2 + ((n_blocks - 1 : ℕ) : ℝ) * eta32)
  set e_L_add_f := g_b_f * ((n_blocks : ℝ) * relSumEtaFast block u32 eta32 rl_el_f.2 + ((n_blocks - 1 : ℕ) : ℝ) * eta32)
  have heLa0 : 0 ≤ e_L_add :=
    mul_nonneg (by linarith only [hgb1])
      (add_nonneg (mul_nonneg (Nat.cast_nonneg n_blocks) heta_l0)
        (mul_nonneg (Nat.cast_nonneg _) heta))
  have heLa_le : e_L_add ≤ e_L_add_f := by
    have hin := add_le_add (mul_le_mul_of_nonneg_left heta_l_le (Nat.cast_nonneg n_blocks))
      (le_rfl : ((n_blocks - 1 : ℕ) : ℝ) * eta32 ≤ _)
    exact mul_le_mul hgb_le hin
      (add_nonneg (mul_nonneg (Nat.cast_nonneg n_blocks) heta_l0) (mul_nonneg (Nat.cast_nonneg _) heta))
      hgb_f0
  set rho_L := rho_L_rel + e_L_add
  set rho_L_f := rho_L_rel_f + e_L_add_f
  have hrL0 : 0 ≤ rho_L := add_nonneg hrLr0 heLa0
  have hrL_le : rho_L ≤ rho_L_f := add_le_add hrLr_le heLa_le
  set r_p_pv := (1 + rho_p) * (1 + r_pc) - 1
  set r_p_pv_f := (1 + rho_p_f) * (1 + r_pc) - 1
  have hrppv0 : 0 ≤ r_p_pv := by nlinarith only [hrp0, hrpc]
  have hrppv_le : r_p_pv ≤ r_p_pv_f := by nlinarith only [hrp_le, hrpc]
  set e_p_pv := (1 + r_pc) * etae2 + e_pc
  have heppv0 : 0 ≤ e_p_pv := add_nonneg (mul_nonneg (by linarith only [hrpc]) hetae2) hepc
  set r_u0 := mulPairRel r_p_pv r_v u_pv_mul
  set r_u0_f := mulPairRel r_p_pv_f r_v u_pv_mul
  have hru0_0 : 0 ≤ r_u0 := mulPairRel_nonneg hrppv0 hrv hupv
  have hru0_le : r_u0 ≤ r_u0_f := mulPairRel_mono hrppv0 hrv hupv hrppv_le le_rfl
  set e_u0 := mulPairAdd r_p_pv e_p_pv r_v e_v 1 v_abs u_pv_mul eta32
  set e_u0_f := mulPairAdd r_p_pv_f e_p_pv r_v e_v 1 v_abs u_pv_mul eta32
  have heu0_0 : 0 ≤ e_u0 :=
    mulPairAdd_nonneg hrppv0 heppv0 hrv hev zero_le_one hv hupv heta
  have heu0_le : e_u0 ≤ e_u0_f :=
    mulPairAdd_mono hrppv0 heppv0 hrv hev zero_le_one hv hupv hrppv_le le_rfl le_rfl le_rfl
  have hiter_u := onlineLinearIter_le_fast (n_blocks - 1)
    (R0 := 1 + r_u0) (R0' := 1 + r_u0_f)
    hA1 hAB hAA hA'B' hBB (mul_nonneg (mul_nonneg h1u0 hv) hetae2) le_rfl heta le_rfl
    (by linarith only [hru0_0]) (by linarith only [hru0_le]) heu0_0 heu0_le hkA hkB
  rcases hiter_u with ⟨hru_nn, hru_le, heu_nn, heu_le⟩
  set ru_eu := onlineLinearIter (n_blocks - 1) A2 B2 ((1 + u32) * v_abs * etae2) eta32 (1 + r_u0) e_u0
  set ru_eu_f := onlineLinearIterFast (n_blocks - 1) A2_f B2_f ((1 + u32) * v_abs * etae2) eta32 (1 + r_u0_f) e_u0_f
  have hrel_u0 : 0 ≤ relSumRel block u32 ru_eu.1 := relSumRel_nonneg block hu hru_nn
  have hrel_u_le : relSumRel block u32 ru_eu.1 ≤ relSumRelFast block u32 ru_eu_f.1 :=
    relSumRel_le_fast block hu hblku hru_nn hru_le
  have heta_u0 : 0 ≤ relSumEta block u32 eta32 ru_eu.2 := relSumEta_nonneg block hu heta heu_nn
  have heta_u_le : relSumEta block u32 eta32 ru_eu.2 ≤ relSumEtaFast block u32 eta32 ru_eu_f.2 :=
    relSumEta_le_fast block hu hblku heta heu_nn heu_le
  set rho_U_rel := (1 + relSumRel block u32 ru_eu.1) * g_b - 1
  set rho_U_rel_f := (1 + relSumRelFast block u32 ru_eu_f.1) * g_b_f - 1
  have hrUr0 : 0 ≤ rho_U_rel := by nlinarith only [hrel_u0, hgb1]
  have hrUr_le : rho_U_rel ≤ rho_U_rel_f :=
    sub_le_sub_right (mul_le_mul (by linarith only [hrel_u_le]) hgb_le
      (by linarith only [hgb1]) (by linarith only [hrel_u0, hrel_u_le])) 1
  set e_U_add := g_b * ((n_blocks : ℝ) * relSumEta block u32 eta32 ru_eu.2 + ((n_blocks - 1 : ℕ) : ℝ) * eta32)
  set e_U_add_f := g_b_f * ((n_blocks : ℝ) * relSumEtaFast block u32 eta32 ru_eu_f.2 + ((n_blocks - 1 : ℕ) : ℝ) * eta32)
  have heUa0 : 0 ≤ e_U_add :=
    mul_nonneg (by linarith only [hgb1])
      (add_nonneg (mul_nonneg (Nat.cast_nonneg n_blocks) heta_u0)
        (mul_nonneg (Nat.cast_nonneg _) heta))
  have heUa_le : e_U_add ≤ e_U_add_f := by
    have hin := add_le_add (mul_le_mul_of_nonneg_left heta_u_le (Nat.cast_nonneg n_blocks))
      (le_rfl : ((n_blocks - 1 : ℕ) : ℝ) * eta32 ≤ _)
    exact mul_le_mul hgb_le hin
      (add_nonneg (mul_nonneg (Nat.cast_nonneg n_blocks) heta_u0) (mul_nonneg (Nat.cast_nonneg _) heta))
      hgb_f0
  set q_err := (rho_U_rel * v_abs + e_U_add + v_abs * rho_L) / (1 - rho_L)
  set q_err_f := (rho_U_rel_f * v_abs + e_U_add_f + v_abs * rho_L_f) / (1 - rho_L_f)
  have hq_le : q_err ≤ q_err_f := by
    have hnum0 : 0 ≤ rho_U_rel_f * v_abs + e_U_add_f + v_abs * rho_L_f :=
      add_nonneg (add_nonneg (mul_nonneg (hrUr0.trans hrUr_le) hv) (heUa0.trans heUa_le))
        (mul_nonneg hv (hrL0.trans hrL_le))
    have hnum_le : rho_U_rel * v_abs + e_U_add + v_abs * rho_L ≤
        rho_U_rel_f * v_abs + e_U_add_f + v_abs * rho_L_f :=
      add_le_add (add_le_add (mul_le_mul_of_nonneg_right hrUr_le hv) heUa_le)
        (mul_le_mul_of_nonneg_left hrL_le hv)
    exact div_le_div₀ hnum0 hnum_le (by linarith only [hrho_L]) (by linarith only [hrL_le])
  set o_scr_abs := (1 + rho_U_rel) * v_abs * (n_kv : ℝ) + e_U_add
  set o_scr_abs_f := (1 + rho_U_rel_f) * v_abs * (n_kv : ℝ) + e_U_add_f
  have hoscr_le : o_scr_abs ≤ o_scr_abs_f :=
    add_le_add (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (by linarith only [hrUr_le]) hv)
      (Nat.cast_nonneg n_kv)) heUa_le
  set err_pre_mul := q_err + u_div * (v_abs + q_err) + eta_div * o_scr_abs
  set err_pre_mul_f := q_err_f + u_div * (v_abs + q_err_f) + eta_div * o_scr_abs_f
  have hepm_le : err_pre_mul ≤ err_pre_mul_f :=
    add_le_add (add_le_add hq_le (mul_le_mul_of_nonneg_left (add_le_add le_rfl hq_le) hudiv))
      (mul_le_mul_of_nonneg_left hoscr_le hetadiv)
  set e_o := (1 + u32) * err_pre_mul + u32 * v_abs + eta32
  set e_o_f := (1 + u32) * err_pre_mul_f + u32 * v_abs + eta32
  have heo_le : e_o ≤ e_o_f :=
    add_le_add (add_le_add (mul_le_mul_of_nonneg_left hepm_le h1u0) le_rfl) le_rfl
  have hcr := condRndBound_mono (u_out := u_out) (eta_out := eta_out) huo
    (add_le_add (le_rfl : v_abs ≤ v_abs) heo_le)
  unfold condRndBound at hcr
  exact add_le_add heo_le hcr


/-- **The triangle.** `kernel_Float` vs spec splits into the rounding edge
(`kernel_Float` vs `kernel_Real`), the finite-mask edge (`kernel_Real` vs the
exclusion spec, `mask_approx`) and the algebraic edge (`= 0`,
`online_softmax_exact`). -/
theorem triangle {kf kr km spec εr εm : ℝ} (hr : |kf - kr| ≤ εr) (hm : |kr - km| ≤ εm)
    (ha : km = spec) : |kf - spec| ≤ εr + εm := by
  subst ha
  calc |kf - km| = |(kf - kr) + (kr - km)| := by ring_nf
    _ ≤ |kf - kr| + |kr - km| := abs_add_le _ _
    _ ≤ εr + εm := add_le_add hr hm

/-- **One-step normalized division rounding error** (matching `softmax_then_pv` and
`online_normalized` with `DivModel` and separated additive FTZ error `EU`, `EL`). -/
theorem div_err_bound (dm : DivModel) {U L U' L' V rhoU rhoL EU EL : ℝ}
    (hL : 1 ≤ L) (hV : 0 ≤ V) (hU : |U| ≤ V * L)
    (hEU : 0 ≤ EU) (hEL : 0 ≤ EL) (hrU : 0 ≤ rhoU) (hrL : 0 ≤ rhoL)
    (hU_err : |U' - U| ≤ rhoU * (V * L) + EU)
    (hL_err : |L' - L| ≤ rhoL * L + EL)
    (hrL_lt1 : rhoL + EL < 1) :
    |dm.fdiv U' L' - U / L| ≤
      (1 + dm.u_div) * ((rhoU * V + EU + V * (rhoL + EL)) / (1 - (rhoL + EL))) +
        dm.u_div * V + dm.eta := by
  have hL_pos : 0 < L := by linarith
  have hL_rel : |L' - L| ≤ (rhoL + EL) * L := by nlinarith
  have hL'_lo : (1 - (rhoL + EL)) * L ≤ L' := by
    have := (abs_le.mp hL_rel).1; linarith
  have hL'_pos : 0 < L' := lt_of_lt_of_le (mul_pos (by linarith) hL_pos) hL'_lo
  have hq_err : |U' / L' - U / L| ≤
      (rhoU * V + EU + V * (rhoL + EL)) / (1 - (rhoL + EL)) := by
    rw [div_sub_div _ _ hL'_pos.ne' hL_pos.ne', abs_div, abs_of_pos (mul_pos hL'_pos hL_pos)]
    have hnum : |U' * L - L' * U| ≤ (rhoU * V + EU + V * (rhoL + EL)) * (L * L) := by
      have : U' * L - L' * U = (U' - U) * L - (L' - L) * U := by ring
      rw [this]
      calc |(U' - U) * L - (L' - L) * U|
          ≤ |(U' - U) * L| + |(L' - L) * U| := abs_sub _ _
        _ = |U' - U| * L + |L' - L| * |U| := by
            rw [abs_mul, abs_mul, abs_of_pos hL_pos]
        _ ≤ (rhoU * (V * L) + EU) * L + ((rhoL + EL) * L) * (V * L) := by
            gcongr
        _ ≤ (rhoU * V + EU + V * (rhoL + EL)) * (L * L) := by
            have hEU_L : EU * L ≤ EU * (L * L) :=
              mul_le_mul_of_nonneg_left (le_mul_of_one_le_right hL_pos.le hL) hEU
            linarith
    have hden : (1 - (rhoL + EL)) * (L * L) ≤ L' * L := by
      nlinarith
    have hnum_nn : 0 ≤ (rhoU * V + EU + V * (rhoL + EL)) * (L * L) := by positivity
    calc |U' * L - L' * U| / (L' * L)
        ≤ ((rhoU * V + EU + V * (rhoL + EL)) * (L * L)) / ((1 - (rhoL + EL)) * (L * L)) :=
          div_le_div₀ hnum_nn hnum (mul_pos (by linarith) (mul_pos hL_pos hL_pos)) hden
      _ = (rhoU * V + EU + V * (rhoL + EL)) / (1 - (rhoL + EL)) := by
          field_simp [hL_pos.ne']
  have hdiv_hw := dm.err U' L' hL'_pos.ne'
  have hUV : |U / L| ≤ V := by
    rw [abs_div, abs_of_pos hL_pos, div_le_iff₀ hL_pos]; exact hU
  have hU'L' : |U' / L'| ≤ V + (rhoU * V + EU + V * (rhoL + EL)) / (1 - (rhoL + EL)) := by
    have : U' / L' = U / L + (U' / L' - U / L) := by ring
    rw [this]; exact (abs_add_le _ _).trans (add_le_add hUV hq_err)
  have htri : |dm.fdiv U' L' - U / L| ≤ |dm.fdiv U' L' - U' / L'| + |U' / L' - U / L| := by
    have : dm.fdiv U' L' - U / L = (dm.fdiv U' L' - U' / L') + (U' / L' - U / L) := by ring
    rw [this]; exact abs_add_le _ _
  calc |dm.fdiv U' L' - U / L|
      ≤ (dm.u_div * |U' / L'| + dm.eta) + |U' / L' - U / L| :=
        htri.trans (add_le_add hdiv_hw le_rfl)
    _ ≤ (dm.u_div * (V + (rhoU * V + EU + V * (rhoL + EL)) / (1 - (rhoL + EL))) + dm.eta) +
          (rhoU * V + EU + V * (rhoL + EL)) / (1 - (rhoL + EL)) := by
        gcongr; exact dm.hu
    _ = (1 + dm.u_div) * ((rhoU * V + EU + V * (rhoL + EL)) / (1 - (rhoL + EL))) +
          dm.u_div * V + dm.eta := by ring

end PallasLean

end
