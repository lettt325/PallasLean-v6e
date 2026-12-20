import PallasLean.Recurrence

/-!
# Online softmax, shift-invariant form

Blocks are `[c k, c (k+1))` for an arbitrary monotone boundary sequence `c`,
so one theorem covers fixed tiles, two-level tiling (grid block x `pl.loop`
sub-block) and ragged tails. `skip k` marks blocks the kernel never runs
(causal block skipping, ragged early exit).

The kernel's running max `mu` is an arbitrary shift here: correctness does not
depend on its value. The max only matters for the rounding analysis
(`le_runMax`), where it keeps every exponent non-positive.
-/

open Finset

noncomputable section

namespace PallasLean

variable (c : ℕ → ℕ) (skip : ℕ → Prop) [DecidablePred skip]

/-- Sum of `f` over the processed (non-skipped) blocks `k < n`. -/
def procSum (f : ℕ → ℝ) (n : ℕ) : ℝ :=
  ∑ k ∈ range n, if skip k then 0 else ∑ j ∈ Ico (c k) (c (k + 1)), f j

/-- Contribution of block `k` at shift `m`, weighted by `f` (`f = 1` for `l`). -/
def blk (x f : ℕ → ℝ) (m : ℝ) (k : ℕ) : ℝ :=
  if skip k then 0 else ∑ j ∈ Ico (c k) (c (k + 1)), Real.exp (x j - m) * f j

/-- Unnormalized online-softmax state, a `(+, *)` linear recurrence:
`S (k+1) = exp (mu k - mu (k+1)) * S k + blk (mu (k+1)) k`, `S 0 = 0`.
`f = 1` gives the denominator `l`; `f = v` gives `acc * l`. -/
def osState (x f mu : ℕ → ℝ) : ℕ → ℝ :=
  linRec (fun k => Real.exp (mu k - mu (k + 1))) (fun k => blk c skip x f (mu (k + 1)) k) 0

/-- The semiring closed form, with the rescale coefficients telescoped. -/
theorem osState_closed (x f mu : ℕ → ℝ) (n : ℕ) :
    osState c skip x f mu n =
      Real.exp (-mu n) * procSum c skip (fun j => Real.exp (x j) * f j) n := by
  rw [osState, linRec_closed, mul_zero, zero_add, procSum, mul_sum]
  refine sum_congr rfl fun k hk => ?_
  rw [mem_range] at hk
  rw [prod_exp_telescope mu (show k + 1 ≤ n by omega), blk]
  split_ifs
  · simp
  · rw [mul_sum, mul_sum]
    refine sum_congr rfl fun j _ => ?_
    rw [← mul_assoc, ← mul_assoc, ← Real.exp_add, ← Real.exp_add]
    ring_nf

/-- **Online softmax is exact in real arithmetic**, for every tiling, skip
pattern and choice of running shift. -/
theorem online_softmax_exact (x v mu : ℕ → ℝ) (n : ℕ) :
    osState c skip x v mu n / osState c skip x (fun _ => 1) mu n =
      procSum c skip (fun j => Real.exp (x j) * v j) n /
        procSum c skip (fun j => Real.exp (x j) * 1) n := by
  rw [osState_closed, osState_closed, mul_div_mul_left _ _ (Real.exp_pos _).ne']

/-- Helper: `procSum` of strictly positive weights is non-negative. -/
theorem procSum_exp_nonneg (x : ℕ → ℝ) (n : ℕ) :
    0 ≤ procSum c skip (fun j => Real.exp (x j) * 1) n := by
  unfold procSum
  refine sum_nonneg fun k _ => ?_
  split_ifs
  · exact le_rfl
  · exact sum_nonneg fun j _ => mul_nonneg (Real.exp_pos _).le zero_le_one

/-- Helper: `procSum` of positive exponential weights is strictly positive whenever
at least one non-empty block is not skipped. -/
theorem procSum_exp_pos (x : ℕ → ℝ) (n : ℕ)
    (hne : ∃ k < n, ¬ skip k ∧ c k < c (k + 1)) :
    0 < procSum c skip (fun j => Real.exp (x j) * 1) n := by
  obtain ⟨k0, hk0, hns, hlt⟩ := hne
  unfold procSum
  refine sum_pos' (fun k _ => ?_) ⟨k0, mem_range.mpr hk0, ?_⟩
  · split_ifs
    · exact le_rfl
    · exact sum_nonneg fun j _ => mul_nonneg (Real.exp_pos _).le zero_le_one
  · rw [if_neg hns]
    refine sum_pos (fun j _ => by simp [Real.exp_pos]) ⟨c k0, mem_Ico.mpr ⟨le_rfl, hlt⟩⟩

/-- **Online softmax denominator is strictly positive** whenever at least one
non-empty block is processed (rules out `0 / 0` junk division). -/
theorem osState_denom_pos (x mu : ℕ → ℝ) (n : ℕ)
    (hne : ∃ k < n, ¬ skip k ∧ c k < c (k + 1)) :
    0 < osState c skip x (fun _ => 1) mu n := by
  rw [osState_closed]
  exact mul_pos (Real.exp_pos _) (procSum_exp_pos c skip x n hne)

/-- **Non-vacuous online softmax exactness** with strictly positive denominators
on both sides (no reliance on Lean's `0 / 0 = 0`). -/
theorem online_softmax_exact_pos (x v mu : ℕ → ℝ) (n : ℕ)
    (hne : ∃ k < n, ¬ skip k ∧ c k < c (k + 1)) :
    0 < osState c skip x (fun _ => 1) mu n ∧
      0 < procSum c skip (fun j => Real.exp (x j) * 1) n ∧
      osState c skip x v mu n / osState c skip x (fun _ => 1) mu n =
        procSum c skip (fun j => Real.exp (x j) * v j) n /
          procSum c skip (fun j => Real.exp (x j) * 1) n :=
  ⟨osState_denom_pos c skip x mu n hne,
   procSum_exp_pos c skip x n hne,
   online_softmax_exact c skip x v mu n⟩

/-- **Block skipping is sound** when every skipped block holds only excluded
indices: the processed sum of a kept-only function equals the full sum. -/
theorem procSum_skip_sound (keep : ℕ → Prop) [DecidablePred keep] (hc : Monotone c)
    (h0 : c 0 = 0) (f : ℕ → ℝ) (n : ℕ)
    (hskip : ∀ k < n, skip k → ∀ j ∈ Ico (c k) (c (k + 1)), ¬ keep j) :
    procSum c skip (fun j => if keep j then f j else 0) n =
      ∑ j ∈ range (c n), if keep j then f j else 0 := by
  induction n with
  | zero => simp [procSum, h0]
  | succ n ih =>
    rw [procSum, sum_range_succ, ← procSum,
      ih (fun k hk => hskip k (by omega)),
      ← sum_range_add_sum_Ico _ (hc (Nat.le_succ n))]
    congr 1
    split_ifs with hs
    · exact (sum_eq_zero fun j hj => by simp [hskip n (by omega) hs j hj]).symm
    · rfl

/-- Weighted averages with non-negative weights and `|v| ≤ V` stay in `[-V, V]`. -/
theorem abs_wsum_le (s : Finset ℕ) (w v : ℕ → ℝ) (V : ℝ) (hw : ∀ j ∈ s, 0 ≤ w j)
    (hv : ∀ j ∈ s, |v j| ≤ V) : |∑ j ∈ s, w j * v j| ≤ V * ∑ j ∈ s, w j := by
  calc |∑ j ∈ s, w j * v j| ≤ ∑ j ∈ s, |w j * v j| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ j ∈ s, V * w j := sum_le_sum fun j hj => by
        rw [abs_mul, abs_of_nonneg (hw j hj), mul_comm]
        exact mul_le_mul_of_nonneg_right (hv j hj) (hw j hj)
    _ = V * ∑ j ∈ s, w j := (mul_sum _ _ _).symm

/-- **Finite mask values.** Kernels mask with a large negative constant instead
of `-inf`, so in real arithmetic masked entries keep a tiny weight `b`.
Against the exclusion spec `A / B` the error is at most `2 V b / B`. -/
theorem mask_approx {A B a b V : ℝ} (hB : 0 < B) (hb : 0 ≤ b) (hA : |A| ≤ V * B)
    (ha : |a| ≤ V * b) : |(A + a) / (B + b) - A / B| ≤ 2 * V * b / B := by
  have hBb : 0 < B + b := by linarith
  have hV : 0 ≤ V := by
    have := (abs_nonneg A).trans hA
    exact nonneg_of_mul_nonneg_left this hB
  rw [div_sub_div _ _ hBb.ne' hB.ne', abs_div, abs_of_pos (mul_pos hBb hB),
    div_le_div_iff₀ (mul_pos hBb hB) hB]
  have key : |(A + a) * B - (B + b) * A| ≤ 2 * V * b * B := by
    have : (A + a) * B - (B + b) * A = a * B - A * b := by ring
    rw [this]
    calc |a * B - A * b| ≤ |a * B| + |A * b| := abs_sub _ _
      _ = |a| * B + |A| * b := by rw [abs_mul, abs_mul, abs_of_pos hB, abs_of_nonneg hb]
      _ ≤ V * b * B + V * B * b := by gcongr
      _ = 2 * V * b * B := by ring
  calc |(A + a) * B - (B + b) * A| * B ≤ 2 * V * b * B * B := by gcongr
    _ ≤ 2 * V * b * (B + b * 1) * B := by
        have : 0 ≤ 2 * V * b * (b * 1) * B := by positivity
        nlinarith
    _ = 2 * V * b * ((B + b) * B) := by ring

/-! ## Kernel step forms

Production kernels keep the normalized accumulator `acc = S_v / S_1` rather than
`S_v`. These lemmas show each kernel's literal update preserves `acc * l = S_v`;
the frontend checks that the traced jaxpr body computes exactly these terms. -/

/-- sglang / vllm `flash_attention` multi-block step:
`l' = sum p + alpha l`, `acc' = acc * (alpha l / l') + (p @ v) / l'`. -/
theorem sglang_fa_step {acc l alpha ps o l' : ℝ} (hl : l' = ps + alpha * l) (h0 : l' ≠ 0) :
    (acc * (alpha * l * (1 / l')) + o * (1 / l')) * l' = alpha * (acc * l) + o := by
  subst hl; field_simp

/-- maxtext `ragged_flash_attention_kernel` step:
`l' = alpha l + beta l_c`, `o' = (l alpha o + beta (s_c @ v)) / l'`. -/
theorem maxtext_ragged_step {o l alpha beta lc oc l' : ℝ} (_hl : l' = alpha * l + beta * lc)
    (h0 : l' ≠ 0) : ((l * alpha * o + beta * oc) / l') * l' = alpha * (o * l) + beta * oc := by
  rw [div_mul_cancel₀ _ h0]; ring

/-- The ragged kernel re-centres block scores at the block max `mc` first;
`beta = exp (mc - mn)` moves them to the running max `mn`. -/
theorem recentre (x mc mn : ℝ) : Real.exp (mc - mn) * Real.exp (x - mc) = Real.exp (x - mn) := by
  rw [← Real.exp_add]; ring_nf

/-- sglang `kimi_attn_residual` decode mixture (`decode_finish`):
shifting all `n` bank+prefix scores `s j` by any shift `m` (`exp(s j - m)`)
and dividing the weighted sum `∑ j, exp(s j - m) * v j` by `∑ j, exp(s j - m)`
equals the exact unshifted softmax mixture. -/
theorem kimi_attn_res_exact (s v : ℕ → ℝ) (m : ℝ) (n : ℕ) :
    (∑ j ∈ range n, Real.exp (s j - m) * v j) / (∑ j ∈ range n, Real.exp (s j - m)) =
      (∑ j ∈ range n, Real.exp (s j) * v j) / (∑ j ∈ range n, Real.exp (s j)) := by
  have h1 : ∀ j ∈ range n, Real.exp (s j - m) * v j = Real.exp (-m) * (Real.exp (s j) * v j) := by
    intro j _
    rw [← mul_assoc, ← Real.exp_add]
    ring_nf
  have h2 : ∀ j ∈ range n, Real.exp (s j - m) = Real.exp (-m) * Real.exp (s j) := by
    intro j _
    rw [← Real.exp_add]
    ring_nf
  rw [sum_congr rfl h1, sum_congr rfl h2, ← mul_sum, ← mul_sum,
    mul_div_mul_left _ _ (Real.exp_pos _).ne']

/-- **Non-vacuous `kimi_attn_residual` exactness** with strictly positive denominators
for any `n > 0` (no reliance on `0 / 0 = 0`). -/
theorem kimi_attn_res_exact_pos (s v : ℕ → ℝ) (m : ℝ) {n : ℕ} (hn : 0 < n) :
    0 < (∑ j ∈ range n, Real.exp (s j - m)) ∧
      0 < (∑ j ∈ range n, Real.exp (s j)) ∧
      (∑ j ∈ range n, Real.exp (s j - m) * v j) / (∑ j ∈ range n, Real.exp (s j - m)) =
        (∑ j ∈ range n, Real.exp (s j) * v j) / (∑ j ∈ range n, Real.exp (s j)) := by
  have hp1 : 0 < ∑ j ∈ range n, Real.exp (s j - m) :=
    sum_pos (fun j _ => Real.exp_pos _) ⟨0, mem_range.mpr hn⟩
  have hp2 : 0 < ∑ j ∈ range n, Real.exp (s j) :=
    sum_pos (fun j _ => Real.exp_pos _) ⟨0, mem_range.mpr hn⟩
  exact ⟨hp1, hp2, kimi_attn_res_exact s v m n⟩

/-! ## Multi-step normalized accumulator induction -/

/-- `n`-step normalized loop matching `v6e.flash_attn[causal,multi-block]` (`sglang_fa_step`).
Preserves `(0, 0)` across any initial all-skipped prefix and transitions to strictly
positive `l` on the first non-empty unskipped block. -/
def sglangFaLoop (x v mu : ℕ → ℝ) : ℕ → ℝ × ℝ
  | 0 => (0, 0)
  | k + 1 =>
    let st := sglangFaLoop x v mu k
    let alpha := Real.exp (mu k - mu (k + 1))
    let ps := blk c skip x (fun _ => 1) (mu (k + 1)) k
    let o := blk c skip x v (mu (k + 1)) k
    let l' := ps + alpha * st.2
    if l' = 0 then (0, 0) else (st.1 * (alpha * st.2 * (1 / l')) + o * (1 / l'), l')

private theorem blk_nonneg_one (x : ℕ → ℝ) (m : ℝ) (k : ℕ) :
    0 ≤ blk c skip x (fun _ => 1) m k := by
  unfold blk
  split_ifs
  · exact le_rfl
  · exact sum_nonneg fun j _ => mul_nonneg (Real.exp_pos _).le zero_le_one

private theorem blk_eq_zero_of_one_eq_zero (x v : ℕ → ℝ) (m : ℝ) (k : ℕ)
    (h : blk c skip x (fun _ => 1) m k = 0) :
    blk c skip x v m k = 0 := by
  unfold blk at h ⊢
  split_ifs with hs
  · rfl
  · rw [if_neg hs] at h
    have hpos_sum : ∀ j ∈ Ico (c k) (c (k + 1)), 0 < Real.exp (x j - m) * 1 :=
      fun j _ => by simp [Real.exp_pos]
    by_cases hempty : (Ico (c k) (c (k + 1))).Nonempty
    · have : 0 < ∑ j ∈ Ico (c k) (c (k + 1)), Real.exp (x j - m) * 1 :=
        sum_pos hpos_sum hempty
      linarith
    · rw [Finset.not_nonempty_iff_eq_empty.mp hempty, sum_empty]

theorem sglangFaLoop_inv (x v mu : ℕ → ℝ) (n : ℕ) :
    (sglangFaLoop c skip x v mu n).2 = osState c skip x (fun _ => 1) mu n ∧
      (sglangFaLoop c skip x v mu n).1 * (sglangFaLoop c skip x v mu n).2 =
        osState c skip x v mu n := by
  induction n with
  | zero => simp [sglangFaLoop, osState, linRec]
  | succ k ih =>
    obtain ⟨hl, hacc⟩ := ih
    set st := sglangFaLoop c skip x v mu k
    set alpha := Real.exp (mu k - mu (k + 1))
    set ps := blk c skip x (fun _ => 1) (mu (k + 1)) k
    set o := blk c skip x v (mu (k + 1)) k
    set l' := ps + alpha * st.2
    have hos1 : osState c skip x (fun _ => 1) mu (k + 1) = l' := by
      simp only [osState, linRec] at hl ⊢
      rw [← hl]; ring
    have hosv : osState c skip x v mu (k + 1) = alpha * (st.1 * st.2) + o := by
      simp only [osState, linRec] at hacc ⊢
      rw [← hacc]
    change (if l' = 0 then (0, 0) else (st.1 * (alpha * st.2 * (1 / l')) + o * (1 / l'), l')).2 =
        osState c skip x (fun _ => 1) mu (k + 1) ∧
      (if l' = 0 then (0, 0) else (st.1 * (alpha * st.2 * (1 / l')) + o * (1 / l'), l')).1 *
        (if l' = 0 then (0, 0) else (st.1 * (alpha * st.2 * (1 / l')) + o * (1 / l'), l')).2 =
        osState c skip x v mu (k + 1)
    split_ifs with h0
    · have hps0 : ps = 0 := by
        have hp1 : 0 ≤ ps := blk_nonneg_one c skip x (mu (k + 1)) k
        have hp2 : 0 ≤ alpha * st.2 := by
          rw [hl, osState_closed]
          exact mul_nonneg (Real.exp_pos _).le
            (mul_nonneg (Real.exp_pos _).le (procSum_exp_nonneg c skip x k))
        linarith
      have hst2_0 : st.2 = 0 := by
        have ha : 0 < alpha := Real.exp_pos _
        have : alpha * st.2 = 0 := by linarith
        exact (mul_eq_zero.mp this).resolve_left ha.ne'
      have ho0 : o = 0 := blk_eq_zero_of_one_eq_zero c skip x v (mu (k + 1)) k hps0
      rw [hos1, hosv, h0, hst2_0, ho0]
      simp
    · rw [hos1, hosv]
      refine ⟨rfl, ?_⟩
      exact sglang_fa_step rfl h0

/-- **End-to-end multi-step correctness of `sglangFaLoop`**: under non-emptiness,
the normalized accumulator after `n` steps equals the exact global softmax over `ℝ`
with strictly positive denominator. -/
theorem sglangFaLoop_exact_pos (x v mu : ℕ → ℝ) (n : ℕ)
    (hne : ∃ k < n, ¬ skip k ∧ c k < c (k + 1)) :
    0 < (sglangFaLoop c skip x v mu n).2 ∧
      (sglangFaLoop c skip x v mu n).1 =
        procSum c skip (fun j => Real.exp (x j) * v j) n /
          procSum c skip (fun j => Real.exp (x j) * 1) n := by
  obtain ⟨hl, hacc⟩ := sglangFaLoop_inv c skip x v mu n
  have hpos := osState_denom_pos c skip x mu n hne
  have hpos' : 0 < (sglangFaLoop c skip x v mu n).2 := by rw [hl]; exact hpos
  refine ⟨hpos', ?_⟩
  have hdiv : (sglangFaLoop c skip x v mu n).1 =
      osState c skip x v mu n / osState c skip x (fun _ => 1) mu n := by
    rw [← hl, ← hacc, mul_div_cancel_right₀ _ hpos'.ne']
  rw [hdiv, online_softmax_exact]

/-- `n`-step normalized loop matching `v6e.ragged_mqa` (`maxtext_ragged_step`), with
per-block re-centring shift `mc k` and running shift `mu`. -/
def maxtextRaggedLoop (x v mc mu : ℕ → ℝ) : ℕ → ℝ × ℝ
  | 0 => (0, 0)
  | k + 1 =>
    let st := maxtextRaggedLoop x v mc mu k
    let alpha := Real.exp (mu k - mu (k + 1))
    let beta := Real.exp (mc k - mu (k + 1))
    let lc := blk c skip x (fun _ => 1) (mc k) k
    let oc := blk c skip x v (mc k) k
    let l' := alpha * st.2 + beta * lc
    if l' = 0 then (0, 0) else ((st.2 * alpha * st.1 + beta * oc) / l', l')

private theorem beta_mul_blk (x f : ℕ → ℝ) (mc mn : ℝ) (k : ℕ) :
    Real.exp (mc - mn) * blk c skip x f mc k = blk c skip x f mn k := by
  unfold blk
  split_ifs
  · simp
  · rw [mul_sum]
    refine sum_congr rfl fun j _ => ?_
    rw [← mul_assoc, recentre]

theorem maxtextRaggedLoop_inv (x v mc mu : ℕ → ℝ) (n : ℕ) :
    (maxtextRaggedLoop c skip x v mc mu n).2 = osState c skip x (fun _ => 1) mu n ∧
      (maxtextRaggedLoop c skip x v mc mu n).1 * (maxtextRaggedLoop c skip x v mc mu n).2 =
        osState c skip x v mu n := by
  induction n with
  | zero => simp [maxtextRaggedLoop, osState, linRec]
  | succ k ih =>
    obtain ⟨hl, hacc⟩ := ih
    set st := maxtextRaggedLoop c skip x v mc mu k
    set alpha := Real.exp (mu k - mu (k + 1))
    set beta := Real.exp (mc k - mu (k + 1))
    set lc := blk c skip x (fun _ => 1) (mc k) k
    set oc := blk c skip x v (mc k) k
    set l' := alpha * st.2 + beta * lc
    have hbl1 : beta * lc = blk c skip x (fun _ => 1) (mu (k + 1)) k :=
      beta_mul_blk c skip x (fun _ => 1) (mc k) (mu (k + 1)) k
    have hblv : beta * oc = blk c skip x v (mu (k + 1)) k :=
      beta_mul_blk c skip x v (mc k) (mu (k + 1)) k
    have hos1 : osState c skip x (fun _ => 1) mu (k + 1) = l' := by
      simp only [osState, linRec] at hl ⊢
      rw [← hl, ← hbl1]
    have hosv : osState c skip x v mu (k + 1) = alpha * (st.1 * st.2) + beta * oc := by
      simp only [osState, linRec] at hacc ⊢
      rw [← hacc, ← hblv]
    change (if l' = 0 then (0, 0) else ((st.2 * alpha * st.1 + beta * oc) / l', l')).2 =
        osState c skip x (fun _ => 1) mu (k + 1) ∧
      (if l' = 0 then (0, 0) else ((st.2 * alpha * st.1 + beta * oc) / l', l')).1 *
        (if l' = 0 then (0, 0) else ((st.2 * alpha * st.1 + beta * oc) / l', l')).2 =
        osState c skip x v mu (k + 1)
    split_ifs with h0
    · have hp1 : 0 ≤ alpha * st.2 := by
        rw [hl, osState_closed]
        exact mul_nonneg (Real.exp_pos _).le
          (mul_nonneg (Real.exp_pos _).le (procSum_exp_nonneg c skip x k))
      have hp2 : 0 ≤ beta * lc :=
        mul_nonneg (Real.exp_pos _).le (blk_nonneg_one c skip x (mc k) k)
      have hlc0 : lc = 0 := by
        have : beta * lc = 0 := by linarith
        exact (mul_eq_zero.mp this).resolve_left (Real.exp_pos _).ne'
      have hst2_0 : st.2 = 0 := by
        have : alpha * st.2 = 0 := by linarith
        exact (mul_eq_zero.mp this).resolve_left (Real.exp_pos _).ne'
      have hoc0 : oc = 0 := blk_eq_zero_of_one_eq_zero c skip x v (mc k) k hlc0
      rw [hos1, hosv, h0, hst2_0, hoc0]
      simp
    · rw [hos1, hosv]
      refine ⟨rfl, ?_⟩
      exact maxtext_ragged_step rfl h0

/-- **End-to-end multi-step correctness of `maxtextRaggedLoop`** with strictly positive
denominator under non-emptiness. -/
theorem maxtextRaggedLoop_exact_pos (x v mc mu : ℕ → ℝ) (n : ℕ)
    (hne : ∃ k < n, ¬ skip k ∧ c k < c (k + 1)) :
    0 < (maxtextRaggedLoop c skip x v mc mu n).2 ∧
      (maxtextRaggedLoop c skip x v mc mu n).1 =
        procSum c skip (fun j => Real.exp (x j) * v j) n /
          procSum c skip (fun j => Real.exp (x j) * 1) n := by
  obtain ⟨hl, hacc⟩ := maxtextRaggedLoop_inv c skip x v mc mu n
  have hpos := osState_denom_pos c skip x mu n hne
  have hpos' : 0 < (maxtextRaggedLoop c skip x v mc mu n).2 := by rw [hl]; exact hpos
  refine ⟨hpos', ?_⟩
  have hdiv : (maxtextRaggedLoop c skip x v mc mu n).1 =
      osState c skip x v mu n / osState c skip x (fun _ => 1) mu n := by
    rw [← hl, ← hacc, mul_div_cancel_right₀ _ hpos'.ne']
  rw [hdiv, online_softmax_exact]

/-! ## Base-2 (`exp2` + `lse2`) online softmax for TPU v6e EUP kernels -/

/-- Products of consecutive base-2 rescale factors telescope:
`∏ i ∈ Ico j n, 2^(mu i - mu (i+1)) = 2^(mu j - mu n)`. -/
theorem prod_exp2_telescope (mu : ℕ → ℝ) {j n : ℕ} (h : j ≤ n) :
    ∏ i ∈ Ico j n, (2 : ℝ) ^ (mu i - mu (i + 1)) = (2 : ℝ) ^ (mu j - mu n) := by
  have h2 : (0 : ℝ) < 2 := by norm_num
  induction n, h using Nat.le_induction with
  | base => simp
  | succ n hjn ih =>
    rw [prod_Ico_succ_top hjn, ih, ← Real.rpow_add h2]
    ring_nf

/-- Contribution of block `k` in base-2 exponential domain at shift `m`. -/
def blk2 (x f : ℕ → ℝ) (m : ℝ) (k : ℕ) : ℝ :=
  if skip k then 0 else ∑ j ∈ Ico (c k) (c (k + 1)), (2 : ℝ) ^ (x j - m) * f j

/-- Unnormalized base-2 online-softmax state (`v6e.exp2_online_softmax`). -/
def osState2 (x f mu : ℕ → ℝ) : ℕ → ℝ :=
  linRec (fun k => (2 : ℝ) ^ (mu k - mu (k + 1))) (fun k => blk2 c skip x f (mu (k + 1)) k) 0

/-- Closed form of base-2 online-softmax state. -/
theorem osState2_closed (x f mu : ℕ → ℝ) (n : ℕ) :
    osState2 c skip x f mu n =
      (2 : ℝ) ^ (-mu n) * procSum c skip (fun j => (2 : ℝ) ^ (x j) * f j) n := by
  have h2 : (0 : ℝ) < 2 := by norm_num
  rw [osState2, linRec_closed, mul_zero, zero_add, procSum, mul_sum]
  refine sum_congr rfl fun k hk => ?_
  rw [mem_range] at hk
  rw [prod_exp2_telescope mu (show k + 1 ≤ n by omega), blk2]
  split_ifs
  · simp
  · rw [mul_sum, mul_sum]
    refine sum_congr rfl fun j _ => ?_
    rw [← mul_assoc, ← mul_assoc, ← Real.rpow_add h2, ← Real.rpow_add h2]
    ring_nf

theorem procSum_exp2_pos (x : ℕ → ℝ) (n : ℕ)
    (hne : ∃ k < n, ¬ skip k ∧ c k < c (k + 1)) :
    0 < procSum c skip (fun j => (2 : ℝ) ^ (x j) * 1) n := by
  have h2 : (0 : ℝ) < 2 := by norm_num
  obtain ⟨k0, hk0, hns, hlt⟩ := hne
  unfold procSum
  refine sum_pos' (fun k _ => ?_) ⟨k0, mem_range.mpr hk0, ?_⟩
  · split_ifs
    · exact le_rfl
    · exact sum_nonneg fun j _ => mul_nonneg (Real.rpow_pos_of_pos h2 _).le zero_le_one
  · rw [if_neg hns]
    refine sum_pos (fun j _ => by simp [Real.rpow_pos_of_pos h2]) ⟨c k0, mem_Ico.mpr ⟨le_rfl, hlt⟩⟩

/-- **Base-2 online-softmax denominator is strictly positive** under non-emptiness. -/
theorem osState2_denom_pos (x mu : ℕ → ℝ) (n : ℕ)
    (hne : ∃ k < n, ¬ skip k ∧ c k < c (k + 1)) :
    0 < osState2 c skip x (fun _ => 1) mu n := by
  rw [osState2_closed]
  exact mul_pos (Real.rpow_pos_of_pos (by norm_num) _) (procSum_exp2_pos c skip x n hne)

/-- **Base-2 online softmax exactness** (matching `v6e.exp2_online_softmax`). -/
theorem online_exp2_softmax_exact (x v mu : ℕ → ℝ) (n : ℕ) :
    osState2 c skip x v mu n / osState2 c skip x (fun _ => 1) mu n =
      procSum c skip (fun j => (2 : ℝ) ^ (x j) * v j) n /
        procSum c skip (fun j => (2 : ℝ) ^ (x j) * 1) n := by
  have hpos : (2 : ℝ) ^ (-mu n) ≠ 0 := (Real.rpow_pos_of_pos (by norm_num) _).ne'
  rw [osState2_closed, osState2_closed, mul_div_mul_left _ _ hpos]

/-- **Non-vacuous base-2 online softmax exactness** with strictly positive denominators. -/
theorem online_exp2_softmax_exact_pos (x v mu : ℕ → ℝ) (n : ℕ)
    (hne : ∃ k < n, ¬ skip k ∧ c k < c (k + 1)) :
    0 < osState2 c skip x (fun _ => 1) mu n ∧
      0 < procSum c skip (fun j => (2 : ℝ) ^ (x j) * 1) n ∧
      osState2 c skip x v mu n / osState2 c skip x (fun _ => 1) mu n =
        procSum c skip (fun j => (2 : ℝ) ^ (x j) * v j) n /
          procSum c skip (fun j => (2 : ℝ) ^ (x j) * 1) n :=
  ⟨osState2_denom_pos c skip x mu n hne,
   procSum_exp2_pos c skip x n hne,
   online_exp2_softmax_exact c skip x v mu n⟩

/-- Base-2 log-sum-exp specification `log₂(∑_{processed} 2^(x j))`. -/
def lse2 (x : ℕ → ℝ) (n : ℕ) : ℝ :=
  Real.logb 2 (procSum c skip (fun j => (2 : ℝ) ^ (x j) * 1) n)

/-- **Exact base-2 log-sum-exp output** (`lse_ref = m_scr + log2(lv)` in `v6e.exp2_online_softmax`). -/
theorem lse2_exact (x mu : ℕ → ℝ) (n : ℕ)
    (hne : ∃ k < n, ¬ skip k ∧ c k < c (k + 1)) :
    mu n + Real.logb 2 (osState2 c skip x (fun _ => 1) mu n) = lse2 c skip x n := by
  have hP : 0 < procSum c skip (fun j => (2 : ℝ) ^ (x j) * 1) n :=
    procSum_exp2_pos c skip x n hne
  have h2ne : (2 : ℝ) ^ (-mu n) ≠ 0 := (Real.rpow_pos_of_pos (by norm_num) _).ne'
  rw [osState2_closed, Real.logb_mul h2ne hP.ne',
    Real.logb_rpow (by norm_num : (0 : ℝ) < 2) (by norm_num : (2 : ℝ) ≠ 1)]
  unfold lse2
  ring

end PallasLean

end
