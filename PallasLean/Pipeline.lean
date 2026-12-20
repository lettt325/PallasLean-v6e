import Mathlib

/-!
# Pallas TPU pipeline semantics for outputs

The grid runs sequentially on one TensorCore (`arbitrary` dims; `parallel`
dims are split across cores, handled by the frontend's disjointness check).
Each output has one VMEM buffer per block. Pallas does **not** load an output
block from HBM when the block index changes; it only writes the buffer back
when the index changes or the grid ends.

`sim` is that rule, for the scalar contents of one output's blocks.
-/

namespace PallasLean.Pipeline

variable {α : Type*}

/-- Pipeline state after some steps: the open block, its buffer, and HBM. -/
structure St (α : Type*) where
  cur : ℕ
  buf : α
  hbm : ℕ → α

/-- One grid step `t` with output block `ob t`. On a block change the old
buffer is written back and the new one starts from `garbage` (it is not read
from HBM). `body t first buf` returns the new buffer contents. -/
def step (ob : ℕ → ℕ) (garbage : α) (body : ℕ → Bool → α → α) (s : St α) (t : ℕ) : St α :=
  if ob t = s.cur then { s with buf := body t false s.buf }
  else { cur := ob t, buf := body t true garbage, hbm := Function.update s.hbm s.cur s.buf }

/-- Run steps `1..n` after step `0` opened block `ob 0`. -/
def run (ob : ℕ → ℕ) (garbage : α) (body : ℕ → Bool → α → α) (hbm0 : ℕ → α) : ℕ → St α
  | 0 => { cur := ob 0, buf := body 0 true garbage, hbm := hbm0 }
  | n + 1 => step ob garbage body (run ob garbage body hbm0 n) (n + 1)

/-- HBM after the final write-back. -/
def final (ob : ℕ → ℕ) (garbage : α) (body : ℕ → Bool → α → α) (hbm0 : ℕ → α) (n : ℕ) : ℕ → α :=
  let s := run ob garbage body hbm0 n
  Function.update s.hbm s.cur s.buf

/-- Scatter spec: block `b` holds the value of the last step `t <= n` with
`ob t = b`, or keeps its initial value (needs `input_output_aliases`). -/
def lastWrite (ob : ℕ → ℕ) (val : ℕ → α) (hbm0 : ℕ → α) : ℕ → ℕ → α
  | 0, b => if ob 0 = b then val 0 else hbm0 b
  | n + 1, b => if ob (n + 1) = b then val (n + 1) else lastWrite ob val hbm0 n b

theorem run_cur (ob : ℕ → ℕ) (g : α) (body : ℕ → Bool → α → α) (h0 : ℕ → α) :
    ∀ n, (run ob g body h0 n).cur = ob n
  | 0 => rfl
  | n + 1 => by
    simp only [run, step]; split_ifs with h
    · exact h.symm
    · rfl

theorem lastWrite_last (ob : ℕ → ℕ) (val : ℕ → α) (h0 : ℕ → α) (n : ℕ) :
    lastWrite ob val h0 n (ob n) = val n := by cases n <;> simp [lastWrite]

/-- **Full-overwrite kernels are scatters.** If the body ignores the buffer
(`kv_page_write`: `out_ref[...] = pages_ref[...]`), the final HBM is
last-write-wins for any index sequence, duplicates and revisits included. -/
theorem overwrite_is_scatter (ob : ℕ → ℕ) (g : α) (val : ℕ → α) (h0 : ℕ → α) (n : ℕ) :
    final ob g (fun t _ _ => val t) h0 n = lastWrite ob val h0 n := by
  -- invariant: buffer holds `val n`; HBM matches the spec off the open block.
  have inv : ∀ n, (run ob g (fun t _ _ => val t) h0 n).buf = val n ∧
      ∀ b, b ≠ ob n → (run ob g (fun t _ _ => val t) h0 n).hbm b = lastWrite ob val h0 n b := by
    intro n
    induction n with
    | zero => exact ⟨rfl, fun b hb => by simp [run, lastWrite, Ne.symm hb]⟩
    | succ n ih =>
      obtain ⟨hbuf, hhbm⟩ := ih
      have hc := run_cur ob g (fun t _ _ => val t) h0 n
      simp only [run, step, hc]
      split_ifs with h
      · refine ⟨rfl, fun b hb => ?_⟩
        simp only [lastWrite, Ne.symm hb, ↓reduceIte]
        exact hhbm b (by rw [← h]; exact hb)
      · refine ⟨rfl, fun b hb => ?_⟩
        simp only [lastWrite, Ne.symm hb, ↓reduceIte]
        by_cases hbn : b = ob n
        · subst hbn; rw [Function.update_self, hbuf, lastWrite_last]
        · rw [Function.update_of_ne hbn]; exact hhbm b hbn
  funext b
  obtain ⟨hbuf, hhbm⟩ := inv n
  have hc := run_cur ob g (fun t _ _ => val t) h0 n
  simp only [final, hc]
  by_cases hb : b = ob n
  · subst hb; rw [Function.update_self, hbuf, lastWrite_last]
  · rw [Function.update_of_ne hb]; exact hhbm b hb

/-- **Accumulators need contiguous visits.** Counter-model: output block `0`
is visited at steps `0` and `2` with block `1` in between. Each visit adds one;
the spec is `2`, the pipeline writes `1` because the second visit restarts from
the (here zero) garbage buffer instead of reloading HBM. -/
theorem noncontiguous_accumulator_loses :
    let ob : ℕ → ℕ := fun t => if t = 1 then 1 else 0
    let body : ℕ → Bool → ℕ → ℕ := fun _ first buf => (if first then 0 else buf) + 1
    final ob 0 body (fun _ => 0) 2 0 = 1 := by
  decide

/-- **Contiguous single-block accumulation is sound.** When every step `t`
targets the same output block `b`, the VMEM buffer never flushes mid-run or
restarts from `garbage`, and each step `n + 1` updates the existing VMEM buffer
in place via `body (n + 1) false`. -/
theorem same_block_step (b : ℕ) (g : α) (body : ℕ → Bool → α → α) (h0 : ℕ → α) (n : ℕ) :
    (run (fun _ => b) g body h0 (n + 1)).buf =
      body (n + 1) false (run (fun _ => b) g body h0 n).buf := by
  have hc := run_cur (fun _ => b) g body h0 n
  simp [run, step, hc]

/-! ## Dynamic schedule semantics (`List ℕ`), including empty `0`-step grids -/

/-- Run remaining scheduled output blocks `rest` starting at step index `t`. -/
def runListFrom (g : α) (body : ℕ → Bool → α → α) : ℕ → St α → List ℕ → St α
  | _, s, [] => s
  | t, s, b :: bs =>
    let s' :=
      if b = s.cur then { s with buf := body t false s.buf }
      else { cur := b, buf := body t true g, hbm := Function.update s.hbm s.cur s.buf }
    runListFrom g body (t + 1) s' bs

/-- Execute a finite (possibly empty!) dynamic grid schedule `sched`.
Returning `none` for `sched = []` accurately captures 0-step dynamic grids
(e.g., `num_active = 0` in `gmm_fn` when `group_sizes = [0, 0, 0, 0]`). -/
def runList (g : α) (body : ℕ → Bool → α → α) (hbm0 : ℕ → α) : List ℕ → Option (St α)
  | [] => none
  | b :: bs => some (runListFrom g body 1 { cur := b, buf := body 0 true g, hbm := hbm0 } bs)

/-- Final HBM state after a finite (possibly empty) dynamic grid schedule `sched`. -/
def finalList (g : α) (body : ℕ → Bool → α → α) (hbm0 : ℕ → α) (sched : List ℕ) : ℕ → α :=
  match runList g body hbm0 sched with
  | none => hbm0
  | some s => Function.update s.hbm s.cur s.buf

/-- **Empty dynamic grids preserve HBM unchanged.** -/
@[simp]
theorem finalList_nil (g : α) (body : ℕ → Bool → α → α) (hbm0 : ℕ → α) :
    finalList g body hbm0 [] = hbm0 := rfl

/-- Last-write-wins scatter specification over a finite list schedule, starting at step `t`. -/
def lastWriteListFrom (val : ℕ → α) : ℕ → (ℕ → α) → List ℕ → ℕ → α
  | _, h, [] => h
  | t, h, b :: bs => lastWriteListFrom val (t + 1) (Function.update h b (val t)) bs

/-- Last-write-wins scatter specification over a finite (possibly empty) schedule. -/
def lastWriteList (val : ℕ → α) (hbm0 : ℕ → α) (sched : List ℕ) : ℕ → α :=
  lastWriteListFrom val 0 hbm0 sched

private theorem overwrite_inv_from (g : α) (val : ℕ → α) :
    ∀ (bs : List ℕ) (t : ℕ) (s : St α),
      s.buf = val (t - 1) →
      let s' := runListFrom g (fun k _ _ => val k) t s bs
      Function.update s'.hbm s'.cur s'.buf =
        lastWriteListFrom val t (Function.update s.hbm s.cur s.buf) bs
  | [], t, s, _ => by simp [runListFrom, lastWriteListFrom]
  | b :: bs, t, s, _ => by
    simp only [runListFrom, lastWriteListFrom]
    split_ifs with hb
    · subst hb
      have ih := overwrite_inv_from g val bs (t + 1) { s with buf := val t } (by simp)
      simpa [Function.update_idem] using ih
    · have ih := overwrite_inv_from g val bs (t + 1)
        { cur := b, buf := val t, hbm := Function.update s.hbm s.cur s.buf } (by simp)
      simpa using ih

/-- **Full-overwrite dynamic schedules satisfy last-write-wins scatter semantics**
for every finite schedule `sched`, including `sched = []`, duplicates, and revisits. -/
theorem overwrite_is_scatter_list (g : α) (val : ℕ → α) (hbm0 : ℕ → α) (sched : List ℕ) :
    finalList g (fun t _ _ => val t) hbm0 sched = lastWriteList val hbm0 sched := by
  cases sched with
  | nil => simp [finalList, runList, lastWriteList, lastWriteListFrom]
  | cons b bs =>
    simp only [finalList, runList, lastWriteList, lastWriteListFrom]
    exact overwrite_inv_from g val bs 1 { cur := b, buf := val 0, hbm := hbm0 } rfl

/-- Accumulate `k` consecutive in-place updates on an open buffer starting at step `t`. -/
def accumSteps (body : ℕ → Bool → α → α) : ℕ → α → ℕ → α
  | _, buf, 0 => buf
  | t, buf, k + 1 => accumSteps body (t + 1) (body t false buf) k

theorem runListFrom_replicate_same (g : α) (body : ℕ → Bool → α → α) :
    ∀ (k t : ℕ) (s : St α),
      runListFrom g body t s (List.replicate k s.cur) =
        { s with buf := accumSteps body t s.buf k }
  | 0, _, _ => rfl
  | k + 1, t, s => by
    simp only [List.replicate_succ, runListFrom, ↓reduceIte, accumSteps]
    exact runListFrom_replicate_same g body k (t + 1) { s with buf := body t false s.buf }

theorem runListFrom_append (g : α) (body : ℕ → Bool → α → α) :
    ∀ (xs ys : List ℕ) (t : ℕ) (s : St α),
      runListFrom g body t s (xs ++ ys) =
        runListFrom g body (t + xs.length) (runListFrom g body t s xs) ys
  | [], ys, t, s => by simp [runListFrom]
  | x :: xs, ys, t, s => by
    simp only [List.cons_append, List.length_cons, runListFrom]
    have h := runListFrom_append g body xs ys (t + 1)
      (if x = s.cur then { s with buf := body t false s.buf }
       else { cur := x, buf := body t true g, hbm := Function.update s.hbm s.cur s.buf })
    have hidx : t + 1 + xs.length = t + (xs.length + 1) := by omega
    rw [hidx] at h
    exact h

/-- **Two-run contiguous accumulation.** When a schedule visits block `b1` for
`k1 + 1` contiguous steps and then block `b2 ≠ b1` for `k2 + 1` contiguous steps,
each block retains its full contiguous accumulation with no mid-run garbage restart. -/
theorem two_contiguous_runs_accumulate (g : α) (body : ℕ → Bool → α → α) (hbm0 : ℕ → α)
    {b1 b2 : ℕ} (hne : b1 ≠ b2) (k1 k2 : ℕ) :
    let sched := List.replicate (k1 + 1) b1 ++ List.replicate (k2 + 1) b2
    let v1 := accumSteps body 1 (body 0 true g) k1
    let v2 := accumSteps body (k1 + 2) (body (k1 + 1) true g) k2
    finalList g body hbm0 sched = Function.update (Function.update hbm0 b1 v1) b2 v2 := by
  simp only [finalList, runList, List.replicate_succ, List.cons_append,
    runListFrom_append, List.length_replicate]
  have h1 := runListFrom_replicate_same g body k1 1 { cur := b1, buf := body 0 true g, hbm := hbm0 }
  simp only at h1
  rw [h1]
  simp only [runListFrom, Ne.symm hne, ↓reduceIte]
  have h2 := runListFrom_replicate_same g body k2 (1 + k1 + 1)
    { cur := b2, buf := body (1 + k1) true g,
      hbm := Function.update hbm0 b1 (accumSteps body 1 (body 0 true g) k1) }
  simp only at h2
  have heq1 : 1 + k1 + 1 = k1 + 2 := by omega
  have heq2 : 1 + k1 = k1 + 1 := by omega
  rw [heq1, heq2] at h2 ⊢
  rw [h2]

/-- Expand a run-length encoded schedule `[(b1, len1), (b2, len2), ...]` into flat block indices. -/
def expandRuns (runs : List (ℕ × ℕ)) : List ℕ :=
  runs.flatMap (fun p => List.replicate p.2 p.1)

/-- Expected HBM after running pairwise-distinct contiguous positive-length runs. -/
def multiRunSpec (g : α) (body : ℕ → Bool → α → α) :
    ℕ → (ℕ → α) → List (ℕ × ℕ) → ℕ → α
  | _, h, [] => h
  | t, h, (b, len) :: rs =>
    match len with
    | 0 => multiRunSpec g body t h rs
    | k + 1 =>
      let v := accumSteps body (t + 1) (body t true g) k
      multiRunSpec g body (t + k + 1) (Function.update h b v) rs

private theorem runListFrom_multiRun_aux (g : α) (body : ℕ → Bool → α → α) :
    ∀ (rs : List (ℕ × ℕ)) (t : ℕ) (s : St α),
      (∀ p ∈ rs, p.1 ≠ s.cur) →
      (rs.map Prod.fst).Nodup →
      let s' := runListFrom g body t s (expandRuns rs)
      Function.update s'.hbm s'.cur s'.buf =
        multiRunSpec g body t (Function.update s.hbm s.cur s.buf) rs
  | [], _, s, _, _ => by simp [expandRuns, runListFrom, multiRunSpec]
  | (b, 0) :: rs, t, s, hne, hnd => by
    simp only [expandRuns, List.flatMap_cons, List.replicate_zero, List.nil_append, multiRunSpec]
    exact runListFrom_multiRun_aux g body rs t s
      (fun p hp => hne p (List.mem_cons_of_mem _ hp)) (List.Nodup.of_cons hnd)
  | (b, k + 1) :: rs, t, s, hne, hnd => by
    have hbc : b ≠ s.cur := hne (b, k + 1) (List.mem_cons_self ..)
    have hnd_cons := List.nodup_cons.mp hnd
    have hrest_ne_b : ∀ p ∈ rs, p.1 ≠ b := fun p hp hpb =>
      hnd_cons.1 (List.mem_map.mpr ⟨p, hp, hpb⟩)
    simp only [expandRuns, List.flatMap_cons, List.replicate_succ, List.cons_append,
      runListFrom, hbc, ↓reduceIte, runListFrom_append, List.length_replicate, multiRunSpec]
    have hrep := runListFrom_replicate_same g body k (t + 1)
      { cur := b, buf := body t true g, hbm := Function.update s.hbm s.cur s.buf }
    simp only at hrep
    rw [hrep]
    have hstep := runListFrom_multiRun_aux g body rs (t + 1 + k)
      { cur := b, buf := accumSteps body (t + 1) (body t true g) k,
        hbm := Function.update s.hbm s.cur s.buf }
      hrest_ne_b hnd_cons.2
    have hidx : t + 1 + k = t + k + 1 := by omega
    rw [hidx] at hstep ⊢
    exact hstep

/-- **Multi-run contiguous accumulation theorem.**
For any run-length schedule with pairwise-distinct block IDs (including empty runs
of length `0`), `finalList` writes every positive-length block's full contiguous
accumulation into HBM without cross-block corruption or mid-run garbage restarts. -/
theorem multi_contiguous_runs_accumulate (g : α) (body : ℕ → Bool → α → α) (hbm0 : ℕ → α)
    (rs : List (ℕ × ℕ)) (hnd : (rs.map Prod.fst).Nodup) :
    finalList g body hbm0 (expandRuns rs) = multiRunSpec g body 0 hbm0 rs := by
  induction rs generalizing hbm0 with
  | nil => simp [expandRuns, finalList, runList, multiRunSpec]
  | cons p rs ih =>
    rcases p with ⟨b, len⟩
    cases len with
    | zero =>
      simp only [expandRuns, List.flatMap_cons, List.replicate_zero, List.nil_append, multiRunSpec]
      exact ih hbm0 (List.Nodup.of_cons hnd)
    | succ k =>
      have hnd_cons := List.nodup_cons.mp hnd
      have hrest_ne_b : ∀ q ∈ rs, q.1 ≠ b := fun q hq hqb =>
        hnd_cons.1 (List.mem_map.mpr ⟨q, hq, hqb⟩)
      simp only [expandRuns, List.flatMap_cons, List.replicate_succ, List.cons_append,
        finalList, runList, runListFrom_append, List.length_replicate, multiRunSpec]
      have hrep := runListFrom_replicate_same g body k 1
        { cur := b, buf := body 0 true g, hbm := hbm0 }
      simp only at hrep
      rw [hrep]
      have hstep := runListFrom_multiRun_aux g body rs (1 + k)
        { cur := b, buf := accumSteps body 1 (body 0 true g) k, hbm := hbm0 }
        hrest_ne_b hnd_cons.2
      have hidx : 1 + k = 0 + k + 1 := by omega
      rw [hidx] at hstep ⊢
      exact hstep

end PallasLean.Pipeline
