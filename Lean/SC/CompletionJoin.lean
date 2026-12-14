import SC.Examples
import SC.Delivery
import SC.ExploreRuns

namespace SC.Examples
namespace CompletionJoin

-- Theorems 3 and 4 (Eshuis 2009, Sect. 5.3), even with external inputs.
-- The first step on e enables the completion tc. It raises i, which takes
-- ti into the source of cf. C12 follows trigger chains and completion
-- chains but misses this trigger after a completion (Sect. 4.2).
def te := tr "te" "a0" "e" "a1"
def tc : Transition := ⟨"tc", ["a1"], ["a2"], none, ["i"]⟩
def tf := tr "tf" "b0" "f" "b1"
def be := tr "be" "b1" "e" "b2"
def ti := tr "ti" "c0" "i" "c1"
def cf := tr "cf" "c1" "f" "c2"
def join : Transition := ⟨"join", ["a2", "b1", "c1"], ["x1"], some "g", []⟩

def chart : Chart :=
  ⟨orState "__root__" "P" [andState "P" [
      orState "A" "a0" [leaf "a0", leaf "a1", leaf "a2"],
      orState "B" "b0" [leaf "b0", leaf "b1", leaf "b2"],
      orState "C" "c0" [leaf "c0", leaf "c1", leaf "c2"]], leaf "x1"],
    [te, tc, tf, be, ti, cf, join]⟩

theorem wellFormed : IsStatechart chart := by decide

theorem constraints : ConstraintsC2C12 chart :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel,
    by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel,
    by decide +kernel, by decide +kernel, by decide +kernel⟩

theorem strict : C6Strict chart := by decide +kernel

-- e must precede f according to C12. Neither order works.
theorem precedence : Prec chart (fun _ => True) "e" "f" ∧ ¬ Prec chart (fun _ => True) "f" "e" :=
  ⟨by decide +kernel, by decide +kernel⟩

-- Theorem 8 also requires C16. Here tc triggers ti.
theorem outside_c16 : ¬ C16 chart := by
  intro c16
  exact C16.not_triggers chart c16 constraints.2.2.1 (tc := tc) (t := ti)
    (by decide) (by decide) (by decide) (by decide)

theorem generated_inputs : ∀ e ∈ internalEvents chart, e ∈ events chart := by decide

-- In a single-event run, e after f leaves b1. If f comes after e, the
-- completion and the reaction to i have already run, so f leaves c1.
private def Inv (v : Valuation) : Prop :=
  "x1" ∉ v.config ∧
  ("f" ∈ v.input → "a1" ∉ v.config ∧ "e" ∉ v.input ∧ "i" ∉ v.input) ∧
  ("a1" ∈ v.config → "b1" ∉ v.config) ∧
  ("a2" ∈ v.config → "c0" ∈ v.config → "i" ∈ v.input) ∧
  ("a2" ∈ v.config → "b1" ∈ v.config → "c0" ∉ v.config ∧ "c1" ∉ v.config)

private theorem preserve {v : Valuation} {step : List Transition} (inv : Inv v)
    (h : IsStep chart .statemate v.config v.input step) : Inv (statemateNext chart v step) := by
  obtain ⟨out, onlyF, ab, ac, abc⟩ := inv
  have enabled := h.1
  -- A state is either retained or entered by its only incoming transition.
  have entry {s : String} (t : Transition)
      (all : ∀ u ∈ chart.transitions, s ∈ entered chart.root u → u = t)
      (hs : s ∈ nextConfig chart.root v.config step) :
      (s ∈ v.config ∧ ∀ u ∈ step, ¬ InScope chart.root u s) ∨ t ∈ step := by
    rcases mem_nextConfig.mp hs with old | ⟨u, hu, he⟩
    · exact Or.inl old
    · exact Or.inr (all u (enabled u hu).1 he ▸ hu)
  have c0 (hc : "c0" ∈ nextConfig chart.root v.config step) :
      "c0" ∈ v.config ∧ ∀ u ∈ step, ¬ InScope chart.root u "c0" := by
    have none : ∀ u ∈ chart.transitions, "c0" ∉ entered chart.root u := by decide +kernel
    rcases mem_nextConfig.mp hc with old | ⟨u, hu, he⟩
    · exact old
    · exact absurd he (none u (enabled u hu).1)
  have e (he : te ∈ step) := (enabled te he).2.2 "e" rfl
  have f (hf : tf ∈ step) := (enabled tf hf).2.2 "f" rfl
  have a1 (hc : tc ∈ step) := (enabled tc hc).2.1 "a1" (by decide)
  have noJoin (hj : join ∈ step) : False := by
    have src := (enabled join hj).2.1
    exact (abc (src "a2" (by decide)) (src "b1" (by decide))).2 (src "c1" (by decide))
  simp only [Inv, statemateNext]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro hx
    exact (entry join (by decide +kernel) hx).elim (fun h => out h.1) noJoin
  · intro hf
    obtain ⟨u, hu, he⟩ := mem_generatedEvents.mp hf
    have none : ∀ t ∈ chart.transitions, "f" ∉ t.generated := by decide
    exact absurd he (none u (enabled u hu).1)
  · intro ha hb
    rcases entry te (by decide +kernel) ha with old | he <;>
      rcases entry tf (by decide +kernel) hb with prev | hf
    · exact ab old.1 prev.1
    · exact (onlyF (f hf)).1 old.1
    · have hen : Enabled chart v.config v.input be := by
        simp [Enabled, Relevant, be, tr, prev.1, e he, chart]
      exact h.must_exit hen (by decide) (by decide +kernel) prev.2
    · exact (onlyF (f hf)).2.1 (e he)
  · intro ha hc
    rcases entry tc (by decide +kernel) ha with old | ht
    · obtain ⟨prev, stay⟩ := c0 hc
      have hen : Enabled chart v.config v.input ti := by
        simp [Enabled, Relevant, ti, tr, prev, ac old.1 prev, chart]
      exact (h.must_exit hen (by decide) (by decide +kernel) stay).elim
    · exact mem_generatedEvents.mpr ⟨tc, ht, by decide⟩
  · intro ha hb
    rcases entry tf (by decide +kernel) hb with prev | hf <;>
      rcases entry tc (by decide +kernel) ha with old | ht
    · have hc := abc old.1 prev.1
      refine ⟨fun h => hc.1 (c0 h).1, fun hc1 => ?_⟩
      rcases entry ti (by decide +kernel) hc1 with retained | hi
      · exact hc.2 retained.1
      · exact hc.1 ((enabled ti hi).2.1 "c0" (by decide))
    · exact (ab (a1 ht) prev.1).elim
    · have noI := (onlyF (f hf)).2.2
      refine ⟨fun h => noI (ac old.1 (c0 h).1), fun hc1 => ?_⟩
      rcases entry ti (by decide +kernel) hc1 with retained | hi
      · have hen : Enabled chart v.config v.input cf := by
          simp [Enabled, Relevant, cf, tr, retained.1, f hf, chart]
        exact h.must_exit hen (by decide) (by decide +kernel) retained.2
      · exact noI ((enabled ti hi).2.2 "i" rfl)
    · exact ((onlyF (f hf)).1 (a1 ht)).elim

private theorem move {v w : Valuation} (inv : Inv v) (h : SingleEventMove chart v w) : Inv w := by
  cases h with
  | step _ _ _ hs => exact preserve inv hs
  | event c event stable =>
    obtain ⟨out, _, ab, ac, abc⟩ := inv
    refine ⟨out, ?_, ab, fun ha hc => absurd (ac ha hc) (by simp), abc⟩
    intro hf
    have eq : "f" = event := List.mem_singleton.mp hf
    subst event
    refine ⟨fun ha => stable.2 tc (by decide) ?_, by simp, by simp⟩
    simp [Enabled, Relevant, tc, ha, chart]

private theorem initial : Inv ⟨chart.initial, []⟩ := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> decide

private theorem chain {v w : Valuation} (h : Relation.TransGen (SingleEventLeadsto chart) v w)
    (inv : Inv v) : Inv w := by
  have one {a b : Valuation} (hs : SingleEventLeadsto chart a b) (ha : Inv a) : Inv b := by
    have path := hs.2.2
    clear hs
    induction path with
    | single _ _ hm => exact move ha hm
    | cons _ _ _ hm _ _ ih => exact ih (move ha hm)
  induction h with
  | single hs => exact one hs inv
  | tail _ hs ih => exact one hs ih

private def first := nextConfig chart.root chart.initial [te, tf]
private def second := nextConfig chart.root first [tc]
def ready := nextConfig chart.root second [ti]

theorem simultaneous : StatemateOutcome chart chart.initial ["e", "f"] ready := by
  refine ⟨[[te, tf], [tc], [ti]], ?_⟩
  refine StatemateSuperstep.step _ [te, tf] _ _ (by decide) (by decide +kernel) ?_
  refine StatemateSuperstep.step _ [tc] _ _ (by decide) (by decide +kernel) ?_
  refine StatemateSuperstep.step _ [ti] _ _ (by decide) (by decide +kernel) ?_
  exact StatemateSuperstep.stable _ (by decide)

/-- No finite sequence of single-event reactions enables the join,
even with internal or unknown events. This uses only state membership. -/
theorem join_not_relevant {v : Valuation}
    (h : Relation.TransGen (SingleEventLeadsto chart) ⟨chart.initial, []⟩ v) :
    ¬ Relevant v.config join := by
  intro src
  have block := (chain h initial).2.2.2.2
  exact (block (src "a2" (by decide)) (src "b1" (by decide))).2 (src "c1" (by decide))

theorem cannot_serialize : ¬ Relation.TransGen (SingleEventLeadsto chart)
    ⟨chart.initial, []⟩ ⟨ready, []⟩ :=
  fun h => join_not_relevant h (by decide)

-- With the join, one state suffices to observe the difference.
private def done := nextConfig chart.root ready [join]

def witness : Nat → Valuation
  | 0 => ⟨chart.initial, []⟩
  | 1 => ⟨chart.initial, ["e", "f"]⟩
  | 2 => ⟨first, []⟩
  | 3 => ⟨second, ["i"]⟩
  | 4 => ⟨ready, []⟩
  | 5 => ⟨ready, ["g"]⟩
  | n + 6 => idleTail "g" done n

private theorem witness_move (n : Nat) : StatemateMove chart (witness n) (witness (n + 1)) := by
  match n with
  | 0 => exact .event _ ["e", "f"] (by decide) (by decide)
  | 1 => exact .step (witness 1) [te, tf] (by decide) (by decide +kernel)
  | 2 => exact .step (witness 2) [tc] (by decide) (by decide +kernel)
  | 3 => exact .step (witness 3) [ti] (by decide) (by decide +kernel)
  | 4 => exact .event _ ["g"] (by decide) (by decide)
  | 5 => exact .step (witness 5) [join] (by decide) (by decide +kernel)
  | n + 6 => exact idleTail_move (by decide) (by decide) (by decide) n

theorem witness_isRun : IsRun (statemateExternalSTS chart) witness := by
  refine ⟨rfl, fun n => ⟨witness_move n, ?_⟩⟩
  match n with
  | 0 | 1 | 2 | 3 | 4 | 5 => decide +kernel
  | n + 6 =>
    intro _
    rw [show n + 6 + 1 = n + 1 + 6 by omega, witness, idleTail]
    split <;> decide

theorem witness_inputs (n : Nat) :
    (witness n).input.Nodup ∧ ∀ e ∈ (witness n).input, e ∈ events chart := by
  match n with
  | 0 | 1 | 2 | 3 | 4 | 5 => decide
  | n + 6 =>
    rw [witness, idleTail]
    split <;> decide

-- The single-event system has runs. The join cannot fire initially.
theorem singleEvent_run :
    IsRun (singleEventExternalSTS chart) (idleTail "g" chart.initial) := by
  refine ⟨rfl, fun n => ?_⟩
  show ExternalMove chart _ _ _ _
  unfold idleTail
  by_cases h : n % 2 = 0
  · rw [ite_eq_left h, ite_eq_right (by omega)]
    exact ⟨SingleEventMove.event _ _ (by decide), fun _ => by decide⟩
  · rw [ite_eq_right h, ite_eq_left (by omega)]
    have hm := SingleEventMove.step (chart := chart) ⟨chart.initial, ["g"]⟩ []
      (by decide) (by decide +kernel)
    rw [show statemateNext chart ⟨chart.initial, ["g"]⟩ [] = ⟨chart.initial, []⟩ by decide] at hm
    exact ⟨hm, fun _ => by decide⟩

theorem singleEvent_never {π : Nat → Valuation} (h : IsRun (singleEventExternalSTS chart) π)
    (n : Nat) : "x1" ∉ (π n).config := by
  suffices Inv (π n) from this.1
  induction n with
  | zero =>
    have h0 : π 0 = ⟨chart.initial, []⟩ := h.1
    rw [h0]
    exact initial
  | succ n ih => exact move ih (h.2 n).1

open Explore

private def observation : Comparison → Option (String × Nat × Nat)
  | .different s trace vs => some (s, trace.length, vs.length)
  | _ => none

-- Use the computed result to talk about the paper's runs. There is no
-- restriction to a fixed number of arrivals or to the three trigger names.
theorem shortest :
    (∃ π, IsRun (statemateExternalSTS chart) π ∧ InState (π 6) "x1") ∧
    (∀ π, IsRun (statemateExternalSTS chart) π → ∀ n, InState (π n) "x1" → 6 ≤ n) ∧
    ¬ (∃ π, IsRun (singleEventExternalSTS chart) π ∧ ∃ n, InState (π n) "x1") := by
  have spec := compareDelivery_correct chart chart.externalTriggers defaultFuel
  have result : observation (compareDelivery chart) = some ("x1", 6, 28) := by decide +kernel
  cases eq : compareDelivery chart <;> rw [eq] at result spec
  case agree | unknown => contradiction
  case different s trace vs =>
    simp only [observation, Option.some.injEq, Prod.mk.injEq] at result
    obtain ⟨rfl, len, _⟩ := result
    obtain ⟨⟨v, replay, hit⟩, closed, _, min⟩ := spec
    have never : ¬ (Model.mk chart .singleEvent chart.externalTriggers).Activates "x1" := by
      rintro ⟨n, w, path, active⟩
      exact closed.excludes n ⟨_, path, List.contains_iff_mem.mpr active⟩
    refine ⟨?_, ?_, fun h => never ((Model.activates_iff_run wellFormed
      Model.covers_externalTriggers).mpr h)⟩
    · obtain ⟨π, run, hv⟩ := (Model.replay_sound replay).run wellFormed
      exact ⟨π, run, by rw [← len, hv]; exact hit⟩
    · intro π run n active
      obtain ⟨k, le, w, path, cfg⟩ := Model.of_run (m := ⟨chart, .statemate,
        chart.externalTriggers⟩) wellFormed Model.covers_externalTriggers run n
      rw [← len]
      exact Nat.le_trans (min k w path "x1" (by rw [← cfg]; exact active) never) le

end CompletionJoin

open CompletionJoin in
theorem theorem3External_statement_false : ¬ theorem3External_statement := by
  intro h
  exact cannot_serialize (h chart chart.initial ["e", "f"] ready wellFormed constraints strict
    (by decide) (by decide) (by decide) (by decide) simultaneous)

theorem theorem3Split_statement_false : ¬ theorem3Split_statement :=
  fun h => theorem3External_statement_false (theorem3External_of_split h)

theorem theorem3Cascade_statement_false : ¬ theorem3Cascade_statement :=
  fun h => theorem3Split_statement_false (theorem3Split_of_cascade h)

open CompletionJoin in
theorem theorem4External_statement_false : ¬ theorem4External_statement := by
  intro h
  obtain ⟨π, hπ, eq⟩ := h chart ["__root__", "P", "A", "a0", "a1", "a2", "x1"]
    wellFormed constraints strict (by unfold SequentialComponent; decide) witness witness_isRun
  refine not_stutteringEquivalent_of_unmatched (l := 6) (fun n same => ?_) eq
  exact singleEvent_never hπ n ((same "x1" (by decide)).mp (by unfold InState; decide))

theorem theorem4Runs_statement_false : ¬ theorem4Runs_statement :=
  fun h => theorem4External_statement_false (theorem4External_of_runs h)

end SC.Examples
