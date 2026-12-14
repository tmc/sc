import SC.Explore
import SC.Theorem4

/-!
# What can simultaneous input change?

Every single-event execution is a STATEMATE execution. Exhaust the
single-event system first, then look for the first STATEMATE configuration
with a state absent from every single-event configuration.
-/

namespace SC
open Explore

namespace Explore

/-- Agreement concerns the reachability of individual states. A difference
comes with a STATEMATE execution and a single-event invariant. -/
inductive Comparison where
  | agree
  | different (state : String) (trace : List Action) (invariant : List Valuation)
  | unknown
  deriving DecidableEq, Repr

theorem Model.Reaches.statemate {chart : Chart} {alphabet : List String}
    {n : Nat} {v : Valuation} (h : (Model.mk chart .singleEvent alphabet).Reaches n v) :
    (Model.mk chart .statemate alphabet).Reaches n v := by
  induction h with
  | start => exact .start
  | next _ move ih =>
    exact ih.next ⟨⟨statemateMove_of_singleEventMove move.1.1, move.1.2⟩, move.2⟩

private def absent (vs : List Valuation) (s : String) : Bool :=
  decide (∀ v ∈ vs, s ∉ v.config)

private def difference (vs : List Valuation) (c : List String) : Bool :=
  (c.find? (absent vs)).isSome

private theorem absent_iff {m : Model} {limit : Nat} {vs : List Valuation}
    (h : m.search (fun _ => false) limit = .unreachable vs) (s : String) :
    absent vs s = true ↔ ¬ m.Activates s := by
  obtain ⟨closed, known⟩ := Model.search_unreachable h
  rw [absent, decide_eq_true_eq]
  constructor
  · rintro miss ⟨k, v, path, hit⟩
    exact miss _ (closed.contains path) hit
  · intro never v hv hit
    obtain ⟨k, path⟩ := known v hv
    exact never ⟨k, v, path, hit⟩

end Explore

/-- Find a shortest path to any state that only simultaneous delivery can
reach. Apply the depth budget separately to each of the two searches. -/
def compareDelivery (chart : Chart) (alphabet : List String := chart.externalTriggers)
    (maxDepth : Nat := defaultFuel) : Comparison :=
  let single := Model.mk chart .singleEvent alphabet
  let batch := Model.mk chart .statemate alphabet
  match single.search (fun _ => false) maxDepth with
  | .unreachable vs =>
    match batch.search (difference vs) maxDepth with
    | .unreachable _ => .agree
    | .reachable trace =>
      match (batch.replay trace).bind (fun v => v.config.find? (absent vs)) with
      | some s => .different s trace vs
      | none => .unknown
    | .unknown => .unknown
  | _ => .unknown

/-- A difference is shortest across *all* distinguishing states. Agreement
means that the same state names occur, possibly in different executions.
The finite bound for a single search suffices for both. -/
theorem compareDelivery_correct (chart : Chart) (alphabet : List String) (limit : Nat) :
    let single := Model.mk chart .singleEvent alphabet
    let batch := Model.mk chart .statemate alphabet
    match compareDelivery chart alphabet limit with
    | .different s trace vs =>
      (∃ v, batch.replay trace = some v ∧ s ∈ v.config) ∧
      single.Closed (·.contains s) vs ∧ trace.length ≤ limit ∧
      ∀ n v, batch.Reaches n v → ∀ x ∈ v.config, ¬ single.Activates x → trace.length ≤ n
    | .agree => ∀ s, batch.Activates s ↔ single.Activates s
    | .unknown => IsStatechart chart → limit < batch.bound := by
  intro single batch
  dsimp only [compareDelivery]
  cases hs : single.search (fun _ => false) limit with
  | reachable trace =>
    obtain ⟨_, _, hit⟩ := (Model.search_reachable hs).1
    contradiction
  | unknown => exact fun sc => Nat.lt_of_not_ge fun le => Model.search_complete (m := single) sc le hs
  | unreachable vs =>
    dsimp only
    cases hb : batch.search (difference vs) limit with
    | unknown => exact fun sc => Nat.lt_of_not_ge fun le => Model.search_complete sc le hb
    | unreachable _ =>
      intro s
      constructor
      · rintro ⟨n, v, hv, hit⟩
        apply Classical.byContradiction
        intro miss
        exact (Model.search_unreachable hb).1.excludes n
          ⟨v, hv, List.find?_isSome.mpr ⟨s, hit, (absent_iff hs s).mpr miss⟩⟩
      · rintro ⟨n, v, hv, hit⟩
        exact ⟨n, v, hv.statemate, hit⟩
    | reachable trace =>
      obtain ⟨⟨v, replay, hit⟩, le, shortest⟩ := Model.search_reachable hb
      obtain ⟨s, find⟩ := Option.isSome_iff_exists.mp hit
      dsimp only
      rw [replay, Option.bind_some, find]
      have closed := (Model.search_unreachable hs).1
      have miss := List.find?_some find
      rw [absent, decide_eq_true_eq] at miss
      refine ⟨⟨v, replay, List.mem_of_find?_eq_some find⟩, ⟨closed.1, ?_⟩, le, ?_⟩
      · intro w hw
        exact ⟨Bool.eq_false_iff.mpr fun h => miss w hw (List.contains_iff_mem.mp h),
          (closed.2 w hw).2⟩
      · intro n w hw x hx never
        exact shortest n ⟨w, hw, List.find?_isSome.mpr ⟨x, hx, (absent_iff hs x).mpr never⟩⟩

end SC
