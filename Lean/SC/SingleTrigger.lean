import SC.Theorem4
import SC.Theorem5

namespace SC

/-- Consistent external transitions have the same trigger. Separate
regions may respond to the same event, and completions are unrestricted. -/
def SingleTrigger (chart : Chart) : Prop :=
  ∀ a ∈ chart.transitions, ∀ b ∈ chart.transitions, IsExternal chart a → IsExternal chart b →
    TransitionsConsistent chart.root a b → a.event = b.event

instance (chart : Chart) : Decidable (SingleTrigger chart) :=
  inferInstanceAs (Decidable (∀ _ ∈ _, _))

namespace SingleTrigger

variable {chart : Chart} {config input : List String}

-- Keep a trigger of the first step, or any input if the step is empty.
-- The remaining events cannot be needed for maximality or priority.
private theorem pick (single : SingleTrigger chart) {step : List Transition}
    (stable : StatemateStable chart ⟨config, []⟩) (ne : input ≠ [])
    (external : ∀ e ∈ input, e ∉ internalEvents chart)
    (h : IsStep chart .statemate config input step) :
    ∃ e ∈ input, IsStep chart .statemate config [e] step := by
  have one : ∃ e ∈ input, ∀ t ∈ step, t.event = some e := by
    by_cases empty : step = []
    · obtain ⟨e, he⟩ := List.exists_mem_of_ne_nil _ ne
      exact ⟨e, he, fun t ht => absurd (empty ▸ ht) List.not_mem_nil⟩
    obtain ⟨a, ha⟩ := List.exists_mem_of_ne_nil _ empty
    obtain ⟨e, he, ea⟩ := event_of_enabled stable (h.1 a ha)
    refine ⟨e, he, fun b hb => ?_⟩
    obtain ⟨f, hf, eb⟩ := event_of_enabled stable (h.1 b hb)
    exact (single b (h.1 b hb).1 a (h.1 a ha).1 ⟨f, eb, external f hf⟩
      ⟨e, ea, external e he⟩ (h.2.1 b hb a ha)).trans ea
  obtain ⟨e, he, trigger⟩ := one
  refine ⟨e, he, isStep_of_input_subset (fun _ hx => List.mem_singleton.mp hx ▸ he)
    (fun t ht f hf => ?_) h⟩
  rw [Option.mem_def, trigger t ht] at hf
  exact List.mem_singleton.mpr (Option.some.inj hf).symm

/-- One event of a nonempty external batch reproduces the entire
reaction, including the order of steps and the final configuration. -/
theorem reaction (single : SingleTrigger chart) {steps : List (List Transition)}
    {final : List String} (stable : StatemateStable chart ⟨config, []⟩) (ne : input ≠ [])
    (external : ∀ e ∈ input, e ∉ internalEvents chart)
    (h : StatemateReaction chart config input steps final) :
    ∃ e ∈ input, StatemateReaction chart config [e] steps final := by
  cases h with
  | stable _ hs => exact absurd hs.1 ne
  | step _ step _ _ _ hs rest =>
    obtain ⟨e, he, hs'⟩ := single.pick stable ne external hs
    exact ⟨e, he, StatemateSuperstep.step _ step _ _ (fun h => List.cons_ne_nil _ _ h.1) hs' rest⟩

-- In v → w → z, replace only w. If v is stable this pair is an arrival
-- followed by its first step. Otherwise the first move was already a step.
private structure Replacement (chart : Chart) (v w z w' : Valuation) : Prop where
  config : w'.config = w.config
  subset : ∀ e ∈ w'.input, e ∈ w.input
  arrival : StatemateStable chart v → ¬ StatemateStable chart w ∧
    (singleEventExternalSTS chart).next v w' ∧ (singleEventExternalSTS chart).next w' z
  step : ¬ StatemateStable chart v → w' = w

private theorem replace (single : SingleTrigger chart) {v w z : Valuation}
    (first : (statemateExternalSTS chart).next v w) (second : StatemateMove chart w z) :
    ∃ w', Replacement chart v w z w' := by
  obtain ⟨move, external⟩ := first
  cases move with
  | step v step unstable =>
    exact ⟨_, rfl, fun _ h => h, fun hs => absurd hs unstable, fun _ => rfl⟩
  | event c events stable ne =>
    cases second with
    | event _ _ hs => exact absurd hs.1 ne
    | step _ step _ hs =>
      obtain ⟨e, he, hs'⟩ := single.pick stable ne (external stable) hs
      have unstable : ¬ StatemateStable chart ⟨c, [e]⟩ := fun h => List.cons_ne_nil _ _ h.1
      refine ⟨⟨c, [e]⟩, rfl, fun _ h => List.mem_singleton.mp h ▸ he, fun _ => ?_,
        fun hn => absurd stable hn⟩
      exact ⟨fun h => ne h.1,
        ⟨SingleEventMove.event _ _ stable, fun h _ hx => external h _ (List.mem_singleton.mp hx ▸ he)⟩,
        ⟨SingleEventMove.step _ step unstable hs', fun h => absurd h unstable⟩⟩

/-- Single-event STATEMATE can match every position of an external-input
STATEMATE run. It selects from the given inputs and preserves stability.
The run need never return to a stable configuration. -/
theorem run (single : SingleTrigger chart) {π : Nat → Valuation}
    (h : IsRun (statemateExternalSTS chart) π) :
    ∃ π', IsRun (singleEventExternalSTS chart) π' ∧ ∀ n,
      (π' n).config = (π n).config ∧ (∀ e ∈ (π' n).input, e ∈ (π n).input) ∧
      (StatemateStable chart (π' n) ↔ StatemateStable chart (π n)) := by
  obtain ⟨w, hw⟩ := Classical.axiomOfChoice fun n => single.replace (h.2 n) (h.2 (n + 1)).1
  let π' := consSeg (π 0) w
  have prev (n : Nat) : π' n = π n ∨
      (¬ StatemateStable chart (π n) ∧ (singleEventExternalSTS chart).next (π' n) (π (n + 1))) := by
    cases n with
    | zero => exact Or.inl rfl
    | succ n =>
      by_cases hs : StatemateStable chart (π n)
      · obtain ⟨hn, _, hm⟩ := (hw n).arrival hs
        exact Or.inr ⟨hn, hm⟩
      · exact Or.inl ((hw n).step hs)
  refine ⟨π', ⟨h.1, fun n => ?_⟩, fun n => ?_⟩
  · change (singleEventExternalSTS chart).next (π' n) (w n)
    rcases prev n with same | ⟨hn, hm⟩
    · rw [same]
      by_cases hs : StatemateStable chart (π n)
      · exact ((hw n).arrival hs).2.1
      rw [(hw n).step hs]
      exact ⟨singleEventMove_of_statemateMove (h.2 n).1 (fun hv => absurd hv hs), (h.2 n).2⟩
    · rw [(hw n).step hn]
      exact hm
  · cases n with
    | zero => exact ⟨rfl, fun _ h => h, Iff.rfl⟩
    | succ n =>
      refine ⟨(hw n).config, (hw n).subset, ?_⟩
      by_cases hs : StatemateStable chart (π n)
      · obtain ⟨hn, hm, _⟩ := (hw n).arrival hs
        exact iff_of_false (singleEventMove_unstable hs hm.1) hn
      · exact (hw n).step hs ▸ Iff.rfl

/-- Under the assumptions relating single-event STATEMATE to fair UML,
the two models agree on every PLTL-X formula over the states of the
chart. The formula may observe several parallel regions at once. -/
theorem fair {p : Bool} {φ : Formula} (single : SingleTrigger chart)
    (h : Theorem5Hypotheses chart) (priority : C17Paper p)
    (atoms : ∀ s ∈ φ.atoms, s ∈ chart.root.allLabels) :
    Models (statemateExternalSTS chart) InState φ ↔
      FairModels (umlExternalSTS chart p) chart p φ := by
  constructor
  · intro sm π' hπ' fair
    obtain ⟨π, hπ, same⟩ := theorem6External chart p h.sc h.c8 h.c10 h.c13 h.c14 h.c15 h.c16
      priority π' hπ' fair
    have run : IsRun (statemateExternalSTS chart) π :=
      ⟨hπ.1, fun n => ⟨statemateMove_of_singleEventMove (hπ.2 n).1, (hπ.2 n).2⟩⟩
    exact (lemma2 InState UMLInState _ φ atoms π π' same).mp (sm π run)
  · intro uml π hπ
    obtain ⟨σ, hσ, matchRun⟩ := single.run hπ
    obtain ⟨π', hπ', fair, i, k, hi, hk, blocks⟩ :=
      theorem5External chart p h.sc h.c8 h.c10 h.c13 h.c14 h.c15 h.c16 σ hσ
    have same : StutteringEquivalent (SingleEventUMLRelation chart) π π' := by
      refine ⟨i, k, hi, hk, fun j l m hl hm s hs => ?_⟩
      unfold InState
      rw [← (matchRun l).1]
      exact blocks j l m hl hm s hs
    exact (lemma2 InState UMLInState _ φ atoms π π' same).mpr (uml π' hπ' fair)

end SingleTrigger
end SC
