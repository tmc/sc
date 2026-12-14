import SC.HierarchyFacts

namespace SC

-- The targets of each transition are consistent (Sect. 2.2.1).
def ConsistentTargets (chart : Chart) : Prop :=
  ∀ t ∈ chart.transitions, ConsistentSet chart.root t.targets

instance (chart : Chart) : Decidable (ConsistentTargets chart) :=
  inferInstanceAs (Decidable (∀ _ ∈ _, _))

/-- Structural assumptions on a chart (Eshuis 2009, Sect. 2.1–2.2).
Every OR state has a default child, basic states are leaves and each
source and target set is nonempty and consistent. Use `by decide` on
a concrete chart. Event membership is a separate condition. -/
structure IsStatechart (chart : Chart) : Prop where
  unique : UniqueLabels chart.root
  orDefaults : AllOrStatesHaveDefault chart.root
  -- Without leaves, the chart basicWithRegions (a comment in
  -- Examples.lean), whose basic state B has two OR children, refutes
  -- theorem1External_statement.
  leaves : BasicLeaves chart.root
  rootOr : chart.root.kind = StateKind.or
  sources : ∀ t ∈ chart.transitions, t.sources ≠ [] ∧ ∀ s ∈ t.sources, s ∈ chart.root.allLabels
  targets : ∀ t ∈ chart.transitions, t.targets ≠ [] ∧ ∀ s ∈ t.targets, s ∈ chart.root.allLabels
  -- Sect. 2.2.1 requires source(t) and target(t) to be consistent, so
  -- that t can be enabled and a step from a legal configuration reaches
  -- a legal one. Without consistentTargets the forks of
  -- inconsistentFork and joinRace (a comment in Examples.lean) refute
  -- theorem5_statement and theorem3External_statement.
  consistentSources : ∀ t ∈ chart.transitions, ConsistentSet chart.root t.sources
  consistentTargets : ConsistentTargets chart

-- Each structural condition on a state tree has a local test and the
-- same requirement on every child. State.size bounds the recursion.
private def checkTree (test : State → Bool) : Nat → State → Bool
  | 0, _ => false
  | n + 1, s => test s && s.children.all (checkTree test n)

private def decideTree (P localTest : State → Prop) [DecidablePred localTest]
    (step : ∀ s, P s ↔ localTest s ∧ ∀ c ∈ s.children, P c)
    (root : State) : Decidable (P root) :=
  let test := fun s => decide (localTest s)
  decidable_of_iff (checkTree test root.size root = true) (by
    suffices ∀ n (s : State), s.size ≤ n → (checkTree test n s = true ↔ P s) from this _ _ (Nat.le_refl _)
    intro n
    induction n with
    | zero =>
      intro s h
      have := size_pos s
      omega
    | succ n ih =>
      intro s h
      rw [step s]
      simp only [checkTree, test, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true]
      refine and_congr Iff.rfl (forall_congr' fun c => imp_congr_right fun hc => ih c ?_)
      have := size_lt_of_mem_children hc
      omega)

instance (s : State) : Decidable (BasicLeaves s) :=
  decideTree BasicLeaves (fun t => t.kind = .basic → t.children = [])
    (fun t => by cases t; exact basicLeaves_mk) s

instance (s : State) : Decidable (AllOrStatesHaveDefault s) :=
  decideTree AllOrStatesHaveDefault
    (fun t => t.kind = .or → ∃ d ∈ t.defaultTarget, d ∈ t.childLabels)
    (fun t => by cases t; exact allOrStatesHaveDefault_mk) s

instance (s : State) : Decidable (UniqueLabels s) :=
  decideTree UniqueLabels (fun t =>
    (∀ c ∈ t.children, t.label ∉ c.allLabels) ∧
    t.children.Pairwise (fun a b => ∀ l ∈ a.allLabels, l ∉ b.allLabels)) (by
      intro t
      have mem (a : State) (l : String) : l ∈ a.allLabels ↔ HasLabel a l :=
        ⟨hasLabel_of_mem_allLabels, mem_allLabels_of_hasLabel⟩
      cases t
      simp only [uniqueLabels_mk, mem, and_assoc]) s

/-- Check all the hypotheses of a statechart, including consistency of
each set of sources and targets. -/
instance (chart : Chart) : Decidable (IsStatechart chart) :=
  decidable_of_iff
    (UniqueLabels chart.root ∧ AllOrStatesHaveDefault chart.root ∧ BasicLeaves chart.root ∧
      chart.root.kind = .or ∧
      (∀ t ∈ chart.transitions, t.sources ≠ [] ∧ ∀ s ∈ t.sources, s ∈ chart.root.allLabels) ∧
      (∀ t ∈ chart.transitions, t.targets ≠ [] ∧ ∀ s ∈ t.targets, s ∈ chart.root.allLabels) ∧
      (∀ t ∈ chart.transitions, ConsistentSet chart.root t.sources) ∧ ConsistentTargets chart)
    ⟨fun ⟨u, d, l, r, s, t, cs, ct⟩ => ⟨u, d, l, r, s, t, cs, ct⟩,
     fun h => ⟨h.unique, h.orDefaults, h.leaves, h.rootOr, h.sources, h.targets, h.consistentSources,
       h.consistentTargets⟩⟩

namespace IsStatechart

variable {chart : Chart} (sc : IsStatechart chart) {t : Transition}

include sc

theorem hasLabel (ht : t ∈ chart.transitions) :
    ∀ x ∈ t.sources ++ t.targets, HasLabel chart.root x := by
  intro x hx
  apply hasLabel_of_mem_allLabels
  exact (List.mem_append.mp hx).elim ((sc.sources _ ht).2 x) ((sc.targets _ ht).2 x)

theorem ne_nil (ht : t ∈ chart.transitions) : t.sources ++ t.targets ≠ [] :=
  fun h => (sc.sources t ht).1 (List.append_eq_nil_iff.mp h).1

/-- Every transition of a well-formed chart has a scope. -/
theorem scope (ht : t ∈ chart.transitions) :
    ∃ s, transitionScope chart.root t = some s :=
  transitionScope_isSome (sc.ne_nil ht) (sc.hasLabel ht)

end IsStatechart

structure WellFormed (chart : Statechart) : Prop where
  orDefaults : AllOrStatesHaveDefault chart.root
  uniqueLabels : UniqueLabels chart.root

theorem all_or_states_have_one_default
    (chart : Statechart)
    (wellFormed : WellFormed chart) :
    AllOrStatesHaveDefault chart.root :=
  wellFormed.orDefaults

end SC
