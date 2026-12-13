import SC.Coincidence
import SC.HierarchyFacts

namespace SC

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

structure WellFormed (chart : Statechart) : Prop where
  orDefaults : AllOrStatesHaveDefault chart.root
  uniqueLabels : UniqueLabels chart.root

theorem all_or_states_have_one_default
    (chart : Statechart)
    (wellFormed : WellFormed chart) :
    AllOrStatesHaveDefault chart.root :=
  wellFormed.orDefaults

end SC
