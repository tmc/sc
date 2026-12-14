import SC.Legality

/-!
# Progress for STATEMATE

Take one enabled transition at each outermost enabled scope. In a legal
configuration the chosen scopes are orthogonal. Every transition left
out conflicts with a chosen one, and none has priority over one.
-/

namespace SC

-- Keep a representative for each outermost scope. Inserting a new
-- outermost scope displaces all representatives within it.
private theorem outermost {root : State} (unique : UniqueLabels root)
    (scope : Transition → String) (xs : List Transition) :
    ∃ ys, ys ⊆ xs ∧
      (∀ t ∈ xs, ∃ u ∈ ys, Within root (scope t) (scope u)) ∧
      ∀ t ∈ ys, ∀ u ∈ ys, Within root (scope t) (scope u) → t = u := by
  induction xs with
  | nil => exact ⟨[], by simp⟩
  | cons a xs ih =>
    obtain ⟨ys, sub, cover, apart⟩ := ih
    by_cases h : ∃ b ∈ ys, Within root (scope a) (scope b)
    · refine ⟨ys, fun _ ht => List.mem_cons_of_mem _ (sub ht), ?_, apart⟩
      intro t ht
      rcases List.mem_cons.mp ht with rfl | ht
      · exact h
      · exact cover _ ht
    let rest := ys.filter fun t => decide (¬ Within root (scope t) (scope a))
    have mem (t) : t ∈ rest ↔ t ∈ ys ∧ ¬ Within root (scope t) (scope a) := by
      rw [List.mem_filter, decide_eq_true_eq]
    refine ⟨a :: rest, ?_, ?_, ?_⟩
    · intro t ht
      exact List.mem_cons.mpr ((List.mem_cons.mp ht).imp id fun hx => sub ((mem t).mp hx).1)
    · intro t ht
      rcases List.mem_cons.mp ht with rfl | ht
      · exact ⟨_, List.mem_cons_self, Or.inl rfl⟩
      obtain ⟨u, hu, tu⟩ := cover t ht
      by_cases ua : Within root (scope u) (scope a)
      · exact ⟨_, List.mem_cons_self, within_transitive root unique tu ua⟩
      · exact ⟨u, List.mem_cons_of_mem _ ((mem u).mpr ⟨hu, ua⟩), tu⟩
    · intro t ht u hu
      rcases List.mem_cons.mp ht with rfl | ht <;> rcases List.mem_cons.mp hu with rfl | hu
      · exact fun _ => rfl
      · exact fun tu => (h ⟨u, ((mem _).mp hu).1, tu⟩).elim
      · exact fun tu => (((mem _).mp ht).2 tu).elim
      · exact apart _ ((mem _).mp ht).1 _ ((mem _).mp hu).1

/-- From any legal configuration there is a STATEMATE step on any
input. When no transition is enabled this is the empty step. -/
theorem exists_statemate_step {chart : Chart} (sc : IsStatechart chart)
    {config : List String} (legal : LegalConfiguration chart.root config) (input : List String) :
    ∃ step, IsStep chart .statemate config input step := by
  let scope t := (transitionScope chart.root t).getD chart.root.label
  have eq {t} (ht : Enabled chart config input t) :
      transitionScope chart.root t = some (scope t) := by
    obtain ⟨s, hs⟩ := sc.scope ht.1
    rw [hs, show scope t = s by simp [scope, hs]]
  obtain ⟨step, sub, cover, apart⟩ :=
    outermost sc.unique scope (enabledTransitions chart config input)
  have en {t} (ht : t ∈ step) := mem_enabledTransitions.mp (sub ht)
  refine ⟨step, fun _ h => en h, ?_, ?_, ?_⟩
  · intro t ht u hu
    by_cases h : t = u
    · exact Or.inl h
    obtain ⟨x, hx⟩ := List.exists_mem_of_ne_nil _ (sc.sources t (en ht).1).1
    obtain ⟨y, hy⟩ := List.exists_mem_of_ne_nil _ (sc.sources u (en hu).1).1
    have cx := (en ht).2.1 x hx
    have cy := (en hu).2.1 y hy
    refine transitionsConsistent_of_scopes sc.unique (eq (en ht)) (eq (en hu)) hx hy
      (hasLabel_of_mem_allLabels (legal.1 x cx)) (hasLabel_of_mem_allLabels (legal.1 y cy))
      (consistentSet_of_legal sc.unique sc.leaves legal x cx y cy) ?_
    rintro (same | tu | ut)
    · exact h (apart t ht u hu (Or.inl same))
    · exact h (apart u hu t ht (Or.inr tu)).symm
    · exact h (apart t ht u hu (Or.inr ut))
  · intro t _ enabled out consistent
    obtain ⟨u, hu, tu⟩ := cover t (mem_enabledTransitions.mpr enabled)
    exact not_within_scope (consistent t List.mem_cons_self u (List.mem_cons_of_mem t hu))
      (fun h => out (h.symm ▸ hu)) (eq enabled) (eq (en hu)) tu
  · rintro t ht u _ enabled _ ⟨a, ha, b, hb, ancestor⟩
    rw [Option.mem_def, eq enabled] at ha
    rw [Option.mem_def, eq (en ht)] at hb
    cases ha
    cases hb
    obtain ⟨w, hw, uw⟩ := cover u (mem_enabledTransitions.mpr enabled)
    have tw := within_transitive chart.root sc.unique (Or.inr ancestor) uw
    obtain rfl := apart t ht w hw tw
    rcases uw with same | below
    · exact not_ancestor_self _ _ (same ▸ ancestor)
    · exact isAncestor_asymmetric _ sc.unique _ _ ancestor below

end SC
