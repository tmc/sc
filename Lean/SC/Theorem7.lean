import SC.Examples
import SC.Theorem3

namespace SC.Examples

-- Theorem 7 (Eshuis 2009, Sect. 5.5). The inputs i and j also occur
-- as generated events. The two transitions on them lead to a join.
namespace PriorityJoin

def ti := tr "ti" "a1" "i" "a2" ["k"]
def tj := tr "tj" "b1" "j" "b2" ["l"]
def tk := tr "tk" "b1" "k" "b3"
def tl := tr "tl" "a1" "l" "a3"
def join : Transition := ⟨"join", ["a2", "b2"], ["x1"], some "g", []⟩

def chart : Chart :=
  ⟨orState "__root__" "P" [
      andState "P" [
        orState "A" "a1" [leaf "a1", leaf "a2", leaf "a3"],
        orState "B" "B0" [orState "B0" "b1" [leaf "b1", leaf "b2"], leaf "b3"]],
      leaf "x1"],
    [ti, tj, tk, tl, tr "gi" "b3" "e" "b3" ["i"], tr "gj" "a3" "f" "a3" ["j"], join]⟩

theorem wellFormed : IsStatechart chart where
  unique := by
    simp [chart, orState, andState, leaf, uniqueLabels_mk, hasLabel_mk, or_imp, forall_and]
  orDefaults := by
    simp [chart, orState, andState, leaf, allOrStatesHaveDefault_mk,
      State.hasOrDefault, State.childLabels]
  leaves := by simp [chart, orState, andState, leaf, basicLeaves_mk]
  rootOr := rfl
  sources := by decide
  targets := by decide
  consistentSources := by decide
  consistentTargets := by decide

theorem constraints : ConstraintsC1C6 chart :=
  ⟨by decide, by decide +kernel, by decide +kernel, by decide +kernel,
    by decide +kernel, by decide +kernel⟩

theorem strict : C6Strict chart := by decide +kernel

theorem generated_inputs : ∀ e ∈ internalEvents chart, e ∈ events chart := by decide

-- To enter x1 the join needs both a2 and b2. Once one side reaches
-- its target, the other has already left its source.
private def Inv (c : List String) : Prop :=
  "x1" ∉ c ∧ ("a2" ∈ c → "b1" ∉ c) ∧ ("b2" ∈ c → "a1" ∉ c) ∧
    ¬ ("a2" ∈ c ∧ "b2" ∈ c)

private theorem preserve {c input : List String} {step : List Transition} (inv : Inv c)
    (h : IsStep chart .fixpoint c (input ++ generatedEvents step) step) :
    Inv (nextConfig chart.root c step) := by
  obtain ⟨out, ab, ba, both⟩ := inv
  obtain ⟨enabled, consistent, maximal, priority⟩ := h
  have srcA (hi : ti ∈ step) := (enabled ti hi).2.1 "a1" (by decide)
  have srcB (hj : tj ∈ step) := (enabled tj hj).2.1 "b1" (by decide)
  have noJoin (hj : join ∈ step) : False :=
    both ⟨(enabled join hj).2.1 "a2" (by decide), (enabled join hj).2.1 "b2" (by decide)⟩
  have k (hi : ti ∈ step) (hb : "b1" ∈ c) :
      Enabled chart c (input ++ generatedEvents step) tk := by
    refine ⟨by decide, ?_, ?_⟩
    · simpa [Relevant, tk, tr] using hb
    · have gen : "k" ∈ generatedEvents step := mem_generatedEvents.mpr ⟨ti, hi, by decide⟩
      simpa [tk, tr] using List.mem_append_right input gen
  have l (hj : tj ∈ step) (ha : "a1" ∈ c) :
      Enabled chart c (input ++ generatedEvents step) tl := by
    refine ⟨by decide, ?_, ?_⟩
    · simpa [Relevant, tl, tr] using ha
    · have gen : "l" ∈ generatedEvents step := mem_generatedEvents.mpr ⟨tj, hj, by decide⟩
      simpa [tl, tr] using List.mem_append_right input gen
  -- tk has scope B and tj has scope B0. tk must preempt tj even
  -- though its trigger is generated in the very step under consideration.
  have apart (hi : ti ∈ step) (hj : tj ∈ step) : False := by
    have hk : tk ∉ step := fun ht => absurd (consistent tk ht tj hj) (by decide)
    exact priority tj hj tk (by decide) (k hi (srcB hj)) hk (by decide)
  -- Maximality forces an enabled transition or a conflicting one.
  -- Either way the corresponding source is exited.
  have exit {t : Transition} {s : String} (ht : t ∈ chart.transitions)
      (hen : Enabled chart c (input ++ generatedEvents step) t)
      (inside : InScope chart.root t s)
      (all : ∀ u ∈ chart.transitions, ¬ TransitionsConsistent chart.root t u → InScope chart.root u s)
      (stay : ∀ u ∈ step, ¬ InScope chart.root u s) : False := by
    have absent : t ∉ step := fun h => stay t h inside
    obtain ⟨u, hu, hnu⟩ := exists_inconsistent_of_maximal maximal consistent ht hen absent
    exact stay u hu (all u (enabled u hu).1 hnu)
  have ea : ∀ t ∈ chart.transitions, "a2" ∈ entered chart.root t → t = ti := by decide +kernel
  have eb : ∀ t ∈ chart.transitions, "b2" ∈ entered chart.root t → t = tj := by decide +kernel
  have ex : ∀ t ∈ chart.transitions, "x1" ∈ entered chart.root t → t = join := by decide +kernel
  have na : ∀ t ∈ chart.transitions, "a1" ∉ entered chart.root t := by decide +kernel
  have nb : ∀ t ∈ chart.transitions, "b1" ∉ entered chart.root t := by decide +kernel
  simp only [Inv, mem_nextConfig]
  refine ⟨?_, ?_, ?_, ?_⟩
  · rintro (old | ⟨t, ht, he⟩)
    · exact out old.1
    · exact noJoin (ex t (enabled t ht).1 he ▸ ht)
  · intro a b
    rcases b with old | ⟨t, ht, he⟩
    · rcases a with prev | ⟨t, ht, he⟩
      · exact ab prev.1 old.1
      · have hk := k (ea t (enabled t ht).1 he ▸ ht) old.1
        exact exit hk.1 hk (by decide) (by decide +kernel) old.2
    · exact nb t (enabled t ht).1 he
  · intro b a
    rcases a with old | ⟨t, ht, he⟩
    · rcases b with prev | ⟨t, ht, he⟩
      · exact ba prev.1 old.1
      · have hl := l (eb t (enabled t ht).1 he ▸ ht) old.1
        exact exit hl.1 hl (by decide) (by decide +kernel) old.2
    · exact na t (enabled t ht).1 he
  · rintro ⟨a | ⟨t, ht, he⟩, b | ⟨u, hu, hf⟩⟩
    · exact both ⟨a.1, b.1⟩
    · exact ab a.1 (srcB (eb u (enabled u hu).1 hf ▸ hu))
    · exact ba b.1 (srcA (ea t (enabled t ht).1 he ▸ ht))
    · exact apart (ea t (enabled t ht).1 he ▸ ht) (eb u (enabled u hu).1 hf ▸ hu)

theorem fixpoint_never : Models (fixpointSTS chart) InState neverX1 := by
  intro π ⟨init, path⟩
  have all : ∀ n, Inv (π n).config := by
    intro n
    induction n with
    | zero =>
      rw [init]
      unfold Inv
      decide
    | succ n ih =>
      have move : FixpointMove chart (π n) (π (n + 1)) := path n
      generalize π n = v at ih move
      generalize π (n + 1) = w at move ⊢
      cases move with
      | event => exact ih
      | step _ _ _ hs => exact preserve ih hs
  rintro ⟨n, _, hx, _⟩
  exact (all n).1 hx

-- The universal statement above is nonvacuous. A repeated g cannot
-- enable the join in the initial configuration.
theorem fixpoint_run : IsRun (fixpointSTS chart) (idleTail "g" chart.initial) := by
  refine ⟨rfl, fun n => ?_⟩
  show FixpointMove chart (idleTail "g" chart.initial n) (idleTail "g" chart.initial (n + 1))
  unfold idleTail
  by_cases h : n % 2 = 0
  · rw [ite_eq_left h, ite_eq_right (by omega)]
    exact FixpointMove.event _ _ (by decide)
  · rw [ite_eq_right h, ite_eq_left (by omega)]
    have move := FixpointMove.step (chart := chart) ⟨chart.initial, ["g"]⟩ []
      (List.cons_ne_nil _ _) (by decide +kernel)
    rwa [show nextConfig chart.root chart.initial [] = chart.initial by decide] at move

-- STATEMATE tests priority before k and l are generated. By the time
-- they are delivered both b1 and a1 have been left. The join can fire.
private def mid := nextConfig chart.root chart.initial [ti, tj]
private def done := nextConfig chart.root mid [join]

def witness : Nat → Valuation
  | 0 => ⟨chart.initial, []⟩
  | 1 => ⟨chart.initial, ["i", "j"]⟩
  | 2 => ⟨mid, ["k", "l"]⟩
  | 3 => ⟨mid, []⟩
  | 4 => ⟨mid, ["g"]⟩
  | n + 5 => idleTail "g" done n

theorem witness_isRun : IsRun (statemateSTS chart) witness := by
  refine ⟨rfl, fun n => ?_⟩
  show StatemateMove chart (witness n) (witness (n + 1))
  match n with
  | 0 => exact StatemateMove.event _ ["i", "j"] (by decide) (by decide)
  | 1 =>
    have h := StatemateMove.step (chart := chart) (witness 1) [ti, tj] (by decide) (by decide +kernel)
    rwa [show statemateNext chart (witness 1) [ti, tj] = witness 2 by decide] at h
  | 2 =>
    have h := StatemateMove.step (chart := chart) (witness 2) [] (by decide) (by decide +kernel)
    rwa [show statemateNext chart (witness 2) [] = witness 3 by decide] at h
  | 3 => exact StatemateMove.event _ ["g"] (by decide) (by decide)
  | 4 =>
    have h := StatemateMove.step (chart := chart) (witness 4) [join] (by decide) (by decide +kernel)
    rwa [show statemateNext chart (witness 4) [join] = witness 5 by decide] at h
  | n + 5 => exact idleTail_move (by decide) (by decide) (by decide) n

-- No unknown event or duplicate in one input is needed, even in the tail.
theorem witness_inputs (n : Nat) :
    (witness n).input.Nodup ∧ ∀ e ∈ (witness n).input, e ∈ events chart := by
  match n with
  | 0 | 1 | 2 | 3 | 4 => decide
  | n + 5 =>
    rw [witness, idleTail]
    split <;> decide

theorem statemate_reaches : ¬ Models (statemateSTS chart) InState neverX1 := by
  intro h
  have hx : Sat InState witness 5 (.atom "x1") := by
    show "x1" ∈ (witness 5).config
    decide
  exact h witness witness_isRun ⟨5, by decide, hx, fun i _ _ => by simp [Sat]⟩

end PriorityJoin

theorem theorem7_statement_false : ¬ theorem7_statement := by
  intro h
  apply PriorityJoin.statemate_reaches
  exact (h PriorityJoin.chart ["__root__", "P", "A", "a1", "a2", "a3", "x1"]
    neverX1 PriorityJoin.wellFormed PriorityJoin.constraints (by unfold SequentialComponent; decide)
    (by decide)).mp PriorityJoin.fixpoint_never

end SC.Examples
