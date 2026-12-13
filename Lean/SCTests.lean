import SC
import Lean

-- Check every declaration in the formalization, including private proofs.
-- Kernel replay alone accepts declarations that depend on new axioms.
open Lean Elab Command in
#eval show CommandElabM Unit from do
  let env ← getEnv
  for (name, _) in env.constants.map₁.toList do
    let some i := env.getModuleIdxFor? name | continue
    unless (`SC).isPrefixOf env.header.moduleNames[i.toNat]! do continue
    for ax in ← collectAxioms name do
      unless #[``propext, ``Quot.sound, ``Classical.choice].contains ax do
        throwError "{name} depends on {ax}"

open SC

-- Under parallel P, either transition can run. Comparing the raw sources
-- would make each preempt the other. Both leaves are initially active.
section
open SC.Examples

private def parallel : State :=
  orState "root" "P" [andState "P" [leaf "a", leaf "b"], leaf "B", leaf "C"]

private def left : Transition := ⟨"l", ["P", "a"], ["B"], some "e", []⟩
private def right : Transition := ⟨"r", ["P", "b"], ["C"], some "e", []⟩

example : IsStatechart ⟨parallel, [left, right]⟩ := by decide

-- Violations deep in the tree or across branches must reach the root.
example : ¬ IsStatechart ⟨andState "P" [leaf "a", leaf "b"], []⟩ := by decide
example : ¬ IsStatechart ⟨orState "r" "a" [orState "a" "b" [leaf "c"]], []⟩ := by decide
example : ¬ IsStatechart ⟨orState "r" "a" [leaf "a", leaf "r"], []⟩ := by decide
example : ¬ IsStatechart ⟨orState "r" "a"
    [orState "a" "x" [leaf "x"], orState "b" "x" [leaf "x"]], []⟩ := by decide
example : ¬ IsStatechart ⟨orState "r" "a" [{ leaf "a" with children := [leaf "b"] }], []⟩ :=
  by decide

-- A source or target set must be nonempty, in the chart and consistent.
example : ¬ IsStatechart ⟨parallel, [{ left with sources := [] }]⟩ := by decide
example : ¬ IsStatechart ⟨parallel, [{ left with targets := [] }]⟩ := by decide
example : ¬ IsStatechart ⟨parallel, [{ left with sources := ["missing"] }]⟩ := by decide
example : ¬ IsStatechart ⟨parallel, [{ left with targets := ["missing"] }]⟩ := by decide
example : ¬ IsStatechart ⟨parallel, [{ left with sources := ["B", "C"] }]⟩ := by decide
example : ¬ IsStatechart ⟨parallel, [{ left with targets := ["B", "C"] }]⟩ := by decide

example : LegalConfiguration parallel parallel.initialConfiguration := by decide
example : higherPriorityBySourceNesting parallel left right ∧
    higherPriorityBySourceNesting parallel right left := by decide
example : ¬ higherPriority parallel .uml left right ∧
    ¬ higherPriority parallel .uml right left := by decide

-- A cutoff must have followed this branch up to the cutoff. A finished
-- result must also have reached the requested configuration.
example : (Reaction.mk [[left]] ["B"] true).Covers [[left], [right]] ["C"] :=
  ⟨[fun t => t ∈ [right]], rfl⟩

example : ¬ (Reaction.mk [[left]] ["B"] true).Covers [[right]] ["C"] := by
  rintro ⟨_, eq⟩
  have same : (fun t => t ∈ [left]) = (fun t => t ∈ [right]) := (List.cons.inj eq).1
  have h : left ∈ [right] := (iff_of_eq (congrFun same left)).mp List.mem_cons_self
  exact absurd h (by decide)

example : ¬ (Reaction.mk [[left]] ["B"] false).Covers [[left]] ["C"] := by
  intro h
  exact absurd (h.of_done rfl).2 (by decide)

end

-- Two completions compete at A. The self-loop reaches a repeated
-- valuation. Only B is a witnessed final state, even though the search
-- also visits A. The cutoff prevents a negative answer.
section
open SC.Examples

private def choice : Chart :=
  ⟨orState "root" "A" [leaf "A", leaf "B"],
    [completion "retry" "A" "A", completion "exit" "A" "B"]⟩

example : IsStatechart choice := by decide
example : canFinishIn (runStatemate choice choice.initial []) (fun c => "A" ∈ c) = none := by decide
example : canFinishIn (runStatemate choice choice.initial []) (fun c => "B" ∈ c) =
    some true := by decide
example : canFinishIn (runSingleEvent choice choice.initial ["e"]) (fun c => "A" ∈ c) =
    none := by decide

example : ∃ steps final, UMLReaction choice true choice.initial [] [] steps final ∧ "B" ∈ final := by
  have h : canFinishIn (runUML choice true choice.initial [] []) (fun c => "B" ∈ c) =
      some true := by decide
  exact (canFinishIn.uml h).mpr rfl

-- The e transition makes f relevant. Fixpoint can take only e from A.
-- Giving single-event STATEMATE e before f returns to A.
example : ¬ ∃ step final,
    FixpointReaction chartC12 chartC12.initial ["f", "e"] step final ∧ "A" ∈ final := by
  have h : canFinishIn (runFixpoint chartC12 chartC12.initial ["f", "e"]) (fun c => "A" ∈ c) =
      some false := by decide
  simpa using canFinishIn.fixpoint (by decide) h

example : ∃ steps final,
    SingleEventStatemateReaction chartC12 chartC12.initial ["f", "e"] steps final ∧ "A" ∈ final := by
  have h : canFinishIn (runSingleEvent chartC12 chartC12.initial ["f", "e"]) (fun c => "A" ∈ c) =
      some true := by decide
  exact (canFinishIn.singleEvent h).mpr rfl

end

-- The join needs transitions with distinct external triggers.
example : ¬ SingleTrigger Examples.CompletionJoin.chart := by decide +kernel

-- Detect a changed hypothesis even if the weakened statement still builds.

/-- info: SC.Valuation.cycleKey_eq_iff (v w : Valuation) :
  v.cycleKey = w.cycleKey ↔ (∀ (s : String), s ∈ v.config ↔ s ∈ w.config) ∧ ∀ (e : String), e ∈ v.input ↔ e ∈ w.input -/
#guard_msgs in #check Valuation.cycleKey_eq_iff
/-- info: 'SC.Valuation.cycleKey_eq_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Valuation.cycleKey_eq_iff

/-- info: SC.UMLValuation.cycleKey_eq_iff (v w : UMLValuation) :
  v.cycleKey = w.cycleKey ↔ (∀ (s : String), s ∈ v.config ↔ s ∈ w.config) ∧ v.queue = w.queue -/
#guard_msgs in #check UMLValuation.cycleKey_eq_iff
/-- info: 'SC.UMLValuation.cycleKey_eq_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms UMLValuation.cycleKey_eq_iff

/-- info: SC.higherPriority_uml_iff {root : State} {a b : Transition} (ha : SourcesAntichain root a)
  (hb : SourcesAntichain root b) : higherPriority root SemanticsVariant.uml a b ↔ higherPriorityBySourceNesting root a b -/
#guard_msgs in #check higherPriority_uml_iff
/-- info: 'SC.higherPriority_uml_iff' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms higherPriority_uml_iff

/-- info: SC.higherPriority_uml_transitive {root : State} (unique : UniqueLabels root) {a b c : Transition}
  (hab : higherPriority root SemanticsVariant.uml a b) (hbc : higherPriority root SemanticsVariant.uml b c) :
  higherPriority root SemanticsVariant.uml a c -/
#guard_msgs in #check higherPriority_uml_transitive
/-- info: 'SC.higherPriority_uml_transitive' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms higherPriority_uml_transitive

/-- info: SC.higherPriority_uml_asymmetric {root : State} (unique : UniqueLabels root) {a b : Transition}
  (h : higherPriority root SemanticsVariant.uml a b) : ¬higherPriority root SemanticsVariant.uml b a -/
#guard_msgs in #check higherPriority_uml_asymmetric
/-- info: 'SC.higherPriority_uml_asymmetric' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms higherPriority_uml_asymmetric

/-- info: SC.relevant_minimalSources_iff {root : State} (unique : UniqueLabels root) {config : List String}
  (legal : LegalConfiguration root config) (t : Transition) :
  Relevant config (t.withMinimalSources root) ↔ Relevant config t -/
#guard_msgs in #check relevant_minimalSources_iff
/-- info: 'SC.relevant_minimalSources_iff' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms relevant_minimalSources_iff

/-- info: SC.Examples.theorem7_statement_false : ¬theorem7_statement -/
#guard_msgs in #check Examples.theorem7_statement_false
/-- info: 'SC.Examples.theorem7_statement_false' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Examples.theorem7_statement_false

/-- info: SC.runFixpoint_complete {chart : Chart} {config input final : List String} {step : List Transition}
  (h : FixpointReaction chart config input step final) :
  ∃ r, r ∈ runFixpoint chart config input ∧ r.diverged = false ∧ stepSets r.steps = stepSets [step] ∧ r.config = final -/
#guard_msgs in #check runFixpoint_complete
/-- info: 'SC.runFixpoint_complete' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms runFixpoint_complete

/-- info: SC.runStatemate_complete {chart : Chart} {config input final : List String} {steps : List (List Transition)}
  (h : StatemateReaction chart config input steps final) :
  ∃ r, r ∈ runStatemate chart config input ∧ r.Covers steps final -/
#guard_msgs in #check runStatemate_complete
/-- info: 'SC.runStatemate_complete' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms runStatemate_complete

/-- info: SC.runSingleEvent_complete {chart : Chart} {config events final : List String} {steps : List (List Transition)}
  (h : SingleEventStatemateReaction chart config events steps final) :
  ∃ r, r ∈ runSingleEvent chart config events ∧ r.Covers steps final -/
#guard_msgs in #check runSingleEvent_complete
/-- info: 'SC.runSingleEvent_complete' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms runSingleEvent_complete

/-- info: SC.runUML_complete {chart : Chart} {priority : Bool} {config queue events final : List String}
  {steps : List (List Transition)} (h : UMLReaction chart priority config queue events steps final) :
  ∃ r, r ∈ runUML chart priority config queue events ∧ r.Covers steps final -/
#guard_msgs in #check runUML_complete
/-- info: 'SC.runUML_complete' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms runUML_complete

/-- info: SC.canFinishIn.fixpoint {chart : Chart} {config input : List String} {p : List String → Prop} [DecidablePred p]
  {b : Bool} (ne : input ≠ []) (h : canFinishIn (runFixpoint chart config input) p = some b) :
  (∃ step final, FixpointReaction chart config input step final ∧ p final) ↔ b = true -/
#guard_msgs in #check canFinishIn.fixpoint
/-- info: 'SC.canFinishIn.fixpoint' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms canFinishIn.fixpoint

/-- info: SC.canFinishIn.statemate {chart : Chart} {config input : List String} {p : List String → Prop} [DecidablePred p]
  {b : Bool} (h : canFinishIn (runStatemate chart config input) p = some b) :
  (∃ steps final, StatemateReaction chart config input steps final ∧ p final) ↔ b = true -/
#guard_msgs in #check canFinishIn.statemate
/-- info: 'SC.canFinishIn.statemate' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms canFinishIn.statemate

/-- info: SC.canFinishIn.singleEvent {chart : Chart} {config input : List String} {p : List String → Prop} [DecidablePred p]
  {b : Bool} (h : canFinishIn (runSingleEvent chart config input) p = some b) :
  (∃ steps final, SingleEventStatemateReaction chart config input steps final ∧ p final) ↔ b = true -/
#guard_msgs in #check canFinishIn.singleEvent
/-- info: 'SC.canFinishIn.singleEvent' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms canFinishIn.singleEvent

/-- info: SC.canFinishIn.uml {chart : Chart} {config input : List String} {p : List String → Prop} [DecidablePred p]
  {b priority : Bool} {queue : List String} (h : canFinishIn (runUML chart priority config queue input) p = some b) :
  (∃ steps final, UMLReaction chart priority config queue input steps final ∧ p final) ↔ b = true -/
#guard_msgs in #check canFinishIn.uml
/-- info: 'SC.canFinishIn.uml' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms canFinishIn.uml

/-- info: SC.Examples.theorem3External_statement_false : ¬theorem3External_statement -/
#guard_msgs in #check Examples.theorem3External_statement_false
/-- info: 'SC.Examples.theorem3External_statement_false' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Examples.theorem3External_statement_false

/-- info: SC.Examples.theorem4External_statement_false : ¬theorem4External_statement -/
#guard_msgs in #check Examples.theorem4External_statement_false
/-- info: 'SC.Examples.theorem4External_statement_false' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Examples.theorem4External_statement_false

/-- info: SC.SingleTrigger.reaction {chart : Chart} {config input : List String} (single : SingleTrigger chart)
  {steps : List (List Transition)} {final : List String}
  (stable : StatemateStable chart { config := config, input := [] }) (ne : input ≠ [])
  (external : ∀ (e : String), e ∈ input → ¬e ∈ internalEvents chart)
  (h : StatemateReaction chart config input steps final) :
  ∃ e, e ∈ input ∧ StatemateReaction chart config [e] steps final -/
#guard_msgs in #check SingleTrigger.reaction
/-- info: 'SC.SingleTrigger.reaction' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms SingleTrigger.reaction

/-- info: SC.SingleTrigger.run {chart : Chart} (single : SingleTrigger chart) {π : Nat → Valuation}
  (h : IsRun (statemateExternalSTS chart) π) :
  ∃ π',
    IsRun (singleEventExternalSTS chart) π' ∧
      ∀ (n : Nat),
        (π' n).config = (π n).config ∧
          (∀ (e : String), e ∈ (π' n).input → e ∈ (π n).input) ∧
            (StatemateStable chart (π' n) ↔ StatemateStable chart (π n)) -/
#guard_msgs in #check SingleTrigger.run
/-- info: 'SC.SingleTrigger.run' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms SingleTrigger.run

/-- info: SC.SingleTrigger.fair {chart : Chart} {p : Bool} {φ : Formula} (single : SingleTrigger chart)
  (h : Theorem5Hypotheses chart) (priority : C17Paper p)
  (atoms : ∀ (s : String), s ∈ φ.atoms → s ∈ chart.root.allLabels) :
  Models (statemateExternalSTS chart) InState φ ↔ FairModels (umlExternalSTS chart p) chart p φ -/
#guard_msgs in #check SingleTrigger.fair
/-- info: 'SC.SingleTrigger.fair' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms SingleTrigger.fair
