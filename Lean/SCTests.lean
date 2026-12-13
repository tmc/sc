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

example : UniqueLabels parallel := by
  simp [parallel, orState, andState, leaf, uniqueLabels_mk, hasLabel_mk]

example : LegalConfiguration parallel parallel.initialConfiguration := by decide
example : higherPriorityBySourceNesting parallel left right ∧
    higherPriorityBySourceNesting parallel right left := by decide
example : ¬ higherPriority parallel .uml left right ∧
    ¬ higherPriority parallel .uml right left := by decide

end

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
