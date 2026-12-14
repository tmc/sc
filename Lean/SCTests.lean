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

-- The loop in choice prevents some reactions from finishing. Finite
-- reachability still exhausts both valuations.
example : explore choice .statemate [] "A" 0 = .reachable [] := by decide
example : explore choice .statemate [] "B" 0 = .unknown := by decide
example : explore choice .statemate [] "B" 1 =
    .reachable [.fire [completion "exit" "A" "B"]] := by decide +kernel
example : (explore choice .statemate [] "C" 2).verdict = some false := by decide +kernel

private def loopModel : Explore.Model := ⟨choice, .statemate, []⟩

-- Dropping the exit branch would make this false invariant pass.
example : ¬ loopModel.Closed (·.contains "C") [loopModel.initial] := by decide +kernel
example : ¬ loopModel.Closed (·.contains "C") [] := by decide

end

section
open SC.Explore SC.Examples

-- The event i can only come from send. It arrives at B, too late to
-- take retry at A. The search must keep i even with alphabet ["go"].
private def relay : Chart :=
  ⟨orState "r" "A" [leaf "A", leaf "B", leaf "C", leaf "D"],
    [tr "send" "A" "go" "B" ["i"], tr "recv" "B" "i" "C",
     tr "retry" "A" "i" "D"]⟩

private theorem relay_hyp : Theorem5Hypotheses relay := by constructor <;> decide +kernel

example : ∃ π, IsRun (umlExternalSTS relay true) π ∧ UMLFair relay true π ∧
    ∃ n, UMLInState (π n) "C" := by
  have answer : (explore relay .singleEvent relay.externalTriggers "C").verdict =
      some true := by decide +kernel
  exact (explore_fair_iff relay_hyp Model.covers_externalTriggers (by decide) answer).mpr rfl

example : ¬ ∃ π, IsRun (umlExternalSTS relay true) π ∧ UMLFair relay true π ∧
    ∃ n, UMLInState (π n) "D" := by
  have answer : (explore relay .singleEvent relay.externalTriggers "D").verdict =
      some false := by decide +kernel
  simpa using explore_fair_iff relay_hyp Model.covers_externalTriggers (by decide) answer

private def batch : Model := ⟨relay, .statemate, ["go", "go", "i", "noop"]⟩
private def single : Model := { batch with mode := .singleEvent }

example : relay.externalTriggers = ["go"] := by decide
example : batch.CoversInputs := by decide
example : ¬ (Model.mk relay .singleEvent ["i"]).CoversInputs := by decide
example : (batch.search (·.contains "C") 2).verdict = none := by decide +kernel
example : (batch.search (·.contains "C") 3).verdict = some true := by decide +kernel
example : (batch.search (·.contains "B") 2).verdict = some true := by decide +kernel

-- Replay checks the requested actions even when the events are unsorted
-- or repeated. Only the set of pending events affects the next step.
private def arrival := Explore.Action.arrive ["noop", "go", "noop"]
example : batch.replay [arrival, .fire [tr "send" "A" "go" "B" ["i"]]] =
    some ⟨["B", "r"], ["i"]⟩ := by decide +kernel
example : single.replay [arrival] = none := by decide
example : batch.replay [.arrive ["i"]] = none := by decide
example : batch.replay [.arrive ["absent"]] = none := by decide
example : batch.replay [.arrive []] = none := by decide
example : batch.replay [.fire []] = none := by decide
example : batch.replay [.arrive ["go"], .arrive ["noop"]] = none := by decide
example : batch.replay [arrival, .fire []] = none := by decide +kernel
example : batch.replay [.arrive ["noop"], .fire []] = some batch.initial := by decide +kernel

end

section
open SC.Explore SC.Examples.CompletionJoin

-- The batch witness needs six moves. The single-event closure needs ten.
#guard explore chart .statemate chart.externalTriggers "x1" 5 = .unknown
#guard explore chart .statemate chart.externalTriggers "x1" 6 = .reachable
  [.arrive ["e", "f"], .fire [te, tf], .fire [tc], .fire [ti], .arrive ["g"], .fire [join]]
#guard compareDelivery chart (maxDepth := 9) = .unknown
#guard compareDelivery chart ["e", "f"] = .agree

-- Recheck the returned invariant directly, without running the search
-- while checking its initial state, goal exclusion and successors.
private def valid : Comparison → Bool
  | .different s trace vs =>
    let single := Model.mk chart .singleEvent chart.externalTriggers
    let batch := Model.mk chart .statemate chart.externalTriggers
    decide (single.Closed (·.contains s) vs) &&
      (batch.replay trace).any (fun v => v.config.contains s)
  | _ => false

#guard valid (compareDelivery chart (maxDepth := 10))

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

-- Reachability and delivery.

/-- info: SC.Explore.Model.move_iff {m : Explore.Model} {v w : Valuation} : m.Move v w ↔ ∃ a, m.Allowed v a ∧ m.after v a = w -/
#guard_msgs in #check Explore.Model.move_iff
/-- info: 'SC.Explore.Model.move_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Explore.Model.move_iff

/-- info: SC.Explore.Model.reaches_iff {m : Explore.Model} {v : Valuation} {n : Nat} :
  m.Reaches n v ↔ ∃ trace, trace.length = n ∧ m.replay trace = some v -/
#guard_msgs in #check Explore.Model.reaches_iff
/-- info: 'SC.Explore.Model.reaches_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Explore.Model.reaches_iff

/-- info: SC.Explore.Model.Closed.excludes {m : Explore.Model} {goal : List String → Bool} {vs : List Valuation}
  (closed : m.Closed goal vs) (n : Nat) : ¬m.Hits goal n -/
#guard_msgs in #check Explore.Model.Closed.excludes
/-- info: 'SC.Explore.Model.Closed.excludes' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Explore.Model.Closed.excludes

/-- info: SC.Explore.Model.search_reachable {m : Explore.Model} {goal : List String → Bool} {limit : Nat}
  {trace : List Explore.Action} (h : m.search goal limit = Explore.Result.reachable trace) :
  (∃ v, m.replay trace = some v ∧ goal v.config = true) ∧
    trace.length ≤ limit ∧ ∀ (n : Nat), m.Hits goal n → trace.length ≤ n -/
#guard_msgs in #check Explore.Model.search_reachable
/-- info: 'SC.Explore.Model.search_reachable' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Explore.Model.search_reachable

/-- info: SC.Explore.Model.search_unreachable {m : Explore.Model} {goal : List String → Bool} {vs : List Valuation} {limit : Nat}
  (h : m.search goal limit = Explore.Result.unreachable vs) :
  m.Closed goal vs ∧ ∀ (v : Valuation), v ∈ vs → ∃ k, m.Reaches k v -/
#guard_msgs in #check Explore.Model.search_unreachable
/-- info: 'SC.Explore.Model.search_unreachable' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Explore.Model.search_unreachable

/-- info: SC.Explore.Model.search_unknown {m : Explore.Model} {goal : List String → Bool} {limit : Nat}
  (h : m.search goal limit = Explore.Result.unknown) (n : Nat) : n ≤ limit → ¬m.Hits goal n -/
#guard_msgs in #check Explore.Model.search_unknown
/-- info: 'SC.Explore.Model.search_unknown' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Explore.Model.search_unknown

/-- info: SC.Explore.Model.search_iff {m : Explore.Model} {goal : List String → Bool} {limit : Nat} :
  (∃ trace, m.search goal limit = Explore.Result.reachable trace) ↔ ∃ n, n ≤ limit ∧ m.Hits goal n -/
#guard_msgs in #check Explore.Model.search_iff
/-- info: 'SC.Explore.Model.search_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Explore.Model.search_iff

/-- info: SC.Explore.Model.search_complete {m : Explore.Model} {goal : List String → Bool} {limit : Nat}
  (sc : IsStatechart m.chart) (le : m.bound ≤ limit) : m.search goal limit ≠ Explore.Result.unknown -/
#guard_msgs in #check Explore.Model.search_complete
/-- info: 'SC.Explore.Model.search_complete' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Explore.Model.search_complete

/-- info: SC.explore_iff {chart : Chart} {mode : Explore.Mode} {alphabet : List String} {target : String} {maxDepth : Nat}
  {b : Bool} (h : (explore chart mode alphabet target maxDepth).verdict = some b) :
  { chart := chart, mode := mode, alphabet := alphabet }.Activates target ↔ b = true -/
#guard_msgs in #check explore_iff
/-- info: 'SC.explore_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms explore_iff

/-- info: SC.compareDelivery_correct (chart : Chart) (alphabet : List String) (limit : Nat) :
  have single := { chart := chart, mode := Explore.Mode.singleEvent, alphabet := alphabet };
  have batch := { chart := chart, mode := Explore.Mode.statemate, alphabet := alphabet };
  match compareDelivery chart alphabet limit with
  | Explore.Comparison.different s trace vs =>
    (∃ v, batch.replay trace = some v ∧ s ∈ v.config) ∧
      single.Closed (fun x => x.contains s) vs ∧
        trace.length ≤ limit ∧
          ∀ (n : Nat) (v : Valuation),
            batch.Reaches n v → ∀ (x : String), x ∈ v.config → ¬single.Activates x → trace.length ≤ n
  | Explore.Comparison.agree => ∀ (s : String), batch.Activates s ↔ single.Activates s
  | Explore.Comparison.unknown => IsStatechart chart → limit < batch.bound -/
#guard_msgs in #check compareDelivery_correct
/-- info: 'SC.compareDelivery_correct' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms compareDelivery_correct

/-- info: SC.exists_statemate_step {chart : Chart} (sc : IsStatechart chart) {config : List String}
  (legal : LegalConfiguration chart.root config) (input : List String) :
  ∃ step, IsStep chart SemanticsVariant.statemate config input step -/
#guard_msgs in #check exists_statemate_step
/-- info: 'SC.exists_statemate_step' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms exists_statemate_step

/-- info: SC.Explore.Model.Reaches.run {m : Explore.Model} {v : Valuation} {n : Nat} (h : m.Reaches n v)
  (sc : IsStatechart m.chart) : ∃ π, IsRun (m.mode.system m.chart) π ∧ π n = v -/
#guard_msgs in #check Explore.Model.Reaches.run
/-- info: 'SC.Explore.Model.Reaches.run' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Explore.Model.Reaches.run

/-- info: SC.Explore.Model.of_run {m : Explore.Model} (sc : IsStatechart m.chart) (cover : m.CoversInputs) {π : Nat → Valuation}
  (run : IsRun (m.mode.system m.chart) π) (n : Nat) : ∃ k, k ≤ n ∧ ∃ v, m.Reaches k v ∧ (π n).config = v.config -/
#guard_msgs in #check Explore.Model.of_run
/-- info: 'SC.Explore.Model.of_run' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Explore.Model.of_run

/-- info: SC.Explore.Model.search_run_iff {m : Explore.Model} (sc : IsStatechart m.chart) (cover : m.CoversInputs)
  {goal : List String → Bool} {limit : Nat} :
  (∃ trace, m.search goal limit = Explore.Result.reachable trace) ↔
    ∃ π, IsRun (m.mode.system m.chart) π ∧ ∃ n, n ≤ limit ∧ goal (π n).config = true -/
#guard_msgs in #check Explore.Model.search_run_iff
/-- info: 'SC.Explore.Model.search_run_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Explore.Model.search_run_iff

/-- info: SC.explore_fair_iff {chart : Chart} {alphabet : List String} {s : String} {limit : Nat} {b : Bool}
  (h : Theorem5Hypotheses chart)
  (cover : { chart := chart, mode := Explore.Mode.singleEvent, alphabet := alphabet }.CoversInputs)
  (label : s ∈ chart.root.allLabels)
  (answer : (explore chart Explore.Mode.singleEvent alphabet s limit).verdict = some b) :
  (∃ π, IsRun (umlExternalSTS chart true) π ∧ UMLFair chart true π ∧ ∃ n, UMLInState (π n) s) ↔ b = true -/
#guard_msgs in #check explore_fair_iff
/-- info: 'SC.explore_fair_iff' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms explore_fair_iff

/-- info: SC.Examples.CompletionJoin.shortest :
  (∃ π, IsRun (statemateExternalSTS Examples.CompletionJoin.chart) π ∧ InState (π 6) "x1") ∧
    (∀ (π : Nat → Valuation),
        IsRun (statemateExternalSTS Examples.CompletionJoin.chart) π → ∀ (n : Nat), InState (π n) "x1" → 6 ≤ n) ∧
      ¬∃ π, IsRun (singleEventExternalSTS Examples.CompletionJoin.chart) π ∧ ∃ n, InState (π n) "x1" -/
#guard_msgs in #check Examples.CompletionJoin.shortest
/-- info: 'SC.Examples.CompletionJoin.shortest' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Examples.CompletionJoin.shortest

/-- info: SC.Examples.Crossed.constraints :
  C1 Examples.Crossed.chart ∧
    C2 Examples.Crossed.chart ∧
      C3 Examples.Crossed.chart ∧
        C4 Examples.Crossed.chart ∧
          C5 Examples.Crossed.chart ∧
            C6Strict Examples.Crossed.chart ∧
              C7 Examples.Crossed.chart ∧ C9 Examples.Crossed.chart ∧ C11 Examples.Crossed.chart -/
#guard_msgs in #check Examples.Crossed.constraints
/-- info: 'SC.Examples.Crossed.constraints' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Examples.Crossed.constraints

/-- info: SC.Examples.Crossed.cycle :
  Prec Examples.Crossed.chart (fun x => True) "e" "f" ∧
    Prec Examples.Crossed.chart (fun x => True) "f" "e" ∧ ¬C12Paper Examples.Crossed.chart -/
#guard_msgs in #check Examples.Crossed.cycle
/-- info: 'SC.Examples.Crossed.cycle' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Examples.Crossed.cycle

/-- info: SC.Examples.Crossed.component :
  ∃ X, SequentialComponent Examples.Crossed.chart.root X ∧ ∀ (s : String), s ∈ Examples.neverX1.atoms → s ∈ X -/
#guard_msgs in #check Examples.Crossed.component
/-- info: 'SC.Examples.Crossed.component' depends on axioms: [propext] -/
#guard_msgs in #print axioms Examples.Crossed.component

/-- info: SC.Examples.Crossed.hypotheses : Theorem5Hypotheses Examples.Crossed.chart -/
#guard_msgs in #check Examples.Crossed.hypotheses
/-- info: 'SC.Examples.Crossed.hypotheses' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Examples.Crossed.hypotheses

/-- info: SC.Examples.Crossed.fair_run :
  ∃ π,
    IsRun (umlExternalSTS Examples.Crossed.chart true) π ∧
      UMLFair Examples.Crossed.chart true π ∧ ∃ n, UMLInState (π n) "a1" -/
#guard_msgs in #check Examples.Crossed.fair_run
/-- info: 'SC.Examples.Crossed.fair_run' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Examples.Crossed.fair_run

/-- info: SC.Examples.Crossed.separation :
  ¬Models (statemateExternalSTS Examples.Crossed.chart) InState Examples.neverX1 ∧
    FairModels (umlExternalSTS Examples.Crossed.chart true) Examples.Crossed.chart true Examples.neverX1 -/
#guard_msgs in #check Examples.Crossed.separation
/-- info: 'SC.Examples.Crossed.separation' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Examples.Crossed.separation
