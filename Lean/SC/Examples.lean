import SC.Coincidence

namespace SC.Examples

-- Executable checks against the Go tests of the reconciled semantics
-- (semantics/v1/reconciled_test.go, reconciled_constraints_test.go,
-- reconciled_crosscheck_test.go and reconciled_fixes_test.go).

def leaf (label : String) : State := ⟨label, .basic, [], none, []⟩

-- orState label default children is an OR state entered at default.
def orState (label default : String) (children : List State) : State :=
  ⟨label, .or, children, some default, []⟩

def andState (label : String) (children : List State) : State :=
  ⟨label, .and, children, none, []⟩

-- tr label source event target generated is a single-source transition.
def tr (label source event target : String) (generated : List String := []) : Transition :=
  ⟨label, [source], [target], some event, generated⟩

-- completion label source target is a transition without a trigger.
def completion (label source target : String) : Transition :=
  ⟨label, [source], [target], none, []⟩

def stepLabels (steps : List (List Transition)) : List (List String) :=
  steps.map (·.map Transition.label)

def _root_.SC.Chart.initial (chart : Chart) : List String :=
  chart.root.initialConfiguration

-- Figure 1 (reconciled_test.go TestReconciledFigure1Semantics). The Go
-- test uses an AND root; the paper requires an OR root (Sect. 2.1).

def figure1 : Chart where
  root := andState "__root__" [
    orState "left" "s1" [leaf "s1", leaf "s2"],
    orState "middle" "s3" [leaf "s3", leaf "s4"],
    orState "right" "s5" [leaf "s5", leaf "s6"]]
  transitions := [
    tr "left_e" "s1" "e" "s2" ["i"],
    tr "middle_i" "s3" "i" "s4",
    tr "right_f" "s5" "f" "s6"]

def figure1Final : List String := ["__root__", "left", "middle", "right", "s2", "s4", "s6"]

#guard figure1.initial = ["__root__", "left", "middle", "right", "s1", "s3", "s5"]

-- Fixpoint: one reaction, one step taking all three transitions.
#guard (runFixpoint figure1 figure1.initial ["e", "f"]).map (fun r => (stepLabels r.steps, r.config)) =
  [([["left_e", "middle_i", "right_f"]], figure1Final)]

-- STATEMATE: one reaction, {left_e, right_f} then {middle_i}.
#guard (runStatemate figure1 figure1.initial ["e", "f"]).map (fun r => (stepLabels r.steps, r.config)) =
  [([["left_e", "right_f"], ["middle_i"]], figure1Final)]

-- Single-event STATEMATE: two reactions, one per event order.
#guard (runSingleEvent figure1 figure1.initial ["e", "f"]).length = 2
#guard (runSingleEvent figure1 figure1.initial ["e", "f"]).all (·.config == figure1Final)

-- UML: two reactions of three steps, starting with left_e or right_f.
#guard (runUML figure1 true figure1.initial [] ["e", "f"]).length = 2
#guard (runUML figure1 true figure1.initial [] ["e", "f"]).all (fun r =>
  r.steps.length == 3 && r.config == figure1Final && !r.diverged)
#guard ((runUML figure1 true figure1.initial [] ["e", "f"]).filterMap
  (fun r => (stepLabels r.steps).head?)) = [["left_e"], ["right_f"]]

-- No reaction diverges.
#guard !(runStatemate figure1 figure1.initial ["e", "f"]).any (·.diverged)
#guard !(runSingleEvent figure1 figure1.initial ["e", "f"]).any (·.diverged)

-- Figure 1 meets every constraint.
#guard violatedConstraints figure1 true = []

-- Constraint charts (reconciled_constraints_test.go). Each violates its
-- constraint with internal priority on; chartC3 without it violates C17.

def chartC1 : Chart :=
  ⟨orState "__root__" "A" [leaf "A", leaf "B"], [completion "complete" "A" "B"]⟩

def chartC2 : Chart :=
  ⟨andState "__root__" [orState "left" "A" [leaf "A", leaf "B"], orState "right" "C" [leaf "C", leaf "D"]],
    [tr "t1" "A" "e" "B" ["i"], tr "t2" "C" "i" "D" ["e"]]⟩

def chartC3 : Chart :=
  ⟨andState "__root__"
    [orState "left" "A" [leaf "A", leaf "B", leaf "C"], orState "right" "D" [leaf "D", leaf "E"]],
    [tr "external" "A" "e" "B", tr "internal" "A" "i" "C", tr "generate" "D" "f" "E" ["i"]]⟩

def chartC4 : Chart :=
  ⟨orState "__root__" "A" [leaf "A", leaf "B", leaf "C"],
    [tr "trigger" "A" "e" "B" ["i"], tr "inconsistent" "B" "i" "C"]⟩

def chartC5 : Chart :=
  ⟨andState "__root__"
    [orState "left" "A" [leaf "A", leaf "B", leaf "C"], orState "right" "D" [leaf "D", leaf "E"]],
    [tr "external" "A" "f" "B", tr "internal" "B" "i" "C", tr "trigger" "D" "e" "E" ["i"]]⟩

def chartC6 : Chart :=
  ⟨andState "__root__"
    [orState "left" "A" [leaf "A", leaf "B"], orState "middle" "D" [leaf "D", leaf "E"],
      orState "right" "X" [leaf "X", leaf "Y", leaf "Z"]],
    [tr "left_e" "A" "e" "B" ["i"], tr "middle_f" "D" "f" "E" ["j"], tr "right_i" "X" "i" "Y",
      tr "right_j" "X" "j" "Z"]⟩

def chartC7 : Chart :=
  ⟨orState "__root__" "A" [leaf "A", leaf "B"], [completion "ab" "A" "B", completion "ba" "B" "A"]⟩

-- Starting in parent-first order must detect the same cycle after two steps.
private def cycleTrace (r : Reaction) := (stepLabels r.steps, r.config, r.diverged)

#guard (runStatemate chartC7 ["__root__", "A"] []).map cycleTrace =
  [([["ab"], ["ba"]], ["A", "__root__"], true)]
#guard (runUML chartC7 false ["__root__", "A"] [] []).map cycleTrace =
  [([["ab"], ["ba"]], ["A", "__root__"], true)]

def chartC8 : Chart :=
  ⟨andState "__root__"
    [orState "left" "A" [leaf "A", leaf "B", leaf "C"], orState "right" "D" [leaf "D", leaf "E"]],
    [completion "complete" "A" "B", tr "internal" "B" "i" "C", tr "generate" "D" "e" "E" ["i"]]⟩

def chartC9 : Chart :=
  ⟨orState "__root__" "A" [leaf "A", leaf "B", leaf "C"],
    [tr "external" "A" "e" "B", completion "complete" "A" "C"]⟩

def chartC10 : Chart :=
  ⟨andState "__root__"
    [orState "left" "A" [leaf "A", leaf "B", leaf "C"], orState "right" "D" [leaf "D", leaf "E"]],
    [completion "complete" "A" "B", tr "internal" "A" "i" "C", tr "generate" "D" "e" "E" ["i"]]⟩

def chartC11 : Chart :=
  ⟨orState "__root__" "P" [orState "P" "A" [leaf "A", leaf "B"], leaf "C"],
    [completion "ab" "A" "B", completion "pc" "P" "C"]⟩

def chartC12 : Chart :=
  ⟨orState "__root__" "A" [leaf "A", leaf "B"], [tr "ab" "A" "e" "B", tr "ba" "B" "f" "A"]⟩

def chartC12InternalExternal : Chart :=
  ⟨andState "__root__"
    [orState "left" "A" [leaf "A", leaf "B", leaf "C"],
      orState "mid" "X" [leaf "X", leaf "Y"],
      orState "right" "D" [leaf "D", leaf "E"]],
    [tr "t_e" "A" "e" "B", tr "t_i1" "A" "i" "C", tr "t_i2" "X" "i" "Y",
      tr "t_i3" "B" "i" "A", tr "gen" "D" "f" "E" ["i"]]⟩

def chartC12Internal : Chart :=
  ⟨andState "__root__"
    [orState "left" "A" [leaf "A", leaf "B", leaf "C"],
      orState "mid" "X" [leaf "X", leaf "Y", leaf "Z"],
      orState "right" "D" [leaf "D", leaf "E"]],
    [tr "li" "A" "i" "B", tr "lj" "A" "j" "C", tr "mi" "X" "i" "Y",
      tr "mj" "X" "j" "Z", tr "gen" "D" "e" "E" ["i", "j"]]⟩

def chartC13 : Chart :=
  ⟨orState "__root__" "P" [orState "P" "A" [leaf "A", leaf "B"], leaf "C"],
    [tr "ab" "A" "e" "B", tr "pc" "P" "e" "C"]⟩

def chartC14 : Chart :=
  ⟨orState "__root__" "A" [leaf "A", leaf "B"], [tr "generate-many" "A" "e" "B" ["i", "j"]]⟩

def chartC15 : Chart :=
  ⟨andState "__root__" [orState "left" "A" [leaf "A", leaf "B"], orState "right" "D" [leaf "D", leaf "E"]],
    [tr "left_e" "A" "e" "B" ["i"], tr "right_e" "D" "e" "E" ["j"]]⟩

def chartC16 : Chart :=
  ⟨andState "__root__"
    [orState "left" "A" [leaf "A", leaf "B"], orState "middle" "D" [leaf "D", leaf "E"],
      orState "right" "F" [leaf "F", leaf "G"]],
    [completion "complete" "A" "B", tr "internal" "D" "i" "E", tr "generate" "F" "e" "G" ["i"]]⟩

#guard .c1 ∈ violatedConstraints chartC1 true
#guard .c2 ∈ violatedConstraints chartC2 true
#guard .c3 ∈ violatedConstraints chartC3 true
#guard .c4 ∈ violatedConstraints chartC4 true
#guard .c5 ∈ violatedConstraints chartC5 true
#guard .c6 ∈ violatedConstraints chartC6 true
#guard .c7 ∈ violatedConstraints chartC7 true
#guard .c8 ∈ violatedConstraints chartC8 true
#guard .c9 ∈ violatedConstraints chartC9 true
#guard .c10 ∈ violatedConstraints chartC10 true
#guard .c11 ∈ violatedConstraints chartC11 true
#guard .c12 ∈ violatedConstraints chartC12 true
#guard .c12 ∈ violatedConstraints chartC12InternalExternal true
#guard .c12 ∈ violatedConstraints chartC12Internal true
#guard .c13 ∈ violatedConstraints chartC13 true
#guard .c14 ∈ violatedConstraints chartC14 true
#guard .c14 ∉ violatedConstraints
  ⟨orState "__root__" "A" [leaf "A", leaf "B"], [tr "dup" "A" "e" "B" ["i", "i"]]⟩ true
#guard .c15 ∈ violatedConstraints chartC15 true
#guard .c16 ∈ violatedConstraints chartC16 true
#guard .c17 ∈ violatedConstraints chartC3 false
#guard .c17 ∉ violatedConstraints chartC3 true

-- Cross-check charts (reconciled_crosscheck_test.go). The Go test checks
-- that SCXML's microstep is a reconciled step except where known.

-- "descendant and ancestor": STATEMATE gives priority to close, whose
-- scope is outer, so SCXML's idle is not a STATEMATE step (known); UML
-- allows idle. The chart violates C13.
def descendantAndAncestor : Chart :=
  ⟨orState "__root__" "W" [orState "W" "Fetching" [leaf "Fetching", leaf "Idle"], leaf "Closed"],
    [tr "close" "W" "CANCEL" "Closed", tr "idle" "Fetching" "CANCEL" "Idle"]⟩

#guard stepLabels (steps descendantAndAncestor .statemate descendantAndAncestor.initial ["CANCEL"]) =
  [["close"]]
#guard stepLabels (steps descendantAndAncestor .uml descendantAndAncestor.initial ["CANCEL"]) =
  [["idle"]]
#guard violatedConstraints descendantAndAncestor false = [.c13]

-- "cross-region exit": STATEMATE prefers out; UML allows either.
def crossRegionExit : Chart :=
  ⟨orState "__root__" "Par"
    [andState "Par" [orState "R1" "a1" [leaf "a1"], orState "R2" "b1" [leaf "b1", leaf "b2"]],
      leaf "Out"],
    [tr "out" "a1" "E" "Out", tr "b" "b1" "E" "b2"]⟩

#guard stepLabels (steps crossRegionExit .statemate crossRegionExit.initial ["E"]) = [["out"]]
#guard stepLabels (steps crossRegionExit .uml crossRegionExit.initial ["E"]) = [["b"], ["out"]]

-- "join": one transition with two sources leaves both regions.
def joinChart : Chart :=
  ⟨orState "__root__" "Par"
    [andState "Par" [orState "R1" "a1" [leaf "a1"], orState "R2" "b1" [leaf "b1"]], leaf "Out"],
    [⟨"join", ["a1", "b1"], ["Out"], some "E", []⟩]⟩

#guard joinChart.initial = ["Par", "R1", "R2", "__root__", "a1", "b1"]
#guard (runStatemate joinChart joinChart.initial ["E"]).map (fun r => (stepLabels r.steps, r.config)) =
  [([["join"]], ["Out", "__root__"])]
#guard (runUML joinChart true joinChart.initial [] ["E"]).map (fun r => (stepLabels r.steps, r.config)) =
  [([["join"]], ["Out", "__root__"])]

-- "orthogonal regions": both transitions fire together.
def orthogonalRegions : Chart :=
  ⟨orState "__root__" "Par"
    [andState "Par" [orState "R1" "a1" [leaf "a1", leaf "a2"], orState "R2" "b1" [leaf "b1", leaf "b2"]]],
    [tr "a" "a1" "E" "a2", tr "b" "b1" "E" "b2"]⟩

#guard stepLabels (steps orthogonalRegions .statemate orthogonalRegions.initial ["E"]) = [["a", "b"]]
#guard stepLabels (steps orthogonalRegions .uml orthogonalRegions.initial ["E"]) = [["a", "b"]]

-- "self loop and sibling": the scope of loop W -> W is W itself, as in
-- reconciled.go scope, the same as the scope of ab, so STATEMATE allows
-- either step.
def selfLoopAndSibling : Chart :=
  ⟨orState "__root__" "W" [orState "W" "A" [leaf "A", leaf "B"]],
    [tr "loop" "W" "E" "W", tr "ab" "A" "E" "B"]⟩

#guard transitionScope selfLoopAndSibling.root (tr "loop" "W" "E" "W") = some "W"
#guard stepLabels (steps selfLoopAndSibling .statemate selfLoopAndSibling.initial ["E"]) =
  [["ab"], ["loop"]]
#guard stepLabels (steps selfLoopAndSibling .uml selfLoopAndSibling.initial ["E"]) = [["ab"]]

-- N15 (reconciled_fixes_test.go TestReactionsManyCandidates): 64
-- self-loops from the active state. With no input the fixpoint
-- semantics has one reaction, the empty step.
def manyCandidates : Chart :=
  ⟨orState "__root__" "A" [leaf "A"],
    (List.range 64).map fun i => tr s!"t{i}" "A" s!"e{i}" "A"⟩

#guard (runFixpoint manyCandidates manyCandidates.initial []).map
  (fun r => (stepLabels r.steps, r.config)) = [([[]], ["A", "__root__"])]

-- The proved coincidence applies to "orthogonal regions": it has no
-- completion transitions and generates no events.
#guard decide (C1 orthogonalRegions)
#guard (runFixpoint orthogonalRegions orthogonalRegions.initial ["E"]).map (·.config) =
  (runStatemate orthogonalRegions orthogonalRegions.initial ["E"]).map (·.config)

-- Lemma 1 as printed (Sect. 5.2) is false. Taking t: A → B from
-- {root, P, A} leaves the root active, but t counts as entering it, since
-- the root is in dcomp({scope(t)} ∪ target(t)) = dcomp({P, B}); the sum
-- is 1 - 0 + 1 = 2.
def lemma1Chart : Chart :=
  ⟨orState "__root__" "P" [orState "P" "A" [leaf "A", leaf "B"], leaf "C"], [tr "t" "A" "e" "B"]⟩

theorem lemma1Chart_isStatechart : IsStatechart lemma1Chart where
  unique := by simp [lemma1Chart, orState, leaf, uniqueLabels_mk, hasLabel_mk]
  orDefaults := by
    simp [lemma1Chart, orState, leaf, allOrStatesHaveDefault_mk, State.hasOrDefault,
      State.childLabels]
  leaves := by simp [lemma1Chart, orState, leaf, basicLeaves_mk]
  rootOr := rfl
  sources := by decide
  targets := by decide
  consistentSources := by decide
  consistentTargets := by decide

theorem lemma1_statement_false : ¬ lemma1_statement := by
  intro h
  have := h lemma1Chart .statemate lemma1Chart.initial _ "__root__" [[tr "t" "A" "e" "B"]]
    lemma1Chart_isStatechart (.cons _ ["e"] _ _ _ (by decide) (.nil _))
  revert this
  decide

-- Corollary 4 (Sect. 5.5) is false without constraints. In
-- "descendant and ancestor", which violates only C13, seStatemate never
-- enters Idle: close has priority over idle and the two are
-- inconsistent. UML prefers idle, the transition with the innermost
-- source, and enters Idle after the first CANCEL.

theorem descendantAndAncestor_isStatechart : IsStatechart descendantAndAncestor where
  unique := by simp [descendantAndAncestor, orState, leaf, uniqueLabels_mk, hasLabel_mk]
  orDefaults := by
    simp [descendantAndAncestor, orState, leaf, allOrStatesHaveDefault_mk, State.hasOrDefault,
      State.childLabels]
  leaves := by simp [descendantAndAncestor, orState, leaf, basicLeaves_mk]
  rootOr := rfl
  sources := by decide
  targets := by decide
  consistentSources := by decide
  consistentTargets := by decide

-- G ¬in(Idle), written ¬(true U in(Idle)).
def neverIdle : Formula :=
  .not (.until (.not (.and (.atom "Idle") (.not (.atom "Idle")))) (.atom "Idle"))

-- NoIdle holds of every seStatemate valuation reachable in
-- descendantAndAncestor.
def NoIdle (v : Valuation) : Prop :=
  "Idle" ∉ v.config ∧ ("Fetching" ∈ v.config -> "W" ∈ v.config)

private def close : Transition := tr "close" "W" "CANCEL" "Closed"
private def idle : Transition := tr "idle" "Fetching" "CANCEL" "Idle"

private theorem mem_transitions {t : Transition} (h : t ∈ descendantAndAncestor.transitions) :
    t = close ∨ t = idle := by
  simpa [descendantAndAncestor, close, idle] using h

-- No Statemate step from a NoIdle valuation takes idle.
private theorem idle_not_mem {v : Valuation} {step : List Transition} (hv : NoIdle v)
    (h : IsStep descendantAndAncestor SemanticsVariant.statemate v.config v.input step) :
    idle ∉ step := by
  intro hidle
  obtain ⟨henabled, hconsistent, _, hpriority⟩ := h
  obtain ⟨_, hrel, hev⟩ := henabled idle hidle
  have hW : "W" ∈ v.config := hv.2 (hrel "Fetching" (by decide))
  have hcancel : "CANCEL" ∈ v.input := hev "CANCEL" (by decide)
  have hclose : Enabled descendantAndAncestor v.config v.input close := by
    refine ⟨by decide, ?_, ?_⟩
    · intro s hs
      simp [close, tr] at hs
      rw [hs]
      exact hW
    · intro e he
      simp [close, tr] at he
      rw [← he]
      exact hcancel
  by_cases hc : close ∈ step
  · exact absurd (hconsistent close hc idle hidle) (by decide)
  · exact hpriority idle hidle close hclose.1 hclose hc (by decide)

private theorem singleEventMove_noIdle {v v' : Valuation}
    (h : SingleEventMove descendantAndAncestor v v') (hv : NoIdle v) : NoIdle v' := by
  cases h with
  | event => exact hv
  | step _ step _ hstep =>
      have hidle := idle_not_mem hv hstep
      have hclose : ∀ t ∈ step, t = close := by
        intro t ht
        rcases mem_transitions (hstep.1 t ht).1 with rfl | rfl
        · rfl
        · exact absurd ht hidle
      simp only [NoIdle, statemateNext, mem_nextConfig]
      constructor
      · rintro (⟨hin, _⟩ | ⟨t, ht, hent⟩)
        · exact hv.1 hin
        · rw [hclose t ht] at hent
          exact absurd hent (by decide)
      · rintro (⟨hin, hout⟩ | ⟨t, ht, hent⟩)
        · refine Or.inl ⟨hv.2 hin, fun t ht => ?_⟩
          have := hout t ht
          rw [hclose t ht] at this
          exact absurd (by decide) this
        · rw [hclose t ht] at hent
          exact absurd hent (by decide)

theorem singleEvent_neverIdle :
    Models (singleEventSTS descendantAndAncestor) InState neverIdle := by
  intro π ⟨hinit, hpath⟩
  have hall : ∀ n, NoIdle (π n) := by
    intro n
    induction n with
    | zero => rw [hinit]; exact ⟨by decide, fun _ => by decide⟩
    | succ n ih => exact singleEventMove_noIdle (hpath n) ih
  rintro ⟨k, _, hk, _⟩
  exact (hall k).1 hk

-- The UML run: CANCEL arrives, idle fires, then CANCEL arrives forever.
private def idleConfig : List String :=
  nextConfig descendantAndAncestor.root descendantAndAncestor.initial [idle]

private def umlIdleRun : Nat -> UMLValuation
  | 0 => ⟨descendantAndAncestor.initial, []⟩
  | 1 => ⟨descendantAndAncestor.initial, ["CANCEL"]⟩
  | n + 2 => ⟨idleConfig, List.replicate n "CANCEL"⟩

theorem uml_not_neverIdle (internalPriority : Bool) :
    ¬ Models (umlSTS descendantAndAncestor internalPriority) UMLInState neverIdle := by
  intro h
  have hrun : IsRun (umlSTS descendantAndAncestor internalPriority) umlIdleRun := by
    refine ⟨rfl, fun i => ?_⟩
    match i with
    | 0 => exact UMLMove.event _ ["CANCEL"] (by decide)
    | 1 =>
        have hq : enqueue internalPriority [] [] = [] := by cases internalPriority <;> rfl
        have := UMLMove.step (chart := descendantAndAncestor) (internalPriority := internalPriority)
          descendantAndAncestor.initial "CANCEL" [] [idle] [] (by decide) (by decide) (by decide)
        rw [hq] at this
        exact this
    | n + 2 =>
        have := UMLMove.event (chart := descendantAndAncestor)
          (internalPriority := internalPriority) (umlIdleRun (n + 2)) ["CANCEL"] (by decide)
        simp only [umlIdleRun, ← List.replicate_succ'] at this
        exact this
  have hidle : Sat UMLInState umlIdleRun 2 (.atom "Idle") := by
    show "Idle" ∈ idleConfig
    decide
  exact h umlIdleRun hrun ⟨2, by decide, hidle, fun i _ _ => by simp [Sat]⟩

theorem corollary4_statement_false : ¬ corollary4_statement := by
  intro h
  exact uml_not_neverIdle false
    ((h descendantAndAncestor false neverIdle descendantAndAncestor_isStatechart).mp
      singleEvent_neverIdle)

-- The chart meets every constraint the paper lists for Theorems 5 and 6
-- except C13.
#guard decide (C8 descendantAndAncestor ∧ C10 descendantAndAncestor ∧
  ¬ C13Paper descendantAndAncestor ∧ C14 descendantAndAncestor ∧
  C15Paper descendantAndAncestor ∧ C16 descendantAndAncestor)

-- Theorem 1 (Sect. 5.2) is false: (ii) fails from the initial
-- configuration of a chart meeting C1-C6. Event e takes a and b; a
-- generates p, which triggers the self-loop v, and b triggers c, which
-- generates p again, so v is taken in two steps. Each time v generates
-- i. The first i takes t: s0 → s, the second takes u: s → s2. The
-- fixpoint step cannot take u, since s is not active before it, so the
-- Statemate reaction ends in s2 and every fixpoint reaction stays out of
-- it. The paper's proof shows sources stay in the configuration using
-- C4 and C5, which cover a source entered by an external transition,
-- and C6, which covers an internal one entered by a transition with a
-- different trigger; here t and u have the same trigger, v.
def twiceTriggered : Chart :=
  ⟨orState "__root__" "par" [andState "par" [
      orState "RA" "a1" [leaf "a1", leaf "a2"],
      orState "RB" "b1" [leaf "b1", leaf "b2"],
      orState "RV" "w1" [leaf "w1"],
      orState "RC" "c1" [leaf "c1", leaf "c2"],
      orState "RS" "s0" [leaf "s0", leaf "s", leaf "s2"]]],
    [tr "a" "a1" "e" "a2" ["p"], tr "b" "b1" "e" "b2" ["q"], tr "v" "w1" "p" "w1" ["i"],
      tr "c" "c1" "q" "c2" ["p"], tr "t" "s0" "i" "s", tr "u" "s" "i" "s2"]⟩

theorem twiceTriggered_isStatechart : IsStatechart twiceTriggered where
  unique := by
    simp [twiceTriggered, orState, andState, leaf, uniqueLabels_mk, hasLabel_mk, or_imp,
      forall_and]
  orDefaults := by
    simp [twiceTriggered, orState, andState, leaf, allOrStatesHaveDefault_mk,
      State.hasOrDefault, State.childLabels]
  leaves := by simp [twiceTriggered, orState, andState, leaf, basicLeaves_mk]
  rootOr := rfl
  sources := by decide
  targets := by decide
  consistentSources := by decide
  consistentTargets := by decide

theorem twiceTriggered_constraints : ConstraintsC1C6 twiceTriggered :=
  ⟨by decide, by decide, by decide, by decide, by decide, by decide⟩

#guard stepLabels ((runStatemate twiceTriggered twiceTriggered.initial ["e"]).map (·.steps)).head! =
  [["a", "b"], ["v", "c"], ["v", "t"], ["u"]]
#guard (runFixpoint twiceTriggered twiceTriggered.initial ["e"]).map (fun r => stepLabels r.steps) =
  [[["a", "b", "v", "c", "t"]]]

private def twiceFinal : List String :=
  [[tr "a" "a1" "e" "a2" ["p"], tr "b" "b1" "e" "b2" ["q"]],
    [tr "v" "w1" "p" "w1" ["i"], tr "c" "c1" "q" "c2" ["p"]],
    [tr "v" "w1" "p" "w1" ["i"], tr "t" "s0" "i" "s"], [tr "u" "s" "i" "s2"]].foldl
    (nextConfig twiceTriggered.root) twiceTriggered.initial

private theorem twiceTriggered_statemate :
    StatemateLeadsto twiceTriggered ⟨twiceTriggered.initial, []⟩ ⟨twiceFinal, []⟩ := by
  refine (statemateLeadsto_iff (by decide) (by decide)).mpr
    ⟨["e"], [[tr "a" "a1" "e" "a2" ["p"], tr "b" "b1" "e" "b2" ["q"]],
      [tr "v" "w1" "p" "w1" ["i"], tr "c" "c1" "q" "c2" ["p"]],
      [tr "v" "w1" "p" "w1" ["i"], tr "t" "s0" "i" "s"], [tr "u" "s" "i" "s2"]], by decide, ?_⟩
  refine StatemateSuperstep.step _ [tr "a" "a1" "e" "a2" ["p"], tr "b" "b1" "e" "b2" ["q"]] _ _
    (by decide) (by decide) ?_
  refine StatemateSuperstep.step _ [tr "v" "w1" "p" "w1" ["i"], tr "c" "c1" "q" "c2" ["p"]] _ _
    (by decide) (by decide) ?_
  refine StatemateSuperstep.step _ [tr "v" "w1" "p" "w1" ["i"], tr "t" "s0" "i" "s"] _ _
    (by decide) (by decide) ?_
  refine StatemateSuperstep.step _ [tr "u" "s" "i" "s2"] [] _ (by decide) (by decide) ?_
  exact StatemateSuperstep.stable _ (by decide)

private theorem twiceTriggered_not_fixpoint :
    ¬ FixpointLeadsto twiceTriggered ⟨twiceTriggered.initial, []⟩ ⟨twiceFinal, []⟩ := by
  intro h
  obtain ⟨_, input, step, _, hstep, hconfig⟩ := fixpointLeadsto_iff.mp h
  have hs2 : "s2" ∈ nextConfig twiceTriggered.root twiceTriggered.initial step := by
    rw [← show twiceFinal = _ from hconfig]
    decide
  rcases mem_nextConfig.mp hs2 with ⟨hin, _⟩ | ⟨u, hu, hent⟩
  · exact absurd hin (by decide)
  · obtain ⟨hmem, hrel, _⟩ := hstep.1 u hu
    simp only [twiceTriggered, List.mem_cons, List.not_mem_nil, or_false] at hmem
    rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl
    all_goals first
      | exact absurd hent (by decide)
      | exact absurd (hrel "s" (by decide)) (by decide)

theorem theorem1_statement_false : ¬ theorem1_statement := by
  intro h
  exact twiceTriggered_not_fixpoint
    ((h twiceTriggered ⟨twiceTriggered.initial, []⟩ ⟨twiceFinal, []⟩ twiceTriggered_isStatechart
      twiceTriggered_constraints rfl (by decide) rfl (by decide)).2 twiceTriggered_statemate)

#guard decide (LegalConfiguration twiceTriggered.root twiceTriggered.initial)

-- twiceTriggered meets C6 only because C6 compares two different
-- transitions; v triggers the inconsistent t and u.
theorem twiceTriggered_not_c6Strict : ¬ C6Strict twiceTriggered := by decide

-- Theorem 1 with C6Strict is false too when the input contains an
-- internal event, which the paper's →event transition allows. With
-- input {i, r}, Statemate takes x: a1 → a2 and y: b1 → c2 in the first
-- step; x generates p, and in the second step z: c2 → c3 leaves the
-- state y entered. No fixpoint step takes z, since c2 is not active
-- before it, so no input leads the fixpoint semantics to c3. The chart
-- meets C1-C5 and C6Strict: y is triggered by the input, and the only
-- transition generating r, w, is inconsistent with x, so C6 never
-- compares y and z. C5 does not apply because y is internal.
def internalInput : Chart :=
  ⟨orState "__root__" "par" [andState "par" [
      orState "RA" "a1" [leaf "a1", leaf "a2"],
      orState "RB" "b1" [leaf "b1", orState "P" "c1" [leaf "c1", leaf "c2", leaf "c3"]]]],
    [tr "x" "a1" "i" "a2" ["p"], tr "w" "a1" "i" "a1" ["r"], tr "y" "b1" "r" "c2",
      tr "z" "c2" "p" "c3"]⟩

theorem internalInput_isStatechart : IsStatechart internalInput where
  unique := by
    simp [internalInput, orState, andState, leaf, uniqueLabels_mk, hasLabel_mk, or_imp,
      forall_and]
  orDefaults := by
    simp [internalInput, orState, andState, leaf, allOrStatesHaveDefault_mk,
      State.hasOrDefault, State.childLabels]
  leaves := by simp [internalInput, orState, andState, leaf, basicLeaves_mk]
  rootOr := rfl
  sources := by decide
  targets := by decide
  consistentSources := by decide
  consistentTargets := by decide

#guard ((runStatemate internalInput internalInput.initial ["i", "r"]).map
    (fun r => stepLabels r.steps)).contains [["x", "y"], ["z"]]

private def internalInputFinal : List String :=
  nextConfig internalInput.root
    (nextConfig internalInput.root internalInput.initial
      [tr "x" "a1" "i" "a2" ["p"], tr "y" "b1" "r" "c2"])
    [tr "z" "c2" "p" "c3"]

private theorem internalInput_statemate :
    StatemateLeadsto internalInput ⟨internalInput.initial, []⟩ ⟨internalInputFinal, []⟩ := by
  refine (statemateLeadsto_iff (by decide) (by decide)).mpr
    ⟨["i", "r"], [[tr "x" "a1" "i" "a2" ["p"], tr "y" "b1" "r" "c2"],
      [tr "z" "c2" "p" "c3"]], by decide, ?_⟩
  refine StatemateSuperstep.step _ [tr "x" "a1" "i" "a2" ["p"], tr "y" "b1" "r" "c2"] _ _
    (by decide) (by decide) ?_
  refine StatemateSuperstep.step _ [tr "z" "c2" "p" "c3"] [] _ (by decide) (by decide) ?_
  exact StatemateSuperstep.stable _ (by decide)

private theorem internalInput_not_fixpoint :
    ¬ FixpointLeadsto internalInput ⟨internalInput.initial, []⟩ ⟨internalInputFinal, []⟩ := by
  intro h
  obtain ⟨_, _, step, _, hstep, hconfig⟩ := fixpointLeadsto_iff.mp h
  have hc3 : "c3" ∈ nextConfig internalInput.root internalInput.initial step := by
    rw [← show internalInputFinal = _ from hconfig]
    decide
  rcases mem_nextConfig.mp hc3 with ⟨hin, _⟩ | ⟨u, hu, hent⟩
  · exact absurd hin (by decide)
  · obtain ⟨hmem, hrel, _⟩ := hstep.1 u hu
    simp only [internalInput, List.mem_cons, List.not_mem_nil, or_false] at hmem
    rcases hmem with rfl | rfl | rfl | rfl
    all_goals first
      | exact absurd hent (by decide)
      | exact absurd (hrel "c2" (by decide)) (by decide)

theorem theorem1Strict_statement_false : ¬ theorem1Strict_statement := by
  intro h
  exact internalInput_not_fixpoint
    ((h internalInput ⟨internalInput.initial, []⟩ ⟨internalInputFinal, []⟩
      internalInput_isStatechart (by decide) (by decide) (by decide) (by decide) (by decide)
      (by decide) (by decide) rfl (by decide) rfl (by decide)).2 internalInput_statemate)

-- Theorem 1(ii) also fails from valuations whose configuration is not
-- legal, which the theorem admits. From {x, y, w1, ...},
-- where x and y are siblings in the OR state P, event e takes t: x → x2
-- and w: w1 → w2, which generates i; t has left y, so t2: y → z is not
-- enabled and the Statemate reaction ends in {x2, w2, ...}. The fixpoint
-- step that takes w also enables t2, which has priority over t (its
-- scope R1 contains P) and is inconsistent with it, so no fixpoint step
-- reaches that configuration. The chart meets C1-C6; C3 does not apply
-- because x and y are inconsistent, so t and t2 do not conflict.
def illegalConfigChart : Chart :=
  ⟨orState "__root__" "par" [andState "par" [
      orState "R1" "P" [orState "P" "x" [leaf "x", leaf "x2", leaf "y"], leaf "z"],
      orState "R2" "w1" [leaf "w1", leaf "w2"]]],
    [tr "t" "x" "e" "x2", tr "t2" "y" "i" "z", tr "w" "w1" "e" "w2" ["i"]]⟩

theorem illegalConfigChart_isStatechart : IsStatechart illegalConfigChart where
  unique := by
    simp [illegalConfigChart, orState, andState, leaf, uniqueLabels_mk, hasLabel_mk, or_imp,
      forall_and]
  orDefaults := by
    simp [illegalConfigChart, orState, andState, leaf, allOrStatesHaveDefault_mk,
      State.hasOrDefault, State.childLabels]
  leaves := by simp [illegalConfigChart, orState, andState, leaf, basicLeaves_mk]
  rootOr := rfl
  sources := by decide
  targets := by decide
  consistentSources := by decide
  consistentTargets := by decide

private def illegalConfig : List String :=
  normalizeLabels ["__root__", "par", "R1", "P", "x", "y", "R2", "w1"]

private def illegalFinal : List String :=
  nextConfig illegalConfigChart.root
    (nextConfig illegalConfigChart.root illegalConfig
      [tr "t" "x" "e" "x2", tr "w" "w1" "e" "w2" ["i"]]) []

private theorem illegalConfig_statemate :
    StatemateLeadsto illegalConfigChart ⟨illegalConfig, []⟩ ⟨illegalFinal, []⟩ := by
  refine (statemateLeadsto_iff (by decide) (by decide)).mpr
    ⟨["e"], [[tr "t" "x" "e" "x2", tr "w" "w1" "e" "w2" ["i"]], []], by decide, ?_⟩
  refine StatemateSuperstep.step _ [tr "t" "x" "e" "x2", tr "w" "w1" "e" "w2" ["i"]] [[]] _
    (by decide) (by decide) ?_
  refine StatemateSuperstep.step _ [] [] _ (by decide) (by decide) ?_
  exact StatemateSuperstep.stable _ (by decide)

private theorem illegalConfig_not_fixpoint :
    ¬ FixpointLeadsto illegalConfigChart ⟨illegalConfig, []⟩ ⟨illegalFinal, []⟩ := by
  intro h
  obtain ⟨_, input, step, _, hstep, hconfig⟩ := fixpointLeadsto_iff.mp h
  have hconfig : illegalFinal = nextConfig illegalConfigChart.root illegalConfig step := hconfig
  have hmem : ∀ u ∈ step, u = tr "t" "x" "e" "x2" ∨ u = tr "t2" "y" "i" "z" ∨
      u = tr "w" "w1" "e" "w2" ["i"] := by
    intro u hu
    simpa [illegalConfigChart] using (hstep.1 u hu).1
  -- Only t enters x2 and only w enters w2.
  have htaken : ∀ s, s ∈ illegalFinal -> s ∉ illegalConfig ->
      ∃ u ∈ step, s ∈ entered illegalConfigChart.root u := by
    intro s hs hn
    rw [hconfig, mem_nextConfig] at hs
    rcases hs with ⟨hs, _⟩ | h
    · exact absurd hs hn
    · exact h
  obtain ⟨u, hu, hx2⟩ := htaken "x2" (by decide) (by decide)
  have ht : tr "t" "x" "e" "x2" ∈ step := by
    rcases hmem u hu with rfl | rfl | rfl
    · exact hu
    · exact absurd hx2 (by decide)
    · exact absurd hx2 (by decide)
  obtain ⟨u', hu', hw2⟩ := htaken "w2" (by decide) (by decide)
  have hw : tr "w" "w1" "e" "w2" ["i"] ∈ step := by
    rcases hmem u' hu' with rfl | rfl | rfl
    · exact absurd hw2 (by decide)
    · exact absurd hw2 (by decide)
    · exact hu'
  -- w generates i, which enables t2.
  have ht2 : Enabled illegalConfigChart illegalConfig
      (input ++ generatedEvents step) (tr "t2" "y" "i" "z") := by
    refine ⟨by decide, by decide, fun e he => ?_⟩
    have he : "i" = e := Option.some.inj he
    subst he
    exact List.mem_append_right _ (mem_generatedEvents.mpr ⟨_, hw, by decide⟩)
  by_cases h2 : tr "t2" "y" "i" "z" ∈ step
  · exact absurd (hstep.2.1 _ ht _ h2) (by decide)
  · exact hstep.2.2.2 _ ht _ ht2.1 ht2 h2 (by decide)

theorem theorem1_ii_fails_off_configurations :
    ¬ LegalConfiguration illegalConfigChart.root illegalConfig ∧
      StatemateLeadsto illegalConfigChart ⟨illegalConfig, []⟩ ⟨illegalFinal, []⟩ ∧
      ¬ FixpointLeadsto illegalConfigChart ⟨illegalConfig, []⟩ ⟨illegalFinal, []⟩ :=
  ⟨by decide, illegalConfig_statemate, illegalConfig_not_fixpoint⟩

-- Theorem 3 (Sect. 5.3) as printed is false: as in
-- theorem1Strict_statement_false, the →event transition admits internal
-- events. With input {i, j}, Statemate takes ti: a1 → a2 and tj: b1 → b2
-- in one step. seStatemate processes i and j one at a time, and
-- whichever comes first generates k or l, which takes tk: b1 → b3 or
-- tl: a1 → a3 and leaves the source of the other, so no sequence of
-- single-event reactions reaches a2 and b2 together. gi and gj make i and
-- j internal; their sources b4 and a4 are never active. The chart meets
-- C2-C12 and C6Strict.
def internalPair : Chart :=
  ⟨orState "__root__" "par" [andState "par" [
      orState "RA" "a1" [leaf "a1", leaf "a2", leaf "a3", leaf "a4"],
      orState "RB" "b1" [leaf "b1", leaf "b2", leaf "b3", leaf "b4"]]],
    [tr "ti" "a1" "i" "a2" ["k"], tr "tj" "b1" "j" "b2" ["l"], tr "tk" "b1" "k" "b3",
      tr "tl" "a1" "l" "a3", tr "gi" "b4" "e" "b4" ["i"], tr "gj" "a4" "f" "a4" ["j"]]⟩

theorem internalPair_isStatechart : IsStatechart internalPair where
  unique := by
    simp [internalPair, orState, andState, leaf, uniqueLabels_mk, hasLabel_mk, or_imp,
      forall_and]
  orDefaults := by
    simp [internalPair, orState, andState, leaf, allOrStatesHaveDefault_mk,
      State.hasOrDefault, State.childLabels]
  leaves := by simp [internalPair, orState, andState, leaf, basicLeaves_mk]
  rootOr := rfl
  sources := by decide
  targets := by decide
  consistentSources := by decide
  consistentTargets := by decide

theorem internalPair_constraints : ConstraintsC2C12 internalPair :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel,
    by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel,
    by decide +kernel, by decide +kernel, by decide +kernel⟩

theorem internalPair_c6Strict : C6Strict internalPair := by decide +kernel

#guard ((runStatemate internalPair internalPair.initial ["i", "j"]).map
    (fun r => stepLabels r.steps)) = [[["ti", "tj"], []]]

private def pairTi : Transition := tr "ti" "a1" "i" "a2" ["k"]
private def pairTj : Transition := tr "tj" "b1" "j" "b2" ["l"]
private def pairTk : Transition := tr "tk" "b1" "k" "b3"
private def pairTl : Transition := tr "tl" "a1" "l" "a3"
private def pairGi : Transition := tr "gi" "b4" "e" "b4" ["i"]
private def pairGj : Transition := tr "gj" "a4" "f" "a4" ["j"]

private def internalPairFinal : List String :=
  nextConfig internalPair.root
    (nextConfig internalPair.root internalPair.initial [pairTi, pairTj]) []

private theorem internalPair_statemate :
    StatemateLeadsto internalPair ⟨internalPair.initial, []⟩ ⟨internalPairFinal, []⟩ := by
  refine (statemateLeadsto_iff (by decide) (by decide)).mpr
    ⟨["i", "j"], [[pairTi, pairTj], []], by decide, ?_⟩
  refine StatemateSuperstep.step _ [pairTi, pairTj] _ _ (by decide) (by decide +kernel) ?_
  refine StatemateSuperstep.step _ [] [] _ (by decide) (by decide +kernel) ?_
  exact StatemateSuperstep.stable _ (by decide)

-- PairInv holds of every valuation seStatemate reaches from the initial
-- one: tj never follows ti while b1 is active, nor ti follows tj while a1
-- is.
private def PairInv (v : Valuation) : Prop :=
  "a4" ∉ v.config ∧ "b4" ∉ v.config ∧ ¬ ("i" ∈ v.input ∧ "j" ∈ v.input) ∧
    ¬ ("a2" ∈ v.config ∧ "b2" ∈ v.config) ∧
    ("a2" ∈ v.config -> "b1" ∈ v.config -> "k" ∈ v.input ∧ "j" ∉ v.input) ∧
    ("b2" ∈ v.config -> "a1" ∈ v.config -> "l" ∈ v.input ∧ "i" ∉ v.input)

private theorem internalPair_mem {t : Transition} (h : t ∈ internalPair.transitions) :
    t = pairTi ∨ t = pairTj ∨ t = pairTk ∨ t = pairTl ∨ t = pairGi ∨ t = pairGj := by
  simpa [internalPair, pairTi, pairTj, pairTk, pairTl, pairGi, pairGj] using h

-- An enabled transition outside a step is inconsistent with one in it.
private theorem internalPair_inconsistent {chart : Chart} {config input : List String}
    {step : List Transition} {t : Transition}
    (h : IsStep chart SemanticsVariant.statemate config input step)
    (hen : Enabled chart config input t) (hnot : t ∉ step) :
    ∃ u ∈ step, ¬ TransitionsConsistent chart.root t u ∨
      ¬ TransitionsConsistent chart.root u t := by
  apply Classical.byContradiction
  intro hno
  apply h.2.2.1 t hen.1 hen hnot
  intro a ha b hb
  rcases List.mem_cons.mp ha with ha' | ha' <;> rcases List.mem_cons.mp hb with hb' | hb'
  · subst ha' hb'
    exact Or.inl rfl
  · subst ha'
    exact Classical.byContradiction fun hc => hno ⟨b, hb', Or.inl hc⟩
  · subst hb'
    exact Classical.byContradiction fun hc => hno ⟨a, ha', Or.inr hc⟩
  · exact h.2.1 a ha' b hb'

private theorem pairInv_step {v : Valuation} {step : List Transition} (hv : PairInv v)
    (h : IsStep internalPair SemanticsVariant.statemate v.config v.input step) :
    PairInv (statemateNext internalPair v step) := by
  obtain ⟨ha4, hb4, hij, hab, hab1, hba1⟩ := hv
  have hen := h.1
  have hmem : ∀ t ∈ step,
      t = pairTi ∨ t = pairTj ∨ t = pairTk ∨ t = pairTl ∨ t = pairGi ∨ t = pairGj :=
    fun t ht => internalPair_mem (hen t ht).1
  have hgi : pairGi ∉ step := fun hg => hb4 ((hen pairGi hg).2.1 "b4" (by decide))
  have hgj : pairGj ∉ step := fun hg => ha4 ((hen pairGj hg).2.1 "a4" (by decide))
  have hti : pairTi ∈ step -> "a1" ∈ v.config ∧ "i" ∈ v.input :=
    fun ht => ⟨(hen pairTi ht).2.1 "a1" (by decide), (hen pairTi ht).2.2 "i" (by decide)⟩
  have htj : pairTj ∈ step -> "b1" ∈ v.config ∧ "j" ∈ v.input :=
    fun ht => ⟨(hen pairTj ht).2.1 "b1" (by decide), (hen pairTj ht).2.2 "j" (by decide)⟩
  -- The events a step generates.
  have hgen : ∀ e, e ∈ generatedEvents step ->
      (e = "k" ∧ pairTi ∈ step) ∨ (e = "l" ∧ pairTj ∈ step) := by
    intro e he
    obtain ⟨t, ht, het⟩ := mem_generatedEvents.mp he
    rcases hmem t ht with rfl | rfl | rfl | rfl | rfl | rfl
    · exact Or.inl ⟨by simpa [pairTi, tr] using het, ht⟩
    · exact Or.inr ⟨by simpa [pairTj, tr] using het, ht⟩
    · simp [pairTk, tr] at het
    · simp [pairTl, tr] at het
    · exact absurd ht hgi
    · exact absurd ht hgj
  have hk : pairTi ∈ step -> "k" ∈ generatedEvents step :=
    fun ht => mem_generatedEvents.mpr ⟨pairTi, ht, by decide⟩
  have hl : pairTj ∈ step -> "l" ∈ generatedEvents step :=
    fun ht => mem_generatedEvents.mpr ⟨pairTj, ht, by decide⟩
  have hnoi : "i" ∉ generatedEvents step := fun he => by
    rcases hgen _ he with ⟨h, _⟩ | ⟨h, _⟩ <;> exact absurd h (by decide)
  have hnoj : "j" ∉ generatedEvents step := fun he => by
    rcases hgen _ he with ⟨h, _⟩ | ⟨h, _⟩ <;> exact absurd h (by decide)
  -- The states a step enters or leaves.
  have ea4 : ∀ t ∈ internalPair.transitions, "a4" ∈ entered internalPair.root t -> t = pairGj := by
    decide +kernel
  have eb4 : ∀ t ∈ internalPair.transitions, "b4" ∈ entered internalPair.root t -> t = pairGi := by
    decide +kernel
  have ea2 : ∀ t ∈ internalPair.transitions, "a2" ∈ entered internalPair.root t -> t = pairTi := by
    decide +kernel
  have eb2 : ∀ t ∈ internalPair.transitions, "b2" ∈ entered internalPair.root t -> t = pairTj := by
    decide +kernel
  have ea1 : ∀ t ∈ internalPair.transitions, "a1" ∉ entered internalPair.root t := by
    decide +kernel
  have eb1 : ∀ t ∈ internalPair.transitions, "b1" ∉ entered internalPair.root t := by
    decide +kernel
  have sa1 : InScope internalPair.root pairTi "a1" ∧ InScope internalPair.root pairTl "a1" := by
    decide +kernel
  have sb1 : InScope internalPair.root pairTj "b1" ∧ InScope internalPair.root pairTk "b1" := by
    decide +kernel
  -- tk and tl are inconsistent only with transitions in their own region.
  have ck : ∀ u ∈ internalPair.transitions, ¬ TransitionsConsistent internalPair.root pairTk u ∨
      ¬ TransitionsConsistent internalPair.root u pairTk -> u = pairTj ∨ u = pairGi := by
    decide +kernel
  have cl : ∀ u ∈ internalPair.transitions, ¬ TransitionsConsistent internalPair.root pairTl u ∨
      ¬ TransitionsConsistent internalPair.root u pairTl -> u = pairTi ∨ u = pairGj := by
    decide +kernel
  simp only [PairInv, statemateNext, mem_nextConfig]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · rintro (⟨h, _⟩ | ⟨t, ht, hs⟩)
    · exact ha4 h
    · exact hgj (ea4 t (hen t ht).1 hs ▸ ht)
  · rintro (⟨h, _⟩ | ⟨t, ht, hs⟩)
    · exact hb4 h
    · exact hgi (eb4 t (hen t ht).1 hs ▸ ht)
  · exact fun ⟨hi, _⟩ => hnoi hi
  · rintro ⟨ha2 | ⟨t, ht, hs⟩, hb2 | ⟨t', ht', hs'⟩⟩
    · exact hab ⟨ha2.1, hb2.1⟩
    · obtain rfl := eb2 t' (hen t' ht').1 hs'
      exact (hab1 ha2.1 (htj ht').1).2 (htj ht').2
    · obtain rfl := ea2 t (hen t ht).1 hs
      exact (hba1 hb2.1 (hti ht).1).2 (hti ht).2
    · obtain rfl := ea2 t (hen t ht).1 hs
      obtain rfl := eb2 t' (hen t' ht').1 hs'
      exact hij ⟨(hti ht).2, (htj ht').2⟩
  · rintro (ha2 | ⟨t, ht, hs⟩) (hb1 | ⟨t', ht', hs'⟩)
    · obtain ⟨hk', -⟩ := hab1 ha2.1 hb1.1
      have hentk : Enabled internalPair v.config v.input pairTk := by
        refine ⟨by decide, fun s hs => ?_, fun e he => ?_⟩
        · simp [pairTk, tr] at hs
          exact hs ▸ hb1.1
        · simp [pairTk, tr] at he
          exact he ▸ hk'
      by_cases htk : pairTk ∈ step
      · exact absurd sb1.2 (hb1.2 pairTk htk)
      · obtain ⟨u, hu, hc⟩ := internalPair_inconsistent h hentk htk
        rcases ck u (hen u hu).1 hc with rfl | rfl
        · exact absurd sb1.1 (hb1.2 pairTj hu)
        · exact absurd hu hgi
    · exact absurd hs' (eb1 t' (hen t' ht').1)
    · obtain rfl := ea2 t (hen t ht).1 hs
      exact ⟨hk ht, hnoj⟩
    · exact absurd hs' (eb1 t' (hen t' ht').1)
  · rintro (hb2 | ⟨t, ht, hs⟩) (ha1 | ⟨t', ht', hs'⟩)
    · obtain ⟨hl', -⟩ := hba1 hb2.1 ha1.1
      have hentl : Enabled internalPair v.config v.input pairTl := by
        refine ⟨by decide, fun s hs => ?_, fun e he => ?_⟩
        · simp [pairTl, tr] at hs
          exact hs ▸ ha1.1
        · simp [pairTl, tr] at he
          exact he ▸ hl'
      by_cases htl : pairTl ∈ step
      · exact absurd sa1.2 (ha1.2 pairTl htl)
      · obtain ⟨u, hu, hc⟩ := internalPair_inconsistent h hentl htl
        rcases cl u (hen u hu).1 hc with rfl | rfl
        · exact absurd sa1.1 (ha1.2 pairTi hu)
        · exact absurd hu hgj
    · exact absurd hs' (ea1 t' (hen t' ht').1)
    · obtain rfl := eb2 t (hen t ht).1 hs
      exact ⟨hl ht, hnoi⟩
    · exact absurd hs' (ea1 t' (hen t' ht').1)

private theorem pairInv_move {v v' : Valuation} (hv : PairInv v)
    (h : SingleEventMove internalPair v v') : PairInv v' := by
  cases h with
  | event config event _ =>
      obtain ⟨ha4, hb4, _, hab, hab1, hba1⟩ := hv
      refine ⟨ha4, hb4, ?_, hab, fun ha2 hb1 => absurd (hab1 ha2 hb1).1 (by simp),
        fun hb2 ha1 => absurd (hba1 hb2 ha1).1 (by simp)⟩
      simp only [List.mem_singleton]
      rintro ⟨rfl, h⟩
      exact absurd h (by decide)
  | step _ step _ hstep => exact pairInv_step hv hstep

private theorem pairInv_chain {a b : Valuation}
    (h : UnstableChain (SingleEventMove internalPair) (StatemateStable internalPair) a b)
    (ha : PairInv a) : PairInv b := by
  induction h with
  | single _ _ hmove => exact pairInv_move ha hmove
  | cons _ _ _ hmove _ _ ih => exact ih (pairInv_move ha hmove)

private theorem pairInv_transGen {a b : Valuation}
    (h : Relation.TransGen (SingleEventLeadsto internalPair) a b) (ha : PairInv a) :
    PairInv b := by
  induction h with
  | single hab => exact pairInv_chain hab.2.2 ha
  | tail _ hbc ih => exact pairInv_chain hbc.2.2 ih

theorem theorem3_statement_false : ¬ theorem3_statement := by
  intro h
  have hreach := h internalPair ⟨internalPair.initial, []⟩ ⟨internalPairFinal, []⟩
    internalPair_isStatechart internalPair_constraints (by decide) (by decide)
    internalPair_statemate
  have hinit : PairInv ⟨internalPair.initial, []⟩ := by
    refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> decide
  exact (pairInv_transGen hreach hinit).2.2.2.1 (by decide +kernel)

-- Theorems 2 and 4 (Sect. 5.2, 5.3) as printed are false. Their R_X
-- requires related valuations to agree on stability, and a Statemate
-- superstep can change X between two unstable valuations: a fixpoint run
-- reaches an unstable valuation only from a stable one, and in twoEvents
-- below a seStatemate run reaches one only from a valuation in which X
-- has not changed. ComponentRelation drops the stability conjunct.

-- No run π matches a run π' through π' m and π' (m + 1) when no
-- valuation relates to both and each valuation of π related to
-- π' (m + 1) follows one not related to π' m.
theorem not_stutteringEquivalent_of_switch {α β : Type} {R : α -> β -> Prop} {π : Nat -> α}
    {π' : Nat -> β} {m : Nat} (hdiff : ∀ a, R a (π' m) -> ¬ R a (π' (m + 1)))
    (hpred : ∀ l, R (π l) (π' (m + 1)) -> ∃ l', l = l' + 1 ∧ ¬ R (π l') (π' m)) :
    ¬ StutteringEquivalent R π π' := by
  rintro ⟨i, k, hi, hk, hR⟩
  obtain ⟨j, hj⟩ := exists_inBlock hk (m + 1)
  have hij : ∀ j, InBlock i j (i j) := fun j => ⟨Nat.le_refl _, hi.2 j⟩
  -- m + 1 starts block j, so m ends block j - 1.
  have hstart : k j = m + 1 := by
    apply Classical.byContradiction
    intro hne
    exact hdiff _ (hR j _ m (hij j) ⟨by have := hj.1; omega, by have := hj.2; omega⟩)
      (hR j _ (m + 1) (hij j) hj)
  obtain ⟨j', rfl⟩ : ∃ j', j = j' + 1 := by
    cases j with
    | zero => rw [hk.1] at hstart; omega
    | succ j' => exact ⟨j', rfl⟩
  obtain ⟨l, hl, hnot⟩ := hpred _ (hR _ _ _ (hij (j' + 1)) hj)
  exact hnot (hR j' l m ⟨by have := hi.2 j'; omega, by omega⟩
    ⟨by have := hk.2 j'; omega, by omega⟩)

-- A valuation of a fixpoint run with input follows one without.
private theorem fixpointRun_pred {chart : Chart} {π : Nat -> Valuation}
    (hπ : IsRun (fixpointSTS chart) π) {l : Nat} (hl : ¬ FixpointStable (π l)) :
    ∃ l', l = l' + 1 ∧ FixpointStable (π l') := by
  cases l with
  | zero =>
      have h0 : π 0 = ⟨chart.root.initialConfiguration, []⟩ := hπ.1
      exact absurd (congrArg Valuation.input h0) hl
  | succ l' =>
      refine ⟨l', rfl, Classical.byContradiction fun hl' => hl ?_⟩
      have hm : FixpointMove chart (π l') (π (l' + 1)) := hπ.2 l'
      generalize π l' = v at hm hl'
      generalize π (l' + 1) = w at hm ⊢
      cases hm with
      | event => exact (hl' rfl).elim
      | step => rfl

-- From an unstable valuation a single-event move is a →step transition.
private theorem singleEventMove_of_unstable {chart : Chart} {v w : Valuation}
    (hv : ¬ StatemateStable chart v) (h : SingleEventMove chart v w) :
    ∃ step, IsStep chart SemanticsVariant.statemate v.config v.input step ∧
      w = statemateNext chart v step := by
  cases h with
  | event _ _ hs => exact absurd hs hv
  | step _ step _ hstep => exact ⟨step, hstep, rfl⟩

-- idleTail event config lists ⟨config, []⟩, ⟨config, [event]⟩,
-- ⟨config, []⟩, ...
def idleTail (event : String) (config : List String) (n : Nat) : Valuation :=
  if n % 2 = 0 then ⟨config, []⟩ else ⟨config, [event]⟩

-- A Statemate run stays in a stable configuration by reacting to an
-- event that enables no transition there. The runs below take it from
-- E, the events that trigger transitions (Sect. 2).
theorem idleTail_move {chart : Chart} {event : String} {config : List String}
    (hs : StatemateStable chart ⟨config, []⟩)
    (hstep : IsStep chart SemanticsVariant.statemate config [event] [])
    (hfix : nextConfig chart.root config [] = config) (n : Nat) :
    StatemateMove chart (idleTail event config n) (idleTail event config (n + 1)) := by
  unfold idleTail
  by_cases h : n % 2 = 0
  · rw [ite_eq_left h, ite_eq_right (by omega)]
    exact StatemateMove.event config [event] hs (List.cons_ne_nil _ _)
  · rw [ite_eq_right h, ite_eq_left (by omega)]
    have hmove := StatemateMove.step (chart := chart) ⟨config, [event]⟩ []
      (fun hs => List.cons_ne_nil _ _ hs.1) hstep
    have hnext : statemateNext chart ⟨config, [event]⟩ [] = ⟨config, []⟩ := by
      show (⟨nextConfig chart.root config [], generatedEvents []⟩ : Valuation) = _
      rw [hfix]
      rfl
    rwa [hnext] at hmove

private def twiceSteps : List (List Transition) :=
  [[tr "a" "a1" "e" "a2" ["p"], tr "b" "b1" "e" "b2" ["q"]],
    [tr "v" "w1" "p" "w1" ["i"], tr "c" "c1" "q" "c2" ["p"]],
    [tr "v" "w1" "p" "w1" ["i"], tr "t" "s0" "i" "s"], [tr "u" "s" "i" "s2"]]

-- The Statemate run of twiceTriggered that reacts to e and then idles on
-- e.
private def twiceRun (m : Nat) : Valuation :=
  if m = 0 then ⟨twiceTriggered.initial, []⟩
  else if m < 5 then
    (twiceSteps.take (m - 1)).foldl (statemateNext twiceTriggered)
      ⟨twiceTriggered.initial, ["e"]⟩
  else idleTail "e" twiceFinal (m - 5)

private theorem twiceRun_tail (n : Nat) : twiceRun (n + 5) = idleTail "e" twiceFinal n := by
  unfold twiceRun
  rw [ite_eq_right (by omega), ite_eq_right (by omega), Nat.add_sub_cancel]

private theorem twiceRun_isRun : IsRun (statemateSTS twiceTriggered) twiceRun := by
  refine ⟨rfl, fun m => ?_⟩
  show StatemateMove twiceTriggered (twiceRun m) (twiceRun (m + 1))
  match m with
  | 0 => exact StatemateMove.event _ ["e"] (by decide) (by decide)
  | 1 =>
      exact StatemateMove.step _ [tr "a" "a1" "e" "a2" ["p"], tr "b" "b1" "e" "b2" ["q"]]
        (by decide) (by decide)
  | 2 =>
      exact StatemateMove.step _ [tr "v" "w1" "p" "w1" ["i"], tr "c" "c1" "q" "c2" ["p"]]
        (by decide) (by decide)
  | 3 =>
      exact StatemateMove.step _ [tr "v" "w1" "p" "w1" ["i"], tr "t" "s0" "i" "s"]
        (by decide) (by decide)
  | 4 =>
      have hmove := StatemateMove.step (chart := twiceTriggered) (twiceRun 4)
        [tr "u" "s" "i" "s2"] (by decide) (by decide)
      rwa [show statemateNext twiceTriggered (twiceRun 4) [tr "u" "s" "i" "s2"] = twiceRun 5 by
        decide] at hmove
  | n + 5 =>
      rw [show n + 5 + 1 = n + 1 + 5 by omega, twiceRun_tail, twiceRun_tail]
      exact idleTail_move (by decide) (by decide) (by decide) n

-- The sequential component of RS.
private def twiceX : List String := ["__root__", "par", "RS", "s0", "s", "s2"]

-- In twiceRun, t leaves s0 between the unstable valuations 3 and 4.
theorem theorem2_statement_false : ¬ theorem2_statement := by
  intro h
  obtain ⟨π, hπ, hse⟩ := (h twiceTriggered twiceX twiceTriggered_isStatechart
    twiceTriggered_constraints (by unfold SequentialComponent; decide)).2 twiceRun twiceRun_isRun
  refine not_stutteringEquivalent_of_switch (m := 3) (fun a h3 h4 => ?_) (fun l hl => ?_) hse
  · have hs0 := (h3.1 "s0" (by decide)).mpr (show "s0" ∈ (twiceRun 3).config by decide)
    exact absurd ((h4.1 "s0" (by decide)).mp hs0) (show "s0" ∉ (twiceRun 4).config by decide)
  · obtain ⟨l', rfl, hs⟩ := fixpointRun_pred hπ
      (fun hs => absurd (hl.2.mp hs) (show ¬ StatemateStable twiceTriggered (twiceRun 4) by decide))
    exact ⟨l', rfl, fun h3 =>
      absurd (h3.2.mp hs) (show ¬ StatemateStable twiceTriggered (twiceRun 3) by decide)⟩

-- Event e1 takes t1: a1 → a2 and e2 takes t2: b1 → b2, which generates
-- f; t3: c1 → c2, on f, puts f in E, the events that trigger
-- transitions (Sect. 2). With input {e1, e2} Statemate takes t1 and t2,
-- and a2 is active in the unstable valuation that follows. seStatemate
-- takes t1 on e1 alone and reaches a stable valuation.
def twoEvents : Chart :=
  ⟨orState "__root__" "par" [andState "par" [
      orState "RA" "a1" [leaf "a1", leaf "a2"],
      orState "RB" "b1" [leaf "b1", leaf "b2"],
      orState "RC" "c1" [leaf "c1", leaf "c2"]]],
    [tr "t1" "a1" "e1" "a2", tr "t2" "b1" "e2" "b2" ["f"], tr "t3" "c1" "f" "c2"]⟩

theorem twoEvents_isStatechart : IsStatechart twoEvents where
  unique := by
    simp [twoEvents, orState, andState, leaf, uniqueLabels_mk, hasLabel_mk, or_imp, forall_and]
  orDefaults := by
    simp [twoEvents, orState, andState, leaf, allOrStatesHaveDefault_mk, State.hasOrDefault,
      State.childLabels]
  leaves := by simp [twoEvents, orState, andState, leaf, basicLeaves_mk]
  rootOr := rfl
  sources := by decide
  targets := by decide
  consistentSources := by decide
  consistentTargets := by decide

theorem twoEvents_constraints : ConstraintsC2C12 twoEvents :=
  ⟨by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel,
    by decide +kernel, by decide +kernel, by decide +kernel, by decide +kernel,
    by decide +kernel, by decide +kernel, by decide +kernel⟩

private def twoT1 : Transition := tr "t1" "a1" "e1" "a2"
private def twoT2 : Transition := tr "t2" "b1" "e2" "b2" ["f"]
private def twoT3 : Transition := tr "t3" "c1" "f" "c2"

private theorem twoEvents_mem {t : Transition} (h : t ∈ twoEvents.transitions) :
    t = twoT1 ∨ t = twoT2 ∨ t = twoT3 := by
  simpa [twoEvents, twoT1, twoT2, twoT3] using h

private def twoFinal : List String :=
  nextConfig twoEvents.root (nextConfig twoEvents.root twoEvents.initial [twoT1, twoT2]) [twoT3]

-- The Statemate run of twoEvents that reacts to {e1, e2} and then idles
-- on e1.
private def twoRun (m : Nat) : Valuation :=
  if m = 0 then ⟨twoEvents.initial, []⟩
  else if m = 1 then ⟨twoEvents.initial, ["e1", "e2"]⟩
  else if m = 2 then statemateNext twoEvents ⟨twoEvents.initial, ["e1", "e2"]⟩ [twoT1, twoT2]
  else idleTail "e1" twoFinal (m - 3)

private theorem twoRun_tail (n : Nat) : twoRun (n + 3) = idleTail "e1" twoFinal n := by
  unfold twoRun
  rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
    Nat.add_sub_cancel]

private theorem twoRun_isRun : IsRun (statemateSTS twoEvents) twoRun := by
  refine ⟨rfl, fun m => ?_⟩
  show StatemateMove twoEvents (twoRun m) (twoRun (m + 1))
  match m with
  | 0 => exact StatemateMove.event _ ["e1", "e2"] (by decide) (by decide)
  | 1 => exact StatemateMove.step _ [twoT1, twoT2] (by decide) (by decide)
  | 2 =>
      have hmove := StatemateMove.step (chart := twoEvents) (twoRun 2) [twoT3] (by decide)
        (by decide)
      rwa [show statemateNext twoEvents (twoRun 2) [twoT3] = twoRun 3 by decide] at hmove
  | n + 3 =>
      rw [show n + 3 + 1 = n + 1 + 3 by omega, twoRun_tail, twoRun_tail]
      exact idleTail_move (by decide) (by decide) (by decide) n

-- No valuation of a seStatemate run of twoEvents has both e1 and e2 as
-- input.
private theorem twoEvents_input {π : Nat -> Valuation} (hπ : IsRun (singleEventSTS twoEvents) π) :
    ∀ n, ¬ ("e1" ∈ (π n).input ∧ "e2" ∈ (π n).input)
  | 0 => by
      have h0 : π 0 = ⟨twoEvents.initial, []⟩ := hπ.1
      rw [h0]
      simp
  | n + 1 => by
      have hm : SingleEventMove twoEvents (π n) (π (n + 1)) := hπ.2 n
      generalize π n = v at hm
      generalize π (n + 1) = w at hm ⊢
      cases hm with
      | event config event _ =>
          simp only [List.mem_singleton]
          rintro ⟨rfl, h⟩
          exact absurd h (by decide)
      | step v step _ hstep =>
          rintro ⟨h1, -⟩
          obtain ⟨t, ht, he⟩ := mem_generatedEvents.mp h1
          rcases twoEvents_mem (hstep.1 t ht).1 with rfl | rfl | rfl <;>
            exact absurd he (by decide)

-- The sequential component of RA.
private def twoX : List String := ["__root__", "par", "RA", "a1", "a2"]

-- In twoRun, t1 leaves a1 between the unstable valuations 1 and 2. A
-- seStatemate step that leaves a1 takes t1, so its input has e1; if the
-- valuation after it is unstable, it takes t2 too, whose event is e2.
theorem theorem4_statement_false : ¬ theorem4_statement := by
  intro h
  obtain ⟨π, hπ, i, k, hi, hk, hR⟩ := h twoEvents twoX twoEvents_isStatechart twoEvents_constraints
    (by unfold SequentialComponent; decide) twoRun twoRun_isRun
  have hc1 : C1 twoEvents := by decide
  have hstable := statemateStable_iff_of_c1 hc1
  refine not_stutteringEquivalent_of_switch (R := fun b a => StatemateRelation twoEvents twoX a b)
    (π := π) (π' := twoRun) (m := 1) (fun b h1 h2 => ?_) (fun l hl => ?_)
    ⟨k, i, hk, hi, fun j m l hm hl => hR j l m hl hm⟩
  · have ha1 := (h1.1 "a1" (by decide)).mp (show "a1" ∈ (twoRun 1).config by decide)
    exact absurd ((h2.1 "a1" (by decide)).mpr ha1) (show "a1" ∉ (twoRun 2).config by decide)
  · have hout : "a1" ∉ (π l).config := fun ha1 =>
      absurd ((hl.1 "a1" (by decide)).mpr ha1) (show "a1" ∉ (twoRun 2).config by decide)
    have hun : ¬ StatemateStable twoEvents (π l) := fun hs =>
      absurd (hl.2.mpr hs) (show ¬ StatemateStable twoEvents (twoRun 2) by decide)
    cases l with
    | zero =>
        have h0 : π 0 = ⟨twoEvents.initial, []⟩ := hπ.1
        exact absurd ((hstable _).mpr (congrArg Valuation.input h0)) hun
    | succ l =>
        refine ⟨l, rfl, fun hl' => ?_⟩
        have hin : "a1" ∈ (π l).config :=
          (hl'.1 "a1" (by decide)).mp (show "a1" ∈ (twoRun 1).config by decide)
        have hun' : ¬ StatemateStable twoEvents (π l) := fun hs =>
          absurd (hl'.2.mpr hs) (show ¬ StatemateStable twoEvents (twoRun 1) by decide)
        obtain ⟨step, hstep, heq⟩ := singleEventMove_of_unstable hun' (hπ.2 l)
        rw [heq] at hout hun
        -- Some transition of the step leaves a1: t1, with event e1.
        have he1 : "e1" ∈ (π l).input := by
          have hstay : ¬ ("a1" ∈ (π l).config ∧ ∀ t ∈ step, ¬ InScope twoEvents.root t "a1") :=
            fun h => hout (mem_nextConfig.mpr (Or.inl h))
          have : ∃ t ∈ step, InScope twoEvents.root t "a1" := by
            apply Classical.byContradiction
            intro hno
            exact hstay ⟨hin, fun t ht hs => hno ⟨t, ht, hs⟩⟩
          obtain ⟨t, ht, hs⟩ := this
          rcases twoEvents_mem (hstep.1 t ht).1 with rfl | rfl | rfl
          · exact (hstep.1 _ ht).2.2 "e1" rfl
          · exact absurd hs (by decide)
          · exact absurd hs (by decide)
        -- The valuation after it has input, generated by t2.
        have he2 : "e2" ∈ (π l).input := by
          have hne : generatedEvents step ≠ [] := fun hnil => hun ((hstable _).mpr hnil)
          obtain ⟨e, he⟩ := List.exists_mem_of_ne_nil _ hne
          obtain ⟨t, ht, het⟩ := mem_generatedEvents.mp he
          rcases twoEvents_mem (hstep.1 t ht).1 with rfl | rfl | rfl
          · exact absurd het (by simp [twoT1, tr])
          · exact (hstep.1 _ ht).2.2 "e2" rfl
          · exact absurd het (by simp [twoT3, tr])
        exact twoEvents_input hπ l ⟨he1, he2⟩

-- Theorem 8 (Sect. 5.5) as printed is false, as Theorem 3 is: Statemate
-- admits internal events as input, and UML queues them. internalJoin is
-- internalPair with a third region RX and a join from a2 and b2 to x1.
-- On input {i, j} Statemate reaches a2 and b2 together, and then x1 on
-- g. Under UML with internal priority (C17) whichever of i and j comes
-- first generates k or l, which comes next and leaves the source of the
-- other, so UML never has a2 and b2 together and never enters x1. The
-- chart meets C1-C17 and C6Strict.
def internalJoin : Chart :=
  ⟨orState "__root__" "par" [andState "par" [
      orState "RA" "a1" [leaf "a1", leaf "a2", leaf "a3", leaf "a4"],
      orState "RB" "b1" [leaf "b1", leaf "b2", leaf "b3", leaf "b4"],
      orState "RX" "x0" [leaf "x0", leaf "x1"]]],
    [tr "ti" "a1" "i" "a2" ["k"], tr "tj" "b1" "j" "b2" ["l"], tr "tk" "b1" "k" "b3",
      tr "tl" "a1" "l" "a3", tr "gi" "b4" "e" "b4" ["i"], tr "gj" "a4" "f" "a4" ["j"],
      ⟨"join", ["a2", "b2"], ["x1"], some "g", []⟩]⟩

theorem internalJoin_isStatechart : IsStatechart internalJoin where
  unique := by
    simp [internalJoin, orState, andState, leaf, uniqueLabels_mk, hasLabel_mk, or_imp,
      forall_and]
  orDefaults := by
    simp [internalJoin, orState, andState, leaf, allOrStatesHaveDefault_mk,
      State.hasOrDefault, State.childLabels]
  leaves := by simp [internalJoin, orState, andState, leaf, basicLeaves_mk]
  rootOr := rfl
  sources := by decide
  targets := by decide
  consistentSources := by decide
  consistentTargets := by decide

#guard ((runStatemate internalJoin internalJoin.initial ["i", "j"]).map
    (fun r => stepLabels r.steps)) = [[["ti", "tj"], []]]

private def joinT : Transition := ⟨"join", ["a2", "b2"], ["x1"], some "g", []⟩

private theorem internalJoin_mem {t : Transition} (h : t ∈ internalJoin.transitions) :
    t = pairTi ∨ t = pairTj ∨ t = pairTk ∨ t = pairTl ∨ t = pairGi ∨ t = pairGj ∨ t = joinT := by
  simpa [internalJoin, pairTi, pairTj, pairTk, pairTl, pairGi, pairGj, joinT] using h

-- G ¬in(x1), written ¬(true U in(x1)).
def neverX1 : Formula :=
  .not (.until (.not (.and (.atom "x1") (.not (.atom "x1")))) (.atom "x1"))

-- JoinInv holds of every valuation UML reaches with internal priority:
-- after ti the k it generates heads the queue while b1 is active, and
-- after tj so does l while a1 is.
private def JoinInv (v : UMLValuation) : Prop :=
  "a4" ∉ v.config ∧ "b4" ∉ v.config ∧ "x1" ∉ v.config ∧
    ¬ ("a2" ∈ v.config ∧ "b2" ∈ v.config) ∧
    ("a2" ∈ v.config -> "b1" ∈ v.config -> v.queue.head? = some "k") ∧
    ("b2" ∈ v.config -> "a1" ∈ v.config -> v.queue.head? = some "l")

private theorem joinInv_step {config queue order : List String} {event : String}
    {step : List Transition} (hv : JoinInv ⟨config, event :: queue⟩)
    (h : IsStep internalJoin SemanticsVariant.uml config [event] step)
    (hord : order.Perm (generatedEvents step)) :
    JoinInv ⟨nextConfig internalJoin.root config step, order ++ queue⟩ := by
  obtain ⟨ha4, hb4, hx1, hab, hab1, hba1⟩ := hv
  have hhead : ∀ e, (event :: queue).head? = some e -> event = e := fun e he =>
    Option.some.inj he
  have hen := h.1
  have hmem : ∀ t ∈ step, t = pairTi ∨ t = pairTj ∨ t = pairTk ∨ t = pairTl ∨ t = pairGi ∨
      t = pairGj ∨ t = joinT :=
    fun t ht => internalJoin_mem (hen t ht).1
  have hgi : pairGi ∉ step := fun hg => hb4 ((hen pairGi hg).2.1 "b4" (by decide))
  have hgj : pairGj ∉ step := fun hg => ha4 ((hen pairGj hg).2.1 "a4" (by decide))
  have hjoin : joinT ∉ step := fun hg =>
    hab ⟨(hen joinT hg).2.1 "a2" (by decide), (hen joinT hg).2.1 "b2" (by decide)⟩
  have hti : pairTi ∈ step -> "a1" ∈ config ∧ event = "i" := fun ht =>
    ⟨(hen pairTi ht).2.1 "a1" (by decide),
      (List.mem_singleton.mp ((hen pairTi ht).2.2 "i" (by decide))).symm⟩
  have htj : pairTj ∈ step -> "b1" ∈ config ∧ event = "j" := fun ht =>
    ⟨(hen pairTj ht).2.1 "b1" (by decide),
      (List.mem_singleton.mp ((hen pairTj ht).2.2 "j" (by decide))).symm⟩
  have htk : pairTk ∈ step -> event = "k" := fun ht =>
    (List.mem_singleton.mp ((hen pairTk ht).2.2 "k" (by decide))).symm
  have htl : pairTl ∈ step -> event = "l" := fun ht =>
    (List.mem_singleton.mp ((hen pairTl ht).2.2 "l" (by decide))).symm
  -- The events a step generates.
  have hgen : ∀ e, e ∈ generatedEvents step ->
      (e = "k" ∧ pairTi ∈ step) ∨ (e = "l" ∧ pairTj ∈ step) := by
    intro e he
    obtain ⟨t, ht, het⟩ := mem_generatedEvents.mp he
    rcases hmem t ht with rfl | rfl | rfl | rfl | rfl | rfl | rfl
    · exact Or.inl ⟨by simpa [pairTi, tr] using het, ht⟩
    · exact Or.inr ⟨by simpa [pairTj, tr] using het, ht⟩
    · simp [pairTk, tr] at het
    · simp [pairTl, tr] at het
    · exact absurd ht hgi
    · exact absurd ht hgj
    · simp [joinT] at het
  -- A step on k from a configuration with b1 takes tk, the only
  -- transition k triggers, and one on l with a1 takes tl.
  have hmaxk : event = "k" -> "b1" ∈ config -> pairTk ∈ step := by
    intro hk hb1
    apply Classical.byContradiction
    intro htk'
    have hno : ∀ t ∈ step, False := by
      intro t ht
      rcases hmem t ht with rfl | rfl | rfl | rfl | rfl | rfl | rfl
      · exact absurd ((hti ht).2.symm.trans hk) (by decide)
      · exact absurd ((htj ht).2.symm.trans hk) (by decide)
      · exact htk' ht
      · exact absurd ((htl ht).symm.trans hk) (by decide)
      · exact hgi ht
      · exact hgj ht
      · exact hjoin ht
    refine h.2.2.1 pairTk (by decide) ⟨by decide, fun s hs => ?_, fun e he => ?_⟩ htk' ?_
    · simp only [pairTk, tr, List.mem_singleton] at hs
      exact hs ▸ hb1
    · simp only [pairTk, tr, Option.mem_def, Option.some.injEq] at he
      exact List.mem_singleton.mpr (he.symm.trans hk.symm)
    · intro a ha b hb
      rcases List.mem_cons.mp ha with rfl | ha
      · rcases List.mem_cons.mp hb with rfl | hb
        · exact Or.inl rfl
        · exact (hno b hb).elim
      · exact (hno a ha).elim
  have hmaxl : event = "l" -> "a1" ∈ config -> pairTl ∈ step := by
    intro hl ha1
    apply Classical.byContradiction
    intro htl'
    have hno : ∀ t ∈ step, False := by
      intro t ht
      rcases hmem t ht with rfl | rfl | rfl | rfl | rfl | rfl | rfl
      · exact absurd ((hti ht).2.symm.trans hl) (by decide)
      · exact absurd ((htj ht).2.symm.trans hl) (by decide)
      · exact absurd ((htk ht).symm.trans hl) (by decide)
      · exact htl' ht
      · exact hgi ht
      · exact hgj ht
      · exact hjoin ht
    refine h.2.2.1 pairTl (by decide) ⟨by decide, fun s hs => ?_, fun e he => ?_⟩ htl' ?_
    · simp only [pairTl, tr, List.mem_singleton] at hs
      exact hs ▸ ha1
    · simp only [pairTl, tr, Option.mem_def, Option.some.injEq] at he
      exact List.mem_singleton.mpr (he.symm.trans hl.symm)
    · intro a ha b hb
      rcases List.mem_cons.mp ha with rfl | ha
      · rcases List.mem_cons.mp hb with rfl | hb
        · exact Or.inl rfl
        · exact (hno b hb).elim
      · exact (hno a ha).elim
  -- A step that generates only e puts e at the head of the queue.
  have hfront : ∀ e, e ∈ generatedEvents step -> (∀ e' ∈ generatedEvents step, e' = e) ->
      (order ++ queue).head? = some e := by
    intro e he hall
    have he' : e ∈ order := hord.mem_iff.mpr he
    cases order with
    | nil => exact absurd he' List.not_mem_nil
    | cons o os =>
        rw [List.cons_append, List.head?_cons,
          hall o (hord.mem_iff.mp List.mem_cons_self)]
  -- The states a step enters or leaves.
  have ea4 : ∀ t ∈ internalJoin.transitions, "a4" ∈ entered internalJoin.root t -> t = pairGj := by
    decide +kernel
  have eb4 : ∀ t ∈ internalJoin.transitions, "b4" ∈ entered internalJoin.root t -> t = pairGi := by
    decide +kernel
  have ex1 : ∀ t ∈ internalJoin.transitions, "x1" ∈ entered internalJoin.root t -> t = joinT := by
    decide +kernel
  have ea2 : ∀ t ∈ internalJoin.transitions, "a2" ∈ entered internalJoin.root t -> t = pairTi := by
    decide +kernel
  have eb2 : ∀ t ∈ internalJoin.transitions, "b2" ∈ entered internalJoin.root t -> t = pairTj := by
    decide +kernel
  have ea1 : ∀ t ∈ internalJoin.transitions, "a1" ∈ entered internalJoin.root t -> t = joinT := by
    decide +kernel
  have eb1 : ∀ t ∈ internalJoin.transitions, "b1" ∈ entered internalJoin.root t -> t = joinT := by
    decide +kernel
  have sa1 : InScope internalJoin.root pairTl "a1" := by decide +kernel
  have sb1 : InScope internalJoin.root pairTk "b1" := by decide +kernel
  simp only [JoinInv, mem_nextConfig]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · rintro (⟨h, _⟩ | ⟨t, ht, hs⟩)
    · exact ha4 h
    · exact hgj (ea4 t (hen t ht).1 hs ▸ ht)
  · rintro (⟨h, _⟩ | ⟨t, ht, hs⟩)
    · exact hb4 h
    · exact hgi (eb4 t (hen t ht).1 hs ▸ ht)
  · rintro (⟨h, _⟩ | ⟨t, ht, hs⟩)
    · exact hx1 h
    · exact hjoin (ex1 t (hen t ht).1 hs ▸ ht)
  · rintro ⟨ha2 | ⟨t, ht, hs⟩, hb2 | ⟨t', ht', hs'⟩⟩
    · exact hab ⟨ha2.1, hb2.1⟩
    · obtain rfl := eb2 t' (hen t' ht').1 hs'
      obtain ⟨hb1, hj⟩ := htj ht'
      exact absurd (hj.symm.trans (hhead _ (hab1 ha2.1 hb1))) (by decide)
    · obtain rfl := ea2 t (hen t ht).1 hs
      obtain ⟨ha1, hi⟩ := hti ht
      exact absurd (hi.symm.trans (hhead _ (hba1 hb2.1 ha1))) (by decide)
    · obtain rfl := ea2 t (hen t ht).1 hs
      obtain rfl := eb2 t' (hen t' ht').1 hs'
      exact absurd ((hti ht).2.symm.trans (htj ht').2) (by decide)
  · rintro (ha2 | ⟨t, ht, hs⟩) (hb1 | ⟨t', ht', hs'⟩)
    · have hk := hhead _ (hab1 ha2.1 hb1.1)
      exact absurd sb1 (hb1.2 pairTk (hmaxk hk hb1.1))
    · exact absurd (eb1 t' (hen t' ht').1 hs' ▸ ht') hjoin
    · obtain rfl := ea2 t (hen t ht).1 hs
      have hi := (hti ht).2
      refine hfront "k" (mem_generatedEvents.mpr ⟨pairTi, ht, by decide⟩) fun e he => ?_
      rcases hgen e he with ⟨rfl, _⟩ | ⟨_, htj'⟩
      · rfl
      · exact absurd (hi.symm.trans (htj htj').2) (by decide)
    · exact absurd (eb1 t' (hen t' ht').1 hs' ▸ ht') hjoin
  · rintro (hb2 | ⟨t, ht, hs⟩) (ha1 | ⟨t', ht', hs'⟩)
    · have hl := hhead _ (hba1 hb2.1 ha1.1)
      exact absurd sa1 (ha1.2 pairTl (hmaxl hl ha1.1))
    · exact absurd (ea1 t' (hen t' ht').1 hs' ▸ ht') hjoin
    · obtain rfl := eb2 t (hen t ht).1 hs
      have hj := (htj ht).2
      refine hfront "l" (mem_generatedEvents.mpr ⟨pairTj, ht, by decide⟩) fun e he => ?_
      rcases hgen e he with ⟨_, hti'⟩ | ⟨rfl, _⟩
      · exact absurd (hj.symm.trans (hti hti').2) (by decide)
      · rfl
    · exact absurd (ea1 t' (hen t' ht').1 hs' ▸ ht') hjoin

private theorem joinInv_move {v w : UMLValuation} (hv : JoinInv v)
    (h : UMLMove internalJoin true v w) : JoinInv w := by
  cases h with
  | event _ events _ =>
      obtain ⟨ha4, hb4, hx1, hab, hab1, hba1⟩ := hv
      refine ⟨ha4, hb4, hx1, hab, fun ha2 hb1 => ?_, fun hb2 ha1 => ?_⟩
      · obtain ⟨ys, hys⟩ := List.head?_eq_some_iff.mp (hab1 ha2 hb1)
        show (_ ++ events).head? = some "k"
        rw [hys]
        rfl
      · obtain ⟨ys, hys⟩ := List.head?_eq_some_iff.mp (hba1 hb2 ha1)
        show (_ ++ events).head? = some "l"
        rw [hys]
        rfl
  | step config event queue step order _ hstep hord => exact joinInv_step hv hstep hord
  | completion config _ _ _ hn _ _ => exact absurd (umlStable_of_c1 (by decide) config) hn

theorem uml_neverX1 : Models (umlSTS internalJoin true) UMLInState neverX1 := by
  intro π ⟨hinit, hpath⟩
  have hall : ∀ n, JoinInv (π n) := by
    intro n
    induction n with
    | zero =>
        rw [hinit]
        refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> decide
    | succ n ih => exact joinInv_move ih (hpath n)
  rintro ⟨k, _, hk, _⟩
  exact (hall k).2.2.1 hk

private def joinMid : List String :=
  nextConfig internalJoin.root internalJoin.initial [pairTi, pairTj]

private def joinFinal : List String := nextConfig internalJoin.root joinMid [joinT]

-- The Statemate run of internalJoin that reacts to {i, j}, then to g,
-- and then idles on g.
private def joinRun : Nat -> Valuation
  | 0 => ⟨internalJoin.initial, []⟩
  | 1 => ⟨internalJoin.initial, ["i", "j"]⟩
  | 2 => ⟨joinMid, ["k", "l"]⟩
  | 3 => ⟨joinMid, []⟩
  | 4 => ⟨joinMid, ["g"]⟩
  | n + 5 => idleTail "g" joinFinal n

private theorem joinRun_isRun : IsRun (statemateSTS internalJoin) joinRun := by
  refine ⟨rfl, fun m => ?_⟩
  show StatemateMove internalJoin (joinRun m) (joinRun (m + 1))
  match m with
  | 0 => exact StatemateMove.event _ ["i", "j"] (by decide) (by decide)
  | 1 =>
      have hmove := StatemateMove.step (chart := internalJoin) (joinRun 1) [pairTi, pairTj]
        (by decide) (by decide +kernel)
      rwa [show statemateNext internalJoin (joinRun 1) [pairTi, pairTj] = joinRun 2 by
        decide] at hmove
  | 2 =>
      have hmove := StatemateMove.step (chart := internalJoin) (joinRun 2) [] (by decide)
        (by decide +kernel)
      rwa [show statemateNext internalJoin (joinRun 2) [] = joinRun 3 by decide] at hmove
  | 3 => exact StatemateMove.event _ ["g"] (by decide) (by decide)
  | 4 =>
      have hmove := StatemateMove.step (chart := internalJoin) (joinRun 4) [joinT] (by decide)
        (by decide +kernel)
      rwa [show statemateNext internalJoin (joinRun 4) [joinT] = joinRun 5 by decide] at hmove
  | n + 5 => exact idleTail_move (by decide) (by decide) (by decide) n

theorem statemate_not_neverX1 : ¬ Models (statemateSTS internalJoin) InState neverX1 := by
  intro h
  have hx1 : Sat InState joinRun 5 (.atom "x1") := by
    show "x1" ∈ (joinRun 5).config
    decide
  exact h joinRun joinRun_isRun ⟨5, by decide, hx1, fun i _ _ => by simp [Sat]⟩

-- The sequential component of RX.
private def joinX : List String := ["__root__", "par", "RX", "x0", "x1"]

theorem theorem8_statement_false : ¬ theorem8_statement := by
  intro h
  exact statemate_not_neverX1 ((h internalJoin true joinX neverX1 internalJoin_isStatechart
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
    (by decide +kernel) (by decide +kernel) rfl (by unfold SequentialComponent; decide)
    (by decide)).mpr uml_neverX1)

-- internalJoin meets the constraints Theorem 8 omits, too.
theorem internalJoin_c1_c6Strict : C1 internalJoin ∧ C6Strict internalJoin :=
  ⟨by decide, by decide +kernel⟩

-- Corollary 3 (Sect. 5.5) is false, as Theorem 8 is: internalJoin meets
-- C1-C17, and neverX1 is a formula over the sequential component RX.
theorem corollary3_statement_false : ¬ corollary3_statement := by
  intro h
  have hsep : Separable internalJoin.root neverX1 :=
    ⟨neverX1, Separated.component neverX1 joinX (by unfold SequentialComponent; decide)
      (by decide), fun _ _ _ _ => Iff.rfl⟩
  exact statemate_not_neverX1 ((h internalJoin true neverX1 internalJoin_isStatechart
    (by decide) (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
    (by decide +kernel) (by decide +kernel) (by decide +kernel) rfl hsep).2.mpr uml_neverX1)

-- No run π matches π' when a valuation of π relates to no valuation of
-- π'.
theorem not_stutteringEquivalent_of_unmatched {α β : Type} {R : α -> β -> Prop}
    {π : Nat -> α} {π' : Nat -> β} {l : Nat} (h : ∀ m, ¬ R (π l) (π' m)) :
    ¬ StutteringEquivalent R π π' := by
  rintro ⟨i, k, hi, hk, hR⟩
  obtain ⟨j, hj⟩ := exists_inBlock hi l
  exact h (k j) (hR j l (k j) hj ⟨Nat.le_refl _, hk.2 j⟩)

-- Nor when a valuation of π' relates to no valuation of π.
theorem not_stutteringEquivalent_of_unmatched' {α β : Type} {R : α -> β -> Prop}
    {π : Nat -> α} {π' : Nat -> β} {l : Nat} (h : ∀ m, ¬ R (π m) (π' l)) :
    ¬ StutteringEquivalent R π π' := by
  rintro ⟨i, k, hi, hk, hR⟩
  obtain ⟨j, hj⟩ := exists_inBlock hk l
  exact h (i j) (hR j (i j) l ⟨Nat.le_refl _, hi.2 j⟩ hj)

-- Theorem 6 (Sect. 5.4) is false: UML admits events in any valuation
-- (Sect. 3.4), so a run can receive events forever and never take an
-- enabled completion transition. In pendingCompletion the completion
-- transition tc: a → b is enabled initially, and tx: b → a, on x, puts x
-- in E, the events that trigger transitions (Sect. 2). Every seStatemate
-- run takes tc at once, while the UML run that only receives x stays in
-- a. The chart meets C2-C16, C6Strict and C12Paper.
def pendingCompletion : Chart :=
  ⟨orState "__root__" "a" [leaf "a", leaf "b"], [completion "tc" "a" "b", tr "tx" "b" "x" "a"]⟩

theorem pendingCompletion_isStatechart : IsStatechart pendingCompletion where
  unique := by simp [pendingCompletion, orState, leaf, uniqueLabels_mk, hasLabel_mk]
  orDefaults := by
    simp [pendingCompletion, orState, leaf, allOrStatesHaveDefault_mk, State.hasOrDefault,
      State.childLabels]
  leaves := by simp [pendingCompletion, orState, leaf, basicLeaves_mk]
  rootOr := rfl
  sources := by decide
  targets := by decide
  consistentSources := by decide
  consistentTargets := by decide

private def pendingTc : Transition := completion "tc" "a" "b"

-- Every Statemate step from the initial configuration takes tc.
private theorem pending_isStep {input : List String} {step : List Transition}
    (h : IsStep pendingCompletion SemanticsVariant.statemate pendingCompletion.initial input step) :
    "b" ∈ nextConfig pendingCompletion.root pendingCompletion.initial step := by
  -- tx is not enabled, since b is not active.
  have hall : ∀ t ∈ step, t = pendingTc := fun t ht => by
    obtain ⟨hmem, hrel, -⟩ := h.1 t ht
    simp only [pendingCompletion, List.mem_cons, List.not_mem_nil, or_false] at hmem
    rcases hmem with rfl | rfl
    · rfl
    · exact absurd (hrel "b" (by decide)) (by decide)
  have htc : pendingTc ∈ step := by
    apply Classical.byContradiction
    intro hn
    have hnil : step = [] :=
      List.eq_nil_iff_forall_not_mem.mpr fun t ht => hn (hall t ht ▸ ht)
    subst hnil
    refine h.2.2.1 pendingTc (by decide) ⟨by decide, by decide, fun e he => ?_⟩ hn (by decide)
    simp [pendingTc, completion] at he
  exact mem_nextConfig.mpr (Or.inr ⟨pendingTc, htc, by decide⟩)

private theorem pending_singleEvent {π : Nat -> Valuation}
    (hπ : IsRun (singleEventSTS pendingCompletion) π) : "b" ∈ (π 1).config := by
  have h0 : π 0 = ⟨pendingCompletion.initial, []⟩ := hπ.1
  have hm : SingleEventMove pendingCompletion (π 0) (π 1) := hπ.2 0
  rw [h0] at hm
  generalize π 1 = w at hm ⊢
  cases hm with
  | event _ _ hs => exact absurd hs (by decide)
  | step _ step _ hstep => exact pending_isStep hstep

private theorem pending_statemate {π : Nat -> Valuation}
    (hπ : IsRun (statemateExternalSTS pendingCompletion) π) : "b" ∈ (π 1).config := by
  have h0 : π 0 = ⟨pendingCompletion.initial, []⟩ := hπ.1
  have hm : StatemateMove pendingCompletion (π 0) (π 1) := (hπ.2 0).1
  rw [h0] at hm
  generalize π 1 = w at hm ⊢
  cases hm with
  | event _ _ hs => exact absurd hs (by decide)
  | step _ step _ hstep => exact pending_isStep hstep

-- The UML run that receives x forever.
private def pendingRun (n : Nat) : UMLValuation :=
  ⟨pendingCompletion.initial, List.replicate n "x"⟩

private theorem pendingRun_isRun (internalPriority : Bool) :
    IsRun (umlSTS pendingCompletion internalPriority) pendingRun := by
  refine ⟨rfl, fun n => ?_⟩
  have := UMLMove.event (chart := pendingCompletion) (internalPriority := internalPriority)
    (pendingRun n) ["x"] (by decide)
  simp only [pendingRun, ← List.replicate_succ'] at this
  exact this

private theorem pendingRun_isExternalRun (internalPriority : Bool) :
    IsRun (umlExternalSTS pendingCompletion internalPriority) pendingRun := by
  refine ⟨rfl, fun n => ?_⟩
  have := UMLExternalMove.event (chart := pendingCompletion)
    (internalPriority := internalPriority) (pendingRun n) ["x"] (by decide) (by decide)
  simp only [pendingRun, ← List.replicate_succ'] at this
  exact this

theorem theorem6_statement_false : ¬ theorem6_statement := by
  intro h
  obtain ⟨π, hπ, hse⟩ := h pendingCompletion true pendingCompletion_isStatechart (by decide)
    (by decide) (by decide) (by decide) (by decide) rfl pendingRun (pendingRun_isRun true)
  refine not_stutteringEquivalent_of_unmatched (l := 1) (fun m hR => ?_) hse
  exact absurd ((hR "b" (by decide)).mp (pending_singleEvent hπ))
    (show "b" ∉ pendingCompletion.initial by decide)

-- F in(b), written true U in(b).
def eventuallyB : Formula :=
  .until (.not (.and (.atom "b") (.not (.atom "b")))) (.atom "b")

-- Corollary 4 with the hypotheses of Theorems 5 and 6 is false for the
-- reason Theorem 6 is: every seStatemate run of pendingCompletion
-- reaches b, and the UML run pendingRun does not.
theorem corollary4Intended_statement_false : ¬ corollary4Intended_statement := by
  intro h
  have hse : Models (singleEventSTS pendingCompletion) InState eventuallyB :=
    fun π hπ => ⟨1, Nat.zero_le _, pending_singleEvent hπ, fun _ _ _ hb => hb.2 hb.1⟩
  obtain ⟨k, _, hk, _⟩ := (h pendingCompletion true eventuallyB pendingCompletion_isStatechart
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide) rfl).mp hse
    pendingRun (pendingRun_isRun true)
  exact absurd hk (show "b" ∉ pendingCompletion.initial by decide)

-- Theorem 8 for external input is false for the same reason: the UML
-- run pendingRun receives only the external event x.
theorem theorem8External_statement_false : ¬ theorem8External_statement := by
  intro h
  have hsm : Models (statemateExternalSTS pendingCompletion) InState eventuallyB :=
    fun π hπ => ⟨1, Nat.zero_le _, pending_statemate hπ, fun _ _ _ hb => hb.2 hb.1⟩
  obtain ⟨k, _, hk, _⟩ := (h pendingCompletion true ["__root__", "a", "b"] eventuallyB
    pendingCompletion_isStatechart (by decide) (by decide) (by decide) (by decide) (by decide)
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide +kernel) (by decide)
    (by decide) (by decide) (by decide) rfl (by unfold SequentialComponent; decide)
    (by decide)).mp hsm pendingRun
    (pendingRun_isExternalRun true)
  exact absurd hk (show "b" ∉ pendingCompletion.initial by decide)

-- Theorem 6 is false on fair runs too without C10, which the paper says
-- it does not need (theorem6FairPrinted_statement). In
-- completionPreempted, e takes t0: S0 → P, which enters p1 and q1 and
-- generates x. Then the completion transition tc: p1 → p2 and ti: q1 → Q,
-- on x, are both enabled. They conflict, since p1 and q1 are orthogonal
-- and the scope of ti, the root, contains R1, the scope of tc, and ti has
-- priority. seStatemate takes ti and never enters p2. UML takes tc
-- first, since the configuration is unstable, and enters p2. The chart
-- meets C8 and C13-C17; it violates C10.
def completionPreempted : Chart :=
  ⟨orState "__root__" "S0" [leaf "S0",
      andState "P" [orState "R1" "p1" [leaf "p1", leaf "p2"], orState "R2" "q1" [leaf "q1"]],
      leaf "Q"],
    [⟨"t0", ["S0"], ["P"], some "e", ["x"]⟩, completion "tc" "p1" "p2", tr "ti" "q1" "x" "Q"]⟩

theorem completionPreempted_isStatechart : IsStatechart completionPreempted where
  unique := by
    simp [completionPreempted, orState, andState, leaf, uniqueLabels_mk, hasLabel_mk, or_imp,
      forall_and]
  orDefaults := by
    simp [completionPreempted, orState, andState, leaf, allOrStatesHaveDefault_mk,
      State.hasOrDefault, State.childLabels]
  leaves := by simp [completionPreempted, orState, andState, leaf, basicLeaves_mk]
  rootOr := rfl
  sources := by decide
  targets := by decide
  consistentSources := by decide
  consistentTargets := by decide

#guard violatedConstraints completionPreempted true = [.c1, .c4, .c5, .c10]

private def preT0 : Transition := ⟨"t0", ["S0"], ["P"], some "e", ["x"]⟩
private def preTc : Transition := completion "tc" "p1" "p2"
private def preTi : Transition := tr "ti" "q1" "x" "Q"

-- PreemptInv holds of every valuation seStatemate reaches: p2 is never
-- active, and while p1 is, ti is enabled.
private def PreemptInv (v : Valuation) : Prop :=
  "p2" ∉ v.config ∧ ("p1" ∈ v.config -> "x" ∈ v.input ∧ "q1" ∈ v.config)

private theorem preemptInv_move {v w : Valuation} (hv : PreemptInv v)
    (h : SingleEventMove completionPreempted v w) : PreemptInv w := by
  cases h with
  | event config event _ => exact ⟨hv.1, fun hp1 => absurd (hv.2 hp1).1 List.not_mem_nil⟩
  | step _ step _ hstep =>
      obtain ⟨hp2, hp1⟩ := hv
      have hen := hstep.1
      have hti : "p1" ∈ v.config -> Enabled completionPreempted v.config v.input preTi :=
        fun h1 => ⟨by decide, fun s hs => by
            simp only [preTi, tr, List.mem_singleton] at hs
            exact hs ▸ (hp1 h1).2,
          fun e he => by
            simp only [preTi, tr, Option.mem_def, Option.some.injEq] at he
            exact he ▸ (hp1 h1).1⟩
      -- ti conflicts with tc and has priority over it, so tc is not taken.
      have htc : preTc ∉ step := by
        intro hc
        have h1 : "p1" ∈ v.config := (hen preTc hc).2.1 "p1" (by decide)
        have hni : preTi ∉ step := fun hi => absurd (hstep.2.1 preTc hc preTi hi) (by decide)
        exact hstep.2.2.2 preTc hc preTi (by decide) (hti h1) hni (by decide)
      have ep2 : ∀ t ∈ completionPreempted.transitions,
          "p2" ∈ entered completionPreempted.root t -> t = preTc := by decide +kernel
      have ep1 : ∀ t ∈ completionPreempted.transitions,
          "p1" ∈ entered completionPreempted.root t -> t = preT0 := by decide +kernel
      have sp1 : ∀ t ∈ completionPreempted.transitions,
          InScope completionPreempted.root t "p1" := by decide +kernel
      show PreemptInv ⟨nextConfig completionPreempted.root v.config step, generatedEvents step⟩
      refine ⟨fun h2 => ?_, fun h1 => ?_⟩
      · rcases mem_nextConfig.mp h2 with ⟨h, -⟩ | ⟨t, ht, he⟩
        · exact hp2 h
        · exact htc (ep2 t (hen t ht).1 he ▸ ht)
      · rcases mem_nextConfig.mp h1 with ⟨h, hout⟩ | ⟨t, ht, he⟩
        · -- Every transition has p1 in scope, so the step is empty, but ti
          -- is enabled.
          have hnil : step = [] := List.eq_nil_iff_forall_not_mem.mpr fun t ht =>
            hout t ht (sp1 t (hen t ht).1)
          subst hnil
          exact (hstep.2.2.1 preTi (by decide) (hti h) List.not_mem_nil (by decide)).elim
        · obtain rfl := ep1 t (hen t ht).1 he
          exact ⟨mem_generatedEvents.mpr ⟨preT0, ht, by decide⟩,
            mem_nextConfig.mpr (Or.inr ⟨preT0, ht, by decide⟩)⟩

private def preEntered : List String :=
  nextConfig completionPreempted.root completionPreempted.initial [preT0]
private def preCompleted : List String := nextConfig completionPreempted.root preEntered [preTc]
private def preFinal : List String := nextConfig completionPreempted.root preCompleted [preTi]

private theorem preFinal_fixed : nextConfig completionPreempted.root preFinal [] = preFinal := by
  decide

-- The UML run that takes t0 on e, tc, and ti on x, and then receives and
-- processes e forever.
private def preemptRun : Nat -> UMLValuation
  | 0 => ⟨completionPreempted.initial, []⟩
  | 1 => ⟨completionPreempted.initial, ["e"]⟩
  | 2 => ⟨preEntered, ["x"]⟩
  | 3 => ⟨preCompleted, ["x"]⟩
  | n + 4 => if n % 2 = 0 then ⟨preFinal, []⟩ else ⟨preFinal, ["e"]⟩

private theorem preemptRun_tail (n : Nat) :
    preemptRun (n + 4) = if n % 2 = 0 then ⟨preFinal, []⟩ else ⟨preFinal, ["e"]⟩ := rfl

private theorem preemptRun_isRun : IsRun (umlSTS completionPreempted true) preemptRun := by
  refine ⟨rfl, fun m => ?_⟩
  show UMLMove completionPreempted true (preemptRun m) (preemptRun (m + 1))
  match m with
  | 0 => exact UMLMove.event _ ["e"] (by decide)
  | 1 => exact UMLMove.step _ "e" [] [preT0] ["x"] (by decide) (by decide +kernel) (by decide)
  | 2 => exact UMLMove.completion _ ["x"] [preTc] [] (by decide) (by decide +kernel) (by decide)
  | 3 => exact UMLMove.step _ "x" [] [preTi] [] (by decide) (by decide +kernel) (by decide)
  | n + 4 =>
      rw [show n + 4 + 1 = n + 1 + 4 by omega, preemptRun_tail, preemptRun_tail]
      by_cases h : n % 2 = 0
      · rw [ite_eq_left h, ite_eq_right (by omega)]
        exact UMLMove.event _ ["e"] (by decide)
      · rw [ite_eq_right h, ite_eq_left (by omega)]
        have := UMLMove.step (chart := completionPreempted) (internalPriority := true) preFinal
          "e" [] [] [] (by decide) (by decide +kernel) (by decide)
        rwa [preFinal_fixed] at this

-- The run processes e at each odd position from 5 on.
private theorem preemptRun_fair : UMLFair completionPreempted true preemptRun := by
  intro n
  refine ⟨2 * n + 5, by omega, ?_⟩
  rw [show 2 * n + 5 = 2 * n + 1 + 4 by omega, show 2 * n + 1 + 4 + 1 = 2 * n + 2 + 4 by omega,
    preemptRun_tail, preemptRun_tail, ite_eq_right (by omega), ite_eq_left (by omega)]
  have := UMLStepMove.step (chart := completionPreempted) (internalPriority := true) preFinal "e"
    [] [] [] (by decide) (by decide +kernel) (by decide)
  rwa [preFinal_fixed] at this

theorem theorem6FairPrinted_statement_false : ¬ theorem6FairPrinted_statement := by
  intro h
  obtain ⟨π, hπ, hse⟩ := h completionPreempted true completionPreempted_isStatechart
    (by decide) (by decide) (by decide) (by decide) (by decide) rfl preemptRun preemptRun_isRun
    preemptRun_fair
  have hall : ∀ n, PreemptInv (π n) := by
    intro n
    induction n with
    | zero =>
        have h0 : π 0 = ⟨completionPreempted.initial, []⟩ := hπ.1
        rw [h0]
        exact ⟨by decide, fun h => absurd h (by decide)⟩
    | succ n ih => exact preemptInv_move ih (hπ.2 n)
  refine not_stutteringEquivalent_of_unmatched' (l := 3) (fun m hR => ?_) hse
  exact (hall m).1 ((hR "p2" (by decide)).mpr (show "p2" ∈ preCompleted by decide))

-- E, the events that trigger transitions (Sect. 2).
def events (chart : Chart) : List String :=
  chart.transitions.filterMap Transition.event

-- Each generated event has a trigger in the chart (E_int ⊆ E).
example : ∀ c ∈ [lemma1Chart, descendantAndAncestor, twiceTriggered, internalInput,
    illegalConfigChart, internalPair, twoEvents, internalJoin, pendingCompletion,
    completionPreempted], ∀ e ∈ internalEvents c, e ∈ events c := by decide +kernel

-- The witness reactions and every position of the STATEMATE runs use
-- sets of events from E, including the generated inputs between steps.
private abbrev InputSet (chart : Chart) (xs : List String) : Prop :=
  xs.Nodup ∧ ∀ e ∈ xs, e ∈ events chart

example : InputSet lemma1Chart ["e"] ∧ InputSet twiceTriggered ["e"] ∧
    InputSet internalInput ["i", "r"] ∧ InputSet illegalConfigChart ["e"] ∧
    InputSet internalPair ["i", "j"] := by decide

example (n : Nat) : InputSet twiceTriggered (twiceRun n).input := by
  match n with
  | 0 | 1 | 2 | 3 | 4 => decide +kernel
  | n + 5 => rw [twiceRun_tail, idleTail]; split <;> decide

example (n : Nat) : InputSet twoEvents (twoRun n).input := by
  match n with
  | 0 | 1 | 2 => decide
  | n + 3 => rw [twoRun_tail, idleTail]; split <;> decide

example (n : Nat) : InputSet internalJoin (joinRun n).input := by
  match n with
  | 0 | 1 | 2 | 3 | 4 => decide
  | n + 5 => rw [joinRun, idleTail]; split <;> decide

-- UML queues can contain the same event from several deliveries.
example (n : Nat) : ∀ e ∈ (umlIdleRun n).queue, e ∈ events descendantAndAncestor := by
  match n with
  | 0 | 1 => decide
  | n + 2 =>
    intro e he
    rw [List.eq_of_mem_replicate he]
    decide

example (n : Nat) : ∀ e ∈ (pendingRun n).queue, e ∈ events pendingCompletion := by
  intro e he
  rw [List.eq_of_mem_replicate he]
  decide

example (n : Nat) : ∀ e ∈ (preemptRun n).queue, e ∈ events completionPreempted := by
  match n with
  | 0 | 1 | 2 | 3 => decide
  | n + 4 => rw [preemptRun_tail]; split <;> decide

-- IsStatechart.leaves rules out basic states with children (Sect. 2.1).
-- Before it did, the chart basicWithRegions
--
--   ⟨orState "__root__" "par" [andState "par" [
--       ⟨"B", .basic, [orState "O1" "x" [leaf "x", leaf "x2"],
--         orState "O2" "y" [leaf "y", leaf "y2"]], none, []⟩,
--       orState "R" "z" [leaf "z", leaf "z2"]]],
--     [tr "te" "x" "a" "x2", tr "tg" "z" "a" "z2" ["b"], tr "ti" "y" "b" "y2"]⟩
--
-- refuted theorem1External_statement. It meets C1-C5 and C6Strict, and
-- {root, par, B, O1, x, O2, y, R, z} is a legal configuration, since
-- LegalConfiguration does not constrain the children of a basic state.
-- Event a takes te and tg, which generates b, and then b takes ti. No
-- fixpoint step takes both te and ti: their scopes O1 and O2 meet at the
-- basic state B, so they are not consistent, and their sources are not
-- consistent, so they do not conflict and C3 does not apply. A root
-- whose only child B is basic with children x and y refuted
-- defaultCompletion_statement, since dcomp({x}) stopped at B, and
-- legalConfiguration_statement, since {root, B, x, y} was legal but not
-- consistent.

-- IsStatechart.consistentTargets rules out transitions whose targets
-- are not consistent (Sect. 2.2.1). Before it did, forks into OR
-- siblings refuted theorem5_statement and theorem3External_statement.
-- In inconsistentFork
--
--   ⟨orState "__root__" "S0" [leaf "S0", orState "A" "a1" [leaf "a1", leaf "a2"],
--       orState "B" "b1" [leaf "b1", leaf "b2"]],
--     [⟨"t0", ["S0"], ["A", "B"], some "e", ["i"]⟩, completion "tc" "a1" "a2",
--       tr "ti" "b1" "i" "b2"]⟩
--
-- e takes t0 into A and B and generates i. Then the completion
-- transition tc and ti are both enabled and do not conflict, so
-- seStatemate may take ti first and have a1 and b2 active together.
-- UML takes the completion step first and enters b2 only after a2. The
-- chart met C8, C10 and C13-C16. In joinRace
--
--   ⟨orState "__root__" "par" [andState "par" [
--       orState "A" "a1" [leaf "a1", leaf "x", leaf "y"],
--       orState "B" "b1" [leaf "b1", leaf "u", leaf "w"]], leaf "q"],
--     [⟨"te", ["a1"], ["x", "y"], some "e", []⟩, ⟨"tf", ["b1"], ["u", "w"], some "f", []⟩,
--       completion "ce" "y" "a1", completion "cf" "w" "b1",
--       ⟨"cj", ["x", "u"], ["q"], none, []⟩]⟩
--
-- input {e, f} takes te and tf in one Statemate step and then the join
-- cj, whose scope, the root, gives it priority over ce and cf. The
-- sources of cj and ce are not consistent, so they do not conflict and
-- C11 does not apply, nor does it to cj and cf. seStatemate takes te or
-- tf alone, and ce or cf leaves x or u before the other event arrives,
-- so it never enters q. The chart met C2-C12 and C6Strict. With
-- consistent targets theorem5_statement holds (Theorem5.theorem5);
-- whether theorem3External_statement does is open.

end SC.Examples
