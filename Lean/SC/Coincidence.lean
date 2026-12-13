import SC.Constraints
import SC.Runs

namespace SC

-- The paper's results relating the four semantics (Eshuis 2009, Sect.
-- 5): Lemma 1, Theorems 1-8 and Corollaries 3 and 4, stated as the paper
-- states them. Lemma 2 is proved in Runs.lean.

-- The targets of each transition are consistent (Sect. 2.2.1).
def ConsistentTargets (chart : Chart) : Prop :=
  ∀ t ∈ chart.transitions, ConsistentSet chart.root t.targets

instance (chart : Chart) : Decidable (ConsistentTargets chart) :=
  inferInstanceAs (Decidable (∀ _ ∈ _, _))

-- A statechart (Sect. 2.1, 2.2): states have distinct names, the root is
-- an OR state, every OR state has a default child, basic states have no
-- children, and the sources and targets of each transition are
-- nonempty, consistent sets of states.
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

-- The semantics as STSs (Sect. 3). Each starts in dcomp({root}) with no
-- input.

def fixpointSTS (chart : Chart) : STS Valuation :=
  ⟨fun v => v = ⟨chart.root.initialConfiguration, []⟩, FixpointMove chart⟩

def statemateSTS (chart : Chart) : STS Valuation :=
  ⟨fun v => v = ⟨chart.root.initialConfiguration, []⟩, StatemateMove chart⟩

-- seStatemate is Statemate with external events occurring one by one
-- (Sect. 3). The paper gives no STS for it; this one restricts the
-- Statemate →event transition to a single event.
inductive SingleEventMove (chart : Chart) : Valuation -> Valuation -> Prop where
  | event (config : List String) (event : String) :
      StatemateStable chart ⟨config, []⟩ -> SingleEventMove chart ⟨config, []⟩ ⟨config, [event]⟩
  | step (v : Valuation) (step : List Transition) :
      ¬ StatemateStable chart v ->
      IsStep chart SemanticsVariant.statemate v.config v.input step ->
      SingleEventMove chart v (statemateNext chart v step)

def singleEventSTS (chart : Chart) : STS Valuation :=
  ⟨fun v => v = ⟨chart.root.initialConfiguration, []⟩, SingleEventMove chart⟩

-- The UML STS enqueues generated events at the back of the queue (Sect.
-- 3.4) unless internalPriority is set, as C17 requires.
def umlSTS (chart : Chart) (internalPriority : Bool) : STS UMLValuation :=
  ⟨fun v => v = ⟨chart.root.initialConfiguration, []⟩, UMLMove chart internalPriority⟩

-- σ |= in(s) (Sect. 5.1).
def InState (v : Valuation) (s : String) : Prop := s ∈ v.config

def UMLInState (v : UMLValuation) (s : String) : Prop := s ∈ v.config

-- σ ⇝ σ' under each semantics (Sect. 5.1).

def FixpointLeadsto (chart : Chart) : Valuation -> Valuation -> Prop :=
  Leadsto (FixpointMove chart) FixpointStable

def StatemateLeadsto (chart : Chart) : Valuation -> Valuation -> Prop :=
  Leadsto (StatemateMove chart) (StatemateStable chart)

def SingleEventLeadsto (chart : Chart) : Valuation -> Valuation -> Prop :=
  Leadsto (SingleEventMove chart) (StatemateStable chart)

-- A sequential component is a maximal set X of states such that any
-- x, y ∈ X are inconsistent or ancestrally related (Sect. 5.1).
def SequentialComponent (root : State) (X : List String) : Prop :=
  (∀ x ∈ X, x ∈ root.allLabels) ∧
    (∀ x ∈ X, ∀ y ∈ X, ¬ Consistent root x y ∨ AncestrallyRelated root x y) ∧
    ∀ s ∈ root.allLabels, s ∉ X -> ∃ x ∈ X, ¬ (¬ Consistent root s x ∨ AncestrallyRelated root s x)

-- The relations R_X of Theorems 2 and 4 and R of Theorems 5 and 6.

def FixpointStatemateRelation (chart : Chart) (X : List String) (σ σ' : Valuation) : Prop :=
  (∀ x ∈ X, InState σ x ↔ InState σ' x) ∧ (FixpointStable σ ↔ StatemateStable chart σ')

def StatemateRelation (chart : Chart) (X : List String) (σ σ' : Valuation) : Prop :=
  (∀ x ∈ X, InState σ x ↔ InState σ' x) ∧ (StatemateStable chart σ ↔ StatemateStable chart σ')

def SingleEventUMLRelation (chart : Chart) (σ : Valuation) (σ' : UMLValuation) : Prop :=
  ∀ s ∈ chart.root.allLabels, InState σ s ↔ UMLInState σ' s

-- The constraint sets. C12, C13, C15 and C17 take the paper's form.

def ConstraintsC1C6 (chart : Chart) : Prop :=
  C1 chart ∧ C2 chart ∧ C3 chart ∧ C4 chart ∧ C5 chart ∧ C6 chart

def ConstraintsC2C12 (chart : Chart) : Prop :=
  C2 chart ∧ C3 chart ∧ C4 chart ∧ C5 chart ∧ C6 chart ∧ C7 chart ∧ C8 chart ∧ C9 chart ∧
    C10 chart ∧ C11 chart ∧ C12Paper chart

-- Separated and separable formulas (Sect. 5.5). A separated formula is
-- a boolean combination of formulas whose atoms lie in one sequential
-- component; a separable formula is logically equivalent to one.
inductive Separated (root : State) : Formula -> Prop where
  | component (φ : Formula) (X : List String) :
      SequentialComponent root X -> (∀ s ∈ φ.atoms, s ∈ X) -> Separated root φ
  | and (φ ψ : Formula) : Separated root φ -> Separated root ψ -> Separated root (.and φ ψ)
  | not (φ : Formula) : Separated root φ -> Separated root (.not φ)

def Separable (root : State) (φ : Formula) : Prop :=
  ∃ ψ, Separated root ψ ∧
    ∀ (α : Type) (holds : α -> String -> Prop) (π : Nat -> α) (j : Nat),
      Sat holds π j φ ↔ Sat holds π j ψ

-- Lemma 1 (Sect. 5.2).

-- StepSequence chart variant config steps config' holds when steps are
-- steps taken one after another from config, reaching config'.
inductive StepSequence (chart : Chart) (variant : SemanticsVariant) :
    List String -> List (List Transition) -> List String -> Prop where
  | nil (config : List String) : StepSequence chart variant config [] config
  | cons (config input : List String) (step : List Transition) (steps : List (List Transition))
      (config' : List String) :
      IsStep chart variant config input step ->
      StepSequence chart variant (nextConfig chart.root config step) steps config' ->
      StepSequence chart variant config (step :: steps) config'

-- count(s, σ).
def count (s : String) (config : List String) : Int :=
  if s ∈ config then 1 else 0

-- Lemma 1 as printed: σ' |= in(s) ⇔ count(s, σ)
--   - |{t ∈ ∪ Stᵢ | s ∈ children*(scope(t))}|
--   + |{t ∈ ∪ Stᵢ | s ∈ dcomp(scope(t) ∪ target(t))}| = 1.
-- This reading of the formula has been checked against the PDF.
-- It is false: see lemma1_statement_false in Examples.lean. A transition
-- entering s also adds s's ancestors outside its scope to the second set,
-- and a transition taken twice counts once. mem_foldl_nextConfig below
-- proves what the proof sketch argues: s is active after the steps
-- exactly when the last step that leaves or enters s enters it, or no
-- step does and s was active.
def lemma1_statement : Prop :=
  ∀ (chart : Chart) (variant : SemanticsVariant) (config config' : List String) (s : String)
    (steps : List (List Transition)),
    IsStatechart chart -> StepSequence chart variant config steps config' ->
    let taken := steps.flatten.eraseDups
    (s ∈ config' ↔
      count s config - ((taken.filter fun t => decide (InScope chart.root t s)).length : Int) +
        ((taken.filter fun t => decide (s ∈ chart.root.defaultCompletion
          ((transitionScope chart.root t).toList ++ t.targets))).length : Int) = 1)

theorem inScope_of_mem_entered {root : State} {t : Transition} {s : String}
    (h : s ∈ entered root t) : InScope root t s := by
  unfold entered at h
  exact of_decide_eq_true (List.mem_filter.mp h).2

-- Lemma 1, corrected: after steps, s is active exactly when some step
-- enters s and no later step leaves or enters it, or no step leaves or
-- enters s and s was active.
theorem mem_foldl_nextConfig {root : State} {s : String} :
    ∀ {config : List String} {steps : List (List Transition)},
      s ∈ steps.foldl (nextConfig root) config ↔
        (s ∈ config ∧ ∀ step ∈ steps, ∀ t ∈ step, ¬ InScope root t s) ∨
          ∃ pre step post, steps = pre ++ step :: post ∧ (∃ t ∈ step, s ∈ entered root t) ∧
            ∀ step' ∈ post, ∀ t ∈ step', ¬ InScope root t s
  | config, [] => by simp
  | config, step :: rest => by
      rw [List.foldl_cons, mem_foldl_nextConfig, mem_nextConfig]
      constructor
      · rintro (⟨⟨hin, hstep⟩ | ⟨t, ht, hent⟩, hrest⟩ | ⟨pre, st, post, rfl, hent, hpost⟩)
        · refine Or.inl ⟨hin, ?_⟩
          simp only [List.mem_cons, forall_eq_or_imp]
          exact ⟨hstep, hrest⟩
        · exact Or.inr ⟨[], step, rest, rfl, ⟨t, ht, hent⟩, hrest⟩
        · exact Or.inr ⟨step :: pre, st, post, rfl, hent, hpost⟩
      · rintro (⟨hin, hall⟩ | ⟨pre, st, post, heq, hent, hpost⟩)
        · exact Or.inl ⟨Or.inl ⟨hin, hall step (by simp)⟩,
            fun step' h => hall step' (List.mem_cons_of_mem _ h)⟩
        · cases pre with
          | nil =>
              simp only [List.nil_append, List.cons.injEq] at heq
              obtain ⟨rfl, rfl⟩ := heq
              exact Or.inl ⟨Or.inr hent, hpost⟩
          | cons p pre =>
              simp only [List.cons_append, List.cons.injEq] at heq
              obtain ⟨rfl, rfl⟩ := heq
              exact Or.inr ⟨pre, st, post, rfl, hent, hpost⟩

theorem stepSequence_foldl {chart : Chart} {variant : SemanticsVariant}
    {config config' : List String} {steps : List (List Transition)}
    (h : StepSequence chart variant config steps config') :
    config' = steps.foldl (nextConfig chart.root) config := by
  induction h with
  | nil => rfl
  | cons _ _ _ _ _ _ _ ih => exact ih

-- Two steps compose into one when no state lies in the scope of a
-- transition of each. nextConfig(C, St₁ ∪ St₂) =
-- nextConfig(nextConfig(C, St₁), St₂) does not hold in general.
theorem mem_nextConfig_append {root : State} {config : List String}
    {first second : List Transition}
    (disjoint : ∀ a ∈ first, ∀ b ∈ second, ∀ s, InScope root a s -> ¬ InScope root b s)
    {s : String} :
    s ∈ nextConfig root (nextConfig root config first) second ↔
      s ∈ nextConfig root config (first ++ second) := by
  simp only [mem_nextConfig, List.mem_append]
  constructor
  · rintro (⟨⟨hin, hfirst⟩ | ⟨t, ht, hent⟩, hsecond⟩ | ⟨t, ht, hent⟩)
    · exact Or.inl ⟨hin, fun t ht => ht.elim (hfirst t) (hsecond t)⟩
    · exact Or.inr ⟨t, Or.inl ht, hent⟩
    · exact Or.inr ⟨t, Or.inr ht, hent⟩
  · rintro (⟨hin, hall⟩ | ⟨t, ht | ht, hent⟩)
    · exact Or.inl ⟨Or.inl ⟨hin, fun t ht => hall t (Or.inl ht)⟩,
        fun t ht => hall t (Or.inr ht)⟩
    · exact Or.inl ⟨Or.inr ⟨t, ht, hent⟩,
        fun b hb => disjoint t ht b hb s (inScope_of_mem_entered hent)⟩
    · exact Or.inr ⟨t, ht, hent⟩

-- Theorem 1 (Sect. 5.2). Let SC satisfy C1-C6 and let σ, σ' be stable
-- under both the fixpoint and Statemate semantics.
-- (i) If σ ⇝FP σ', then σ ⇝SM σ'.
-- (ii) If σ ⇝SM σ', then σ ⇝FP σ'.
-- (ii) is false even from the initial configuration: see
-- Examples.theorem1_statement_false. theorem1_of_quiet proves both
-- directions for charts whose transitions generate no events.
def theorem1_statement : Prop :=
  ∀ (chart : Chart) (σ σ' : Valuation), IsStatechart chart -> ConstraintsC1C6 chart ->
    FixpointStable σ -> StatemateStable chart σ -> FixpointStable σ' -> StatemateStable chart σ' ->
    (FixpointLeadsto chart σ σ' -> StatemateLeadsto chart σ σ') ∧
      (StatemateLeadsto chart σ σ' -> FixpointLeadsto chart σ σ')

-- Theorem 1 with C6Strict in place of C6, from legal configurations.
-- It is still false: the paper's →event transition admits any events
-- (∅ ⊂ I' ⊆ E, Sect. 3.2), internal ones included, and an internal
-- transition triggered directly by input need not be triggered by a
-- transition, so C6 does not constrain it. See
-- Examples.theorem1Strict_statement_false.
def theorem1Strict_statement : Prop :=
  ∀ (chart : Chart) (σ σ' : Valuation), IsStatechart chart ->
    C1 chart -> C2 chart -> C3 chart -> C4 chart -> C5 chart -> C6Strict chart ->
    LegalConfiguration chart.root σ.config ->
    FixpointStable σ -> StatemateStable chart σ -> FixpointStable σ' -> StatemateStable chart σ' ->
    (FixpointLeadsto chart σ σ' -> StatemateLeadsto chart σ σ') ∧
      (StatemateLeadsto chart σ σ' -> FixpointLeadsto chart σ σ')

-- Theorem 2 (Sect. 5.2). Let SC satisfy C1-C6 and let X be a sequential
-- component. (i) Each fixpoint run has an R_X-stuttering equivalent
-- Statemate run. (ii) Each Statemate run has an R_X-stuttering
-- equivalent fixpoint run. (ii) is false for the chart of
-- Examples.theorem1_statement_false: see Examples.theorem2_statement_false
-- and theorem2External_statement.
def theorem2_statement : Prop :=
  ∀ (chart : Chart) (X : List String), IsStatechart chart -> ConstraintsC1C6 chart ->
    SequentialComponent chart.root X ->
    (∀ π, IsRun (fixpointSTS chart) π -> ∃ π', IsRun (statemateSTS chart) π' ∧
      StutteringEquivalent (FixpointStatemateRelation chart X) π π') ∧
    (∀ π', IsRun (statemateSTS chart) π' -> ∃ π, IsRun (fixpointSTS chart) π ∧
      StutteringEquivalent (FixpointStatemateRelation chart X) π π')

-- Theorem 3 (Sect. 5.3). Let SC satisfy C2-C12 and let σ, σ' be stable
-- under both the Statemate and seStatemate semantics. If σ ⇝SM σ', then
-- σ ⇝seSM σ₁ ⇝seSM ... ⇝seSM σ'. It is false: the →event transition
-- admits internal events (Sect. 3.2). See Examples.theorem3_statement_false
-- and theorem3External_statement.
def theorem3_statement : Prop :=
  ∀ (chart : Chart) (σ σ' : Valuation), IsStatechart chart -> ConstraintsC2C12 chart ->
    StatemateStable chart σ -> StatemateStable chart σ' ->
    StatemateLeadsto chart σ σ' -> Relation.TransGen (SingleEventLeadsto chart) σ σ'

-- Theorem 4 (Sect. 5.3). Let SC satisfy C2-C12 and let X be a sequential
-- component. Each Statemate run has an R_X-stuttering equivalent
-- seStatemate run. It is false: see Examples.theorem4_statement_false
-- and theorem4External_statement.
def theorem4_statement : Prop :=
  ∀ (chart : Chart) (X : List String), IsStatechart chart -> ConstraintsC2C12 chart ->
    SequentialComponent chart.root X ->
    ∀ π, IsRun (statemateSTS chart) π -> ∃ π', IsRun (singleEventSTS chart) π' ∧
      StutteringEquivalent (StatemateRelation chart X) π π'

-- Theorem 5 (Sect. 5.4). Let SC satisfy C8, C10, C13-C16. Each
-- seStatemate run has an R-stuttering equivalent UML run. The theorem
-- does not assume C17, so it is stated for either queue discipline.
-- Proved: Theorem5.theorem5.
def theorem5_statement : Prop :=
  ∀ (chart : Chart) (internalPriority : Bool), IsStatechart chart ->
    C8 chart -> C10 chart -> C13Paper chart -> C14 chart -> C15Paper chart -> C16 chart ->
    ∀ π, IsRun (singleEventSTS chart) π -> ∃ π', IsRun (umlSTS chart internalPriority) π' ∧
      StutteringEquivalent (SingleEventUMLRelation chart) π π'

-- Theorem 6 (Sect. 5.4). Let SC satisfy C8, C13-C17. Each UML run has an
-- R-stuttering equivalent seStatemate run. It is false: under UML events
-- may arrive while the valuation is unstable (Sect. 3.4), so a run can
-- receive events forever and never take an enabled completion
-- transition, which seStatemate takes at once. See
-- Examples.theorem6_statement_false and theorem6Fair_statement.
def theorem6_statement : Prop :=
  ∀ (chart : Chart) (internalPriority : Bool), IsStatechart chart ->
    C8 chart -> C13Paper chart -> C14 chart -> C15Paper chart -> C16 chart ->
    C17Paper internalPriority ->
    ∀ π', IsRun (umlSTS chart internalPriority) π' -> ∃ π, IsRun (singleEventSTS chart) π ∧
      StutteringEquivalent (SingleEventUMLRelation chart) π π'

-- Theorem 7 (Sect. 5.5). Let SC satisfy C1-C6, let SC' be a sequential
-- component and φ(SC') a PLTL-X formula over in(s), s ∈ SC'. Then
-- FP(SC) |= φ(SC') ⇔ SM(SC) |= φ(SC'). Theorem2.theorem7External proves
-- it for external input (theorem7External_statement). Internal input
-- permits a counterexample. See Examples.theorem7_statement_false.
def theorem7_statement : Prop :=
  ∀ (chart : Chart) (X : List String) (φ : Formula), IsStatechart chart ->
    ConstraintsC1C6 chart -> SequentialComponent chart.root X -> (∀ s ∈ φ.atoms, s ∈ X) ->
    (Models (fixpointSTS chart) InState φ ↔ Models (statemateSTS chart) InState φ)

-- Theorem 8 (Sect. 5.5). Let SC satisfy C2-C5 and C7-C17, let SC' be a
-- sequential component and φ(SC') a PLTL-X formula over SC'. Then
-- SM(SC) |= φ(SC') ⇔ UML(SC) |= φ(SC'). The proof uses Theorem 4, which
-- assumes C6, missing here. It is false even with C1 and C6Strict, since
-- Statemate admits internal input: see Examples.theorem8_statement_false,
-- theorem8External_statement and theorem8Fair_statement.
def theorem8_statement : Prop :=
  ∀ (chart : Chart) (internalPriority : Bool) (X : List String) (φ : Formula),
    IsStatechart chart ->
    C2 chart -> C3 chart -> C4 chart -> C5 chart -> C7 chart -> C8 chart -> C9 chart ->
    C10 chart -> C11 chart -> C12Paper chart -> C13Paper chart -> C14 chart ->
    C15Paper chart -> C16 chart -> C17Paper internalPriority ->
    SequentialComponent chart.root X -> (∀ s ∈ φ.atoms, s ∈ X) ->
    (Models (statemateSTS chart) InState φ ↔
      Models (umlSTS chart internalPriority) UMLInState φ)

-- Corollary 3 (Sect. 5.5). Let SC satisfy C1-C17 and let φ be separable.
-- Then FP(SC) |= φ ⇔ SM(SC) |= φ and SM(SC) |= φ ⇔ UML(SC) |= φ. It is
-- false, as Theorem 8 is: the chart of Examples.theorem8_statement_false
-- meets C1-C17. See Examples.corollary3_statement_false and
-- corollary3Fair_statement.
def corollary3_statement : Prop :=
  ∀ (chart : Chart) (internalPriority : Bool) (φ : Formula), IsStatechart chart ->
    C1 chart -> C2 chart -> C3 chart -> C4 chart -> C5 chart -> C6 chart -> C7 chart ->
    C8 chart -> C9 chart -> C10 chart -> C11 chart -> C12Paper chart -> C13Paper chart ->
    C14 chart -> C15Paper chart -> C16 chart -> C17Paper internalPriority ->
    Separable chart.root φ ->
    (Models (fixpointSTS chart) InState φ ↔ Models (statemateSTS chart) InState φ) ∧
      (Models (statemateSTS chart) InState φ ↔
        Models (umlSTS chart internalPriority) UMLInState φ)

-- Corollary 4 (Sect. 5.5). Let SC be a statechart and φ(SC) a PLTL-X
-- formula. Then seSM(SC) |= φ(SC) ⇔ UML(SC) |= φ(SC). The paper derives
-- it from Lemma 2 and Theorems 5 and 6, which need C8, C10 and C13-C17,
-- and without them it is false: see corollary4_statement_false in
-- Examples.lean.
def corollary4_statement : Prop :=
  ∀ (chart : Chart) (internalPriority : Bool) (φ : Formula), IsStatechart chart ->
    (Models (singleEventSTS chart) InState φ ↔
      Models (umlSTS chart internalPriority) UMLInState φ)

-- Corollary 4 with the hypotheses of Theorems 5 and 6, from which the
-- paper derives it. corollary4_statement_false shows only that the
-- printed corollary omits them. It is false too, for the reason
-- theorem6_statement is: a UML run may postpone a completion step
-- forever. See Examples.corollary4Intended_statement_false and
-- corollary4Fair_statement.
def corollary4Intended_statement : Prop :=
  ∀ (chart : Chart) (internalPriority : Bool) (φ : Formula), IsStatechart chart ->
    C8 chart -> C10 chart -> C13Paper chart -> C14 chart -> C15Paper chart -> C16 chart ->
    C17Paper internalPriority ->
    (Models (singleEventSTS chart) InState φ ↔
      Models (umlSTS chart internalPriority) UMLInState φ)

-- Outcomes: the configurations a reaction to input can end in.

def FixpointOutcome (chart : Chart) (config input config' : List String) : Prop :=
  ∃ step, FixpointReaction chart config input step config'

def StatemateOutcome (chart : Chart) (config input config' : List String) : Prop :=
  ∃ steps, StatemateReaction chart config input steps config'

-- Theorem 1 for a single reaction to external input, the form the
-- paper's prose describes: C1-C5 and C6Strict, a legal configuration and
-- input drawn from E_ext. Unlike theorem1Strict_statement it fixes the
-- input on both sides. Proved: Theorem1.theorem1External.
def theorem1External_statement : Prop :=
  ∀ (chart : Chart) (config input config' : List String), IsStatechart chart ->
    C1 chart -> C2 chart -> C3 chart -> C4 chart -> C5 chart -> C6Strict chart ->
    LegalConfiguration chart.root config -> input ≠ [] ->
    (∀ e ∈ input, e ∉ internalEvents chart) ->
    (FixpointOutcome chart config input config' ↔ StatemateOutcome chart config input config')

-- Theorem 3 for one reaction to external input from a legal
-- configuration, with C6Strict for C6: the paper's proof takes the input
-- from E_ext (Sect. 5.3), and Examples.theorem3_statement_false uses
-- internal input. Proved for charts without completion transitions:
-- Theorem3.theorem3External_of_c1. Open with them: the one refutation
-- known, a join racing completion transitions (joinRace, a comment in
-- Examples.lean), needs forks whose targets are not consistent, which
-- Sect. 2.2.1 forbids. Theorem3.theorem3External_of_split reduces it to
-- theorem3Split_statement, and Theorem3.theorem3Split_of_cascade that to
-- theorem3Cascade_statement.
def theorem3External_statement : Prop :=
  ∀ (chart : Chart) (config input config' : List String), IsStatechart chart ->
    ConstraintsC2C12 chart -> C6Strict chart -> LegalConfiguration chart.root config ->
    StatemateStable chart ⟨config, []⟩ -> input ≠ [] ->
    (∀ e ∈ input, e ∉ internalEvents chart) -> StatemateOutcome chart config input config' ->
    Relation.TransGen (SingleEventLeadsto chart) ⟨config, []⟩ ⟨config', []⟩

-- What theorem3External_statement needs in the case that is open: a
-- chart with a completion transition, and a reaction whose first step
-- takes transitions of two events. The paper's proof lets the events
-- occur one at a time (Sect. 5.3); here some event e of the input reacts
-- alone, reaching config1, and a reaction to other events of the input
-- leads from config1 to config', unless config1 is config'.
def theorem3Split_statement : Prop :=
  ∀ (chart : Chart) (config input config' : List String) (step : List Transition)
    (steps : List (List Transition)), IsStatechart chart -> ConstraintsC2C12 chart ->
    C6Strict chart -> (∃ t ∈ chart.transitions, t.isCompletion) ->
    LegalConfiguration chart.root config -> StatemateStable chart ⟨config, []⟩ ->
    (∀ e ∈ input, e ∉ internalEvents chart) ->
    StatemateReaction chart config input (step :: steps) config' ->
    (∃ t ∈ step, ∃ u ∈ step, t.event ≠ u.event) ->
    ∃ e ∈ input, ∃ config1, StatemateOutcome chart config [e] config1 ∧
      (config1 = config' ∨ ∃ input', input' ≠ [] ∧ (∀ x ∈ input', x ∈ input ∧ x ≠ e) ∧
        StatemateOutcome chart config1 input' config')

-- theorem3Split_statement with the first step of the reaction to e
-- fixed as the paper's base case fixes it (Sect. 5.3): no event of the
-- step precedes e, and e takes the transitions of the step it
-- triggers. What is open is the rest of the paper's proof, the steps of
-- internal and completion transitions after it.
def theorem3Cascade_statement : Prop :=
  ∀ (chart : Chart) (config input config' : List String) (step : List Transition)
    (steps : List (List Transition)), IsStatechart chart -> ConstraintsC2C12 chart ->
    C6Strict chart -> (∃ t ∈ chart.transitions, t.isCompletion) ->
    LegalConfiguration chart.root config -> StatemateStable chart ⟨config, []⟩ ->
    (∀ e ∈ input, e ∉ internalEvents chart) ->
    StatemateReaction chart config input (step :: steps) config' ->
    (∃ t ∈ step, ∃ u ∈ step, t.event ≠ u.event) ->
    ∃ e, (∃ t ∈ step, t.event = some e) ∧
      (∀ u ∈ step, ∀ f, u.event = some f -> ¬ Prec chart (fun _ => True) f e) ∧
      ∃ steps1 config1,
        StatemateSuperstep chart (statemateNext chart ⟨config, [e]⟩
          (step.filter fun t => t.event = some e)) steps1 ⟨config1, []⟩ ∧
        (config1 = config' ∨ ∃ input', input' ≠ [] ∧ (∀ x ∈ input', x ∈ input ∧ x ≠ e) ∧
          StatemateOutcome chart config1 input' config')

-- Theorems 2, 3, 4, 7 and 8 for external input.

-- ExternalMove chart stable next v w is next v w where the events
-- arriving at a stable valuation are external. The paper's →event
-- transitions allow internal events (Sect. 3.2, 3.3), and with them
-- Theorems 1 and 3 fail (theorem1Strict_statement, theorem3_statement);
-- their proofs take the input from E_ext.
def ExternalMove (chart : Chart) (stable : Valuation -> Prop)
    (next : Valuation -> Valuation -> Prop) (v w : Valuation) : Prop :=
  next v w ∧ (stable v -> ∀ e ∈ w.input, e ∉ internalEvents chart)

def fixpointExternalSTS (chart : Chart) : STS Valuation :=
  ⟨(fixpointSTS chart).init, ExternalMove chart FixpointStable (FixpointMove chart)⟩

def statemateExternalSTS (chart : Chart) : STS Valuation :=
  ⟨(statemateSTS chart).init, ExternalMove chart (StatemateStable chart) (StatemateMove chart)⟩

def singleEventExternalSTS (chart : Chart) : STS Valuation :=
  ⟨(singleEventSTS chart).init,
    ExternalMove chart (StatemateStable chart) (SingleEventMove chart)⟩

-- ComponentRelation X is R_X of Theorems 2 and 4 without the stability
-- conjunct: σ and σ' agree on the states of X, which is all a PLTL-X
-- formula over X observes (Lemma 2, Theorem 7). With the conjunct,
-- Theorems 2 and 4 are false (Examples.theorem2_statement_false,
-- Examples.theorem4_statement_false): a Statemate superstep can change X
-- in an unstable valuation followed by another unstable one, which no
-- fixpoint run, nor here any seStatemate run, can match.
def ComponentRelation (X : List String) (σ σ' : Valuation) : Prop :=
  ∀ x ∈ X, InState σ x ↔ InState σ' x

-- Theorem 2 for external input: the hypotheses of
-- theorem1External_statement, and ComponentRelation for R_X. Proved:
-- Theorem2.theorem2External.
def theorem2External_statement : Prop :=
  ∀ (chart : Chart) (X : List String), IsStatechart chart ->
    C1 chart -> C2 chart -> C3 chart -> C4 chart -> C5 chart -> C6Strict chart ->
    SequentialComponent chart.root X ->
    (∀ π, IsRun (fixpointExternalSTS chart) π -> ∃ π', IsRun (statemateExternalSTS chart) π' ∧
      StutteringEquivalent (ComponentRelation X) π π') ∧
    (∀ π', IsRun (statemateExternalSTS chart) π' -> ∃ π, IsRun (fixpointExternalSTS chart) π ∧
      StutteringEquivalent (ComponentRelation X) π π')

-- Theorem 4 for external input: the hypotheses of
-- theorem3External_statement, and ComponentRelation for R_X. It follows
-- from theorem4Runs_statement (Theorem4.theorem4External_of_runs).
-- Proved for charts without completion transitions:
-- Theorem4.theorem4External_of_c1. Open in general, as
-- theorem3External_statement is.
def theorem4External_statement : Prop :=
  ∀ (chart : Chart) (X : List String), IsStatechart chart -> ConstraintsC2C12 chart ->
    C6Strict chart -> SequentialComponent chart.root X ->
    ∀ π, IsRun (statemateExternalSTS chart) π -> ∃ π', IsRun (singleEventExternalSTS chart) π' ∧
      StutteringEquivalent (ComponentRelation X) π π'

-- Theorem 4 per run, for external input: one seStatemate run is
-- stuttering equivalent to the Statemate run on every sequential
-- component, as the run of the paper's proof is (Sect. 5.3). Theorem 8
-- per run rests on it (Theorem8.theorem8Runs_of_theorem4Runs). Proved
-- for charts without completion transitions: Theorem4.theorem4Runs_of_c1.
-- Open in general, as theorem3External_statement is.
def theorem4Runs_statement : Prop :=
  ∀ (chart : Chart), IsStatechart chart -> ConstraintsC2C12 chart -> C6Strict chart ->
    ∀ π, IsRun (statemateExternalSTS chart) π -> ∃ π', IsRun (singleEventExternalSTS chart) π' ∧
      ∀ X, SequentialComponent chart.root X -> StutteringEquivalent (ComponentRelation X) π π'

-- Theorem 7 for external input, which follows from
-- theorem2External_statement and Lemma 2 as Theorem 7 follows from
-- Theorem 2. Proved: Theorem2.theorem7External.
def theorem7External_statement : Prop :=
  ∀ (chart : Chart) (X : List String) (φ : Formula), IsStatechart chart ->
    C1 chart -> C2 chart -> C3 chart -> C4 chart -> C5 chart -> C6Strict chart ->
    SequentialComponent chart.root X -> (∀ s ∈ φ.atoms, s ∈ X) ->
    (Models (fixpointExternalSTS chart) InState φ ↔ Models (statemateExternalSTS chart) InState φ)

-- UMLExternalMove is UMLMove with the →event transition restricted to
-- external events. Sect. 3.4 describes it as the occurrence of external
-- events but takes them from all of E.
inductive UMLExternalMove (chart : Chart) (internalPriority : Bool) :
    UMLValuation -> UMLValuation -> Prop where
  | event (v : UMLValuation) (events : List String) :
      events ≠ [] -> (∀ e ∈ events, e ∉ internalEvents chart) ->
      UMLExternalMove chart internalPriority v ⟨v.config, v.queue ++ events⟩
  | step (config : List String) (event : String) (queue : List String)
      (step : List Transition) (order : List String) :
      UMLStable chart config ->
      IsStep chart SemanticsVariant.uml config [event] step ->
      order.Perm (generatedEvents step) ->
      UMLExternalMove chart internalPriority ⟨config, event :: queue⟩
        ⟨nextConfig chart.root config step, enqueue internalPriority order queue⟩
  | completion (config queue : List String) (step : List Transition) (order : List String) :
      ¬ UMLStable chart config ->
      IsStep chart SemanticsVariant.uml config [] step ->
      order.Perm (generatedEvents step) ->
      UMLExternalMove chart internalPriority ⟨config, queue⟩
        ⟨nextConfig chart.root config step, enqueue internalPriority order queue⟩

def umlExternalSTS (chart : Chart) (internalPriority : Bool) : STS UMLValuation :=
  ⟨(umlSTS chart internalPriority).init, UMLExternalMove chart internalPriority⟩

-- Theorem 8 for external input: the printed hypotheses with C6Strict,
-- which Theorem 4 needs, and external input under both semantics.
-- Theorem4.theorem8SingleEvent_of_c1 proves the Statemate/seStatemate
-- half for charts without completion transitions. It is false, as
-- theorem6_statement is: a UML run may receive events forever and never
-- take an enabled completion transition. See
-- Examples.theorem8External_statement_false and theorem8Fair_statement.
def theorem8External_statement : Prop :=
  ∀ (chart : Chart) (internalPriority : Bool) (X : List String) (φ : Formula),
    IsStatechart chart ->
    C2 chart -> C3 chart -> C4 chart -> C5 chart -> C6Strict chart -> C7 chart -> C8 chart ->
    C9 chart -> C10 chart -> C11 chart -> C12Paper chart -> C13Paper chart -> C14 chart ->
    C15Paper chart -> C16 chart -> C17Paper internalPriority ->
    SequentialComponent chart.root X -> (∀ s ∈ φ.atoms, s ∈ X) ->
    (Models (statemateExternalSTS chart) InState φ ↔
      Models (umlExternalSTS chart internalPriority) UMLInState φ)

-- Fair UML runs.

-- UMLStepMove is UMLMove without the →event transition: a →step or a
-- →completionstep transition (Sect. 3.4). UMLExternalMove has the same
-- two.
inductive UMLStepMove (chart : Chart) (internalPriority : Bool) :
    UMLValuation -> UMLValuation -> Prop where
  | step (config : List String) (event : String) (queue : List String)
      (step : List Transition) (order : List String) :
      UMLStable chart config ->
      IsStep chart SemanticsVariant.uml config [event] step ->
      order.Perm (generatedEvents step) ->
      UMLStepMove chart internalPriority ⟨config, event :: queue⟩
        ⟨nextConfig chart.root config step, enqueue internalPriority order queue⟩
  | completion (config queue : List String) (step : List Transition) (order : List String) :
      ¬ UMLStable chart config ->
      IsStep chart SemanticsVariant.uml config [] step ->
      order.Perm (generatedEvents step) ->
      UMLStepMove chart internalPriority ⟨config, queue⟩
        ⟨nextConfig chart.root config step, enqueue internalPriority order queue⟩

-- A UML run is fair when it takes infinitely many steps. Events may
-- arrive in any valuation (Sect. 3.4), so a run may receive events
-- forever and never take a pending step; Theorem 6 fails for such runs
-- (theorem6_statement). A fair run never leaves a step pending for good,
-- since a stable valuation with an empty queue can only receive events.
def UMLFair (chart : Chart) (internalPriority : Bool) (π : Nat -> UMLValuation) : Prop :=
  ∀ n, ∃ m, n ≤ m ∧ UMLStepMove chart internalPriority (π m) (π (m + 1))

-- sts |= φ over the fair runs of a UML STS.
def FairModels (sts : STS UMLValuation) (chart : Chart) (internalPriority : Bool)
    (φ : Formula) : Prop :=
  ∀ π, IsRun sts π -> UMLFair chart internalPriority π -> Sat UMLInState π 0 φ

-- Theorem 5 with a fair UML run: theorem5_statement, where the UML run
-- also takes infinitely many steps, as corollary4Fair_statement needs.
-- Proved: Theorem5.theorem5Fair.
def theorem5Fair_statement : Prop :=
  ∀ (chart : Chart) (internalPriority : Bool), IsStatechart chart ->
    C8 chart -> C10 chart -> C13Paper chart -> C14 chart -> C15Paper chart -> C16 chart ->
    ∀ π, IsRun (singleEventSTS chart) π -> ∃ π', IsRun (umlSTS chart internalPriority) π' ∧
      UMLFair chart internalPriority π' ∧ StutteringEquivalent (SingleEventUMLRelation chart) π π'

-- Theorem 6 for fair UML runs, with C10. It is false without fairness
-- (theorem6_statement) and false without C10
-- (theorem6FairPrinted_statement). Proved: Theorem5.theorem6Fair.
def theorem6Fair_statement : Prop :=
  ∀ (chart : Chart) (internalPriority : Bool), IsStatechart chart ->
    C8 chart -> C10 chart -> C13Paper chart -> C14 chart -> C15Paper chart -> C16 chart ->
    C17Paper internalPriority ->
    ∀ π', IsRun (umlSTS chart internalPriority) π' -> UMLFair chart internalPriority π' ->
      ∃ π, IsRun (singleEventSTS chart) π ∧ StutteringEquivalent (SingleEventUMLRelation chart) π π'

-- Theorem 6 for fair UML runs with the printed hypotheses, C8 and
-- C13-C17. The paper's proof sketch says C10 "is not needed, since in an
-- unstable UML valuation an internal and a completion transition cannot
-- be both enabled". It is needed, since seStatemate must take the steps
-- UML takes: when a completion transition and an internal transition
-- conflict and the internal one has priority, seStatemate takes the
-- internal one where UML takes the completion one. See
-- Examples.theorem6FairPrinted_statement_false.
def theorem6FairPrinted_statement : Prop :=
  ∀ (chart : Chart) (internalPriority : Bool), IsStatechart chart ->
    C8 chart -> C13Paper chart -> C14 chart -> C15Paper chart -> C16 chart ->
    C17Paper internalPriority ->
    ∀ π', IsRun (umlSTS chart internalPriority) π' -> UMLFair chart internalPriority π' ->
      ∃ π, IsRun (singleEventSTS chart) π ∧ StutteringEquivalent (SingleEventUMLRelation chart) π π'

-- Corollary 4 over fair UML runs, for formulas over the states of SC (the
-- paper's φ(SC)), under the hypotheses of theorem5Fair_statement and
-- theorem6Fair_statement, from which it follows by Lemma 2 as the paper
-- derives Corollary 4 from Theorems 5 and 6. Proved:
-- Theorem5.corollary4Fair.
def corollary4Fair_statement : Prop :=
  ∀ (chart : Chart) (internalPriority : Bool) (φ : Formula), IsStatechart chart ->
    C8 chart -> C10 chart -> C13Paper chart -> C14 chart -> C15Paper chart -> C16 chart ->
    C17Paper internalPriority -> (∀ s ∈ φ.atoms, s ∈ chart.root.allLabels) ->
    (Models (singleEventSTS chart) InState φ ↔
      FairModels (umlSTS chart internalPriority) chart internalPriority φ)

-- Theorem 8 for external input and fair UML runs.
-- Theorem5.theorem8Fair_of_runs derives it from theorem8Runs_statement,
-- and Theorem8.theorem8Fair_of_theorem4Runs from theorem4Runs_statement.
-- Proved for charts without completion transitions:
-- Theorem8.theorem8Fair_of_c1. Open in general.
def theorem8Fair_statement : Prop :=
  ∀ (chart : Chart) (internalPriority : Bool) (X : List String) (φ : Formula),
    IsStatechart chart ->
    C2 chart -> C3 chart -> C4 chart -> C5 chart -> C6Strict chart -> C7 chart -> C8 chart ->
    C9 chart -> C10 chart -> C11 chart -> C12Paper chart -> C13Paper chart -> C14 chart ->
    C15Paper chart -> C16 chart -> C17Paper internalPriority ->
    SequentialComponent chart.root X -> (∀ s ∈ φ.atoms, s ∈ X) ->
    (Models (statemateExternalSTS chart) InState φ ↔
      FairModels (umlExternalSTS chart internalPriority) chart internalPriority φ)

-- Theorems 7 and 8 per run.

-- π and π' satisfy the same PLTL-X formulas over each sequential
-- component.
def SameComponentFormulas {α β : Type} (root : State) (holds : α -> String -> Prop)
    (holds' : β -> String -> Prop) (π : Nat -> α) (π' : Nat -> β) : Prop :=
  ∀ X φ, SequentialComponent root X -> (∀ s ∈ φ.atoms, s ∈ X) ->
    (Sat holds π 0 φ ↔ Sat holds' π' 0 φ)

-- The paper proves Theorems 7 and 8 by giving each run a stuttering
-- equivalent run of the other STS (Theorems 2, 4, 5 and 6), and that run
-- does not depend on the component. Corollary 3 rests on this, since a
-- separable formula combines formulas over different components.
-- theorem7Runs_statement and theorem8Runs_statement state it.

-- Proved: Theorem2.theorem7Runs.
def theorem7Runs_statement : Prop :=
  ∀ (chart : Chart), IsStatechart chart ->
    C1 chart -> C2 chart -> C3 chart -> C4 chart -> C5 chart -> C6Strict chart ->
    (∀ π, IsRun (fixpointExternalSTS chart) π -> ∃ π', IsRun (statemateExternalSTS chart) π' ∧
      SameComponentFormulas chart.root InState InState π π') ∧
    (∀ π', IsRun (statemateExternalSTS chart) π' -> ∃ π, IsRun (fixpointExternalSTS chart) π ∧
      SameComponentFormulas chart.root InState InState π π')

-- It follows from theorem4Runs_statement
-- (Theorem8.theorem8Runs_of_theorem4Runs). Its second half, from UML to
-- Statemate, is proved without C1: Theorem8.theorem8RunsUML. Proved for
-- charts without completion transitions: Theorem8.theorem8Runs_of_c1.
-- Open in general. theorem8Fair_statement rests on it
-- (Theorem5.theorem8Fair_of_runs). No corollary does:
-- corollary3Fair_statement assumes C1, as Corollary 3 does
-- (Theorem8.corollary3Fair), and corollary4Fair_statement follows from
-- Theorems 5 and 6 (Theorem5.corollary4Fair).
def theorem8Runs_statement : Prop :=
  ∀ (chart : Chart) (internalPriority : Bool), IsStatechart chart ->
    C2 chart -> C3 chart -> C4 chart -> C5 chart -> C6Strict chart -> C7 chart -> C8 chart ->
    C9 chart -> C10 chart -> C11 chart -> C12Paper chart -> C13Paper chart -> C14 chart ->
    C15Paper chart -> C16 chart -> C17Paper internalPriority ->
    (∀ π, IsRun (statemateExternalSTS chart) π ->
      ∃ π', IsRun (umlExternalSTS chart internalPriority) π' ∧ UMLFair chart internalPriority π' ∧
        SameComponentFormulas chart.root InState UMLInState π π') ∧
    (∀ π', IsRun (umlExternalSTS chart internalPriority) π' -> UMLFair chart internalPriority π' ->
      ∃ π, IsRun (statemateExternalSTS chart) π ∧ SameComponentFormulas chart.root InState UMLInState π π')

-- Corollary 3 for external input and fair UML runs, with the hypotheses
-- of theorem7Runs_statement and theorem8Runs_statement, from which it
-- follows (Theorem5.corollary3Fair_of_runs). They include C1, so
-- Theorem8.theorem8Runs_of_c1 suffices. Proved: Theorem8.corollary3Fair.
def corollary3Fair_statement : Prop :=
  ∀ (chart : Chart) (internalPriority : Bool) (φ : Formula), IsStatechart chart ->
    C1 chart -> C2 chart -> C3 chart -> C4 chart -> C5 chart -> C6Strict chart -> C7 chart ->
    C8 chart -> C9 chart -> C10 chart -> C11 chart -> C12Paper chart -> C13Paper chart ->
    C14 chart -> C15Paper chart -> C16 chart -> C17Paper internalPriority ->
    Separable chart.root φ ->
    (Models (fixpointExternalSTS chart) InState φ ↔ Models (statemateExternalSTS chart) InState φ) ∧
      (Models (statemateExternalSTS chart) InState φ ↔
        FairModels (umlExternalSTS chart internalPriority) chart internalPriority φ)

-- Basic facts under C1.

-- Only a completion transition is enabled by no events.
theorem enabled_nil_isCompletion {chart : Chart} {config : List String} {t : Transition}
    (h : Enabled chart config [] t) : t.isCompletion := by
  obtain ⟨_, _, hev⟩ := h
  unfold Transition.isCompletion
  cases he : t.event with
  | none => rfl
  | some e => exact absurd (hev e (by simp [he])) (by simp)

-- Under C1 every configuration is stable under UML.
theorem umlStable_of_c1 {chart : Chart} (h : C1 chart) (config : List String) :
    UMLStable chart config :=
  fun t ht hen => h t ht (enabled_nil_isCompletion hen)

-- Under C1 a STATEMATE valuation is stable exactly when it has no input.
theorem statemateStable_iff_of_c1 {chart : Chart} (h : C1 chart) (v : Valuation) :
    StatemateStable chart v ↔ v.input = [] :=
  ⟨fun hs => hs.1, fun hi => ⟨hi, umlStable_of_c1 h v.config⟩⟩

-- Fixpoint, STATEMATE and single-event STATEMATE use the same priority,
-- so their steps agree on the same input.
theorem isStep_fixpoint_iff_statemate {chart : Chart} {config input : List String}
    {step : List Transition} :
    IsStep chart SemanticsVariant.fixpoint config input step ↔
      IsStep chart SemanticsVariant.statemate config input step :=
  Iff.rfl

-- A step of a chart whose transitions generate nothing generates nothing.
theorem generatedEvents_nil {chart : Chart} {variant : SemanticsVariant}
    {config input : List String} {step : List Transition}
    (quiet : ∀ t ∈ chart.transitions, t.generated = [])
    (h : IsStep chart variant config input step) : generatedEvents step = [] := by
  apply List.eq_nil_iff_forall_not_mem.mpr
  intro e he
  obtain ⟨t, ht, het⟩ := mem_generatedEvents.mp he
  rw [quiet t (h.1 t ht).1] at het
  simp at het

-- Coincidence without completion transitions or generated events.

-- A STATEMATE reaction then takes exactly one step.
theorem statemateReaction_of_quiet {chart : Chart} {config input config' : List String}
    {steps : List (List Transition)} (c1 : C1 chart)
    (quiet : ∀ t ∈ chart.transitions, t.generated = []) (hinput : input ≠ [])
    (h : StatemateReaction chart config input steps config') :
    ∃ step, steps = [step] ∧ IsStep chart SemanticsVariant.statemate config input step ∧
      config' = nextConfig chart.root config step := by
  cases h with
  | stable _ hs => exact absurd hs.1 hinput
  | step _ step rest _ _ hstep hrest =>
      have hgen := generatedEvents_nil quiet hstep
      have hs : StatemateStable chart (statemateNext chart ⟨config, input⟩ step) :=
        (statemateStable_iff_of_c1 c1 _).mpr hgen
      obtain ⟨hnil, heq⟩ := statemateSuperstep_of_stable hs hrest
      simp only [statemateNext, Valuation.mk.injEq] at heq
      exact ⟨step, by rw [hnil], hstep, heq.1⟩

-- Fixpoint and STATEMATE reactions coincide step for step.
theorem fixpointReaction_iff_statemateReaction {chart : Chart}
    {config input config' : List String} {step : List Transition} (c1 : C1 chart)
    (quiet : ∀ t ∈ chart.transitions, t.generated = []) (hinput : input ≠ []) :
    FixpointReaction chart config input step config' ↔
      StatemateReaction chart config input [step] config' := by
  constructor
  · rintro ⟨_, hstep, rfl⟩
    have hgen := generatedEvents_nil quiet hstep
    rw [hgen, List.append_nil] at hstep
    have hnext : statemateNext chart ⟨config, input⟩ step =
        ⟨nextConfig chart.root config step, []⟩ := by
      simp [statemateNext, hgen]
    refine StatemateSuperstep.step _ step [] _ (fun hs => hinput hs.1) hstep ?_
    rw [hnext]
    exact StatemateSuperstep.stable _ ((statemateStable_iff_of_c1 c1 _).mpr rfl)
  · intro h
    obtain ⟨step', hsteps, hstep, hconfig⟩ := statemateReaction_of_quiet c1 quiet hinput h
    cases hsteps
    have hgen := generatedEvents_nil quiet hstep
    refine ⟨hinput, ?_, hconfig⟩
    rw [hgen, List.append_nil]
    exact hstep

theorem fixpointOutcome_iff_statemateOutcome {chart : Chart}
    {config input config' : List String} (c1 : C1 chart)
    (quiet : ∀ t ∈ chart.transitions, t.generated = []) (hinput : input ≠ []) :
    FixpointOutcome chart config input config' ↔ StatemateOutcome chart config input config' := by
  constructor
  · rintro ⟨step, h⟩
    exact ⟨[step], (fixpointReaction_iff_statemateReaction c1 quiet hinput).mp h⟩
  · rintro ⟨steps, h⟩
    obtain ⟨step, rfl, _, _⟩ := statemateReaction_of_quiet c1 quiet hinput h
    exact ⟨step, (fixpointReaction_iff_statemateReaction c1 quiet hinput).mpr h⟩

-- For a single event, single-event STATEMATE is STATEMATE.
theorem singleEventReaction_singleton {chart : Chart} {config config' : List String}
    {event : String} {steps : List (List Transition)} :
    SingleEventStatemateReaction chart config [event] steps config' ↔
      StatemateReaction chart config [event] steps config' := by
  constructor
  · rintro ⟨order, hperm, hrun⟩
    rw [List.perm_singleton.mp hperm] at hrun
    cases hrun with
    | cons _ _ _ steps₁ steps₂ config₁ _ hreact hrest =>
        cases hrest
        rw [List.append_nil]
        exact hreact
  · intro h
    refine ⟨[event], List.Perm.refl _, ?_⟩
    have := SingleEventRun.cons config event [] steps [] config' config' h
      (SingleEventRun.nil config')
    rw [List.append_nil] at this
    exact this

-- Under C1 with no generated events, a UML reaction to one event is a
-- single UML step.
theorem umlReaction_of_quiet {chart : Chart} {internalPriority : Bool}
    {config config' : List String} {event : String} {steps : List (List Transition)}
    (c1 : C1 chart) (quiet : ∀ t ∈ chart.transitions, t.generated = []) :
    UMLReaction chart internalPriority config [] [event] steps config' ↔
      ∃ step, steps = [step] ∧ IsStep chart SemanticsVariant.uml config [event] step ∧
        config' = nextConfig chart.root config step := by
  constructor
  · rintro ⟨order, hperm, hrun⟩
    rw [List.perm_singleton.mp hperm, List.nil_append] at hrun
    cases hrun with
    | step _ _ _ step order' rest _ _ hstep hord hrest =>
        have hgen := generatedEvents_nil quiet hstep
        rw [hgen, List.perm_nil] at hord
        subst hord
        have hq : enqueue internalPriority [] [] = [] := by
          cases internalPriority <;> rfl
        rw [hq] at hrest
        cases hrest with
        | done _ _ => exact ⟨step, rfl, hstep, rfl⟩
        | completion _ _ _ _ _ _ hn _ _ _ => exact absurd (umlStable_of_c1 c1 _) hn
    | completion _ _ _ _ _ _ hn _ _ _ => exact absurd (umlStable_of_c1 c1 _) hn
  · rintro ⟨step, rfl, hstep, rfl⟩
    refine ⟨[event], List.Perm.refl _, ?_⟩
    have hgen := generatedEvents_nil quiet hstep
    have hrun := UMLRun.step (internalPriority := internalPriority) config event [] step []
      [] _ (umlStable_of_c1 c1 config) hstep (by rw [hgen]) (by
        have hq : enqueue internalPriority [] [] = [] := by
          cases internalPriority <;> rfl
        rw [hq]
        exact UMLRun.done _ (umlStable_of_c1 c1 _))
    simpa using hrun

-- Toward Theorem 1: ⇝ under the fixpoint and Statemate semantics is a
-- reaction.

-- σ ⇝FP σ' is a single fixpoint step on some input.
theorem fixpointLeadsto_iff {chart : Chart} {config : List String} {σ' : Valuation} :
    FixpointLeadsto chart ⟨config, []⟩ σ' ↔
      σ'.input = [] ∧ ∃ input step, FixpointReaction chart config input step σ'.config := by
  constructor
  · rintro ⟨_, hσ', hchain⟩
    cases hchain with
    | single _ _ hmove =>
        cases hmove with
        | event _ input hinput => exact absurd hσ' hinput
        | step _ _ hn => exact absurd rfl hn
    | cons _ b _ hmove hb hrest =>
        cases hmove with
        | step _ _ hn => exact absurd rfl hn
        | event _ input hinput =>
            cases hrest with
            | single _ _ hmove =>
                cases hmove with
                | event => contradiction
                | step _ step _ hstep => exact ⟨rfl, input, step, hinput, hstep, rfl⟩
            | cons _ c _ hmove hc _ =>
                cases hmove with
                | event => contradiction
                | step => exact absurd rfl hc
  · rintro ⟨hσ', input, step, hinput, hstep, hconfig⟩
    obtain ⟨config', input'⟩ := σ'
    simp only at hσ' hconfig
    subst hσ' hconfig
    exact ⟨rfl, rfl, UnstableChain.cons _ _ _ (FixpointMove.event config input hinput) hinput
      (UnstableChain.single _ _ (FixpointMove.step ⟨config, input⟩ step hinput hstep))⟩

-- From an unstable valuation, an unstable chain to a stable valuation is
-- a superstep.
theorem statemateChain_iff {chart : Chart} {v σ' : Valuation} (hv : ¬ StatemateStable chart v)
    (hσ' : StatemateStable chart σ') :
    UnstableChain (StatemateMove chart) (StatemateStable chart) v σ' ↔
      ∃ steps, StatemateSuperstep chart v steps σ' := by
  constructor
  · intro h
    induction h with
    | single a b hmove =>
        cases hmove with
        | event _ _ hs => exact absurd hs hv
        | step _ step _ hstep =>
            exact ⟨[step], StatemateSuperstep.step _ step [] _ hv hstep
              (StatemateSuperstep.stable _ hσ')⟩
    | cons a b c hmove hb _ ih =>
        cases hmove with
        | event _ _ hs => exact absurd hs hv
        | step _ step _ hstep =>
            obtain ⟨steps, hsteps⟩ := ih hb hσ'
            exact ⟨step :: steps, StatemateSuperstep.step _ step steps _ hv hstep hsteps⟩
  · rintro ⟨steps, h⟩
    induction h with
    | stable _ hs => exact absurd hs hv
    | step a step steps _ _ hstep hrest ih =>
        by_cases hnext : StatemateStable chart (statemateNext chart a step)
        · obtain ⟨_, heq⟩ := statemateSuperstep_of_stable hnext hrest
          exact heq ▸ UnstableChain.single _ _ (StatemateMove.step a step hv hstep)
        · exact UnstableChain.cons _ _ _ (StatemateMove.step a step hv hstep) hnext
            (ih hnext hσ')

-- From a stable valuation, a Statemate move is an →event transition.
theorem statemateMove_of_stable {chart : Chart} {v w : Valuation}
    (hv : StatemateStable chart v) (h : StatemateMove chart v w) :
    w = ⟨v.config, w.input⟩ ∧ w.input ≠ [] := by
  cases h with
  | event _ _ _ hinput => exact ⟨rfl, hinput⟩
  | step _ _ hn => exact absurd hv hn

-- σ ⇝SM σ' is a Statemate reaction to some input.
theorem statemateLeadsto_iff {chart : Chart} {config : List String} {σ' : Valuation}
    (hσ : StatemateStable chart ⟨config, []⟩) (hσ' : StatemateStable chart σ') :
    StatemateLeadsto chart ⟨config, []⟩ σ' ↔
      ∃ input steps, input ≠ [] ∧ StatemateReaction chart config input steps σ'.config := by
  obtain ⟨config', input'⟩ := σ'
  have hinput' : input' = [] := hσ'.1
  subst hinput'
  constructor
  · rintro ⟨_, _, hchain⟩
    cases hchain with
    | single _ _ hmove => exact absurd rfl (statemateMove_of_stable hσ hmove).2
    | cons _ b _ hmove hb hrest =>
        obtain ⟨hbeq, hinput⟩ := statemateMove_of_stable hσ hmove
        obtain ⟨steps, h⟩ := (statemateChain_iff hb hσ').mp hrest
        rw [hbeq] at h
        exact ⟨b.input, steps, hinput, h⟩
  · rintro ⟨input, steps, hinput, h⟩
    have hb : ¬ StatemateStable chart ⟨config, input⟩ := fun hs => hinput hs.1
    exact ⟨hσ, hσ', UnstableChain.cons _ _ _ (StatemateMove.event config input hσ hinput) hb
      ((statemateChain_iff hb hσ').mpr ⟨steps, h⟩)⟩

-- Theorem 1 for charts whose transitions generate no events. There each
-- Statemate reaction is a single step, the fixpoint step.
theorem theorem1_of_quiet {chart : Chart} {σ σ' : Valuation} (c1 : C1 chart)
    (quiet : ∀ t ∈ chart.transitions, t.generated = []) (hσ : StatemateStable chart σ)
    (hσ' : StatemateStable chart σ') :
    (FixpointLeadsto chart σ σ' -> StatemateLeadsto chart σ σ') ∧
      (StatemateLeadsto chart σ σ' -> FixpointLeadsto chart σ σ') := by
  obtain ⟨config, input⟩ := σ
  have hinput : input = [] := hσ.1
  subst hinput
  constructor
  · intro h
    obtain ⟨_, input, step, hreact⟩ := fixpointLeadsto_iff.mp h
    obtain ⟨steps, hsm⟩ := (fixpointOutcome_iff_statemateOutcome c1 quiet hreact.1).mp ⟨step, hreact⟩
    exact (statemateLeadsto_iff hσ hσ').mpr ⟨input, steps, hreact.1, hsm⟩
  · intro h
    obtain ⟨input, steps, hinput, hsm⟩ := (statemateLeadsto_iff hσ hσ').mp h
    obtain ⟨step, hfp⟩ := (fixpointOutcome_iff_statemateOutcome c1 quiet hinput).mpr ⟨steps, hsm⟩
    exact fixpointLeadsto_iff.mpr ⟨hσ'.1, input, step, hfp⟩

end SC
