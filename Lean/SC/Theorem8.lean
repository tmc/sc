import SC.Theorem4
import SC.Theorem5

namespace SC

-- Theorem 8 and Corollary 3 (Eshuis 2009, Sect. 5.5) for external input
-- and fair UML runs. A Statemate run has a seStatemate run that is
-- stuttering equivalent to it on every sequential component (Theorem 4
-- per run, theorem4Runs_statement), and that run has a fair UML run that
-- is stuttering equivalent to it on all states (Theorem 5). A fair UML
-- run has a seStatemate run that is stuttering equivalent to it on all
-- states (Theorem 6), and that run is a Statemate run. Lemma 2 turns
-- each equivalence into agreement on PLTL-X formulas. Theorem 4 per run
-- is proved for charts without completion transitions.

-- The states of a sequential component are states of the chart.
theorem inState_iff_of_component {chart : Chart} {X : List String} {φ : Formula}
    (hX : SequentialComponent chart.root X) (hφ : ∀ s ∈ φ.atoms, s ∈ X) :
    ∀ s ∈ φ.atoms, ∀ σ u, SingleEventUMLRelation chart σ u -> (InState σ s ↔ UMLInState u s) :=
  fun s hs _ _ hR => hR s (hX.1 s (hφ s hs))

-- Theorem 8 per run, from UML to Statemate: the second half of
-- theorem8Runs_statement, without C1.
theorem theorem8RunsUML :
    ∀ (chart : Chart) (internalPriority : Bool), IsStatechart chart ->
      C8 chart -> C10 chart -> C13Paper chart -> C14 chart -> C15Paper chart -> C16 chart ->
      C17Paper internalPriority ->
      ∀ π', IsRun (umlExternalSTS chart internalPriority) π' -> UMLFair chart internalPriority π' ->
        ∃ π, IsRun (statemateExternalSTS chart) π ∧
          SameComponentFormulas chart.root InState UMLInState π π' := by
  intro chart p sc c8 c10 c13 c14 c15 c16 c17 π' hπ' hfair
  obtain ⟨π, hπ, hst⟩ := theorem6External chart p sc c8 c10 c13 c14 c15 c16 c17 π' hπ' hfair
  exact ⟨π, ⟨hπ.1, fun n => ⟨statemateMove_of_singleEventMove (hπ.2 n).1, (hπ.2 n).2⟩⟩,
    fun _ φ hX hφ => sat_iff_of_stutteringEquivalent φ (inState_iff_of_component hX hφ) hst⟩

-- Theorem 8 per run for a chart whose Statemate runs have seStatemate
-- runs as in theorem4Runs_statement.
theorem theorem8Runs_of_singleEvent {chart : Chart} {p : Bool} (sc : IsStatechart chart)
    (c8 : C8 chart) (c10 : C10 chart) (c13 : C13Paper chart) (c14 : C14 chart)
    (c15 : C15Paper chart) (c16 : C16 chart) (c17 : C17Paper p)
    (h4 : ∀ π, IsRun (statemateExternalSTS chart) π ->
      ∃ π', IsRun (singleEventExternalSTS chart) π' ∧
        ∀ X, SequentialComponent chart.root X -> StutteringEquivalent (ComponentRelation X) π π') :
    (∀ π, IsRun (statemateExternalSTS chart) π ->
      ∃ π', IsRun (umlExternalSTS chart p) π' ∧ UMLFair chart p π' ∧
        SameComponentFormulas chart.root InState UMLInState π π') ∧
    (∀ π', IsRun (umlExternalSTS chart p) π' -> UMLFair chart p π' ->
      ∃ π, IsRun (statemateExternalSTS chart) π ∧
        SameComponentFormulas chart.root InState UMLInState π π') := by
  refine ⟨fun π hπ => ?_, theorem8RunsUML chart p sc c8 c10 c13 c14 c15 c16 c17⟩
  obtain ⟨π1, hπ1, hse⟩ := h4 π hπ
  obtain ⟨π', hπ', hfair, hst⟩ := theorem5External chart p sc c8 c10 c13 c14 c15 c16 π1 hπ1
  exact ⟨π', hπ', hfair, fun X φ hX hφ =>
    (lemma2 InState InState X φ hφ π π1 (hse X hX)).trans
      (sat_iff_of_stutteringEquivalent φ (inState_iff_of_component hX hφ) hst)⟩

-- Theorem 8 per run from Theorem 4 per run.
theorem theorem8Runs_of_theorem4Runs (h4 : theorem4Runs_statement) : theorem8Runs_statement := by
  intro chart p sc c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 c16 c17
  exact theorem8Runs_of_singleEvent sc c8 c10 c13 c14 c15 c16 c17
    (h4 chart sc ⟨c2, c3, c4, c5, c6_of_c6Strict chart c6, c7, c8, c9, c10, c11, c12⟩ c6)

-- Theorem 8 for external input and fair UML runs from Theorem 4 per run.
theorem theorem8Fair_of_theorem4Runs (h4 : theorem4Runs_statement) : theorem8Fair_statement :=
  theorem8Fair_of_runs (theorem8Runs_of_theorem4Runs h4)

-- Theorem 8 per run: theorem8Runs_statement with C1.
theorem theorem8Runs_of_c1 :
    ∀ (chart : Chart) (internalPriority : Bool), IsStatechart chart -> C1 chart ->
      C2 chart -> C3 chart -> C4 chart -> C5 chart -> C6Strict chart -> C7 chart -> C8 chart ->
      C9 chart -> C10 chart -> C11 chart -> C12Paper chart -> C13Paper chart -> C14 chart ->
      C15Paper chart -> C16 chart -> C17Paper internalPriority ->
      (∀ π, IsRun (statemateExternalSTS chart) π ->
        ∃ π', IsRun (umlExternalSTS chart internalPriority) π' ∧
          UMLFair chart internalPriority π' ∧
          SameComponentFormulas chart.root InState UMLInState π π') ∧
      (∀ π', IsRun (umlExternalSTS chart internalPriority) π' ->
        UMLFair chart internalPriority π' ->
        ∃ π, IsRun (statemateExternalSTS chart) π ∧
          SameComponentFormulas chart.root InState UMLInState π π') := by
  intro chart p sc c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 c16 c17
  exact theorem8Runs_of_singleEvent sc c8 c10 c13 c14 c15 c16 c17
    (theorem4Runs_of_c1 chart sc c1
      ⟨c2, c3, c4, c5, c6_of_c6Strict chart c6, c7, c8, c9, c10, c11, c12⟩ c6)

-- Theorem 8 for external input and fair UML runs: theorem8Fair_statement
-- with C1.
theorem theorem8Fair_of_c1 :
    ∀ (chart : Chart) (internalPriority : Bool) (X : List String) (φ : Formula),
      IsStatechart chart -> C1 chart ->
      C2 chart -> C3 chart -> C4 chart -> C5 chart -> C6Strict chart -> C7 chart -> C8 chart ->
      C9 chart -> C10 chart -> C11 chart -> C12Paper chart -> C13Paper chart -> C14 chart ->
      C15Paper chart -> C16 chart -> C17Paper internalPriority ->
      SequentialComponent chart.root X -> (∀ s ∈ φ.atoms, s ∈ X) ->
      (Models (statemateExternalSTS chart) InState φ ↔
        FairModels (umlExternalSTS chart internalPriority) chart internalPriority φ) := by
  intro chart p X φ sc c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 c16 c17 hX hφ
  obtain ⟨h8a, h8b⟩ := theorem8Runs_of_c1 chart p sc c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13
    c14 c15 c16 c17
  constructor
  · intro hsm π' hπ' hfair
    obtain ⟨π, hπ, hsame⟩ := h8b π' hπ' hfair
    exact (hsame X φ hX hφ).mp (hsm π hπ)
  · intro huml π hπ
    obtain ⟨π', hπ', hfair, hsame⟩ := h8a π hπ
    exact (hsame X φ hX hφ).mpr (huml π' hπ' hfair)

-- Corollary 3 (Sect. 5.5) for external input and fair UML runs, from
-- Theorems 7 and 8 per run. Its hypotheses include C1.
theorem corollary3Fair : corollary3Fair_statement := by
  intro chart p φ sc c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 c16 c17 hφ
  obtain ⟨h7a, h7b⟩ := theorem7Runs chart sc c1 c2 c3 c4 c5 c6
  obtain ⟨h8a, h8b⟩ := theorem8Runs_of_c1 chart p sc c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13
    c14 c15 c16 c17
  refine ⟨⟨fun hfp π' hπ' => ?_, fun hsm π hπ => ?_⟩,
    ⟨fun hsm π' hπ' hfair => ?_, fun huml π hπ => ?_⟩⟩
  · obtain ⟨π, hπ, hsame⟩ := h7b π' hπ'
    exact (sat_iff_of_separable hsame hφ).mp (hfp π hπ)
  · obtain ⟨π', hπ', hsame⟩ := h7a π hπ
    exact (sat_iff_of_separable hsame hφ).mpr (hsm π' hπ')
  · obtain ⟨π, hπ, hsame⟩ := h8b π' hπ' hfair
    exact (sat_iff_of_separable hsame hφ).mp (hsm π hπ)
  · obtain ⟨π', hπ', hfair, hsame⟩ := h8a π hπ
    exact (sat_iff_of_separable hsame hφ).mpr (huml π' hπ' hfair)

end SC
