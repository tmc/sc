import SC.Theorem2

namespace SC

-- Theorems 5 and 6 (Eshuis 2009, Sect. 5.4), Theorem 6 for fair UML runs
-- and with C10. Corollary 4 (Sect. 5.5) follows from them. Both hold for
-- external input too. Corollary 3 and Theorem 8 for fair UML runs follow
-- from Theorem 8 per run, which Theorem8.lean proves for charts without
-- completion transitions and derives from Theorem 4 per run.
--
-- In a legal configuration C10 and C16 keep a completion transition and
-- an internal transition from being relevant together, and C13 keeps an
-- enabled transition from having priority over another with the same
-- trigger, so seStatemate and UML take the same steps. They differ in
-- the events they pass on: seStatemate drops an event that a completion
-- step receives or generates, and UML queues it. By C8 such an event
-- triggers no transition until UML processes it, and UML then takes an
-- empty step.

-- Corollaries 3 and 4.

-- Corollary 4 (Sect. 5.5) from Theorems 5 and 6 and Lemma 2, over fair
-- UML runs.
theorem corollary4Fair_of_theorems (h5 : theorem5Fair_statement) (h6 : theorem6Fair_statement) :
    corollary4Fair_statement := by
  intro chart p φ sc c8 c10 c13 c14 c15 c16 c17 hφ
  constructor
  · intro hse π' hπ' hfair
    obtain ⟨π, hπ, hst⟩ := h6 chart p sc c8 c10 c13 c14 c15 c16 c17 π' hπ' hfair
    exact (lemma2 InState UMLInState chart.root.allLabels φ hφ π π' hst).mp (hse π hπ)
  · intro huml π hπ
    obtain ⟨π', hπ', hfair, hst⟩ := h5 chart p sc c8 c10 c13 c14 c15 c16 π hπ
    exact (lemma2 InState UMLInState chart.root.allLabels φ hφ π π' hst).mpr
      (huml π' hπ' hfair)

-- A separated formula holds of two paths alike when each formula over a
-- sequential component does.
theorem sat_iff_of_separated {α β : Type} {root : State} {holds : α -> String -> Prop}
    {holds' : β -> String -> Prop} {π : Nat -> α} {π' : Nat -> β}
    (h : SameComponentFormulas root holds holds' π π') {ψ : Formula} (hψ : Separated root ψ) :
    Sat holds π 0 ψ ↔ Sat holds' π' 0 ψ := by
  induction hψ with
  | component φ X hX hφ => exact h X φ hX hφ
  | and φ ψ _ _ ihφ ihψ => exact and_congr ihφ ihψ
  | not φ _ ih => exact not_congr ih

theorem sat_iff_of_separable {α β : Type} {root : State} {holds : α -> String -> Prop}
    {holds' : β -> String -> Prop} {π : Nat -> α} {π' : Nat -> β}
    (h : SameComponentFormulas root holds holds' π π') {φ : Formula} (hφ : Separable root φ) :
    Sat holds π 0 φ ↔ Sat holds' π' 0 φ := by
  obtain ⟨ψ, hψ, heq⟩ := hφ
  rw [heq α holds π 0, heq β holds' π' 0]
  exact sat_iff_of_separated h hψ

-- Corollary 3 (Sect. 5.5) from Theorems 7 and 8 per run.
theorem corollary3Fair_of_runs (h7 : theorem7Runs_statement) (h8 : theorem8Runs_statement) :
    corollary3Fair_statement := by
  intro chart p φ sc c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 c16 c17 hφ
  obtain ⟨h7a, h7b⟩ := h7 chart sc c1 c2 c3 c4 c5 c6
  obtain ⟨h8a, h8b⟩ := h8 chart p sc c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 c16 c17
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

-- Theorem 8 for external input and fair UML runs, from Theorem 8 per run.
theorem theorem8Fair_of_runs (h8 : theorem8Runs_statement) : theorem8Fair_statement := by
  intro chart p X φ sc c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 c16 c17 hX hφ
  obtain ⟨h8a, h8b⟩ := h8 chart p sc c2 c3 c4 c5 c6 c7 c8 c9 c10 c11 c12 c13 c14 c15 c16 c17
  constructor
  · intro hsm π' hπ' hfair
    obtain ⟨π, hπ, hsame⟩ := h8b π' hπ' hfair
    exact (hsame X φ hX hφ).mp (hsm π hπ)
  · intro huml π hπ
    obtain ⟨π', hπ', hfair, hsame⟩ := h8a π hπ
    exact (hsame X φ hX hφ).mpr (huml π' hπ' hfair)

-- Paths from segments.

theorem stutteringEquivalent_symm {α β : Type} {R : α -> β -> Prop} {π : Nat -> α}
    {π' : Nat -> β} (h : StutteringEquivalent (fun b a => R a b) π' π) :
    StutteringEquivalent R π π' := by
  obtain ⟨i, k, hi, hk, hR⟩ := h
  exact ⟨k, i, hk, hi, fun j l m hl hm => hR j m l hm hl⟩

-- If from each u with Sim j u some n ≥ 1 moves lead to a valuation with
-- Sim (j + 1), passing through valuations related to block j of π, then
-- π has a stuttering equivalent path through such segments. G j holds of
-- the last move of segment j.
theorem exists_stutteringPath {α β : Type} {next : β -> β -> Prop} {R : α -> β -> Prop}
    {Sim : Nat -> β -> Prop} {G : Nat -> β -> β -> Prop} {π : Nat -> α} {b : Nat -> Nat}
    (hb : StrictlyIncreasing b)
    (hseg : ∀ j u, Sim j u -> ∃ n : Nat, ∃ seg : Nat -> β, 0 < n ∧ seg 0 = u ∧
      (∀ o < n, next (seg o) (seg (o + 1))) ∧ (∀ o < n, ∀ l, InBlock b j l -> R (π l) (seg o)) ∧
      Sim (j + 1) (seg n) ∧ G j (seg (n - 1)) (seg n))
    {u : β} (hu : Sim 0 u) :
    ∃ π' : Nat -> β, π' 0 = u ∧ (∀ m, next (π' m) (π' (m + 1))) ∧
      StutteringEquivalent R π π' ∧ ∀ j, ∃ m, j ≤ m ∧ G j (π' m) (π' (m + 1)) := by
  have hex : ∀ jv : Nat × β, ∃ x : Nat × (Nat -> β), Sim jv.1 jv.2 -> 0 < x.1 ∧
      x.2 0 = jv.2 ∧ (∀ o < x.1, next (x.2 o) (x.2 (o + 1))) ∧
      (∀ o < x.1, ∀ l, InBlock b jv.1 l -> R (π l) (x.2 o)) ∧
      Sim (jv.1 + 1) (x.2 x.1) ∧ G jv.1 (x.2 (x.1 - 1)) (x.2 x.1) := by
    intro jv
    by_cases hv : Sim jv.1 jv.2
    · obtain ⟨n, seg, hs⟩ := hseg jv.1 jv.2 hv
      exact ⟨(n, seg), fun _ => hs⟩
    · exact ⟨(1, fun _ => jv.2), fun h => absurd h hv⟩
  obtain ⟨F, hF⟩ := Classical.axiomOfChoice hex
  -- Segment j starts at img j.
  obtain ⟨img, himg0, himgS⟩ : ∃ img : Nat -> β, img 0 = u ∧
      ∀ j, img (j + 1) = (F (j, img j)).2 (F (j, img j)).1 :=
    ⟨fun j => Nat.rec (motive := fun _ => β) u (fun j v => (F (j, v)).2 (F (j, v)).1) j, rfl,
      fun _ => rfl⟩
  have hsim : ∀ j, Sim j (img j) := by
    intro j
    induction j with
    | zero => rw [himg0]; exact hu
    | succ j ih => rw [himgS]; exact (hF (j, img j) ih).2.2.2.2.1
  have hS : ∀ j, 0 < (F (j, img j)).1 ∧ (F (j, img j)).2 0 = img j ∧
      (∀ o < (F (j, img j)).1, next ((F (j, img j)).2 o) ((F (j, img j)).2 (o + 1))) ∧
      (∀ o < (F (j, img j)).1, ∀ l, InBlock b j l -> R (π l) ((F (j, img j)).2 o)) ∧
      G j ((F (j, img j)).2 ((F (j, img j)).1 - 1)) ((F (j, img j)).2 (F (j, img j)).1) :=
    fun j => let hs := hF (j, img j) (hsim j); ⟨hs.1, hs.2.1, hs.2.2.1, hs.2.2.2.1, hs.2.2.2.2.2⟩
  have hlen : ∀ j, 0 < (F (j, img j)).1 := fun j => (hS j).1
  -- The end of segment j is the start of segment j + 1.
  have hend : ∀ j, (F (j, img j)).2 (F (j, img j)).1 = (F (j + 1, img (j + 1))).2 0 := fun j => by
    rw [(hS (j + 1)).2.1, himgS]
  refine ⟨concatSegments (fun j => (F (j, img j)).1) (fun j => (F (j, img j)).2), ?_,
    concatSegments_next hlen (fun r o ho => (hS r).2.2.1 o (Nat.lt_of_succ_lt ho)) (fun r => ?_), ?_,
    fun j => ?_⟩
  · rw [show (0 : Nat) = segmentStart (fun j => (F (j, img j)).1) 0 + 0 from rfl,
      concatSegments_start hlen _ (hlen 0), (hS 0).2.1, himg0]
  · have := (hS r).2.2.1 ((F (r, img r)).1 - 1) (by have := hlen r; omega)
    rwa [Nat.sub_add_cancel (hlen r), hend] at this
  · refine ⟨b, segmentStart fun j => (F (j, img j)).1, hb,
      ⟨rfl, fun j => by simp only [segmentStart]; have := hlen j; omega⟩,
      fun j l m hl hm => ?_⟩
    obtain ⟨o, rfl⟩ : ∃ o, m = segmentStart (fun j => (F (j, img j)).1) j + o :=
      ⟨m - segmentStart (fun j => (F (j, img j)).1) j, by have := hm.1; omega⟩
    have ho : o < (F (j, img j)).1 := by
      have := hm.2
      simp only [segmentStart] at this
      omega
    rw [concatSegments_start hlen _ ho]
    exact (hS j).2.2.2.1 o ho l hl
  · have hj := hlen j
    refine ⟨segmentStart (fun j => (F (j, img j)).1) j + ((F (j, img j)).1 - 1),
      Nat.le_trans (le_segmentStart hlen j) (Nat.le_add_right _ _), ?_⟩
    rw [concatSegments_start hlen _ (show (F (j, img j)).1 - 1 < (F (j, img j)).1 by omega),
      show segmentStart (fun j => (F (j, img j)).1) j + ((F (j, img j)).1 - 1) + 1 =
        segmentStart (fun j => (F (j, img j)).1) (j + 1) + 0 by simp only [segmentStart]; omega,
      concatSegments_start hlen _ (hlen (j + 1)), ← hend]
    exact (hS j).2.2.2.2

-- Configurations.

theorem normalizeLabels_idem (l : List String) :
    normalizeLabels (normalizeLabels l) = normalizeLabels l :=
  normalizeLabels_congr fun _ => mem_normalizeLabels

theorem normalized_initialConfiguration (root : State) :
    normalizeLabels root.initialConfiguration = root.initialConfiguration := by
  unfold State.initialConfiguration State.defaultCompletion
  split
  · rfl
  · exact normalizeLabels_idem _

-- The empty step leaves a normalized configuration unchanged.
theorem nextConfig_nil {root : State} {config : List String}
    (h : normalizeLabels config = config) : nextConfig root config [] = config := by
  refine Eq.trans (normalizeLabels_congr fun s => ?_) h
  simp

-- Steps in legal configurations.

-- The hypotheses of theorem5Fair_statement.
structure Theorem5Hypotheses (chart : Chart) : Prop where
  sc : IsStatechart chart
  c8 : C8 chart
  c10 : C10 chart
  c13 : C13Paper chart
  c14 : C14 chart
  c15 : C15Paper chart
  c16 : C16 chart

section Steps

variable {chart : Chart} {config : List String}

theorem Theorem5Hypotheses.hasLabel (h : Theorem5Hypotheses chart) {t : Transition}
    (ht : t ∈ chart.transitions) : ∀ x ∈ t.sources ++ t.targets, HasLabel chart.root x := by
  intro x hx
  rcases List.mem_append.mp hx with hx | hx
  · exact hasLabel_of_mem_allLabels ((h.sc.sources t ht).2 x hx)
  · exact hasLabel_of_mem_allLabels ((h.sc.targets t ht).2 x hx)

theorem Theorem5Hypotheses.ne_nil (h : Theorem5Hypotheses chart) {t : Transition}
    (ht : t ∈ chart.transitions) : t.sources ++ t.targets ≠ [] := by
  intro hnil
  exact (h.sc.sources t ht).1 (List.append_eq_nil_iff.mp hnil).1

-- The sources of transitions relevant in a legal configuration are
-- consistent.
theorem Theorem5Hypotheses.consistentSources (h : Theorem5Hypotheses chart)
    (legal : LegalConfiguration chart.root config) {a b : Transition} (ra : Relevant config a)
    (rb : Relevant config b) : ConsistentSet chart.root (a.sources ++ b.sources) := by
  intro x hx y hy
  have hmem : ∀ z ∈ a.sources ++ b.sources, z ∈ config := by
    intro z hz
    rcases List.mem_append.mp hz with hz | hz
    · exact ra z hz
    · exact rb z hz
  exact consistent_of_legal h.sc.unique h.sc.leaves legal (hmem x hx) (hmem y hy)

-- A completion transition and an internal transition are not both
-- relevant in a legal configuration: by C10 their scopes are not
-- ancestrally related, so they are consistent, which C16 forbids.
theorem Theorem5Hypotheses.not_relevant_both (h : Theorem5Hypotheses chart)
    (legal : LegalConfiguration chart.root config) {tc ti : Transition}
    (htc : tc ∈ chart.transitions) (hti : ti ∈ chart.transitions) (comp : tc.isCompletion)
    (int : IsInternal chart ti) (rc : Relevant config tc) (ri : Relevant config ti) : False := by
  have hne : tc ≠ ti := by
    rintro rfl
    obtain ⟨e, he, -⟩ := int
    rw [Option.mem_def, show tc.event = none from comp] at he
    cases he
  obtain ⟨sa, hsa⟩ := transitionScope_isSome (h.ne_nil htc) (h.hasLabel htc)
  obtain ⟨sb, hsb⟩ := transitionScope_isSome (h.ne_nil hti) (h.hasLabel hti)
  have hnrel : ¬ AncestrallyRelated chart.root sa sb := fun hrel =>
    h.c10 tc htc ti hti comp int ⟨hne, h.consistentSources legal rc ri, sa, hsa, sb, hsb, hrel⟩
  obtain ⟨x, hx⟩ := List.exists_mem_of_ne_nil _ (h.sc.sources tc htc).1
  obtain ⟨y, hy⟩ := List.exists_mem_of_ne_nil _ (h.sc.sources ti hti).1
  exact h.c16 tc htc ti hti comp int (transitionsConsistent_of_scopes h.sc.unique hsa hsb hx hy
    (h.hasLabel htc x (List.mem_append_left _ hx)) (h.hasLabel hti y (List.mem_append_left _ hy))
    (consistent_of_legal h.sc.unique h.sc.leaves legal (rc x hx) (ri y hy)) hnrel)

-- No transition relevant in a legal configuration has priority over
-- another with the same trigger, under any semantics. Their sources are
-- consistent, so if their scopes were ancestrally related they would
-- conflict, and by C13 they would have the same sources and scope.
theorem Theorem5Hypotheses.not_higherPriority (h : Theorem5Hypotheses chart)
    (legal : LegalConfiguration chart.root config) {t t' : Transition}
    (ht : t ∈ chart.transitions) (ht' : t' ∈ chart.transitions) (rt : Relevant config t)
    (rt' : Relevant config t') (hev : t'.event = t.event) (hne : t' ≠ t)
    (variant : SemanticsVariant) : ¬ higherPriority chart.root variant t' t := by
  have hc13 : ∀ s' s, transitionScope chart.root t' = some s' ->
      transitionScope chart.root t = some s -> AncestrallyRelated chart.root s' s ->
      t'.sources.Perm t.sources ∧ s' = s := by
    intro s' s hs' hs hrel
    obtain ⟨hperm, hscope⟩ := h.c13 t' ht' t ht hev
      ⟨hne, h.consistentSources legal rt' rt, s', hs', s, hs, hrel⟩
    rw [hs', hs] at hscope
    exact ⟨hperm, Option.some.inj hscope⟩
  have byScope : ¬ higherPriorityByScope chart.root t' t := by
    rintro ⟨s', hs', s, hs, hanc⟩
    obtain ⟨-, rfl⟩ := hc13 s' s hs' hs (Or.inr (Or.inl hanc))
    exact not_ancestor_self chart.root s' hanc
  cases variant with
  | fixpoint => exact byScope
  | statemate => exact byScope
  | singleEventStatemate => exact byScope
  | uml =>
      rintro ⟨hnest, inner, hinner, hnot⟩
      obtain ⟨outer, houter, hwithin⟩ := hnest inner hinner
      obtain ⟨hinner, hmin⟩ := mem_minimalSources.mp hinner
      have houter := (mem_minimalSources.mp houter).1
      obtain ⟨s', hs'⟩ := transitionScope_isSome (h.ne_nil ht') (h.hasLabel ht')
      obtain ⟨s, hs⟩ := transitionScope_isSome (h.ne_nil ht) (h.hasLabel ht)
      have hw : Within chart.root inner s := within_transitive chart.root h.sc.unique hwithin
        (within_of_transitionScope hs (List.mem_append_left _ houter))
      have hw' : Within chart.root inner s' :=
        within_of_transitionScope hs' (List.mem_append_left _ hinner)
      obtain ⟨hperm, -⟩ := hc13 s' s hs' hs (ancestrallyRelated_of_within h.sc.unique hw' hw)
      exact hnot (mem_minimalSources.mpr
        ⟨hperm.mem_iff.mp hinner, fun b hb => hmin b (hperm.mem_iff.mpr hb)⟩)

-- When all enabled transitions have the same trigger, a step under one
-- semantics is a step under any other.
theorem Theorem5Hypotheses.isStep_of_uniform (h : Theorem5Hypotheses chart)
    (legal : LegalConfiguration chart.root config) {input : List String}
    (huni : ∀ t ∈ chart.transitions, ∀ t' ∈ chart.transitions, Enabled chart config input t ->
      Enabled chart config input t' -> t'.event = t.event)
    {variant variant' : SemanticsVariant} {step : List Transition}
    (hstep : IsStep chart variant config input step) : IsStep chart variant' config input step := by
  obtain ⟨hen, hcons, hmax, -⟩ := hstep
  refine ⟨hen, hcons, hmax, fun t ht t' ht' hen' hnot => ?_⟩
  exact h.not_higherPriority legal (hen t ht).1 ht' (hen t ht).2.1 hen'.2.1
    (huni t (hen t ht).1 t' ht' (hen t ht) hen') (fun heq => hnot (heq ▸ ht)) variant'

-- Steps on no events.
theorem Theorem5Hypotheses.isStep_nil (h : Theorem5Hypotheses chart)
    (legal : LegalConfiguration chart.root config) {variant variant' : SemanticsVariant}
    {step : List Transition} (hstep : IsStep chart variant config [] step) :
    IsStep chart variant' config [] step :=
  h.isStep_of_uniform legal (fun t _ t' _ hen hen' => by
    rw [show t.event = none from enabled_nil_isCompletion hen,
      show t'.event = none from enabled_nil_isCompletion hen']) hstep

-- In a configuration that is stable under UML, only transitions
-- triggered by the event are enabled.
theorem enabled_event_of_stable (hs : UMLStable chart config) {t : Transition}
    (ht : t ∈ chart.transitions) {x : String} (hen : Enabled chart config [x] t) :
    t.event = some x := by
  cases he : t.event with
  | none => exact absurd ⟨ht, hen.2.1, fun e he' => by rw [he] at he'; cases he'⟩ (hs t ht)
  | some e => exact congrArg some (List.mem_singleton.mp (hen.2.2 e he))

-- Steps on one event from a stable configuration.
theorem Theorem5Hypotheses.isStep_of_stable (h : Theorem5Hypotheses chart)
    (legal : LegalConfiguration chart.root config) (hs : UMLStable chart config) {x : String}
    {variant variant' : SemanticsVariant} {step : List Transition}
    (hstep : IsStep chart variant config [x] step) : IsStep chart variant' config [x] step :=
  h.isStep_of_uniform legal (fun t ht t' ht' hen hen' => by
    rw [enabled_event_of_stable hs ht hen, enabled_event_of_stable hs ht' hen']) hstep

theorem exists_enabled_of_unstable (hn : ¬ UMLStable chart config) :
    ∃ tc ∈ chart.transitions, Enabled chart config [] tc := by
  apply Classical.byContradiction
  intro hno
  exact hn fun t ht hen => hno ⟨t, ht, hen⟩

-- In a legal configuration that is not stable, an internal event enables
-- only completion transitions.
theorem Theorem5Hypotheses.enabled_iff_of_unstable (h : Theorem5Hypotheses chart)
    (legal : LegalConfiguration chart.root config) (hn : ¬ UMLStable chart config) {x : String}
    (hx : x ∈ internalEvents chart) {t : Transition} (ht : t ∈ chart.transitions) :
    Enabled chart config [x] t ↔ Enabled chart config [] t := by
  obtain ⟨tc, htc, hen⟩ := exists_enabled_of_unstable hn
  constructor
  · intro hent
    cases he : t.event with
    | none => exact ⟨ht, hent.2.1, fun e he' => by rw [he] at he'; cases he'⟩
    | some e =>
        have hex : e = x := List.mem_singleton.mp (hent.2.2 e he)
        subst hex
        exact (h.not_relevant_both legal htc ht (enabled_nil_isCompletion hen) ⟨e, he, hx⟩
          hen.2.1 hent.2.1).elim
  · intro hent
    refine ⟨ht, hent.2.1, fun e he => ?_⟩
    rw [show t.event = none from enabled_nil_isCompletion hent] at he
    cases he

theorem isStep_of_enabled_iff {input input' : List String}
    (hen : ∀ t ∈ chart.transitions, Enabled chart config input t ↔ Enabled chart config input' t)
    {variant : SemanticsVariant} {step : List Transition}
    (h : IsStep chart variant config input step) : IsStep chart variant config input' step :=
  ⟨fun t ht => (hen t (h.1 t ht).1).mp (h.1 t ht), h.2.1,
    fun t ht he hn => h.2.2.1 t ht ((hen t ht).mpr he) hn,
    fun t ht t' ht' he hn => h.2.2.2 t ht t' ht' ((hen t' ht').mpr he) hn⟩

-- When no transition is enabled, the empty step is the only step.
theorem isStep_nil_of_not_enabled {input : List String}
    (hno : ∀ t ∈ chart.transitions, ¬ Enabled chart config input t)
    {variant : SemanticsVariant} : IsStep chart variant config input [] :=
  ⟨fun _ ht => absurd ht List.not_mem_nil, fun _ ht => absurd ht List.not_mem_nil,
    fun t ht hen _ => absurd hen (hno t ht), fun _ ht => absurd ht List.not_mem_nil⟩

theorem eq_nil_of_not_enabled {input : List String}
    (hno : ∀ t ∈ chart.transitions, ¬ Enabled chart config input t)
    {variant : SemanticsVariant} {step : List Transition}
    (h : IsStep chart variant config input step) : step = [] :=
  List.eq_nil_iff_forall_not_mem.mpr fun t ht => hno t (h.1 t ht).1 (h.1 t ht)

-- A step whose transitions have the same trigger generates at most one
-- event (C14, C15).
theorem Theorem5Hypotheses.generatedEvents_eq (h : Theorem5Hypotheses chart)
    {step : List Transition} (hmem : ∀ t ∈ step, t ∈ chart.transitions)
    (hcons : ConsistentStep chart.root step) (hev : ∀ t ∈ step, ∀ t' ∈ step, t.event = t'.event) :
    generatedEvents step = [] ∨ ∃ c, generatedEvents step = [c] := by
  cases step with
  | nil => exact Or.inl rfl
  | cons t0 rest =>
      have h0 : t0 ∈ t0 :: rest := List.mem_cons_self
      have hgen : ∀ t ∈ t0 :: rest, normalizeLabels t.generated = normalizeLabels t0.generated :=
        fun t ht => h.c15 t (hmem t ht) t0 (hmem t0 h0) (hev t ht t0 h0) (hcons t ht t0 h0)
      have hlen := h.c14 t0 (hmem t0 h0)
      match hg : normalizeLabels t0.generated, hlen with
      | [], _ =>
          refine Or.inl (List.eq_nil_iff_forall_not_mem.mpr fun e he => ?_)
          obtain ⟨t, ht, het⟩ := mem_generatedEvents.mp he
          have : e ∈ normalizeLabels t0.generated := by
            rw [← hgen t ht]
            exact mem_normalizeLabels.mpr het
          rw [hg] at this
          exact List.not_mem_nil this
      | [c], _ =>
          refine Or.inr ⟨c, Eq.trans (normalizeLabels_congr (l' := [c]) fun e => ?_) rfl⟩
          rw [List.mem_flatMap, List.mem_singleton]
          constructor
          · rintro ⟨t, ht, het⟩
            have : e ∈ normalizeLabels t0.generated := by
              rw [← hgen t ht]
              exact mem_normalizeLabels.mpr het
            rw [hg] at this
            exact List.mem_singleton.mp this
          · rintro rfl
            have : e ∈ normalizeLabels t0.generated := by rw [hg]; exact List.mem_singleton_self e
            exact ⟨t0, h0, mem_normalizeLabels.mp this⟩
      | _ :: _ :: _, hl => simp at hl

-- A step that generates at most one event can enqueue it in one order.
theorem order_eq {order generated : List String}
    (hshape : generated = [] ∨ ∃ c, generated = [c]) (hord : order.Perm generated) :
    order = generated := by
  rcases hshape with rfl | ⟨c, rfl⟩
  · exact List.perm_nil.mp hord
  · exact List.perm_singleton.mp hord

-- Dead events.

-- An event is dead in a configuration when it is internal and no
-- transition it triggers is relevant.
def Dead (chart : Chart) (config : List String) (d : String) : Prop :=
  d ∈ internalEvents chart ∧ ∀ t ∈ chart.transitions, t.event = some d -> ¬ Relevant config t

-- An internal transition relevant after a step of completion transitions
-- was relevant before it, since by C8 no completion transition enters
-- its sources.
theorem Theorem5Hypotheses.relevant_of_completionStep (h : Theorem5Hypotheses chart)
    {step : List Transition} (hcomp : ∀ tc ∈ step, tc ∈ chart.transitions ∧ tc.isCompletion)
    {t : Transition} (ht : t ∈ chart.transitions) (int : IsInternal chart t)
    (hrel : Relevant (nextConfig chart.root config step) t) : Relevant config t := by
  intro s hs
  rcases mem_nextConfig.mp (hrel s hs) with ⟨hin, -⟩ | ⟨tc, htc, hent⟩
  · exact hin
  · exact (h.c8 tc (hcomp tc htc).1 t ht (hcomp tc htc).2 int ⟨s, hs, hent⟩).elim

-- Dead events stay dead through a completion step.
theorem Theorem5Hypotheses.dead_completionStep (h : Theorem5Hypotheses chart)
    {step : List Transition} (hcomp : ∀ tc ∈ step, tc ∈ chart.transitions ∧ tc.isCompletion)
    {d : String} (hd : Dead chart config d) : Dead chart (nextConfig chart.root config step) d :=
  ⟨hd.1, fun t ht hev hrel => hd.2 t ht hev
    (h.relevant_of_completionStep hcomp ht ⟨d, hev, hd.1⟩ hrel)⟩

-- An internal event is dead in a legal configuration that is not stable.
theorem Theorem5Hypotheses.dead_of_unstable (h : Theorem5Hypotheses chart)
    (legal : LegalConfiguration chart.root config) (hn : ¬ UMLStable chart config) {x : String}
    (hx : x ∈ internalEvents chart) : Dead chart config x := by
  obtain ⟨tc, htc, hen⟩ := exists_enabled_of_unstable hn
  exact ⟨hx, fun t ht hev hrel => h.not_relevant_both legal htc ht
    (enabled_nil_isCompletion hen) ⟨x, hev, hx⟩ hen.2.1 hrel⟩

-- The events a completion step generates are dead after it.
theorem Theorem5Hypotheses.dead_generated (h : Theorem5Hypotheses chart)
    (legal : LegalConfiguration chart.root config) {step : List Transition}
    (hstep : IsStep chart SemanticsVariant.uml config [] step) {c : String}
    (hc : c ∈ generatedEvents step) : Dead chart (nextConfig chart.root config step) c := by
  have hcomp : ∀ tc ∈ step, tc ∈ chart.transitions ∧ tc.isCompletion := fun tc htc =>
    ⟨(hstep.1 tc htc).1, enabled_nil_isCompletion (hstep.1 tc htc)⟩
  obtain ⟨t0, ht0, hct0⟩ := mem_generatedEvents.mp hc
  have hint : c ∈ internalEvents chart :=
    List.mem_flatMap.mpr ⟨t0, (hstep.1 t0 ht0).1, hct0⟩
  exact ⟨hint, fun t ht hev hrel => h.not_relevant_both legal (hcomp t0 ht0).1 ht
    (hcomp t0 ht0).2 ⟨c, hev, hint⟩ (hstep.1 t0 ht0).2.1
    (h.relevant_of_completionStep hcomp ht ⟨c, hev, hint⟩ hrel)⟩

-- A dead event enables nothing in a stable configuration.
theorem not_enabled_of_dead (hs : UMLStable chart config) {d : String}
    (hd : Dead chart config d) : ∀ t ∈ chart.transitions, ¬ Enabled chart config [d] t :=
  fun t ht hen => hd.2 t ht (enabled_event_of_stable hs ht hen) hen.2.1

theorem enqueue_nil (p : Bool) (queue : List String) : enqueue p [] queue = queue := by
  cases p <;> simp [enqueue]

theorem normalized_nextConfig (root : State) (config : List String) (step : List Transition) :
    normalizeLabels (nextConfig root config step) = nextConfig root config step :=
  normalizeLabels_idem _

-- The transitions of a step on no event are completion transitions, and
-- those of a step on one event from a stable configuration are triggered
-- by it.
theorem events_nil {variant : SemanticsVariant} {step : List Transition}
    (h : IsStep chart variant config [] step) : ∀ t ∈ step, ∀ t' ∈ step, t.event = t'.event :=
  fun t ht t' ht' => by
    rw [show t.event = none from enabled_nil_isCompletion (h.1 t ht),
      show t'.event = none from enabled_nil_isCompletion (h.1 t' ht')]

theorem events_of_stable (hs : UMLStable chart config) {x : String} {variant : SemanticsVariant}
    {step : List Transition} (h : IsStep chart variant config [x] step) :
    ∀ t ∈ step, ∀ t' ∈ step, t.event = t'.event :=
  fun t ht t' ht' => by
    rw [enabled_event_of_stable hs (h.1 t ht).1 (h.1 t ht),
      enabled_event_of_stable hs (h.1 t' ht').1 (h.1 t' ht')]

-- A step whose transitions have the same trigger generates at most one
-- event, an internal one.
theorem Theorem5Hypotheses.generated_input (h : Theorem5Hypotheses chart)
    {variant : SemanticsVariant} {input : List String} {step : List Transition}
    (hstep : IsStep chart variant config input step)
    (huni : ∀ t ∈ step, ∀ t' ∈ step, t.event = t'.event) :
    generatedEvents step = [] ∨ ∃ c, generatedEvents step = [c] ∧ c ∈ internalEvents chart := by
  rcases h.generatedEvents_eq (fun t ht => (hstep.1 t ht).1) hstep.2.1 huni with hg | ⟨c, hg⟩
  · exact Or.inl hg
  · refine Or.inr ⟨c, hg, ?_⟩
    obtain ⟨t, ht, hct⟩ := mem_generatedEvents.mp (by rw [hg]; exact List.mem_singleton_self c)
    exact List.mem_flatMap.mpr ⟨t, (hstep.1 t ht).1, hct⟩

theorem generated_shape {generated : List String}
    (h : generated = [] ∨ ∃ c, generated = [c] ∧ c ∈ internalEvents chart) :
    generated = [] ∨ ∃ c, generated = [c] := by
  rcases h with h | ⟨c, h, -⟩
  · exact Or.inl h
  · exact Or.inr ⟨c, h⟩

theorem umlValuation_eq {u : UMLValuation} {config queue : List String} (hc : u.config = config)
    (hq : u.queue = queue) : u = ⟨config, queue⟩ := by
  subst hc hq
  rfl

-- A step or completion step is a move of the UML STS and of its
-- external-input restriction.
theorem umlMove_of_stepMove {p : Bool} {v w : UMLValuation} (h : UMLStepMove chart p v w) :
    UMLMove chart p v w := by
  cases h with
  | step config event queue step order hs hstep hord =>
      exact UMLMove.step config event queue step order hs hstep hord
  | completion config queue step order hn hstep hord =>
      exact UMLMove.completion config queue step order hn hstep hord

theorem umlExternalMove_of_stepMove {p : Bool} {v w : UMLValuation}
    (h : UMLStepMove chart p v w) : UMLExternalMove chart p v w := by
  cases h with
  | step config event queue step order hs hstep hord =>
      exact UMLExternalMove.step config event queue step order hs hstep hord
  | completion config queue step order hn hstep hord =>
      exact UMLExternalMove.completion config queue step order hn hstep hord

-- UML takes an empty step on a dead event at the head of its queue.
theorem flush_stepMove (hs : UMLStable chart config) (normal : normalizeLabels config = config)
    {d : String} (hd : Dead chart config d) (rest : List String) (p : Bool) :
    UMLStepMove chart p ⟨config, d :: rest⟩ ⟨config, rest⟩ := by
  have := UMLStepMove.step (internalPriority := p) config d rest [] []
    hs (isStep_nil_of_not_enabled (not_enabled_of_dead hs hd)) (List.Perm.refl _)
  rwa [nextConfig_nil normal, enqueue_nil] at this

end Steps

-- pairSeg u u' is the segment u, u'.
def pairSeg {β : Type} (u u' : β) : Nat -> β
  | 0 => u
  | _ + 1 => u'

-- Theorem 5.

-- Sim5 chart σ u relates a seStatemate valuation σ to a UML valuation u:
-- they have the same configuration, which is legal and normalized; σ
-- has at most one input event, which is internal unless the
-- configuration is stable; and u's queue holds σ's input between dead
-- events, with dead events after it only if it is dead itself.
structure Sim5 (chart : Chart) (σ : Valuation) (u : UMLValuation) : Prop where
  config : u.config = σ.config
  legal : LegalConfiguration chart.root σ.config
  normal : normalizeLabels σ.config = σ.config
  input : σ.input = [] ∨
    ∃ x, σ.input = [x] ∧ (x ∈ internalEvents chart ∨ UMLStable chart σ.config)
  queue : ∃ D1 D2, u.queue = D1 ++ σ.input ++ D2 ∧ (∀ d ∈ D1, Dead chart σ.config d) ∧
    (∀ d ∈ D2, Dead chart σ.config d) ∧ (D2 ≠ [] -> ∀ x ∈ σ.input, Dead chart σ.config x)

-- flushSeg config D rest u' o lists the valuations ⟨config, D.drop o ++
-- rest⟩ for o ≤ D.length, and then u'.
def flushSeg (config D rest : List String) (u' : UMLValuation) (o : Nat) : UMLValuation :=
  if o ≤ D.length then ⟨config, D.drop o ++ rest⟩ else u'

section Theorem5

variable {chart : Chart}

-- After a completion step from a legal configuration, with every queued
-- event dead.
theorem Theorem5Hypotheses.sim5_completion (h : Theorem5Hypotheses chart) (p : Bool)
    {config queue : List String} (legal : LegalConfiguration chart.root config)
    {step : List Transition} (hstep : IsStep chart SemanticsVariant.uml config [] step)
    (hdead : ∀ d ∈ queue, Dead chart config d) :
    Sim5 chart ⟨nextConfig chart.root config step, generatedEvents step⟩
      ⟨nextConfig chart.root config step, enqueue p (generatedEvents step) queue⟩ := by
  have hcomp : ∀ tc ∈ step, tc ∈ chart.transitions ∧ tc.isCompletion := fun tc htc =>
    ⟨(hstep.1 tc htc).1, enabled_nil_isCompletion (hstep.1 tc htc)⟩
  have hdead' : ∀ d ∈ queue, Dead chart (nextConfig chart.root config step) d :=
    fun d hd => h.dead_completionStep hcomp (hdead d hd)
  have hgen : ∀ c ∈ generatedEvents step, Dead chart (nextConfig chart.root config step) c :=
    fun c hc => h.dead_generated legal hstep hc
  refine ⟨rfl, legal_nextConfig_of_isStep h.sc legal hstep,
    normalized_nextConfig _ _ _, ?_, ?_⟩
  · rcases h.generated_input hstep (events_nil hstep) with hg | ⟨c, hg, hc⟩
    · exact Or.inl hg
    · exact Or.inr ⟨c, hg, Or.inl hc⟩
  · cases p with
    | true =>
        exact ⟨[], queue, by simp [enqueue], fun _ hd => absurd hd List.not_mem_nil, hdead',
          fun _ => hgen⟩
    | false =>
        exact ⟨queue, [], by simp [enqueue], hdead', fun _ hd => absurd hd List.not_mem_nil,
          fun hne => absurd rfl hne⟩

-- Each seStatemate move is matched by a segment of UML moves: an
-- →event transition by the same event, a step by flushing the dead
-- events ahead of the input and taking the same step, and a step that
-- drops its input by a completion step that queues it. The moves are
-- those of next, which holds of UML steps and, when σ is stable, of the
-- arrival of the event of σ'.
theorem Theorem5Hypotheses.segment5 (h : Theorem5Hypotheses chart) (p : Bool)
    {next : UMLValuation -> UMLValuation -> Prop}
    (hstepMove : ∀ v w, UMLStepMove chart p v w -> next v w)
    {σ σ' : Valuation} {u : UMLValuation} (hsim : Sim5 chart σ u)
    (hmove : SingleEventMove chart σ σ')
    (hevent : StatemateStable chart σ -> ∀ v e, σ'.input = [e] ->
      next v ⟨v.config, v.queue ++ [e]⟩) :
    ∃ n : Nat, ∃ seg : Nat -> UMLValuation, 0 < n ∧ seg 0 = u ∧
      (∀ o < n, next (seg o) (seg (o + 1))) ∧
      (∀ o < n, (seg o).config = σ.config) ∧ Sim5 chart σ' (seg n) ∧
      (¬ StatemateStable chart σ -> UMLStepMove chart p (seg (n - 1)) (seg n)) := by
  obtain ⟨hconf, legal, normal, hinput, D1, D2, hq, hD1, hD2, hD2x⟩ := hsim
  cases hmove with
  | event config e hs =>
      refine ⟨1, pairSeg u ⟨u.config, u.queue ++ [e]⟩, Nat.one_pos, rfl, fun o ho => ?_,
        fun o ho => ?_, ?_, fun hn => absurd hs hn⟩
      · obtain rfl : o = 0 := by omega
        exact hevent hs u e rfl
      · obtain rfl : o = 0 := by omega
        exact hconf
      · refine ⟨hconf, legal, normal, Or.inr ⟨e, rfl, Or.inr hs.2⟩, D1 ++ D2, [], ?_,
          fun d hd => ?_, fun _ hd => absurd hd List.not_mem_nil, fun hne => absurd rfl hne⟩
        · show u.queue ++ [e] = D1 ++ D2 ++ [e] ++ []
          rw [hq]
          simp
        · rcases List.mem_append.mp hd with hd | hd
          · exact hD1 d hd
          · exact hD2 d hd
  | step _ step hn hstep =>
      have hu : u = ⟨σ.config, u.queue⟩ := umlValuation_eq hconf rfl
      -- A completion step, when every queued event is dead.
      have completion : ¬ UMLStable chart σ.config ->
          IsStep chart SemanticsVariant.uml σ.config [] step ->
          (∀ d ∈ u.queue, Dead chart σ.config d) ->
          ∃ n : Nat, ∃ seg : Nat -> UMLValuation, 0 < n ∧ seg 0 = u ∧
            (∀ o < n, next (seg o) (seg (o + 1))) ∧
            (∀ o < n, (seg o).config = σ.config) ∧
            Sim5 chart (statemateNext chart σ step) (seg n) ∧
            (¬ StatemateStable chart σ -> UMLStepMove chart p (seg (n - 1)) (seg n)) := by
        intro hn' hstep' hdead
        refine ⟨1, pairSeg u ⟨nextConfig chart.root σ.config step,
            enqueue p (generatedEvents step) u.queue⟩, Nat.one_pos, rfl, fun o ho => ?_,
          fun o ho => ?_, h.sim5_completion p legal hstep' hdead, fun _ => ?_⟩
        · obtain rfl : o = 0 := by omega
          show next u _
          rw [hu]
          exact hstepMove _ _ (UMLStepMove.completion _ _ step _ hn' hstep' (List.Perm.refl _))
        · obtain rfl : o = 0 := by omega
          exact hconf
        · show UMLStepMove chart p u _
          rw [hu]
          exact UMLStepMove.completion _ _ step _ hn' hstep' (List.Perm.refl _)
      rcases hinput with hI | ⟨x, hI, hx⟩
      · -- No input: a completion step.
        have hstep0 : IsStep chart SemanticsVariant.statemate σ.config [] step := by
          rw [← hI]
          exact hstep
        refine completion (fun hs => hn ⟨hI, hs⟩) (h.isStep_nil legal hstep0) fun d hd => ?_
        rw [hq, hI, List.append_nil] at hd
        rcases List.mem_append.mp hd with hd | hd
        · exact hD1 d hd
        · exact hD2 d hd
      by_cases hs : UMLStable chart σ.config
      · -- A stable configuration: flush D1, then take the step on x.
        have hstepx : IsStep chart SemanticsVariant.statemate σ.config [x] step := by
          rw [← hI]
          exact hstep
        have hstepU : IsStep chart SemanticsVariant.uml σ.config [x] step :=
          h.isStep_of_stable legal hs hstepx
        let u' : UMLValuation :=
          ⟨nextConfig chart.root σ.config step, enqueue p (generatedEvents step) D2⟩
        have hflush : ∀ o, o ≤ D1.length ->
            flushSeg σ.config D1 (x :: D2) u' o = ⟨σ.config, D1.drop o ++ x :: D2⟩ :=
          fun _ ho => ite_eq_left ho
        have hlast : flushSeg σ.config D1 (x :: D2) u' D1.length = ⟨σ.config, x :: D2⟩ := by
          rw [hflush _ (Nat.le_refl _), List.drop_length, List.nil_append]
        have hend : flushSeg σ.config D1 (x :: D2) u' (D1.length + 1) = u' :=
          ite_eq_right (by omega)
        refine ⟨D1.length + 1, flushSeg σ.config D1 (x :: D2) u', Nat.succ_pos _, ?_,
          fun o ho => ?_, fun o ho => ?_, ?_, fun _ => ?_⟩
        · rw [hflush 0 (Nat.zero_le _), List.drop_zero, hu, hq, hI]
          simp
        · rcases Nat.lt_or_ge o D1.length with ho' | ho'
          · rw [hflush o (Nat.le_of_lt ho'), hflush (o + 1) ho', List.drop_eq_getElem_cons ho',
              List.cons_append]
            exact hstepMove _ _ (flush_stepMove hs normal (hD1 _ (List.getElem_mem ho')) _ p)
          · obtain rfl : o = D1.length := by omega
            rw [hlast, hend]
            exact hstepMove _ _ (UMLStepMove.step _ x D2 step _ hs hstepU (List.Perm.refl _))
        · rw [hflush o (by omega)]
        · rw [hend]
          refine ⟨rfl, legal_nextConfig_of_isStep h.sc legal hstep,
            normalized_nextConfig _ _ _, ?_, ?_⟩
          · rcases h.generated_input hstepx (events_of_stable hs hstepx) with hg | ⟨c, hg, hc⟩
            · exact Or.inl hg
            · exact Or.inr ⟨c, hg, Or.inl hc⟩
          · by_cases hD2e : D2 = []
            · subst hD2e
              refine ⟨[], [], ?_, fun _ hd => absurd hd List.not_mem_nil,
                fun _ hd => absurd hd List.not_mem_nil, fun hne => absurd rfl hne⟩
              show enqueue p (generatedEvents step) [] = [] ++ generatedEvents step ++ []
              cases p <;> simp [enqueue]
            · -- x is dead, so the step is empty.
              have hxd : Dead chart σ.config x := hD2x hD2e x (by rw [hI]; exact List.mem_singleton_self x)
              obtain rfl : step = [] :=
                eq_nil_of_not_enabled (not_enabled_of_dead hs hxd) hstepx
              refine ⟨D2, [], ?_, fun d hd => ?_, fun _ hd => absurd hd List.not_mem_nil,
                fun hne => absurd rfl hne⟩
              · show enqueue p (generatedEvents []) D2 = D2 ++ generatedEvents [] ++ []
                rw [show generatedEvents ([] : List Transition) = [] from rfl, enqueue_nil]
                simp
              · show Dead chart (nextConfig chart.root σ.config []) d
                rw [nextConfig_nil normal]
                exact hD2 d hd
        · show UMLStepMove chart p (flushSeg σ.config D1 (x :: D2) u' D1.length)
            (flushSeg σ.config D1 (x :: D2) u' (D1.length + 1))
          rw [hlast, hend]
          exact UMLStepMove.step _ x D2 step _ hs hstepU (List.Perm.refl _)
      · -- An unstable configuration: x is internal and dead, and the step
        -- takes completion transitions only.
        have hxi : x ∈ internalEvents chart := hx.resolve_right hs
        have hstepx : IsStep chart SemanticsVariant.statemate σ.config [x] step := by
          rw [← hI]
          exact hstep
        have hstep0 : IsStep chart SemanticsVariant.statemate σ.config [] step :=
          isStep_of_enabled_iff (fun t ht => h.enabled_iff_of_unstable legal hs hxi ht) hstepx
        refine completion hs (h.isStep_nil legal hstep0) fun d hd => ?_
        rw [hq, hI] at hd
        rcases List.mem_append.mp hd with hd | hd
        · rcases List.mem_append.mp hd with hd | hd
          · exact hD1 d hd
          · rw [List.mem_singleton.mp hd]
            exact h.dead_of_unstable legal hs hxi
        · exact hD2 d hd

-- From a stable valuation a seStatemate move reaches an unstable one.
theorem singleEventMove_unstable {v w : Valuation} (hs : StatemateStable chart v)
    (h : SingleEventMove chart v w) : ¬ StatemateStable chart w := by
  cases h with
  | event => exact fun hw => List.cons_ne_nil _ _ hw.1
  | step _ _ hn => exact absurd hs hn

-- The UML path of Theorem 5 for a seStatemate path π from the initial
-- valuation. Its moves are those of next, which holds of UML steps and,
-- when π j is stable, of the arrival of the event of π (j + 1). It
-- takes a step for each seStatemate step, so it is fair.
theorem Theorem5Hypotheses.exists_umlPath (h : Theorem5Hypotheses chart) (p : Bool)
    {next : UMLValuation -> UMLValuation -> Prop}
    (hstepMove : ∀ v w, UMLStepMove chart p v w -> next v w) {π : Nat -> Valuation}
    (h0 : π 0 = ⟨chart.root.initialConfiguration, []⟩)
    (hπ : ∀ j, SingleEventMove chart (π j) (π (j + 1)))
    (hevent : ∀ j, StatemateStable chart (π j) -> ∀ v e, (π (j + 1)).input = [e] ->
      next v ⟨v.config, v.queue ++ [e]⟩) :
    ∃ π' : Nat -> UMLValuation, π' 0 = ⟨chart.root.initialConfiguration, []⟩ ∧
      (∀ m, next (π' m) (π' (m + 1))) ∧ UMLFair chart p π' ∧
      StutteringEquivalent (SingleEventUMLRelation chart) π π' := by
  have hinit : Sim5 chart (π 0) ⟨chart.root.initialConfiguration, []⟩ := by
    rw [h0]
    exact ⟨rfl, legal_initialConfiguration h.sc.unique h.sc.orDefaults h.sc.leaves,
      normalized_initialConfiguration _, Or.inl rfl, [], [], rfl,
      fun _ hd => absurd hd List.not_mem_nil, fun _ hd => absurd hd List.not_mem_nil,
      fun hne => absurd rfl hne⟩
  have hseg : ∀ j u, Sim5 chart (π j) u -> ∃ n : Nat, ∃ seg : Nat -> UMLValuation, 0 < n ∧
      seg 0 = u ∧ (∀ o < n, next (seg o) (seg (o + 1))) ∧
      (∀ o < n, ∀ l, InBlock (fun j => j) j l -> SingleEventUMLRelation chart (π l) (seg o)) ∧
      Sim5 chart (π (j + 1)) (seg n) ∧
      (¬ StatemateStable chart (π j) -> UMLStepMove chart p (seg (n - 1)) (seg n)) := by
    intro j u hu
    obtain ⟨n, seg, hn, hseg0, hmoves, hconf, hsim, hlast⟩ :=
      h.segment5 p hstepMove hu (hπ j) (hevent j)
    refine ⟨n, seg, hn, hseg0, hmoves, fun o ho l hl => ?_, hsim, hlast⟩
    have hl1 : j ≤ l := hl.1
    have hl2 : l < j + 1 := hl.2
    obtain rfl : l = j := by omega
    intro s _
    show s ∈ (π l).config ↔ s ∈ (seg o).config
    rw [hconf o ho]
  obtain ⟨π', hπ'0, hπ'next, hst, hgood⟩ := exists_stutteringPath (next := next)
    (R := SingleEventUMLRelation chart) (Sim := fun j u => Sim5 chart (π j) u)
    (G := fun j v w => ¬ StatemateStable chart (π j) -> UMLStepMove chart p v w) (π := π)
    (b := fun j => j) ⟨rfl, fun j => Nat.lt_succ_self j⟩ hseg hinit
  refine ⟨π', hπ'0, hπ'next, fun n => ?_, hst⟩
  by_cases hs : StatemateStable chart (π n)
  · obtain ⟨m, hm, hgm⟩ := hgood (n + 1)
    exact ⟨m, by omega, hgm (singleEventMove_unstable hs (hπ n))⟩
  · obtain ⟨m, hm, hgm⟩ := hgood n
    exact ⟨m, hm, hgm hs⟩

end Theorem5

-- Theorem 5 (Sect. 5.4) with a fair UML run. The UML run takes a step
-- for each seStatemate step, so it is fair.
theorem theorem5Fair : theorem5Fair_statement := by
  intro chart p sc c8 c10 c13 c14 c15 c16 π hπ
  have h : Theorem5Hypotheses chart := ⟨sc, c8, c10, c13, c14, c15, c16⟩
  obtain ⟨π', hπ'0, hπ'next, hfair, hst⟩ := h.exists_umlPath p (fun _ _ => umlMove_of_stepMove)
    hπ.1 hπ.2 fun _ _ v e _ => UMLMove.event v [e] (List.cons_ne_nil e [])
  exact ⟨π', ⟨hπ'0, hπ'next⟩, hfair, hst⟩

-- Theorem 5 (Sect. 5.4) as printed.
theorem theorem5 : theorem5_statement := by
  intro chart p sc c8 c10 c13 c14 c15 c16 π hπ
  obtain ⟨π', hπ', -, hst⟩ := theorem5Fair chart p sc c8 c10 c13 c14 c15 c16 π hπ
  exact ⟨π', hπ', hst⟩

-- Theorem 5 (Sect. 5.4) for external input: theorem5Fair_statement for
-- the STSs that receive external events only. The UML run receives the
-- events the seStatemate run receives.
theorem theorem5External :
    ∀ (chart : Chart) (internalPriority : Bool), IsStatechart chart ->
      C8 chart -> C10 chart -> C13Paper chart -> C14 chart -> C15Paper chart -> C16 chart ->
      ∀ π, IsRun (singleEventExternalSTS chart) π ->
        ∃ π', IsRun (umlExternalSTS chart internalPriority) π' ∧
          UMLFair chart internalPriority π' ∧
          StutteringEquivalent (SingleEventUMLRelation chart) π π' := by
  intro chart p sc c8 c10 c13 c14 c15 c16 π hπ
  have h : Theorem5Hypotheses chart := ⟨sc, c8, c10, c13, c14, c15, c16⟩
  obtain ⟨π', hπ'0, hπ'next, hfair, hst⟩ := h.exists_umlPath p
    (fun _ _ => umlExternalMove_of_stepMove) hπ.1 (fun j => (hπ.2 j).1)
    fun j hs v e he => UMLExternalMove.event v [e] (List.cons_ne_nil e [])
      fun e' he' => (hπ.2 j).2 hs e' (by rw [he]; exact he')
  exact ⟨π', ⟨hπ'0, hπ'next⟩, hfair, hst⟩

-- Theorem 6.

-- tripleSeg a b c is the segment a, b, c.
def tripleSeg {β : Type} (a b c : β) : Nat -> β
  | 0 => a
  | 1 => b
  | _ + 2 => c

-- Sim6 chart u σ relates a UML valuation u to a seStatemate valuation σ:
-- they have the same configuration, which is legal and normalized; σ
-- has at most one input event, an internal one; and u's queue is σ's
-- input, then dead events, present only if the input is dead too, then
-- events seStatemate has not received.
structure Sim6 (chart : Chart) (u : UMLValuation) (σ : Valuation) : Prop where
  config : u.config = σ.config
  legal : LegalConfiguration chart.root σ.config
  normal : normalizeLabels σ.config = σ.config
  input : σ.input = [] ∨ ∃ x, σ.input = [x] ∧ x ∈ internalEvents chart
  queue : ∃ P Q, u.queue = σ.input ++ P ++ Q ∧ (∀ d ∈ P, Dead chart σ.config d) ∧
    (P ≠ [] -> ∀ x ∈ σ.input, Dead chart σ.config x)

-- Sim6External chart u σ is Sim6 for runs that receive external events
-- only: the events seStatemate has not received are external, so it can
-- receive them too.
structure Sim6External (chart : Chart) (u : UMLValuation) (σ : Valuation) : Prop where
  config : u.config = σ.config
  legal : LegalConfiguration chart.root σ.config
  normal : normalizeLabels σ.config = σ.config
  input : σ.input = [] ∨ ∃ x, σ.input = [x] ∧ x ∈ internalEvents chart
  queue : ∃ P Q, u.queue = σ.input ++ P ++ Q ∧ (∀ d ∈ P, Dead chart σ.config d) ∧
    (P ≠ [] -> ∀ x ∈ σ.input, Dead chart σ.config x) ∧ ∀ e ∈ Q, e ∉ internalEvents chart

-- A UML step is idle when the configuration is stable and the event at
-- the head of the queue is dead, so that the step is empty.
def IdleStep (chart : Chart) (u : UMLValuation) : Prop :=
  UMLStable chart u.config ∧ ∃ d rest, u.queue = d :: rest ∧ Dead chart u.config d

-- consSeg a seg is the segment a, seg 0, seg 1, ...
def consSeg {β : Type} (a : β) (seg : Nat -> β) : Nat -> β
  | 0 => a
  | o + 1 => seg o

section Theorem6

variable {chart : Chart}

-- Events arriving at u leave Sim6 in place.
theorem sim6_event {u : UMLValuation} {σ : Valuation} (hsim : Sim6 chart u σ)
    (events : List String) : Sim6 chart ⟨u.config, u.queue ++ events⟩ σ := by
  obtain ⟨hconf, legal, normal, hinput, P, Q, hq, hP, hPx⟩ := hsim
  refine ⟨hconf, legal, normal, hinput, P, Q ++ events, ?_, hP, hPx⟩
  show u.queue ++ events = σ.input ++ P ++ (Q ++ events)
  rw [hq]
  simp

-- A UML move that is not a step receives events.
theorem umlMove_event {p : Bool} {v w : UMLValuation} (h : UMLMove chart p v w)
    (hn : ¬ UMLStepMove chart p v w) : ∃ events, w = ⟨v.config, v.queue ++ events⟩ := by
  cases h with
  | event _ events _ => exact ⟨events, rfl⟩
  | step config event queue step order hs hstep hord =>
      exact absurd (UMLStepMove.step config event queue step order hs hstep hord) hn
  | completion config queue step order hn' hstep hord =>
      exact absurd (UMLStepMove.completion config queue step order hn' hstep hord) hn

-- Each UML step is matched by one or two seStatemate moves: a step on
-- σ's input, or a completion step, by the same step; a step on a dead
-- event by receiving it and taking the empty step; and a step on an
-- event seStatemate has not received by receiving it and taking the
-- same step.
theorem Theorem5Hypotheses.segment6 (h : Theorem5Hypotheses chart) {u u' : UMLValuation}
    {σ : Valuation} (hsim : Sim6 chart u σ) (hmove : UMLStepMove chart true u u') :
    ∃ n : Nat, ∃ seg : Nat -> Valuation, 0 < n ∧ seg 0 = σ ∧
      (∀ o < n, SingleEventMove chart (seg o) (seg (o + 1))) ∧
      (∀ o < n, (seg o).config = u.config) ∧ Sim6 chart u' (seg n) := by
  obtain ⟨σc, σi⟩ := σ
  obtain ⟨hconf, legal, normal, hinput, P, Q, hq, hP, hPx⟩ := hsim
  change LegalConfiguration chart.root σc at legal
  change normalizeLabels σc = σc at normal
  change σi = [] ∨ ∃ x, σi = [x] ∧ x ∈ internalEvents chart at hinput
  change ∀ d ∈ P, Dead chart σc d at hP
  change P ≠ [] -> ∀ x ∈ σi, Dead chart σc x at hPx
  cases hmove with
  | step C e rest step order hs hstep hord =>
      change C = σc at hconf
      change e :: rest = σi ++ P ++ Q at hq
      subst hconf
      have hgen := h.generated_input hstep (events_of_stable hs hstep)
      obtain rfl : order = generatedEvents step := order_eq (generated_shape hgen) hord
      have hlegal' := legal_nextConfig_of_isStep h.sc legal hstep
      rcases hinput with hI | ⟨x, hI, hx⟩
      · subst hI
        cases P with
        | nil =>
            -- e is new to seStatemate: receive it, then take the step.
            have hstepS : IsStep chart SemanticsVariant.statemate C [e] step :=
              h.isStep_of_stable legal hs hstep
            simp only [List.nil_append] at hq
            subst hq
            refine ⟨2, tripleSeg ⟨C, []⟩ ⟨C, [e]⟩ (statemateNext chart ⟨C, [e]⟩ step),
              by omega, rfl, fun o ho => ?_, fun o ho => ?_, ?_⟩
            · match o, ho with
              | 0, _ => exact SingleEventMove.event C e ⟨rfl, hs⟩
              | 1, _ =>
                  exact SingleEventMove.step ⟨C, [e]⟩ step
                    (fun hs' => List.cons_ne_nil _ _ hs'.1) hstepS
              | _ + 2, ho => exact absurd ho (by omega)
            · match o, ho with
              | 0, _ => rfl
              | 1, _ => rfl
              | _ + 2, ho => exact absurd ho (by omega)
            · refine ⟨rfl, hlegal', normalized_nextConfig _ _ _, hgen, [], rest, ?_,
                fun _ hd => absurd hd List.not_mem_nil, fun hne => absurd rfl hne⟩
              show enqueue true (generatedEvents step) rest = generatedEvents step ++ [] ++ rest
              simp [enqueue]
        | cons d P0 =>
            -- e is dead: receive it and take the empty step.
            simp only [List.nil_append, List.cons_append, List.cons.injEq] at hq
            obtain ⟨hed, rfl⟩ := hq
            rw [hed] at hstep
            have hd : Dead chart C d := hP d List.mem_cons_self
            have hno := not_enabled_of_dead hs hd
            obtain rfl : step = [] := eq_nil_of_not_enabled hno hstep
            refine ⟨2, tripleSeg ⟨C, []⟩ ⟨C, [d]⟩ (statemateNext chart ⟨C, [d]⟩ []),
              by omega, rfl, fun o ho => ?_, fun o ho => ?_, ?_⟩
            · match o, ho with
              | 0, _ => exact SingleEventMove.event C d ⟨rfl, hs⟩
              | 1, _ =>
                  exact SingleEventMove.step ⟨C, [d]⟩ [] (fun hs' => List.cons_ne_nil _ _ hs'.1)
                    (isStep_nil_of_not_enabled hno)
              | _ + 2, ho => exact absurd ho (by omega)
            · match o, ho with
              | 0, _ => rfl
              | 1, _ => rfl
              | _ + 2, ho => exact absurd ho (by omega)
            · refine ⟨rfl, hlegal', normalized_nextConfig _ _ _, Or.inl rfl, P0, Q, ?_,
                fun d' hd' => ?_, fun _ _ hx => absurd hx List.not_mem_nil⟩
              · show enqueue true (generatedEvents []) (P0 ++ Q) = generatedEvents [] ++ P0 ++ Q
                simp [enqueue]
              · show Dead chart (nextConfig chart.root C []) d'
                rw [nextConfig_nil normal]
                exact hP d' (List.mem_cons_of_mem _ hd')
      · -- e is σ's input x.
        subst hI
        simp only [List.cons_append, List.cons.injEq] at hq
        obtain ⟨hex, rfl⟩ := hq
        rw [hex] at hstep
        have hstepS : IsStep chart SemanticsVariant.statemate C [x] step :=
          h.isStep_of_stable legal hs hstep
        refine ⟨1, pairSeg ⟨C, [x]⟩ (statemateNext chart ⟨C, [x]⟩ step), Nat.one_pos, rfl,
          fun o ho => ?_, fun o ho => ?_, ?_⟩
        · obtain rfl : o = 0 := by omega
          exact SingleEventMove.step ⟨C, [x]⟩ step (fun hs' => List.cons_ne_nil _ _ hs'.1) hstepS
        · obtain rfl : o = 0 := by omega
          rfl
        · by_cases hPe : P = []
          · subst hPe
            refine ⟨rfl, hlegal', normalized_nextConfig _ _ _, hgen, [], Q, ?_,
              fun _ hd => absurd hd List.not_mem_nil, fun hne => absurd rfl hne⟩
            show enqueue true (generatedEvents step) ([] ++ Q) = generatedEvents step ++ [] ++ Q
            simp [enqueue]
          · -- x is dead, so the step is empty.
            have hxd : Dead chart C x := hPx hPe x (List.mem_singleton_self x)
            obtain rfl : step = [] := eq_nil_of_not_enabled (not_enabled_of_dead hs hxd) hstep
            refine ⟨rfl, hlegal', normalized_nextConfig _ _ _, Or.inl rfl, P, Q, ?_,
              fun d hd => ?_, fun _ _ hx => absurd hx List.not_mem_nil⟩
            · show enqueue true (generatedEvents []) (P ++ Q) = generatedEvents [] ++ P ++ Q
              simp [enqueue]
            · show Dead chart (nextConfig chart.root C []) d
              rw [nextConfig_nil normal]
              exact hP d hd
  | completion C queue step order hn hstep hord =>
      change C = σc at hconf
      change queue = σi ++ P ++ Q at hq
      subst hconf hq
      have hgen := h.generated_input hstep (events_nil hstep)
      obtain rfl : order = generatedEvents step := order_eq (generated_shape hgen) hord
      have hcomp : ∀ tc ∈ step, tc ∈ chart.transitions ∧ tc.isCompletion := fun tc htc =>
        ⟨(hstep.1 tc htc).1, enabled_nil_isCompletion (hstep.1 tc htc)⟩
      have hstep0 : IsStep chart SemanticsVariant.statemate C [] step := h.isStep_nil legal hstep
      -- σ's input, if any, is internal and enables nothing, so it is dead.
      have hstepS : IsStep chart SemanticsVariant.statemate C σi step := by
        rcases hinput with hI | ⟨x, hI, hx⟩
        · rw [hI]
          exact hstep0
        · rw [hI]
          exact isStep_of_enabled_iff
            (fun t ht => (h.enabled_iff_of_unstable legal hn hx ht).symm) hstep0
      have hdeadI : ∀ x ∈ σi, Dead chart C x := by
        rcases hinput with hI | ⟨x, hI, hx⟩
        · rw [hI]
          exact fun _ hx => absurd hx List.not_mem_nil
        · rw [hI]
          intro y hy
          rw [List.mem_singleton.mp hy]
          exact h.dead_of_unstable legal hn hx
      refine ⟨1, pairSeg ⟨C, σi⟩ (statemateNext chart ⟨C, σi⟩ step), Nat.one_pos, rfl,
        fun o ho => ?_, fun o ho => ?_, ?_⟩
      · obtain rfl : o = 0 := by omega
        exact SingleEventMove.step ⟨C, σi⟩ step (fun hs => hn hs.2) hstepS
      · obtain rfl : o = 0 := by omega
        rfl
      · refine ⟨rfl, legal_nextConfig_of_isStep h.sc legal hstep,
          normalized_nextConfig _ _ _, hgen, σi ++ P, Q, ?_, fun d hd => ?_,
          fun _ c hc => h.dead_generated legal hstep hc⟩
        · show enqueue true (generatedEvents step) (σi ++ P ++ Q) =
            generatedEvents step ++ (σi ++ P) ++ Q
          simp [enqueue]
        · rcases List.mem_append.mp hd with hd | hd
          · exact h.dead_completionStep hcomp (hdeadI d hd)
          · exact h.dead_completionStep hcomp (hP d hd)

-- External events arriving at u leave Sim6External in place.
theorem sim6External_event {u : UMLValuation} {σ : Valuation} (hsim : Sim6External chart u σ)
    {events : List String} (hext : ∀ e ∈ events, e ∉ internalEvents chart) :
    Sim6External chart ⟨u.config, u.queue ++ events⟩ σ := by
  obtain ⟨hconf, legal, normal, hinput, P, Q, hq, hP, hPx, hQ⟩ := hsim
  refine ⟨hconf, legal, normal, hinput, P, Q ++ events, ?_, hP, hPx, fun e he => ?_⟩
  · show u.queue ++ events = σ.input ++ P ++ (Q ++ events)
    rw [hq]
    simp only [List.append_assoc]
  · rcases List.mem_append.mp he with he | he
    · exact hQ e he
    · exact hext e he

-- A UML move with external input that is not a step receives external
-- events.
theorem umlExternalMove_event {p : Bool} {v w : UMLValuation} (h : UMLExternalMove chart p v w)
    (hn : ¬ UMLStepMove chart p v w) :
    ∃ events, (∀ e ∈ events, e ∉ internalEvents chart) ∧ w = ⟨v.config, v.queue ++ events⟩ := by
  cases h with
  | event _ events _ hext => exact ⟨events, hext, rfl⟩
  | step config event queue step order hs hstep hord =>
      exact absurd (UMLStepMove.step config event queue step order hs hstep hord) hn
  | completion config queue step order hn' hstep hord =>
      exact absurd (UMLStepMove.completion config queue step order hn' hstep hord) hn

-- An idle step takes an internal event off the queue and leaves the
-- configuration and the rest of the queue alone.
theorem idleStep_move {p : Bool} {u u' : UMLValuation} (hmove : UMLStepMove chart p u u')
    (hidle : IdleStep chart u) (normal : normalizeLabels u.config = u.config) :
    ∃ d, u.queue = d :: u'.queue ∧ d ∈ internalEvents chart ∧ u'.config = u.config := by
  obtain ⟨hs, d, rest, hq, hd⟩ := hidle
  cases hmove with
  | step C e rest' step order _ hstep hord =>
      change e :: rest' = d :: rest at hq
      change Dead chart C d at hd
      change UMLStable chart C at hs
      change normalizeLabels C = C at normal
      obtain ⟨rfl, rfl⟩ := List.cons.inj hq
      obtain rfl : step = [] := eq_nil_of_not_enabled (not_enabled_of_dead hs hd) hstep
      rw [show generatedEvents ([] : List Transition) = [] from rfl, List.perm_nil] at hord
      subst hord
      exact ⟨e, by rw [enqueue_nil], hd.1, nextConfig_nil normal⟩
  | completion _ _ _ _ hn _ _ => exact absurd hs hn

-- A fair run that receives external events only takes infinitely many
-- steps that are not idle: an idle step takes an internal event off the
-- queue, and arriving events are external.
theorem exists_busyStep {p : Bool} {π' : Nat -> UMLValuation}
    (hπ' : ∀ m, UMLExternalMove chart p (π' m) (π' (m + 1))) (hfair : UMLFair chart p π')
    (normal : ∀ m, normalizeLabels (π' m).config = (π' m).config) :
    ∀ n, ∃ m, n ≤ m ∧ UMLStepMove chart p (π' m) (π' (m + 1)) ∧ ¬ IdleStep chart (π' m) := by
  -- count m is the number of internal events in the queue at m.
  obtain ⟨count, hcount⟩ : ∃ count : Nat -> Nat,
      ∀ m, count m = (π' m).queue.countP fun e => decide (e ∈ internalEvents chart) :=
    ⟨_, fun _ => rfl⟩
  have hevent : ∀ m, ¬ UMLStepMove chart p (π' m) (π' (m + 1)) -> count (m + 1) = count m := by
    intro m hn
    obtain ⟨events, hext, he⟩ := umlExternalMove_event (hπ' m) hn
    have hzero : events.countP (fun e => decide (e ∈ internalEvents chart)) = 0 :=
      List.countP_eq_zero.mpr fun e he' => by simpa using hext e he'
    rw [hcount, hcount, he, List.countP_append, hzero, Nat.add_zero]
  have hidle : ∀ m, UMLStepMove chart p (π' m) (π' (m + 1)) -> IdleStep chart (π' m) ->
      count (m + 1) + 1 = count m := by
    intro m hstep hi
    obtain ⟨d, hq, hd, -⟩ := idleStep_move hstep hi (normal m)
    rw [hcount, hcount, hq, List.countP_cons_of_pos (by simpa using hd)]
  -- The first step at or after n leaves count n in place.
  have hfirst : ∀ n, ∃ s, n ≤ s ∧ UMLStepMove chart p (π' s) (π' (s + 1)) ∧
      count s = count n := by
    intro n
    obtain ⟨s, ⟨hns, hstep⟩, hmin⟩ := exists_least (hfair n)
    have hsame : ∀ d, n + d ≤ s -> count (n + d) = count n := by
      intro d
      induction d with
      | zero => exact fun _ => rfl
      | succ d ih =>
          intro hd
          rw [show n + (d + 1) = n + d + 1 by omega,
            hevent _ fun hst => hmin (n + d) (by omega) ⟨by omega, hst⟩]
          exact ih (by omega)
    refine ⟨s, hns, hstep, ?_⟩
    have := hsame (s - n) (by omega)
    rwa [show n + (s - n) = s by omega] at this
  suffices hk : ∀ k n, count n ≤ k ->
      ∃ m, n ≤ m ∧ UMLStepMove chart p (π' m) (π' (m + 1)) ∧ ¬ IdleStep chart (π' m) from
    fun n => hk _ n (Nat.le_refl _)
  intro k
  induction k with
  | zero =>
      intro n hn
      obtain ⟨s, hns, hstep, hc⟩ := hfirst n
      refine ⟨s, hns, hstep, fun hi => ?_⟩
      have := hidle s hstep hi
      omega
  | succ k ih =>
      intro n hn
      obtain ⟨s, hns, hstep, hc⟩ := hfirst n
      by_cases hi : IdleStep chart (π' s)
      · have := hidle s hstep hi
        obtain ⟨m, hm, hrest⟩ := ih (s + 1) (by omega)
        exact ⟨m, by omega, hrest⟩
      · exact ⟨s, hns, hstep, hi⟩

-- An idle step leaves Sim6External in place when σ has no dead input in
-- a stable configuration: the event it takes is one seStatemate has
-- dropped.
theorem sim6External_idle {u u' : UMLValuation} {σ : Valuation} (hsim : Sim6External chart u σ)
    (hflushed : ∀ x ∈ σ.input, Dead chart σ.config x -> ¬ UMLStable chart σ.config)
    (hmove : UMLStepMove chart true u u') (hidle : IdleStep chart u) :
    Sim6External chart u' σ ∧ u'.config = u.config := by
  obtain ⟨hconf, legal, normal, hinput, P, Q, hq, hP, hPx, hQ⟩ := hsim
  obtain ⟨d, hdq, hd, hc⟩ := idleStep_move hmove hidle (by rw [hconf]; exact normal)
  obtain ⟨hs, d', rest, hq', hdead⟩ := hidle
  rw [hdq, List.cons.injEq] at hq'
  obtain ⟨rfl, -⟩ := hq'
  rw [hconf] at hs hdead
  rw [hq] at hdq
  refine ⟨⟨hc.trans hconf, legal, normal, hinput, ?_⟩, hc⟩
  rcases hinput with hI | ⟨x, hI, -⟩
  · -- σ has no input, so d heads the dead events.
    rw [hI] at hdq ⊢
    rw [List.nil_append] at hdq
    cases P with
    | nil =>
        rw [List.nil_append] at hdq
        exact absurd hd (hQ d (by rw [hdq]; exact List.mem_cons_self))
    | cons d0 P0 =>
        rw [List.cons_append, List.cons.injEq] at hdq
        exact ⟨P0, Q, by rw [List.nil_append]; exact hdq.2.symm,
          fun d'' hd'' => hP d'' (List.mem_cons_of_mem _ hd''),
          fun _ x hx => absurd hx List.not_mem_nil, hQ⟩
  · -- d would be σ's input, dead in a stable configuration.
    rw [hI] at hdq
    simp only [List.cons_append, List.nil_append, List.cons.injEq] at hdq
    obtain ⟨rfl, -⟩ := hdq
    exact absurd hs (hflushed _ (by rw [hI]; exact List.mem_singleton_self _) hdead)

-- segment6 for runs that receive external events only, at a step that is
-- not idle. UML takes a completion step, matched by the same step; a
-- step on σ's input, which is live, matched by the same step; or a step
-- on an external event seStatemate has not received, matched by
-- receiving it and taking the same step.
theorem Theorem5Hypotheses.segment6External (h : Theorem5Hypotheses chart)
    {u u' : UMLValuation} {σ : Valuation} (hsim : Sim6External chart u σ)
    (hmove : UMLStepMove chart true u u') (hbusy : ¬ IdleStep chart u) :
    ∃ n : Nat, ∃ seg : Nat -> Valuation, 0 < n ∧ seg 0 = σ ∧
      (∀ o < n, (singleEventExternalSTS chart).next (seg o) (seg (o + 1))) ∧
      (∀ o < n, (seg o).config = u.config) ∧ Sim6External chart u' (seg n) := by
  obtain ⟨σc, σi⟩ := σ
  obtain ⟨hconf, legal, normal, hinput, P, Q, hq, hP, hPx, hQ⟩ := hsim
  change LegalConfiguration chart.root σc at legal
  change normalizeLabels σc = σc at normal
  change σi = [] ∨ ∃ x, σi = [x] ∧ x ∈ internalEvents chart at hinput
  change ∀ d ∈ P, Dead chart σc d at hP
  change P ≠ [] -> ∀ x ∈ σi, Dead chart σc x at hPx
  cases hmove with
  | step C e rest step order hs hstep hord =>
      change C = σc at hconf
      change e :: rest = σi ++ P ++ Q at hq
      subst hconf
      have he : ¬ Dead chart C e := fun hd => hbusy ⟨hs, e, rest, rfl, hd⟩
      have hgen := h.generated_input hstep (events_of_stable hs hstep)
      obtain rfl : order = generatedEvents step := order_eq (generated_shape hgen) hord
      have hstepS : IsStep chart SemanticsVariant.statemate C [e] step :=
        h.isStep_of_stable legal hs hstep
      -- After the step on e, σ has the events the step generates.
      have hstepMove : (singleEventExternalSTS chart).next ⟨C, [e]⟩
          (statemateNext chart ⟨C, [e]⟩ step) :=
        ⟨SingleEventMove.step ⟨C, [e]⟩ step (fun hs' => List.cons_ne_nil _ _ hs'.1) hstepS,
          fun hs' => absurd hs'.1 (List.cons_ne_nil _ _)⟩
      have hsim' : (∀ e' ∈ rest, e' ∉ internalEvents chart) -> Sim6External chart
          ⟨nextConfig chart.root C step, enqueue true (generatedEvents step) rest⟩
          (statemateNext chart ⟨C, [e]⟩ step) := by
        intro hrest
        refine ⟨rfl, legal_nextConfig_of_isStep h.sc legal hstep, normalized_nextConfig _ _ _,
          hgen, [], rest, ?_, fun _ hd => absurd hd List.not_mem_nil, fun hne => absurd rfl hne,
          hrest⟩
        show enqueue true (generatedEvents step) rest = generatedEvents step ++ [] ++ rest
        simp [enqueue]
      rcases hinput with hI | ⟨x, hI, -⟩
      · -- σ has no input, and no dead event heads the queue, so e is
        -- external and new to seStatemate: receive it, then take the step.
        subst hI
        cases P with
        | cons d P0 =>
            simp only [List.nil_append, List.cons_append, List.cons.injEq] at hq
            exact absurd (hq.1 ▸ hP d List.mem_cons_self) he
        | nil =>
            simp only [List.nil_append] at hq
            subst hq
            refine ⟨2, tripleSeg ⟨C, []⟩ ⟨C, [e]⟩ (statemateNext chart ⟨C, [e]⟩ step),
              by omega, rfl, fun o ho => ?_, fun o ho => ?_,
              hsim' fun e' he' => hQ e' (List.mem_cons_of_mem _ he')⟩
            · match o, ho with
              | 0, _ =>
                  exact ⟨SingleEventMove.event C e ⟨rfl, hs⟩, fun _ e' he' =>
                    List.mem_singleton.mp he' ▸ hQ e List.mem_cons_self⟩
              | 1, _ => exact hstepMove
              | _ + 2, ho => exact absurd ho (by omega)
            · match o, ho with
              | 0, _ => rfl
              | 1, _ => rfl
              | _ + 2, ho => exact absurd ho (by omega)
      · -- e is σ's input x. It is live, so no dead event follows it.
        subst hI
        simp only [List.cons_append, List.nil_append, List.cons.injEq] at hq
        obtain ⟨rfl, hrest⟩ := hq
        obtain rfl : P = [] := Classical.byContradiction fun hne =>
          he (hPx hne e (List.mem_singleton_self e))
        rw [List.nil_append] at hrest
        subst hrest
        refine ⟨1, pairSeg ⟨C, [e]⟩ (statemateNext chart ⟨C, [e]⟩ step), Nat.one_pos, rfl,
          fun o ho => ?_, fun o ho => ?_, hsim' hQ⟩
        · obtain rfl : o = 0 := by omega
          exact hstepMove
        · obtain rfl : o = 0 := by omega
          rfl
  | completion C queue step order hn hstep hord =>
      change C = σc at hconf
      change queue = σi ++ P ++ Q at hq
      subst hconf hq
      have hgen := h.generated_input hstep (events_nil hstep)
      obtain rfl : order = generatedEvents step := order_eq (generated_shape hgen) hord
      have hcomp : ∀ tc ∈ step, tc ∈ chart.transitions ∧ tc.isCompletion := fun tc htc =>
        ⟨(hstep.1 tc htc).1, enabled_nil_isCompletion (hstep.1 tc htc)⟩
      have hstep0 : IsStep chart SemanticsVariant.statemate C [] step := h.isStep_nil legal hstep
      -- σ's input, if any, is internal and enables nothing, so it is dead.
      have hstepS : IsStep chart SemanticsVariant.statemate C σi step := by
        rcases hinput with hI | ⟨x, hI, hx⟩
        · rw [hI]
          exact hstep0
        · rw [hI]
          exact isStep_of_enabled_iff
            (fun t ht => (h.enabled_iff_of_unstable legal hn hx ht).symm) hstep0
      have hdeadI : ∀ x ∈ σi, Dead chart C x := by
        rcases hinput with hI | ⟨x, hI, hx⟩
        · rw [hI]
          exact fun _ hx => absurd hx List.not_mem_nil
        · rw [hI]
          intro y hy
          rw [List.mem_singleton.mp hy]
          exact h.dead_of_unstable legal hn hx
      refine ⟨1, pairSeg ⟨C, σi⟩ (statemateNext chart ⟨C, σi⟩ step), Nat.one_pos, rfl,
        fun o ho => ?_, fun o ho => ?_, ?_⟩
      · obtain rfl : o = 0 := by omega
        exact ⟨SingleEventMove.step ⟨C, σi⟩ step (fun hs => hn hs.2) hstepS,
          fun hs => absurd hs.2 hn⟩
      · obtain rfl : o = 0 := by omega
        rfl
      · refine ⟨rfl, legal_nextConfig_of_isStep h.sc legal hstep,
          normalized_nextConfig _ _ _, hgen, σi ++ P, Q, ?_, fun d hd => ?_,
          fun _ c hc => h.dead_generated legal hstep hc, hQ⟩
        · show enqueue true (generatedEvents step) (σi ++ P ++ Q) =
            generatedEvents step ++ (σi ++ P) ++ Q
          simp [enqueue]
        · rcases List.mem_append.mp hd with hd | hd
          · exact h.dead_completionStep hcomp (hdeadI d hd)
          · exact h.dead_completionStep hcomp (hP d hd)

end Theorem6

-- Theorem 6 (Sect. 5.4) for fair UML runs, with C10. Between two steps a
-- UML run only receives events, which seStatemate receives when UML
-- processes them.
theorem theorem6Fair : theorem6Fair_statement := by
  intro chart p sc c8 c10 c13 c14 c15 c16 c17 π' hπ' hfair
  have h : Theorem5Hypotheses chart := ⟨sc, c8, c10, c13, c14, c15, c16⟩
  obtain rfl : p = true := c17
  -- f n is the first step at or after n.
  obtain ⟨f, hf⟩ := Classical.axiomOfChoice fun n => exists_least (hfair n)
  -- Block k of π' runs from b k to the step at f (b k).
  obtain ⟨b, hb0, hbS⟩ : ∃ b : Nat -> Nat, b 0 = 0 ∧ ∀ k, b (k + 1) = f (b k) + 1 :=
    ⟨fun k => Nat.rec (motive := fun _ => Nat) 0 (fun _ m => f m + 1) k, rfl, fun _ => rfl⟩
  have hb : StrictlyIncreasing b := ⟨hb0, fun k => by rw [hbS]; have := (hf (b k)).1.1; omega⟩
  -- Within a block only events arrive.
  have hblock : ∀ k σ, Sim6 chart (π' (b k)) σ -> ∀ d, b k + d ≤ f (b k) ->
      Sim6 chart (π' (b k + d)) σ ∧ (π' (b k + d)).config = (π' (b k)).config := by
    intro k σ hs d
    induction d with
    | zero => exact fun _ => ⟨hs, rfl⟩
    | succ d ih =>
        intro hd
        obtain ⟨hs', hc'⟩ := ih (by omega)
        have hns : ¬ UMLStepMove chart true (π' (b k + d)) (π' (b k + d + 1)) := fun hstep =>
          (hf (b k)).2 (b k + d) (by omega) ⟨by omega, hstep⟩
        obtain ⟨events, he⟩ := umlMove_event (hπ'.2 (b k + d)) hns
        rw [show b k + (d + 1) = b k + d + 1 by omega, he]
        exact ⟨sim6_event hs' events, hc'⟩
  have hseg : ∀ k σ, Sim6 chart (π' (b k)) σ -> ∃ n : Nat, ∃ seg : Nat -> Valuation, 0 < n ∧
      seg 0 = σ ∧ (∀ o < n, SingleEventMove chart (seg o) (seg (o + 1))) ∧
      (∀ o < n, ∀ l, InBlock b k l -> SingleEventUMLRelation chart (seg o) (π' l)) ∧
      Sim6 chart (π' (b (k + 1))) (seg n) ∧ True := by
    intro k σ hs
    have hle := (hf (b k)).1.1
    obtain ⟨hsf, hcf⟩ := hblock k σ hs (f (b k) - b k) (by omega)
    rw [show b k + (f (b k) - b k) = f (b k) by omega] at hsf hcf
    obtain ⟨n, seg, hn, h0, hmoves, hconf, hsim⟩ := h.segment6 hsf (hf (b k)).1.2
    refine ⟨n, seg, hn, h0, hmoves, fun o ho l hl => ?_, by rw [hbS]; exact hsim, trivial⟩
    have hl1 : b k ≤ l := hl.1
    have hl2 : l < b (k + 1) := hl.2
    rw [hbS] at hl2
    obtain ⟨-, hcl⟩ := hblock k σ hs (l - b k) (by omega)
    rw [show b k + (l - b k) = l by omega] at hcl
    intro s _
    show s ∈ (seg o).config ↔ s ∈ (π' l).config
    rw [hconf o ho, hcl, hcf]
  have h0 : π' 0 = ⟨chart.root.initialConfiguration, []⟩ := hπ'.1
  have hinit : Sim6 chart (π' (b 0)) ⟨chart.root.initialConfiguration, []⟩ := by
    rw [hb0, h0]
    exact ⟨rfl, legal_initialConfiguration sc.unique sc.orDefaults sc.leaves,
      normalized_initialConfiguration _, Or.inl rfl, [], [], rfl,
      fun _ hd => absurd hd List.not_mem_nil, fun hne => absurd rfl hne⟩
  obtain ⟨π, hπ0, hπnext, hst, -⟩ := exists_stutteringPath (next := SingleEventMove chart)
    (R := fun u σ => SingleEventUMLRelation chart σ u)
    (Sim := fun k σ => Sim6 chart (π' (b k)) σ) (G := fun _ _ _ => True) (π := π') hb hseg hinit
  exact ⟨π, ⟨hπ0, hπnext⟩, stutteringEquivalent_symm hst⟩

-- Theorem 6 (Sect. 5.4) for external input and fair UML runs, with C10.
-- seStatemate receives the external events UML processes. When it has a
-- dead input in a stable configuration it takes the empty step at once,
-- and UML takes it later as an idle step, which no seStatemate move
-- matches.
theorem theorem6External :
    ∀ (chart : Chart) (internalPriority : Bool), IsStatechart chart ->
      C8 chart -> C10 chart -> C13Paper chart -> C14 chart -> C15Paper chart -> C16 chart ->
      C17Paper internalPriority ->
      ∀ π', IsRun (umlExternalSTS chart internalPriority) π' -> UMLFair chart internalPriority π' ->
        ∃ π, IsRun (singleEventExternalSTS chart) π ∧
          StutteringEquivalent (SingleEventUMLRelation chart) π π' := by
  intro chart p sc c8 c10 c13 c14 c15 c16 c17 π' hπ' hfair
  have h : Theorem5Hypotheses chart := ⟨sc, c8, c10, c13, c14, c15, c16⟩
  obtain rfl : p = true := c17
  -- The configurations of π' are normalized.
  have hnormal : ∀ m, normalizeLabels (π' m).config = (π' m).config := by
    intro m
    induction m with
    | zero => rw [show π' 0 = _ from hπ'.1]; exact normalized_initialConfiguration _
    | succ m ih =>
        have hm : UMLExternalMove chart true (π' m) (π' (m + 1)) := hπ'.2 m
        generalize π' m = v at hm ih
        generalize π' (m + 1) = w at hm ⊢
        cases hm with
        | event => exact ih
        | step => exact normalized_nextConfig _ _ _
        | completion => exact normalized_nextConfig _ _ _
  -- g n is the first step at or after n that is not idle.
  obtain ⟨g, hg⟩ := Classical.axiomOfChoice fun n =>
    exists_least (exists_busyStep hπ'.2 hfair hnormal n)
  -- Block k of π' runs from b k to the step at g (b k).
  obtain ⟨b, hb0, hbS⟩ : ∃ b : Nat -> Nat, b 0 = 0 ∧ ∀ k, b (k + 1) = g (b k) + 1 :=
    ⟨fun k => Nat.rec (motive := fun _ => Nat) 0 (fun _ m => g m + 1) k, rfl, fun _ => rfl⟩
  have hb : StrictlyIncreasing b := ⟨hb0, fun k => by rw [hbS]; have := (hg (b k)).1.1; omega⟩
  -- Within a block only events arrive and idle steps are taken.
  have hblock : ∀ k σ, Sim6External chart (π' (b k)) σ ->
      (∀ x ∈ σ.input, Dead chart σ.config x -> ¬ UMLStable chart σ.config) ->
      ∀ d, b k + d ≤ g (b k) ->
        Sim6External chart (π' (b k + d)) σ ∧ (π' (b k + d)).config = (π' (b k)).config := by
    intro k σ hs hfl d
    induction d with
    | zero => exact fun _ => ⟨hs, rfl⟩
    | succ d ih =>
        intro hd
        obtain ⟨hs', hc'⟩ := ih (by omega)
        rw [show b k + (d + 1) = b k + d + 1 by omega]
        by_cases hstep : UMLStepMove chart true (π' (b k + d)) (π' (b k + d + 1))
        · have hidle : IdleStep chart (π' (b k + d)) := Classical.byContradiction fun hn =>
            (hg (b k)).2 (b k + d) (by omega) ⟨by omega, hstep, hn⟩
          obtain ⟨hs'', hc''⟩ := sim6External_idle hs' hfl hstep hidle
          exact ⟨hs'', hc''.trans hc'⟩
        · obtain ⟨events, hext, he⟩ := umlExternalMove_event (hπ'.2 (b k + d)) hstep
          rw [he]
          exact ⟨sim6External_event hs' hext, hc'⟩
  -- The segment for block k from σ' with the configuration of σ, where σ'
  -- has no dead input in a stable configuration.
  have hfrom : ∀ k (σ σ' : Valuation), Sim6External chart (π' (b k)) σ' ->
      σ'.config = σ.config ->
      (∀ x ∈ σ'.input, Dead chart σ'.config x -> ¬ UMLStable chart σ'.config) ->
      ∃ n : Nat, ∃ seg : Nat -> Valuation, 0 < n ∧ seg 0 = σ' ∧
        (∀ o < n, (singleEventExternalSTS chart).next (seg o) (seg (o + 1))) ∧
        (∀ o < n, (seg o).config = σ.config) ∧
        (∀ l, InBlock b k l -> (π' l).config = σ.config) ∧
        Sim6External chart (π' (b (k + 1))) (seg n) := by
    intro k σ σ' hs hc hfl
    have hle := (hg (b k)).1.1
    obtain ⟨hsf, hcf⟩ := hblock k σ' hs hfl (g (b k) - b k) (by omega)
    rw [show b k + (g (b k) - b k) = g (b k) by omega] at hsf hcf
    obtain ⟨n, seg, hn, h0, hmoves, hconf, hsim⟩ :=
      h.segment6External hsf (hg (b k)).1.2.1 (hg (b k)).1.2.2
    refine ⟨n, seg, hn, h0, hmoves, fun o ho => ?_, fun l hl => ?_, by rw [hbS]; exact hsim⟩
    · rw [hconf o ho, hcf, hs.config, hc]
    · have hl1 : b k ≤ l := hl.1
      have hl2 : l < b (k + 1) := hl.2
      rw [hbS] at hl2
      obtain ⟨-, hcl⟩ := hblock k σ' hs hfl (l - b k) (by omega)
      rw [show b k + (l - b k) = l by omega] at hcl
      rw [hcl, hs.config, hc]
  have hseg : ∀ k σ, Sim6External chart (π' (b k)) σ -> ∃ n : Nat, ∃ seg : Nat -> Valuation,
      0 < n ∧ seg 0 = σ ∧ (∀ o < n, (singleEventExternalSTS chart).next (seg o) (seg (o + 1))) ∧
      (∀ o < n, ∀ l, InBlock b k l -> SingleEventUMLRelation chart (seg o) (π' l)) ∧
      Sim6External chart (π' (b (k + 1))) (seg n) ∧ True := by
    intro k σ hs
    have hrel : ∀ (v : Valuation) l, v.config = σ.config -> InBlock b k l ->
        (∀ l, InBlock b k l -> (π' l).config = σ.config) ->
        SingleEventUMLRelation chart v (π' l) := by
      intro v l hv hl hblk s _
      show s ∈ v.config ↔ s ∈ (π' l).config
      rw [hv, hblk l hl]
    by_cases hdrop : ∃ x, σ.input = [x] ∧ Dead chart σ.config x ∧ UMLStable chart σ.config
    · -- seStatemate first takes the empty step on its dead input.
      obtain ⟨x, hx, hxd, hst⟩ := hdrop
      obtain ⟨hconf, legal, normal, -, P, Q, hq, hP, -, hQ⟩ := hs
      have hs0 : Sim6External chart (π' (b k)) ⟨σ.config, []⟩ :=
        ⟨hconf, legal, normal, Or.inl rfl, x :: P, Q, by rw [hq, hx]; rfl,
          fun d hd => (List.mem_cons.mp hd).elim (fun h => h ▸ hxd) (hP d),
          fun _ y hy => absurd hy List.not_mem_nil, hQ⟩
      obtain ⟨n, seg, hn, h0, hmoves, hconf', hblk, hsim⟩ :=
        hfrom k σ ⟨σ.config, []⟩ hs0 rfl fun _ hy => absurd hy List.not_mem_nil
      have hflush : (singleEventExternalSTS chart).next σ ⟨σ.config, []⟩ := by
        have hun : ¬ StatemateStable chart σ := fun hs' => List.cons_ne_nil x [] (hx ▸ hs'.1)
        have hstep : IsStep chart SemanticsVariant.statemate σ.config σ.input [] := by
          rw [hx]
          exact isStep_nil_of_not_enabled (not_enabled_of_dead hst hxd)
        have hnext : statemateNext chart σ [] = ⟨σ.config, []⟩ := by
          show (⟨nextConfig chart.root σ.config [], generatedEvents []⟩ : Valuation) = _
          rw [nextConfig_nil normal]
          rfl
        exact ⟨hnext ▸ SingleEventMove.step σ [] hun hstep, fun hs' => absurd hs' hun⟩
      refine ⟨n + 1, consSeg σ seg, by omega, rfl, fun o ho => ?_, fun o ho l hl => ?_, hsim,
        trivial⟩
      · cases o with
        | zero =>
            show (singleEventExternalSTS chart).next σ (seg 0)
            rw [h0]
            exact hflush
        | succ o => exact hmoves o (by omega)
      · cases o with
        | zero => exact hrel σ l rfl hl hblk
        | succ o => exact hrel (seg o) l (hconf' o (by omega)) hl hblk
    · have hfl : ∀ x ∈ σ.input, Dead chart σ.config x -> ¬ UMLStable chart σ.config := by
        intro x hx hxd hst
        rcases hs.input with hI | ⟨y, hI, -⟩
        · rw [hI] at hx
          exact absurd hx List.not_mem_nil
        · rw [hI, List.mem_singleton] at hx
          exact hdrop ⟨x, by rw [hI, hx], hxd, hst⟩
      obtain ⟨n, seg, hn, h0, hmoves, hconf', hblk, hsim⟩ := hfrom k σ σ hs rfl hfl
      exact ⟨n, seg, hn, h0, hmoves, fun o ho l hl => hrel (seg o) l (hconf' o ho) hl hblk, hsim,
        trivial⟩
  have h0 : π' 0 = ⟨chart.root.initialConfiguration, []⟩ := hπ'.1
  have hinit : Sim6External chart (π' (b 0)) ⟨chart.root.initialConfiguration, []⟩ := by
    rw [hb0, h0]
    exact ⟨rfl, legal_initialConfiguration sc.unique sc.orDefaults sc.leaves,
      normalized_initialConfiguration _, Or.inl rfl, [], [], rfl,
      fun _ hd => absurd hd List.not_mem_nil, fun hne => absurd rfl hne,
      fun _ he => absurd he List.not_mem_nil⟩
  obtain ⟨π, hπ0, hπnext, hst, -⟩ := exists_stutteringPath
    (next := (singleEventExternalSTS chart).next) (R := fun u σ => SingleEventUMLRelation chart σ u)
    (Sim := fun k σ => Sim6External chart (π' (b k)) σ) (G := fun _ _ _ => True) (π := π') hb
    hseg hinit
  exact ⟨π, ⟨hπ0, hπnext⟩, stutteringEquivalent_symm hst⟩

-- theorem6External for charts without completion transitions, which make
-- C8, C10 and C16 vacuous.
theorem theorem6External_of_c1 :
    ∀ (chart : Chart) (internalPriority : Bool), IsStatechart chart -> C1 chart ->
      C13Paper chart -> C14 chart -> C15Paper chart -> C17Paper internalPriority ->
      ∀ π', IsRun (umlExternalSTS chart internalPriority) π' -> UMLFair chart internalPriority π' ->
        ∃ π, IsRun (singleEventExternalSTS chart) π ∧
          StutteringEquivalent (SingleEventUMLRelation chart) π π' :=
  fun chart p sc c1 c13 c14 c15 c17 =>
    theorem6External chart p sc (fun tc htc _ _ hc => absurd hc (c1 tc htc))
      (fun tc htc _ _ hc => absurd hc (c1 tc htc)) c13 c14 c15
      (fun tc htc _ _ hc => absurd hc (c1 tc htc)) c17

-- Corollary 4 (Sect. 5.5) over fair UML runs.
theorem corollary4Fair : corollary4Fair_statement :=
  corollary4Fair_of_theorems theorem5Fair theorem6Fair

end SC
