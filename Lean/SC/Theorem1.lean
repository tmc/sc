import SC.Coincidence
import SC.HierarchyFacts

namespace SC

-- Theorem 1 (Eshuis 2009, Sect. 5.2) for one reaction to external input.

-- Composing steps.

-- Two steps compose into one when distinct transitions of the two have
-- disjoint scopes. Unlike mem_nextConfig_append, a transition may be in
-- both.
theorem mem_nextConfig_append_of_ne {root : State} {config : List String}
    {first second : List Transition}
    (disjoint : ∀ a ∈ first, ∀ b ∈ second, a ≠ b -> ∀ s, InScope root a s -> ¬ InScope root b s)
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
    · by_cases hex : ∃ b ∈ second, InScope root b s
      · obtain ⟨b, hb, hbs⟩ := hex
        by_cases htb : t = b
        · subst htb
          exact Or.inr ⟨t, hb, hent⟩
        · exact absurd hbs (disjoint t ht b hb htb s (inScope_of_mem_entered hent))
      · exact Or.inl ⟨Or.inr ⟨t, ht, hent⟩, fun b hb hbs => hex ⟨b, hb, hbs⟩⟩
    · exact Or.inr ⟨t, ht, hent⟩

-- Steps taken one after another, whose distinct transitions have
-- disjoint scopes, act as one step.
theorem mem_foldl_nextConfig_flatten {root : State} {s : String} :
    ∀ {config : List String} {steps : List (List Transition)},
      (∀ a ∈ steps.flatten, ∀ b ∈ steps.flatten, a ≠ b -> ∀ s,
        InScope root a s -> ¬ InScope root b s) ->
      (s ∈ steps.foldl (nextConfig root) config ↔ s ∈ nextConfig root config steps.flatten)
  | config, [], _ => by simp [mem_nextConfig]
  | config, step :: rest, disjoint => by
      rw [List.foldl_cons, List.flatten_cons,
        mem_foldl_nextConfig_flatten (fun a ha b hb => disjoint a (by simp [ha]) b (by simp [hb])),
        mem_nextConfig_append_of_ne (fun a ha b hb => disjoint a (by simp [ha]) b (by simp [hb]))]

theorem nextConfig_eq_of_mem_iff {root : State} {config config' : List String}
    {step step' : List Transition}
    (h : ∀ s, s ∈ nextConfig root config step ↔ s ∈ nextConfig root config' step') :
    nextConfig root config step = nextConfig root config' step' := by
  unfold nextConfig
  apply normalizeLabels_congr
  intro s
  have := h s
  simp only [nextConfig, mem_normalizeLabels] at this
  exact this

theorem disjoint_of_consistentStep {root : State} (unique : UniqueLabels root)
    {step : List Transition} (h : ConsistentStep root step) :
    ∀ a ∈ step, ∀ b ∈ step, a ≠ b -> ∀ s, InScope root a s -> ¬ InScope root b s :=
  fun a ha b hb hne _ has hbs => inScope_disjoint unique (h a ha b hb) hne has hbs

-- Superstep decomposition.

-- inputAfter input steps is the input after steps, each step's input
-- being the events the previous step generated (Sect. 3.3).
def inputAfter (input : List String) : List (List Transition) -> List String
  | [] => input
  | step :: steps => inputAfter (generatedEvents step) steps

theorem inputAfter_append_singleton (input : List String) :
    ∀ (pre : List (List Transition)) (step : List Transition),
      inputAfter input (pre ++ [step]) = generatedEvents step
  | [], _ => rfl
  | p :: pre, step => inputAfter_append_singleton (generatedEvents p) pre step

-- A superstep is a sequence of steps, each taken from the configuration
-- the previous ones reach, on the events the previous one generated.
theorem statemateSuperstep_decompose {chart : Chart} :
    ∀ {v v' : Valuation} {steps : List (List Transition)},
      StatemateSuperstep chart v steps v' ->
      v'.config = steps.foldl (nextConfig chart.root) v.config ∧
        v'.input = inputAfter v.input steps ∧
        ∀ pre step post, steps = pre ++ step :: post ->
          IsStep chart SemanticsVariant.statemate (pre.foldl (nextConfig chart.root) v.config)
            (inputAfter v.input pre) step := by
  intro v v' steps h
  induction h with
  | stable v _ =>
      refine ⟨rfl, rfl, ?_⟩
      intro pre step post heq
      simp at heq
  | step v step steps v' _ hstep _ ih =>
      obtain ⟨hcfg, hinp, hsteps⟩ := ih
      refine ⟨hcfg, hinp, ?_⟩
      intro pre st post heq
      cases pre with
      | nil =>
          simp only [List.nil_append, List.cons.injEq] at heq
          obtain ⟨rfl, rfl⟩ := heq
          exact hstep
      | cons p pre =>
          simp only [List.cons_append, List.cons.injEq] at heq
          obtain ⟨rfl, rfl⟩ := heq
          exact hsteps pre st post rfl

-- The hypotheses of Theorem 1 for one reaction to external input.
structure Theorem1Hypotheses (chart : Chart) (config input : List String) : Prop where
  sc : IsStatechart chart
  c1 : C1 chart
  c2 : C2 chart
  c3 : C3 chart
  c5 : C5 chart
  c6 : C6Strict chart
  legal : LegalConfiguration chart.root config
  external : ∀ e ∈ input, e ∉ internalEvents chart

section
variable {chart : Chart} {config input : List String}

theorem Theorem1Hypotheses.event (h : Theorem1Hypotheses chart config input) {t : Transition}
    (ht : t ∈ chart.transitions) : ∃ e, t.event = some e := by
  cases he : t.event with
  | none => exact absurd he (h.c1 t ht)
  | some e => exact ⟨e, rfl⟩

theorem Theorem1Hypotheses.hasLabel (h : Theorem1Hypotheses chart config input)
    {t : Transition} (ht : t ∈ chart.transitions) :
    ∀ x ∈ t.sources ++ t.targets, HasLabel chart.root x := by
  intro x hx
  rcases List.mem_append.mp hx with hx | hx
  · exact hasLabel_of_mem_allLabels ((h.sc.sources t ht).2 x hx)
  · exact hasLabel_of_mem_allLabels ((h.sc.targets t ht).2 x hx)

theorem Theorem1Hypotheses.ne_nil (h : Theorem1Hypotheses chart config input)
    {t : Transition} (ht : t ∈ chart.transitions) : t.sources ++ t.targets ≠ [] := by
  intro hnil
  exact (h.sc.sources t ht).1 (List.append_eq_nil_iff.mp hnil).1

theorem Theorem1Hypotheses.inScope (h : Theorem1Hypotheses chart config input)
    {t : Transition} (ht : t ∈ chart.transitions) {s : String} (hs : s ∈ t.sources) :
    InScope chart.root t s :=
  inScope_of_mem (h.ne_nil ht) (h.hasLabel ht) (List.mem_append_left _ hs)

theorem isInternal_of_generated {t u : Transition} {e : String} (hu : u ∈ chart.transitions)
    (he : t.event = some e) (hg : e ∈ u.generated) : IsInternal chart t :=
  ⟨e, he, List.mem_flatMap.mpr ⟨u, hu, hg⟩⟩

theorem not_isExternal_of_isInternal {t : Transition} (hi : IsInternal chart t) :
    ¬ IsExternal chart t := by
  obtain ⟨e, he, hin⟩ := hi
  rintro ⟨e', he', hout⟩
  rw [Option.mem_def] at he he'
  rw [he] at he'
  cases he'
  exact hout hin

theorem Theorem1Hypotheses.isExternal (h : Theorem1Hypotheses chart config input)
    {t : Transition} {e : String} (he : t.event = some e) (hi : e ∈ input) :
    IsExternal chart t :=
  ⟨e, he, h.external e hi⟩

-- An external and an internal transition relevant in a legal
-- configuration are consistent: by C3 they do not conflict, their
-- sources are consistent, so their scopes are not ancestrally related
-- and hence orthogonal.
theorem Theorem1Hypotheses.consistent_external_internal
    (h : Theorem1Hypotheses chart config input) {te ti : Transition}
    (hte : te ∈ chart.transitions) (hti : ti ∈ chart.transitions)
    (ext : IsExternal chart te) (int : IsInternal chart ti)
    (rte : Relevant config te) (rti : Relevant config ti) :
    TransitionsConsistent chart.root te ti := by
  have hne : te ≠ ti := by
    rintro rfl
    exact not_isExternal_of_isInternal int ext
  have hcons : ConsistentSet chart.root (te.sources ++ ti.sources) := by
    intro a ha b hb
    have hmem : ∀ x ∈ te.sources ++ ti.sources, x ∈ config := by
      intro x hx
      rcases List.mem_append.mp hx with hx | hx
      · exact rte x hx
      · exact rti x hx
    exact consistent_of_legal h.sc.unique h.sc.leaves h.legal (hmem a ha) (hmem b hb)
  obtain ⟨sa, hsa⟩ := transitionScope_isSome (h.ne_nil hte) (h.hasLabel hte)
  obtain ⟨sb, hsb⟩ := transitionScope_isSome (h.ne_nil hti) (h.hasLabel hti)
  have hnrel : ¬ AncestrallyRelated chart.root sa sb := fun hrel =>
    h.c3 te hte ti hti ext int ⟨hne, hcons, sa, hsa, sb, hsb, hrel⟩
  obtain ⟨x, hx⟩ := List.exists_mem_of_ne_nil _ (h.sc.sources te hte).1
  obtain ⟨y, hy⟩ := List.exists_mem_of_ne_nil _ (h.sc.sources ti hti).1
  exact transitionsConsistent_of_scopes h.sc.unique hsa hsb hx hy
    (h.hasLabel hte x (List.mem_append_left _ hx)) (h.hasLabel hti y (List.mem_append_left _ hy))
    (consistent_of_legal h.sc.unique h.sc.leaves h.legal (rte x hx) (rti y hy)) hnrel

-- Neither has priority over the other.
theorem Theorem1Hypotheses.not_higherPriority (h : Theorem1Hypotheses chart config input)
    {te ti : Transition} (hte : te ∈ chart.transitions) (hti : ti ∈ chart.transitions)
    (ext : IsExternal chart te) (int : IsInternal chart ti)
    (rte : Relevant config te) (rti : Relevant config ti) :
    ¬ higherPriority chart.root SemanticsVariant.statemate te ti := by
  rintro ⟨sa, hsa, sb, hsb, hanc⟩
  have hne : te ≠ ti := by
    rintro rfl
    exact not_isExternal_of_isInternal int ext
  apply h.c3 te hte ti hti ext int
  refine ⟨hne, ?_, sa, hsa, sb, hsb, Or.inr (Or.inl hanc)⟩
  intro a ha b hb
  have hmem : ∀ x ∈ te.sources ++ ti.sources, x ∈ config := by
    intro x hx
    rcases List.mem_append.mp hx with hx | hx
    · exact rte x hx
    · exact rti x hx
  exact consistent_of_legal h.sc.unique h.sc.leaves h.legal (hmem a ha) (hmem b hb)

-- Transitions triggered by consistent transitions are consistent (C6Strict).
theorem Theorem1Hypotheses.consistent_triggered (h : Theorem1Hypotheses chart config input)
    {t1 t2 t1' t2' : Transition} (h1 : t1 ∈ chart.transitions) (h2 : t2 ∈ chart.transitions)
    (h1' : t1' ∈ chart.transitions) (h2' : t2' ∈ chart.transitions)
    (hc : TransitionsConsistent chart.root t1 t2) (ht1 : Triggers t1 t1') (ht2 : Triggers t2 t2') :
    TransitionsConsistent chart.root t1' t2' :=
  h.c6 t1 h1 t2 h2 hc t1' h1' t2' h2' ht1 ht2

-- Direction (ii): the transitions of a Statemate reaction form one
-- fixpoint step.

-- TakenInvariant chart config input taken: the transitions taken so far
-- are relevant in config and pairwise consistent, and each is external
-- and triggered by the input, or internal and triggered by one of them.
structure TakenInvariant (chart : Chart) (config input : List String) (taken : List Transition) :
    Prop where
  mem : ∀ t ∈ taken, t ∈ chart.transitions
  relevant : ∀ t ∈ taken, Relevant config t
  consistent : ConsistentStep chart.root taken
  cause : ∀ t ∈ taken, (IsExternal chart t ∧ ∀ e ∈ t.event, e ∈ input) ∨
    (IsInternal chart t ∧ ∃ u ∈ taken, Triggers u t)

-- The first step of a reaction keeps the invariant.
theorem Theorem1Hypotheses.takenInvariant_first (h : Theorem1Hypotheses chart config input)
    {step : List Transition} (hstep : IsStep chart SemanticsVariant.statemate config input step) :
    TakenInvariant chart config input step := by
  refine ⟨fun t ht => (hstep.1 t ht).1, fun t ht => (hstep.1 t ht).2.1, hstep.2.1, ?_⟩
  intro t ht
  obtain ⟨e, he⟩ := h.event (hstep.1 t ht).1
  exact Or.inl ⟨h.isExternal he ((hstep.1 t ht).2.2 e he), (hstep.1 t ht).2.2⟩

-- A later step keeps it. Its transitions are internal, triggered by the
-- previous step. They are consistent with the internal transitions
-- taken before by C6Strict. Their sources are in config: a source
-- entered by an earlier external transition would contradict C5, and
-- one entered by an earlier internal transition lies in two disjoint
-- scopes unless that transition is the same one. They are then
-- consistent with the external transitions by C3.
theorem Theorem1Hypotheses.takenInvariant_next (h : Theorem1Hypotheses chart config input)
    {pre : List (List Transition)} {last step : List Transition}
    (inv : TakenInvariant chart config input (pre ++ [last]).flatten)
    (hstep : IsStep chart SemanticsVariant.statemate
      ((pre ++ [last]).foldl (nextConfig chart.root) config)
      (inputAfter input (pre ++ [last])) step) :
    TakenInvariant chart config input ((pre ++ [last]).flatten ++ step) := by
  have hmemSt : ∀ t ∈ step, t ∈ chart.transitions := fun t ht => (hstep.1 t ht).1
  have hinp := inputAfter_append_singleton input pre last
  have hnew : ∀ t ∈ step, IsInternal chart t ∧ ∃ u ∈ (pre ++ [last]).flatten, Triggers u t := by
    intro t ht
    obtain ⟨e, he⟩ := h.event (hmemSt t ht)
    have hin : e ∈ generatedEvents last := hinp ▸ (hstep.1 t ht).2.2 e he
    obtain ⟨u, hu, hg⟩ := mem_generatedEvents.mp hin
    have huL : u ∈ (pre ++ [last]).flatten := by simp [hu]
    exact ⟨isInternal_of_generated (inv.mem u huL) he hg, u, huL, ⟨e, he, hg⟩⟩
  have hint : ∀ t ∈ step, ∀ w ∈ (pre ++ [last]).flatten,
      (∃ u ∈ (pre ++ [last]).flatten, Triggers u w) -> TransitionsConsistent chart.root t w := by
    intro t ht w hw ⟨w', hw', hw't⟩
    obtain ⟨_, u, hu, hut⟩ := hnew t ht
    exact h.consistent_triggered (inv.mem u hu) (inv.mem w' hw') (hmemSt t ht) (inv.mem w hw)
      (inv.consistent u hu w' hw') hut hw't
  have hrel : ∀ t ∈ step, Relevant config t := by
    intro t ht s hs
    rcases mem_foldl_nextConfig.mp ((hstep.1 t ht).2.1 s hs) with
      ⟨hin, _⟩ | ⟨pre1, step1, post1, hL, ⟨t'', ht'', hent⟩, _⟩
    · exact hin
    · have ht''L : t'' ∈ (pre ++ [last]).flatten :=
        List.mem_flatten.mpr ⟨step1, by rw [hL]; simp, ht''⟩
      obtain ⟨hint_t, u, hu, hut⟩ := hnew t ht
      rcases inv.cause t'' ht''L with ⟨hext, _⟩ | ⟨_, hcause⟩
      · exact absurd (inv.consistent u hu t'' ht''L)
          (h.c5 t (hmemSt t ht) t'' (inv.mem t'' ht''L) u (inv.mem u hu) hint_t hext
            ⟨s, hs, hent⟩ hut)
      · by_cases heq : t'' = t
        · subst heq
          exact inv.relevant t'' ht''L s hs
        · exact (inScope_disjoint h.sc.unique
            (transitionsConsistent_symmetric (hint t ht t'' ht''L hcause)) heq
            (inScope_of_mem_entered hent) (h.inScope (hmemSt t ht) hs)).elim
  have hcons : ∀ t ∈ step, ∀ w ∈ (pre ++ [last]).flatten, TransitionsConsistent chart.root t w := by
    intro t ht w hw
    rcases inv.cause w hw with ⟨hext, _⟩ | ⟨_, hcause⟩
    · exact transitionsConsistent_symmetric (h.consistent_external_internal (inv.mem w hw)
        (hmemSt t ht) hext (hnew t ht).1 (inv.relevant w hw) (hrel t ht))
    · exact hint t ht w hw hcause
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro t ht
    rcases List.mem_append.mp ht with ht | ht
    · exact inv.mem t ht
    · exact hmemSt t ht
  · intro t ht
    rcases List.mem_append.mp ht with ht | ht
    · exact inv.relevant t ht
    · exact hrel t ht
  · intro a ha b hb
    rcases List.mem_append.mp ha with ha | ha <;> rcases List.mem_append.mp hb with hb | hb
    · exact inv.consistent a ha b hb
    · exact transitionsConsistent_symmetric (hcons b hb a ha)
    · exact hcons a ha b hb
    · exact hstep.2.1 a ha b hb
  · intro t ht
    rcases List.mem_append.mp ht with ht | ht
    · rcases inv.cause t ht with h1 | ⟨hi, u, hu, hut⟩
      · exact Or.inl h1
      · exact Or.inr ⟨hi, u, List.mem_append_left _ hu, hut⟩
    · obtain ⟨hi, u, hu, hut⟩ := hnew t ht
      exact Or.inr ⟨hi, u, List.mem_append_left _ hu, hut⟩

theorem Theorem1Hypotheses.takenInvariant (h : Theorem1Hypotheses chart config input)
    {steps : List (List Transition)}
    (hsteps : ∀ pre step post, steps = pre ++ step :: post ->
      IsStep chart SemanticsVariant.statemate (pre.foldl (nextConfig chart.root) config)
        (inputAfter input pre) step) :
    ∀ (k : Nat) (pre post : List (List Transition)), pre.length = k -> steps = pre ++ post ->
      TakenInvariant chart config input pre.flatten := by
  intro k
  induction k with
  | zero =>
      intro pre post hlen _
      rw [List.length_eq_zero_iff.mp hlen]
      exact ⟨by simp, by simp, by simp [ConsistentStep], by simp⟩
  | succ k ih =>
      intro pre post hlen hsplit
      rcases List.eq_nil_or_concat pre with rfl | ⟨q, st, rfl⟩
      · simp at hlen
      rw [List.concat_eq_append] at hlen hsplit ⊢
      have hsplit' : steps = q ++ st :: post := by simp [hsplit]
      have invq := ih q (st :: post) (by simp at hlen; omega) hsplit'
      have hstep := hsteps q st post hsplit'
      rw [List.flatten_append, List.flatten_singleton]
      rcases List.eq_nil_or_concat q with rfl | ⟨q', last, rfl⟩
      · simpa using h.takenInvariant_first hstep
      · rw [List.concat_eq_append] at invq hstep ⊢
        exact h.takenInvariant_next invq hstep

-- Theorem 1(ii) for one reaction to external input.
theorem Theorem1Hypotheses.fixpointOutcome_of_statemateOutcome
    (h : Theorem1Hypotheses chart config input) (hinput : input ≠ []) {config' : List String}
    (hsm : StatemateOutcome chart config input config') :
    FixpointOutcome chart config input config' := by
  obtain ⟨sts, hss⟩ := hsm
  obtain ⟨hcfg, hinp, hsteps⟩ := statemateSuperstep_decompose hss
  simp only at hcfg hinp hsteps
  have inv := h.takenInvariant hsteps sts.length sts [] rfl (by simp)
  have hne : sts ≠ [] := by
    rintro rfl
    exact hinput hinp.symm
  obtain ⟨St1, rest, hsts⟩ : ∃ St1 rest, sts = St1 :: rest := by
    cases sts with
    | nil => exact absurd rfl hne
    | cons St1 rest => exact ⟨St1, rest, rfl⟩
  have hfirst := hsteps [] St1 rest (by simp [hsts])
  have hwhere : ∀ t ∈ sts.flatten, ∃ pre St post, sts = pre ++ St :: post ∧ t ∈ St := by
    intro t ht
    obtain ⟨St, hSt, htSt⟩ := List.mem_flatten.mp ht
    obtain ⟨pre, post, hsplit⟩ := List.append_of_mem hSt
    exact ⟨pre, St, post, hsplit, htSt⟩
  have hinU : ∀ St ∈ sts, ∀ t ∈ St, t ∈ sts.flatten :=
    fun St hSt t ht => List.mem_flatten.mpr ⟨St, hSt, ht⟩
  -- Transitions taken after the first step are internal.
  have hlater : ∀ pre St post, sts = pre ++ St :: post -> pre ≠ [] -> ∀ t ∈ St,
      IsInternal chart t := by
    intro pre St post hsplit hpre t ht
    rcases List.eq_nil_or_concat pre with rfl | ⟨q, last, rfl⟩
    · exact absurd rfl hpre
    rw [List.concat_eq_append] at hsplit
    have hstep := hsteps (q ++ [last]) St post hsplit
    obtain ⟨e, he⟩ := h.event (hstep.1 t ht).1
    have hin : e ∈ generatedEvents last :=
      inputAfter_append_singleton input q last ▸ (hstep.1 t ht).2.2 e he
    obtain ⟨u, hu, hg⟩ := mem_generatedEvents.mp hin
    exact isInternal_of_generated (inv.mem u (hinU last (by rw [hsplit]; simp) u hu)) he hg
  -- No enabled transition outside U is consistent with U: it would be
  -- enabled in the first step or in the step after the one generating
  -- its trigger.
  have hmax : ∀ t' ∈ chart.transitions, Enabled chart config (input ++ generatedEvents sts.flatten) t' ->
      t' ∉ sts.flatten -> ConsistentStep chart.root (t' :: sts.flatten) -> False := by
    intro t' ht' hen hnot hc
    have hsub : ∀ St ∈ sts, ConsistentStep chart.root (t' :: St) := by
      intro St hSt a ha b hb
      have hsub' : ∀ x ∈ t' :: St, x ∈ t' :: sts.flatten := by
        intro x hx
        rcases List.mem_cons.mp hx with rfl | hx
        · exact List.mem_cons_self
        · exact List.mem_cons_of_mem _ (hinU St hSt x hx)
      exact hc a (hsub' a ha) b (hsub' b hb)
    obtain ⟨e, he⟩ := h.event ht'
    rcases List.mem_append.mp (hen.2.2 e he) with hi | hg
    · have hen1 : Enabled chart config input t' := by
        refine ⟨ht', hen.2.1, fun e' he' => ?_⟩
        rw [Option.mem_def, he] at he'
        cases he'
        exact hi
      have hSt1 : St1 ∈ sts := by simp [hsts]
      exact hfirst.2.2.1 t' ht' hen1 (fun h1 => hnot (hinU St1 hSt1 t' h1)) (hsub St1 hSt1)
    · obtain ⟨v, hv, hgv⟩ := mem_generatedEvents.mp hg
      obtain ⟨pre, Stj, post, hsplit, hvj⟩ := hwhere v hv
      have hgj : e ∈ generatedEvents Stj := mem_generatedEvents.mpr ⟨v, hvj, hgv⟩
      cases post with
      | nil =>
          have : inputAfter input sts = generatedEvents Stj := by
            rw [hsplit]
            exact inputAfter_append_singleton input pre Stj
          rw [← hinp] at this
          rw [← this] at hgj
          simp at hgj
      | cons St' post' =>
          have hsplit' : sts = (pre ++ [Stj]) ++ St' :: post' := by simp [hsplit]
          have hstep' := hsteps (pre ++ [Stj]) St' post' hsplit'
          have hsubset : ∀ St ∈ pre ++ [Stj], St ∈ sts := by
            intro St hSt
            rw [hsplit']
            exact List.mem_append_left _ hSt
          have hSt' : St' ∈ sts := by rw [hsplit']; simp
          have hen' : Enabled chart ((pre ++ [Stj]).foldl (nextConfig chart.root) config)
              (inputAfter input (pre ++ [Stj])) t' := by
            refine ⟨ht', ?_, ?_⟩
            · intro s hs
              apply mem_foldl_nextConfig.mpr
              refine Or.inl ⟨hen.2.1 s hs, ?_⟩
              intro step hstepmem u hu hus
              have huU := hinU step (hsubset step hstepmem) u hu
              have hne : u ≠ t' := fun heq => hnot (heq ▸ huU)
              exact inScope_disjoint h.sc.unique (hc u (List.mem_cons_of_mem _ huU) t'
                List.mem_cons_self) hne hus (h.inScope ht' hs)
            · intro e' he'
              rw [Option.mem_def, he] at he'
              cases he'
              rw [inputAfter_append_singleton]
              exact hgj
          exact hstep'.2.2.1 t' ht' hen' (fun h1 => hnot (hinU St' hSt' t' h1)) (hsub St' hSt')
  have hprio : ValidPriority chart SemanticsVariant.fixpoint config
      (input ++ generatedEvents sts.flatten) sts.flatten := by
    intro t ht t' ht' hen hnot
    obtain ⟨e, he⟩ := h.event ht'
    rcases List.mem_append.mp (hen.2.2 e he) with hi | hg
    · have hext' := h.isExternal he hi
      rcases inv.cause t ht with ⟨hext, _⟩ | ⟨hint, _⟩
      · obtain ⟨pre, St, post, hsplit, htSt⟩ := hwhere t ht
        cases pre with
        | nil =>
            have hstep := hsteps [] St post hsplit
            have hen1 : Enabled chart config input t' := by
              refine ⟨ht', hen.2.1, fun e' he' => ?_⟩
              rw [Option.mem_def, he] at he'
              cases he'
              exact hi
            exact hstep.2.2.2 t htSt t' ht' hen1
              (fun h1 => hnot (hinU St (by rw [hsplit]; simp) t' h1))
        | cons P pre' =>
            exact absurd hext (not_isExternal_of_isInternal
              (hlater (P :: pre') St post hsplit (by simp) t htSt))
      · exact h.not_higherPriority ht' (inv.mem t ht) hext' hint hen.2.1 (inv.relevant t ht)
    · exfalso
      apply hmax t' ht' hen hnot
      obtain ⟨v, hv, hgv⟩ := mem_generatedEvents.mp hg
      have hint' := isInternal_of_generated (inv.mem v hv) he hgv
      have hw : ∀ w ∈ sts.flatten, TransitionsConsistent chart.root t' w := by
        intro w hw
        rcases inv.cause w hw with ⟨hext, _⟩ | ⟨_, w', hw', hw'w⟩
        · exact transitionsConsistent_symmetric (h.consistent_external_internal (inv.mem w hw) ht'
            hext hint' (inv.relevant w hw) hen.2.1)
        · exact h.consistent_triggered (inv.mem v hv) (inv.mem w' hw') ht' (inv.mem w hw)
            (inv.consistent v hv w' hw') ⟨e, he, hgv⟩ hw'w
      intro a ha b hb
      rcases List.mem_cons.mp ha with rfl | ha' <;> rcases List.mem_cons.mp hb with rfl | hb'
      · exact Or.inl rfl
      · exact hw b hb'
      · exact transitionsConsistent_symmetric (hw a ha')
      · exact inv.consistent a ha' b hb'
  have hen : ∀ t ∈ sts.flatten, Enabled chart config (input ++ generatedEvents sts.flatten) t := by
    intro t ht
    refine ⟨inv.mem t ht, inv.relevant t ht, fun e he => ?_⟩
    rcases inv.cause t ht with ⟨_, hi⟩ | ⟨_, u, hu, e', he', hg⟩
    · exact List.mem_append_left _ (hi e he)
    · rw [Option.mem_def] at he he'
      rw [he] at he'
      cases he'
      exact List.mem_append_right _ (mem_generatedEvents.mpr ⟨u, hu, hg⟩)
  refine ⟨sts.flatten, hinput, ⟨hen, inv.consistent, fun t ht hen' hnot hc => hmax t ht hen' hnot hc,
    hprio⟩, ?_⟩
  obtain ⟨init, last, hil⟩ : ∃ init last, sts = init ++ [last] := by
    rcases List.eq_nil_or_concat sts with h | ⟨init, last, h⟩
    · exact absurd h hne
    · exact ⟨init, last, by simp [h]⟩
  have hlast : sts.foldl (nextConfig chart.root) config =
      nextConfig chart.root (init.foldl (nextConfig chart.root) config) last := by
    rw [hil]
    simp
  rw [hcfg, hlast]
  apply nextConfig_eq_of_mem_iff
  intro s
  rw [← hlast]
  exact mem_foldl_nextConfig_flatten (disjoint_of_consistentStep h.sc.unique inv.consistent)

end

-- Direction (i): a fixpoint step taken in layers, each layer the
-- transitions the previous one triggers, is a Statemate reaction.

-- layer chart step v lists the transitions of step enabled in v.
def layer (chart : Chart) (step : List Transition) (v : Valuation) : List Transition :=
  step.filter (fun t => decide (Enabled chart v.config v.input t))

-- layerValuation chart step v n is the valuation after taking n layers
-- of step from v as Statemate steps.
def layerValuation (chart : Chart) (step : List Transition) (v : Valuation) : Nat -> Valuation
  | 0 => v
  | n + 1 => statemateNext chart (layerValuation chart step v n)
      (layer chart step (layerValuation chart step v n))

def layerAt (chart : Chart) (step : List Transition) (v : Valuation) (n : Nat) : List Transition :=
  layer chart step (layerValuation chart step v n)

theorem mem_layer {chart : Chart} {step : List Transition} {v : Valuation} {t : Transition} :
    t ∈ layer chart step v ↔ t ∈ step ∧ Enabled chart v.config v.input t := by
  simp [layer]

-- triggerDepth chart t counts the transitions that indirectly trigger t.
def triggerDepth (chart : Chart) (t : Transition) : Nat :=
  (chart.transitions.filter (fun u => decide (TriggersPlus chart u t))).length

-- By C2 a transition's triggers are fewer than those of a transition it
-- triggers.
theorem triggerDepth_lt {chart : Chart} (c2 : C2 chart) {v t : Transition}
    (hv : v ∈ chart.transitions) (ht : t ∈ chart.transitions) (hvt : Triggers v t) :
    triggerDepth chart v < triggerDepth chart t := by
  have hstep : triggersIn chart v t = true := decide_eq_true ⟨ht, hvt⟩
  apply filter_length_lt
  · intro x _ hx
    have hxv : TriggersPlus chart x v := of_decide_eq_true hx
    exact decide_eq_true (show TriggersPlus chart x t from Relation.TransGen.tail hxv hstep)
  · exact ⟨v, hv, decide_eq_true (show TriggersPlus chart v t from Relation.TransGen.single hstep),
      decide_eq_false (c2 v hv)⟩

theorem triggerDepth_le (chart : Chart) (t : Transition) :
    triggerDepth chart t ≤ chart.transitions.length :=
  List.length_filter_le _ _

section
variable {chart : Chart} {config input : List String} {step : List Transition}

-- The transitions of a fixpoint step are external and triggered by the
-- input, or internal and triggered by the step.
theorem Theorem1Hypotheses.cause (h : Theorem1Hypotheses chart config input)
    (hfp : IsStep chart SemanticsVariant.fixpoint config (input ++ generatedEvents step) step)
    {t : Transition} (ht : t ∈ step) :
    (IsExternal chart t ∧ ∀ e ∈ t.event, e ∈ input) ∨
      (IsInternal chart t ∧ ∃ u ∈ step, Triggers u t) := by
  have hen := hfp.1 t ht
  obtain ⟨e, he⟩ := h.event hen.1
  rcases List.mem_append.mp (hen.2.2 e he) with hi | hg
  · refine Or.inl ⟨h.isExternal he hi, fun e' he' => ?_⟩
    rw [Option.mem_def, he] at he'
    cases he'
    exact hi
  · obtain ⟨u, hu, hgu⟩ := mem_generatedEvents.mp hg
    exact Or.inr ⟨isInternal_of_generated (hfp.1 u hu).1 he hgu, u, hu, ⟨e, he, hgu⟩⟩

-- An internal transition outside the fixpoint step, relevant in config
-- and triggered by the step, is consistent with the step (C3, C6Strict)
-- and enabled, contradicting maximality.
theorem Theorem1Hypotheses.no_triggered_outside (h : Theorem1Hypotheses chart config input)
    (hfp : IsStep chart SemanticsVariant.fixpoint config (input ++ generatedEvents step) step)
    {t' v : Transition} (ht' : t' ∈ chart.transitions) (hrel : Relevant config t')
    (hv : v ∈ step) (hvt : Triggers v t') (hnot : t' ∉ step) : False := by
  obtain ⟨e, he, hg⟩ := hvt
  have hint := isInternal_of_generated (hfp.1 v hv).1 (Option.mem_def.mp he) hg
  have hen : Enabled chart config (input ++ generatedEvents step) t' := by
    refine ⟨ht', hrel, fun e' he' => ?_⟩
    rw [Option.mem_def] at he he'
    rw [he] at he'
    cases he'
    exact List.mem_append_right _ (mem_generatedEvents.mpr ⟨v, hv, hg⟩)
  apply hfp.2.2.1 t' ht' hen hnot
  have hw : ∀ w ∈ step, TransitionsConsistent chart.root t' w := by
    intro w hw
    rcases h.cause hfp hw with ⟨hext, _⟩ | ⟨_, w', hw', hw'w⟩
    · exact transitionsConsistent_symmetric (h.consistent_external_internal (hfp.1 w hw).1 ht'
        hext hint (hfp.1 w hw).2.1 hrel)
    · exact h.consistent_triggered (hfp.1 v hv).1 (hfp.1 w' hw').1 ht' (hfp.1 w hw).1
        (hfp.2.1 v hv w' hw') ⟨e, he, hg⟩ hw'w
  intro a ha b hb
  rcases List.mem_cons.mp ha with rfl | ha' <;> rcases List.mem_cons.mp hb with rfl | hb'
  · exact Or.inl rfl
  · exact hw b hb'
  · exact transitionsConsistent_symmetric (hw a ha')
  · exact hfp.2.1 a ha' b hb'

theorem layerAt_subset {v : Valuation} {n : Nat} {t : Transition}
    (ht : t ∈ layerAt chart step v n) : t ∈ step :=
  (mem_layer.mp ht).1

-- A state active after n layers was active in config or entered by one.
theorem mem_layerValuation {s : String} :
    ∀ n, s ∈ (layerValuation chart step ⟨config, input⟩ n).config ->
      s ∈ config ∨ ∃ m < n, ∃ u ∈ layerAt chart step ⟨config, input⟩ m, s ∈ entered chart.root u
  | 0, hs => Or.inl hs
  | n + 1, hs => by
      rcases mem_nextConfig.mp hs with ⟨hs, _⟩ | ⟨u, hu, hent⟩
      · rcases mem_layerValuation n hs with h | ⟨m, hm, u, hu, hent⟩
        · exact Or.inl h
        · exact Or.inr ⟨m, by omega, u, hu, hent⟩
      · exact Or.inr ⟨n, by omega, u, hu, hent⟩

-- A state of config that no layer leaves stays active.
theorem mem_layerValuation_of_stays {s : String} (hs : s ∈ config) :
    ∀ n, (∀ m < n, ∀ u ∈ layerAt chart step ⟨config, input⟩ m, ¬ InScope chart.root u s) ->
      s ∈ (layerValuation chart step ⟨config, input⟩ n).config
  | 0, _ => hs
  | n + 1, hout => by
      apply mem_nextConfig.mpr
      exact Or.inl ⟨mem_layerValuation_of_stays hs n (fun m hm => hout m (by omega)),
        hout n (by omega)⟩

-- Layer n + 1 is triggered by layer n.
theorem Theorem1Hypotheses.layer_triggered (h : Theorem1Hypotheses chart config input)
    {n : Nat} {t : Transition} (ht : t ∈ layerAt chart step ⟨config, input⟩ (n + 1)) :
    ∃ v ∈ layerAt chart step ⟨config, input⟩ n, Triggers v t := by
  have hen := (mem_layer.mp ht).2
  obtain ⟨e, he⟩ := h.event hen.1
  obtain ⟨v, hv, hg⟩ := mem_generatedEvents.mp (hen.2.2 e he)
  exact ⟨v, hv, ⟨e, he, hg⟩⟩

-- A transition enabled after the first layer is in the fixpoint step.
-- Otherwise it is internal and triggered by the step, and its sources
-- are in config: one entered by an external transition of the step
-- contradicts C5, and one entered by an internal transition lies in two
-- disjoint scopes.
theorem Theorem1Hypotheses.mem_of_enabled_later (h : Theorem1Hypotheses chart config input)
    (hfp : IsStep chart SemanticsVariant.fixpoint config (input ++ generatedEvents step) step)
    {n : Nat} {t' : Transition} (ht' : t' ∈ chart.transitions)
    (hen : Enabled chart (layerValuation chart step ⟨config, input⟩ (n + 1)).config
      (layerValuation chart step ⟨config, input⟩ (n + 1)).input t') : t' ∈ step := by
  apply Classical.byContradiction
  intro hnot
  obtain ⟨e, he⟩ := h.event ht'
  obtain ⟨v, hv, hg⟩ := mem_generatedEvents.mp (hen.2.2 e he)
  have hvS := layerAt_subset hv
  have hvt : Triggers v t' := ⟨e, he, hg⟩
  have hint := isInternal_of_generated (hfp.1 v hvS).1 he hg
  have hrel : Relevant config t' := by
    intro s hs
    rcases mem_layerValuation (n + 1) (hen.2.1 s hs) with hin | ⟨m, _, u, hu, hent⟩
    · exact hin
    · have huS := layerAt_subset hu
      rcases h.cause hfp huS with ⟨hext, _⟩ | ⟨_, w, hw, hwu⟩
      · exact absurd (hfp.2.1 v hvS u huS)
          (h.c5 t' ht' u (hfp.1 u huS).1 v (hfp.1 v hvS).1 hint hext ⟨s, hs, hent⟩ hvt)
      · have hc := h.consistent_triggered (hfp.1 w hw).1 (hfp.1 v hvS).1 (hfp.1 u huS).1 ht'
          (hfp.2.1 w hw v hvS) hwu hvt
        have hne : u ≠ t' := fun heq => hnot (heq ▸ huS)
        exact (inScope_disjoint h.sc.unique hc hne (inScope_of_mem_entered hent)
          (h.inScope ht' hs)).elim
  exact h.no_triggered_outside hfp ht' hrel hvS hvt hnot

-- Each layer is a Statemate step.
theorem Theorem1Hypotheses.layer_isStep (h : Theorem1Hypotheses chart config input)
    (hfp : IsStep chart SemanticsVariant.fixpoint config (input ++ generatedEvents step) step)
    (n : Nat) :
    IsStep chart SemanticsVariant.statemate (layerValuation chart step ⟨config, input⟩ n).config
      (layerValuation chart step ⟨config, input⟩ n).input (layerAt chart step ⟨config, input⟩ n) := by
  have hnotStep : ∀ t' ∈ chart.transitions,
      Enabled chart (layerValuation chart step ⟨config, input⟩ n).config
        (layerValuation chart step ⟨config, input⟩ n).input t' ->
      t' ∉ layerAt chart step ⟨config, input⟩ n -> t' ∉ step := by
    intro t' _ hen hnot hS
    exact hnot (mem_layer.mpr ⟨hS, hen⟩)
  -- At the first layer an enabled transition is enabled for the fixpoint step.
  have hfirst : ∀ t', Enabled chart config input t' ->
      Enabled chart config (input ++ generatedEvents step) t' :=
    fun t' hen => ⟨hen.1, hen.2.1, fun e he => List.mem_append_left _ (hen.2.2 e he)⟩
  refine ⟨fun t ht => (mem_layer.mp ht).2, ?_, ?_, ?_⟩
  · intro a ha b hb
    exact hfp.2.1 a (layerAt_subset ha) b (layerAt_subset hb)
  · intro t' ht' hen hnot hc
    have hnS := hnotStep t' ht' hen hnot
    cases n with
    | succ n => exact hnS (h.mem_of_enabled_later hfp ht' hen)
    | zero =>
        apply hfp.2.2.1 t' ht' (hfirst t' hen) hnS
        obtain ⟨e, he⟩ := h.event ht'
        have hext := h.isExternal he (hen.2.2 e he)
        have hw : ∀ w ∈ step, TransitionsConsistent chart.root t' w := by
          intro w hw
          by_cases hwl : w ∈ layerAt chart step ⟨config, input⟩ 0
          · exact hc t' List.mem_cons_self w (List.mem_cons_of_mem _ hwl)
          · rcases h.cause hfp hw with ⟨_, hwi⟩ | ⟨hint, _⟩
            · exact absurd (mem_layer.mpr ⟨hw, (hfp.1 w hw).1, (hfp.1 w hw).2.1, hwi⟩) hwl
            · exact h.consistent_external_internal ht' (hfp.1 w hw).1 hext hint hen.2.1
                (hfp.1 w hw).2.1
        intro a ha b hb
        rcases List.mem_cons.mp ha with rfl | ha' <;> rcases List.mem_cons.mp hb with rfl | hb'
        · exact Or.inl rfl
        · exact hw b hb'
        · exact transitionsConsistent_symmetric (hw a ha')
        · exact hfp.2.1 a ha' b hb'
  · intro t ht t' ht' hen hnot
    have hnS := hnotStep t' ht' hen hnot
    cases n with
    | succ n => exact absurd (h.mem_of_enabled_later hfp ht' hen) hnS
    | zero => exact hfp.2.2.2 t (layerAt_subset ht) t' ht' (hfirst t' hen) hnS

-- Layer n has transitions only while some trigger chain has length n.
theorem Theorem1Hypotheses.le_triggerDepth (h : Theorem1Hypotheses chart config input) :
    ∀ (n : Nat) {t : Transition}, t ∈ layerAt chart step ⟨config, input⟩ n ->
      n ≤ triggerDepth chart t
  | 0, _, _ => Nat.zero_le _
  | n + 1, _, ht => by
      obtain ⟨v, hv, hvt⟩ := h.layer_triggered ht
      have := h.le_triggerDepth n hv
      have := triggerDepth_lt h.c2 (mem_layer.mp hv).2.1 (mem_layer.mp ht).2.1 hvt
      omega

-- Hence by C2 the layers run out.
theorem Theorem1Hypotheses.input_eventually (h : Theorem1Hypotheses chart config input) :
    (layerValuation chart step ⟨config, input⟩ (chart.transitions.length + 2)).input = [] := by
  have hnil : layerAt chart step ⟨config, input⟩ (chart.transitions.length + 1) = [] := by
    apply List.eq_nil_iff_forall_not_mem.mpr
    intro t ht
    have := h.le_triggerDepth _ ht
    have := triggerDepth_le chart t
    omega
  show generatedEvents (layerAt chart step ⟨config, input⟩ (chart.transitions.length + 1)) = []
  rw [hnil]
  rfl

-- The layers form a superstep from layer k to the first layer m ≥ k
-- with no input.
theorem Theorem1Hypotheses.layers_superstep (h : Theorem1Hypotheses chart config input)
    (hfp : IsStep chart SemanticsVariant.fixpoint config (input ++ generatedEvents step) step) :
    ∀ (d k : Nat), (layerValuation chart step ⟨config, input⟩ (k + d)).input = [] ->
      ∃ steps m, (layerValuation chart step ⟨config, input⟩ m).input = [] ∧
        StatemateSuperstep chart (layerValuation chart step ⟨config, input⟩ k) steps
          (layerValuation chart step ⟨config, input⟩ m) := by
  intro d
  induction d with
  | zero =>
      intro k hk
      exact ⟨[], k, hk, StatemateSuperstep.stable _ ((statemateStable_iff_of_c1 h.c1 _).mpr hk)⟩
  | succ d ih =>
      intro k hk
      by_cases hk' : (layerValuation chart step ⟨config, input⟩ k).input = []
      · exact ⟨[], k, hk', StatemateSuperstep.stable _ ((statemateStable_iff_of_c1 h.c1 _).mpr hk')⟩
      · obtain ⟨steps, m, hm, hss⟩ := ih (k + 1) (by rw [show k + 1 + d = k + (d + 1) by omega]; exact hk)
        exact ⟨layerAt chart step ⟨config, input⟩ k :: steps, m, hm,
          StatemateSuperstep.step _ _ steps _
            (fun hs => hk' ((statemateStable_iff_of_c1 h.c1 _).mp hs))
            (h.layer_isStep hfp k) hss⟩

theorem layerValuation_config (n : Nat) :
    (layerValuation chart step ⟨config, input⟩ n).config =
      ((List.range n).map (layerAt chart step ⟨config, input⟩)).foldl
        (nextConfig chart.root) config := by
  induction n with
  | zero => rfl
  | succ n ih =>
      rw [List.range_succ, List.map_append, List.foldl_append, ← ih]
      rfl

-- Every transition of the fixpoint step is in a layer before the first
-- layer with no input: an external one in the first layer, an internal
-- one in the layer after its trigger's, or in an earlier one if a layer
-- has left its sources, since only the transition itself can.
theorem Theorem1Hypotheses.mem_some_layer (h : Theorem1Hypotheses chart config input)
    (hfp : IsStep chart SemanticsVariant.fixpoint config (input ++ generatedEvents step) step)
    (hinput : input ≠ []) {m : Nat} (hm : (layerValuation chart step ⟨config, input⟩ m).input = []) :
    ∀ (d : Nat) {t : Transition}, t ∈ step -> triggerDepth chart t ≤ d ->
      ∃ j < m, t ∈ layerAt chart step ⟨config, input⟩ j := by
  have hm0 : m ≠ 0 := by
    rintro rfl
    exact hinput hm
  intro d
  induction d with
  | zero =>
      intro t ht hd
      rcases h.cause hfp ht with ⟨_, hi⟩ | ⟨_, v, hv, hvt⟩
      · exact ⟨0, by omega, mem_layer.mpr ⟨ht, (hfp.1 t ht).1, (hfp.1 t ht).2.1, hi⟩⟩
      · have := triggerDepth_lt h.c2 (hfp.1 v hv).1 (hfp.1 t ht).1 hvt
        omega
  | succ d ih =>
      intro t ht hd
      rcases h.cause hfp ht with ⟨_, hi⟩ | ⟨_, v, hv, hvt⟩
      · exact ⟨0, by omega, mem_layer.mpr ⟨ht, (hfp.1 t ht).1, (hfp.1 t ht).2.1, hi⟩⟩
      · have hlt := triggerDepth_lt h.c2 (hfp.1 v hv).1 (hfp.1 t ht).1 hvt
        obtain ⟨j, hj, hvj⟩ := ih hv (by omega)
        obtain ⟨e, he, hg⟩ := hvt
        have hej : e ∈ (layerValuation chart step ⟨config, input⟩ (j + 1)).input :=
          mem_generatedEvents.mpr ⟨v, hvj, hg⟩
        have hj1 : j + 1 < m := by
          rcases Nat.lt_or_ge (j + 1) m with h1 | h1
          · exact h1
          · have : j + 1 = m := by omega
            subst this
            rw [hm] at hej
            simp at hej
        by_cases hleft : ∃ i < j + 1, ∃ u ∈ layerAt chart step ⟨config, input⟩ i,
            ∃ s ∈ t.sources, InScope chart.root u s
        · obtain ⟨i, hi, u, hu, s, hs, hus⟩ := hleft
          have huS := layerAt_subset hu
          by_cases heq : u = t
          · subst heq
            exact ⟨i, by omega, hu⟩
          · exact (inScope_disjoint h.sc.unique (hfp.2.1 u huS t ht) heq hus
              (h.inScope (hfp.1 t ht).1 hs)).elim
        · refine ⟨j + 1, hj1, mem_layer.mpr ⟨ht, (hfp.1 t ht).1, ?_, ?_⟩⟩
          · intro s hs
            exact mem_layerValuation_of_stays ((hfp.1 t ht).2.1 s hs) (j + 1)
              (fun i hi u hu hus => hleft ⟨i, hi, u, hu, s, hs, hus⟩)
          · intro e' he'
            rw [Option.mem_def] at he he'
            rw [he] at he'
            cases he'
            exact hej

-- Theorem 1(i) for one reaction to external input.
theorem Theorem1Hypotheses.statemateOutcome_of_fixpointOutcome
    (h : Theorem1Hypotheses chart config input) (hinput : input ≠ []) {config' : List String}
    (hfpo : FixpointOutcome chart config input config') :
    StatemateOutcome chart config input config' := by
  obtain ⟨step, _, hfp, rfl⟩ := hfpo
  obtain ⟨steps, m, hm, hss⟩ := h.layers_superstep (step := step) hfp
    (chart.transitions.length + 2) 0 (by simpa using h.input_eventually)
  have hm0 : m ≠ 0 := by
    rintro rfl
    exact hinput hm
  have hcfg : (layerValuation chart step ⟨config, input⟩ m).config =
      nextConfig chart.root config step := by
    obtain ⟨m', rfl⟩ : ∃ m', m = m' + 1 := ⟨m - 1, by omega⟩
    apply nextConfig_eq_of_mem_iff
    intro s
    have hdisj : ∀ a ∈ ((List.range (m' + 1)).map (layerAt chart step ⟨config, input⟩)).flatten,
        ∀ b ∈ ((List.range (m' + 1)).map (layerAt chart step ⟨config, input⟩)).flatten, a ≠ b ->
          ∀ s, InScope chart.root a s -> ¬ InScope chart.root b s := by
      intro a ha b hb hne s has hbs
      simp only [List.mem_flatten, List.mem_map] at ha hb
      obtain ⟨_, ⟨i, _, rfl⟩, ha⟩ := ha
      obtain ⟨_, ⟨j, _, rfl⟩, hb⟩ := hb
      exact inScope_disjoint h.sc.unique (hfp.2.1 a (layerAt_subset ha) b (layerAt_subset hb))
        hne has hbs
    have hfold := layerValuation_config (chart := chart) (step := step) (config := config)
      (input := input) (m' + 1)
    show s ∈ (layerValuation chart step ⟨config, input⟩ (m' + 1)).config ↔ _
    rw [hfold, mem_foldl_nextConfig_flatten hdisj]
    apply Iff.of_eq
    congr 1
    apply nextConfig_congr (fun _ => Iff.rfl)
    intro t
    simp only [List.mem_flatten, List.mem_map, List.mem_range]
    constructor
    · rintro ⟨_, ⟨i, _, rfl⟩, ht⟩
      exact layerAt_subset ht
    · intro ht
      obtain ⟨j, hj, htj⟩ := h.mem_some_layer hfp hinput hm _ ht (Nat.le_refl _)
      exact ⟨_, ⟨j, hj, rfl⟩, htj⟩
  refine ⟨steps, ?_⟩
  have hV : layerValuation chart step ⟨config, input⟩ m = ⟨nextConfig chart.root config step, []⟩ := by
    rw [← hcfg, ← hm]
  unfold StatemateReaction
  rw [← hV]
  exact hss

-- Theorem 1 for one reaction to external input.
theorem theorem1External : theorem1External_statement := by
  intro chart config input config' sc c1 c2 c3 _ c5 c6 legal hinput external
  have h : Theorem1Hypotheses chart config input := ⟨sc, c1, c2, c3, c5, c6, legal, external⟩
  exact ⟨h.statemateOutcome_of_fixpointOutcome hinput, h.fixpointOutcome_of_statemateOutcome hinput⟩

end

end SC
