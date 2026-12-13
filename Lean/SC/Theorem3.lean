import SC.Theorem2

namespace SC

-- Theorem 3 (Eshuis 2009, Sect. 5.3) for one reaction to external
-- input, for charts without completion transitions. By Theorem 1 the
-- Statemate reaction is one fixpoint step. seStatemate reacts to the
-- external events of that step one at a time, in an order prec allows
-- (C12), each time taking the layers of the step that the event enables.

-- σ ⇝seSM σ' is a Statemate reaction to a single event.

-- From an unstable valuation, a superstep is an unstable chain of
-- single-event moves.
theorem singleEventChain_of_superstep {chart : Chart} {v σ' : Valuation}
    {steps : List (List Transition)} (hv : ¬ StatemateStable chart v)
    (h : StatemateSuperstep chart v steps σ') :
    UnstableChain (SingleEventMove chart) (StatemateStable chart) v σ' := by
  induction h with
  | stable _ hs => exact absurd hs hv
  | step a step steps _ _ hstep hrest ih =>
      by_cases hnext : StatemateStable chart (statemateNext chart a step)
      · obtain ⟨_, heq⟩ := statemateSuperstep_of_stable hnext hrest
        exact heq ▸ UnstableChain.single _ _ (SingleEventMove.step a step hv hstep)
      · exact UnstableChain.cons _ _ _ (SingleEventMove.step a step hv hstep) hnext (ih hnext)

-- A Statemate reaction to one event from a stable valuation is
-- σ ⇝seSM σ'.
theorem singleEventLeadsto_of_reaction {chart : Chart} {config config' : List String}
    {event : String} {steps : List (List Transition)} (hσ : StatemateStable chart ⟨config, []⟩)
    (h : StatemateReaction chart config [event] steps config') :
    SingleEventLeadsto chart ⟨config, []⟩ ⟨config', []⟩ := by
  have hb : ¬ StatemateStable chart ⟨config, [event]⟩ := fun hs => List.cons_ne_nil _ _ hs.1
  exact ⟨hσ, statemateSuperstep_stable h, UnstableChain.cons _ _ _
    (SingleEventMove.event config event hσ) hb (singleEventChain_of_superstep hb h)⟩

-- An enabled transition outside a maximal step is inconsistent with one
-- in it.
theorem exists_inconsistent_of_maximal {chart : Chart} {config input : List String}
    {step : List Transition} {t : Transition} (hmax : Maximal chart config input step)
    (hcons : ConsistentStep chart.root step) (ht : t ∈ chart.transitions)
    (hen : Enabled chart config input t) (hnot : t ∉ step) :
    ∃ u ∈ step, ¬ TransitionsConsistent chart.root t u := by
  apply Classical.byContradiction
  intro hno
  apply hmax t ht hen hnot
  intro a ha b hb
  rcases List.mem_cons.mp ha with ha' | ha' <;> rcases List.mem_cons.mp hb with hb' | hb'
  · subst ha' hb'
    exact Or.inl rfl
  · subst ha'
    exact Classical.byContradiction fun hc => hno ⟨b, hb', hc⟩
  · subst hb'
    exact Classical.byContradiction fun hc =>
      hno ⟨a, ha', fun h' => hc (transitionsConsistent_symmetric h')⟩
  · exact hcons a ha' b hb'

-- If t and every alternative to t leave the state s, maximality
-- prevents s from being retained. A transition could still reenter s.
theorem IsStep.must_exit {chart : Chart} {variant : SemanticsVariant}
    {config input : List String} {step : List Transition} {t : Transition} {s : String}
    (h : IsStep chart variant config input step) (hen : Enabled chart config input t)
    (inside : InScope chart.root t s)
    (all : ∀ u ∈ chart.transitions, ¬ TransitionsConsistent chart.root t u → InScope chart.root u s) :
    ¬ ∀ u ∈ step, ¬ InScope chart.root u s := by
  intro stay
  have absent : t ∉ step := fun h => stay t h inside
  obtain ⟨u, hu, hnu⟩ := exists_inconsistent_of_maximal h.2.2.1 h.2.1 hen.1 hen absent
  exact stay u hu (all u (h.1 u hu).1 hnu)

-- Layers of a step from any valuation.

-- Layer n + 1 is triggered by layer n.
theorem layer_triggered_of_c1 {chart : Chart} {step : List Transition} {v : Valuation}
    (c1 : C1 chart) {n : Nat} {t : Transition} (ht : t ∈ layerAt chart step v (n + 1)) :
    ∃ u ∈ layerAt chart step v n, Triggers u t := by
  have hen := (mem_layer.mp ht).2
  cases he : t.event with
  | none => exact absurd he (c1 t hen.1)
  | some e =>
      obtain ⟨u, hu, hg⟩ := mem_generatedEvents.mp (hen.2.2 e he)
      exact ⟨u, hu, ⟨e, he, hg⟩⟩

-- By C2 the layers run out.
theorem layerAt_eq_nil {chart : Chart} {step : List Transition} {v : Valuation}
    (c1 : C1 chart) (c2 : C2 chart) :
    layerAt chart step v (chart.transitions.length + 1) = [] := by
  have hdepth : ∀ (n : Nat) {t : Transition}, t ∈ layerAt chart step v n ->
      n ≤ triggerDepth chart t := by
    intro n
    induction n with
    | zero => exact fun _ => Nat.zero_le _
    | succ n ih =>
        intro t ht
        obtain ⟨u, hu, hut⟩ := layer_triggered_of_c1 c1 ht
        have := ih hu
        have := triggerDepth_lt c2 (mem_layer.mp hu).2.1 (mem_layer.mp ht).2.1 hut
        omega
  apply List.eq_nil_iff_forall_not_mem.mpr
  intro t ht
  have := hdepth _ ht
  have := triggerDepth_le chart t
  omega

-- Layers that are Statemate steps form a superstep up to the first
-- layer with no input.
theorem superstep_of_layers {chart : Chart} {step : List Transition} {v : Valuation}
    (c1 : C1 chart)
    (hstep : ∀ n, IsStep chart SemanticsVariant.statemate (layerValuation chart step v n).config
      (layerValuation chart step v n).input (layerAt chart step v n)) :
    ∀ (d k : Nat), (layerValuation chart step v (k + d)).input = [] ->
      ∃ steps m, (layerValuation chart step v m).input = [] ∧
        StatemateSuperstep chart (layerValuation chart step v k) steps
          (layerValuation chart step v m) := by
  intro d
  induction d with
  | zero =>
      intro k hk
      exact ⟨[], k, hk, StatemateSuperstep.stable _ ((statemateStable_iff_of_c1 c1 _).mpr hk)⟩
  | succ d ih =>
      intro k hk
      by_cases hk' : (layerValuation chart step v k).input = []
      · exact ⟨[], k, hk', StatemateSuperstep.stable _ ((statemateStable_iff_of_c1 c1 _).mpr hk')⟩
      · obtain ⟨steps, m, hm, hss⟩ :=
          ih (k + 1) (by rw [show k + 1 + d = k + (d + 1) by omega]; exact hk)
        exact ⟨layerAt chart step v k :: steps, m, hm,
          StatemateSuperstep.step _ _ steps _
            (fun hs => hk' ((statemateStable_iff_of_c1 c1 _).mp hs)) (hstep k) hss⟩

-- The order of events (C12).

-- precRank chart e counts the events that precede e, directly or
-- indirectly.
def precRank (chart : Chart) (e : String) : Nat :=
  ((precEvents chart (fun _ => True)).filter fun e' =>
    reachable (precIn chart (fun _ => True)) (precEvents chart (fun _ => True)) e' e).length

-- By C12 an event precedes only events of higher rank.
theorem precRank_lt {chart : Chart} (c12 : C12Paper chart) {f e : String}
    (h : Prec chart (fun _ => True) f e) : precRank chart f < precRank chart e := by
  have closed := precIn_closed chart (fun _ => True)
  have hfe : precIn chart (fun _ => True) f e = true := decide_eq_true h
  have hf : f ∈ precEvents chart (fun _ => True) := by
    obtain ⟨_, t, ht, _, hev, _⟩ := h
    simp only [precEvents, List.mem_filterMap, List.mem_filter, decide_true, and_true]
    exact ⟨t, ht, hev⟩
  apply filter_length_lt
  · intro x _ hx
    have hxf := (transGen_iff_reachable _ _ closed x f).mpr hx
    exact (transGen_iff_reachable _ _ closed x e).mp (Relation.TransGen.tail hxf hfe)
  · refine ⟨f, hf, (transGen_iff_reachable _ _ closed f e).mp (Relation.TransGen.single hfe), ?_⟩
    cases hff : reachable (precIn chart (fun _ => True)) (precEvents chart (fun _ => True)) f f
    · rfl
    · exact absurd ((transGen_iff_reachable _ _ closed f f).mpr hff) (c12 f hf)

-- A nonempty list has an element at which f is least.
theorem exists_min_of_ne_nil {α : Type} (f : α -> Nat) :
    ∀ {l : List α}, l ≠ [] -> ∃ x ∈ l, ∀ y ∈ l, f x ≤ f y
  | [], h => absurd rfl h
  | x :: l, _ => by
      cases l with
      | nil => exact ⟨x, by simp, by simp⟩
      | cons y l =>
          obtain ⟨z, hz, hmin⟩ := exists_min_of_ne_nil f (l := y :: l) (by simp)
          by_cases hxz : f x ≤ f z
          · refine ⟨x, by simp, fun w hw => ?_⟩
            rcases List.mem_cons.mp hw with rfl | hw
            · exact Nat.le_refl _
            · exact Nat.le_trans hxz (hmin w hw)
          · refine ⟨z, List.mem_cons_of_mem _ hz, fun w hw => ?_⟩
            rcases List.mem_cons.mp hw with rfl | hw
            · omega
            · exact hmin w hw

-- The single-event run.

-- externalEvents step lists the events of the external transitions of
-- step.
def externalEvents (chart : Chart) (step : List Transition) : List String :=
  (step.filter fun t => decide (IsExternal chart t)).filterMap Transition.event

theorem mem_externalEvents {chart : Chart} {step : List Transition} {e : String} :
    e ∈ externalEvents chart step ↔ ∃ t ∈ step, IsExternal chart t ∧ t.event = some e := by
  simp [externalEvents, and_assoc]

-- Origin chart step done w: w is external with an event in done, or
-- internal and indirectly triggered by such a transition of step.
def Origin (chart : Chart) (step : List Transition) (done : List String) (w : Transition) :
    Prop :=
  (IsExternal chart w ∧ ∃ g ∈ done, w.event = some g) ∨
    (IsInternal chart w ∧ ∃ t0 ∈ step, IsExternal chart t0 ∧ (∃ g ∈ done, t0.event = some g) ∧
      TriggersPlus chart t0 w)

-- RunState chart config step done D X: after the reactions to the
-- events done, seStatemate has taken the transitions D of the fixpoint
-- step step, reaching X. D contains every external transition of step
-- triggered by an event in done and every transition of step that a
-- transition of D triggers.
structure RunState (chart : Chart) (config : List String) (step : List Transition)
    (done : List String) (D : List Transition) (X : List String) : Prop where
  sub : ∀ w ∈ D, w ∈ step
  origin : ∀ w ∈ D, Origin chart step done w
  external : ∀ t ∈ step, IsExternal chart t -> (∃ g ∈ done, t.event = some g) -> t ∈ D
  closed : ∀ u ∈ D, ∀ t ∈ step, Triggers u t -> t ∈ D
  rep : ∀ s, s ∈ X ↔ s ∈ nextConfig chart.root config D

section
variable {chart : Chart} {config input : List String} {step : List Transition}

-- A transition with an origin that touches t' makes t' relevant for the
-- external transition it comes from.
theorem exists_makesRelevant_of_origin
    (hfp : IsStep chart SemanticsVariant.fixpoint config (input ++ generatedEvents step) step)
    {done : List String} {w t' : Transition} (hw : w ∈ step) (ho : Origin chart step done w)
    (htouch : Touches chart.root w t') :
    ∃ t0 ∈ step, IsExternal chart t0 ∧ (∃ g ∈ done, t0.event = some g) ∧
      MakesRelevant chart t0 t' := by
  rcases ho with ⟨hext, hg⟩ | ⟨hint, t0, ht0, hext, hg, hplus⟩
  · exact ⟨w, hw, hext, hg, MakesRelevant.base t' ⟨w, (hfp.1 w hw).1, htouch, Or.inl ⟨hext, rfl⟩⟩⟩
  · exact ⟨t0, ht0, hext, hg, MakesRelevant.base t'
      ⟨w, (hfp.1 w hw).1, htouch, Or.inr ⟨hint, hplus, hfp.2.1 t0 ht0 w hw⟩⟩⟩

-- takenLayers chart step v n lists the transitions of the first n
-- layers.
def takenLayers (chart : Chart) (step : List Transition) (v : Valuation) (n : Nat) :
    List Transition :=
  ((List.range n).map (layerAt chart step v)).flatten

theorem mem_takenLayers {v : Valuation} {n : Nat} {t : Transition} :
    t ∈ takenLayers chart step v n ↔ ∃ j < n, t ∈ layerAt chart step v j := by
  simp only [takenLayers, List.mem_flatten, List.mem_map, List.mem_range]
  constructor
  · rintro ⟨_, ⟨j, hj, rfl⟩, ht⟩
    exact ⟨j, hj, ht⟩
  · rintro ⟨j, hj, ht⟩
    exact ⟨_, ⟨j, hj, rfl⟩, ht⟩

theorem takenLayers_sub {v : Valuation} {n : Nat} {t : Transition}
    (ht : t ∈ takenLayers chart step v n) : t ∈ step := by
  obtain ⟨j, _, hj⟩ := mem_takenLayers.mp ht
  exact layerAt_subset hj

-- After n layers from X, seStatemate has taken D and the first n layers.
theorem Theorem1Hypotheses.mem_layerValuation_iff (h : Theorem1Hypotheses chart config input)
    (hfp : IsStep chart SemanticsVariant.fixpoint config (input ++ generatedEvents step) step)
    {done : List String} {D : List Transition} {X : List String}
    (rs : RunState chart config step done D X) (e : String) (n : Nat) (s : String) :
    s ∈ (layerValuation chart step ⟨X, [e]⟩ n).config ↔
      s ∈ nextConfig chart.root config (D ++ takenLayers chart step ⟨X, [e]⟩ n) := by
  have hdisj := disjoint_of_consistentStep h.sc.unique hfp.2.1
  have hL : ∀ a ∈ takenLayers chart step ⟨X, [e]⟩ n, a ∈ step := fun a ha => takenLayers_sub ha
  rw [layerValuation_config, mem_foldl_nextConfig_flatten (fun a ha b hb =>
      hdisj a (hL a ha) b (hL b hb))]
  change s ∈ nextConfig chart.root X (takenLayers chart step ⟨X, [e]⟩ n) ↔ _
  rw [nextConfig_congr rs.rep (fun _ => Iff.rfl),
    mem_nextConfig_append_of_ne (fun a ha b hb => hdisj a (rs.sub a ha) b (hL b hb))]

-- A transition of step not taken yet is still relevant.
theorem Theorem1Hypotheses.relevant_layerValuation (h : Theorem1Hypotheses chart config input)
    (hfp : IsStep chart SemanticsVariant.fixpoint config (input ++ generatedEvents step) step)
    {done : List String} {D : List Transition} {X : List String}
    (rs : RunState chart config step done D X) (e : String) (n : Nat) {t : Transition}
    (ht : t ∈ step) (hnot : t ∉ D ++ takenLayers chart step ⟨X, [e]⟩ n) :
    Relevant (layerValuation chart step ⟨X, [e]⟩ n).config t := by
  intro s hs
  rw [h.mem_layerValuation_iff hfp rs e n s, mem_nextConfig]
  refine Or.inl ⟨(hfp.1 t ht).2.1 s hs, fun w hw hws => ?_⟩
  have hwS : w ∈ step := by
    rcases List.mem_append.mp hw with hw | hw
    · exact rs.sub w hw
    · exact takenLayers_sub hw
  have hne : w ≠ t := fun heq => hnot (heq ▸ hw)
  exact inScope_disjoint h.sc.unique (hfp.2.1 w hwS t ht) hne hws (h.inScope (hfp.1 t ht).1 hs)

-- A transition relevant after n layers is relevant in config or touched
-- by a transition taken.
theorem Theorem1Hypotheses.relevant_or_touches (h : Theorem1Hypotheses chart config input)
    (hfp : IsStep chart SemanticsVariant.fixpoint config (input ++ generatedEvents step) step)
    {done : List String} {D : List Transition} {X : List String}
    (rs : RunState chart config step done D X) (e : String) (n : Nat) {t' : Transition}
    (hrel : Relevant (layerValuation chart step ⟨X, [e]⟩ n).config t') :
    Relevant config t' ∨ ∃ w ∈ D ++ takenLayers chart step ⟨X, [e]⟩ n, Touches chart.root w t' := by
  by_cases hex : ∃ s ∈ t'.sources, ∃ w ∈ D ++ takenLayers chart step ⟨X, [e]⟩ n,
      s ∈ entered chart.root w
  · obtain ⟨s, hs, w, hw, hent⟩ := hex
    exact Or.inr ⟨w, hw, s, hs, hent⟩
  · refine Or.inl fun s hs => ?_
    have := (h.mem_layerValuation_iff hfp rs e n s).mp (hrel s hs)
    rcases mem_nextConfig.mp this with ⟨hin, _⟩ | ⟨w, hw, hent⟩
    · exact hin
    · exact absurd ⟨s, hs, w, hw, hent⟩ hex

theorem not_mem_internalEvents {e : String}
    (he : ∃ t ∈ step, IsExternal chart t ∧ t.event = some e) : e ∉ internalEvents chart := by
  obtain ⟨t, _, ⟨e', he', hout⟩, hev⟩ := he
  rw [Option.mem_def, hev] at he'
  cases he'
  exact hout

-- The layers from ⟨X, [e]⟩ are triggered, directly or indirectly, by e.
theorem Theorem1Hypotheses.origin_layerAt (h : Theorem1Hypotheses chart config input)
    {X : List String} {e : String} (he : ∃ t ∈ step, IsExternal chart t ∧ t.event = some e) :
    ∀ (n : Nat) {w : Transition}, w ∈ layerAt chart step ⟨X, [e]⟩ n ->
      (IsExternal chart w ∧ w.event = some e) ∨
        (IsInternal chart w ∧ ∃ t0 ∈ step, IsExternal chart t0 ∧ t0.event = some e ∧
          TriggersPlus chart t0 w)
  | 0, w, hw => by
      have hen := (mem_layer.mp hw).2
      obtain ⟨e', he'⟩ := h.event hen.1
      have : e' ∈ [e] := hen.2.2 e' he'
      have : e' = e := by simpa using this
      subst this
      exact Or.inl ⟨⟨e', he', not_mem_internalEvents he⟩, he'⟩
  | n + 1, w, hw => by
      obtain ⟨u, hu, hut⟩ := layer_triggered_of_c1 h.c1 hw
      have hwT := (mem_layer.mp hw).2.1
      have huT := (mem_layer.mp hu).2.1
      obtain ⟨e', he', hg⟩ := hut
      have hint : IsInternal chart w := isInternal_of_generated huT he' hg
      have hstep : triggersIn chart u w = true := decide_eq_true ⟨hwT, ⟨e', he', hg⟩⟩
      rcases h.origin_layerAt he n hu with ⟨hext, hev⟩ | ⟨_, t0, ht0, hext, hev, hplus⟩
      · exact Or.inr ⟨hint, u, layerAt_subset hu, hext, hev, Relation.TransGen.single hstep⟩
      · exact Or.inr ⟨hint, t0, ht0, hext, hev, Relation.TransGen.tail hplus hstep⟩

-- Only the first layer can leave out an enabled transition outside step,
-- and then the transition is external, triggered by e and relevant in
-- config: as in Theorem 1, C5 and C6Strict keep internal ones out, and a
-- transition taken for an earlier event g that touched one triggered by
-- e would give prec(e, g), against the order of the run.
theorem Theorem1Hypotheses.outsider (h : Theorem1Hypotheses chart config input)
    (hfp : IsStep chart SemanticsVariant.fixpoint config (input ++ generatedEvents step) step)
    {done : List String} {D : List Transition} {X : List String}
    (rs : RunState chart config step done D X) {e : String}
    (he : ∃ t ∈ step, IsExternal chart t ∧ t.event = some e) (hnew : e ∉ done)
    (hafter : ∀ g ∈ done, ¬ Prec chart (fun _ => True) e g) :
    ∀ (n : Nat) {t' : Transition}, t' ∈ chart.transitions ->
      Enabled chart (layerValuation chart step ⟨X, [e]⟩ n).config
        (layerValuation chart step ⟨X, [e]⟩ n).input t' -> t' ∉ step ->
      n = 0 ∧ t'.event = some e ∧ IsExternal chart t' ∧ Relevant config t'
  | 0, t', ht', hen, _ => by
      obtain ⟨e', he'⟩ := h.event ht'
      have hmem : e' ∈ [e] := hen.2.2 e' he'
      have hev : t'.event = some e := by
        rw [← List.mem_singleton.mp hmem]
        exact he'
      have hext : IsExternal chart t' := ⟨e, hev, not_mem_internalEvents he⟩
      refine ⟨rfl, hev, hext, ?_⟩
      rcases h.relevant_or_touches hfp rs e 0 hen.2.1 with hrel | ⟨w, hw, htouch⟩
      · exact hrel
      · have hwD : w ∈ D := by simpa [takenLayers] using hw
        obtain ⟨t0, ht0, _, ⟨g, hg, hg0⟩, hmr⟩ :=
          exists_makesRelevant_of_origin hfp (rs.sub w hwD) (rs.origin w hwD) htouch
        exact (hafter g hg ⟨fun heq => hnew (heq ▸ hg), t', ht', trivial, hev, t0,
          (hfp.1 t0 ht0).1, trivial, hg0, Or.inl hmr⟩).elim
  | n + 1, t', ht', hen, hnot => by
      exfalso
      obtain ⟨e', he'⟩ := h.event ht'
      obtain ⟨v, hv, hg⟩ := mem_generatedEvents.mp (hen.2.2 e' he')
      have hvS := layerAt_subset hv
      have hvt : Triggers v t' := ⟨e', he', hg⟩
      have hint := isInternal_of_generated (hfp.1 v hvS).1 he' hg
      rcases h.relevant_or_touches hfp rs e (n + 1) hen.2.1 with hrel | ⟨w, hw, s, hs, hent⟩
      · exact h.no_triggered_outside hfp ht' hrel hvS hvt hnot
      · have hwS : w ∈ step := by
          rcases List.mem_append.mp hw with hw | hw
          · exact rs.sub w hw
          · exact takenLayers_sub hw
        rcases h.cause hfp hwS with ⟨hext, _⟩ | ⟨_, w', hw', hw'w⟩
        · exact h.c5 t' ht' w (hfp.1 w hwS).1 v (hfp.1 v hvS).1 hint hext ⟨s, hs, hent⟩ hvt
            (hfp.2.1 v hvS w hwS)
        · have hc := h.consistent_triggered (hfp.1 v hvS).1 (hfp.1 w' hw').1 ht' (hfp.1 w hwS).1
            (hfp.2.1 v hvS w' hw') hvt hw'w
          have hne : t' ≠ w := fun heq => hnot (heq ▸ hwS)
          exact inScope_disjoint h.sc.unique hc hne (h.inScope ht' hs) (inScope_of_mem_entered hent)

-- Each layer from ⟨X, [e]⟩ is a Statemate step. An external transition
-- t' left out of the first layer is inconsistent with some u in step,
-- which is external too (C3). If u's event f is not e, then u conflicts
-- with t', so prec(f, e) and f came before e: u was taken. Unless t' has
-- priority over u, u's scope contains t''s, so u left t''s sources, and
-- it did not enter them again: then u would make t' relevant, so
-- prec(e, f), against C12.
theorem Theorem1Hypotheses.layer_isStep_of_run (h : Theorem1Hypotheses chart config input)
    (hfp : IsStep chart SemanticsVariant.fixpoint config (input ++ generatedEvents step) step)
    (c12 : C12Paper chart) {done : List String} {D : List Transition} {X : List String}
    (rs : RunState chart config step done D X) {e : String}
    (he : ∃ t ∈ step, IsExternal chart t ∧ t.event = some e) (hnew : e ∉ done)
    (hbefore : ∀ u ∈ step, IsExternal chart u -> ∀ f, u.event = some f ->
      Prec chart (fun _ => True) f e -> f ∈ done)
    (hafter : ∀ g ∈ done, ¬ Prec chart (fun _ => True) e g) (n : Nat) :
    IsStep chart SemanticsVariant.statemate (layerValuation chart step ⟨X, [e]⟩ n).config
      (layerValuation chart step ⟨X, [e]⟩ n).input (layerAt chart step ⟨X, [e]⟩ n) := by
  obtain ⟨te, hte, htex, htev⟩ := he
  have hein : e ∈ input ++ generatedEvents step := (hfp.1 te hte).2.2 e htev
  have hfix : ∀ t', t' ∈ chart.transitions -> t'.event = some e -> Relevant config t' ->
      Enabled chart config (input ++ generatedEvents step) t' := by
    intro t' ht' hev hrel
    refine ⟨ht', hrel, fun e' he' => ?_⟩
    rw [Option.mem_def, hev] at he'
    exact Option.some.inj he' ▸ hein
  have hinS : ∀ t', Enabled chart (layerValuation chart step ⟨X, [e]⟩ n).config
      (layerValuation chart step ⟨X, [e]⟩ n).input t' ->
      t' ∉ layerAt chart step ⟨X, [e]⟩ n -> t' ∉ step :=
    fun t' hen hnot hS => hnot (mem_layer.mpr ⟨hS, hen⟩)
  refine ⟨fun t ht => (mem_layer.mp ht).2,
    fun a ha b hb => hfp.2.1 a (layerAt_subset ha) b (layerAt_subset hb), ?_, ?_⟩
  · intro t' ht' hen hnot hc
    have hnS := hinS t' hen hnot
    obtain ⟨rfl, hev, hext, hrel⟩ :=
      h.outsider hfp rs ⟨te, hte, htex, htev⟩ hnew hafter n ht' hen hnS
    obtain ⟨u, hu, hcu⟩ :=
      exists_inconsistent_of_maximal hfp.2.2.1 hfp.2.1 ht' (hfix t' ht' hev hrel) hnS
    have huT := (hfp.1 u hu).1
    have hurel := (hfp.1 u hu).2.1
    have huext : IsExternal chart u := by
      rcases h.cause hfp hu with ⟨huext, _⟩ | ⟨huint, _⟩
      · exact huext
      · exact (hcu (h.consistent_external_internal ht' huT hext huint hrel hurel)).elim
    obtain ⟨f, hf⟩ := h.event huT
    by_cases hfe : f = e
    · -- u has event e, so it is in the first layer.
      have huD : u ∉ D := by
        intro huD
        rcases rs.origin u huD with ⟨_, g, hg, hug⟩ | ⟨huint, _⟩
        · rw [hf] at hug
          exact hnew (hfe ▸ Option.some.inj hug ▸ hg)
        · exact not_isExternal_of_isInternal huint huext
      have hu0 : u ∈ layerAt chart step ⟨X, [e]⟩ 0 := by
        refine mem_layer.mpr ⟨hu, huT,
          h.relevant_layerValuation hfp rs e 0 hu (by simpa [takenLayers] using huD), ?_⟩
        intro e' he'
        rw [Option.mem_def, hf] at he'
        show e' ∈ [e]
        rw [← Option.some.inj he', hfe]
        exact List.mem_singleton_self _
      exact hcu (hc t' List.mem_cons_self u (List.mem_cons_of_mem _ hu0))
    · -- Otherwise u conflicts with t', so event(u) precedes e.
      obtain ⟨su, hsu⟩ := transitionScope_isSome (h.ne_nil huT) (h.hasLabel huT)
      obtain ⟨st, hst⟩ := transitionScope_isSome (h.ne_nil ht') (h.hasLabel ht')
      have hmemC : ∀ x ∈ u.sources ++ t'.sources, x ∈ config := by
        intro x hx
        rcases List.mem_append.mp hx with hx | hx
        · exact hurel x hx
        · exact hrel x hx
      have hscopes : AncestrallyRelated chart.root su st := by
        apply Classical.byContradiction
        intro hnrel
        obtain ⟨x, hx⟩ := List.exists_mem_of_ne_nil _ (h.sc.sources u huT).1
        obtain ⟨y, hy⟩ := List.exists_mem_of_ne_nil _ (h.sc.sources t' ht').1
        exact hcu (transitionsConsistent_symmetric (transitionsConsistent_of_scopes h.sc.unique
          hsu hst hx hy (h.hasLabel huT x (List.mem_append_left _ hx))
          (h.hasLabel ht' y (List.mem_append_left _ hy))
          (consistent_of_legal h.sc.unique h.sc.leaves h.legal (hurel x hx) (hrel y hy)) hnrel))
      have hne : u ≠ t' := fun heq => hnS (heq ▸ hu)
      have hconf : transitionsConflict chart.root u t' :=
        ⟨hne, fun a ha b hb => consistent_of_legal h.sc.unique h.sc.leaves h.legal (hmemC a ha)
          (hmemC b hb), su, hsu, st, hst, hscopes⟩
      have hfe' : Prec chart (fun _ => True) f e :=
        ⟨hfe, u, huT, trivial, hf, t', ht', trivial, hev, Or.inr ⟨hconf, te, (hfp.1 te hte).1,
          trivial, htev, Or.inl (hfp.2.1 te hte u hu)⟩⟩
      have huD : u ∈ D := rs.external u hu huext ⟨f, hbefore u hu huext f hf hfe', hf⟩
      -- If u's scope contains t''s, u left t''s sources and did not
      -- enter them again.
      have hwithin : Within chart.root st su -> False := by
        intro hw
        obtain ⟨s, hs⟩ := List.exists_mem_of_ne_nil _ (h.sc.sources t' ht').1
        obtain ⟨sc, hsc, hwsc⟩ := h.inScope ht' hs
        rw [Option.mem_def, hst] at hsc
        have hus : InScope chart.root u s :=
          ⟨su, hsu, within_transitive chart.root h.sc.unique (Option.some.inj hsc ▸ hwsc) hw⟩
        rcases mem_nextConfig.mp ((rs.rep s).mp (hen.2.1 s hs)) with ⟨_, hout⟩ | ⟨w, hwD, hent⟩
        · exact hout u huD hus
        · by_cases hwu : w = u
          · have hmr : MakesRelevant chart u t' :=
              MakesRelevant.base t' ⟨u, huT, ⟨s, hs, hwu ▸ hent⟩, Or.inl ⟨huext, rfl⟩⟩
            have hef : Prec chart (fun _ => True) e f :=
              ⟨fun heq => hfe heq.symm, t', ht', trivial, hev, u, huT, trivial, hf, Or.inl hmr⟩
            have hmem : e ∈ precEvents chart (fun _ => True) := by
              simp only [precEvents, List.mem_filterMap, List.mem_filter, decide_true, and_true]
              exact ⟨t', ht', hev⟩
            exact c12 e hmem (Relation.TransGen.tail
              (Relation.TransGen.single (decide_eq_true hef)) (decide_eq_true hfe'))
          · exact inScope_disjoint h.sc.unique (hfp.2.1 w (rs.sub w hwD) u hu) hwu
              (inScope_of_mem_entered hent) hus
      rcases hscopes with heq | hanc | hanc
      · exact hwithin (Or.inl heq.symm)
      · exact hwithin (Or.inr hanc)
      · exact hfp.2.2.2 u hu t' ht' (hfix t' ht' hev hrel) hnS
          (show higherPriorityByScope chart.root t' u from ⟨st, hst, su, hsu, hanc⟩)
  · intro t ht t' ht' hen hnot
    have hnS := hinS t' hen hnot
    obtain ⟨rfl, hev, _, hrel⟩ := h.outsider hfp rs ⟨te, hte, htex, htev⟩ hnew hafter n ht' hen hnS
    exact hfp.2.2.2 t (layerAt_subset ht) t' ht' (hfix t' ht' hev hrel) hnS

-- One reaction of the run: from X, the event e takes the layers of step
-- that are enabled, which form a superstep.
theorem Theorem1Hypotheses.superstep (h : Theorem1Hypotheses chart config input)
    (hfp : IsStep chart SemanticsVariant.fixpoint config (input ++ generatedEvents step) step)
    (c12 : C12Paper chart) {done : List String} {D : List Transition} {X : List String}
    (rs : RunState chart config step done D X) {e : String}
    (he : ∃ t ∈ step, IsExternal chart t ∧ t.event = some e) (hnew : e ∉ done)
    (hbefore : ∀ u ∈ step, IsExternal chart u -> ∀ f, u.event = some f ->
      Prec chart (fun _ => True) f e -> f ∈ done)
    (hafter : ∀ g ∈ done, ¬ Prec chart (fun _ => True) e g) :
    ∃ L steps X', StatemateReaction chart X [e] steps X' ∧
      (∃ Y S, X' = nextConfig chart.root Y S) ∧
      RunState chart config step (e :: done) (D ++ L) X' := by
  have hstep := h.layer_isStep_of_run hfp c12 rs he hnew hbefore hafter
  have hend : (layerValuation chart step ⟨X, [e]⟩ (0 + (chart.transitions.length + 1 + 1))).input =
      [] := by
    rw [Nat.zero_add]
    apply List.eq_nil_iff_forall_not_mem.mpr
    intro x hx
    obtain ⟨u, hu, _⟩ := mem_generatedEvents.mp hx
    have hu' : u ∈ layerAt chart step ⟨X, [e]⟩ (chart.transitions.length + 1) := hu
    rw [layerAt_eq_nil h.c1 h.c2] at hu'
    simp at hu'
  obtain ⟨steps, m, hm, hss⟩ := superstep_of_layers h.c1 hstep _ 0 hend
  cases m with
  | zero => exact absurd hm (List.cons_ne_nil e [])
  | succ m =>
  have hv : ∀ v : Valuation, v.input = [] -> v = ⟨v.config, []⟩ := by
    intro v hv
    cases v
    cases hv
    rfl
  rw [hv _ hm] at hss
  refine ⟨takenLayers chart step ⟨X, [e]⟩ (m + 1), steps,
    (layerValuation chart step ⟨X, [e]⟩ (m + 1)).config, hss, ⟨_, _, rfl⟩,
    fun w hw => ?_, fun w hw => ?_, fun t ht hext hg => ?_, fun u hu t ht hut => ?_,
    fun s => h.mem_layerValuation_iff hfp rs e (m + 1) s⟩
  · rcases List.mem_append.mp hw with hw | hw
    · exact rs.sub w hw
    · exact takenLayers_sub hw
  · rcases List.mem_append.mp hw with hw | hw
    · rcases rs.origin w hw with ⟨hext, g, hg, hev⟩ | ⟨hint, t0, ht0, hext, ⟨g, hg, hev⟩, hplus⟩
      · exact Or.inl ⟨hext, g, List.mem_cons_of_mem _ hg, hev⟩
      · exact Or.inr ⟨hint, t0, ht0, hext, ⟨g, List.mem_cons_of_mem _ hg, hev⟩, hplus⟩
    · obtain ⟨j, _, hj⟩ := mem_takenLayers.mp hw
      rcases h.origin_layerAt he j hj with ⟨hext, hev⟩ | ⟨hint, t0, ht0, hext, hev, hplus⟩
      · exact Or.inl ⟨hext, e, List.mem_cons_self, hev⟩
      · exact Or.inr ⟨hint, t0, ht0, hext, ⟨e, List.mem_cons_self, hev⟩, hplus⟩
  · -- An external transition triggered by e is in D or the first layer.
    obtain ⟨g, hg, hev⟩ := hg
    rcases List.mem_cons.mp hg with hge | hg
    · rw [hge] at hev
      by_cases htD : t ∈ D
      · exact List.mem_append_left _ htD
      · refine List.mem_append_right _ (mem_takenLayers.mpr ⟨0, Nat.succ_pos _,
          mem_layer.mpr ⟨ht, (hfp.1 t ht).1,
            h.relevant_layerValuation hfp rs e 0 ht (by simpa [takenLayers] using htD), ?_⟩⟩)
        intro e' he'
        rw [Option.mem_def, hev] at he'
        show e' ∈ [e]
        rw [← Option.some.inj he']
        exact List.mem_singleton_self _
    · exact List.mem_append_left _ (rs.external t ht hext ⟨g, hg, hev⟩)
  · -- A transition triggered by layer j is in D or layer j + 1.
    rcases List.mem_append.mp hu with hu | hu
    · exact List.mem_append_left _ (rs.closed u hu t ht hut)
    obtain ⟨j, _, huj⟩ := mem_takenLayers.mp hu
    obtain ⟨f, hf, hfu⟩ := hut
    have hfin : f ∈ (layerValuation chart step ⟨X, [e]⟩ (j + 1)).input :=
      mem_generatedEvents.mpr ⟨u, huj, hfu⟩
    have hj1 : j + 1 < m + 1 := by
      apply Classical.byContradiction
      intro hge
      have hjm : j + 1 = m + 1 := by omega
      rw [hjm, hm] at hfin
      simp at hfin
    by_cases htD : t ∈ D ++ takenLayers chart step ⟨X, [e]⟩ (j + 1)
    · rcases List.mem_append.mp htD with htD | htD
      · exact List.mem_append_left _ htD
      · obtain ⟨i, hi, hti⟩ := mem_takenLayers.mp htD
        exact List.mem_append_right _ (mem_takenLayers.mpr ⟨i, by omega, hti⟩)
    · refine List.mem_append_right _ (mem_takenLayers.mpr ⟨j + 1, hj1, mem_layer.mpr ⟨ht,
        (hfp.1 t ht).1, h.relevant_layerValuation hfp rs e (j + 1) ht htD, fun f' hf' => ?_⟩⟩)
      rw [Option.mem_def] at hf hf'
      rw [Option.some.inj (hf'.symm.trans hf)]
      exact hfin

-- A set of transitions of step that contains the external ones and is
-- closed under triggering is all of step: by C2 each internal transition
-- of step is triggered by one of lower depth.
theorem Theorem1Hypotheses.coverage (h : Theorem1Hypotheses chart config input)
    (hfp : IsStep chart SemanticsVariant.fixpoint config (input ++ generatedEvents step) step)
    {D : List Transition} (hext : ∀ t ∈ step, IsExternal chart t -> t ∈ D)
    (hclosed : ∀ u ∈ D, ∀ t ∈ step, Triggers u t -> t ∈ D) {t : Transition} (ht : t ∈ step) :
    t ∈ D := by
  have key : ∀ (n : Nat) {t : Transition}, triggerDepth chart t < n -> t ∈ step -> t ∈ D := by
    intro n
    induction n with
    | zero => exact fun hd => absurd hd (Nat.not_lt_zero _)
    | succ n ih =>
        intro t hd ht
        rcases h.cause hfp ht with ⟨hx, _⟩ | ⟨_, u, hu, hut⟩
        · exact hext t ht hx
        · have := triggerDepth_lt h.c2 (hfp.1 u hu).1 (hfp.1 t ht).1 hut
          exact hclosed u (ih (by omega) hu) t ht hut
  exact key _ (Nat.lt_succ_self _) ht

-- The run: seStatemate reacts to the external events of step that are
-- left one at a time, each time to one of least precRank, and reaches
-- the configuration step leads to.
theorem Theorem1Hypotheses.run (h : Theorem1Hypotheses chart config input)
    (hfp : IsStep chart SemanticsVariant.fixpoint config (input ++ generatedEvents step) step)
    (c12 : C12Paper chart) :
    ∀ (n : Nat) {done : List String} {D : List Transition} {X : List String},
      ((externalEvents chart step).filter fun e => decide (e ∉ done)).length ≤ n ->
      RunState chart config step done D X ->
      (∀ g ∈ done, ∀ e ∈ externalEvents chart step, e ∉ done -> ¬ Prec chart (fun _ => True) e g) ->
      ((externalEvents chart step).filter fun e => decide (e ∉ done)) ≠ [] ->
      ∃ X', (∀ s, s ∈ X' ↔ s ∈ nextConfig chart.root config step) ∧
        (∃ Y S, X' = nextConfig chart.root Y S) ∧
        Relation.TransGen (SingleEventLeadsto chart) ⟨X, []⟩ ⟨X', []⟩
  | 0, _, _, _, hn, _, _, hne => absurd (List.eq_nil_of_length_eq_zero (Nat.le_zero.mp hn)) hne
  | n + 1, done, D, X, hn, rs, horder, hne => by
      obtain ⟨e, heR, hmin⟩ := exists_min_of_ne_nil (precRank chart) hne
      have heE : e ∈ externalEvents chart step := (List.mem_filter.mp heR).1
      have hnew : e ∉ done := by simpa using (List.mem_filter.mp heR).2
      -- Events left do not precede e, since they have higher precRank.
      have hleft : ∀ f ∈ externalEvents chart step, f ∉ done ->
          ¬ Prec chart (fun _ => True) f e := by
        intro f hf hfd hprec
        have hfR : f ∈ (externalEvents chart step).filter fun e => decide (e ∉ done) :=
          List.mem_filter.mpr ⟨hf, by simpa using hfd⟩
        exact absurd (hmin f hfR) (Nat.not_le.mpr (precRank_lt c12 hprec))
      have hbefore : ∀ u ∈ step, IsExternal chart u -> ∀ f, u.event = some f ->
          Prec chart (fun _ => True) f e -> f ∈ done :=
        fun u hu hext f hf hprec => Classical.byContradiction fun hfd =>
          hleft f (mem_externalEvents.mpr ⟨u, hu, hext, hf⟩) hfd hprec
      obtain ⟨L, steps, X', hreact, hX', rs'⟩ :=
        h.superstep hfp c12 rs (mem_externalEvents.mp heE) hnew hbefore
          (fun g hg => horder g hg e heE hnew)
      have hlead : SingleEventLeadsto chart ⟨X, []⟩ ⟨X', []⟩ :=
        singleEventLeadsto_of_reaction ((statemateStable_iff_of_c1 h.c1 _).mpr rfl) hreact
      by_cases hrest : ((externalEvents chart step).filter fun e' => decide (e' ∉ e :: done)) = []
      · -- No external event is left, so D ++ L is all of step.
        have hcov : ∀ t ∈ step, t ∈ D ++ L := by
          refine fun t ht => h.coverage hfp (fun t ht hx => ?_) rs'.closed ht
          obtain ⟨g, hg⟩ := h.event (hfp.1 t ht).1
          have hgd : g ∈ e :: done := by
            apply Classical.byContradiction
            intro hgd
            have hgR : g ∈ (externalEvents chart step).filter fun e' => decide (e' ∉ e :: done) :=
              List.mem_filter.mpr ⟨mem_externalEvents.mpr ⟨t, ht, hx, hg⟩, by simpa using hgd⟩
            rw [hrest] at hgR
            exact List.not_mem_nil hgR
          exact rs'.external t ht hx ⟨g, hgd, hg⟩
        refine ⟨X', fun s => ?_, hX', Relation.TransGen.single hlead⟩
        rw [rs'.rep s, nextConfig_congr (fun _ => Iff.rfl) fun t => ⟨rs'.sub t, hcov t⟩]
      · have hlt : ((externalEvents chart step).filter fun e' => decide (e' ∉ e :: done)).length <
            ((externalEvents chart step).filter fun e' => decide (e' ∉ done)).length := by
          apply filter_length_lt
          · intro x _ hx
            simp only [List.mem_cons, not_or, decide_eq_true_eq] at hx ⊢
            exact hx.2
          · exact ⟨e, heE, by simpa using hnew, by simp⟩
        have horder' : ∀ g ∈ e :: done, ∀ e' ∈ externalEvents chart step, e' ∉ e :: done ->
            ¬ Prec chart (fun _ => True) e' g := by
          intro g hg e' he' hnd
          simp only [List.mem_cons, not_or] at hnd
          rcases List.mem_cons.mp hg with hge | hg
          · exact hge ▸ hleft e' he' hnd.2
          · exact horder g hg e' he' hnd.2
        obtain ⟨X'', hrep, hX'', hrun⟩ :=
          Theorem1Hypotheses.run h hfp c12 n (by omega) rs' horder' hrest
        exact ⟨X'', hrep, hX'', Relation.TransGen.trans (Relation.TransGen.single hlead) hrun⟩

-- The configuration a fixpoint step leads to is reached by
-- single-event reactions. Without external transitions the step is empty
-- and one event of the input reacts with the empty step.
theorem Theorem1Hypotheses.singleEvent_of_fixpoint (h : Theorem1Hypotheses chart config input)
    (hinput : input ≠ [])
    (hfp : IsStep chart SemanticsVariant.fixpoint config (input ++ generatedEvents step) step)
    (c12 : C12Paper chart) :
    Relation.TransGen (SingleEventLeadsto chart) ⟨config, []⟩
      ⟨nextConfig chart.root config step, []⟩ := by
  have hstable : ∀ X, StatemateStable chart ⟨X, []⟩ :=
    fun _ => (statemateStable_iff_of_c1 h.c1 _).mpr rfl
  by_cases hne : ((externalEvents chart step).filter fun e => decide (e ∉ ([] : List String))) = []
  · have hstep : step = [] := by
      apply List.eq_nil_iff_forall_not_mem.mpr
      intro t ht
      refine List.not_mem_nil (h.coverage hfp (D := []) (fun t ht hx => ?_)
        (fun _ hu => absurd hu List.not_mem_nil) ht)
      obtain ⟨g, hg⟩ := h.event (hfp.1 t ht).1
      have hgR : g ∈ (externalEvents chart step).filter fun e => decide (e ∉ ([] : List String)) :=
        List.mem_filter.mpr ⟨mem_externalEvents.mpr ⟨t, ht, hx, hg⟩, by simp⟩
      rw [hne] at hgR
      exact absurd hgR List.not_mem_nil
    subst hstep
    obtain ⟨e, he⟩ := List.exists_mem_of_ne_nil _ hinput
    refine Relation.TransGen.single (singleEventLeadsto_of_reaction (event := e) (steps := [[]])
      (hstable config) (StatemateSuperstep.step _ [] [] _ (fun hs => List.cons_ne_nil _ _ hs.1)
        ⟨fun _ ht => absurd ht List.not_mem_nil, fun _ ht => absurd ht List.not_mem_nil,
          fun t ht hen hnot => hfp.2.2.1 t ht ⟨ht, hen.2.1, fun e' he' => ?_⟩ hnot,
          fun _ ht => absurd ht List.not_mem_nil⟩
        (StatemateSuperstep.stable _ (hstable _))))
    rw [List.mem_singleton.mp (hen.2.2 e' he')]
    exact List.mem_append_left _ he
  · obtain ⟨X', hrep, ⟨Y, S, rfl⟩, hrun⟩ := h.run hfp c12 _ (D := []) (X := config) (Nat.le_refl _)
      ⟨fun _ hw => absurd hw List.not_mem_nil, fun _ hw => absurd hw List.not_mem_nil,
        fun _ _ _ ⟨_, hg, _⟩ => absurd hg List.not_mem_nil, fun _ hu => absurd hu List.not_mem_nil,
        fun s => by simp [mem_nextConfig]⟩
      (fun _ hg => absurd hg List.not_mem_nil) hne
    rw [nextConfig_eq_of_mem_iff hrep] at hrun
    exact hrun

end

-- Theorem 3 (Sect. 5.3) for one reaction to external input from a legal
-- configuration, for charts without completion transitions (C1):
-- theorem3External_statement with C1. By Theorem 1 the Statemate
-- reaction is one fixpoint step, which seStatemate takes event by event.
theorem theorem3External_of_c1 :
    ∀ (chart : Chart) (config input config' : List String), IsStatechart chart -> C1 chart ->
      ConstraintsC2C12 chart -> C6Strict chart -> LegalConfiguration chart.root config ->
      StatemateStable chart ⟨config, []⟩ -> input ≠ [] ->
      (∀ e ∈ input, e ∉ internalEvents chart) -> StatemateOutcome chart config input config' ->
      Relation.TransGen (SingleEventLeadsto chart) ⟨config, []⟩ ⟨config', []⟩ := by
  intro chart config input config' sc c1 hc c6 legal _ hinput external hsm
  obtain ⟨c2, c3, -, c5, -, -, -, -, -, -, c12⟩ := hc
  have h : Theorem1Hypotheses chart config input := ⟨sc, c1, c2, c3, c5, c6, legal, external⟩
  obtain ⟨step, _, hfp, rfl⟩ := h.fixpointOutcome_of_statemateOutcome hinput hsm
  exact h.singleEvent_of_fixpoint hinput hfp c12

-- Theorem 3 with completion transitions, by induction on the events of
-- the input.

section
variable {chart : Chart}

-- A Statemate superstep from a legal configuration ends in one.
theorem legal_of_statemateSuperstep (sc : IsStatechart chart) {v v' : Valuation}
    {steps : List (List Transition)} (h : StatemateSuperstep chart v steps v')
    (legal : LegalConfiguration chart.root v.config) : LegalConfiguration chart.root v'.config := by
  induction h with
  | stable => exact legal
  | step _ _ _ _ _ hstep _ ih => exact ih (legal_nextConfig_of_isStep sc legal hstep)

-- A step on input whose transitions are triggered by events of a part
-- input' of input is a step on input'.
theorem isStep_of_input_subset {variant : SemanticsVariant} {config input input' : List String}
    {step : List Transition} (hsub : ∀ e ∈ input', e ∈ input)
    (hev : ∀ t ∈ step, ∀ e ∈ t.event, e ∈ input')
    (h : IsStep chart variant config input step) : IsStep chart variant config input' step := by
  obtain ⟨hen, hcons, hmax, hprio⟩ := h
  have mono : ∀ t, Enabled chart config input' t -> Enabled chart config input t :=
    fun t ⟨ht, hrel, he⟩ => ⟨ht, hrel, fun e he' => hsub e (he e he')⟩
  exact ⟨fun t ht => ⟨(hen t ht).1, (hen t ht).2.1, hev t ht⟩, hcons,
    fun t ht hen' hnot => hmax t ht (mono t hen') hnot,
    fun t ht t' ht' hen' hnot => hprio t ht t' ht' (mono t' hen') hnot⟩

-- A reaction whose first step takes transitions of one event e only is
-- a reaction to e alone.
theorem statemateReaction_single {config input config' : List String} {step : List Transition}
    {steps : List (List Transition)} {e : String} (he : e ∈ input)
    (hev : ∀ t ∈ step, t.event = some e)
    (h : StatemateReaction chart config input (step :: steps) config') :
    StatemateReaction chart config [e] (step :: steps) config' := by
  cases h with
  | step _ _ _ _ _ hstep hrest =>
      refine StatemateSuperstep.step _ _ _ _ (fun hs => List.cons_ne_nil _ _ hs.1)
        (isStep_of_input_subset (fun x hx => List.mem_singleton.mp hx ▸ he) (fun t ht x hx => ?_)
          hstep) hrest
      rw [Option.mem_def, hev t ht] at hx
      exact List.mem_singleton.mpr (Option.some.inj hx).symm

-- In a stable configuration only transitions triggered by the input are
-- enabled.
theorem event_of_enabled {config input : List String} (hσ : StatemateStable chart ⟨config, []⟩)
    {t : Transition} (hen : Enabled chart config input t) : ∃ e ∈ input, t.event = some e := by
  cases hte : t.event with
  | none => exact absurd ⟨hen.1, hen.2.1, fun e he => by rw [hte] at he; cases he⟩ (hσ.2 t hen.1)
  | some e => exact ⟨e, hen.2.2 e hte, rfl⟩

theorem event_of_reaction {config input config' : List String} {step : List Transition}
    {steps : List (List Transition)} (hσ : StatemateStable chart ⟨config, []⟩)
    (h : StatemateReaction chart config input (step :: steps) config') {t : Transition}
    (ht : t ∈ step) : ∃ e ∈ input, t.event = some e := by
  cases h with
  | step _ _ _ _ _ hstep _ => exact event_of_enabled hσ (hstep.1 t ht)

-- The base case of the paper's proof (Sect. 5.3): from a stable legal
-- configuration, the transitions of a step that e triggers form a step
-- on e alone when no event of the step precedes e. A transition t on e
-- left out is inconsistent with some u in the step; if u's event f is
-- not e, then u and t conflict and prec(f, e).
theorem isStep_eventPart (sc : IsStatechart chart) {config input : List String}
    {step : List Transition} (legal : LegalConfiguration chart.root config)
    (hσ : StatemateStable chart ⟨config, []⟩)
    (hstep : IsStep chart SemanticsVariant.statemate config input step) {e : String}
    (he : ∃ t ∈ step, t.event = some e)
    (hnot : ∀ u ∈ step, ∀ f, u.event = some f -> ¬ Prec chart (fun _ => True) f e) :
    IsStep chart SemanticsVariant.statemate config [e] (step.filter fun t => t.event = some e) := by
  obtain ⟨te, hte, htev⟩ := he
  have hein : e ∈ input := (hstep.1 te hte).2.2 e htev
  have hevent : ∀ t input', Enabled chart config input' t -> ∃ x ∈ input', t.event = some x :=
    fun _ _ hen => event_of_enabled hσ hen
  have hmono : ∀ t, Enabled chart config [e] t -> Enabled chart config input t :=
    fun t hen => ⟨hen.1, hen.2.1, fun x hx => List.mem_singleton.mp (hen.2.2 x hx) ▸ hein⟩
  have hmem : ∀ t, t ∈ step.filter (fun t => t.event = some e) ↔ t ∈ step ∧ t.event = some e :=
    fun t => by simp
  have hout : ∀ t, Enabled chart config [e] t -> t ∉ step.filter (fun t => t.event = some e) ->
      t ∉ step := by
    intro t hen hnf hs
    obtain ⟨x, hx, hev⟩ := hevent t [e] hen
    exact hnf ((hmem t).mpr ⟨hs, List.mem_singleton.mp hx ▸ hev⟩)
  have hasLabel : ∀ t ∈ chart.transitions, ∀ x ∈ t.sources ++ t.targets, HasLabel chart.root x := by
    intro t ht x hx
    rcases List.mem_append.mp hx with hx | hx
    · exact hasLabel_of_mem_allLabels ((sc.sources t ht).2 x hx)
    · exact hasLabel_of_mem_allLabels ((sc.targets t ht).2 x hx)
  have neNil : ∀ t ∈ chart.transitions, t.sources ++ t.targets ≠ [] :=
    fun t ht hnil => (sc.sources t ht).1 (List.append_eq_nil_iff.mp hnil).1
  refine ⟨fun t ht => ?_, fun a ha b hb => hstep.2.1 a ((hmem a).mp ha).1 b ((hmem b).mp hb).1,
    ?_, fun t ht t' ht' hen hnf =>
      hstep.2.2.2 t ((hmem t).mp ht).1 t' ht' (hmono t' hen) (hout t' hen hnf)⟩
  · obtain ⟨hs, hev⟩ := (hmem t).mp ht
    refine ⟨(hstep.1 t hs).1, (hstep.1 t hs).2.1, fun x hx => ?_⟩
    rw [Option.mem_def, hev] at hx
    exact List.mem_singleton.mpr (Option.some.inj hx).symm
  · intro t ht hen hnf hc
    have hnS := hout t hen hnf
    have htv : t.event = some e := by
      obtain ⟨x, hx, hev⟩ := hevent t [e] hen
      exact List.mem_singleton.mp hx ▸ hev
    obtain ⟨u, hu, hcu⟩ :=
      exists_inconsistent_of_maximal hstep.2.2.1 hstep.2.1 ht (hmono t hen) hnS
    have huT := (hstep.1 u hu).1
    have hurel := (hstep.1 u hu).2.1
    obtain ⟨f, -, hf⟩ := hevent u input (hstep.1 u hu)
    by_cases hfe : f = e
    · exact hcu (hc t List.mem_cons_self u
        (List.mem_cons_of_mem _ ((hmem u).mpr ⟨hu, hfe ▸ hf⟩)))
    · -- u and t conflict, so prec(f, e).
      obtain ⟨su, hsu⟩ := transitionScope_isSome (neNil u huT) (hasLabel u huT)
      obtain ⟨st, hst⟩ := transitionScope_isSome (neNil t ht) (hasLabel t ht)
      have hrel := hen.2.1
      have hmemC : ∀ x ∈ u.sources ++ t.sources, x ∈ config := by
        intro x hx
        rcases List.mem_append.mp hx with hx | hx
        · exact hurel x hx
        · exact hrel x hx
      have hscopes : AncestrallyRelated chart.root su st := by
        apply Classical.byContradiction
        intro hnrel
        obtain ⟨x, hx⟩ := List.exists_mem_of_ne_nil _ (sc.sources u huT).1
        obtain ⟨y, hy⟩ := List.exists_mem_of_ne_nil _ (sc.sources t ht).1
        exact hcu (transitionsConsistent_symmetric (transitionsConsistent_of_scopes sc.unique
          hsu hst hx hy (hasLabel u huT x (List.mem_append_left _ hx))
          (hasLabel t ht y (List.mem_append_left _ hy))
          (consistent_of_legal sc.unique sc.leaves legal (hurel x hx) (hrel y hy)) hnrel))
      have hconf : transitionsConflict chart.root u t :=
        ⟨fun heq => hnS (heq ▸ hu), fun a ha b hb =>
          consistent_of_legal sc.unique sc.leaves legal (hmemC a ha) (hmemC b hb),
          su, hsu, st, hst, hscopes⟩
      exact hnot u hu f hf ⟨hfe, u, huT, trivial, hf, t, ht, trivial, htv,
        Or.inr ⟨hconf, te, (hstep.1 te hte).1, trivial, htev, Or.inl (hstep.2.1 te hte u hu)⟩⟩

end

-- theorem3Cascade_statement gives theorem3Split_statement: by the base
-- case, isStep_eventPart, the reaction to e starts with the transitions
-- of the step that e triggers.
theorem theorem3Split_of_cascade (hcascade : theorem3Cascade_statement) :
    theorem3Split_statement := by
  intro chart config input config' step steps sc hc c6 hcomp legal hσ external hsm hmulti
  obtain ⟨e, he, hnot, steps1, config1, hss, hrest⟩ :=
    hcascade chart config input config' step steps sc hc c6 hcomp legal hσ external hsm hmulti
  have hstep : IsStep chart SemanticsVariant.statemate config input step := by
    cases hsm with
    | step _ _ _ _ _ hstep _ => exact hstep
  obtain ⟨te, hte, htev⟩ := he
  exact ⟨e, (hstep.1 te hte).2.2 e htev, config1,
    ⟨_, StatemateSuperstep.step _ _ _ _ (fun hs => List.cons_ne_nil _ _ hs.1)
      (isStep_eventPart sc legal hσ hstep ⟨te, hte, htev⟩ hnot) hss⟩, hrest⟩

-- theorem3Split_statement gives theorem3External_statement: charts
-- without completion transitions are theorem3External_of_c1; otherwise
-- a reaction whose first step takes transitions of one event is a
-- reaction to that event alone, and one whose first step takes two
-- events splits into a single-event reaction and a reaction to fewer
-- events.
theorem theorem3External_of_split (hsplit : theorem3Split_statement) :
    theorem3External_statement := by
  intro chart config input config' sc hc c6 legal hσ hinput external hsm
  by_cases c1 : C1 chart
  · exact theorem3External_of_c1 chart config input config' sc c1 hc c6 legal hσ hinput external hsm
  have hcomp : ∃ t ∈ chart.transitions, t.isCompletion :=
    Classical.byContradiction fun hno => c1 fun t ht htc => hno ⟨t, ht, htc⟩
  suffices key : ∀ (n : Nat) (U : List String), U.length ≤ n ->
      ∀ (config input config' : List String), (∀ x ∈ input, x ∈ U) ->
      LegalConfiguration chart.root config -> StatemateStable chart ⟨config, []⟩ -> input ≠ [] ->
      (∀ e ∈ input, e ∉ internalEvents chart) -> StatemateOutcome chart config input config' ->
      Relation.TransGen (SingleEventLeadsto chart) ⟨config, []⟩ ⟨config', []⟩ from
    key input.length input (Nat.le_refl _) config input config' (fun _ hx => hx) legal hσ hinput
      external hsm
  intro n
  induction n with
  | zero =>
      intro U hU config input config' hcov _ _ hinput _ _
      obtain ⟨x, hx⟩ := List.exists_mem_of_ne_nil _ hinput
      have hxU := hcov x hx
      rw [List.eq_nil_of_length_eq_zero (Nat.le_zero.mp hU)] at hxU
      exact absurd hxU List.not_mem_nil
  | succ n ih =>
      intro U hU config input config' hcov legal hσ hinput external ⟨steps, hsm⟩
      cases steps with
      | nil =>
          cases hsm with
          | stable _ hs => exact absurd hs.1 hinput
      | cons step steps =>
          by_cases hmulti : ∃ t ∈ step, ∃ u ∈ step, t.event ≠ u.event
          · obtain ⟨e, he, config1, ⟨steps1, h1⟩, hrest⟩ :=
              hsplit chart config input config' step steps sc hc c6 hcomp legal hσ external hsm
                hmulti
            have lead := singleEventLeadsto_of_reaction hσ h1
            rcases hrest with rfl | ⟨input', hne', hsub', hsm'⟩
            · exact Relation.TransGen.single lead
            · have hlen := List.length_erase_of_mem (hcov e he)
              refine Relation.TransGen.trans (Relation.TransGen.single lead)
                (ih (U.erase e) (by omega) config1 input' config' (fun x hx => ?_)
                  (legal_of_statemateSuperstep sc h1 legal) (statemateSuperstep_stable h1) hne'
                  (fun x hx => external x (hsub' x hx).1) hsm')
              exact (List.mem_erase_of_ne (hsub' x hx).2).mpr (hcov x (hsub' x hx).1)
          · -- The first step takes transitions of one event e only.
            have hone : ∃ e ∈ input, ∀ t ∈ step, t.event = some e := by
              by_cases hnil : step = []
              · obtain ⟨e, he⟩ := List.exists_mem_of_ne_nil _ hinput
                exact ⟨e, he, fun t ht => absurd (hnil ▸ ht) List.not_mem_nil⟩
              · obtain ⟨t0, ht0⟩ := List.exists_mem_of_ne_nil _ hnil
                obtain ⟨e, he, hev0⟩ := event_of_reaction hσ hsm ht0
                refine ⟨e, he, fun t ht => ?_⟩
                rw [← hev0]
                exact Classical.byContradiction fun hne => hmulti ⟨t, ht, t0, ht0, hne⟩
            obtain ⟨e, he, hev⟩ := hone
            exact Relation.TransGen.single
              (singleEventLeadsto_of_reaction hσ (statemateReaction_single he hev hsm))

end SC
