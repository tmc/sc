import SC.WellFormed

namespace SC

-- Steps keep configurations legal (Eshuis 2009, Sect. 2.1, 2.2.1). The
-- default completion of a nonempty consistent set of states is a legal
-- configuration, and so is the configuration a consistent step reaches
-- from a legal one when the default completion of each transition's
-- targets is legal.

-- Parents.

theorem isAncestor_of_parentOf {root : State} (unique : UniqueLabels root) {s p : String}
    (h : root.parentOf s = some p) : IsAncestor root p s := by
  obtain ⟨q, hq⟩ := pathToRoot_of_parentOf unique h
  refine isAncestor_of_mem_path hq (by simp) ?_
  rintro rfl
  have := (List.nodup_append.mp (pathToRoot_nodup' unique hq)).2.1
  simp at this

theorem parentOf_child {root st c : State} (unique : UniqueLabels root) (hst : Subtree st root)
    (hc : c ∈ st.children) : root.parentOf c.label = some st.label := by
  obtain ⟨p, hp⟩ := pathToRoot_of_hasLabel (hasLabel_of_subtree hst)
  obtain ⟨q, rfl⟩ := pathToRoot_last unique hp
  apply parentOf_eq (q := q)
  simpa using pathToRoot_child unique hst hc hp

-- A state within a whose parent is not within a is a.
theorem eq_of_within_of_parentOf {root : State} (unique : UniqueLabels root) {s p a : String}
    (hp : root.parentOf s = some p) (hs : Within root s a) (hpa : ¬ Within root p a) : s = a := by
  rcases hs with h | h
  · exact h
  · exfalso
    obtain ⟨q, hq⟩ := pathToRoot_of_parentOf unique hp
    obtain ⟨ha, hne⟩ := mem_path_of_isAncestor hq h
    have ha' : a ∈ q ++ [p] := by
      simp only [List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at ha ⊢
      rcases ha with ha | ha | ha
      · exact Or.inl ha
      · exact Or.inr ha
      · exact absurd ha hne
    exact hpa (within_of_mem_path (pathToRoot_prefix root unique hq) ha')

-- Among a state and its descendants in xs, take one with no further
-- descendant in xs. A new head only displaces the old choice if deeper.
private theorem deepestWithin {root : State} (unique : UniqueLabels root)
    (a : String) (xs : List String) :
    ∃ b, (b = a ∨ b ∈ xs) ∧ Within root b a ∧ ∀ c ∈ xs, ¬ IsAncestor root b c := by
  induction xs with
  | nil => exact ⟨a, Or.inl rfl, Or.inl rfl, by simp⟩
  | cons x xs ih =>
    obtain ⟨b, hb, hba, hmin⟩ := ih
    by_cases h : IsAncestor root b x
    · refine ⟨x, Or.inr List.mem_cons_self, within_transitive root unique (Or.inr h) hba, ?_⟩
      intro c hc
      rcases List.mem_cons.mp hc with rfl | hc
      · exact not_ancestor_self _ _
      · exact fun hxc => hmin c hc (isAncestor_transitive root unique b _ c h hxc)
    · refine ⟨b, ?_, hba, ?_⟩
      · exact hb.imp_right (List.mem_cons_of_mem x)
      · intro c hc
        rcases List.mem_cons.mp hc with rfl | hc
        · exact h
        · exact hmin c hc

-- A legal configuration contains all ancestors of each active state.
-- Checking just the minimal sources therefore gives the same answer.
theorem relevant_minimalSources_iff {root : State} (unique : UniqueLabels root)
    {config : List String} (legal : LegalConfiguration root config) (t : Transition) :
    Relevant config (t.withMinimalSources root) ↔ Relevant config t := by
  constructor
  · intro h a ha
    obtain ⟨b, hb, hba, hmin⟩ := deepestWithin unique a t.sources
    have hb' : b ∈ t.sources := hb.elim (fun e => e.symm ▸ ha) id
    have active := h b (mem_minimalSources.mpr ⟨hb', hmin⟩)
    rcases hba with rfl | hba
    · exact active
    · obtain ⟨path, hp⟩ := pathToRoot_of_isAncestor hba
      exact mem_config_of_mem_path unique legal _ (Nat.le_refl _) active hp a
        (mem_path_of_isAncestor hp hba).1
  · exact fun h a ha => h a (mem_minimalSources.mp ha).1

-- Scopes.

theorem inScope_iff {root : State} {t : Transition} {sc : String}
    (h : transitionScope root t = some sc) {s : String} :
    InScope root t s ↔ Within root s sc := by
  constructor
  · rintro ⟨sc', hsc', hw⟩
    rw [Option.mem_def, h] at hsc'
    cases hsc'
    exact hw
  · exact fun hw => ⟨sc, h, hw⟩

-- The scope of one of two distinct consistent transitions does not lie
-- within the other's.
theorem not_within_scope {root : State} {t u : Transition} {a b : String}
    (hc : TransitionsConsistent root t u) (hne : t ≠ u) (ha : transitionScope root t = some a)
    (hb : transitionScope root u = some b) : ¬ Within root a b := by
  rcases hc with h | ⟨a', ha', b', hb', horth⟩
  · exact absurd h hne
  · rw [Option.mem_def, ha] at ha'
    rw [Option.mem_def, hb] at hb'
    cases ha'
    cases hb'
    rintro (rfl | h)
    · exact horth.1 (Or.inl rfl)
    · exact horth.1 (Or.inr (Or.inr h))

-- Default completion.

theorem Entered.last {closed : List String} {st sub : State} (h : Entered closed st sub) :
    sub = st ∨ ∃ p, Entered closed st p ∧ sub ∈ completeChildren p closed := by
  induction h with
  | refl => exact Or.inl rfl
  | child st c sub hc _ ih =>
      rcases ih with rfl | ⟨p, hp, hsub⟩
      · exact Or.inr ⟨st, Entered.refl st, hc⟩
      · exact Or.inr ⟨p, Entered.child st c p hc hp, hsub⟩

-- A child of st entered from the root is entered from st.
theorem mem_completeChildren_of_entered {root st c : State} (unique : UniqueLabels root)
    {closed : List String} (hst : Subtree st root) (hc : c ∈ st.children)
    (h : Entered closed root c) : c ∈ completeChildren st closed := by
  rcases h.last with rfl | ⟨p, hp, hcp⟩
  · have := (mem_path_of_isAncestor (pathToRoot_self c) (isAncestor_of_child unique hst hc))
    simp at this
  · have hps := subtree_of_entered hp
    have h2 := parentOf_child unique hst hc
    rw [parentOf_child unique hps (mem_children_of_completeChildren hcp)] at h2
    have : p = st := subtree_unique unique hps hst (Option.some.inj h2)
    subst this
    exact hcp

-- Below an OR state, completeWithFuel enters at most one child when
-- closed holds the paths to a consistent set of states.
theorem eq_of_completeChildren_or {root st : State} (unique : UniqueLabels root)
    (hst : Subtree st root) (hk : st.kind = StateKind.or) {states closed : List String}
    (hcons : ConsistentSet root states)
    (hclosed : ∀ y, y ∈ closed ↔ ∃ x ∈ states, ∃ px, root.pathToRoot x = some px ∧ y ∈ px)
    {a b : State} (ha : a ∈ completeChildren st closed) (hb : b ∈ completeChildren st closed) :
    a = b := by
  unfold completeChildren at ha hb
  rw [hk] at ha hb
  generalize hf : st.children.filter (fun child => closed.contains child.label) = f at ha hb
  cases f with
  | nil => exact Option.some.inj ((Option.mem_toList.mp ha).symm.trans (Option.mem_toList.mp hb))
  | cons c cs =>
      have ha' : a ∈ st.children.filter (fun child => closed.contains child.label) := hf ▸ ha
      have hb' : b ∈ st.children.filter (fun child => closed.contains child.label) := hf ▸ hb
      rw [List.mem_filter] at ha' hb'
      apply Classical.byContradiction
      intro hab
      have hne : a.label ≠ b.label := fun h =>
        hab (subtree_unique unique (subtree_of_mem_children hst ha'.1)
          (subtree_of_mem_children hst hb'.1) h)
      obtain ⟨x, hx, px, hpx, hax⟩ := (hclosed a.label).mp (by simpa using ha'.2)
      obtain ⟨y, hy, py, hpy, hby⟩ := (hclosed b.label).mp (by simpa using hb'.2)
      have := (consistent_iff_of_children unique hst ha'.1 hb'.1 hne (within_of_mem_path hpx hax)
        (within_of_mem_path hpy hby)).mp (hcons x hx y hy)
      rw [hk] at this
      cases this

-- The default completion of a nonempty consistent set of states is a
-- legal configuration.
theorem legal_defaultCompletion {root : State} (unique : UniqueLabels root)
    (defaults : AllOrStatesHaveDefault root) (leaves : BasicLeaves root) {states : List String}
    (hne : states ≠ []) (hlabels : ∀ x ∈ states, x ∈ root.allLabels)
    (hcons : ConsistentSet root states) :
    LegalConfiguration root (root.defaultCompletion states) := by
  obtain ⟨closed, hclosed⟩ : ∃ closed : List String, ∀ y, y ∈ closed ↔
      ∃ x ∈ states, ∃ px, root.pathToRoot x = some px ∧ y ∈ px := by
    refine ⟨states.flatMap (fun s => (root.pathToRoot s).getD []), fun y => ?_⟩
    simp only [List.mem_flatMap]
    constructor
    · rintro ⟨x, hx, hy⟩
      cases hpx : root.pathToRoot x with
      | none => simp [hpx] at hy
      | some px => exact ⟨x, hx, px, hpx, by simpa [hpx] using hy⟩
    · rintro ⟨x, hx, px, hpx, hy⟩
      exact ⟨x, hx, by simp [hpx, hy]⟩
  have hin : ∀ s, s ∈ root.defaultCompletion states ↔ InDefaultCompletion root states s :=
    fun s => mem_defaultCompletion root states s unique defaults leaves hlabels
  have hent : ∀ s, s ∈ root.defaultCompletion states ↔
      ∃ sub, Entered closed root sub ∧ sub.label = s :=
    fun s => (hin s).trans (entered_iff_inDefaultCompletion unique defaults leaves hne
      (fun x hx => hasLabel_of_mem_allLabels (hlabels x hx)) hclosed).symm
  have hentered : ∀ st, Subtree st root -> st.label ∈ root.defaultCompletion states ->
      Entered closed root st := by
    intro st hst hs
    obtain ⟨sub, hsub, hl⟩ := (hent _).mp hs
    have := subtree_unique unique (subtree_of_entered hsub) hst hl
    subst this
    exact hsub
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro s hs
    obtain ⟨sub, hsub, rfl⟩ := (hent s).mp hs
    exact mem_allLabels_of_hasLabel (hasLabel_of_subtree (subtree_of_entered hsub))
  · exact (hent _).mpr ⟨root, Entered.refl root, rfl⟩
  · intro s hs p hp
    exact (hin p).mpr (InDefaultCompletion.parent s p ((hin s).mp hs) hp)
  · intro s hs hkind _
    obtain ⟨st, hsub, rfl⟩ := (hent s).mp hs
    have hst := subtree_of_entered hsub
    rw [kindOf_of_subtree unique hst] at hkind
    have hk : st.kind = StateKind.or := Option.some.inj hkind
    rw [childrenOf_of_subtree unique hst]
    apply length_eq_one_of_nodup
      ((nodup_childLabels (uniqueLabels_of_subtree hst unique)).sublist List.filter_sublist)
    · -- The default child, or the child on the path to a state, is entered.
      obtain ⟨c, hc⟩ : ∃ c, c ∈ completeChildren st closed := by
        unfold completeChildren
        rw [hk]
        generalize hf : st.children.filter (fun child => closed.contains child.label) = f
        cases f with
        | nil =>
            cases allOrStatesHaveDefault_of_subtree hst defaults with
            | intro _ hdef _ =>
                obtain ⟨d, hd, hdmem⟩ := hdef hk
                obtain ⟨c, hfind⟩ : ∃ c, st.children.find?
                    (fun child => some child.label == st.defaultTarget) = some c := by
                  apply Option.isSome_iff_exists.mp
                  rw [List.find?_isSome]
                  obtain ⟨c0, hc0, hl0⟩ := List.mem_map.mp hdmem
                  exact ⟨c0, hc0, by simp [hl0, hd]⟩
                exact ⟨c, Option.mem_toList.mpr hfind⟩
        | cons c _ => exact ⟨c, List.mem_cons_self⟩
      apply List.ne_nil_of_mem (a := c.label)
      rw [List.mem_filter]
      refine ⟨List.mem_map_of_mem (mem_children_of_completeChildren hc), ?_⟩
      simpa using (hent c.label).mpr ⟨c, hsub.tail hc, rfl⟩
    · intro a ha b hb
      rw [List.mem_filter] at ha hb
      obtain ⟨ca, hca, rfl⟩ := List.mem_map.mp ha.1
      obtain ⟨cb, hcb, rfl⟩ := List.mem_map.mp hb.1
      have hea := hentered ca (subtree_of_mem_children hst hca) (by simpa using ha.2)
      have heb := hentered cb (subtree_of_mem_children hst hcb) (by simpa using hb.2)
      rw [eq_of_completeChildren_or unique hst hk hcons hclosed
        (mem_completeChildren_of_entered unique hst hca hea)
        (mem_completeChildren_of_entered unique hst hcb heb)]
  · intro s hs hkind child hchild
    exact (hin child).mpr (InDefaultCompletion.andChild s child ((hin s).mp hs) hkind hchild)

-- The initial configuration dcomp({root}) is legal.
theorem legal_initialConfiguration {root : State} (unique : UniqueLabels root)
    (defaults : AllOrStatesHaveDefault root) (leaves : BasicLeaves root) :
    LegalConfiguration root root.initialConfiguration :=
  legal_defaultCompletion unique defaults leaves (List.cons_ne_nil _ _)
    (fun x hx => by
      rw [List.mem_singleton.mp hx]
      exact mem_allLabels_of_hasLabel (HasLabel.self root))
    (fun a ha b hb => by
      rw [List.mem_singleton.mp ha, List.mem_singleton.mp hb]
      exact Or.inl (Or.inl rfl))

-- Steps.

-- The configuration a consistent step reaches from a legal one is legal
-- when each transition's scope is active and in the default completion
-- of its targets, which is legal.
theorem legal_nextConfig {root : State} (unique : UniqueLabels root) {config : List String}
    (legal : LegalConfiguration root config) {step : List Transition}
    (hsc : ∀ t ∈ step, ∃ sc, transitionScope root t = some sc ∧ sc ∈ config ∧
      sc ∈ root.defaultCompletion t.targets)
    (hD : ∀ t ∈ step, LegalConfiguration root (root.defaultCompletion t.targets))
    (hcons : ConsistentStep root step) :
    LegalConfiguration root (nextConfig root config step) := by
  have mem : ∀ s, s ∈ nextConfig root config step ↔
      (s ∈ config ∧ ∀ t ∈ step, ¬ InScope root t s) ∨
        ∃ t ∈ step, s ∈ root.defaultCompletion t.targets ∧ InScope root t s := by
    intro s
    rw [mem_nextConfig]
    apply or_congr Iff.rfl
    simp only [entered, List.mem_filter, decide_eq_true_eq]
  -- A state in the scope of t whose parent is not is the scope of t.
  have hscope : ∀ t ∈ step, ∀ {s p : String}, root.parentOf s = some p -> InScope root t s ->
      ¬ InScope root t p -> s ∈ config ∧ s ∈ root.defaultCompletion t.targets := by
    intro t ht s p hp hs hnp
    obtain ⟨sc, hsct, hscC, hscD⟩ := hsc t ht
    have := eq_of_within_of_parentOf unique hp ((inScope_iff hsct).mp hs)
      (fun h => hnp ((inScope_iff hsct).mpr h))
    subst this
    exact ⟨hscC, hscD⟩
  -- The children of a state in the scope of t are in it.
  have hchild : ∀ t ∈ step, ∀ {s p : String}, root.parentOf s = some p -> InScope root t p ->
      InScope root t s := by
    intro t ht s p hp hin
    obtain ⟨sc, hsct, -⟩ := hsc t ht
    exact (inScope_iff hsct).mpr (within_transitive root unique
      (Or.inr (isAncestor_of_parentOf unique hp)) ((inScope_iff hsct).mp hin))
  have hlabels : ∀ s ∈ nextConfig root config step, s ∈ root.allLabels := by
    intro s hs
    rcases (mem s).mp hs with ⟨hc, _⟩ | ⟨t, ht, hd, _⟩
    · exact legal.1 s hc
    · exact (hD t ht).1 s hd
  refine ⟨hlabels, ?_, ?_, ?_, ?_⟩
  · by_cases hex : ∃ t ∈ step, InScope root t root.label
    · obtain ⟨t, ht, hin⟩ := hex
      exact (mem _).mpr (Or.inr ⟨t, ht, (hD t ht).2.1, hin⟩)
    · exact (mem _).mpr (Or.inl ⟨legal.2.1, fun t ht hin => hex ⟨t, ht, hin⟩⟩)
  · intro s hs p hp
    rcases (mem s).mp hs with ⟨hc, hout⟩ | ⟨t, ht, hd, hin⟩
    · exact (mem p).mpr (Or.inl ⟨legal.2.2.1 s hc p hp,
        fun u hu hup => hout u hu (hchild u hu hp hup)⟩)
    · by_cases hpin : InScope root t p
      · exact (mem p).mpr (Or.inr ⟨t, ht, (hD t ht).2.2.1 s hd p hp, hpin⟩)
      · refine (mem p).mpr (Or.inl ⟨legal.2.2.1 s (hscope t ht hp hin hpin).1 p hp,
          fun u hu hup => ?_⟩)
        by_cases hut : u = t
        · subst hut
          exact hpin hup
        · obtain ⟨sct, hsct, -⟩ := hsc t ht
          obtain ⟨scu, hscu, -⟩ := hsc u hu
          have hs_eq := eq_of_within_of_parentOf unique hp ((inScope_iff hsct).mp hin)
            (fun h => hpin ((inScope_iff hsct).mpr h))
          apply not_within_scope (hcons t ht u hu) (Ne.symm hut) hsct hscu
          rw [← hs_eq]
          exact (inScope_iff hscu).mp (hchild u hu hp hup)
  · intro s hs hkind hnonempty
    obtain ⟨st, hst, rfl⟩ := exists_subtree_of_hasLabel (hasLabel_of_mem_allLabels (hlabels s hs))
    have hch := childrenOf_of_subtree unique hst
    have hparent : ∀ c ∈ st.children, root.parentOf c.label = some st.label :=
      fun c hc => parentOf_child unique hst hc
    rw [hch] at hnonempty ⊢
    have hnodup := (nodup_childLabels (uniqueLabels_of_subtree hst unique)).sublist
      (List.filter_sublist (p := (nextConfig root config step).contains))
    rcases (mem st.label).mp hs with ⟨hc, hout⟩ | ⟨t, ht, hd, hin⟩
    · -- st stays active outside every scope: its active child stays.
      have hone := legal.2.2.2.1 st.label hc hkind (by rw [hch]; exact hnonempty)
      rw [hch] at hone
      obtain ⟨w, hw⟩ := List.length_eq_one_iff.mp hone
      have hwmem : w ∈ st.childLabels.filter config.contains := by rw [hw]; simp
      rw [List.mem_filter] at hwmem
      obtain ⟨c0, hc0, rfl⟩ := List.mem_map.mp hwmem.1
      have hsub : ∀ c ∈ st.children, c.label ∈ nextConfig root config step -> c.label ∈ config := by
        intro c hc' hcn
        rcases (mem _).mp hcn with ⟨h, _⟩ | ⟨v, hv, _, hinv⟩
        · exact h
        · exact (hscope v hv (hparent c hc') hinv (hout v hv)).1
      apply length_eq_one_of_nodup hnodup
      · apply List.ne_nil_of_mem (a := c0.label)
        rw [List.mem_filter]
        refine ⟨List.mem_map_of_mem hc0, ?_⟩
        have : c0.label ∈ nextConfig root config step := by
          by_cases hex : ∃ u ∈ step, InScope root u c0.label
          · obtain ⟨u, hu, hinu⟩ := hex
            exact (mem _).mpr (Or.inr ⟨u, hu,
              (hscope u hu (hparent c0 hc0) hinu (hout u hu)).2, hinu⟩)
          · exact (mem _).mpr (Or.inl ⟨by simpa using hwmem.2,
              fun u hu hinu => hex ⟨u, hu, hinu⟩⟩)
        simpa using this
      · have honly : ∀ a ∈ st.childLabels.filter (nextConfig root config step).contains,
            a = c0.label := by
          intro a ha
          rw [List.mem_filter] at ha
          obtain ⟨c, hc', rfl⟩ := List.mem_map.mp ha.1
          have : c.label ∈ st.childLabels.filter config.contains :=
            List.mem_filter.mpr ⟨ha.1, by simpa using hsub c hc' (by simpa using ha.2)⟩
          rw [hw] at this
          simpa using this
        intro a ha b hb
        rw [honly a ha, honly b hb]
    · -- st was entered by t: its children are those of dcomp(target(t)).
      have hiff : ∀ c ∈ st.children, c.label ∈ nextConfig root config step ↔
          c.label ∈ root.defaultCompletion t.targets := by
        intro c hc'
        have hct := hchild t ht (hparent c hc') hin
        constructor
        · intro hcn
          rcases (mem _).mp hcn with ⟨_, hout'⟩ | ⟨u, hu, hdu, hinu⟩
          · exact absurd hct (hout' t ht)
          · by_cases hut : u = t
            · subst hut
              exact hdu
            · exact (inScope_disjoint unique (hcons u hu t ht) hut hinu hct).elim
        · exact fun hdc => (mem _).mpr (Or.inr ⟨t, ht, hdc, hct⟩)
      have hfilter : st.childLabels.filter (nextConfig root config step).contains =
          st.childLabels.filter (root.defaultCompletion t.targets).contains := by
        apply List.filter_congr
        intro x hx
        obtain ⟨c, hc', rfl⟩ := List.mem_map.mp hx
        rw [Bool.eq_iff_iff, List.contains_iff_mem, List.contains_iff_mem]
        exact hiff c hc'
      rw [hfilter]
      have := (hD t ht).2.2.2.1 st.label hd hkind (by rw [hch]; exact hnonempty)
      rwa [hch] at this
  · intro s hs hkind child hchildIn
    obtain ⟨st, hst, rfl⟩ := exists_subtree_of_hasLabel (hasLabel_of_mem_allLabels (hlabels s hs))
    have hch := childrenOf_of_subtree unique hst
    have hchildIn' := hchildIn
    rw [hch] at hchildIn'
    obtain ⟨c, hc', rfl⟩ := List.mem_map.mp hchildIn'
    have hpc := parentOf_child unique hst hc'
    rcases (mem st.label).mp hs with ⟨hstC, hout⟩ | ⟨t, ht, hd, hin⟩
    · have hcC := legal.2.2.2.2 st.label hstC hkind c.label hchildIn
      by_cases hex : ∃ u ∈ step, InScope root u c.label
      · obtain ⟨u, hu, hinu⟩ := hex
        exact (mem _).mpr (Or.inr ⟨u, hu, (hscope u hu hpc hinu (hout u hu)).2, hinu⟩)
      · exact (mem _).mpr (Or.inl ⟨hcC, fun u hu hinu => hex ⟨u, hu, hinu⟩⟩)
    · exact (mem _).mpr (Or.inr ⟨t, ht, (hD t ht).2.2.2.2 st.label hd hkind c.label hchildIn,
        hchild t ht hpc hin⟩)

-- A state containing an active state is active.
theorem mem_of_within {root : State} (unique : UniqueLabels root) {config : List String}
    (legal : LegalConfiguration root config) {s a : String} (hs : s ∈ config)
    (h : Within root s a) : a ∈ config := by
  rcases h with rfl | h
  · exact hs
  · obtain ⟨path, hpath⟩ := pathToRoot_of_hasLabel (hasLabel_of_mem_allLabels (legal.1 s hs))
    exact mem_config_of_mem_path unique legal _ (Nat.le_refl _) hs hpath a
      (mem_path_of_isAncestor hpath h).1

/-- Every step of a statechart preserves legality. The proof uses the
consistency of each transition's targets (Sect. 2.2.1). -/
theorem legal_nextConfig_of_isStep {chart : Chart} (sc : IsStatechart chart) {variant : SemanticsVariant}
    {config input : List String} {step : List Transition}
    (legal : LegalConfiguration chart.root config)
    (hstep : IsStep chart variant config input step) :
    LegalConfiguration chart.root (nextConfig chart.root config step) := by
  have hD : ∀ t ∈ step, LegalConfiguration chart.root (chart.root.defaultCompletion t.targets) :=
    fun t ht => legal_defaultCompletion sc.unique sc.orDefaults sc.leaves
      (sc.targets t (hstep.1 t ht).1).1 (sc.targets t (hstep.1 t ht).1).2
      (sc.consistentTargets t (hstep.1 t ht).1)
  refine legal_nextConfig sc.unique legal (fun t ht => ?_) hD hstep.2.1
  have htr := (hstep.1 t ht).1
  obtain ⟨hsne, hsl⟩ := sc.sources t htr
  obtain ⟨htne, htl⟩ := sc.targets t htr
  obtain ⟨scope, hscope⟩ := transitionScope_isSome (root := chart.root) (t := t)
    (by simp [hsne])
    (fun x hx => hasLabel_of_mem_allLabels (by
      rcases List.mem_append.mp hx with h | h
      · exact hsl x h
      · exact htl x h))
  obtain ⟨s, hs⟩ := List.exists_mem_of_ne_nil t.sources hsne
  obtain ⟨u, hu⟩ := List.exists_mem_of_ne_nil t.targets htne
  refine ⟨scope, hscope, mem_of_within sc.unique legal ((hstep.1 t ht).2.1 s hs)
    (within_of_transitionScope hscope (List.mem_append_left _ hs)), ?_⟩
  exact mem_of_within sc.unique (hD t ht)
    ((mem_defaultCompletion chart.root t.targets u sc.unique sc.orDefaults sc.leaves htl).mpr
      (InDefaultCompletion.base u hu))
    (within_of_transitionScope hscope (List.mem_append_right _ hu))

end SC
