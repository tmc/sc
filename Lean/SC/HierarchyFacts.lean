import SC.Step

namespace SC

-- Facts about the state hierarchy (Eshuis 2009, Sect. 2.1, 2.2): paths
-- to the root, ancestry, least common ancestors, orthogonality, the
-- scopes of transitions, configurations and default completion. Most
-- assume UniqueLabels.

-- Paths.

theorem size_pos (state : State) : 0 < state.size := by
  obtain ⟨_, _, children, _, _⟩ := state
  simp [State.size]

theorem size_lt_of_mem_children {state child : State} (h : child ∈ state.children) :
    child.size < state.size := by
  obtain ⟨_, _, children, _, _⟩ := state
  have hle : ∀ cs : List State, child ∈ cs -> child.size ≤ State.sizeList cs := by
    intro cs
    induction cs with
    | nil => simp
    | cons c cs ih =>
        intro hc
        simp only [State.sizeList]
        rcases List.mem_cons.mp hc with rfl | hc
        · omega
        · have := ih hc
          omega
  have := hle children h
  simp only [State.size]
  omega

theorem hasLabel_of_mem_allLabelsWithFuel :
    ∀ (fuel : Nat) (state : State) (label : String),
      label ∈ State.allLabelsWithFuel fuel state -> HasLabel state label := by
  intro fuel
  induction fuel with
  | zero =>
      intro state label h
      simp only [State.allLabelsWithFuel, List.mem_singleton] at h
      subst h
      exact HasLabel.self state
  | succ fuel ih =>
      intro state label h
      simp only [State.allLabelsWithFuel, List.mem_cons, List.mem_flatMap] at h
      rcases h with rfl | ⟨child, hc, hl⟩
      · exact HasLabel.self state
      · exact HasLabel.child state child label hc (ih child label hl)

theorem hasLabel_of_mem_allLabels {root : State} {label : String}
    (h : label ∈ root.allLabels) : HasLabel root label :=
  hasLabel_of_mem_allLabelsWithFuel _ root label h

theorem mem_allLabelsWithFuel {label : String} :
    ∀ {state : State}, HasLabel state label ->
      ∀ fuel, state.size ≤ fuel + 1 -> label ∈ State.allLabelsWithFuel fuel state := by
  intro state h
  induction h with
  | self state =>
      intro fuel _
      cases fuel <;> simp [State.allLabelsWithFuel]
  | child state child label hc _ ih =>
      intro fuel hf
      have hlt := size_lt_of_mem_children hc
      have hpos := size_pos child
      cases fuel with
      | zero => omega
      | succ fuel =>
          simp only [State.allLabelsWithFuel, List.mem_cons, List.mem_flatMap]
          exact Or.inr ⟨child, hc, ih fuel (by omega)⟩

-- Every state of the tree is in allLabels.
theorem mem_allLabels_of_hasLabel {root : State} {label : String} (h : HasLabel root label) :
    label ∈ root.allLabels :=
  mem_allLabelsWithFuel h _ (by omega)

theorem pathToRootWithFuel_head :
    ∀ (fuel : Nat) (state : State) (target : String) (path : List String),
      State.pathToRootWithFuel fuel state target = some path ->
      ∃ rest, path = state.label :: rest := by
  intro fuel state target path h
  cases fuel with
  | zero =>
      simp only [State.pathToRootWithFuel] at h
      split at h
      · cases h
        exact ⟨[], rfl⟩
      · cases h
  | succ fuel =>
      simp only [State.pathToRootWithFuel] at h
      split at h
      · cases h
        exact ⟨[], rfl⟩
      · obtain ⟨_, _, _, _, hchild, _⟩ := List.findSome?_eq_some_iff.mp h
        split at hchild
        · cases hchild
          exact ⟨_, rfl⟩
        · cases hchild

theorem pathToRootWithFuel_isSome {target : String} :
    ∀ {state : State}, HasLabel state target ->
      ∀ fuel, state.size ≤ fuel + 1 -> (State.pathToRootWithFuel fuel state target).isSome := by
  intro state h
  induction h with
  | self state =>
      intro fuel _
      cases fuel <;> simp [State.pathToRootWithFuel]
  | child state child label hc _ ih =>
      intro fuel hf
      by_cases heq : state.label = label
      · cases fuel <;> simp [State.pathToRootWithFuel, heq]
      · have hlt := size_lt_of_mem_children hc
        have hpos := size_pos child
        cases fuel with
        | zero => omega
        | succ fuel =>
            simp only [State.pathToRootWithFuel, heq, ↓reduceIte, List.isSome_findSome?,
              List.any_eq_true]
            refine ⟨child, hc, ?_⟩
            have := ih fuel (by omega)
            split <;> simp_all

theorem pathToRoot_head {root : State} {target : String} {path : List String}
    (h : root.pathToRoot target = some path) : ∃ rest, path = root.label :: rest :=
  pathToRootWithFuel_head _ root target path h

theorem pathToRoot_mem {root : State} {target : String} {path : List String}
    (h : root.pathToRoot target = some path) : target ∈ path :=
  pathToRootWithFuel_mem _ root target path h

theorem hasLabel_of_pathToRoot {root : State} {target : String} {path : List String}
    (h : root.pathToRoot target = some path) : ∀ label ∈ path, HasLabel root label :=
  pathToRootWithFuel_labels _ root target path h

-- Every state of the tree has a path from the root.
theorem pathToRoot_of_hasLabel {root : State} {target : String} (h : HasLabel root target) :
    ∃ path, root.pathToRoot target = some path :=
  Option.isSome_iff_exists.mp (pathToRootWithFuel_isSome h _ (by omega))

-- A path ends at its target.
theorem pathToRoot_last {root : State} (unique : UniqueLabels root) {target : String}
    {path : List String} (h : root.pathToRoot target = some path) :
    ∃ pre, path = pre ++ [target] := by
  obtain ⟨pre, post, hsplit⟩ := List.append_of_mem (pathToRoot_mem h)
  have h' := pathToRoot_prefix root unique (target := target) (pre := pre) (post := post)
    (by rw [← hsplit]; exact h)
  rw [h] at h'
  exact ⟨pre, Option.some.inj h'⟩

-- A path visits each state once.
theorem pathToRoot_nodup {root : State} (unique : UniqueLabels root) :
    ∀ (n : Nat) {target : String} {path : List String}, path.length ≤ n ->
      root.pathToRoot target = some path -> path.Nodup := by
  intro n
  induction n with
  | zero =>
      intro target path hlen h
      have := pathToRoot_mem h
      cases path with
      | nil => simp at this
      | cons => simp at hlen
  | succ n ih =>
      intro target path hlen h
      obtain ⟨pre, rfl⟩ := pathToRoot_last unique h
      have hnot : target ∉ pre := by
        intro hmem
        obtain ⟨a, b, rfl⟩ := List.append_of_mem hmem
        have h' := pathToRoot_prefix root unique (target := target) (label := target)
          (pre := a) (post := b ++ [target]) (by rw [h]; simp)
        rw [h] at h'
        have := congrArg List.length (Option.some.inj h')
        simp at this
      have hpre : pre.Nodup := by
        rcases List.eq_nil_or_concat pre with rfl | ⟨q, p, rfl⟩
        · exact List.nodup_nil
        · have h' := pathToRoot_prefix root unique (target := target) (label := p) (pre := q)
            (post := [target]) (by rw [h]; simp)
          rw [List.concat_eq_append]
          exact ih (by simp at hlen ⊢; omega) h'
      rw [List.nodup_append]
      exact ⟨hpre, by simp, fun a ha b hb => by simp at hb; subst hb; exact fun h => hnot (h ▸ ha)⟩

theorem pathToRoot_nodup' {root : State} (unique : UniqueLabels root) {target : String}
    {path : List String} (h : root.pathToRoot target = some path) : path.Nodup :=
  pathToRoot_nodup unique path.length (Nat.le_refl _) h

-- Ancestry read off paths.

theorem isAncestor_of_mem_path {root : State} {a t : String} {path : List String}
    (h : root.pathToRoot t = some path) (ha : a ∈ path) (hne : a ≠ t) : IsAncestor root a t := by
  unfold IsAncestor
  rw [h]
  exact ⟨ha, hne⟩

theorem mem_path_of_isAncestor {root : State} {a t : String} {path : List String}
    (h : root.pathToRoot t = some path) (ha : IsAncestor root a t) : a ∈ path ∧ a ≠ t := by
  unfold IsAncestor at ha
  rw [h] at ha
  exact ha

theorem pathToRoot_of_isAncestor {root : State} {a t : String} (ha : IsAncestor root a t) :
    ∃ path, root.pathToRoot t = some path := by
  unfold IsAncestor at ha
  split at ha
  · rename_i path hpath
    exact ⟨path, hpath⟩
  · exact ha.elim

theorem mem_path_of_within {root : State} {s a : String} {path : List String}
    (h : root.pathToRoot s = some path) (hw : Within root s a) : a ∈ path := by
  rcases hw with rfl | hw
  · exact pathToRoot_mem h
  · exact (mem_path_of_isAncestor h hw).1

theorem within_of_mem_path {root : State} {s a : String} {path : List String}
    (h : root.pathToRoot s = some path) (ha : a ∈ path) : Within root s a := by
  by_cases hne : a = s
  · exact Or.inl hne.symm
  · exact Or.inr (isAncestor_of_mem_path h ha hne)

-- The states on a path are linearly ordered by ancestry.
theorem ancestrallyRelated_of_mem_path {root : State} (unique : UniqueLabels root) {t : String}
    {path : List String} (h : root.pathToRoot t = some path) {a b : String}
    (ha : a ∈ path) (hb : b ∈ path) : AncestrallyRelated root a b := by
  have hnodup := pathToRoot_nodup' unique h
  obtain ⟨pre, post, rfl⟩ := List.append_of_mem ha
  have hpa := pathToRoot_prefix root unique h
  have haPre : a ∉ pre := fun hmem => by
    rw [List.nodup_append] at hnodup
    exact hnodup.2.2 a hmem a (by simp) rfl
  rcases List.mem_append.mp hb with hbPre | hbPost
  · refine Or.inr (Or.inr (isAncestor_of_mem_path hpa (by simp [hbPre]) ?_))
    rintro rfl
    exact haPre hbPre
  · rcases List.mem_cons.mp hbPost with rfl | hb
    · exact Or.inl rfl
    · obtain ⟨p, q, rfl⟩ := List.append_of_mem hb
      have hpb := pathToRoot_prefix root unique (target := t) (label := b)
        (pre := pre ++ a :: p) (post := q) (by rw [h]; simp)
      refine Or.inr (Or.inl (isAncestor_of_mem_path hpb (by simp) ?_))
      rintro rfl
      rw [List.nodup_append] at hnodup
      have := hnodup.2.1
      simp at this

-- Two states that a third lies within are ancestrally related.
theorem ancestrallyRelated_of_within {root : State} (unique : UniqueLabels root)
    {s a b : String} (ha : Within root s a) (hb : Within root s b) :
    AncestrallyRelated root a b := by
  rcases ha with rfl | ha
  · rcases hb with hb | hb
    · exact Or.inl hb
    · exact Or.inr (Or.inr hb)
  · obtain ⟨path, hpath⟩ := pathToRoot_of_isAncestor ha
    exact ancestrallyRelated_of_mem_path unique hpath (mem_path_of_within hpath (Or.inr ha))
      (mem_path_of_within hpath hb)

-- The path to s extends the path to each state s lies within.
theorem pathToRoot_append_of_within {root : State} (unique : UniqueLabels root)
    {s a : String} {path : List String} (h : root.pathToRoot s = some path)
    (hw : Within root s a) :
    ∃ pathA post, root.pathToRoot a = some pathA ∧ path = pathA ++ post := by
  obtain ⟨pre, post, rfl⟩ := List.append_of_mem (mem_path_of_within h hw)
  exact ⟨pre ++ [a], post, pathToRoot_prefix root unique h, by simp⟩

theorem orthogonal_symmetric {root : State} {a b : String} (h : Orthogonal root a b) :
    Orthogonal root b a :=
  ⟨fun hr => h.1 (ancestrallyRelated_symmetric root b a hr),
    splitByAndAncestor_symmetric root a b h.2⟩

theorem transitionsConsistent_symmetric {root : State} {a b : Transition}
    (h : TransitionsConsistent root a b) : TransitionsConsistent root b a := by
  rcases h with rfl | ⟨sa, hsa, sb, hsb, horth⟩
  · exact Or.inl rfl
  · exact Or.inr ⟨sb, hsb, sa, hsa, orthogonal_symmetric horth⟩

-- Least common ancestors.

theorem commonPrefix_append_cons {α : Type} [DecidableEq α] {u v : α} (huv : u ≠ v) :
    ∀ (c X Y : List α), commonPrefix (c ++ u :: X) (c ++ v :: Y) = c
  | [], X, Y => by simp [commonPrefix, huv]
  | x :: c, X, Y => by
      simp only [List.cons_append, commonPrefix, ↓reduceIte]
      rw [commonPrefix_append_cons huv c X Y]

-- Two lists neither of which is a prefix of the other diverge after a
-- common prefix.
theorem exists_diverge {α : Type} [DecidableEq α] :
    ∀ {xs ys : List α}, ¬ xs <+: ys -> ¬ ys <+: xs ->
      ∃ c u v X Y, u ≠ v ∧ xs = c ++ u :: X ∧ ys = c ++ v :: Y
  | [], _, h, _ => absurd (List.nil_prefix) h
  | _ :: _, [], _, h => absurd (List.nil_prefix) h
  | x :: xs, y :: ys, h1, h2 => by
      by_cases hxy : x = y
      · subst hxy
        obtain ⟨c, u, v, X, Y, huv, rfl, rfl⟩ :=
          exists_diverge (fun h => h1 ((List.prefix_cons_inj x).mpr h))
            (fun h => h2 ((List.prefix_cons_inj x).mpr h))
        exact ⟨x :: c, u, v, X, Y, huv, rfl, rfl⟩
      · exact ⟨[], x, y, xs, ys, hxy, rfl, rfl⟩

theorem mem_of_last? {α : Type} {x : α} : ∀ {l : List α}, last? l = some x -> x ∈ l
  | [], h => by simp [last?] at h
  | [y], h => by simp [last?] at h; simp [h]
  | _ :: y :: ys, h => List.mem_cons_of_mem _ (mem_of_last? (l := y :: ys) h)

-- The child under l on a path depends only on the path up to that child.
theorem directChildInPath_append {u l : String} :
    ∀ {c : List String} (X : List String), l ∈ c ->
      directChildInPath (c ++ u :: X) l = directChildInPath (c ++ [u]) l
  | [], _, h => by simp at h
  | [x], X, h => by
      simp at h
      subst h
      simp [directChildInPath]
  | x :: y :: c, X, h => by
      simp only [List.cons_append, directChildInPath]
      by_cases hx : x = l
      · simp [hx]
      · simp only [hx, ↓reduceIte]
        have hl : l ∈ y :: c := by
          rcases List.mem_cons.mp h with h | h
          · exact absurd h.symm hx
          · exact h
        have := directChildInPath_append (u := u) (c := y :: c) X hl
        simpa using this

theorem directChildInPath_last {u l : String} :
    ∀ {c : List String}, last? c = some l -> (c ++ [u]).Nodup ->
      directChildInPath (c ++ [u]) l = some u
  | [], h, _ => by simp [last?] at h
  | [x], h, _ => by
      simp [last?] at h
      subst h
      simp [directChildInPath]
  | x :: y :: c, h, hnodup => by
      have hl : last? (y :: c) = some l := h
      have hx : x ≠ l := by
        rintro rfl
        have hmem := mem_of_last? hl
        simp only [List.cons_append, List.nodup_cons] at hnodup
        exact hnodup.1 (by simp at hmem ⊢; rcases hmem with h | h <;> simp [h])
      simp only [List.cons_append, directChildInPath, hx, ↓reduceIte]
      have := directChildInPath_last (c := y :: c) (u := u) hl
        (by simp only [List.cons_append, List.nodup_cons] at hnodup ⊢; exact hnodup.2)
      simpa using this

-- States below two ancestrally unrelated states a and b are split by an
-- AND ancestor exactly when a and b are: the least common ancestor and
-- the children under it are those of a and b.
theorem splitByAndAncestor_iff_of_within {root : State} (unique : UniqueLabels root)
    {a b x y : String} {pathX pathY : List String}
    (hx : root.pathToRoot x = some pathX) (hy : root.pathToRoot y = some pathY)
    (hxa : Within root x a) (hyb : Within root y b) (hab : ¬ AncestrallyRelated root a b) :
    SplitByAndAncestor root x y ↔ SplitByAndAncestor root a b := by
  obtain ⟨pa, ra, hpa, rfl⟩ := pathToRoot_append_of_within unique hx hxa
  obtain ⟨pb, rb, hpb, rfl⟩ := pathToRoot_append_of_within unique hy hyb
  have hnab : ¬ pa <+: pb := by
    rintro ⟨k, rfl⟩
    rcases within_of_mem_path hpb (List.mem_append_left k (pathToRoot_mem hpa)) with h | h
    · exact hab (Or.inl h.symm)
    · exact hab (Or.inr (Or.inl h))
  have hnba : ¬ pb <+: pa := by
    rintro ⟨k, rfl⟩
    rcases within_of_mem_path hpa (List.mem_append_left k (pathToRoot_mem hpb)) with h | h
    · exact hab (Or.inl h)
    · exact hab (Or.inr (Or.inr h))
  obtain ⟨c, u, v, X, Y, huv, rfl, rfl⟩ := exists_diverge hnab hnba
  have hcx : commonPrefix ((c ++ u :: X) ++ ra) ((c ++ v :: Y) ++ rb) = c := by
    simpa using commonPrefix_append_cons huv c (X ++ ra) (Y ++ rb)
  have hcab : commonPrefix (c ++ u :: X) (c ++ v :: Y) = c := commonPrefix_append_cons huv c X Y
  simp only [SplitByAndAncestor, leastCommonAncestor, State.directChildUnder, hx, hy, hcx, hpa,
    hpb, hcab]
  cases hl : last? c with
  | none => exact Iff.rfl
  | some l =>
      have hlc := mem_of_last? hl
      have h1 := directChildInPath_append (u := u) (X ++ ra) hlc
      have h2 := directChildInPath_append (u := u) X hlc
      have h3 := directChildInPath_append (u := v) (Y ++ rb) hlc
      have h4 := directChildInPath_append (u := v) Y hlc
      simp only [List.append_assoc, List.cons_append] at h1 h3 ⊢
      rw [h1, h2, h3, h4]

theorem splitByAndAncestor_of_within {root : State} (unique : UniqueLabels root)
    {a b x y : String} {pathX pathY : List String}
    (hx : root.pathToRoot x = some pathX) (hy : root.pathToRoot y = some pathY)
    (hxa : Within root x a) (hyb : Within root y b) (hab : ¬ AncestrallyRelated root a b)
    (hxy : SplitByAndAncestor root x y) : SplitByAndAncestor root a b :=
  (splitByAndAncestor_iff_of_within unique hx hy hxa hyb hab).mp hxy

-- Consistent states below ancestrally unrelated states lie in different
-- regions of an AND state, and so do the states above them.
theorem orthogonal_of_within {root : State} (unique : UniqueLabels root)
    {a b x y : String} (hx : HasLabel root x) (hy : HasLabel root y)
    (hxa : Within root x a) (hyb : Within root y b) (hab : ¬ AncestrallyRelated root a b)
    (hxy : Consistent root x y) : Orthogonal root a b := by
  refine ⟨hab, ?_⟩
  obtain ⟨pathX, hpx⟩ := pathToRoot_of_hasLabel hx
  obtain ⟨pathY, hpy⟩ := pathToRoot_of_hasLabel hy
  rcases hxy with hrel | hsplit
  · exfalso
    rcases hrel with rfl | hxy | hyx
    · exact hab (ancestrallyRelated_of_within unique hxa hyb)
    · exact hab (ancestrallyRelated_of_within unique
        (within_transitive root unique (Or.inr hxy) hxa) hyb)
    · exact hab (ancestrallyRelated_of_within unique hxa
        (within_transitive root unique (Or.inr hyx) hyb))
  · exact splitByAndAncestor_of_within unique hpx hpy hxa hyb hab hsplit

-- Scopes.

theorem mapM_option_some {α β : Type} {f : α -> Option β} :
    ∀ {l : List α} {ps : List β}, l.mapM f = some ps ->
      ps.length = l.length ∧ (∀ x ∈ l, ∃ p ∈ ps, f x = some p) ∧
        ∀ p ∈ ps, ∃ x ∈ l, f x = some p
  | [], ps, h => by
      simp at h
      subst h
      simp
  | a :: l, ps, h => by
      simp only [List.mapM_cons] at h
      cases ha : f a with
      | none => simp [ha] at h
      | some p =>
          cases hl : l.mapM f with
          | none => simp [ha, hl] at h
          | some qs =>
              simp [ha, hl] at h
              subst h
              obtain ⟨hlen, hall, hback⟩ := mapM_option_some hl
              refine ⟨by simp [hlen], ?_, ?_⟩
              · intro x hx
                rcases List.mem_cons.mp hx with rfl | hx
                · exact ⟨p, by simp, ha⟩
                · obtain ⟨q, hq, hfq⟩ := hall x hx
                  exact ⟨q, by simp [hq], hfq⟩
              · intro q hq
                rcases List.mem_cons.mp hq with rfl | hq
                · exact ⟨a, by simp, ha⟩
                · obtain ⟨x, hx, hfx⟩ := hback q hq
                  exact ⟨x, by simp [hx], hfx⟩

theorem mapM_option_isSome {α β : Type} {f : α -> Option β} :
    ∀ {l : List α}, (∀ x ∈ l, (f x).isSome) -> ∃ ps, l.mapM f = some ps
  | [], _ => ⟨[], by simp⟩
  | a :: l, h => by
      obtain ⟨p, hp⟩ := Option.isSome_iff_exists.mp (h a (by simp))
      obtain ⟨qs, hqs⟩ := mapM_option_isSome (f := f) (l := l) (fun x hx => h x (by simp [hx]))
      exact ⟨p :: qs, by simp [List.mapM_cons, hp, hqs]⟩

theorem commonPrefix_prefix_left {α : Type} [DecidableEq α] :
    ∀ (xs ys : List α), commonPrefix xs ys <+: xs
  | [], _ => List.nil_prefix
  | _ :: _, [] => List.nil_prefix
  | x :: xs, y :: ys => by
      unfold commonPrefix
      split
      · exact (List.prefix_cons_inj x).mpr (commonPrefix_prefix_left xs ys)
      · exact List.nil_prefix

theorem commonPrefix_prefix_right {α : Type} [DecidableEq α] (xs ys : List α) :
    commonPrefix xs ys <+: ys :=
  commonPrefix_comm ys xs ▸ commonPrefix_prefix_left ys xs

theorem foldl_commonPrefix_prefix {α : Type} [DecidableEq α] :
    ∀ (paths : List (List α)) (acc : List α),
      paths.foldl commonPrefix acc <+: acc ∧ ∀ q ∈ paths, paths.foldl commonPrefix acc <+: q
  | [], acc => ⟨List.prefix_refl acc, by simp⟩
  | q :: qs, acc => by
      obtain ⟨h1, h2⟩ := foldl_commonPrefix_prefix qs (commonPrefix acc q)
      refine ⟨h1.trans (commonPrefix_prefix_left acc q), ?_⟩
      intro q' hq'
      rcases List.mem_cons.mp hq' with rfl | hq'
      · exact h1.trans (commonPrefix_prefix_right acc q')
      · exact h2 q' hq'

theorem foldl_commonPrefix_head {α : Type} [DecidableEq α] {r : α} :
    ∀ (paths : List (List α)) (acc : List α), (∃ t, acc = r :: t) ->
      (∀ q ∈ paths, ∃ t, q = r :: t) -> ∃ t, paths.foldl commonPrefix acc = r :: t
  | [], _, h, _ => h
  | q :: qs, acc, ⟨t, ht⟩, hq => by
      obtain ⟨t', ht'⟩ := hq q (by simp)
      apply foldl_commonPrefix_head qs _ ⟨commonPrefix t t', by subst ht ht'; simp [commonPrefix]⟩
      exact fun q' h => hq q' (by simp [h])

-- A transition's sources and targets lie within its scope.
theorem within_of_transitionScope {root : State} {t : Transition} {scope x : String}
    (h : transitionScope root t = some scope) (hx : x ∈ t.sources ++ t.targets) :
    Within root x scope := by
  unfold transitionScope at h
  split at h
  · rename_i path paths hpaths
    obtain ⟨_, hall, _⟩ := mapM_option_some hpaths
    obtain ⟨p, hp, hxp⟩ := hall x hx
    have hmem : scope ∈ paths.foldl commonPrefix path :=
      List.mem_reverse.mp (List.mem_of_find?_eq_some h)
    obtain ⟨h1, h2⟩ := foldl_commonPrefix_prefix paths path
    have hpre : paths.foldl commonPrefix path <+: p := by
      rcases List.mem_cons.mp hp with rfl | hp
      · exact h1
      · exact h2 p hp
    exact within_of_mem_path hxp (hpre.subset hmem)
  · cases h

-- A transition whose sources and targets are states has a scope.
theorem transitionScope_isSome {root : State} {t : Transition}
    (hne : t.sources ++ t.targets ≠ [])
    (hlabels : ∀ x ∈ t.sources ++ t.targets, HasLabel root x) :
    ∃ scope, transitionScope root t = some scope := by
  obtain ⟨ps, hps⟩ := mapM_option_isSome (f := root.pathToRoot) (l := t.sources ++ t.targets)
    (fun x hx => Option.isSome_iff_exists.mpr (pathToRoot_of_hasLabel (hlabels x hx)))
  obtain ⟨hlen, _, hback⟩ := mapM_option_some hps
  cases ps with
  | nil =>
      exact absurd (List.eq_nil_of_length_eq_zero (by simpa using hlen.symm)) hne
  | cons path paths =>
      have hheads : ∀ q ∈ path :: paths, ∃ rest, q = root.label :: rest := by
        intro q hq
        obtain ⟨x, _, hx⟩ := hback q hq
        exact pathToRoot_head hx
      obtain ⟨rest, hrest⟩ := foldl_commonPrefix_head paths path (hheads path (by simp))
        (fun q hq => hheads q (by simp [hq]))
      unfold transitionScope
      rw [hps]
      apply Option.isSome_iff_exists.mp
      rw [List.find?_isSome]
      exact ⟨root.label, by simp [hrest], by simp⟩

-- Each source and target of a transition is in its scope.
theorem inScope_of_mem {root : State} {t : Transition} {x : String}
    (hne : t.sources ++ t.targets ≠ [])
    (hlabels : ∀ y ∈ t.sources ++ t.targets, HasLabel root y)
    (hx : x ∈ t.sources ++ t.targets) : InScope root t x := by
  obtain ⟨scope, hscope⟩ := transitionScope_isSome hne hlabels
  exact ⟨scope, hscope, within_of_transitionScope hscope hx⟩

-- Distinct consistent transitions have disjoint scopes: no state is in
-- children*(scope(t)) for both.
theorem inScope_disjoint {root : State} (unique : UniqueLabels root) {a b : Transition}
    {s : String} (hc : TransitionsConsistent root a b) (hne : a ≠ b)
    (ha : InScope root a s) (hb : InScope root b s) : False := by
  rcases hc with h | ⟨sa, hsa, sb, hsb, horth⟩
  · exact hne h
  · obtain ⟨sa', hsa', hwa⟩ := ha
    obtain ⟨sb', hsb', hwb⟩ := hb
    rw [Option.mem_def] at hsa hsb hsa' hsb'
    rw [hsa] at hsa'
    rw [hsb] at hsb'
    cases hsa'
    cases hsb'
    exact horth.1 (ancestrallyRelated_of_within unique hwa hwb)

-- Two transitions that do not conflict, whose sources are consistent
-- and whose scopes are not ancestrally related, are consistent: their
-- scopes lie in different regions of an AND state.
theorem transitionsConsistent_of_scopes {root : State} (unique : UniqueLabels root)
    {a b : Transition} {sa sb x y : String}
    (hsa : transitionScope root a = some sa) (hsb : transitionScope root b = some sb)
    (hx : x ∈ a.sources) (hy : y ∈ b.sources) (hxl : HasLabel root x) (hyl : HasLabel root y)
    (hxy : Consistent root x y) (hab : ¬ AncestrallyRelated root sa sb) :
    TransitionsConsistent root a b :=
  Or.inr ⟨sa, hsa, sb, hsb, orthogonal_of_within unique hxl hyl
    (within_of_transitionScope hsa (List.mem_append_left _ hx))
    (within_of_transitionScope hsb (List.mem_append_left _ hy)) hab hxy⟩

-- Subtrees and find.

-- Subtree sub state holds when sub is state or lies below it.
inductive Subtree : State -> State -> Prop where
  | refl (state : State) : Subtree state state
  | child (sub state child : State) :
      child ∈ state.children -> Subtree sub child -> Subtree sub state

theorem hasLabel_of_subtree {sub state : State} (h : Subtree sub state) :
    HasLabel state sub.label := by
  induction h with
  | refl => exact HasLabel.self _
  | child state child hc _ ih => exact HasLabel.child state child _ hc ih

theorem pairwise_of_ne {α : Type} {R : α -> α -> Prop} (symm : ∀ a b, R a b -> R b a)
    {a b : α} : ∀ {l : List α}, l.Pairwise R -> a ∈ l -> b ∈ l -> a ≠ b -> R a b
  | [], _, ha, _, _ => by simp at ha
  | x :: xs, h, ha, hb, hne => by
      rw [List.pairwise_cons] at h
      rcases List.mem_cons.mp ha with rfl | ha'
      · rcases List.mem_cons.mp hb with rfl | hb'
        · exact absurd rfl hne
        · exact h.1 b hb'
      · rcases List.mem_cons.mp hb with rfl | hb'
        · exact symm _ _ (h.1 a ha')
        · exact pairwise_of_ne symm h.2 ha' hb' hne

-- With unique labels a label names one subtree.
theorem subtree_unique {root : State} (unique : UniqueLabels root) :
    ∀ {s1 s2 : State}, Subtree s1 root -> Subtree s2 root -> s1.label = s2.label -> s1 = s2 := by
  induction unique with
  | intro state notBelow disjoint _ ih =>
      intro s1 s2 h1 h2 heq
      have symm : ∀ a b : State, (∀ l, HasLabel a l -> ¬ HasLabel b l) ->
          ∀ l, HasLabel b l -> ¬ HasLabel a l := fun a b h l hb ha => h l ha hb
      cases h1 with
      | refl =>
          cases h2 with
          | refl => rfl
          | child _ c hc hs =>
              exact absurd (heq ▸ hasLabel_of_subtree hs) (notBelow c hc)
      | child _ c1 hc1 hs1 =>
          cases h2 with
          | refl =>
              exact absurd (heq ▸ hasLabel_of_subtree hs1) (notBelow c1 hc1)
          | child _ c2 hc2 hs2 =>
              by_cases hc : c1 = c2
              · subst hc
                exact ih c1 hc1 hs1 hs2 heq
              · exact absurd (heq ▸ hasLabel_of_subtree hs2)
                  (pairwise_of_ne symm disjoint hc1 hc2 hc _ (hasLabel_of_subtree hs1))

theorem findWithFuel_subtree :
    ∀ (fuel : Nat) (state : State) (target : String) (st : State),
      State.findWithFuel fuel state target = some st -> Subtree st state ∧ st.label = target := by
  intro fuel
  induction fuel with
  | zero =>
      intro state target st h
      simp only [State.findWithFuel] at h
      split at h
      · cases h
        exact ⟨Subtree.refl _, by assumption⟩
      · cases h
  | succ fuel ih =>
      intro state target st h
      simp only [State.findWithFuel] at h
      split at h
      · cases h
        exact ⟨Subtree.refl _, by assumption⟩
      · obtain ⟨_, child, _, hchildren, hchild, _⟩ := List.findSome?_eq_some_iff.mp h
        obtain ⟨hsub, hl⟩ := ih child target st hchild
        exact ⟨Subtree.child st state child (by simp [hchildren]) hsub, hl⟩

theorem findWithFuel_isSome {target : String} :
    ∀ {state : State}, HasLabel state target ->
      ∀ fuel, state.size ≤ fuel + 1 -> (State.findWithFuel fuel state target).isSome := by
  intro state h
  induction h with
  | self state =>
      intro fuel _
      cases fuel <;> simp [State.findWithFuel]
  | child state child label hc _ ih =>
      intro fuel hf
      by_cases heq : state.label = label
      · cases fuel <;> simp [State.findWithFuel, heq]
      · have hlt := size_lt_of_mem_children hc
        have hpos := size_pos child
        cases fuel with
        | zero => omega
        | succ fuel =>
            simp only [State.findWithFuel, heq, ↓reduceIte, List.isSome_findSome?,
              List.any_eq_true]
            exact ⟨child, hc, ih fuel (by omega)⟩

-- find returns the subtree a label names.
theorem find_of_subtree {root st : State} (unique : UniqueLabels root) (h : Subtree st root) :
    root.find st.label = some st := by
  obtain ⟨st', hst'⟩ := Option.isSome_iff_exists.mp
    (findWithFuel_isSome (hasLabel_of_subtree h) root.size (by omega))
  obtain ⟨hsub, hl⟩ := findWithFuel_subtree _ root _ st' hst'
  have : st' = st := subtree_unique unique hsub h hl
  subst this
  exact hst'

theorem kindOf_of_subtree {root st : State} (unique : UniqueLabels root) (h : Subtree st root) :
    root.kindOf st.label = some st.kind := by
  simp [State.kindOf, find_of_subtree unique h]

theorem childrenOf_of_subtree {root st : State} (unique : UniqueLabels root)
    (h : Subtree st root) : root.childrenOf st.label = st.childLabels := by
  simp [State.childrenOf, find_of_subtree unique h]

theorem subtree_trans {a b c : State} (hab : Subtree a b) (hbc : Subtree b c) : Subtree a c := by
  induction hbc with
  | refl => exact hab
  | child state child hc _ ih => exact Subtree.child a state child hc ih

theorem subtree_of_mem_children {root st c : State} (hst : Subtree st root)
    (hc : c ∈ st.children) : Subtree c root :=
  subtree_trans (Subtree.child c st c hc (Subtree.refl c)) hst

theorem exists_subtree_of_hasLabel {root : State} {l : String} (h : HasLabel root l) :
    ∃ st, Subtree st root ∧ st.label = l := by
  induction h with
  | self state => exact ⟨state, Subtree.refl _, rfl⟩
  | child state child _ hc _ ih =>
      obtain ⟨st, hst, hl⟩ := ih
      exact ⟨st, Subtree.child st state child hc hst, hl⟩

theorem uniqueLabels_of_subtree {root st : State} (h : Subtree st root)
    (unique : UniqueLabels root) : UniqueLabels st := by
  induction h with
  | refl => exact unique
  | child state child hc _ ih =>
      cases unique with
      | intro _ _ _ hchildren => exact ih (hchildren child hc)

theorem allOrStatesHaveDefault_of_subtree {root st : State} (h : Subtree st root)
    (defaults : AllOrStatesHaveDefault root) : AllOrStatesHaveDefault st := by
  induction h with
  | refl => exact defaults
  | child state child hc _ ih =>
      cases defaults with
      | intro _ _ hchildren => exact ih (hchildren child hc)

theorem defaultOf_of_subtree {root st : State} (unique : UniqueLabels root)
    (h : Subtree st root) : root.defaultOf st.label = st.defaultTarget := by
  simp [State.defaultOf, find_of_subtree unique h]

-- The children of a state have distinct labels.
theorem nodup_childLabels {st : State} (unique : UniqueLabels st) : st.childLabels.Nodup := by
  cases unique with
  | intro _ _ disjoint _ =>
      unfold State.childLabels
      rw [List.Nodup, List.pairwise_map]
      exact disjoint.imp fun {a b} h (heq : a.label = b.label) =>
        h a.label (HasLabel.self a) (by rw [heq]; exact HasLabel.self b)

-- Consecutive states on a path are a parent and its child.
theorem pathToRootWithFuel_child :
    ∀ (fuel : Nat) (state : State) (target : String) (pre post : List String) (l u : String),
      State.pathToRootWithFuel fuel state target = some (pre ++ l :: u :: post) ->
      ∃ st, Subtree st state ∧ st.label = l ∧ u ∈ st.childLabels := by
  intro fuel
  induction fuel with
  | zero =>
      intro state target pre post l u h
      simp only [State.pathToRootWithFuel] at h
      split at h
      · injection h with h
        cases pre with
        | nil => simp at h
        | cons _ pre => cases pre <;> simp at h
      · cases h
  | succ fuel ih =>
      intro state target pre post l u h
      simp only [State.pathToRootWithFuel] at h
      split at h
      · injection h with h
        cases pre with
        | nil => simp at h
        | cons _ pre => cases pre <;> simp at h
      · obtain ⟨_, child, _, hchildren, hchild, _⟩ := List.findSome?_eq_some_iff.mp h
        have hc : child ∈ state.children := by simp [hchildren]
        split at hchild
        · rename_i sub hsub
          injection hchild with hchild
          cases pre with
          | nil =>
              simp only [List.nil_append, List.cons.injEq] at hchild
              obtain ⟨rfl, rfl⟩ := hchild
              obtain ⟨rest, hrest⟩ := pathToRootWithFuel_head _ _ _ _ hsub
              simp only [List.cons.injEq] at hrest
              refine ⟨state, Subtree.refl _, rfl, ?_⟩
              rw [hrest.1]
              exact List.mem_map_of_mem hc
          | cons p pre =>
              simp only [List.cons_append, List.cons.injEq] at hchild
              obtain ⟨_, rfl⟩ := hchild
              obtain ⟨st, hst, hl, hu⟩ := ih child target pre post l u hsub
              exact ⟨st, Subtree.child st state child hc hst, hl, hu⟩
        · cases hchild

-- The path to a child extends the path to its parent.

theorem findSome?_eq_of_unique {α β : Type} {f : α -> Option β} {a : α} {b : β} :
    ∀ {l : List α}, a ∈ l -> f a = some b -> (∀ x ∈ l, x ≠ a -> f x = none) ->
      l.findSome? f = some b
  | [], ha, _, _ => by simp at ha
  | x :: l, ha, hfa, hothers => by
      rw [List.findSome?_cons]
      by_cases hxa : x = a
      · subst hxa
        rw [hfa]
      · rw [hothers x (by simp) hxa]
        exact findSome?_eq_of_unique (List.mem_of_ne_of_mem (Ne.symm hxa) ha) hfa
          (fun y hy => hothers y (List.mem_cons_of_mem _ hy))

theorem pathToRootWithFuel_succ_of_child {state c : State} (unique : UniqueLabels state)
    (hc : c ∈ state.children) {l : String} (hl : HasLabel c l) {fuel : Nat} {p : List String}
    (h : State.pathToRootWithFuel fuel c l = some p) :
    State.pathToRootWithFuel (fuel + 1) state l = some (state.label :: p) := by
  cases unique with
  | intro _ notBelow disjoint _ =>
      have hne : state.label ≠ l := fun heq => notBelow c hc (heq ▸ hl)
      simp only [State.pathToRootWithFuel, hne, ↓reduceIte]
      apply findSome?_eq_of_unique hc (by simp [h])
      intro x hx hxc
      cases hpx : State.pathToRootWithFuel fuel x l with
      | none => rfl
      | some q =>
          have hsymm : ∀ a b : State, (∀ l, HasLabel a l -> ¬ HasLabel b l) ->
              ∀ l, HasLabel b l -> ¬ HasLabel a l := fun a b h l hb ha => h l ha hb
          exact absurd hl (pairwise_of_ne hsymm disjoint hx hc hxc l
            (pathToRootWithFuel_labels fuel x l q hpx l (pathToRootWithFuel_mem fuel x l q hpx)))

theorem pathToRootWithFuel_subtree :
    ∀ (fuel : Nat) (state : State), UniqueLabels state -> state.size ≤ fuel + 1 ->
      ∀ st, Subtree st state -> ∃ p, State.pathToRootWithFuel fuel state st.label = some p ∧
        ∀ c ∈ st.children,
          State.pathToRootWithFuel fuel state c.label = some (p ++ [c.label]) := by
  intro fuel
  induction fuel with
  | zero =>
      intro state _ hsize st hst
      have hnil : state.children = [] := by
        apply List.eq_nil_iff_forall_not_mem.mpr
        intro c hc
        have := size_lt_of_mem_children hc
        have := size_pos c
        omega
      cases hst with
      | refl => exact ⟨[state.label], by simp [State.pathToRootWithFuel], by simp [hnil]⟩
      | child _ c hc _ => simp [hnil] at hc
  | succ fuel ih =>
      intro state unique hsize st hst
      cases hst with
      | refl =>
          refine ⟨[state.label], by simp [State.pathToRootWithFuel], ?_⟩
          intro c hc
          exact pathToRootWithFuel_succ_of_child unique hc (HasLabel.self c)
            (by cases fuel <;> simp [State.pathToRootWithFuel])
      | child _ c1 hc1 hsub =>
          have hlt := size_lt_of_mem_children hc1
          have hu1 : UniqueLabels c1 := by
            cases unique with
            | intro _ _ _ hchildren => exact hchildren c1 hc1
          obtain ⟨p, hp, hchild⟩ := ih c1 hu1 (by omega) st hsub
          refine ⟨state.label :: p,
            pathToRootWithFuel_succ_of_child unique hc1 (hasLabel_of_subtree hsub) hp, ?_⟩
          intro c hc
          have hcl : HasLabel c1 c.label :=
            hasLabel_of_subtree (subtree_of_mem_children hsub hc)
          rw [pathToRootWithFuel_succ_of_child unique hc1 hcl (hchild c hc)]
          simp

theorem pathToRoot_child {root st c : State} (unique : UniqueLabels root) (hst : Subtree st root)
    (hc : c ∈ st.children) {p : List String} (hp : root.pathToRoot st.label = some p) :
    root.pathToRoot c.label = some (p ++ [c.label]) := by
  obtain ⟨p', hp', hchild⟩ := pathToRootWithFuel_subtree root.size root unique (by omega) st hst
  have : p' = p := Option.some.inj (hp'.symm.trans hp)
  subst this
  exact hchild c hc

theorem isAncestor_of_child {root st c : State} (unique : UniqueLabels root)
    (hst : Subtree st root) (hc : c ∈ st.children) : IsAncestor root st.label c.label := by
  obtain ⟨p, hp⟩ := pathToRoot_of_hasLabel (hasLabel_of_subtree hst)
  have hpc := pathToRoot_child unique hst hc hp
  exact isAncestor_of_mem_path hpc (List.mem_append_left _ (pathToRoot_mem hp))
    ((List.nodup_append.mp (pathToRoot_nodup' unique hpc)).2.2 _ (pathToRoot_mem hp) _ (by simp))

-- A strict ancestor s of x is the parent of a state on the path to x.
theorem exists_child_of_isAncestor {root : State} (unique : UniqueLabels root) {s x : String}
    {path : List String} (hx : root.pathToRoot x = some path) (h : IsAncestor root s x) :
    ∃ st c, Subtree st root ∧ st.label = s ∧ c ∈ st.children ∧ c.label ∈ path := by
  obtain ⟨hs, hne⟩ := mem_path_of_isAncestor hx h
  obtain ⟨pre, post, rfl⟩ := List.append_of_mem hs
  cases post with
  | nil =>
      obtain ⟨pre', hpre'⟩ := pathToRoot_last unique hx
      simp at hpre'
      exact absurd hpre'.2 hne
  | cons u post =>
      obtain ⟨st, hst, hl, hu⟩ := pathToRootWithFuel_child _ root x pre post s u hx
      obtain ⟨c, hc, rfl⟩ := List.mem_map.mp hu
      exact ⟨st, c, hst, hl, hc, by simp⟩

-- Configurations.

theorem basicLeaves_of_subtree {root st : State} (h : Subtree st root) (leaves : BasicLeaves root) :
    BasicLeaves st := by
  induction h with
  | refl => exact leaves
  | child state child hc _ ih =>
      cases leaves with
      | intro _ _ hchildren => exact ih (hchildren child hc)

theorem last?_append_singleton {α : Type} (x : α) : ∀ (q : List α), last? (q ++ [x]) = some x
  | [] => rfl
  | [_] => rfl
  | _ :: y :: q => by
      have := last?_append_singleton x (y :: q)
      simpa [last?] using this

theorem exists_last? {α : Type} {c : List α} (h : c ≠ []) : ∃ x, last? c = some x := by
  rcases List.eq_nil_or_concat c with rfl | ⟨q, x, rfl⟩
  · exact absurd rfl h
  · exact ⟨x, by simpa using last?_append_singleton x q⟩

-- The parent of s is the state before it on its path.
theorem parentOf_eq {root : State} {s p : String} {q : List String}
    (h : root.pathToRoot s = some (q ++ [p, s])) : root.parentOf s = some p := by
  unfold State.parentOf
  rw [h]
  have : (q ++ [p, s]).dropLast = q ++ [p] := by
    rw [show q ++ [p, s] = (q ++ [p]) ++ [s] by simp, List.dropLast_concat]
  simp only [this]
  exact last?_append_singleton p q

-- Conversely, the parent of s is just before s on its path.
theorem pathToRoot_of_parentOf {root : State} (unique : UniqueLabels root) {s p : String}
    (h : root.parentOf s = some p) : ∃ q, root.pathToRoot s = some (q ++ [p, s]) := by
  unfold State.parentOf at h
  split at h
  · rename_i path hpath
    obtain ⟨pre, rfl⟩ := pathToRoot_last unique hpath
    rw [List.dropLast_concat] at h
    rcases List.eq_nil_or_concat pre with rfl | ⟨q, z, rfl⟩
    · simp [last?] at h
    · rw [List.concat_eq_append, last?_append_singleton] at h
      cases h
      exact ⟨q, by rw [hpath]; simp⟩
  · cases h

-- A property closed under parents holds along the path to a state that
-- has it.
theorem forall_path_of_parentClosed {root : State} (unique : UniqueLabels root)
    {P : String -> Prop} (parentClosed : ∀ s p, P s -> root.parentOf s = some p -> P p) :
    ∀ (n : Nat) {s : String} {path : List String}, path.length ≤ n -> P s ->
      root.pathToRoot s = some path -> ∀ a ∈ path, P a := by
  intro n
  induction n with
  | zero =>
      intro s path hlen _ h
      have := pathToRoot_mem h
      cases path with
      | nil => simp at this
      | cons => simp at hlen
  | succ n ih =>
      intro s path hlen hs h a ha
      obtain ⟨pre, rfl⟩ := pathToRoot_last unique h
      rcases List.mem_append.mp ha with ha | ha
      · rcases List.eq_nil_or_concat pre with rfl | ⟨q, p, rfl⟩
        · simp at ha
        · have hpath : root.pathToRoot s = some (q ++ [p, s]) := by simpa using h
          have hp : P p := parentClosed s p hs (parentOf_eq hpath)
          have hpp := pathToRoot_prefix root unique (target := s) (label := p) (pre := q)
            (post := [s]) (by rw [hpath])
          rw [List.concat_eq_append] at ha
          exact ih (by simp at hlen ⊢; omega) hp hpp a ha
      · simp at ha
        subst ha
        exact hs

-- A legal configuration contains every state on the path to each of its
-- states.
theorem mem_config_of_mem_path {root : State} (unique : UniqueLabels root)
    {config : List String} (legal : LegalConfiguration root config) :
    ∀ (n : Nat) {s : String} {path : List String}, path.length ≤ n -> s ∈ config ->
      root.pathToRoot s = some path -> ∀ a ∈ path, a ∈ config :=
  forall_path_of_parentClosed unique (fun s p hs hp => legal.2.2.1 s hs p hp)

theorem two_le_length {α : Type} {a b : α} {l : List α} (ha : a ∈ l) (hb : b ∈ l) (hne : a ≠ b) :
    2 ≤ l.length := by
  match l, ha, hb with
  | [_], ha, hb =>
      simp at ha hb
      exact absurd (ha.trans hb.symm) hne
  | _ :: _ :: _, _, _ => simp

-- With unique labels and basic states without children, the states of a
-- legal configuration are pairwise consistent: two ancestrally unrelated
-- states lie below different children of their least common ancestor,
-- which is in the configuration, so it is an AND state.
theorem consistent_of_legal {root : State} (unique : UniqueLabels root)
    (leaves : BasicLeaves root) {config : List String} (legal : LegalConfiguration root config)
    {x y : String} (hx : x ∈ config) (hy : y ∈ config) : Consistent root x y := by
  by_cases hrel : AncestrallyRelated root x y
  · exact Or.inl hrel
  right
  obtain ⟨px, hpx⟩ := pathToRoot_of_hasLabel (hasLabel_of_mem_allLabels (legal.1 x hx))
  obtain ⟨py, hpy⟩ := pathToRoot_of_hasLabel (hasLabel_of_mem_allLabels (legal.1 y hy))
  have hnxy : ¬ px <+: py := by
    rintro ⟨k, rfl⟩
    rcases within_of_mem_path hpy (List.mem_append_left k (pathToRoot_mem hpx)) with h | h
    · exact hrel (Or.inl h.symm)
    · exact hrel (Or.inr (Or.inl h))
  have hnyx : ¬ py <+: px := by
    rintro ⟨k, rfl⟩
    rcases within_of_mem_path hpx (List.mem_append_left k (pathToRoot_mem hpy)) with h | h
    · exact hrel (Or.inl h)
    · exact hrel (Or.inr (Or.inr h))
  obtain ⟨c, u, v, X, Y, huv, rfl, rfl⟩ := exists_diverge hnxy hnyx
  have hc : c ≠ [] := by
    rintro rfl
    obtain ⟨_, hx'⟩ := pathToRoot_head hpx
    obtain ⟨_, hy'⟩ := pathToRoot_head hpy
    simp only [List.nil_append, List.cons.injEq] at hx' hy'
    exact huv (hx'.1.trans hy'.1.symm)
  obtain ⟨l, hl⟩ := exists_last? hc
  obtain ⟨c', hc'⟩ : ∃ c', c = c' ++ [l] := by
    rcases List.eq_nil_or_concat c with h | ⟨q, z, rfl⟩
    · exact absurd h hc
    · rw [List.concat_eq_append, last?_append_singleton] at hl
      cases hl
      exact ⟨q, by simp⟩
  have hnodupX := pathToRoot_nodup' unique hpx
  have hnodupY := pathToRoot_nodup' unique hpy
  have hdx : directChildInPath (c ++ u :: X) l = some u := by
    rw [directChildInPath_append X (mem_of_last? hl)]
    exact directChildInPath_last hl
      (List.Nodup.sublist (by simp) hnodupX)
  have hdy : directChildInPath (c ++ v :: Y) l = some v := by
    rw [directChildInPath_append Y (mem_of_last? hl)]
    exact directChildInPath_last hl
      (List.Nodup.sublist (by simp) hnodupY)
  obtain ⟨st, hst, hstl, hu⟩ := pathToRootWithFuel_child _ root x c' X l u
    (by rw [show c' ++ l :: u :: X = c ++ u :: X by simp [hc']]; exact hpx)
  obtain ⟨st', hst', hstl', hv⟩ := pathToRootWithFuel_child _ root y c' Y l v
    (by rw [show c' ++ l :: v :: Y = c ++ v :: Y by simp [hc']]; exact hpy)
  have : st = st' := subtree_unique unique hst hst' (hstl.trans hstl'.symm)
  subst this
  have hkind := kindOf_of_subtree unique hst
  rw [hstl] at hkind
  unfold SplitByAndAncestor leastCommonAncestor State.directChildUnder
  simp only [hpx, hpy, commonPrefix_append_cons huv, hl, hdx, hdy, ne_eq, Option.some.injEq]
  refine ⟨?_, huv⟩
  rw [hkind]
  cases hk : st.kind with
  | and => rfl
  | basic =>
      cases basicLeaves_of_subtree hst leaves with
      | intro _ hleaf _ =>
          have := hleaf hk
          simp [State.childLabels, this] at hu
  | or =>
      exfalso
      have hlc : l ∈ config := mem_config_of_mem_path unique legal _ (Nat.le_refl _) hx hpx l
        (by simp [hc'])
      have hchildren := childrenOf_of_subtree unique hst
      rw [hstl] at hchildren
      have hone := legal.2.2.2.1 l hlc (by rw [hkind, hk]) (by
        rw [hchildren]
        intro h
        simp [h] at hu)
      rw [hchildren] at hone
      have huc : u ∈ config := mem_config_of_mem_path unique legal _ (Nat.le_refl _) hx hpx u
        (by simp)
      have hvc : v ∈ config := mem_config_of_mem_path unique legal _ (Nat.le_refl _) hy hpy v
        (by simp)
      have := two_le_length (a := u) (b := v)
        (l := st.childLabels.filter config.contains) (by simp [hu, huc]) (by simp [hv, hvc]) huv
      omega

theorem consistentSet_of_legal {root : State} (unique : UniqueLabels root)
    (leaves : BasicLeaves root) {config : List String} (legal : LegalConfiguration root config) :
    ConsistentSet root config :=
  fun _ hx _ hy => consistent_of_legal unique leaves legal hx hy

-- States below two distinct children of st are consistent exactly when
-- st is an AND state.
theorem consistent_iff_of_children {root st c c' : State} (unique : UniqueLabels root)
    (hst : Subtree st root) (hc : c ∈ st.children) (hc' : c' ∈ st.children)
    (hne : c.label ≠ c'.label) {x y : String} (hx : Within root x c.label)
    (hy : Within root y c'.label) : Consistent root x y ↔ st.kind = StateKind.and := by
  obtain ⟨p, hp⟩ := pathToRoot_of_hasLabel (hasLabel_of_subtree hst)
  have hpc := pathToRoot_child unique hst hc hp
  have hpc' := pathToRoot_child unique hst hc' hp
  obtain ⟨px, hpx⟩ : ∃ px, root.pathToRoot x = some px := by
    rcases hx with rfl | hx
    · exact ⟨_, hpc⟩
    · exact pathToRoot_of_isAncestor hx
  obtain ⟨py, hpy⟩ : ∃ py, root.pathToRoot y = some py := by
    rcases hy with rfl | hy
    · exact ⟨_, hpc'⟩
    · exact pathToRoot_of_isAncestor hy
  obtain ⟨pa, X, hpa, rfl⟩ := pathToRoot_append_of_within unique hpx hx
  obtain ⟨pb, Y, hpb, rfl⟩ := pathToRoot_append_of_within unique hpy hy
  rw [hpc] at hpa
  rw [hpc'] at hpb
  cases hpa
  cases hpb
  have hpx' : root.pathToRoot x = some (p ++ c.label :: X) := by simpa using hpx
  have hpy' : root.pathToRoot y = some (p ++ c'.label :: Y) := by simpa using hpy
  have hnrel : ¬ AncestrallyRelated root x y := by
    rintro (rfl | hxy | hyx)
    · rw [hpx'] at hpy'
      simp at hpy'
      exact hne hpy'.1
    · obtain ⟨q, post, hq, heq⟩ := pathToRoot_append_of_within unique hpy' (Or.inr hxy)
      rw [hpx'] at hq
      cases hq
      simp at heq
      exact hne heq.1.symm
    · obtain ⟨q, post, hq, heq⟩ := pathToRoot_append_of_within unique hpx' (Or.inr hyx)
      rw [hpy'] at hq
      cases hq
      simp at heq
      exact hne heq.1
  obtain ⟨q, hq⟩ := pathToRoot_last unique hp
  have hl : last? p = some st.label := by
    rw [hq]
    exact last?_append_singleton _ q
  have hstp : st.label ∈ p := pathToRoot_mem hp
  have hdx : directChildInPath (p ++ c.label :: X) st.label = some c.label := by
    rw [directChildInPath_append X hstp]
    exact directChildInPath_last hl (pathToRoot_nodup' unique hpc)
  have hdy : directChildInPath (p ++ c'.label :: Y) st.label = some c'.label := by
    rw [directChildInPath_append Y hstp]
    exact directChildInPath_last hl (pathToRoot_nodup' unique hpc')
  have hsplit : SplitByAndAncestor root x y ↔ st.kind = StateKind.and := by
    simp only [SplitByAndAncestor, leastCommonAncestor, State.directChildUnder, hpx', hpy',
      commonPrefix_append_cons hne, hl, hdx, hdy, kindOf_of_subtree unique hst]
    simp [hne]
  unfold Consistent
  rw [← hsplit]
  exact ⟨fun h => h.resolve_left hnrel, Or.inr⟩

-- A list with an element outside P has a first one.
theorem exists_first_not {α : Type} {P : α -> Prop} :
    ∀ {l : List α}, (∃ a ∈ l, ¬ P a) ->
      ∃ pre a post, l = pre ++ a :: post ∧ ¬ P a ∧ ∀ b ∈ pre, P b
  | [], ⟨_, ha, _⟩ => by simp at ha
  | x :: l, ⟨a, ha, hna⟩ => by
      by_cases hx : P x
      · have hl : ∃ a ∈ l, ¬ P a := by
          rcases List.mem_cons.mp ha with rfl | ha
          · exact absurd hx hna
          · exact ⟨a, ha, hna⟩
        obtain ⟨pre, b, post, rfl, hb, hpre⟩ := exists_first_not hl
        refine ⟨x :: pre, b, post, rfl, hb, fun y hy => ?_⟩
        rcases List.mem_cons.mp hy with rfl | hy
        · exact hx
        · exact hpre y hy
      · exact ⟨[], x, l, rfl, hx, by simp⟩

-- A nonempty list without duplicates whose elements are all equal has
-- length 1.
theorem length_eq_one_of_nodup {α : Type} :
    ∀ {l : List α}, l.Nodup -> l ≠ [] -> (∀ a ∈ l, ∀ b ∈ l, a = b) -> l.length = 1
  | [], _, hne, _ => absurd rfl hne
  | [_], _, _, _ => rfl
  | a :: b :: _, hnodup, _, hall => by
      have hab := hall a (by simp) b (by simp)
      subst hab
      simp at hnodup

-- The paper's configurations, maximal consistent sets (Sect. 2.1), are
-- the legal configurations.
theorem legalConfiguration_iff : legalConfiguration_statement := by
  intro root config unique defaults leaves
  constructor
  · intro legal
    refine ⟨legal.1, consistentSet_of_legal unique leaves legal, ?_⟩
    -- The first state on the path to s outside config is a child of a
    -- state in config, which is not an AND state or a basic one, so it is
    -- an OR state with another child in config, inconsistent with s.
    intro s hs hnot hcons
    obtain ⟨ps, hps⟩ := pathToRoot_of_hasLabel (hasLabel_of_mem_allLabels hs)
    obtain ⟨pre, u, post, hsplit, hu, hpre⟩ :=
      exists_first_not (P := (· ∈ config)) ⟨s, pathToRoot_mem hps, hnot⟩
    rcases List.eq_nil_or_concat pre with rfl | ⟨q, a, rfl⟩
    · obtain ⟨rest, hrest⟩ := pathToRoot_head hps
      rw [hsplit] at hrest
      simp only [List.nil_append, List.cons.injEq] at hrest
      exact hu (hrest.1 ▸ legal.2.1)
    rw [List.concat_eq_append] at hsplit hpre
    have ha : a ∈ config := hpre a (by simp)
    obtain ⟨st, hst, hstl, hust⟩ := pathToRootWithFuel_child _ root s q post a u
      (by rw [show q ++ a :: u :: post = (q ++ [a]) ++ u :: post by simp, ← hsplit]; exact hps)
    have hkind := kindOf_of_subtree unique hst
    have hchildren := childrenOf_of_subtree unique hst
    rw [hstl] at hkind hchildren
    cases hk : st.kind with
    | basic =>
        cases basicLeaves_of_subtree hst leaves with
        | intro _ hleaf _ => simp [State.childLabels, hleaf hk] at hust
    | and =>
        exact hu (legal.2.2.2.2 a ha (by rw [hkind, hk]) u (by rw [hchildren]; exact hust))
    | or =>
        have hone := legal.2.2.2.1 a ha (by rw [hkind, hk])
          (by rw [hchildren]; exact List.ne_nil_of_mem hust)
        rw [hchildren] at hone
        obtain ⟨w, hw⟩ := List.length_eq_one_iff.mp hone
        have hwmem : w ∈ st.childLabels.filter config.contains := by rw [hw]; simp
        rw [List.mem_filter] at hwmem
        obtain ⟨cw, hcw, rfl⟩ := List.mem_map.mp hwmem.1
        obtain ⟨cu, hcu, rfl⟩ := List.mem_map.mp hust
        have hwc : cw.label ∈ config := by simpa using hwmem.2
        have hne : cw.label ≠ cu.label := fun h => hu (h ▸ hwc)
        have hin := (consistent_iff_of_children unique hst hcw hcu hne (Or.inl rfl)
          (within_of_mem_path hps (by rw [hsplit]; simp))).mp
          (hcons cw.label (List.mem_cons_of_mem _ hwc) s List.mem_cons_self)
        rw [hk] at hin
        cases hin
  · rintro ⟨hsub, hcons, hmax⟩
    -- A state consistent with all of config is in config.
    have add : ∀ y ∈ root.allLabels, (∀ x ∈ config, Consistent root y x) ->
        y ∈ config := by
      intro y hy hyx
      apply Classical.byContradiction
      intro hn
      apply hmax y hy hn
      intro a ha b hb
      rcases List.mem_cons.mp ha with rfl | ha' <;> rcases List.mem_cons.mp hb with rfl | hb'
      · exact Or.inl (Or.inl rfl)
      · exact hyx b hb'
      · exact consistent_symmetric root _ _ (hyx a ha')
      · exact hcons a ha' b hb'
    have hpathOf : ∀ x ∈ config, ∃ px, root.pathToRoot x = some px := fun x hx =>
      pathToRoot_of_hasLabel (hasLabel_of_mem_allLabels (hsub x hx))
    have hroot : root.label ∈ config := by
      apply add _ (mem_allLabels_of_hasLabel (HasLabel.self root))
      intro x hx
      obtain ⟨px, hpx⟩ := hpathOf x hx
      by_cases hrx : root.label = x
      · exact Or.inl (Or.inl hrx)
      · obtain ⟨rest, hrest⟩ := pathToRoot_head hpx
        exact Or.inl (Or.inr (Or.inl (isAncestor_of_mem_path hpx (by simp [hrest]) hrx)))
    have hparent : ∀ s ∈ config, ∀ p ∈ root.parentOf s, p ∈ config := by
      intro s hs p hp
      obtain ⟨q, hq⟩ := pathToRoot_of_parentOf unique hp
      have hpmem : p ∈ q ++ [p, s] := by simp
      have hps : IsAncestor root p s := isAncestor_of_mem_path hq hpmem (by
        have := (List.nodup_append.mp (pathToRoot_nodup' unique hq)).2.1
        intro h
        subst h
        simp at this)
      apply add p (mem_allLabels_of_hasLabel (hasLabel_of_pathToRoot hq p hpmem))
      intro x hx
      obtain ⟨px, hpx⟩ := hpathOf x hx
      rcases hcons s hs x hx with (rfl | hsx | hxs) | hsplit
      · exact Or.inl (Or.inr (Or.inl hps))
      · exact Or.inl (Or.inr (Or.inl (isAncestor_transitive root unique p s x hps hsx)))
      · exact Or.inl (ancestrallyRelated_of_mem_path unique hq hpmem
          (mem_path_of_isAncestor hq hxs).1)
      · by_cases hpx' : AncestrallyRelated root p x
        · exact Or.inl hpx'
        · exact Or.inr ((splitByAndAncestor_iff_of_within unique hq hpx (Or.inr hps) (Or.inl rfl)
            hpx').mp hsplit)
    have hpath : ∀ {x px}, x ∈ config -> root.pathToRoot x = some px ->
        ∀ a ∈ px, a ∈ config :=
      fun hx hpx => forall_path_of_parentClosed unique (P := (· ∈ config))
        (fun s p hs hp => hparent s hs p hp) _ (Nat.le_refl _) hx hpx
    -- A child c of a state st in config is in config when st is an AND
    -- state or no other child of st is in config.
    have hchild : ∀ st c, Subtree st root -> st.label ∈ config -> c ∈ st.children ->
        (∀ c' ∈ st.children, c'.label ∈ config -> c'.label ≠ c.label ->
          st.kind = StateKind.and) ->
        c.label ∈ config := by
      intro st c hst hs hc hsib
      obtain ⟨p, hp⟩ := pathToRoot_of_hasLabel (hasLabel_of_subtree hst)
      have hpc := pathToRoot_child unique hst hc hp
      have hsc := isAncestor_of_child unique hst hc
      apply add c.label
        (mem_allLabels_of_hasLabel (hasLabel_of_subtree (subtree_of_mem_children hst hc)))
      intro x hx
      obtain ⟨px, hpx⟩ := hpathOf x hx
      by_cases hrel : AncestrallyRelated root st.label x
      · rcases hrel with rfl | hsx | hxs
        · exact Or.inl (Or.inr (Or.inr hsc))
        · obtain ⟨st', c', hst', hl', hc', hcx⟩ := exists_child_of_isAncestor unique hpx hsx
          have : st' = st := subtree_unique unique hst' hst hl'
          subst this
          have hwithin := within_of_mem_path hpx hcx
          by_cases hcc : c'.label = c.label
          · rw [hcc] at hwithin
            rcases hwithin with h | h
            · exact Or.inl (Or.inl h.symm)
            · exact Or.inl (Or.inr (Or.inl h))
          · exact (consistent_iff_of_children unique hst hc hc' (Ne.symm hcc) (Or.inl rfl)
              hwithin).mpr (hsib c' hc' (hpath hx hpx _ hcx) hcc)
        · exact Or.inl (Or.inr (Or.inr
            (isAncestor_transitive root unique x st.label c.label hxs hsc)))
      · have hsplit := (hcons st.label hs x hx).resolve_left hrel
        by_cases hcx : AncestrallyRelated root c.label x
        · exact Or.inl hcx
        · exact Or.inr ((splitByAndAncestor_iff_of_within unique hpc hpx (Or.inr hsc) (Or.inl rfl)
            hrel).mpr hsplit)
    refine ⟨hsub, hroot, hparent, ?_, ?_⟩
    · intro s hs hkind hne
      obtain ⟨st, hst, rfl⟩ :=
        exists_subtree_of_hasLabel (hasLabel_of_mem_allLabels (hsub _ hs))
      rw [kindOf_of_subtree unique hst] at hkind
      have hk : st.kind = StateKind.or := Option.some.inj hkind
      rw [childrenOf_of_subtree unique hst] at hne ⊢
      -- At most one child is in config, since two would be inconsistent.
      have hall : ∀ a ∈ st.childLabels.filter config.contains,
          ∀ b ∈ st.childLabels.filter config.contains, a = b := by
        intro a ha b hb
        rw [List.mem_filter] at ha hb
        obtain ⟨ca, hca, rfl⟩ := List.mem_map.mp ha.1
        obtain ⟨cb, hcb, rfl⟩ := List.mem_map.mp hb.1
        apply Classical.byContradiction
        intro hab
        have := (consistent_iff_of_children unique hst hca hcb hab (Or.inl rfl) (Or.inl rfl)).mp
          (hcons _ (by simpa using ha.2) _ (by simpa using hb.2))
        rw [hk] at this
        cases this
      -- At least one is, since the default child could be added.
      have hex : st.childLabels.filter config.contains ≠ [] := by
        intro hnil
        have hnone : ∀ c ∈ st.children, c.label ∉ config := by
          intro c hc hcin
          have : c.label ∈ st.childLabels.filter config.contains :=
            List.mem_filter.mpr ⟨List.mem_map_of_mem hc, by simpa using hcin⟩
          rw [hnil] at this
          simp at this
        cases allOrStatesHaveDefault_of_subtree hst defaults with
        | intro _ hdef _ =>
            obtain ⟨d, _, hd⟩ := hdef hk
            obtain ⟨cd, hcd, rfl⟩ := List.mem_map.mp hd
            exact hnone cd hcd (hchild st cd hst hs hcd
              (fun c' hc' hin _ => absurd hin (hnone c' hc')))
      exact length_eq_one_of_nodup
        ((nodup_childLabels (uniqueLabels_of_subtree hst unique)).sublist List.filter_sublist)
        hex hall
    · intro s hs hkind child hchildIn
      obtain ⟨st, hst, rfl⟩ :=
        exists_subtree_of_hasLabel (hasLabel_of_mem_allLabels (hsub _ hs))
      rw [kindOf_of_subtree unique hst] at hkind
      have hk : st.kind = StateKind.and := Option.some.inj hkind
      rw [childrenOf_of_subtree unique hst] at hchildIn
      obtain ⟨c, hc, rfl⟩ := List.mem_map.mp hchildIn
      exact hchild st c hst hs hc (fun _ _ _ _ => hk)

-- Default completion.

-- completeChildren state closed lists the children of state that
-- completeWithFuel enters.
def completeChildren (state : State) (closed : List String) : List State :=
  match state.kind with
  | StateKind.and => state.children
  | StateKind.or =>
      match state.children.filter (fun child => closed.contains child.label) with
      | [] => (state.children.find? (fun child => some child.label == state.defaultTarget)).toList
      | active => active
  | StateKind.basic => []

theorem mem_completeWithFuel_succ {fuel : Nat} {state : State} {closed : List String}
    {y : String} :
    y ∈ State.completeWithFuel (fuel + 1) state closed ↔
      y = state.label ∨
        ∃ c ∈ completeChildren state closed, y ∈ State.completeWithFuel fuel c closed := by
  obtain ⟨label, kind, children, default, histories⟩ := state
  cases kind with
  | and => simp [State.completeWithFuel, completeChildren, List.mem_flatMap]
  | basic => simp [State.completeWithFuel, completeChildren]
  | or =>
      simp only [State.completeWithFuel, completeChildren, List.mem_cons]
      apply or_congr Iff.rfl
      cases hf : children.filter (fun child => closed.contains child.label) with
      | nil =>
          cases children.find? (fun child => some child.label == default) <;> simp
      | cons a rest => simp [List.mem_flatMap]

theorem mem_children_of_completeChildren {state c : State} {closed : List String}
    (h : c ∈ completeChildren state closed) : c ∈ state.children := by
  unfold completeChildren at h
  split at h
  · exact h
  · split at h
    · exact List.mem_of_find?_eq_some (Option.mem_toList.mp h)
    · exact (List.mem_filter.mp h).1
  · simp at h

-- Entered closed st sub holds when completeWithFuel enters sub from st.
inductive Entered (closed : List String) : State -> State -> Prop where
  | refl (st : State) : Entered closed st st
  | child (st c sub : State) :
      c ∈ completeChildren st closed -> Entered closed c sub -> Entered closed st sub

-- With enough fuel, completeWithFuel lists the states it enters.
theorem mem_completeWithFuel {closed : List String} {y : String} :
    ∀ (fuel : Nat) (st : State), st.size ≤ fuel + 1 ->
      (y ∈ State.completeWithFuel fuel st closed ↔
        ∃ sub, Entered closed st sub ∧ sub.label = y)
  | 0, st, hsize => by
      have hnil : st.children = [] := by
        apply List.eq_nil_iff_forall_not_mem.mpr
        intro c hc
        have := size_lt_of_mem_children hc
        have := size_pos c
        omega
      simp only [State.completeWithFuel, List.mem_singleton]
      constructor
      · rintro rfl
        exact ⟨st, Entered.refl st, rfl⟩
      · rintro ⟨sub, hsub, rfl⟩
        cases hsub with
        | refl => rfl
        | child _ c _ hc _ => exact absurd (mem_children_of_completeChildren hc) (by simp [hnil])
  | fuel + 1, st, hsize => by
      rw [mem_completeWithFuel_succ]
      have hsize' : ∀ c ∈ completeChildren st closed, c.size ≤ fuel + 1 := fun c hc => by
        have := size_lt_of_mem_children (mem_children_of_completeChildren hc)
        omega
      constructor
      · rintro (rfl | ⟨c, hc, hy⟩)
        · exact ⟨st, Entered.refl st, rfl⟩
        · obtain ⟨sub, hsub, rfl⟩ := (mem_completeWithFuel fuel c (hsize' c hc)).mp hy
          exact ⟨sub, Entered.child st c sub hc hsub, rfl⟩
      · rintro ⟨sub, hsub, rfl⟩
        cases hsub with
        | refl => exact Or.inl rfl
        | child _ c _ hc hsub =>
            exact Or.inr ⟨c, hc,
              (mem_completeWithFuel fuel c (hsize' c hc)).mpr ⟨sub, hsub, rfl⟩⟩

theorem subtree_of_entered {closed : List String} {st sub : State} (h : Entered closed st sub) :
    Subtree sub st := by
  induction h with
  | refl => exact Subtree.refl _
  | child st c sub hc _ ih => exact Subtree.child sub st c (mem_children_of_completeChildren hc) ih

theorem Entered.tail {closed : List String} {st sub c : State} (h : Entered closed st sub)
    (hc : c ∈ completeChildren sub closed) : Entered closed st c := by
  induction h with
  | refl st => exact Entered.child st c c hc (Entered.refl c)
  | child st c' sub hc' _ ih => exact Entered.child st c' c hc' (ih hc)

-- The states on the path to an entered state are entered.
theorem pathToRoot_of_entered {root : State} (unique : UniqueLabels root) {closed : List String} :
    ∀ {st sub : State}, Entered closed st sub -> Subtree st root -> ∀ {p : List String},
      root.pathToRoot st.label = some p ->
        ∃ post, root.pathToRoot sub.label = some (p ++ post) ∧
          ∀ a ∈ post, ∃ sub', Entered closed st sub' ∧ sub'.label = a := by
  intro st sub h
  induction h with
  | refl st => exact fun _ _ hp => ⟨[], by simpa using hp, by simp⟩
  | child st c sub hc _ ih =>
      intro hst p hp
      have hcmem := mem_children_of_completeChildren hc
      obtain ⟨post, hpost, hall⟩ := ih (subtree_of_mem_children hst hcmem)
        (pathToRoot_child unique hst hcmem hp)
      refine ⟨c.label :: post, by simpa using hpost, ?_⟩
      intro a ha
      rcases List.mem_cons.mp ha with rfl | ha
      · exact ⟨c, Entered.child st c c hc (Entered.refl c), rfl⟩
      · obtain ⟨sub', hsub', rfl⟩ := hall a ha
        exact ⟨sub', Entered.child st c sub' hc hsub', rfl⟩

-- InDefaultCompletion is closed under ancestors.
theorem inDefaultCompletion_of_mem_path {root : State} (unique : UniqueLabels root)
    {states : List String} {s : String} {path : List String}
    (hs : InDefaultCompletion root states s) (hpath : root.pathToRoot s = some path) :
    ∀ a ∈ path, InDefaultCompletion root states a :=
  forall_path_of_parentClosed unique (P := InDefaultCompletion root states)
    (fun s p hs hp => InDefaultCompletion.parent s p hs hp) _ (Nat.le_refl _) hs hpath

-- From the root, completeWithFuel enters exactly dcomp(states) when
-- closed holds the states on the paths to states.
theorem entered_iff_inDefaultCompletion {root : State} (unique : UniqueLabels root)
    (defaults : AllOrStatesHaveDefault root) (leaves : BasicLeaves root)
    {states closed : List String} (hne : states ≠ [])
    (hstates : ∀ x ∈ states, HasLabel root x)
    (hclosed : ∀ y, y ∈ closed ↔
      ∃ x ∈ states, ∃ px, root.pathToRoot x = some px ∧ y ∈ px)
    {s : String} :
    (∃ sub, Entered closed root sub ∧ sub.label = s) ↔ InDefaultCompletion root states s := by
  -- No child of an OR state is in closed when no state lies below it.
  have hbelow : ∀ st, Subtree st root -> (∀ c ∈ st.children, c.label ∉ closed) ->
      ∀ x ∈ states, ¬ IsAncestor root st.label x := by
    intro st hst hnone x hx hanc
    obtain ⟨px, hpx⟩ := pathToRoot_of_isAncestor hanc
    obtain ⟨st', c, hst', hl, hc, hcx⟩ := exists_child_of_isAncestor unique hpx hanc
    have : st' = st := subtree_unique unique hst' hst hl
    subst this
    exact hnone c hc ((hclosed c.label).mpr ⟨x, hx, px, hpx, hcx⟩)
  constructor
  · -- Each state completeWithFuel enters is in the least set.
    have hroot : InDefaultCompletion root states root.label := by
      obtain ⟨x, hx⟩ := List.exists_mem_of_ne_nil _ hne
      obtain ⟨px, hpx⟩ := pathToRoot_of_hasLabel (hstates x hx)
      obtain ⟨rest, hrest⟩ := pathToRoot_head hpx
      exact inDefaultCompletion_of_mem_path unique (InDefaultCompletion.base x hx) hpx _
        (by simp [hrest])
    have key : ∀ st sub, Entered closed st sub -> Subtree st root ->
        InDefaultCompletion root states st.label -> InDefaultCompletion root states sub.label := by
      intro st sub h
      induction h with
      | refl => exact fun _ h => h
      | child st c sub hc _ ih =>
          intro hst hin
          have hcmem := mem_children_of_completeChildren hc
          apply ih (subtree_of_mem_children hst hcmem)
          have hkind := kindOf_of_subtree unique hst
          unfold completeChildren at hc
          split at hc
          · rename_i hk
            exact InDefaultCompletion.andChild st.label c.label hin (by rw [hkind, hk])
              (by rw [childrenOf_of_subtree unique hst]; exact List.mem_map_of_mem hc)
          · rename_i hk
            split at hc
            · rename_i hnil
              have hfind := Option.mem_toList.mp hc
              have hdef := List.find?_some hfind
              simp only [beq_iff_eq] at hdef
              refine InDefaultCompletion.orDefault st.label c.label hin (by rw [hkind, hk]) ?_
                (by rw [defaultOf_of_subtree unique hst]; exact hdef.symm)
              apply hbelow st hst
              intro c' hc' hcl
              have : c' ∈ st.children.filter (fun child => closed.contains child.label) :=
                List.mem_filter.mpr ⟨hc', by simpa using hcl⟩
              rw [hnil] at this
              simp at this
            · have hcl := (List.mem_filter.mp hc).2
              obtain ⟨x, hx, px, hpx, hcx⟩ := (hclosed c.label).mp (by simpa using hcl)
              exact inDefaultCompletion_of_mem_path unique (InDefaultCompletion.base x hx) hpx _ hcx
          · simp at hc
    rintro ⟨sub, hsub, rfl⟩
    exact key root sub hsub (Subtree.refl root) hroot
  · -- The entered states contain states and are closed under each rule.
    have entered_of_subtree : ∀ st, Subtree st root ->
        (∃ sub, Entered closed root sub ∧ sub.label = st.label) -> Entered closed root st := by
      intro st hst ⟨sub, hsub, hl⟩
      have := subtree_unique unique (subtree_of_entered hsub) hst hl
      subst this
      exact hsub
    intro h
    induction h with
    | base x hx =>
        -- Walk down the path to x: each state on it is entered.
        obtain ⟨px, hpx⟩ := pathToRoot_of_hasLabel (hstates x hx)
        have walk : ∀ (n : Nat) (pre : List String) (a : String) (post : List String),
            pre.length = n -> px = pre ++ a :: post ->
              ∃ sub, Entered closed root sub ∧ sub.label = a := by
          intro n
          induction n with
          | zero =>
              intro pre a post hlen hsplit
              rw [List.length_eq_zero_iff.mp hlen] at hsplit
              obtain ⟨rest, hrest⟩ := pathToRoot_head hpx
              rw [hsplit] at hrest
              simp only [List.nil_append, List.cons.injEq] at hrest
              exact ⟨root, Entered.refl root, hrest.1.symm⟩
          | succ n ih =>
              intro pre a post hlen hsplit
              rcases List.eq_nil_or_concat pre with rfl | ⟨q, b, rfl⟩
              · simp at hlen
              rw [List.concat_eq_append] at hlen hsplit
              have hb := ih q b (a :: post) (by simp at hlen; omega) (by simp [hsplit])
              obtain ⟨st, hst, hstl, hast⟩ := pathToRootWithFuel_child _ root x q post b a (by
                rw [show q ++ b :: a :: post = (q ++ [b]) ++ a :: post by simp, ← hsplit]
                exact hpx)
              rw [← hstl] at hb
              have hent := entered_of_subtree st hst hb
              obtain ⟨c, hc, rfl⟩ := List.mem_map.mp hast
              have hcpx : c.label ∈ px := by rw [hsplit]; simp
              have hcc : c ∈ completeChildren st closed := by
                unfold completeChildren
                split
                · exact hc
                · rename_i hk
                  have hin : c ∈ st.children.filter (fun child => closed.contains child.label) :=
                    List.mem_filter.mpr
                      ⟨hc, by simpa using (hclosed c.label).mpr ⟨x, hx, px, hpx, hcpx⟩⟩
                  split
                  · rename_i hnil
                    rw [hnil] at hin
                    simp at hin
                  · exact hin
                · rename_i hk
                  cases basicLeaves_of_subtree hst leaves with
                  | intro _ hleaf _ => simp [hleaf hk] at hc
              exact ⟨c, hent.tail hcc, rfl⟩
        obtain ⟨pre, post, hsplit⟩ := List.append_of_mem (pathToRoot_mem hpx)
        exact walk pre.length pre x post rfl hsplit
    | parent s p _ hp ih =>
        obtain ⟨sub, hsub, rfl⟩ := ih
        obtain ⟨q, hq⟩ := pathToRoot_of_parentOf unique hp
        obtain ⟨post, hpost, hall⟩ := pathToRoot_of_entered unique hsub (Subtree.refl root)
          (pathToRoot_self root)
        rw [hq] at hpost
        have hpmem : p ∈ [root.label] ++ post := by
          rw [← Option.some.inj hpost]
          simp
        rcases List.mem_append.mp hpmem with hroot | hpost'
        · rw [List.mem_singleton.mp hroot]
          exact ⟨root, Entered.refl root, rfl⟩
        · exact hall p hpost'
    | andChild s child _ hkind hchild ih =>
        obtain ⟨sub, hsub, rfl⟩ := ih
        have hst := subtree_of_entered hsub
        rw [kindOf_of_subtree unique hst] at hkind
        rw [childrenOf_of_subtree unique hst] at hchild
        obtain ⟨c, hc, rfl⟩ := List.mem_map.mp hchild
        have hcc : c ∈ completeChildren sub closed := by
          unfold completeChildren
          rw [Option.some.inj hkind]
          exact hc
        exact ⟨c, hsub.tail hcc, rfl⟩
    | orDefault s d _ hkind hnot hdef ih =>
        obtain ⟨sub, hsub, rfl⟩ := ih
        have hst := subtree_of_entered hsub
        rw [kindOf_of_subtree unique hst] at hkind
        rw [defaultOf_of_subtree unique hst] at hdef
        have hk : sub.kind = StateKind.or := Option.some.inj hkind
        -- No child of sub is in closed, since no state lies below sub.
        have hnil : sub.children.filter (fun child => closed.contains child.label) = [] := by
          apply List.filter_eq_nil_iff.mpr
          intro c hc hcl
          obtain ⟨x, hx, px, hpx, hcx⟩ := (hclosed c.label).mp (by simpa using hcl)
          apply hnot x hx
          by_cases hcxe : c.label = x
          · rw [← hcxe]
            exact isAncestor_of_child unique hst hc
          · exact isAncestor_transitive root unique sub.label c.label x
              (isAncestor_of_child unique hst hc) (isAncestor_of_mem_path hpx hcx hcxe)
        cases allOrStatesHaveDefault_of_subtree hst defaults with
        | intro _ hdefault _ =>
            obtain ⟨d', hd', hdmem⟩ := hdefault hk
            rw [hdef] at hd'
            cases hd'
            obtain ⟨c, hfind⟩ : ∃ c, sub.children.find?
                (fun child => some child.label == sub.defaultTarget) = some c := by
              apply Option.isSome_iff_exists.mp
              rw [List.find?_isSome]
              obtain ⟨c0, hc0, hl0⟩ := List.mem_map.mp hdmem
              exact ⟨c0, hc0, by simp [hl0, hdef]⟩
            have hcl : c.label = d := by
              have := List.find?_some hfind
              simp only [beq_iff_eq, hdef] at this
              exact Option.some.inj this
            have hcc : c ∈ completeChildren sub closed := by
              unfold completeChildren
              rw [hk]
              simp only [hnil]
              exact Option.mem_toList.mpr hfind
            exact ⟨c, hsub.tail hcc, hcl⟩

-- defaultCompletion computes dcomp (Sect. 2.1).
theorem mem_defaultCompletion : defaultCompletion_statement := by
  intro root states s unique defaults leaves hstates
  have hclosed : ∀ y, y ∈ states.flatMap (fun s => (root.pathToRoot s).getD []) ↔
      ∃ x ∈ states, ∃ px, root.pathToRoot x = some px ∧ y ∈ px := by
    intro y
    simp only [List.mem_flatMap]
    constructor
    · rintro ⟨x, hx, hy⟩
      cases hpx : root.pathToRoot x with
      | none => simp [hpx] at hy
      | some px => exact ⟨x, hx, px, hpx, by simpa [hpx] using hy⟩
    · rintro ⟨x, hx, px, hpx, hy⟩
      exact ⟨x, hx, by simp [hpx, hy]⟩
  unfold State.defaultCompletion
  generalize hgen : states.flatMap (fun s => (root.pathToRoot s).getD []) = closed at hclosed
  cases closed with
  | nil =>
      -- Only an empty set of states has no paths.
      have hnil : states = [] := by
        apply List.eq_nil_iff_forall_not_mem.mpr
        intro x hx
        obtain ⟨px, hpx⟩ := pathToRoot_of_hasLabel (hasLabel_of_mem_allLabels (hstates x hx))
        simpa using (hclosed x).mpr ⟨x, hx, px, hpx, pathToRoot_mem hpx⟩
      subst hnil
      simp only [List.not_mem_nil, false_iff]
      intro h
      induction h with
      | base _ h => simp at h
      | parent _ _ _ _ ih => exact ih
      | andChild _ _ _ _ _ ih => exact ih
      | orDefault _ _ _ _ _ _ ih => exact ih
  | cons a rest =>
      have hne : states ≠ [] := by
        rintro rfl
        simp at hgen
      simp only
      rw [mem_normalizeLabels, mem_completeWithFuel root.size root (by omega)]
      exact entered_iff_inDefaultCompletion unique defaults leaves hne
        (fun x hx => hasLabel_of_mem_allLabels (hstates x hx)) hclosed

-- normalizeLabels is canonical: lists with the same labels normalize to
-- the same list.

theorem nodup_eraseDups : ∀ (n : Nat) (l : List String), l.length ≤ n -> l.eraseDups.Nodup := by
  intro n
  induction n with
  | zero =>
      intro l h
      cases l with
      | nil => simp
      | cons => simp at h
  | succ n ih =>
      intro l h
      cases l with
      | nil => simp
      | cons a as =>
          rw [List.eraseDups_cons, List.nodup_cons]
          refine ⟨by simp [List.mem_eraseDups], ih _ ?_⟩
          have := List.length_filter_le (fun b => !b == a) as
          simp at h
          omega

theorem mem_foldr_insertLabel {a : String} :
    ∀ {l : List String}, a ∈ l.foldr insertLabel [] ↔ a ∈ l
  | [] => by simp
  | x :: xs => by simp [mem_insertLabel, mem_foldr_insertLabel (l := xs)]

theorem pairwise_lt_insertLabel {a : String} :
    ∀ {l : List String}, l.Pairwise (· < ·) -> a ∉ l -> (insertLabel a l).Pairwise (· < ·)
  | [], _, _ => by simp [insertLabel]
  | b :: bs, h, ha => by
      have hab : a ≠ b := fun e => ha (by simp [e])
      rw [List.pairwise_cons] at h
      unfold insertLabel
      split
      · rename_i hle
        have hlt : a < b := String.not_le.mp (fun h => hab (String.le_antisymm hle h))
        refine List.pairwise_cons.mpr ⟨?_, List.pairwise_cons.mpr h⟩
        intro c hc
        rcases List.mem_cons.mp hc with rfl | hc
        · exact hlt
        · exact String.lt_trans hlt (h.1 c hc)
      · rename_i hle
        have hlt : b < a := String.not_le.mp hle
        refine List.pairwise_cons.mpr ⟨?_, pairwise_lt_insertLabel h.2 (fun h => ha (by simp [h]))⟩
        intro c hc
        rcases mem_insertLabel.mp hc with rfl | hc
        · exact hlt
        · exact h.1 c hc

theorem pairwise_lt_foldr_insertLabel :
    ∀ {l : List String}, l.Nodup -> (l.foldr insertLabel []).Pairwise (· < ·)
  | [], _ => by simp
  | x :: xs, h => by
      rw [List.nodup_cons] at h
      exact pairwise_lt_insertLabel (pairwise_lt_foldr_insertLabel h.2)
        (fun hx => h.1 (mem_foldr_insertLabel.mp hx))

theorem eq_of_pairwise_lt :
    ∀ {l l' : List String}, l.Pairwise (· < ·) -> l'.Pairwise (· < ·) ->
      (∀ x, x ∈ l ↔ x ∈ l') -> l = l'
  | [], [], _, _, _ => rfl
  | [], y :: _, _, _, h => by simpa using (h y).mpr (by simp)
  | x :: _, [], _, _, h => by simpa using (h x).mp (by simp)
  | x :: xs, y :: ys, hl, hl', h => by
      rw [List.pairwise_cons] at hl hl'
      have hxy : x = y := by
        rcases List.mem_cons.mp ((h x).mp (by simp)) with hx | hx
        · exact hx
        · rcases List.mem_cons.mp ((h y).mpr (by simp)) with hy | hy
          · exact hy.symm
          · exact absurd (String.lt_trans (hl.1 y hy) (hl'.1 x hx)) (String.lt_irrefl x)
      subst hxy
      have hrest : ∀ z, z ∈ xs ↔ z ∈ ys := by
        intro z
        constructor
        · intro hz
          rcases List.mem_cons.mp ((h z).mp (by simp [hz])) with rfl | hz'
          · exact absurd (hl.1 z hz) (String.lt_irrefl z)
          · exact hz'
        · intro hz
          rcases List.mem_cons.mp ((h z).mpr (by simp [hz])) with rfl | hz'
          · exact absurd (hl'.1 z hz) (String.lt_irrefl z)
          · exact hz'
      rw [eq_of_pairwise_lt hl.2 hl'.2 hrest]

theorem normalizeLabels_congr {l l' : List String} (h : ∀ x, x ∈ l ↔ x ∈ l') :
    normalizeLabels l = normalizeLabels l' := by
  apply eq_of_pairwise_lt
  · exact pairwise_lt_foldr_insertLabel (nodup_eraseDups _ l (Nat.le_refl _))
  · exact pairwise_lt_foldr_insertLabel (nodup_eraseDups _ l' (Nat.le_refl _))
  · intro x
    rw [mem_normalizeLabels, mem_normalizeLabels]
    exact h x

theorem normalizeLabels_idem (l : List String) :
    normalizeLabels (normalizeLabels l) = normalizeLabels l :=
  normalizeLabels_congr fun _ => mem_normalizeLabels

theorem normalized_initialConfiguration (root : State) :
    normalizeLabels root.initialConfiguration = root.initialConfiguration := by
  unfold State.initialConfiguration State.defaultCompletion
  split
  · rfl
  · exact normalizeLabels_idem _

theorem normalized_nextConfig (root : State) (config : List String) (step : List Transition) :
    normalizeLabels (nextConfig root config step) = nextConfig root config step :=
  normalizeLabels_idem _

-- nextConfig depends only on which states and transitions its arguments
-- contain.
theorem nextConfig_congr {root : State} {config config' : List String}
    {step step' : List Transition} (hc : ∀ s, s ∈ config ↔ s ∈ config')
    (hs : ∀ t, t ∈ step ↔ t ∈ step') :
    nextConfig root config step = nextConfig root config' step' := by
  unfold nextConfig
  apply normalizeLabels_congr
  intro s
  simp only [List.mem_append, List.mem_filter, List.mem_flatMap, Bool.not_eq_true',
    List.any_eq_false, decide_eq_true_eq]
  constructor
  · rintro (⟨h1, h2⟩ | ⟨t, ht, h⟩)
    · exact Or.inl ⟨(hc s).mp h1, fun t ht => h2 t ((hs t).mpr ht)⟩
    · exact Or.inr ⟨t, (hs t).mp ht, h⟩
  · rintro (⟨h1, h2⟩ | ⟨t, ht, h⟩)
    · exact Or.inl ⟨(hc s).mpr h1, fun t ht => h2 t ((hs t).mp ht)⟩
    · exact Or.inr ⟨t, (hs t).mpr ht, h⟩

end SC
