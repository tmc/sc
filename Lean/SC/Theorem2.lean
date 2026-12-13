import SC.Theorem1
import SC.Legality

namespace SC

-- Theorems 2 and 7 (Eshuis 2009, Sect. 5.2, 5.5) for external input.
-- A fixpoint run is a sequence of reactions, each an →event and a
-- →step transition; by Theorem 1 each reaction is a Statemate superstep
-- and back. The transitions a superstep takes are consistent, so at
-- most one of them changes the states of a sequential component X, and
-- X changes at most once in the superstep.

-- Stuttering equivalence from reactions.

-- switchBlocks P A lists the block boundaries 0, P 0 + 1, A 0, P 1 + 1,
-- A 1, ... of a run whose reaction r occupies positions P r to P (r + 1)
-- and changes its observation at A r.
def switchBlocks (P A : Nat -> Nat) : Nat -> Nat
  | 0 => 0
  | j + 1 => if j % 2 = 0 then P (j / 2) + 1 else A (j / 2)

theorem switchBlocks_one {P A : Nat -> Nat} (hP : P 0 = 0) : switchBlocks P A 1 = 1 := by
  simp [switchBlocks, hP]

theorem switchBlocks_odd (P A : Nat -> Nat) (r : Nat) :
    switchBlocks P A (2 * r + 1) = P r + 1 := by
  simp only [switchBlocks]
  rw [ite_eq_left (by omega), show 2 * r / 2 = r by omega]

theorem switchBlocks_even (P A : Nat -> Nat) (r : Nat) :
    switchBlocks P A (2 * r + 2) = A r := by
  show switchBlocks P A ((2 * r + 1) + 1) = A r
  simp only [switchBlocks]
  rw [ite_eq_right (by omega), show (2 * r + 1) / 2 = r by omega]

theorem switchBlocks_increasing {P A : Nat -> Nat} (hP : P 0 = 0)
    (hPA : ∀ r, P r + 1 < A r ∧ A r ≤ P (r + 1)) : StrictlyIncreasing (switchBlocks P A) := by
  refine ⟨rfl, fun j => ?_⟩
  obtain ⟨r, rfl | rfl | rfl⟩ : ∃ r, j = 0 ∨ j = 2 * r + 1 ∨ j = 2 * r + 2 :=
    ⟨(j - 1) / 2, by omega⟩
  · show 0 < switchBlocks P A 1
    rw [switchBlocks_one hP]
    omega
  · show switchBlocks P A (2 * r + 1) < switchBlocks P A (2 * r + 2)
    rw [switchBlocks_odd, switchBlocks_even]
    exact (hPA r).1
  · show switchBlocks P A (2 * r + 2) < switchBlocks P A (2 * (r + 1) + 1)
    rw [switchBlocks_even, switchBlocks_odd]
    have := (hPA r).2
    omega

-- Two runs made of reactions with the same observations are stuttering
-- equivalent. Reaction r of π occupies positions P r to P (r + 1) and
-- of π' positions Q r to Q (r + 1); each agrees with the start of the
-- reaction after its first position and before A r or B r, and with the
-- end from there on.
theorem stutteringEquivalent_of_switches {α β : Type} {R : α -> β -> Prop} {π : Nat -> α}
    {π' : Nat -> β} (P A Q B : Nat -> Nat) (hP : P 0 = 0) (hQ : Q 0 = 0)
    (hPA : ∀ r, P r + 1 < A r ∧ A r ≤ P (r + 1)) (hQB : ∀ r, Q r + 1 < B r ∧ B r ≤ Q (r + 1))
    (h0 : R (π 0) (π' 0))
    (hbefore : ∀ r l m, P r < l -> l < A r -> Q r < m -> m < B r -> R (π l) (π' m))
    (hafter : ∀ r l m, A r ≤ l -> l ≤ P (r + 1) -> B r ≤ m -> m ≤ Q (r + 1) -> R (π l) (π' m)) :
    StutteringEquivalent R π π' := by
  refine ⟨switchBlocks P A, switchBlocks Q B, switchBlocks_increasing hP hPA,
    switchBlocks_increasing hQ hQB, fun j l m hl hm => ?_⟩
  obtain ⟨r, rfl | rfl | rfl⟩ : ∃ r, j = 0 ∨ j = 2 * r + 1 ∨ j = 2 * r + 2 :=
    ⟨(j - 1) / 2, by omega⟩
  · have hl2 : l < switchBlocks P A 1 := hl.2
    have hm2 : m < switchBlocks Q B 1 := hm.2
    rw [switchBlocks_one hP] at hl2
    rw [switchBlocks_one hQ] at hm2
    rw [show l = 0 by omega, show m = 0 by omega]
    exact h0
  · have hl1 : switchBlocks P A (2 * r + 1) ≤ l := hl.1
    have hl2 : l < switchBlocks P A (2 * r + 2) := hl.2
    have hm1 : switchBlocks Q B (2 * r + 1) ≤ m := hm.1
    have hm2 : m < switchBlocks Q B (2 * r + 2) := hm.2
    rw [switchBlocks_odd] at hl1 hm1
    rw [switchBlocks_even] at hl2 hm2
    exact hbefore r l m (by omega) hl2 (by omega) hm2
  · have hl1 : switchBlocks P A (2 * r + 2) ≤ l := hl.1
    have hl2 : l < switchBlocks P A (2 * (r + 1) + 1) := hl.2
    have hm1 : switchBlocks Q B (2 * r + 2) ≤ m := hm.1
    have hm2 : m < switchBlocks Q B (2 * (r + 1) + 1) := hm.2
    rw [switchBlocks_even] at hl1 hm1
    rw [switchBlocks_odd] at hl2 hm2
    exact hafter r l m hl1 (by omega) hm1 (by omega)

-- Concatenating segments. Segment r has positions 0 to len r - 1.

def segmentStart (len : Nat -> Nat) : Nat -> Nat
  | 0 => 0
  | r + 1 => segmentStart len r + len r

-- locateSegment len m is the segment and position within it of
-- position m of the concatenation.
def locateSegment (len : Nat -> Nat) : Nat -> Nat × Nat
  | 0 => (0, 0)
  | m + 1 =>
      let p := locateSegment len m
      if p.2 + 1 < len p.1 then (p.1, p.2 + 1) else (p.1 + 1, 0)

def concatSegments {α : Type} (len : Nat -> Nat) (seg : Nat -> Nat -> α) (m : Nat) : α :=
  seg (locateSegment len m).1 (locateSegment len m).2

section Segments

variable {len : Nat -> Nat}

theorem le_segmentStart (hlen : ∀ r, 0 < len r) : ∀ r, r ≤ segmentStart len r
  | 0 => Nat.le_refl 0
  | r + 1 => by
      have := le_segmentStart hlen r
      have := hlen r
      simp only [segmentStart]
      omega

theorem exists_segment (hlen : ∀ r, 0 < len r) :
    ∀ m, ∃ r o, o < len r ∧ m = segmentStart len r + o
  | 0 => ⟨0, 0, hlen 0, rfl⟩
  | m + 1 => by
      obtain ⟨r, o, ho, rfl⟩ := exists_segment hlen m
      by_cases h : o + 1 < len r
      · exact ⟨r, o + 1, h, by omega⟩
      · exact ⟨r + 1, 0, hlen (r + 1), by simp only [segmentStart]; omega⟩

theorem locateSegment_start (hlen : ∀ r, 0 < len r) :
    ∀ m r o, o < len r -> m = segmentStart len r + o -> locateSegment len m = (r, o)
  | 0, r, o, _, hm => by
      have := le_segmentStart hlen r
      obtain rfl : r = 0 := by omega
      obtain rfl : o = 0 := by simp only [segmentStart] at hm; omega
      rfl
  | m + 1, r, o, ho, hm => by
      cases o with
      | succ o =>
          have hprev := locateSegment_start hlen m r o (by omega) (by omega)
          simp only [locateSegment, hprev]
          rw [ite_eq_left ho]
      | zero =>
          cases r with
          | zero => simp [segmentStart] at hm
          | succ r =>
              have hr := hlen r
              have hprev := locateSegment_start hlen m r (len r - 1) (by omega)
                (by simp only [segmentStart] at hm; omega)
              simp only [locateSegment, hprev]
              rw [ite_eq_right (by omega)]

theorem concatSegments_start (hlen : ∀ r, 0 < len r) {α : Type} (seg : Nat -> Nat -> α)
    {r o : Nat} (ho : o < len r) : concatSegments len seg (segmentStart len r + o) = seg r o := by
  unfold concatSegments
  rw [locateSegment_start hlen _ r o ho rfl]

theorem concatSegments_inner (hlen : ∀ r, 0 < len r) {α : Type} (seg : Nat -> Nat -> α)
    {r k : Nat} (hk : k + 1 < len r) :
    concatSegments len seg (segmentStart len r + 1 + k) = seg r (k + 1) := by
  rw [show segmentStart len r + 1 + k = segmentStart len r + (k + 1) by omega]
  exact concatSegments_start hlen seg hk

theorem concatSegments_last (hlen : ∀ r, 0 < len r) {α : Type} (seg : Nat -> Nat -> α)
    {r k : Nat} (hk : k + 1 = len r) :
    concatSegments len seg (segmentStart len r + 1 + k) = seg (r + 1) 0 := by
  rw [show segmentStart len r + 1 + k = segmentStart len (r + 1) + 0 by
    simp only [segmentStart]; omega]
  exact concatSegments_start hlen seg (hlen (r + 1))

-- Moves within segments and from the end of each to the start of the
-- next make a path.
theorem concatSegments_next (hlen : ∀ r, 0 < len r) {α : Type} {next : α -> α -> Prop}
    {seg : Nat -> Nat -> α} (hin : ∀ r o, o + 1 < len r -> next (seg r o) (seg r (o + 1)))
    (hlast : ∀ r, next (seg r (len r - 1)) (seg (r + 1) 0)) (m : Nat) :
    next (concatSegments len seg m) (concatSegments len seg (m + 1)) := by
  obtain ⟨r, o, ho, rfl⟩ := exists_segment hlen m
  rw [concatSegments_start hlen seg ho]
  by_cases h : o + 1 < len r
  · rw [show segmentStart len r + o + 1 = segmentStart len r + (o + 1) by omega,
      concatSegments_start hlen seg h]
    exact hin r o h
  · have hr : segmentStart len r + o + 1 = segmentStart len (r + 1) + 0 := by
      simp only [segmentStart]
      omega
    rw [hr, concatSegments_start hlen seg (hlen (r + 1)), show o = len r - 1 by omega]
    exact hlast r

end Segments

-- The least natural number with a property.
theorem exists_least {P : Nat -> Prop} (h : ∃ n, P n) : ∃ n, P n ∧ ∀ m < n, ¬ P m := by
  apply Classical.byContradiction
  intro hno
  have hall : ∀ n, ∀ m < n, ¬ P m := by
    intro n
    induction n with
    | zero => exact fun m hm => absurd hm (Nat.not_lt_zero m)
    | succ n ih =>
        intro m hm hPm
        rcases Nat.lt_succ_iff_lt_or_eq.mp hm with hm | rfl
        · exact ih m hm hPm
        · exact hno ⟨m, hPm, ih⟩
  obtain ⟨n, hn⟩ := h
  exact hall (n + 1) n (Nat.lt_succ_self n) hn

theorem mem_take_append {α : Type} (a : α) (post : List α) :
    ∀ (pre : List α) (k : Nat), pre.length < k -> a ∈ (pre ++ a :: post).take k
  | [], k + 1, _ => by simp
  | b :: pre, k + 1, h => by
      rw [List.cons_append, List.take_succ_cons]
      exact List.mem_cons_of_mem b (mem_take_append a post pre k (by simp at h; omega))
  | _, 0, h => absurd h (Nat.not_lt_zero _)

theorem valuation_eq {v : Valuation} {config input : List String} (hc : v.config = config)
    (hi : v.input = input) : v = ⟨config, input⟩ := by
  subst hc hi
  rfl

-- Supersteps.

-- superstepVal chart v steps k is the valuation after the first k steps.
def superstepVal (chart : Chart) (v : Valuation) (steps : List (List Transition)) (k : Nat) :
    Valuation :=
  (steps.take k).foldl (statemateNext chart) v

-- reactionVal chart config input steps lists the valuations of a
-- Statemate reaction: ⟨config, []⟩, then those of the superstep.
def reactionVal (chart : Chart) (config input : List String) (steps : List (List Transition)) :
    Nat -> Valuation
  | 0 => ⟨config, []⟩
  | k + 1 => superstepVal chart ⟨config, input⟩ steps k

-- runSteps stepOf q d lists the steps a run takes at positions q to
-- q + d - 1.
def runSteps (stepOf : Nat -> List Transition) (q : Nat) : Nat -> List (List Transition)
  | 0 => []
  | d + 1 => stepOf q :: runSteps stepOf (q + 1) d

theorem runSteps_length (stepOf : Nat -> List Transition) :
    ∀ (q d : Nat), (runSteps stepOf q d).length = d
  | _, 0 => rfl
  | q, d + 1 => by simp [runSteps, runSteps_length stepOf (q + 1) d]

section Supersteps

variable {chart : Chart}

theorem superstepVal_zero (v : Valuation) (steps : List (List Transition)) :
    superstepVal chart v steps 0 = v := by
  simp [superstepVal]

theorem superstepVal_cons_succ (v : Valuation) (step : List Transition)
    (steps : List (List Transition)) (k : Nat) :
    superstepVal chart v (step :: steps) (k + 1) =
      superstepVal chart (statemateNext chart v step) steps k := by
  simp [superstepVal]

theorem superstepVal_config :
    ∀ (v : Valuation) (steps : List (List Transition)) (k : Nat),
      (superstepVal chart v steps k).config = (steps.take k).foldl (nextConfig chart.root) v.config
  | v, [], k => by simp [superstepVal]
  | v, step :: steps, 0 => by simp [superstepVal]
  | v, step :: steps, k + 1 => by
      rw [superstepVal_cons_succ, superstepVal_config]
      simp [statemateNext]

-- The valuations of a superstep are unstable and each moves to the next.
theorem statemateSuperstep_val {v v' : Valuation} {steps : List (List Transition)}
    (h : StatemateSuperstep chart v steps v') :
    superstepVal chart v steps steps.length = v' ∧
      ∀ k < steps.length, ¬ StatemateStable chart (superstepVal chart v steps k) ∧
        StatemateMove chart (superstepVal chart v steps k) (superstepVal chart v steps (k + 1)) := by
  induction h with
  | stable v _ => exact ⟨superstepVal_zero v [], fun k hk => absurd hk (Nat.not_lt_zero k)⟩
  | step v step steps v' hn hstep _ ih =>
      refine ⟨by rw [List.length_cons, superstepVal_cons_succ]; exact ih.1, fun k hk => ?_⟩
      cases k with
      | zero =>
          rw [superstepVal_zero, superstepVal_cons_succ, superstepVal_zero]
          exact ⟨hn, StatemateMove.step v step hn hstep⟩
      | succ k =>
          rw [superstepVal_cons_succ, superstepVal_cons_succ]
          exact ih.2 k (by simp at hk; omega)

-- The steps a run takes from q while unstable form a superstep.
theorem runSteps_superstep {π' : Nat -> Valuation} {stepOf : Nat -> List Transition}
    (hstepOf : ∀ m, ¬ StatemateStable chart (π' m) ->
      IsStep chart SemanticsVariant.statemate (π' m).config (π' m).input (stepOf m) ∧
        π' (m + 1) = statemateNext chart (π' m) (stepOf m)) :
    ∀ (d q : Nat), (∀ j < d, ¬ StatemateStable chart (π' (q + j))) ->
      StatemateStable chart (π' (q + d)) ->
      StatemateSuperstep chart (π' q) (runSteps stepOf q d) (π' (q + d)) ∧
        ∀ k ≤ d, superstepVal chart (π' q) (runSteps stepOf q d) k = π' (q + k)
  | 0, q, _, hs => ⟨StatemateSuperstep.stable _ hs, fun k hk => by
      obtain rfl : k = 0 := by omega
      rfl⟩
  | d + 1, q, hun, hs => by
      have hn : ¬ StatemateStable chart (π' q) := hun 0 (Nat.zero_lt_succ d)
      obtain ⟨hstep, hnext⟩ := hstepOf q hn
      obtain ⟨hss, hval⟩ := runSteps_superstep hstepOf d (q + 1)
        (fun j hj => by
          rw [show q + 1 + j = q + (j + 1) by omega]
          exact hun (j + 1) (by omega))
        (by rw [show q + 1 + d = q + (d + 1) by omega]; exact hs)
      rw [hnext] at hss hval
      refine ⟨?_, fun k hk => ?_⟩
      · rw [show q + (d + 1) = q + 1 + d by omega]
        exact StatemateSuperstep.step _ _ _ _ hn hstep hss
      · cases k with
        | zero => rfl
        | succ k =>
            show superstepVal chart (π' q) (stepOf q :: runSteps stepOf (q + 1) d) (k + 1) = _
            rw [superstepVal_cons_succ, hval k (by omega), show q + 1 + k = q + (k + 1) by omega]

end Supersteps

-- Sequential components.

-- States within two orthogonal states are orthogonal.
theorem orthogonal_of_orthogonal_within {root : State} (unique : UniqueLabels root)
    {a b x y : String} (hx : HasLabel root x) (hy : HasLabel root y) (hxa : Within root x a)
    (hyb : Within root y b) (hab : Orthogonal root a b) : Orthogonal root x y := by
  have hxy : ¬ AncestrallyRelated root x y := by
    rintro (rfl | hxy | hyx)
    · exact hab.1 (ancestrallyRelated_of_within unique hxa hyb)
    · exact hab.1 (ancestrallyRelated_of_within unique
        (within_transitive root unique (Or.inr hxy) hxa) hyb)
    · exact hab.1 (ancestrallyRelated_of_within unique hxa
        (within_transitive root unique (Or.inr hyx) hyb))
  obtain ⟨px, hpx⟩ := pathToRoot_of_hasLabel hx
  obtain ⟨py, hpy⟩ := pathToRoot_of_hasLabel hy
  exact ⟨hxy, (splitByAndAncestor_iff_of_within unique hpx hpy hxa hyb hab.1).mpr hab.2⟩

-- At most one transition of a consistent set has a state of a
-- sequential component in its scope (proof of Theorem 2).
theorem eq_of_inScope_component {root : State} (unique : UniqueLabels root) {X : List String}
    (hX : SequentialComponent root X) {t u : Transition} (htu : TransitionsConsistent root t u)
    {x y : String} (hx : x ∈ X) (hy : y ∈ X) (htx : InScope root t x) (huy : InScope root u y) :
    t = u := by
  apply Classical.byContradiction
  intro hne
  rcases htu with h | ⟨a, ha, b, hb, hab⟩
  · exact hne h
  obtain ⟨a', ha', hxa⟩ := htx
  obtain ⟨b', hb', hyb⟩ := huy
  rw [Option.mem_def] at ha ha' hb hb'
  rw [ha] at ha'
  rw [hb] at hb'
  cases ha'
  cases hb'
  have horth := orthogonal_of_orthogonal_within unique
    (hasLabel_of_mem_allLabels (hX.1 x hx)) (hasLabel_of_mem_allLabels (hX.1 y hy)) hxa hyb hab
  rcases hX.2.1 x hx y hy with h | h
  · exact h (Or.inr horth.2)
  · exact horth.1 h

-- Transitions none of which has a state of X in scope leave X alone.
theorem mem_nextConfig_of_none {root : State} {X : List String} {S : List Transition}
    (hS : ∀ u ∈ S, ∀ x ∈ X, ¬ InScope root u x) (config : List String) {x : String}
    (hx : x ∈ X) : x ∈ nextConfig root config S ↔ x ∈ config := by
  rw [mem_nextConfig]
  constructor
  · rintro (⟨h, _⟩ | ⟨u, hu, hent⟩)
    · exact h
    · exact absurd (inScope_of_mem_entered hent) (hS u hu x hx)
  · exact fun h => Or.inl ⟨h, fun u hu => hS u hu x hx⟩

-- Transitions of which only t has a state of X in scope change X as t
-- does.
theorem mem_nextConfig_of_only {root : State} {X : List String} {S : List Transition}
    {t : Transition} (htS : t ∈ S) (honly : ∀ u ∈ S, ∀ x ∈ X, InScope root u x -> u = t)
    (config : List String) {x : String} (hx : x ∈ X) :
    x ∈ nextConfig root config S ↔ (x ∈ config ∧ ¬ InScope root t x) ∨ x ∈ entered root t := by
  rw [mem_nextConfig]
  constructor
  · rintro (⟨h, hout⟩ | ⟨u, hu, hent⟩)
    · exact Or.inl ⟨h, hout t htS⟩
    · rw [honly u hu x hx (inScope_of_mem_entered hent)] at hent
      exact Or.inr hent
  · rintro (⟨h, hout⟩ | hent)
    · exact Or.inl ⟨h, fun u hu hux => hout (honly u hu x hx hux ▸ hux)⟩
    · exact Or.inr ⟨t, htS, hent⟩

-- Part D of a consistent step changes X as the whole step does once one
-- of its transitions has a state of X in scope.
theorem mem_nextConfig_of_touched {root : State} (unique : UniqueLabels root) {X : List String}
    (hX : SequentialComponent root X) {step D : List Transition}
    (hcons : ConsistentStep root step) (hD : ∀ t ∈ D, t ∈ step)
    (htouch : ∃ t ∈ D, ∃ x ∈ X, InScope root t x) (config : List String) {x : String}
    (hx : x ∈ X) : x ∈ nextConfig root config D ↔ x ∈ nextConfig root config step := by
  obtain ⟨t, ht, x0, hx0, htx0⟩ := htouch
  have huniq : ∀ u ∈ step, ∀ y ∈ X, InScope root u y -> u = t := fun u hu y hy huy =>
    eq_of_inScope_component unique hX (hcons u hu t (hD t ht)) hy hx0 huy htx0
  rw [mem_nextConfig_of_only ht (fun u hu => huniq u (hD u hu)) config hx,
    mem_nextConfig_of_only (hD t ht) huniq config hx]

-- Along steps whose transitions are pairwise consistent, the states of
-- a sequential component change at most once: they agree with the
-- start before the a-th step and with the end from it on.
theorem exists_switch {root : State} (unique : UniqueLabels root) {X : List String}
    (hX : SequentialComponent root X) {steps : List (List Transition)}
    (hcons : ConsistentStep root steps.flatten) (hne : steps ≠ []) (config : List String) :
    ∃ a, 1 ≤ a ∧ a ≤ steps.length ∧
      (∀ k < a, ∀ x ∈ X,
        x ∈ (steps.take k).foldl (nextConfig root) config ↔ x ∈ config) ∧
      (∀ k, a ≤ k -> ∀ x ∈ X,
        x ∈ (steps.take k).foldl (nextConfig root) config ↔
          x ∈ steps.foldl (nextConfig root) config) := by
  have hdisj := disjoint_of_consistentStep unique hcons
  have htake : ∀ k, ∀ t ∈ (steps.take k).flatten, t ∈ steps.flatten := by
    intro k t ht
    obtain ⟨St, hSt, htSt⟩ := List.mem_flatten.mp ht
    exact List.mem_flatten.mpr ⟨St, List.mem_of_mem_take hSt, htSt⟩
  have hfold : ∀ k x, x ∈ (steps.take k).foldl (nextConfig root) config ↔
      x ∈ nextConfig root config (steps.take k).flatten := fun k x =>
    mem_foldl_nextConfig_flatten (fun a ha b hb => hdisj a (htake k a ha) b (htake k b hb))
  have hfoldAll : ∀ x, x ∈ steps.foldl (nextConfig root) config ↔
      x ∈ nextConfig root config steps.flatten := fun x =>
    mem_foldl_nextConfig_flatten hdisj
  have hlen : 1 ≤ steps.length := by
    cases steps with
    | nil => exact absurd rfl hne
    | cons _ _ => simp
  by_cases hex : ∃ t ∈ steps.flatten, ∃ x ∈ X, InScope root t x
  · obtain ⟨t, ht, x0, hx0, htx0⟩ := hex
    -- t is the only transition with a state of X in scope.
    have huniq : ∀ u ∈ steps.flatten, ∀ x ∈ X, InScope root u x -> u = t :=
      fun u hu x hx hux => eq_of_inScope_component unique hX (hcons u hu t ht) hx hx0 hux htx0
    obtain ⟨pre, St, post, hsplit, htSt, hpre⟩ :=
      exists_first_not (P := fun St : List Transition => t ∉ St) (by
        obtain ⟨St, hSt, htSt⟩ := List.mem_flatten.mp ht
        exact ⟨St, hSt, fun h => h htSt⟩)
    have htSt' : t ∈ St := Classical.byContradiction htSt
    refine ⟨pre.length + 1, Nat.le_add_left 1 _, by rw [hsplit]; simp, ?_, ?_⟩
    · intro k hk x hx
      rw [hfold]
      apply mem_nextConfig_of_none _ config hx
      intro u hu y hy huy
      have hut := huniq u (htake k u hu) y hy huy
      rw [hsplit, List.take_append_of_le_length (by omega)] at hu
      obtain ⟨b, hb, hub⟩ := List.mem_flatten.mp hu
      exact hpre b (List.mem_of_mem_take hb) (hut ▸ hub)
    · intro k hk x hx
      have htk : t ∈ (steps.take k).flatten := by
        apply List.mem_flatten.mpr
        refine ⟨St, ?_, htSt'⟩
        rw [hsplit]
        exact mem_take_append St post pre k (by omega)
      rw [hfold, hfoldAll]
      exact mem_nextConfig_of_touched unique hX hcons (htake k) ⟨t, htk, x0, hx0, htx0⟩ config hx
  · have hnone : ∀ S : List Transition, (∀ u ∈ S, u ∈ steps.flatten) ->
        ∀ x ∈ X, x ∈ nextConfig root config S ↔ x ∈ config :=
      fun S hS x hx => mem_nextConfig_of_none
        (fun u hu x hx hux => hex ⟨u, hS u hu, x, hx, hux⟩) config hx
    refine ⟨1, Nat.le_refl 1, hlen, fun k _ x hx => ?_, fun k _ x hx => ?_⟩
    · rw [hfold, hnone _ (htake k) x hx]
    · rw [hfold, hfoldAll, hnone _ (htake k) x hx, hnone _ (fun u hu => hu) x hx]

-- Legality.

-- A state containing an active state is active.
theorem mem_of_within {root : State} (unique : UniqueLabels root) {config : List String}
    (legal : LegalConfiguration root config) {s a : String} (hs : s ∈ config)
    (h : Within root s a) : a ∈ config := by
  rcases h with rfl | h
  · exact hs
  · obtain ⟨path, hpath⟩ := pathToRoot_of_hasLabel (hasLabel_of_mem_allLabels (legal.1 s hs))
    exact mem_config_of_mem_path unique legal _ (Nat.le_refl _) hs hpath a
      (mem_path_of_isAncestor hpath h).1

section Runs

variable {chart : Chart}

-- A step from a legal configuration reaches a legal one, since the
-- targets of each transition are consistent (Sect. 2.2.1).
theorem legal_nextConfig_of_isStep (sc : IsStatechart chart) {variant : SemanticsVariant}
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

-- Moves.

-- From a valuation without input a fixpoint move is an →event
-- transition, and from one with input a →step transition (Sect. 3.2).
theorem fixpointMove_of_nil {v w : Valuation} (hv : v.input = [])
    (h : FixpointMove chart v w) : w.config = v.config ∧ w.input ≠ [] := by
  cases h with
  | event _ _ hinput => exact ⟨rfl, hinput⟩
  | step _ _ hn => exact absurd hv hn

theorem fixpointMove_of_ne_nil {v w : Valuation} (hv : v.input ≠ [])
    (h : FixpointMove chart v w) :
    ∃ step, IsStep chart SemanticsVariant.fixpoint v.config (v.input ++ generatedEvents step) step ∧
      w = ⟨nextConfig chart.root v.config step, []⟩ := by
  cases h with
  | event => exact (hv rfl).elim
  | step _ step _ hstep => exact ⟨step, hstep, rfl⟩

-- From an unstable valuation a Statemate move is a →step transition
-- (Sect. 3.3).
theorem statemateMove_of_unstable {v w : Valuation} (hv : ¬ StatemateStable chart v)
    (h : StatemateMove chart v w) :
    ∃ step, IsStep chart SemanticsVariant.statemate v.config v.input step ∧
      w = statemateNext chart v step := by
  cases h with
  | event _ _ hs _ => exact absurd hs hv
  | step _ step _ hstep => exact ⟨step, hstep, rfl⟩

-- Fixpoint runs.

-- From a valuation without input, a fixpoint run with external input
-- takes an →event transition to external input and then a →step
-- transition.
theorem fixpointExternal_reaction {π : Nat -> Valuation}
    (hπ : IsPath (fixpointExternalSTS chart) π) {p : Nat} (hp : (π p).input = []) :
    (π (p + 1)).config = (π p).config ∧ (π (p + 1)).input ≠ [] ∧
      (∀ e ∈ (π (p + 1)).input, e ∉ internalEvents chart) ∧
      ∃ step, IsStep chart SemanticsVariant.fixpoint (π p).config
        ((π (p + 1)).input ++ generatedEvents step) step ∧
        π (p + 2) = ⟨nextConfig chart.root (π p).config step, []⟩ := by
  obtain ⟨hm, hext⟩ := hπ p
  obtain ⟨hc, hne⟩ := fixpointMove_of_nil hp hm
  obtain ⟨step, hstep, heq⟩ := fixpointMove_of_ne_nil hne (hπ (p + 1)).1
  rw [hc] at hstep heq
  exact ⟨hc, hne, hext hp, step, hstep, heq⟩

-- The even positions of a fixpoint run with external input have no
-- input and a legal configuration.
theorem fixpointExternal_stable (sc : IsStatechart chart) {π : Nat -> Valuation}
    (hπ : IsRun (fixpointExternalSTS chart) π) :
    ∀ r, (π (2 * r)).input = [] ∧ LegalConfiguration chart.root (π (2 * r)).config
  | 0 => by
      have h0 : π 0 = ⟨chart.root.initialConfiguration, []⟩ := hπ.1
      show (π 0).input = [] ∧ LegalConfiguration chart.root (π 0).config
      rw [h0]
      exact ⟨rfl, legal_initialConfiguration sc.unique sc.orDefaults sc.leaves⟩
  | r + 1 => by
      obtain ⟨hs, legal⟩ := fixpointExternal_stable sc hπ r
      obtain ⟨-, -, -, step, hstep, heq⟩ := fixpointExternal_reaction hπ.2 hs
      rw [show 2 * (r + 1) = 2 * r + 2 by omega, heq]
      exact ⟨rfl, legal_nextConfig_of_isStep sc legal hstep⟩

-- Statemate runs.

-- The valuations of a Statemate reaction to external input are related
-- by moves of statemateExternalSTS.
theorem reactionVal_next (c1 : C1 chart) {config input config' : List String}
    {steps : List (List Transition)} (hne : input ≠ [])
    (hext : ∀ e ∈ input, e ∉ internalEvents chart)
    (hss : StatemateSuperstep chart ⟨config, input⟩ steps ⟨config', []⟩) :
    (∀ o < steps.length, (statemateExternalSTS chart).next
      (reactionVal chart config input steps o) (reactionVal chart config input steps (o + 1))) ∧
    (statemateExternalSTS chart).next (reactionVal chart config input steps steps.length)
      ⟨config', []⟩ := by
  obtain ⟨hlast, hmoves⟩ := statemateSuperstep_val hss
  have hnext : ∀ k < steps.length, (statemateExternalSTS chart).next
      (superstepVal chart ⟨config, input⟩ steps k)
      (superstepVal chart ⟨config, input⟩ steps (k + 1)) :=
    fun k hk => ⟨(hmoves k hk).2, fun hs => absurd hs (hmoves k hk).1⟩
  have hpos : 0 < steps.length := by
    cases steps with
    | nil => exact absurd (statemateSuperstep_decompose hss).2.1.symm hne
    | cons => simp
  refine ⟨fun o ho => ?_, ?_⟩
  · cases o with
    | zero =>
        show (statemateExternalSTS chart).next ⟨config, []⟩
          (superstepVal chart ⟨config, input⟩ steps 0)
        rw [superstepVal_zero]
        exact ⟨StatemateMove.event config input ((statemateStable_iff_of_c1 c1 _).mpr rfl) hne,
          fun _ => hext⟩
    | succ k => exact hnext k (by omega)
  · obtain ⟨n, hn⟩ : ∃ n, steps.length = n + 1 := ⟨steps.length - 1, by omega⟩
    rw [← hlast, hn]
    exact hnext n (by omega)

-- From a valuation without input, a Statemate run with external input
-- takes an →event transition to external input and then a superstep,
-- which ends: by C1 each later step is triggered by the one before, so
-- by C2 the superstep has at most two more steps than the chart has
-- transitions (Sect. 3.3).
theorem statemateExternal_reaction (c1 : C1 chart) (c2 : C2 chart) {π' : Nat -> Valuation}
    (hπ : IsPath (statemateExternalSTS chart) π') {p : Nat} (hp : (π' p).input = []) :
    (π' (p + 1)).config = (π' p).config ∧ (π' (p + 1)).input ≠ [] ∧
      (∀ e ∈ (π' (p + 1)).input, e ∉ internalEvents chart) ∧
      ∃ steps : List (List Transition),
        StatemateSuperstep chart (π' (p + 1)) steps (π' (p + 1 + steps.length)) ∧
        ∀ k ≤ steps.length, π' (p + 1 + k) = superstepVal chart (π' (p + 1)) steps k := by
  have hstable : ∀ m, StatemateStable chart (π' m) ↔ (π' m).input = [] :=
    fun m => statemateStable_iff_of_c1 c1 _
  obtain ⟨hm, hext⟩ := hπ p
  obtain ⟨heq, hne⟩ := statemateMove_of_stable ((hstable p).mpr hp) hm
  refine ⟨by rw [heq], hne, hext ((hstable p).mpr hp), ?_⟩
  have hstep : ∀ m, ∃ St : List Transition, ¬ StatemateStable chart (π' m) ->
      IsStep chart SemanticsVariant.statemate (π' m).config (π' m).input St ∧
        π' (m + 1) = statemateNext chart (π' m) St := by
    intro m
    by_cases hm : StatemateStable chart (π' m)
    · exact ⟨[], fun h => absurd hm h⟩
    · obtain ⟨St, hSt, heq⟩ := statemateMove_of_unstable hm (hπ m).1
      exact ⟨St, fun _ => ⟨hSt, heq⟩⟩
  obtain ⟨stepOf, hstepOf⟩ := Classical.axiomOfChoice hstep
  have hend : ∃ d, StatemateStable chart (π' (p + 1 + d)) := by
    apply Classical.byContradiction
    intro hall
    have hun : ∀ d, ¬ StatemateStable chart (π' (p + 1 + d)) := fun d hd => hall ⟨d, hd⟩
    have hdepth : ∀ j, ∀ t ∈ stepOf (p + 1 + j), j ≤ triggerDepth chart t := by
      intro j
      induction j with
      | zero => exact fun _ _ => Nat.zero_le _
      | succ j ih =>
          intro t ht
          obtain ⟨hSt, hnext⟩ := hstepOf (p + 1 + j) (hun j)
          have hen := (hstepOf (p + 1 + (j + 1)) (hun (j + 1))).1.1 t ht
          obtain ⟨e, he⟩ : ∃ e, t.event = some e := by
            cases h : t.event with
            | none => exact absurd h (c1 t hen.1)
            | some e => exact ⟨e, rfl⟩
          have hein : e ∈ (π' (p + 1 + j + 1)).input := hen.2.2 e he
          rw [hnext] at hein
          obtain ⟨u, hu, heu⟩ := mem_generatedEvents.mp hein
          have := ih u hu
          have := triggerDepth_lt c2 (hSt.1 u hu).1 hen.1 ⟨e, he, heu⟩
          omega
    have hnil : stepOf (p + 1 + (chart.transitions.length + 1)) = [] := by
      apply List.eq_nil_iff_forall_not_mem.mpr
      intro t ht
      have := hdepth _ t ht
      have := triggerDepth_le chart t
      omega
    obtain ⟨-, hnext⟩ := hstepOf _ (hun (chart.transitions.length + 1))
    rw [hnil] at hnext
    apply hun (chart.transitions.length + 2)
    apply (hstable _).mpr
    rw [show p + 1 + (chart.transitions.length + 2) =
      p + 1 + (chart.transitions.length + 1) + 1 by omega, hnext]
    rfl
  obtain ⟨d, hd, hmin⟩ := exists_least hend
  obtain ⟨hss, hval⟩ := runSteps_superstep hstepOf d (p + 1) hmin hd
  refine ⟨runSteps stepOf (p + 1) d, ?_, fun k hk => ?_⟩
  · rw [runSteps_length]
    exact hss
  · rw [runSteps_length] at hk
    exact (hval k hk).symm

-- alternate config input lists ⟨config 0, []⟩, ⟨config 0, input 0⟩,
-- ⟨config 1, []⟩, ...: a fixpoint run reacting to input r in config r.
def alternate (config input : Nat -> List String) (m : Nat) : Valuation :=
  ⟨config (m / 2), if m % 2 = 0 then [] else input (m / 2)⟩

theorem alternate_even (config input : Nat -> List String) (r : Nat) :
    alternate config input (2 * r) = ⟨config r, []⟩ := by
  unfold alternate
  rw [ite_eq_left (by omega), show 2 * r / 2 = r by omega]

theorem alternate_odd (config input : Nat -> List String) (r : Nat) :
    alternate config input (2 * r + 1) = ⟨config r, input r⟩ := by
  unfold alternate
  rw [ite_eq_right (by omega), show (2 * r + 1) / 2 = r by omega]

end Runs

-- Theorem 2.

-- SwitchReaction chart X config input steps config' a: steps is a
-- superstep from ⟨config, input⟩ to ⟨config', []⟩ whose valuations
-- agree on X with config before step a and with config' from step a on.
structure SwitchReaction (chart : Chart) (X config input : List String)
    (steps : List (List Transition)) (config' : List String) (a : Nat) : Prop where
  superstep : StatemateSuperstep chart ⟨config, input⟩ steps ⟨config', []⟩
  pos : 1 ≤ a
  le : a ≤ steps.length
  before : ∀ k < a, ∀ x ∈ X,
    x ∈ (superstepVal chart ⟨config, input⟩ steps k).config ↔ x ∈ config
  after : ∀ k, a ≤ k -> ∀ x ∈ X,
    x ∈ (superstepVal chart ⟨config, input⟩ steps k).config ↔ x ∈ config'

-- The hypotheses of Theorem 2 for external input; C4 is not needed.
structure Theorem2Hypotheses (chart : Chart) (X : List String) : Prop where
  sc : IsStatechart chart
  c1 : C1 chart
  c2 : C2 chart
  c3 : C3 chart
  c5 : C5 chart
  c6 : C6Strict chart
  component : SequentialComponent chart.root X

-- The hypotheses of Theorem 7 per run (theorem7Runs_statement): those of
-- Theorem 2 without the component, since one run serves every component.
structure Theorem7Hypotheses (chart : Chart) : Prop where
  sc : IsStatechart chart
  c1 : C1 chart
  c2 : C2 chart
  c3 : C3 chart
  c5 : C5 chart
  c6 : C6Strict chart

section Theorem2

variable {chart : Chart} {X : List String}

-- A Statemate reaction to external input changes X at most once.
theorem Theorem1Hypotheses.exists_switchReaction {config input : List String}
    (h : Theorem1Hypotheses chart config input) (hinput : input ≠ [])
    (hX : SequentialComponent chart.root X) {steps : List (List Transition)}
    {config' : List String} (hss : StatemateSuperstep chart ⟨config, input⟩ steps ⟨config', []⟩) :
    ∃ a, SwitchReaction chart X config input steps config' a := by
  obtain ⟨hcfg, hinp, hsteps⟩ := statemateSuperstep_decompose hss
  have hne : steps ≠ [] := by
    rintro rfl
    exact hinput hinp.symm
  have inv := h.takenInvariant hsteps steps.length steps [] rfl (by simp)
  obtain ⟨a, h1, h2, hbefore, hafter⟩ := exists_switch h.sc.unique hX inv.consistent hne config
  refine ⟨a, hss, h1, h2, fun k hk x hx => ?_, fun k hk x hx => ?_⟩
  · rw [superstepVal_config]
    exact hbefore k hk x hx
  · rw [superstepVal_config, show config' = _ from hcfg]
    exact hafter k hk x hx

-- Runs made of the same reactions are stuttering equivalent: the
-- fixpoint run π spends positions 2r and 2r + 1 on reaction r, the
-- Statemate run π' positions Q r to Q r + 1 + (steps r).length - 1.
theorem stutteringEquivalent_of_reactions {π π' : Nat -> Valuation}
    {c I : Nat -> List String} {steps : Nat -> List (List Transition)} {a Q : Nat -> Nat}
    (hr : ∀ r, SwitchReaction chart X (c r) (I r) (steps r) (c (r + 1)) (a r))
    (hQ0 : Q 0 = 0) (hQ : ∀ r, Q (r + 1) = Q r + 1 + (steps r).length)
    (hπ0 : ∀ r, (π (2 * r)).config = c r) (hπ1 : ∀ r, (π (2 * r + 1)).config = c r)
    (hπ'0 : (π' 0).config = c 0)
    (hπ' : ∀ r k, k ≤ (steps r).length ->
      π' (Q r + 1 + k) = superstepVal chart ⟨c r, I r⟩ (steps r) k) :
    StutteringEquivalent (ComponentRelation X) π π' := by
  refine stutteringEquivalent_of_switches (fun r => 2 * r) (fun r => 2 * r + 2) Q
    (fun r => Q r + 1 + a r) rfl hQ0 (fun r => ?_) (fun r => ?_) ?_ ?_ ?_
  · show 2 * r + 1 < 2 * r + 2 ∧ 2 * r + 2 ≤ 2 * (r + 1)
    omega
  · show Q r + 1 < Q r + 1 + a r ∧ Q r + 1 + a r ≤ Q (r + 1)
    have := (hr r).pos
    have := (hr r).le
    rw [hQ r]
    omega
  · intro x _
    show x ∈ (π 0).config ↔ x ∈ (π' 0).config
    have h0 : (π 0).config = c 0 := hπ0 0
    rw [h0, hπ'0]
  · intro r l m (hl1 : 2 * r < l) (hl2 : l < 2 * r + 2) (hm1 : Q r < m)
      (hm2 : m < Q r + 1 + a r) x hx
    obtain rfl : l = 2 * r + 1 := by omega
    obtain ⟨k, rfl⟩ : ∃ k, m = Q r + 1 + k := ⟨m - (Q r + 1), by omega⟩
    show x ∈ (π (2 * r + 1)).config ↔ x ∈ (π' (Q r + 1 + k)).config
    rw [hπ1 r, hπ' r k (by have := (hr r).le; omega)]
    exact ((hr r).before k (by omega) x hx).symm
  · intro r l m (hl1 : 2 * r + 2 ≤ l) (hl2 : l ≤ 2 * (r + 1)) (hm1 : Q r + 1 + a r ≤ m)
      (hm2 : m ≤ Q (r + 1)) x hx
    obtain rfl : l = 2 * (r + 1) := by omega
    obtain ⟨k, rfl⟩ : ∃ k, m = Q r + 1 + k := ⟨m - (Q r + 1), by omega⟩
    rw [hQ r] at hm2
    show x ∈ (π (2 * (r + 1))).config ↔ x ∈ (π' (Q r + 1 + k)).config
    rw [hπ0 (r + 1), hπ' r k (by omega)]
    exact ((hr r).after k (by omega) x hx).symm

theorem Theorem2Hypotheses.theorem1 (h : Theorem2Hypotheses chart X) {config input : List String}
    (legal : LegalConfiguration chart.root config)
    (external : ∀ e ∈ input, e ∉ internalEvents chart) : Theorem1Hypotheses chart config input :=
  ⟨h.sc, h.c1, h.c2, h.c3, h.c5, h.c6, legal, external⟩

theorem Theorem2Hypotheses.toTheorem7 (h : Theorem2Hypotheses chart X) : Theorem7Hypotheses chart :=
  ⟨h.sc, h.c1, h.c2, h.c3, h.c5, h.c6⟩

theorem Theorem7Hypotheses.theorem1 (h : Theorem7Hypotheses chart) {config input : List String}
    (legal : LegalConfiguration chart.root config)
    (external : ∀ e ∈ input, e ∉ internalEvents chart) : Theorem1Hypotheses chart config input :=
  ⟨h.sc, h.c1, h.c2, h.c3, h.c5, h.c6, legal, external⟩

-- Theorem 2(i): a fixpoint run with external input has a Statemate run
-- that is stuttering equivalent to it on every component. The Statemate
-- run takes for each fixpoint reaction the superstep Theorem 1 gives.
theorem Theorem7Hypotheses.exists_statemateRun (h : Theorem7Hypotheses chart)
    {π : Nat -> Valuation} (hπ : IsRun (fixpointExternalSTS chart) π) :
    ∃ π', IsRun (statemateExternalSTS chart) π' ∧ ∀ X, SequentialComponent chart.root X ->
      StutteringEquivalent (ComponentRelation X) π π' := by
  have hst := fixpointExternal_stable h.sc hπ
  have hreact : ∀ r, ∃ steps, StatemateReaction chart (π (2 * r)).config (π (2 * r + 1)).input
      steps (π (2 * (r + 1))).config := by
    intro r
    obtain ⟨hs, legal⟩ := hst r
    obtain ⟨-, hne, hext, step, hstep, heq⟩ := fixpointExternal_reaction hπ.2 hs
    exact (h.theorem1 legal hext).statemateOutcome_of_fixpointOutcome hne
      ⟨step, hne, hstep, by rw [show 2 * (r + 1) = 2 * r + 2 by omega, heq]⟩
  obtain ⟨f, hf⟩ := Classical.axiomOfChoice hreact
  have hlen : ∀ r, 0 < (f r).length + 1 := fun r => Nat.succ_pos _
  refine ⟨concatSegments (fun r => (f r).length + 1)
      (fun r => reactionVal chart (π (2 * r)).config (π (2 * r + 1)).input (f r)),
    ⟨?_, fun i => concatSegments_next hlen (fun r o ho => ?_) (fun r => ?_) i⟩, fun X hX => ?_⟩
  · show (⟨(π (2 * 0)).config, []⟩ : Valuation) = ⟨chart.root.initialConfiguration, []⟩
    have h0 : π 0 = ⟨chart.root.initialConfiguration, []⟩ := hπ.1
    rw [show 2 * 0 = 0 from rfl, h0]
  · obtain ⟨-, hne, hext, -⟩ := fixpointExternal_reaction hπ.2 (hst r).1
    exact (reactionVal_next h.c1 hne hext (hf r)).1 o (by omega)
  · obtain ⟨-, hne, hext, -⟩ := fixpointExternal_reaction hπ.2 (hst r).1
    have := (reactionVal_next h.c1 hne hext (hf r)).2
    rw [Nat.add_sub_cancel]
    exact this
  · -- Each superstep changes X at most once.
    have hsw : ∀ r, ∃ a, SwitchReaction chart X (π (2 * r)).config (π (2 * r + 1)).input (f r)
        (π (2 * (r + 1))).config a := by
      intro r
      obtain ⟨-, hne, hext, -⟩ := fixpointExternal_reaction hπ.2 (hst r).1
      exact (h.theorem1 (hst r).2 hext).exists_switchReaction hne hX (hf r)
    obtain ⟨a, ha⟩ := Classical.axiomOfChoice hsw
    refine stutteringEquivalent_of_reactions (c := fun r => (π (2 * r)).config)
      (I := fun r => (π (2 * r + 1)).input) (steps := f) (a := a)
      (Q := segmentStart (fun r => (f r).length + 1)) ha rfl
      (fun r => by simp only [segmentStart]; omega) (fun r => rfl)
      (fun r => (fixpointExternal_reaction hπ.2 (hst r).1).1) rfl (fun r k hk => ?_)
    rcases Nat.lt_or_eq_of_le hk with hk | rfl
    · rw [concatSegments_inner (r := r) (k := k) hlen _ (by omega)]
      rfl
    · rw [concatSegments_last (r := r) (k := (f r).length) hlen _ rfl]
      exact (statemateSuperstep_val (hf r)).1.symm

-- Theorem 2(i) for the component X.
theorem Theorem2Hypotheses.exists_statemateRun (h : Theorem2Hypotheses chart X)
    {π : Nat -> Valuation} (hπ : IsRun (fixpointExternalSTS chart) π) :
    ∃ π', IsRun (statemateExternalSTS chart) π' ∧
      StutteringEquivalent (ComponentRelation X) π π' := by
  obtain ⟨π', hπ', hse⟩ := h.toTheorem7.exists_statemateRun hπ
  exact ⟨π', hπ', hse X h.component⟩

-- StatemateSupersteps chart π' Q steps: the Statemate run π' is a
-- sequence of reactions to external input. Reaction r starts at the
-- stable valuation Q r, from a legal configuration, and takes the
-- superstep steps r.
structure StatemateSupersteps (chart : Chart) (π' : Nat -> Valuation) (Q : Nat -> Nat)
    (steps : Nat -> List (List Transition)) : Prop where
  start : Q 0 = 0
  next : ∀ r, Q (r + 1) = Q r + 1 + (steps r).length
  legal : ∀ r, LegalConfiguration chart.root (π' (Q r)).config
  input : ∀ r, (π' (Q r + 1)).input ≠ []
  external : ∀ r, ∀ e ∈ (π' (Q r + 1)).input, e ∉ internalEvents chart
  superstep : ∀ r, StatemateReaction chart (π' (Q r)).config (π' (Q r + 1)).input (steps r)
    (π' (Q (r + 1))).config
  val : ∀ r k, k ≤ (steps r).length ->
    π' (Q r + 1 + k) = superstepVal chart ⟨(π' (Q r)).config, (π' (Q r + 1)).input⟩ (steps r) k

-- StatemateReactions chart X π' Q steps a: the Statemate run π' is a
-- sequence of reactions to external input. Reaction r starts at the
-- stable valuation Q r, from a legal configuration, and takes the
-- superstep steps r, which changes X at step a r.
structure StatemateReactions (chart : Chart) (X : List String) (π' : Nat -> Valuation)
    (Q : Nat -> Nat) (steps : Nat -> List (List Transition)) (a : Nat -> Nat) : Prop where
  start : Q 0 = 0
  next : ∀ r, Q (r + 1) = Q r + 1 + (steps r).length
  legal : ∀ r, LegalConfiguration chart.root (π' (Q r)).config
  input : ∀ r, (π' (Q r + 1)).input ≠ []
  external : ∀ r, ∀ e ∈ (π' (Q r + 1)).input, e ∉ internalEvents chart
  switch : ∀ r, SwitchReaction chart X (π' (Q r)).config (π' (Q r + 1)).input (steps r)
    (π' (Q (r + 1))).config (a r)
  val : ∀ r k, k ≤ (steps r).length ->
    π' (Q r + 1 + k) = superstepVal chart ⟨(π' (Q r)).config, (π' (Q r + 1)).input⟩ (steps r) k

-- A Statemate run with external input is a sequence of reactions: by C1
-- and C2 each superstep ends, and by Theorem 1 it leads to a legal
-- configuration.
theorem Theorem7Hypotheses.exists_statemateSupersteps (h : Theorem7Hypotheses chart)
    {π' : Nat -> Valuation} (hπ' : IsRun (statemateExternalSTS chart) π') :
    ∃ Q steps, StatemateSupersteps chart π' Q steps := by
  have hreact : ∀ p, ∃ steps : List (List Transition), (π' p).input = [] ->
      (π' (p + 1)).config = (π' p).config ∧ (π' (p + 1)).input ≠ [] ∧
        (∀ e ∈ (π' (p + 1)).input, e ∉ internalEvents chart) ∧
        StatemateSuperstep chart (π' (p + 1)) steps (π' (p + 1 + steps.length)) ∧
        ∀ k ≤ steps.length, π' (p + 1 + k) = superstepVal chart (π' (p + 1)) steps k := by
    intro p
    by_cases hp : (π' p).input = []
    · obtain ⟨h1, h2, h3, steps, h4, h5⟩ := statemateExternal_reaction h.c1 h.c2 hπ'.2 hp
      exact ⟨steps, fun _ => ⟨h1, h2, h3, h4, h5⟩⟩
    · exact ⟨[], fun h => absurd h hp⟩
  obtain ⟨stepsAt, hstepsAt⟩ := Classical.axiomOfChoice hreact
  -- Reaction r starts at Q r.
  obtain ⟨Q, hQ0, hQ⟩ : ∃ Q : Nat -> Nat, Q 0 = 0 ∧
      ∀ r, Q (r + 1) = Q r + 1 + (stepsAt (Q r)).length :=
    ⟨fun r => Nat.rec (motive := fun _ => Nat) 0 (fun _ q => q + 1 + (stepsAt q).length) r,
      rfl, fun _ => rfl⟩
  have hstart : ∀ r, (π' (Q r)).input = [] ∧ LegalConfiguration chart.root (π' (Q r)).config := by
    intro r
    induction r with
    | zero =>
        have h0 : π' 0 = ⟨chart.root.initialConfiguration, []⟩ := hπ'.1
        rw [hQ0, h0]
        exact ⟨rfl, legal_initialConfiguration h.sc.unique h.sc.orDefaults h.sc.leaves⟩
    | succ r ih =>
        obtain ⟨hc, hne, hext, hss, -⟩ := hstepsAt (Q r) ih.1
        have hs : (π' (Q (r + 1))).input = [] := by
          rw [hQ r]
          exact (statemateStable_iff_of_c1 h.c1 _).mp (statemateSuperstep_stable hss)
        refine ⟨hs, ?_⟩
        rw [← hQ r, valuation_eq hc rfl, valuation_eq rfl hs] at hss
        obtain ⟨step, -, hstep, hcfg⟩ :=
          (h.theorem1 ih.2 hext).fixpointOutcome_of_statemateOutcome hne ⟨_, hss⟩
        rw [hcfg]
        exact legal_nextConfig_of_isStep h.sc ih.2 hstep
  refine ⟨Q, fun r => stepsAt (Q r), hQ0, hQ, fun r => (hstart r).2,
    fun r => (hstepsAt (Q r) (hstart r).1).2.1, fun r => (hstepsAt (Q r) (hstart r).1).2.2.1,
    fun r => ?_, fun r k hk => ?_⟩
  · obtain ⟨hc, -, -, hss, -⟩ := hstepsAt (Q r) (hstart r).1
    rwa [← hQ r, valuation_eq hc rfl, valuation_eq rfl (hstart (r + 1)).1] at hss
  · obtain ⟨hc, -, -, -, hval⟩ := hstepsAt (Q r) (hstart r).1
    exact (hval k hk).trans
      (congrArg (fun v => superstepVal chart v (stepsAt (Q r)) k) (valuation_eq hc rfl))

-- By Theorem 1 each superstep of a Statemate run changes the component X
-- at most once.
theorem StatemateSupersteps.statemateReactions {π' : Nat -> Valuation} {Q : Nat -> Nat}
    {steps : Nat -> List (List Transition)} (hr : StatemateSupersteps chart π' Q steps)
    (h : Theorem7Hypotheses chart) (hX : SequentialComponent chart.root X) :
    ∃ a, StatemateReactions chart X π' Q steps a := by
  have hsw : ∀ r, ∃ a, SwitchReaction chart X (π' (Q r)).config (π' (Q r + 1)).input (steps r)
      (π' (Q (r + 1))).config a := fun r =>
    (h.theorem1 (hr.legal r) (hr.external r)).exists_switchReaction (hr.input r) hX
      (hr.superstep r)
  obtain ⟨a, ha⟩ := Classical.axiomOfChoice hsw
  exact ⟨a, hr.start, hr.next, hr.legal, hr.input, hr.external, ha, hr.val⟩

theorem Theorem2Hypotheses.exists_statemateReactions (h : Theorem2Hypotheses chart X)
    {π' : Nat -> Valuation} (hπ' : IsRun (statemateExternalSTS chart) π') :
    ∃ Q steps a, StatemateReactions chart X π' Q steps a := by
  obtain ⟨Q, steps, hr⟩ := h.toTheorem7.exists_statemateSupersteps hπ'
  obtain ⟨a, ha⟩ := hr.statemateReactions h.toTheorem7 h.component
  exact ⟨Q, steps, a, ha⟩

-- Theorem 2(ii): a Statemate run with external input has a fixpoint run
-- that is stuttering equivalent to it on every component. The fixpoint
-- run takes for each superstep the fixpoint step Theorem 1 gives.
theorem Theorem7Hypotheses.exists_fixpointRun (h : Theorem7Hypotheses chart)
    {π' : Nat -> Valuation} (hπ' : IsRun (statemateExternalSTS chart) π') :
    ∃ π, IsRun (fixpointExternalSTS chart) π ∧ ∀ X, SequentialComponent chart.root X ->
      StutteringEquivalent (ComponentRelation X) π π' := by
  obtain ⟨Q, steps, hr⟩ := h.exists_statemateSupersteps hπ'
  refine ⟨alternate (fun r => (π' (Q r)).config) (fun r => (π' (Q r + 1)).input),
    ⟨?_, fun m => ?_⟩, fun X hX => ?_⟩
  · have h0 : π' 0 = ⟨chart.root.initialConfiguration, []⟩ := hπ'.1
    refine (alternate_even _ _ 0).trans ?_
    show (⟨(π' (Q 0)).config, []⟩ : Valuation) = _
    rw [hr.start, h0]
  · obtain ⟨r, rfl | rfl⟩ : ∃ r, m = 2 * r ∨ m = 2 * r + 1 := ⟨m / 2, by omega⟩
    · show ExternalMove chart FixpointStable (FixpointMove chart) (alternate _ _ (2 * r))
        (alternate _ _ (2 * r + 1))
      rw [alternate_even, alternate_odd]
      exact ⟨FixpointMove.event _ _ (hr.input r), fun _ => hr.external r⟩
    · obtain ⟨step, -, hstep, hcfg⟩ :=
        (h.theorem1 (hr.legal r) (hr.external r)).fixpointOutcome_of_statemateOutcome
          (hr.input r) ⟨_, hr.superstep r⟩
      show ExternalMove chart FixpointStable (FixpointMove chart) (alternate _ _ (2 * r + 1))
        (alternate _ _ (2 * (r + 1)))
      rw [alternate_odd, alternate_even]
      refine ⟨?_, fun hst => absurd hst (hr.input r)⟩
      show FixpointMove chart ⟨(π' (Q r)).config, (π' (Q r + 1)).input⟩
        ⟨(π' (Q (r + 1))).config, []⟩
      rw [hcfg]
      exact FixpointMove.step _ step (hr.input r) hstep
  · obtain ⟨a, ha⟩ := hr.statemateReactions h hX
    exact stutteringEquivalent_of_reactions (c := fun r => (π' (Q r)).config)
      (I := fun r => (π' (Q r + 1)).input) (steps := steps) (Q := Q) ha.switch hr.start hr.next
      (fun r => by rw [alternate_even]) (fun r => by rw [alternate_odd])
      (by show (π' 0).config = (π' (Q 0)).config; rw [hr.start]) hr.val

-- Theorem 2(ii) for the component X.
theorem Theorem2Hypotheses.exists_fixpointRun (h : Theorem2Hypotheses chart X)
    {π' : Nat -> Valuation} (hπ' : IsRun (statemateExternalSTS chart) π') :
    ∃ π, IsRun (fixpointExternalSTS chart) π ∧
      StutteringEquivalent (ComponentRelation X) π π' := by
  obtain ⟨π, hπ, hse⟩ := h.toTheorem7.exists_fixpointRun hπ'
  exact ⟨π, hπ, hse X h.component⟩

end Theorem2

-- Theorem 2 for external input.
theorem theorem2External : theorem2External_statement := by
  intro chart X sc c1 c2 c3 _ c5 c6 hX
  have h : Theorem2Hypotheses chart X := ⟨sc, c1, c2, c3, c5, c6, hX⟩
  exact ⟨fun π hπ => h.exists_statemateRun hπ, fun π' hπ' => h.exists_fixpointRun hπ'⟩

-- Theorem 7 for external input, from Theorem 2 and Lemma 2 (Sect. 5.5).
theorem theorem7External : theorem7External_statement := by
  intro chart X φ sc c1 c2 c3 c4 c5 c6 hX hφ
  obtain ⟨hfs, hsf⟩ := theorem2External chart X sc c1 c2 c3 c4 c5 c6 hX
  constructor
  · intro hfp π' hπ'
    obtain ⟨π, hπ, hse⟩ := hsf π' hπ'
    exact (lemma2 InState InState X φ hφ π π' hse).mp (hfp π hπ)
  · intro hsm π hπ
    obtain ⟨π', hπ', hse⟩ := hfs π hπ
    exact (lemma2 InState InState X φ hφ π π' hse).mpr (hsm π' hπ')

-- Theorem 7 per run (Sect. 5.5): the run Theorem 2 gives does not depend
-- on the component, so by Lemma 2 it satisfies the same formulas as the
-- given run on every component.
theorem theorem7Runs : theorem7Runs_statement := by
  intro chart sc c1 c2 c3 _ c5 c6
  have h : Theorem7Hypotheses chart := ⟨sc, c1, c2, c3, c5, c6⟩
  constructor
  · intro π hπ
    obtain ⟨π', hπ', hse⟩ := h.exists_statemateRun hπ
    exact ⟨π', hπ', fun X φ hX hφ => lemma2 InState InState X φ hφ π π' (hse X hX)⟩
  · intro π' hπ'
    obtain ⟨π, hπ, hse⟩ := h.exists_fixpointRun hπ'
    exact ⟨π, hπ, fun X φ hX hφ => lemma2 InState InState X φ hφ π π' (hse X hX)⟩

end SC
