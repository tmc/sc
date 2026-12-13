import SC.Theorem2
import SC.Theorem3

namespace SC

-- Theorems 4 and 8 (Eshuis 2009, Sect. 5.3, 5.5) for external input, for
-- charts without completion transitions. By Theorem 1 each Statemate
-- reaction is one fixpoint step, which seStatemate takes event by event
-- (Theorem 3). seStatemate takes only transitions of that step, so at
-- most one of them changes a sequential component X, and X changes at
-- most once in both runs. The seStatemate run does not depend on X.

-- appendPath n p q follows p for n positions and then q.
def appendPath (n : Nat) (p q : Nat -> Valuation) (k : Nat) : Valuation :=
  if k < n then p k else q (k - n)

theorem appendPath_lt {n : Nat} {p q : Nat -> Valuation} {k : Nat} (hk : k < n) :
    appendPath n p q k = p k :=
  ite_eq_left hk

theorem appendPath_add (n : Nat) (p q : Nat -> Valuation) (j : Nat) :
    appendPath n p q (n + j) = q j := by
  unfold appendPath
  rw [ite_eq_right (by omega), Nat.add_sub_cancel_left]

theorem appendPath_self (n : Nat) (p q : Nat -> Valuation) : appendPath n p q n = q 0 := by
  simpa using appendPath_add n p q 0

-- A path of n moves followed by one that starts where it ends is a path.
theorem appendPath_next {next : Valuation -> Valuation -> Prop} {n m : Nat}
    {p q : Nat -> Valuation} (hp : ∀ k < n, next (p k) (p (k + 1)))
    (hq : ∀ k < m, next (q k) (q (k + 1))) (hpq : p n = q 0) :
    ∀ k < n + m, next (appendPath n p q k) (appendPath n p q (k + 1)) := by
  intro k hk
  by_cases h : k + 1 < n
  · rw [appendPath_lt (Nat.lt_of_succ_lt h), appendPath_lt h]
    exact hp k (Nat.lt_of_succ_lt h)
  · by_cases h' : k < n
    · have hkn : k + 1 = n := by omega
      rw [appendPath_lt h', hkn, appendPath_self, ← hpq, ← hkn]
      exact hp k h'
    · obtain ⟨i, rfl⟩ : ∃ i, k = n + i := ⟨k - n, by omega⟩
      rw [appendPath_add, show n + i + 1 = n + (i + 1) by omega, appendPath_add]
      exact hq i (by omega)

-- SingleEventSegment chart X config config' n seg b: seg makes n
-- single-event moves with external events from ⟨config, []⟩ to
-- ⟨config', []⟩, and its valuations agree on X with config before b and
-- with config' from b on.
structure SingleEventSegment (chart : Chart) (X config config' : List String) (n : Nat)
    (seg : Nat -> Valuation) (b : Nat) : Prop where
  start : seg 0 = ⟨config, []⟩
  last : seg n = ⟨config', []⟩
  next : ∀ k < n, (singleEventExternalSTS chart).next (seg k) (seg (k + 1))
  pos : 2 ≤ b
  le : b ≤ n
  before : ∀ k < b, ∀ x ∈ X, x ∈ (seg k).config ↔ x ∈ config
  after : ∀ k, b ≤ k -> k ≤ n -> ∀ x ∈ X, x ∈ (seg k).config ↔ x ∈ config'

-- SingleEventPath chart config config' n seg: seg makes n > 0
-- single-event moves with external events from ⟨config, []⟩ to
-- ⟨config', []⟩. It is SingleEventSegment without the component.
structure SingleEventPath (chart : Chart) (config config' : List String) (n : Nat)
    (seg : Nat -> Valuation) : Prop where
  start : seg 0 = ⟨config, []⟩
  last : seg n = ⟨config', []⟩
  next : ∀ k < n, (singleEventExternalSTS chart).next (seg k) (seg (k + 1))
  pos : 0 < n

section

variable {chart : Chart}

theorem statemateMove_of_singleEventMove {v w : Valuation} (h : SingleEventMove chart v w) :
    StatemateMove chart v w := by
  cases h with
  | event config e hs => exact StatemateMove.event config [e] hs (List.cons_ne_nil e [])
  | step v step hv hstep => exact StatemateMove.step v step hv hstep

-- A Statemate move that brings at most one event is a single-event move.
theorem singleEventMove_of_statemateMove {v w : Valuation} (h : StatemateMove chart v w)
    (hone : StatemateStable chart v -> ∃ e, w.input = [e]) : SingleEventMove chart v w := by
  cases h with
  | event config input hs _ =>
      obtain ⟨e, he⟩ := hone hs
      obtain rfl : input = [e] := he
      exact SingleEventMove.event config e hs
  | step v step hv hstep => exact SingleEventMove.step v step hv hstep

-- A Statemate reaction to one external event is a path of single-event
-- moves.
theorem reactionVal_singleEvent (c1 : C1 chart) {config config' : List String} {e : String}
    {steps : List (List Transition)} (hext : e ∉ internalEvents chart)
    (hss : StatemateSuperstep chart ⟨config, [e]⟩ steps ⟨config', []⟩) :
    ∀ o ≤ steps.length, (singleEventExternalSTS chart).next (reactionVal chart config [e] steps o)
      (reactionVal chart config [e] steps (o + 1)) := by
  have hm := reactionVal_next c1 (List.cons_ne_nil e [])
    (fun e' he' => List.mem_singleton.mp he' ▸ hext) hss
  obtain ⟨hlast, hmoves⟩ := statemateSuperstep_val hss
  intro o ho
  have hsm : (statemateExternalSTS chart).next (reactionVal chart config [e] steps o)
      (reactionVal chart config [e] steps (o + 1)) := by
    rcases Nat.lt_or_eq_of_le ho with ho | rfl
    · exact hm.1 o ho
    · have hend : reactionVal chart config [e] steps (steps.length + 1) = ⟨config', []⟩ := hlast
      rw [hend]
      exact hm.2
  refine ⟨singleEventMove_of_statemateMove hsm.1 fun hs => ?_, hsm.2⟩
  cases o with
  | zero => exact ⟨e, rfl⟩
  | succ k => exact absurd hs (hmoves k (by omega)).1

-- As valuations of the reaction, a superstep that changes X at step a
-- agrees on X with its start before a + 1 and with its end from a + 1 on.
theorem SwitchReaction.reactionVal_before {X config input config' : List String}
    {steps : List (List Transition)} {a : Nat}
    (ha : SwitchReaction chart X config input steps config' a) :
    ∀ k < a + 1, ∀ x ∈ X, x ∈ (reactionVal chart config input steps k).config ↔ x ∈ config := by
  intro k hk x hx
  cases k with
  | zero => exact Iff.rfl
  | succ k => exact ha.before k (by omega) x hx

theorem SwitchReaction.reactionVal_after {X config input config' : List String}
    {steps : List (List Transition)} {a : Nat}
    (ha : SwitchReaction chart X config input steps config' a) :
    ∀ k, a + 1 ≤ k -> k ≤ steps.length + 1 -> ∀ x ∈ X,
      x ∈ (reactionVal chart config input steps k).config ↔ x ∈ config' := by
  intro k hk _ x hx
  obtain ⟨k, rfl⟩ : ∃ j, k = j + 1 := ⟨k - 1, by omega⟩
  exact ha.after k (by omega) x hx

end

section

variable {chart : Chart} {config input : List String} {step : List Transition}

-- The run of Theorem 3 as a path. From Y, where seStatemate has taken
-- the transitions D of step, the reactions to the external events left
-- reach the configuration step leads to. Each sequential component X
-- changes at most once on the way, and not at all if a transition of D
-- has changed it. The path does not depend on X.
theorem Theorem1Hypotheses.runPath (h : Theorem1Hypotheses chart config input)
    (hfp : IsStep chart SemanticsVariant.fixpoint config (input ++ generatedEvents step) step)
    (c12 : C12Paper chart) :
    ∀ (n : Nat) {done : List String} {D : List Transition} {Y : List String},
      ((externalEvents chart step).filter fun e => decide (e ∉ done)).length ≤ n ->
      RunState chart config step done D Y ->
      (∀ g ∈ done, ∀ e ∈ externalEvents chart step, e ∉ done ->
        ¬ Prec chart (fun _ => True) e g) ->
      ((externalEvents chart step).filter fun e => decide (e ∉ done)) ≠ [] ->
      LegalConfiguration chart.root Y ->
      ∃ len seg, SingleEventPath chart Y (nextConfig chart.root config step) len seg ∧
        ∀ X, SequentialComponent chart.root X -> ∃ b,
          SingleEventSegment chart X Y (nextConfig chart.root config step) len seg b ∧
          ((∃ t ∈ D, ∃ x ∈ X, InScope chart.root t x) -> ∀ k ≤ len, ∀ x ∈ X,
            x ∈ (seg k).config ↔ x ∈ nextConfig chart.root config step)
  | 0, _, _, _, hn, _, _, hne, _ => absurd (List.eq_nil_of_length_eq_zero (Nat.le_zero.mp hn)) hne
  | n + 1, done, D, Y, hn, rs, horder, hne, legal => by
      obtain ⟨e, heR, hmin⟩ := exists_min_of_ne_nil (precRank chart) hne
      have heE : e ∈ externalEvents chart step := (List.mem_filter.mp heR).1
      have hnew : e ∉ done := by simpa using (List.mem_filter.mp heR).2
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
      obtain ⟨L, steps, Y', hreact, hY', rs'⟩ :=
        h.superstep hfp c12 rs (mem_externalEvents.mp heE) hnew hbefore
          (fun g hg => horder g hg e heE hnew)
      -- By Theorem 1 from Y, the reaction to e changes each X at most
      -- once.
      have hext : e ∉ internalEvents chart := by
        obtain ⟨t, -, ⟨e', he', hnot⟩, hev⟩ := mem_externalEvents.mp heE
        rw [Option.mem_def, hev] at he'
        exact Option.some.inj he' ▸ hnot
      have h1 : Theorem1Hypotheses chart Y [e] :=
        ⟨h.sc, h.c1, h.c2, h.c3, h.c5, h.c6, legal,
          fun e' he' => List.mem_singleton.mp he' ▸ hext⟩
      obtain ⟨step', -, hstep', hcfg'⟩ :=
        h1.fixpointOutcome_of_statemateOutcome (List.cons_ne_nil e []) ⟨steps, hreact⟩
      have legal' : LegalConfiguration chart.root Y' := by
        rw [hcfg']
        exact legal_nextConfig_of_isStep h.sc legal hstep'
      have hmoves : ∀ k < steps.length + 1, (singleEventExternalSTS chart).next
          (reactionVal chart Y [e] steps k) (reactionVal chart Y [e] steps (k + 1)) :=
        fun k hk => reactionVal_singleEvent h.c1 hext hreact k (Nat.lt_succ_iff.mp hk)
      have hlast : reactionVal chart Y [e] steps (steps.length + 1) = ⟨Y', []⟩ :=
        (statemateSuperstep_val hreact).1
      -- Y and Y' agree on X with the end once a transition taken has a
      -- state of X in scope, and with config before.
      have hYend : ∀ X, SequentialComponent chart.root X ->
          (∃ t ∈ D, ∃ x ∈ X, InScope chart.root t x) -> ∀ x ∈ X,
          x ∈ Y ↔ x ∈ nextConfig chart.root config step := fun X hX ht x hx =>
        (rs.rep x).trans (mem_nextConfig_of_touched h.sc.unique hX hfp.2.1 rs.sub ht config hx)
      have hY'end : ∀ X, SequentialComponent chart.root X ->
          (∃ t ∈ D ++ L, ∃ x ∈ X, InScope chart.root t x) -> ∀ x ∈ X,
          x ∈ Y' ↔ x ∈ nextConfig chart.root config step := fun X hX ht x hx =>
        (rs'.rep x).trans (mem_nextConfig_of_touched h.sc.unique hX hfp.2.1 rs'.sub ht config hx)
      by_cases hrest : ((externalEvents chart step).filter fun e' => decide (e' ∉ e :: done)) = []
      · -- No external event is left, so D ++ L is all of step and Y' is
        -- the end.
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
        have hmem : ∀ s, s ∈ Y' ↔ s ∈ nextConfig chart.root config step := by
          intro s
          rw [rs'.rep s, nextConfig_congr (fun _ => Iff.rfl) fun t => ⟨rs'.sub t, hcov t⟩]
        have hend : Y' = nextConfig chart.root config step := by
          obtain ⟨Y0, S0, rfl⟩ := hY'
          exact nextConfig_eq_of_mem_iff hmem
        subst hend
        refine ⟨steps.length + 1, reactionVal chart Y [e] steps,
          ⟨rfl, hlast, hmoves, Nat.succ_pos _⟩, fun X hX => ?_⟩
        obtain ⟨a, ha⟩ := h1.exists_switchReaction (List.cons_ne_nil e []) hX hreact
        have hrb := ha.reactionVal_before
        have hra := ha.reactionVal_after
        refine ⟨a + 1, ⟨rfl, hlast, hmoves, by have := ha.pos; omega, by have := ha.le; omega,
          hrb, hra⟩, fun ht k hk x hx => ?_⟩
        by_cases hka : k < a + 1
        · exact (hrb k hka x hx).trans (hYend X hX ht x hx)
        · exact hra k (by omega) hk x hx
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
        obtain ⟨len, seg, hp, hall⟩ :=
          Theorem1Hypotheses.runPath h hfp c12 n (by omega) rs' horder' hrest legal'
        -- The path: the reaction to e, then seg.
        have hnext := appendPath_next hmoves hp.next (hlast.trans hp.start.symm)
        have hlast' : appendPath (steps.length + 1) (reactionVal chart Y [e] steps) seg
            (steps.length + 1 + len) = ⟨nextConfig chart.root config step, []⟩ := by
          rw [appendPath_add]
          exact hp.last
        have hstart : appendPath (steps.length + 1) (reactionVal chart Y [e] steps) seg 0 =
            ⟨Y, []⟩ := appendPath_lt (Nat.succ_pos _)
        have hpos : ∀ k, k < steps.length + 1 ∨ ∃ j, k = steps.length + 1 + j := fun k =>
          (Nat.lt_or_ge k (steps.length + 1)).imp_right fun hk => ⟨k - (steps.length + 1), by omega⟩
        refine ⟨_, _, ⟨hstart, hlast', hnext, by omega⟩, fun X hX => ?_⟩
        obtain ⟨b, hs, hallX⟩ := hall X hX
        obtain ⟨a, ha⟩ := h1.exists_switchReaction (List.cons_ne_nil e []) hX hreact
        have hrb := ha.reactionVal_before
        have hra := ha.reactionVal_after
        have hlen := hs.le
        have hb := hs.pos
        by_cases hT : ∃ t ∈ D ++ L, ∃ x ∈ X, InScope chart.root t x
        · -- X agrees with the end from step a of the reaction on.
          have hlater : ∀ k, a + 1 ≤ k -> k ≤ steps.length + 1 + len -> ∀ x ∈ X,
              x ∈ (appendPath (steps.length + 1) (reactionVal chart Y [e] steps) seg k).config ↔
                x ∈ nextConfig chart.root config step := by
            intro k hk1 hk2 x hx
            rcases hpos k with hk | ⟨j, rfl⟩
            · rw [appendPath_lt hk]
              exact (hra k hk1 (by omega) x hx).trans (hY'end X hX hT x hx)
            · rw [appendPath_add]
              exact hallX hT j (by omega) x hx
          by_cases hT0 : ∃ t ∈ D, ∃ x ∈ X, InScope chart.root t x
          · -- X agreed with the end already at Y.
            have hevery : ∀ k ≤ steps.length + 1 + len, ∀ x ∈ X,
                x ∈ (appendPath (steps.length + 1) (reactionVal chart Y [e] steps) seg k).config ↔
                  x ∈ nextConfig chart.root config step := by
              intro k hk x hx
              by_cases hka : k < a + 1
              · rw [appendPath_lt (show k < steps.length + 1 by have := ha.le; omega)]
                exact (hrb k hka x hx).trans (hYend X hX hT0 x hx)
              · exact hlater k (by omega) hk x hx
            exact ⟨2, ⟨hstart, hlast', hnext, Nat.le_refl 2, by omega,
              fun k hk x hx => (hevery k (by omega) x hx).trans (hYend X hX hT0 x hx).symm,
              fun k _ hk => hevery k hk⟩, fun _ => hevery⟩
          · exact ⟨a + 1, ⟨hstart, hlast', hnext, by have := ha.pos; omega,
              by have := ha.le; omega,
              fun k hk x hx => by
                rw [appendPath_lt (show k < steps.length + 1 by have := ha.le; omega)]
                exact hrb k hk x hx,
              hlater⟩, fun ht => absurd ht hT0⟩
        · -- X does not change in the reaction to e.
          have hT0 : ¬ ∃ t ∈ D, ∃ x ∈ X, InScope chart.root t x :=
            fun ⟨t, ht, rest⟩ => hT ⟨t, List.mem_append_left _ ht, rest⟩
          have hYY : ∀ x ∈ X, x ∈ Y' ↔ x ∈ Y := fun x hx =>
            ((rs'.rep x).trans (mem_nextConfig_of_none
              (fun u hu y hy huy => hT ⟨u, hu, y, hy, huy⟩) config hx)).trans
            ((rs.rep x).trans (mem_nextConfig_of_none
              (fun u hu y hy huy => hT0 ⟨u, hu, y, hy, huy⟩) config hx)).symm
          refine ⟨steps.length + 1 + b, ⟨hstart, hlast', hnext, by omega, by omega,
            fun k hk x hx => ?_, fun k hk1 hk2 x hx => ?_⟩, fun ht => absurd ht hT0⟩
          · rcases hpos k with hk' | ⟨j, rfl⟩
            · rw [appendPath_lt hk']
              by_cases hka : k < a + 1
              · exact hrb k hka x hx
              · exact (hra k (by omega) (by omega) x hx).trans (hYY x hx)
            · rw [appendPath_add]
              exact (hs.before j (by omega) x hx).trans (hYY x hx)
          · obtain ⟨j, rfl⟩ : ∃ j, k = steps.length + 1 + j := ⟨k - (steps.length + 1), by omega⟩
            rw [appendPath_add]
            exact hs.after j (by omega) (by omega) x hx

-- One Statemate reaction as seStatemate reactions: those of Theorem 3,
-- which take the fixpoint step event by event and change each sequential
-- component at most once. Without external transitions the step is
-- empty, and one event of the input reacts with the empty step.
theorem Theorem1Hypotheses.exists_singleEventPath (h : Theorem1Hypotheses chart config input)
    (hinput : input ≠ [])
    (hfp : IsStep chart SemanticsVariant.fixpoint config (input ++ generatedEvents step) step)
    (c12 : C12Paper chart) :
    ∃ len seg, SingleEventPath chart config (nextConfig chart.root config step) len seg ∧
      ∀ X, SequentialComponent chart.root X -> ∃ b,
        SingleEventSegment chart X config (nextConfig chart.root config step) len seg b := by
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
    have hss : StatemateSuperstep chart ⟨config, [e]⟩ [[]]
        ⟨nextConfig chart.root config [], []⟩ := by
      refine StatemateSuperstep.step _ [] [] _ (fun hs => List.cons_ne_nil _ _ hs.1)
        ⟨fun _ ht => absurd ht List.not_mem_nil, fun _ ht => absurd ht List.not_mem_nil,
          fun t ht hen hnot => hfp.2.2.1 t ht ⟨ht, hen.2.1, fun e' he' => ?_⟩ hnot,
          fun _ ht => absurd ht List.not_mem_nil⟩
        (StatemateSuperstep.stable _ ((statemateStable_iff_of_c1 h.c1 _).mpr rfl))
      rw [List.mem_singleton.mp (hen.2.2 e' he')]
      exact List.mem_append_left _ he
    have hlast := (statemateSuperstep_val hss).1
    have hnext : ∀ k < 1 + 1, (singleEventExternalSTS chart).next
        (reactionVal chart config [e] [[]] k) (reactionVal chart config [e] [[]] (k + 1)) :=
      fun k hk => reactionVal_singleEvent h.c1 (h.external e he) hss k (by
        rw [List.length_singleton]; omega)
    refine ⟨1 + 1, reactionVal chart config [e] [[]], ⟨rfl, hlast, hnext, by omega⟩,
      fun X _ => ⟨2, ⟨rfl, hlast, hnext, Nat.le_refl 2, Nat.le_refl 2, ?_, ?_⟩⟩⟩
    · intro k hk x _
      match k, hk with
      | 0, _ => exact Iff.rfl
      | 1, _ => exact Iff.rfl
    · intro k hk1 hk2 x _
      obtain rfl : k = 2 := by omega
      exact Iff.rfl
  · obtain ⟨len, seg, hp, hall⟩ := h.runPath hfp c12 _ (D := []) (Y := config)
      (Nat.le_refl _)
      ⟨fun _ hw => absurd hw List.not_mem_nil, fun _ hw => absurd hw List.not_mem_nil,
        fun _ _ _ ⟨_, hg, _⟩ => absurd hg List.not_mem_nil, fun _ hu => absurd hu List.not_mem_nil,
        fun s => by simp [mem_nextConfig]⟩
      (fun _ hg => absurd hg List.not_mem_nil) hne h.legal
    exact ⟨len, seg, hp, fun X hX => (hall X hX).imp fun _ hb => hb.1⟩

end

-- Theorem 4 (Sect. 5.3) per run, for external input and charts without
-- completion transitions: theorem4Runs_statement with C1. Each Statemate
-- reaction becomes the seStatemate reactions of Theorem 3, and both
-- change each sequential component at most once, from the same states to
-- the same states. The seStatemate run does not depend on the component.
theorem theorem4Runs_of_c1 :
    ∀ (chart : Chart), IsStatechart chart -> C1 chart -> ConstraintsC2C12 chart ->
      C6Strict chart ->
      ∀ π, IsRun (statemateExternalSTS chart) π -> ∃ π', IsRun (singleEventExternalSTS chart) π' ∧
        ∀ X, SequentialComponent chart.root X ->
          StutteringEquivalent (ComponentRelation X) π π' := by
  intro chart sc c1 hc c6 π hπ
  obtain ⟨c2, c3, -, c5, -, -, -, -, -, -, c12⟩ := hc
  have h : Theorem7Hypotheses chart := ⟨sc, c1, c2, c3, c5, c6⟩
  obtain ⟨Q, steps, hr⟩ := h.exists_statemateSupersteps hπ
  have hseg : ∀ r, ∃ p : Nat × (Nat -> Valuation),
      SingleEventPath chart (π (Q r)).config (π (Q (r + 1))).config p.1 p.2 ∧
      ∀ X, SequentialComponent chart.root X -> ∃ b,
        SingleEventSegment chart X (π (Q r)).config (π (Q (r + 1))).config p.1 p.2 b := by
    intro r
    have h1 := h.theorem1 (hr.legal r) (hr.external r)
    obtain ⟨step, -, hstep, hcfg⟩ :=
      h1.fixpointOutcome_of_statemateOutcome (hr.input r) ⟨_, hr.superstep r⟩
    obtain ⟨len, seg, hp, hall⟩ := h1.exists_singleEventPath (hr.input r) hstep c12
    rw [← hcfg] at hp hall
    exact ⟨(len, seg), hp, hall⟩
  obtain ⟨f, hf⟩ := Classical.axiomOfChoice hseg
  have hlen : ∀ r, 0 < (f r).1 := fun r => (hf r).1.pos
  have h0 : π 0 = ⟨chart.root.initialConfiguration, []⟩ := hπ.1
  have hπ'0 : concatSegments (fun r => (f r).1) (fun r => (f r).2) 0 = (f 0).2 0 :=
    concatSegments_start hlen _ (hlen 0)
  refine ⟨concatSegments (fun r => (f r).1) (fun r => (f r).2),
    ⟨?_, fun m => concatSegments_next hlen (fun r o ho => (hf r).1.next o (by omega))
      (fun r => ?_) m⟩, fun X hX => ?_⟩
  · show concatSegments _ _ 0 = _
    rw [hπ'0, (hf 0).1.start, hr.start, h0]
  · have hlast := (hf r).1.next ((f r).1 - 1) (by have := hlen r; omega)
    rw [Nat.sub_add_cancel (hlen r), (hf r).1.last, ← (hf (r + 1)).1.start] at hlast
    exact hlast
  obtain ⟨a, ha⟩ := hr.statemateReactions h hX
  obtain ⟨b, hb⟩ := Classical.axiomOfChoice fun r => (hf r).2 X hX
  refine stutteringEquivalent_of_switches Q (fun r => Q r + 1 + a r)
    (segmentStart fun r => (f r).1) (fun r => segmentStart (fun r => (f r).1) r + b r)
    ha.start rfl (fun r => ?_) (fun r => ?_) ?_ ?_ ?_
  · have := (ha.switch r).pos
    have := (ha.switch r).le
    rw [ha.next r]
    omega
  · have := (hb r).pos
    have := (hb r).le
    simp only [segmentStart]
    omega
  · intro x _
    show x ∈ (π 0).config ↔
      x ∈ (concatSegments (fun r => (f r).1) (fun r => (f r).2) 0).config
    rw [hπ'0, (hf 0).1.start, ha.start]
  · intro r l m (hl1 : Q r < l) (hl2 : l < Q r + 1 + a r)
      (hm1 : segmentStart (fun r => (f r).1) r < m)
      (hm2 : m < segmentStart (fun r => (f r).1) r + b r) x hx
    obtain ⟨k, rfl⟩ : ∃ k, l = Q r + 1 + k := ⟨l - (Q r + 1), by omega⟩
    obtain ⟨j, rfl⟩ : ∃ j, m = segmentStart (fun r => (f r).1) r + j :=
      ⟨m - segmentStart (fun r => (f r).1) r, by omega⟩
    have := (ha.switch r).le
    have := (hb r).le
    show x ∈ (π (Q r + 1 + k)).config ↔ x ∈ (concatSegments (fun r => (f r).1)
      (fun r => (f r).2) (segmentStart (fun r => (f r).1) r + j)).config
    rw [ha.val r k (by omega), concatSegments_start hlen _ (show j < (f r).1 by omega)]
    exact ((ha.switch r).before k (by omega) x hx).trans ((hb r).before j (by omega) x hx).symm
  · intro r l m (hl1 : Q r + 1 + a r ≤ l) (hl2 : l ≤ Q (r + 1))
      (hm1 : segmentStart (fun r => (f r).1) r + b r ≤ m)
      (hm2 : m ≤ segmentStart (fun r => (f r).1) (r + 1)) x hx
    obtain ⟨k, rfl⟩ : ∃ k, l = Q r + 1 + k := ⟨l - (Q r + 1), by omega⟩
    obtain ⟨j, rfl⟩ : ∃ j, m = segmentStart (fun r => (f r).1) r + j :=
      ⟨m - segmentStart (fun r => (f r).1) r, by omega⟩
    rw [ha.next r] at hl2
    simp only [segmentStart] at hm2
    show x ∈ (π (Q r + 1 + k)).config ↔ x ∈ (concatSegments (fun r => (f r).1)
      (fun r => (f r).2) (segmentStart (fun r => (f r).1) r + j)).config
    rw [ha.val r k (by omega)]
    refine ((ha.switch r).after k (by omega) x hx).trans ?_
    rcases Nat.lt_or_ge j (f r).1 with hj | hj
    · rw [concatSegments_start hlen _ hj]
      exact ((hb r).after j (by omega) (by omega) x hx).symm
    · rw [show segmentStart (fun r => (f r).1) r + j =
          segmentStart (fun r => (f r).1) (r + 1) + 0 by simp only [segmentStart]; omega,
        concatSegments_start hlen _ (hlen (r + 1)), (hf (r + 1)).1.start]

-- Theorem 4 (Sect. 5.3) for external input from Theorem 4 per run.
theorem theorem4External_of_runs (h : theorem4Runs_statement) : theorem4External_statement := by
  intro chart X sc hc c6 hX π hπ
  obtain ⟨π', hπ', hse⟩ := h chart sc hc c6 π hπ
  exact ⟨π', hπ', hse X hX⟩

-- Theorem 4 (Sect. 5.3) for external input, for charts without
-- completion transitions: theorem4External_statement with C1, from
-- theorem4Runs_of_c1.
theorem theorem4External_of_c1 :
    ∀ (chart : Chart) (X : List String), IsStatechart chart -> C1 chart ->
      ConstraintsC2C12 chart -> C6Strict chart -> SequentialComponent chart.root X ->
      ∀ π, IsRun (statemateExternalSTS chart) π -> ∃ π', IsRun (singleEventExternalSTS chart) π' ∧
        StutteringEquivalent (ComponentRelation X) π π' := by
  intro chart X sc c1 hc c6 hX π hπ
  obtain ⟨π', hπ', hse⟩ := theorem4Runs_of_c1 chart sc c1 hc c6 π hπ
  exact ⟨π', hπ', hse X hX⟩

-- The half of Theorem 8 (Sect. 5.5) that rests on Theorem 4, for external
-- input and charts without completion transitions: Statemate and
-- seStatemate satisfy the same PLTL-X formulas over a sequential
-- component. A seStatemate run is a Statemate run, and Theorem 4 and
-- Lemma 2 give the converse. Theorem8.theorem8Fair_of_c1 adds the other
-- half, seStatemate against fair UML runs (Theorems 5 and 6).
theorem theorem8SingleEvent_of_c1 :
    ∀ (chart : Chart) (X : List String) (φ : Formula), IsStatechart chart -> C1 chart ->
      ConstraintsC2C12 chart -> C6Strict chart -> SequentialComponent chart.root X ->
      (∀ s ∈ φ.atoms, s ∈ X) ->
      (Models (statemateExternalSTS chart) InState φ ↔
        Models (singleEventExternalSTS chart) InState φ) := by
  intro chart X φ sc c1 hc c6 hX hφ
  constructor
  · intro hsm π hπ
    exact hsm π ⟨hπ.1, fun n => ⟨statemateMove_of_singleEventMove (hπ.2 n).1, (hπ.2 n).2⟩⟩
  · intro hse π hπ
    obtain ⟨π', hπ', hse'⟩ := theorem4External_of_c1 chart X sc c1 hc c6 hX π hπ
    exact (lemma2 InState InState X φ hφ π π' hse').mpr (hse π' hπ')

end SC
