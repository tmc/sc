import SC.Explore
import SC.Progress
import SC.Theorem3
import SC.Theorem5

/-!
# From finite search to runs

The external-input systems allow arbitrary external names. It suffices
to search the external triggers of the chart. In one direction, every
finite execution extends to a run. In the other, dropping irrelevant
inputs can only shorten the path to an observed configuration.
-/

namespace SC.Explore.Model

variable {m : Model} {v w : Valuation} {n : Nat}

private theorem initial_iff : (m.mode.system m.chart).init v ↔ v = m.initial := by
  cases m.mode <;> exact Iff.rfl

-- Even a chart with no external triggers admits arrivals in the original
-- STS. Take a name longer than every internal event name.
private theorem external_name (chart : Chart) : ∃ e, e ∉ internalEvents chart := by
  let names := 0 :: (internalEvents chart).map String.length
  let n := names.max (by simp [names])
  let e := String.ofList (List.replicate (n + 1) 'x')
  refine ⟨e, fun h => ?_⟩
  have le : e.length ≤ n :=
    List.le_max_of_mem (List.mem_cons_of_mem 0 (List.mem_map_of_mem h))
  simp only [e, String.length_ofList, List.length_replicate] at le
  omega

private theorem continuation (sc : IsStatechart m.chart)
    (legal : LegalConfiguration m.chart.root v.config) :
    ∃ π, π 0 = v ∧ IsPath (m.mode.system m.chart) π := by
  let X := {w : Valuation // LegalConfiguration m.chart.root w.config}
  have progress (x : X) : ∃ y : X, (m.mode.system m.chart).next x.val y.val := by
    by_cases hs : StatemateStable m.chart x.val
    · obtain ⟨e, he⟩ := external_name m.chart
      let full := { m with alphabet := [e] }
      have h : full.Allowed x.val (.arrive [e]) :=
        ⟨hs, List.cons_ne_nil _ _, fun _ => rfl, fun _ hin =>
          ⟨hin, List.mem_singleton.mp hin ▸ he⟩⟩
      exact ⟨⟨⟨x.val.config, [e]⟩, x.property⟩, (move_iff.mpr ⟨_, h, rfl⟩).1⟩
    · obtain ⟨step, h⟩ := exists_statemate_step sc x.property x.val.input
      have ha : m.Allowed x.val (.fire step) := ⟨hs, h⟩
      exact ⟨⟨_, legal_nextConfig_of_isStep sc x.property h⟩, (move_iff.mpr ⟨_, ha, rfl⟩).1⟩
  let walk : Nat → X := Nat.rec ⟨v, legal⟩ (fun _ x => Classical.choose (progress x))
  exact ⟨fun k => (walk k).val, rfl, fun k => Classical.choose_spec (progress (walk k))⟩

private theorem prepend (h : m.Reaches n v) {π : Nat → Valuation}
    (start : π 0 = v) (path : IsPath (m.mode.system m.chart) π) :
    ∃ ρ, IsRun (m.mode.system m.chart) ρ ∧ ∀ k, ρ (n + k) = π k := by
  induction h generalizing π with
  | start => exact ⟨π, ⟨initial_iff.mpr start, path⟩, fun k => by rw [Nat.zero_add]⟩
  | @next n u v _ move ih =>
    let tail : Nat → Valuation
      | 0 => u
      | k + 1 => π k
    have next : IsPath (m.mode.system m.chart) tail := by
      intro k
      cases k with
      | zero =>
        change (m.mode.system m.chart).next u (π 0)
        rw [start]
        exact move.1
      | succ k => exact path k
    obtain ⟨ρ, run, eq⟩ := ih rfl next
    exact ⟨ρ, run, fun k => by rw [Nat.succ_add]; exact eq (k + 1)⟩

/-- A finite witness occurs at the same index on an infinite run of
the original external-input system. -/
theorem Reaches.run (h : m.Reaches n v) (sc : IsStatechart m.chart) :
    ∃ π, IsRun (m.mode.system m.chart) π ∧ π n = v := by
  obtain ⟨π, start, path⟩ := continuation (m := m) (v := v) sc (h.legal sc).1
  obtain ⟨ρ, run, eq⟩ := prepend h start path
  exact ⟨ρ, run, (eq 0).trans start⟩

-- w keeps the configuration and enough of the input of v to take
-- every step available at v.
private def Represents (chart : Chart) (v w : Valuation) : Prop :=
  v.config = w.config ∧ w.input ⊆ v.input ∧
    ∀ t ∈ chart.transitions, ∀ e ∈ t.event, e ∈ v.input → e ∈ w.input

private theorem Represents.refl {chart : Chart} (v : Valuation) : Represents chart v v :=
  ⟨rfl, List.Subset.refl _, fun _ _ _ _ => id⟩

private theorem project (sc : IsStatechart m.chart) (cover : m.CoversInputs) {u : Valuation}
    (h : (m.mode.system m.chart).next v u)
    (reach : m.Reaches n w) (rep : Represents m.chart v w) :
    ∃ k ≤ n + 1, ∃ x, m.Reaches k x ∧ Represents m.chart u x := by
  -- Use the actual input of this move as its temporary alphabet.
  have full : ({ m with alphabet := u.input } : Model).Move v u := ⟨h, fun _ _ => id⟩
  obtain ⟨a, ha, target⟩ := move_iff.mp full
  rw [← target]
  obtain ⟨c, input⟩ := v
  obtain ⟨c', kept⟩ := w
  obtain ⟨eq, sub, keep⟩ := rep
  change c = c' at eq
  subst c'
  cases a with
  | arrive xs =>
    obtain ⟨hs, _, one, ext⟩ := ha
    have idle : StatemateStable m.chart ⟨c, kept⟩ :=
      ⟨List.eq_nil_iff_forall_not_mem.mpr fun _ h => List.not_mem_nil (hs.1 ▸ sub h), hs.2⟩
    let ys := xs.filter m.alphabet.contains
    have same : Represents m.chart ⟨c, xs⟩ ⟨c, ys⟩ := by
      refine ⟨rfl, List.filter_sublist.subset, ?_⟩
      exact fun t ht e he hx => List.mem_filter.mpr ⟨hx,
        List.contains_iff_mem.mpr (cover t ht e he (ext e hx).2)⟩
    by_cases empty : ys = []
    · have eq : kept = ys := idle.1.trans empty.symm
      exact ⟨n, by omega, _, reach, eq.symm ▸ same⟩
    have allowed : m.Allowed ⟨c, kept⟩ (.arrive ys) := by
      refine ⟨idle, empty, ?_, ?_⟩
      · intro mode
        have size := one mode
        have le : ys.length ≤ xs.length := List.length_filter_le _ _
        have pos := List.length_pos_iff.mpr empty
        omega
      · intro e he
        obtain ⟨hx, hy⟩ := List.mem_filter.mp he
        exact ⟨List.contains_iff_mem.mp hy, (ext e hx).2⟩
    exact ⟨_, Nat.le_refl _, _, reach.next (move_iff.mpr ⟨_, allowed, rfl⟩), same⟩
  | fire step =>
    have hs : IsStep m.chart .statemate c kept step :=
      isStep_of_input_subset (fun _ h => sub h) (fun t ht e he =>
        keep t (ha.2.1 t ht).1 e he ((ha.2.1 t ht).2.2 e he)) ha.2
    by_cases idle : StatemateStable m.chart ⟨c, kept⟩
    · -- With all input erased the empty step may disappear too.
      have empty : step = [] := by
        apply List.eq_nil_iff_forall_not_mem.mpr
        intro t ht
        have en := hs.1 t ht
        exact idle.2 t en.1 ((show kept = [] from idle.1) ▸ en)
      have normal := (reach.legal sc).2
      have eq : statemateNext m.chart ⟨c, input⟩ step = ⟨c, kept⟩ := by
        change normalizeLabels c = c at normal
        rw [empty, show kept = [] from idle.1]
        exact congrArg (fun d => Valuation.mk d []) (nextConfig_nil normal)
      exact ⟨n, by omega, _, reach, eq ▸ Represents.refl _⟩
    · have allowed : m.Allowed ⟨c, kept⟩ (.fire step) := ⟨idle, hs⟩
      exact ⟨_, Nat.le_refl _, _, reach.next (move_iff.mpr ⟨_, allowed, rfl⟩), Represents.refl _⟩

/-- Every configuration on an external-input run occurs in the restricted
system at the same or an earlier depth. -/
theorem of_run (sc : IsStatechart m.chart) (cover : m.CoversInputs)
    {π : Nat → Valuation} (run : IsRun (m.mode.system m.chart) π) (n : Nat) :
    ∃ k ≤ n, ∃ v, m.Reaches k v ∧ (π n).config = v.config := by
  suffices ∃ k ≤ n, ∃ v, m.Reaches k v ∧ Represents m.chart (π n) v by
    obtain ⟨k, hk, v, hv, rep⟩ := this
    exact ⟨k, hk, v, hv, rep.1⟩
  induction n with
  | zero =>
    rw [initial_iff.mp run.1]
    exact ⟨0, Nat.le_refl _, _, .start, Represents.refl _⟩
  | succ n ih =>
    obtain ⟨k, le, v, hv, rep⟩ := ih
    obtain ⟨j, hj, w, hw, rep'⟩ := project sc cover (run.2 n) hv rep
    exact ⟨j, by omega, w, hw, rep'⟩

/-- The *first* hit in the search is also a first hit among full runs.
This includes positions inside a reaction. -/
theorem search_run_iff (sc : IsStatechart m.chart) (cover : m.CoversInputs)
    {goal : List String → Bool} {limit : Nat} :
    (∃ trace, m.search goal limit = .reachable trace) ↔
      ∃ π, IsRun (m.mode.system m.chart) π ∧ ∃ n ≤ limit, goal (π n).config = true := by
  rw [search_iff]
  constructor
  · rintro ⟨n, le, v, hv, hit⟩
    obtain ⟨π, run, eq⟩ := hv.run sc
    exact ⟨π, run, n, le, eq.symm ▸ hit⟩
  · rintro ⟨π, run, n, le, hit⟩
    obtain ⟨k, hk, v, hv, eq⟩ := of_run sc cover run n
    exact ⟨k, Nat.le_trans hk le, v, hv, eq ▸ hit⟩

theorem activates_iff_run (sc : IsStatechart m.chart) (cover : m.CoversInputs) {s : String} :
    m.Activates s ↔ ∃ π, IsRun (m.mode.system m.chart) π ∧ ∃ n, InState (π n) s := by
  constructor
  · rintro ⟨n, v, hv, hit⟩
    obtain ⟨π, run, eq⟩ := hv.run sc
    exact ⟨π, run, n, by rw [eq]; exact hit⟩
  · rintro ⟨π, run, n, hit⟩
    obtain ⟨k, _, v, hv, eq⟩ := of_run sc cover run n
    exact ⟨k, v, hv, by rw [← eq]; exact hit⟩

end SC.Explore.Model

namespace SC
open Explore

/-- Under the hypotheses of Theorems 5 and 6 and internal priority (C17),
a single-event search decides whether a state occurs on any fair external
UML run. The queue itself need never be bounded. -/
theorem explore_fair_iff {chart : Chart} {alphabet : List String} {s : String}
    {limit : Nat} {b : Bool} (h : Theorem5Hypotheses chart)
    (cover : (Model.mk chart .singleEvent alphabet).CoversInputs)
    (label : s ∈ chart.root.allLabels)
    (answer : (explore chart .singleEvent alphabet s limit).verdict = some b) :
    (∃ π, IsRun (umlExternalSTS chart true) π ∧ UMLFair chart true π ∧
      ∃ n, UMLInState (π n) s) ↔ b = true := by
  rw [← explore_iff answer, Model.activates_iff_run h.sc cover]
  constructor
  · rintro ⟨π', run', fair, n, hit⟩
    obtain ⟨π, run, i, k, hi, hk, rel⟩ :=
      theorem6External chart true h.sc h.c8 h.c10 h.c13 h.c14 h.c15 h.c16 rfl π' run' fair
    obtain ⟨j, hj⟩ := exists_inBlock hk n
    exact ⟨π, run, i j, (rel j (i j) n ⟨Nat.le_refl _, hi.2 j⟩ hj s label).mpr hit⟩
  · rintro ⟨π, run, n, hit⟩
    obtain ⟨π', run', fair, i, k, hi, hk, rel⟩ :=
      theorem5External chart true h.sc h.c8 h.c10 h.c13 h.c14 h.c15 h.c16 π run
    obtain ⟨j, hj⟩ := exists_inBlock hi n
    exact ⟨π', run', fair, k j, (rel j n (k j) hj ⟨Nat.le_refl _, hk.2 j⟩ s label).mp hit⟩

end SC
