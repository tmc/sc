import SC.Reactions
import SC.Reach

namespace SC

inductive ReconciledConstraintID where
  | c1 | c2 | c3 | c4 | c5 | c6 | c7 | c8 | c9
  | c10 | c11 | c12 | c13 | c14 | c15 | c16 | c17
  deriving DecidableEq, Repr

structure ConstraintViolation where
  id : ReconciledConstraintID
  transition : String
  deriving DecidableEq, Repr

def violatesC1 (transition : Transition) : Prop :=
  transition.isCompletion

def c1Violation (transition : Transition) (_h : violatesC1 transition) :
    ConstraintViolation :=
  { id := ReconciledConstraintID.c1, transition := transition.label }

theorem completion_transition_has_c1_violation
    (transition : Transition)
    (h : transition.isCompletion) :
    (c1Violation transition h).id = ReconciledConstraintID.c1 := by
  rfl

def generatesMultipleEvents (transition : Transition) : Prop :=
  ∃ a b, a ∈ transition.generated ∧ b ∈ transition.generated ∧ a ≠ b

def c14Violation (transition : Transition) (_h : generatesMultipleEvents transition) :
    ConstraintViolation :=
  { id := ReconciledConstraintID.c14, transition := transition.label }

theorem multi_event_transition_has_c14_violation
    (transition : Transition)
    (h : generatesMultipleEvents transition) :
    (c14Violation transition h).id = ReconciledConstraintID.c14 := by
  rfl

-- Constraints C1-C17 (Eshuis 2009, Sect. 4), following
-- reconciled_constraints.go. Where Go and the paper differ, the comment
-- says so and the paper's version is given as well.

-- The internal events are those some transition generates (E_int).
def internalEvents (chart : Chart) : List String :=
  chart.transitions.flatMap Transition.generated

-- A transition is internal when its trigger is an internal event,
-- external when its trigger is any other event, and a completion
-- transition when it has no trigger (Sect. 2.2; reconciled_constraints.go
-- kind).
def IsInternal (chart : Chart) (transition : Transition) : Prop :=
  ∃ event ∈ transition.event, event ∈ internalEvents chart

def IsExternal (chart : Chart) (transition : Transition) : Prop :=
  ∃ event ∈ transition.event, event ∉ internalEvents chart

instance (chart : Chart) (transition : Transition) : Decidable (IsInternal chart transition) :=
  inferInstanceAs (Decidable (∃ _ ∈ _, _))

instance (chart : Chart) (transition : Transition) : Decidable (IsExternal chart transition) :=
  inferInstanceAs (Decidable (∃ _ ∈ _, _))

-- t ≫ t': t generates the event that triggers t'.
def Triggers (left right : Transition) : Prop :=
  ∃ event ∈ right.event, event ∈ left.generated

instance (left right : Transition) : Decidable (Triggers left right) :=
  inferInstanceAs (Decidable (∃ _ ∈ _, _))

def triggersIn (chart : Chart) (left right : Transition) : Bool :=
  decide (right ∈ chart.transitions ∧ Triggers left right)

-- t ≫+ t' (Sect. 4.1; reconciled_constraints.go indirectlyTriggers).
def TriggersPlus (chart : Chart) (left right : Transition) : Prop :=
  Relation.TransGen (fun a b => triggersIn chart a b = true) left right

instance (chart : Chart) (left right : Transition) : Decidable (TriggersPlus chart left right) :=
  decidable_of_iff _ (transGen_iff_reachable (triggersIn chart) chart.transitions
    (fun _ _ h => (of_decide_eq_true h).1) left right).symm

-- touches(t, t'): t enters a source of t' (Sect. 4.2).
def Touches (root : State) (left right : Transition) : Prop :=
  ∃ s ∈ right.sources, s ∈ entered root left

instance (root : State) (left right : Transition) : Decidable (Touches root left right) :=
  inferInstanceAs (Decidable (∃ _ ∈ _, _))

-- completionTouchedBy chart x y: y is a completion transition of the
-- chart that touches x.
def completionTouchedBy (chart : Chart) (x y : Transition) : Bool :=
  decide (y ∈ chart.transitions ∧ y.isCompletion ∧ Touches chart.root y x)

-- relevantBase chart t x: a transition t'' touches x and either is
-- external and equal to t, or is internal, consistent with t and
-- indirectly triggered by t.
def RelevantBase (chart : Chart) (t x : Transition) : Prop :=
  ∃ t'' ∈ chart.transitions, Touches chart.root t'' x ∧
    ((IsExternal chart t'' ∧ t = t'') ∨
      (IsInternal chart t'' ∧ TriggersPlus chart t t'' ∧ TransitionsConsistent chart.root t t''))

instance (chart : Chart) (t x : Transition) : Decidable (RelevantBase chart t x) :=
  inferInstanceAs (Decidable (∃ _ ∈ _, _))

-- makesRelevant(t, t') is the smallest predicate with
--   ∃ t'' ∈ T : touches(t'', t') ∧ ((external(t'') ∧ t = t'')
--     ∨ (internal(t'') ∧ t ≫+ t'' ∧ consistent(t, t''))
--     ∨ (completion(t'') ∧ makesRelevant(t, t''))) (Sect. 4.2, C12).
inductive MakesRelevant (chart : Chart) (t : Transition) : Transition -> Prop where
  | base (x : Transition) : RelevantBase chart t x -> MakesRelevant chart t x
  | completion (x y : Transition) :
      completionTouchedBy chart x y = true -> MakesRelevant chart t y -> MakesRelevant chart t x

theorem makesRelevant_iff (chart : Chart) (t x : Transition) :
    MakesRelevant chart t x ↔
      RelevantBase chart t x ∨
        ∃ y ∈ chart.transitions,
          Relation.TransGen (fun a b => completionTouchedBy chart a b = true) x y ∧
            RelevantBase chart t y := by
  constructor
  · intro h
    induction h with
    | base x hb => exact Or.inl hb
    | completion x y hxy _ ih =>
        have hy : y ∈ chart.transitions := (of_decide_eq_true hxy).1
        rcases ih with hb | ⟨z, hz, hyz, hb⟩
        · exact Or.inr ⟨y, hy, Relation.TransGen.single hxy, hb⟩
        · exact Or.inr ⟨z, hz, Relation.TransGen.trans (Relation.TransGen.single hxy) hyz, hb⟩
  · intro h
    have back : ∀ a b, Relation.TransGen (fun a b => completionTouchedBy chart a b = true) a b ->
        MakesRelevant chart t b -> MakesRelevant chart t a := by
      intro a b hab
      induction hab with
      | single hab => exact fun hb => MakesRelevant.completion _ _ hab hb
      | tail _ hbc ih => exact fun hc => ih (MakesRelevant.completion _ _ hbc hc)
    rcases h with hb | ⟨y, _, hxy, hb⟩
    · exact MakesRelevant.base x hb
    · exact back x y hxy (MakesRelevant.base y hb)

instance (chart : Chart) (t x : Transition) : Decidable (MakesRelevant chart t x) :=
  -- Every edge ends at a completion transition. Only such transitions
  -- can occur after x on a nonempty path.
  let nodes := chart.transitions.filter (fun y => decide y.isCompletion)
  decidable_of_iff
    (RelevantBase chart t x ∨ ∃ y ∈ nodes,
      reachable (completionTouchedBy chart) nodes x y = true ∧ RelevantBase chart t y) (by
    have closed : ∀ a b, completionTouchedBy chart a b = true → b ∈ nodes := by
      intro a b h
      obtain ⟨hb, hc, _⟩ := of_decide_eq_true h
      exact List.mem_filter.mpr ⟨hb, decide_eq_true hc⟩
    rw [makesRelevant_iff]
    simp only [← transGen_iff_reachable (completionTouchedBy chart) nodes closed]
    refine or_congr Iff.rfl ⟨fun ⟨y, hy, h⟩ => ⟨y, (List.mem_filter.mp hy).1, h⟩, ?_⟩
    rintro ⟨y, _, hr, hb⟩
    refine ⟨y, ?_, hr, hb⟩
    cases hr with
    | single h | tail _ h => exact closed _ _ h)

-- prec(e, e'), restricted to transitions admissible admits. Both the
-- paper (Sect. 4.2, C12) and reconciled_constraints.go range over all
-- transitions (admissible t := True).
def Prec (chart : Chart) (admissible : Transition -> Prop) [DecidablePred admissible]
    (e e' : String) : Prop :=
  e ≠ e' ∧
    ∃ t ∈ chart.transitions, admissible t ∧ t.event = some e ∧
      ∃ t' ∈ chart.transitions, admissible t' ∧ t'.event = some e' ∧
        (MakesRelevant chart t' t ∨
          (transitionsConflict chart.root t t' ∧
            ∃ t'' ∈ chart.transitions, admissible t'' ∧ t''.event = some e' ∧
              (TransitionsConsistent chart.root t'' t ∨ MakesRelevant chart t t'')))

instance (chart : Chart) (admissible : Transition -> Prop) [DecidablePred admissible]
    (e e' : String) : Decidable (Prec chart admissible e e') :=
  -- Filter by event before testing reachability. Deciding both sides of
  -- each conjunction eagerly repeats the closure for unrelated triples.
  let onEvent := fun e => chart.transitions.filter (fun t => decide (admissible t ∧ t.event = some e))
  decidable_of_iff
    (e ≠ e' ∧ ∃ t ∈ onEvent e, ∃ u ∈ onEvent e',
      MakesRelevant chart u t ∨ (transitionsConflict chart.root t u ∧
        ∃ v ∈ onEvent e', TransitionsConsistent chart.root v t ∨ MakesRelevant chart t v))
    (by simp [Prec, onEvent, and_assoc])

-- The events of admissible transitions, which contain both ends of
-- every prec pair.
def precEvents (chart : Chart) (admissible : Transition -> Prop) [DecidablePred admissible] :
    List String :=
  (chart.transitions.filter (fun t => decide (admissible t))).filterMap Transition.event

def precIn (chart : Chart) (admissible : Transition -> Prop) [DecidablePred admissible]
    (e e' : String) : Bool :=
  decide (Prec chart admissible e e')

theorem precIn_closed (chart : Chart) (admissible : Transition -> Prop) [DecidablePred admissible]
    (e e' : String) (h : precIn chart admissible e e' = true) :
    e' ∈ precEvents chart admissible := by
  obtain ⟨_, _, _, _, _, t', ht', hadm, hev, _⟩ := of_decide_eq_true h
  simp only [precEvents, List.mem_filterMap, List.mem_filter, decide_eq_true_eq]
  exact ⟨t', ⟨ht', hadm⟩, hev⟩

-- Computing a precedence edge can itself require a transitive closure.
-- Tabulate the edges once before testing each event for a cycle.
private def precEdges (chart : Chart) (admissible : Transition -> Prop) [DecidablePred admissible] :
    List (String × String) :=
  let events := (precEvents chart admissible).eraseDups
  events.flatMap fun a => (events.filter (precIn chart admissible a)).map (fun b => (a, b))

private theorem precEdges_eq (chart : Chart) (admissible : Transition -> Prop)
    [DecidablePred admissible] :
    (fun a b => decide ((a, b) ∈ precEdges chart admissible)) = precIn chart admissible := by
  funext a b
  apply Bool.eq_iff_iff.mpr
  constructor
  · intro h
    have h' := of_decide_eq_true h
    simp only [precEdges, List.mem_flatMap, List.mem_map, List.mem_filter,
      List.mem_eraseDups, Prod.mk.injEq] at h'
    rcases h' with ⟨_, _, _, ⟨_, hprec⟩, rfl, rfl⟩
    exact hprec
  · intro h
    apply decide_eq_true
    simp only [precEdges, List.mem_flatMap, List.mem_map, List.mem_filter,
      List.mem_eraseDups, Prod.mk.injEq]
    refine ⟨a, ?_, b, ⟨precIn_closed chart admissible a b h, h⟩, rfl, rfl⟩
    obtain ⟨_, t, ht, hadm, hev, _⟩ := of_decide_eq_true h
    simp only [precEvents, List.mem_filterMap, List.mem_filter, decide_eq_true_eq]
    exact ⟨t, ⟨ht, hadm⟩, hev⟩

-- prec is acyclic.
def PrecAcyclic (chart : Chart) (admissible : Transition -> Prop) [DecidablePred admissible] :
    Prop :=
  ∀ e ∈ precEvents chart admissible,
    ¬ Relation.TransGen (fun a b => precIn chart admissible a b = true) e e

private def acyclic (events : List String) (edges : List (String × String)) : Bool :=
  events.all fun e => !(reachable (fun a b => decide ((a, b) ∈ edges)) events e e)

instance (chart : Chart) (admissible : Transition -> Prop) [DecidablePred admissible] :
    Decidable (PrecAcyclic chart admissible) :=
  decidable_of_iff
    (acyclic (precEvents chart admissible) (precEdges chart admissible) = true) (by
    unfold acyclic
    rw [precEdges_eq]
    simp only [List.all_eq_true, Bool.not_eq_true', ← Bool.not_eq_true]
    unfold PrecAcyclic
    refine forall_congr' fun e => imp_congr_right fun _ => not_congr ?_
    exact (transGen_iff_reachable _ _ (precIn_closed chart admissible) e e).symm)

section
variable (chart : Chart)

-- C1: there are no completion transitions.
def C1 : Prop := ∀ t ∈ chart.transitions, ¬ t.isCompletion

-- C2: no transition indirectly triggers itself.
def C2 : Prop := ∀ t ∈ chart.transitions, ¬ TriggersPlus chart t t

-- C3: no external transition conflicts with an internal one.
def C3 : Prop :=
  ∀ te ∈ chart.transitions, ∀ ti ∈ chart.transitions, IsExternal chart te -> IsInternal chart ti ->
    ¬ transitionsConflict chart.root te ti

-- C4: a transition triggers only transitions consistent with it.
def C4 : Prop :=
  ∀ t ∈ chart.transitions, ∀ t' ∈ chart.transitions, Triggers t t' -> TransitionsConsistent chart.root t t'

-- C5: an external transition te that touches an internal transition ti
-- is inconsistent with each transition that triggers ti.
def C5 : Prop :=
  ∀ ti ∈ chart.transitions, ∀ te ∈ chart.transitions, ∀ t ∈ chart.transitions, IsInternal chart ti -> IsExternal chart te ->
    Touches chart.root te ti -> Triggers t ti -> ¬ TransitionsConsistent chart.root t te

-- C6: two different consistent transitions trigger consistent transitions.
def C6 : Prop :=
  ∀ t1 ∈ chart.transitions, ∀ t2 ∈ chart.transitions, t1 ≠ t2 -> TransitionsConsistent chart.root t1 t2 ->
    ∀ t1' ∈ chart.transitions, ∀ t2' ∈ chart.transitions, Triggers t1 t1' -> Triggers t2 t2' ->
      TransitionsConsistent chart.root t1' t2'

-- C6Strict is C6 without t1 ≠ t2: a transition may be taken twice in
-- one Statemate reaction, and the transitions it triggers each time must
-- be consistent too (Examples.theorem1_statement_false;
-- reconciled_constraints.go checkC6).
def C6Strict : Prop :=
  ∀ t1 ∈ chart.transitions, ∀ t2 ∈ chart.transitions, TransitionsConsistent chart.root t1 t2 ->
    ∀ t1' ∈ chart.transitions, ∀ t2' ∈ chart.transitions, Triggers t1 t1' -> Triggers t2 t2' ->
      TransitionsConsistent chart.root t1' t2'

theorem c6_of_c6Strict (h : C6Strict chart) : C6 chart :=
  fun t1 h1 t2 h2 _ hc => h t1 h1 t2 h2 hc

-- C7: completion transitions do not touch each other in a cycle.
def completionTouches (left right : Transition) : Bool :=
  decide (right ∈ chart.transitions ∧ left.isCompletion ∧ right.isCompletion ∧ Touches chart.root left right)

def C7 : Prop :=
  ∀ t ∈ chart.transitions, t.isCompletion ->
    ¬ Relation.TransGen (fun a b => completionTouches chart a b = true) t t

-- C8: no completion transition touches an internal transition.
def C8 : Prop :=
  ∀ tc ∈ chart.transitions, ∀ ti ∈ chart.transitions, tc.isCompletion -> IsInternal chart ti -> ¬ Touches chart.root tc ti

-- C9: no external transition conflicts with a completion transition.
def C9 : Prop :=
  ∀ te ∈ chart.transitions, ∀ tc ∈ chart.transitions, IsExternal chart te -> tc.isCompletion ->
    ¬ transitionsConflict chart.root te tc

-- C10: no completion transition conflicts with an internal transition.
def C10 : Prop :=
  ∀ tc ∈ chart.transitions, ∀ ti ∈ chart.transitions, tc.isCompletion -> IsInternal chart ti ->
    ¬ transitionsConflict chart.root tc ti

-- C11: conflicting completion transitions have the same sources.
def C11 : Prop :=
  ∀ t1 ∈ chart.transitions, ∀ t2 ∈ chart.transitions, t1.isCompletion -> t2.isCompletion ->
    transitionsConflict chart.root t1 t2 -> t1.sources.Perm t2.sources

-- C12: prec is acyclic over all transitions (Sect. 4.2;
-- reconciled_constraints.go checkC12).
def C12Paper : Prop := PrecAcyclic chart (fun _ => True)

-- C13: conflicting transitions with the same trigger have the same
-- sources and scope. A completion transition's null trigger counts as a
-- trigger, as in reconciled_constraints.go.
def C13Paper : Prop :=
  ∀ t1 ∈ chart.transitions, ∀ t2 ∈ chart.transitions,
    t1.event = t2.event -> transitionsConflict chart.root t1 t2 ->
      t1.sources.Perm t2.sources ∧ transitionScope chart.root t1 = transitionScope chart.root t2

-- C14: each transition generates at most one distinct event (action(t)
-- is a set in Sect. 2.2.1; reconciled_constraints.go checkC14).
def C14 : Prop := ∀ t ∈ chart.transitions, (normalizeLabels t.generated).length ≤ 1

-- C15: consistent transitions with the same trigger generate the same
-- set of events. As for C13, a null trigger counts.
def C15Paper : Prop :=
  ∀ t1 ∈ chart.transitions, ∀ t2 ∈ chart.transitions,
    t1.event = t2.event -> TransitionsConsistent chart.root t1 t2 ->
      normalizeLabels t1.generated = normalizeLabels t2.generated

-- C16: no completion transition is consistent with an internal one.
def C16 : Prop :=
  ∀ tc ∈ chart.transitions, ∀ ti ∈ chart.transitions, tc.isCompletion -> IsInternal chart ti ->
    ¬ TransitionsConsistent chart.root tc ti

/-- With C4 and C16 a completion cannot trigger any transition of the
chart. The generated event would make the other transition internal.
C4 requires the two transitions to be consistent and C16 forbids it. -/
theorem C16.not_triggers (c16 : C16 chart) (c4 : C4 chart) {tc t : Transition}
    (hc : tc ∈ chart.transitions) (ht : t ∈ chart.transitions) (comp : tc.isCompletion) :
    ¬ Triggers tc t := by
  intro trigger
  have internal : IsInternal chart t := by
    obtain ⟨e, he, hg⟩ := trigger
    exact ⟨e, he, List.mem_flatMap.mpr ⟨tc, hc, hg⟩⟩
  exact c16 tc hc t ht comp internal (c4 tc hc t ht trigger)

-- C17: under UML, internal events have priority over external ones. The
-- paper states it as a requirement on the semantics (Sect. 4.3). Go
-- makes it an option, UMLInternalPriority, and reports a violation only
-- for charts with both external and internal transitions.
def C17 (internalPriority : Bool) : Prop :=
  internalPriority = true ∨ (∀ t ∈ chart.transitions, ¬ IsExternal chart t) ∨ (∀ t ∈ chart.transitions, ¬ IsInternal chart t)

end

-- C17 requires internal events to precede external events (Sect. 4.3).
-- Our implementation puts each new batch in front of the entire queue,
-- even ahead of older internal events.
def C17Paper (internalPriority : Bool) : Prop :=
  internalPriority = true

instance (chart : Chart) : Decidable (C1 chart) := inferInstanceAs (Decidable (∀ _ ∈ _, _))
instance (chart : Chart) : Decidable (C2 chart) := inferInstanceAs (Decidable (∀ _ ∈ _, _))
instance (chart : Chart) : Decidable (C3 chart) := inferInstanceAs (Decidable (∀ _ ∈ _, _))
instance (chart : Chart) : Decidable (C4 chart) := inferInstanceAs (Decidable (∀ _ ∈ _, _))
instance (chart : Chart) : Decidable (C5 chart) := inferInstanceAs (Decidable (∀ _ ∈ _, _))
instance (chart : Chart) : Decidable (C6 chart) := inferInstanceAs (Decidable (∀ _ ∈ _, _))
instance (chart : Chart) : Decidable (C6Strict chart) := inferInstanceAs (Decidable (∀ _ ∈ _, _))
instance (chart : Chart) : Decidable (C7 chart) :=
  decidable_of_iff
    (∀ t ∈ chart.transitions, t.isCompletion ->
      ¬ reachable (completionTouches chart) chart.transitions t t = true) (by
    unfold C7
    refine forall_congr' fun t => imp_congr_right fun _ => imp_congr_right fun _ => not_congr ?_
    exact (transGen_iff_reachable _ _ (fun _ _ h => (of_decide_eq_true h).1) t t).symm)
instance (chart : Chart) : Decidable (C8 chart) := inferInstanceAs (Decidable (∀ _ ∈ _, _))
instance (chart : Chart) : Decidable (C9 chart) := inferInstanceAs (Decidable (∀ _ ∈ _, _))
instance (chart : Chart) : Decidable (C10 chart) := inferInstanceAs (Decidable (∀ _ ∈ _, _))
instance (chart : Chart) : Decidable (C11 chart) := inferInstanceAs (Decidable (∀ _ ∈ _, _))
instance (chart : Chart) : Decidable (C12Paper chart) :=
  inferInstanceAs (Decidable (PrecAcyclic _ _))
instance (chart : Chart) : Decidable (C13Paper chart) :=
  inferInstanceAs (Decidable (∀ _ ∈ _, _))
instance (chart : Chart) : Decidable (C14 chart) := inferInstanceAs (Decidable (∀ _ ∈ _, _))
instance (chart : Chart) : Decidable (C15Paper chart) :=
  inferInstanceAs (Decidable (∀ _ ∈ _, _))
instance (chart : Chart) : Decidable (C16 chart) := inferInstanceAs (Decidable (∀ _ ∈ _, _))
instance (chart : Chart) (b : Bool) : Decidable (C17 chart b) :=
  inferInstanceAs (Decidable (_ ∨ _))

-- ConstraintHolds chart internalPriority id holds when the chart meets
-- constraint id, as reconciled_constraints.go checks it.
def ConstraintHolds (chart : Chart) (internalPriority : Bool) : ReconciledConstraintID -> Prop
  | .c1 => C1 chart
  | .c2 => C2 chart
  | .c3 => C3 chart
  | .c4 => C4 chart
  | .c5 => C5 chart
  | .c6 => C6Strict chart
  | .c7 => C7 chart
  | .c8 => C8 chart
  | .c9 => C9 chart
  | .c10 => C10 chart
  | .c11 => C11 chart
  | .c12 => C12Paper chart
  | .c13 => C13Paper chart
  | .c14 => C14 chart
  | .c15 => C15Paper chart
  | .c16 => C16 chart
  | .c17 => C17 chart internalPriority

instance (chart : Chart) (internalPriority : Bool) (id : ReconciledConstraintID) :
    Decidable (ConstraintHolds chart internalPriority id) := by
  cases id <;> unfold ConstraintHolds <;> infer_instance

def allConstraintIDs : List ReconciledConstraintID :=
  [.c1, .c2, .c3, .c4, .c5, .c6, .c7, .c8, .c9, .c10, .c11, .c12, .c13, .c14, .c15, .c16, .c17]

theorem mem_allConstraintIDs (id : ReconciledConstraintID) : id ∈ allConstraintIDs := by
  cases id <;> simp [allConstraintIDs]

-- violatedConstraints lists the constraints a chart breaks
-- (reconciled_constraints.go CheckReconciledConstraints, without the
-- messages).
def violatedConstraints (chart : Chart) (internalPriority : Bool) : List ReconciledConstraintID :=
  allConstraintIDs.filter (fun id => !decide (ConstraintHolds chart internalPriority id))

theorem mem_violatedConstraints {chart : Chart} {internalPriority : Bool}
    {id : ReconciledConstraintID} :
    id ∈ violatedConstraints chart internalPriority ↔ ¬ ConstraintHolds chart internalPriority id := by
  simp [violatedConstraints, mem_allConstraintIDs]

theorem violatedConstraints_nil {chart : Chart} {internalPriority : Bool} :
    violatedConstraints chart internalPriority = [] ↔
      ∀ id, ConstraintHolds chart internalPriority id := by
  constructor
  · intro h id
    apply Classical.byContradiction
    intro hn
    have := mem_violatedConstraints.mpr hn
    rw [h] at this
    simp at this
  · intro h
    apply List.eq_nil_iff_forall_not_mem.mpr
    intro id hid
    exact mem_violatedConstraints.mp hid (h id)

end SC
