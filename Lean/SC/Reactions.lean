import SC.HierarchyFacts

namespace SC

-- Reactions under the four semantics (Eshuis 2009, Sect. 3 and Sect. 4
-- for single-event STATEMATE), as inductive relations, and fuel-bounded
-- executable versions that mirror reconciled.go and are proved sound.

/-- A configuration and a set of input events for fixpoint and STATEMATE
(Sect. 3.2–3.3). Both lists denote sets. -/
structure Valuation where
  config : List String
  input : List String
  deriving DecidableEq, Repr

-- Fixpoint semantics (Sect. 3.2).

def FixpointStable (v : Valuation) : Prop :=
  v.input = []

-- The →event and →step transitions of the fixpoint semantics.
inductive FixpointMove (chart : Chart) : Valuation -> Valuation -> Prop where
  | event (config input : List String) :
      input ≠ [] -> FixpointMove chart ⟨config, []⟩ ⟨config, input⟩
  | step (v : Valuation) (step : List Transition) :
      ¬ FixpointStable v ->
      IsStep chart SemanticsVariant.fixpoint v.config (v.input ++ generatedEvents step) step ->
      FixpointMove chart v ⟨nextConfig chart.root v.config step, []⟩

-- A fixpoint reaction to input is a single step.
def FixpointReaction (chart : Chart) (config input : List String) (step : List Transition)
    (config' : List String) : Prop :=
  input ≠ [] ∧
    IsStep chart SemanticsVariant.fixpoint config (input ++ generatedEvents step) step ∧
    config' = nextConfig chart.root config step

-- STATEMATE semantics (Sect. 3.3).

def StatemateStable (chart : Chart) (v : Valuation) : Prop :=
  v.input = [] ∧ ∀ t ∈ chart.transitions, ¬ Enabled chart v.config [] t

instance (chart : Chart) (v : Valuation) : Decidable (StatemateStable chart v) :=
  inferInstanceAs (Decidable (_ ∧ _))

-- The state after taking step from v.
def statemateNext (chart : Chart) (v : Valuation) (step : List Transition) : Valuation :=
  ⟨nextConfig chart.root v.config step, generatedEvents step⟩

inductive StatemateMove (chart : Chart) : Valuation -> Valuation -> Prop where
  | event (config input : List String) :
      StatemateStable chart ⟨config, []⟩ -> input ≠ [] ->
      StatemateMove chart ⟨config, []⟩ ⟨config, input⟩
  | step (v : Valuation) (step : List Transition) :
      ¬ StatemateStable chart v ->
      IsStep chart SemanticsVariant.statemate v.config v.input step ->
      StatemateMove chart v (statemateNext chart v step)

-- StatemateSuperstep chart v steps v' holds when steps lead from v to
-- the stable valuation v'.
inductive StatemateSuperstep (chart : Chart) :
    Valuation -> List (List Transition) -> Valuation -> Prop where
  | stable (v : Valuation) :
      StatemateStable chart v -> StatemateSuperstep chart v [] v
  | step (v : Valuation) (step : List Transition) (steps : List (List Transition))
      (v' : Valuation) :
      ¬ StatemateStable chart v ->
      IsStep chart SemanticsVariant.statemate v.config v.input step ->
      StatemateSuperstep chart (statemateNext chart v step) steps v' ->
      StatemateSuperstep chart v (step :: steps) v'

-- A STATEMATE reaction to input is a superstep. The paper starts it
-- from a stable valuation with nonempty input (the →event transition);
-- reconciled.go runStatemateReaction does not check either.
def StatemateReaction (chart : Chart) (config input : List String)
    (steps : List (List Transition)) (config' : List String) : Prop :=
  StatemateSuperstep chart ⟨config, input⟩ steps ⟨config', []⟩

-- A superstep diverges when it never reaches a stable valuation.
def StatemateDiverges (chart : Chart) (v : Valuation) : Prop :=
  ∃ run : Nat -> Valuation, run 0 = v ∧
    ∀ n, ¬ StatemateStable chart (run n) ∧
      ∃ step, IsStep chart SemanticsVariant.statemate (run n).config (run n).input step ∧
        run (n + 1) = statemateNext chart (run n) step

-- Single-event STATEMATE (Sect. 4): external events arrive one at a
-- time, each triggering its own superstep, in some order
-- (reconciled.go runSingleEventStatemate).
inductive SingleEventRun (chart : Chart) :
    List String -> List String -> List (List Transition) -> List String -> Prop where
  | nil (config : List String) : SingleEventRun chart config [] [] config
  | cons (config : List String) (event : String) (events : List String)
      (steps steps' : List (List Transition)) (config' config'' : List String) :
      StatemateReaction chart config [event] steps config' ->
      SingleEventRun chart config' events steps' config'' ->
      SingleEventRun chart config (event :: events) (steps ++ steps') config''

def SingleEventStatemateReaction (chart : Chart) (config events : List String)
    (steps : List (List Transition)) (config' : List String) : Prop :=
  ∃ order, order.Perm events ∧ SingleEventRun chart config order steps config'

/-- A UML configuration and its pending events (Sect. 3.4).
Queue order and repeated events matter. -/
structure UMLValuation where
  config : List String
  queue : List String
  deriving DecidableEq, Repr

def UMLStable (chart : Chart) (config : List String) : Prop :=
  ∀ t ∈ chart.transitions, ¬ Enabled chart config [] t

instance (chart : Chart) (config : List String) : Decidable (UMLStable chart config) :=
  inferInstanceAs (Decidable (∀ _ ∈ _, _))

-- enqueue puts the events a step generates on the queue, in front when
-- internal events have priority (C17; reconciled.go enqueueGenerated).
def enqueue (internalPriority : Bool) (generated queue : List String) : List String :=
  if internalPriority then generated ++ queue else queue ++ generated

-- The →event, →step and →completionstep transitions. A step's
-- generated events are enqueued in any order.
inductive UMLMove (chart : Chart) (internalPriority : Bool) :
    UMLValuation -> UMLValuation -> Prop where
  | event (v : UMLValuation) (events : List String) :
      events ≠ [] -> UMLMove chart internalPriority v ⟨v.config, v.queue ++ events⟩
  | step (config : List String) (event : String) (queue : List String)
      (step : List Transition) (order : List String) :
      UMLStable chart config ->
      IsStep chart SemanticsVariant.uml config [event] step ->
      order.Perm (generatedEvents step) ->
      UMLMove chart internalPriority ⟨config, event :: queue⟩
        ⟨nextConfig chart.root config step, enqueue internalPriority order queue⟩
  | completion (config queue : List String) (step : List Transition) (order : List String) :
      ¬ UMLStable chart config ->
      IsStep chart SemanticsVariant.uml config [] step ->
      order.Perm (generatedEvents step) ->
      UMLMove chart internalPriority ⟨config, queue⟩
        ⟨nextConfig chart.root config step, enqueue internalPriority order queue⟩

-- UMLRun chart internalPriority v steps v' holds when step and
-- completion-step transitions lead from v to v', which is stable with an
-- empty queue (run to completion).
inductive UMLRun (chart : Chart) (internalPriority : Bool) :
    UMLValuation -> List (List Transition) -> UMLValuation -> Prop where
  | done (config : List String) :
      UMLStable chart config -> UMLRun chart internalPriority ⟨config, []⟩ [] ⟨config, []⟩
  | step (config : List String) (event : String) (queue : List String)
      (step : List Transition) (order : List String) (steps : List (List Transition))
      (v' : UMLValuation) :
      UMLStable chart config ->
      IsStep chart SemanticsVariant.uml config [event] step ->
      order.Perm (generatedEvents step) ->
      UMLRun chart internalPriority
        ⟨nextConfig chart.root config step, enqueue internalPriority order queue⟩ steps v' ->
      UMLRun chart internalPriority ⟨config, event :: queue⟩ (step :: steps) v'
  | completion (config queue : List String) (step : List Transition) (order : List String)
      (steps : List (List Transition)) (v' : UMLValuation) :
      ¬ UMLStable chart config ->
      IsStep chart SemanticsVariant.uml config [] step ->
      order.Perm (generatedEvents step) ->
      UMLRun chart internalPriority
        ⟨nextConfig chart.root config step, enqueue internalPriority order queue⟩ steps v' ->
      UMLRun chart internalPriority ⟨config, queue⟩ (step :: steps) v'

-- A UML reaction queues the external events in some order and runs to
-- completion (reconciled.go runUML). The paper also lets events arrive
-- while the machine is unstable (UMLMove.event).
def UMLReaction (chart : Chart) (internalPriority : Bool) (config queue events : List String)
    (steps : List (List Transition)) (config' : List String) : Prop :=
  ∃ order, order.Perm events ∧
    UMLRun chart internalPriority ⟨config, queue ++ order⟩ steps ⟨config', []⟩

-- Basic facts.

theorem statemateStable_fixpointStable {chart : Chart} {v : Valuation}
    (h : StatemateStable chart v) : FixpointStable v :=
  h.1

theorem statemateSuperstep_stable {chart : Chart} {v v' : Valuation}
    {steps : List (List Transition)} (h : StatemateSuperstep chart v steps v') :
    StatemateStable chart v' := by
  induction h with
  | stable _ hs => exact hs
  | step _ _ _ _ _ _ _ ih => exact ih

-- A superstep from a stable valuation takes no steps.
theorem statemateSuperstep_of_stable {chart : Chart} {v v' : Valuation}
    {steps : List (List Transition)} (hs : StatemateStable chart v)
    (h : StatemateSuperstep chart v steps v') : steps = [] ∧ v' = v := by
  cases h with
  | stable => exact ⟨rfl, rfl⟩
  | step _ _ _ _ hn => exact absurd hs hn

-- Each step of a superstep is a STATEMATE move.
theorem statemateSuperstep_moves {chart : Chart} {v v' : Valuation}
    {step : List Transition} {steps : List (List Transition)}
    (h : StatemateSuperstep chart v (step :: steps) v') :
    StatemateMove chart v (statemateNext chart v step) ∧
      StatemateSuperstep chart (statemateNext chart v step) steps v' := by
  cases h with
  | step _ _ _ _ hn hstep hrest => exact ⟨StatemateMove.step v step hn hstep, hrest⟩

theorem umlRun_stable {chart : Chart} {internalPriority : Bool} {v v' : UMLValuation}
    {steps : List (List Transition)} (h : UMLRun chart internalPriority v steps v') :
    UMLStable chart v'.config ∧ v'.queue = [] := by
  induction h with
  | done _ hs => exact ⟨hs, rfl⟩
  | step _ _ _ _ _ _ _ _ _ _ _ ih => exact ih
  | completion _ _ _ _ _ _ _ _ _ _ ih => exact ih

-- Each step of a UML run is a UML move.
theorem umlRun_moves {chart : Chart} {internalPriority : Bool} {v v' : UMLValuation}
    {step : List Transition} {steps : List (List Transition)}
    (h : UMLRun chart internalPriority v (step :: steps) v') :
    ∃ w, UMLMove chart internalPriority v w ∧ UMLRun chart internalPriority w steps v' := by
  cases h with
  | step config event queue _ order _ _ hs hstep hperm hrest =>
      exact ⟨_, UMLMove.step config event queue step order hs hstep hperm, hrest⟩
  | completion config queue _ order _ _ hs hstep hperm hrest =>
      exact ⟨_, UMLMove.completion config queue step order hs hstep hperm, hrest⟩

-- Executable reactions.

/-- The steps taken and the configuration they reach. When `diverged` is
true, the search stopped at a repeated valuation or the fuel bound.
The recorded steps may then be only a prefix of a terminating reaction. -/
structure Reaction where
  steps : List (List Transition)
  config : List String
  diverged : Bool
  deriving DecidableEq, Repr

def Reaction.prepend (step : List Transition) (r : Reaction) : Reaction :=
  { r with steps := step :: r.steps }

-- insertAll x l lists the ways to insert x into l.
def insertAll {α : Type} (x : α) : List α -> List (List α)
  | [] => [[x]]
  | y :: ys => (x :: y :: ys) :: (insertAll x ys).map (y :: ·)

def permutations {α : Type} : List α -> List (List α)
  | [] => [[]]
  | x :: xs => (permutations xs).flatMap (insertAll x)

theorem perm_of_mem_insertAll {α : Type} {x : α} :
    ∀ {l z : List α}, z ∈ insertAll x l -> z.Perm (x :: l)
  | [], z, h => by
      simp [insertAll] at h
      subst h
      exact List.Perm.refl _
  | y :: ys, z, h => by
      simp only [insertAll, List.mem_cons, List.mem_map] at h
      rcases h with rfl | ⟨w, hw, rfl⟩
      · exact List.Perm.refl _
      · exact ((perm_of_mem_insertAll hw).cons y).trans (List.Perm.swap x y ys)

theorem perm_of_mem_permutations {α : Type} :
    ∀ {l z : List α}, z ∈ permutations l -> z.Perm l
  | [], z, h => by
      simp [permutations] at h
      subst h
      exact List.Perm.refl _
  | x :: xs, z, h => by
      simp only [permutations, List.mem_flatMap] at h
      obtain ⟨w, hw, hz⟩ := h
      exact (perm_of_mem_insertAll hz).trans ((perm_of_mem_permutations hw).cons x)

/-- Per-branch search bound for STATEMATE and UML, as in Go's `MaxSteps`. -/
def defaultFuel : Nat := 256

/-- Test each candidate step with its own generated events added to the
input set. Each result has one step, which can be empty. -/
def runFixpoint (chart : Chart) (config input : List String) : List Reaction :=
  let input := normalizeLabels input
  (steps chart SemanticsVariant.fixpoint config input).map fun step =>
    ⟨[step], nextConfig chart.root config step, false⟩

-- Store keys in the visited list. Configurations and STATEMATE inputs
-- are sets. A UML queue preserves both order and repetitions.
def Valuation.cycleKey (v : Valuation) : Valuation :=
  ⟨normalizeLabels v.config, normalizeLabels v.input⟩

def UMLValuation.cycleKey (v : UMLValuation) : UMLValuation :=
  ⟨normalizeLabels v.config, v.queue⟩

private theorem normalizeLabels_eq_iff {a b : List String} :
    normalizeLabels a = normalizeLabels b ↔ ∀ x, x ∈ a ↔ x ∈ b := by
  refine ⟨?_, normalizeLabels_congr⟩
  intro h x
  rw [← mem_normalizeLabels, h, mem_normalizeLabels]

theorem Valuation.cycleKey_eq_iff (v w : Valuation) :
    v.cycleKey = w.cycleKey ↔
      (∀ s, s ∈ v.config ↔ s ∈ w.config) ∧ (∀ e, e ∈ v.input ↔ e ∈ w.input) := by
  simp only [cycleKey, mk.injEq, normalizeLabels_eq_iff]

theorem UMLValuation.cycleKey_eq_iff (v w : UMLValuation) :
    v.cycleKey = w.cycleKey ↔ (∀ s, s ∈ v.config ↔ s ∈ w.config) ∧ v.queue = w.queue := by
  simp only [cycleKey, mk.injEq, normalizeLabels_eq_iff]

-- runSuperstep mirrors reconciled.go runStatemateSuperstep.
def runSuperstep (chart : Chart) : Nat -> List Valuation -> Valuation -> List Reaction
  | 0, _, v => [⟨[], v.config, true⟩]
  | fuel + 1, seen, v =>
      if v.cycleKey ∈ seen then [⟨[], v.config, true⟩]
      else if StatemateStable chart v then [⟨[], v.config, false⟩]
      else
        (steps chart SemanticsVariant.statemate v.config v.input).flatMap fun step =>
          (runSuperstep chart fuel (v.cycleKey :: seen) (statemateNext chart v step)).map
            (Reaction.prepend step)

/-- Deliver the input set together and use each step's generated events
as input to the next step, stopping at stability or a cutoff. -/
def runStatemate (chart : Chart) (config input : List String) : List Reaction :=
  runSuperstep chart defaultFuel [] ⟨config, normalizeLabels input⟩

def runSingleEventOrder (chart : Chart) (pre : Reaction) : List String -> List Reaction
  | [] => [pre]
  | event :: events =>
      if pre.diverged then [pre]
      else
        (runSuperstep chart defaultFuel [] ⟨pre.config, [event]⟩).flatMap fun r =>
          runSingleEventOrder chart
            ⟨pre.steps ++ r.steps, r.config, r.diverged⟩ events

/-- Run one STATEMATE reaction per event, trying all delivery orders.
Repeated events are delivered separately. -/
def runSingleEvent (chart : Chart) (config events : List String) : List Reaction :=
  ((permutations events).eraseDups.flatMap
    (runSingleEventOrder chart ⟨[], config, false⟩)).eraseDups

-- runUMLQueue mirrors reconciled.go runUMLQueue.
def runUMLQueue (chart : Chart) (internalPriority : Bool) :
    Nat -> List UMLValuation -> UMLValuation -> List Reaction
  | 0, _, v => [⟨[], v.config, true⟩]
  | fuel + 1, seen, v =>
      if v.cycleKey ∈ seen then [⟨[], v.config, true⟩]
      else
        let continue_ := fun (input tail : List String) =>
          (steps chart SemanticsVariant.uml v.config input).flatMap fun step =>
            (permutations (generatedEvents step)).eraseDups.flatMap fun order =>
              (runUMLQueue chart internalPriority fuel (v.cycleKey :: seen)
                ⟨nextConfig chart.root v.config step, enqueue internalPriority order tail⟩).map
                (Reaction.prepend step)
        match decide (UMLStable chart v.config), v.queue with
        | true, [] => [⟨[], v.config, false⟩]
        | true, event :: tail => continue_ [event] tail
        | false, queue => continue_ [] queue

/-- Append each ordering of the incoming events to the queue and run to
completion or a cutoff. With `internalPriority`, each step adds its generated
events at the front of the queue. Otherwise it adds them at the back. -/
def runUML (chart : Chart) (internalPriority : Bool) (config queue events : List String) :
    List Reaction :=
  ((permutations events).eraseDups.flatMap fun order =>
    runUMLQueue chart internalPriority defaultFuel [] ⟨config, queue ++ order⟩).eraseDups

-- Soundness: every reaction the executable versions find without
-- diverging is a reaction of the corresponding relation.

theorem runFixpoint_sound {chart : Chart} {config input : List String} {r : Reaction}
    (hinput : input ≠ []) (h : r ∈ runFixpoint chart config input) :
    ∃ step, r.steps = [step] ∧ FixpointReaction chart config (normalizeLabels input) step r.config := by
  unfold runFixpoint at h
  simp only [List.mem_map] at h
  obtain ⟨step, hstep, rfl⟩ := h
  refine ⟨step, rfl, ?_, steps_sound hstep, rfl⟩
  intro hnil
  obtain ⟨e, he⟩ := List.exists_mem_of_ne_nil input hinput
  have : e ∈ normalizeLabels input := mem_normalizeLabels.mpr he
  rw [hnil] at this
  simp at this

theorem runSuperstep_sound {chart : Chart} :
    ∀ (fuel : Nat) (seen : List Valuation) (v : Valuation) (r : Reaction),
      r ∈ runSuperstep chart fuel seen v -> r.diverged = false ->
      StatemateSuperstep chart v r.steps ⟨r.config, []⟩ := by
  intro fuel
  induction fuel with
  | zero =>
      intro seen v r h hd
      simp [runSuperstep] at h
      subst h
      simp at hd
  | succ fuel ih =>
      intro seen v r h hd
      unfold runSuperstep at h
      split at h
      · simp at h
        subst h
        simp at hd
      · split at h
        · rename_i hs
          simp at h
          subst h
          have : v = ⟨v.config, []⟩ := by cases v; simp_all [StatemateStable]
          rw [← this]
          exact StatemateSuperstep.stable v hs
        · rename_i hs
          simp only [List.mem_flatMap, List.mem_map] at h
          obtain ⟨step, hstep, r', hr', rfl⟩ := h
          exact StatemateSuperstep.step v step r'.steps _ hs (steps_sound hstep)
            (ih _ _ r' hr' hd)

theorem runStatemate_sound {chart : Chart} {config input : List String} {r : Reaction}
    (h : r ∈ runStatemate chart config input) (hd : r.diverged = false) :
    StatemateReaction chart config (normalizeLabels input) r.steps r.config :=
  runSuperstep_sound _ _ _ r h hd

theorem runSingleEventOrder_sound {chart : Chart} :
    ∀ (events : List String) (pre r : Reaction),
      r ∈ runSingleEventOrder chart pre events -> r.diverged = false ->
      ∃ steps, r.steps = pre.steps ++ steps ∧ SingleEventRun chart pre.config events steps r.config := by
  intro events
  induction events with
  | nil =>
      intro pre r h _
      simp [runSingleEventOrder] at h
      subst h
      exact ⟨[], by simp, SingleEventRun.nil _⟩
  | cons event events ih =>
      intro pre r h hd
      unfold runSingleEventOrder at h
      split at h
      · simp at h
        subst h
        rename_i hpre
        rw [hpre] at hd
        cases hd
      · simp only [List.mem_flatMap] at h
        obtain ⟨r1, hr1, hr⟩ := h
        obtain ⟨rest, hsteps, hrun⟩ := ih _ r hr hd
        -- the pre r1 did not diverge, or r would have kept its mark
        have hd1 : r1.diverged = false := by
          cases hdr1 : r1.diverged
          · rfl
          · cases events with
            | nil =>
                simp [runSingleEventOrder] at hr
                subst hr
                simp [hdr1] at hd
            | cons _ _ =>
                simp [runSingleEventOrder, hdr1] at hr
                subst hr
                simp at hd
        refine ⟨r1.steps ++ rest, by simp [hsteps], ?_⟩
        exact SingleEventRun.cons _ event events r1.steps rest r1.config r.config
          (runSuperstep_sound _ _ _ r1 hr1 hd1) hrun

theorem runSingleEvent_sound {chart : Chart} {config events : List String} {r : Reaction}
    (h : r ∈ runSingleEvent chart config events) (hd : r.diverged = false) :
    SingleEventStatemateReaction chart config events r.steps r.config := by
  unfold runSingleEvent at h
  simp only [List.mem_eraseDups, List.mem_flatMap] at h
  obtain ⟨order, horder, hr⟩ := h
  obtain ⟨steps, hsteps, hrun⟩ := runSingleEventOrder_sound order _ r hr hd
  simp at hsteps
  exact ⟨order, perm_of_mem_permutations horder, hsteps ▸ hrun⟩

theorem runUMLQueue_sound {chart : Chart} {internalPriority : Bool} :
    ∀ (fuel : Nat) (seen : List UMLValuation) (v : UMLValuation) (r : Reaction),
      r ∈ runUMLQueue chart internalPriority fuel seen v -> r.diverged = false ->
      UMLRun chart internalPriority v r.steps ⟨r.config, []⟩ := by
  intro fuel
  induction fuel with
  | zero =>
      intro seen v r h hd
      simp [runUMLQueue] at h
      subst h
      simp at hd
  | succ fuel ih =>
      intro seen v r h hd
      obtain ⟨config, queue⟩ := v
      unfold runUMLQueue at h
      split at h
      · simp at h
        subst h
        simp at hd
      · simp only at h
        split at h
        · rename_i hq
          simp at h
          subst h
          exact UMLRun.done _ (of_decide_eq_true hq)
        · rename_i event tail _ hs
          simp only [List.mem_flatMap, List.mem_map, List.mem_eraseDups] at h
          obtain ⟨step, hstep, order, horder, r', hr', rfl⟩ := h
          exact UMLRun.step _ event tail step order r'.steps _ (of_decide_eq_true hs)
            (steps_sound hstep) (perm_of_mem_permutations horder) (ih _ _ r' hr' hd)
        · rename_i _ _ _ _ hs
          simp only [List.mem_flatMap, List.mem_map, List.mem_eraseDups] at h
          obtain ⟨step, hstep, order, horder, r', hr', rfl⟩ := h
          exact UMLRun.completion _ _ step order r'.steps _ (of_decide_eq_false hs)
            (steps_sound hstep) (perm_of_mem_permutations horder) (ih _ _ r' hr' hd)

theorem runUML_sound {chart : Chart} {internalPriority : Bool} {config queue events : List String}
    {r : Reaction} (h : r ∈ runUML chart internalPriority config queue events)
    (hd : r.diverged = false) :
    UMLReaction chart internalPriority config queue events r.steps r.config := by
  unfold runUML at h
  simp only [List.mem_eraseDups, List.mem_flatMap] at h
  obtain ⟨order, horder, hr⟩ := h
  exact ⟨order, perm_of_mem_permutations horder, runUMLQueue_sound _ _ _ r hr hd⟩

end SC
