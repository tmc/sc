import SC.Configuration

namespace SC

-- Steps (Eshuis 2009, Sect. 2.2; reconciled.go isStep).

-- A Chart is the paper's statechart: a hierarchy of states and a set of
-- transitions. Transitions are compared by value, so a chart should not
-- list the same transition twice.
structure Chart where
  root : State
  transitions : List Transition
  deriving Repr

-- relevant(C) = {t | source(t) ⊆ C}.
def Relevant (config : List String) (transition : Transition) : Prop :=
  ∀ s ∈ transition.sources, s ∈ config

instance (config : List String) (transition : Transition) :
    Decidable (Relevant config transition) :=
  inferInstanceAs (Decidable (∀ _ ∈ _, _))

-- enabled(C, I) = {t ∈ relevant(C) | event(t) ∈ I ∪ {null}}.
def Enabled (chart : Chart) (config input : List String) (transition : Transition) : Prop :=
  transition ∈ chart.transitions ∧ Relevant config transition ∧
    ∀ event ∈ transition.event, event ∈ input

instance (chart : Chart) (config input : List String) (transition : Transition) :
    Decidable (Enabled chart config input transition) :=
  inferInstanceAs (Decidable (_ ∧ _ ∧ _))

def enabledTransitions (chart : Chart) (config input : List String) : List Transition :=
  chart.transitions.filter (fun t => decide (Enabled chart config input t))

theorem mem_enabledTransitions {chart : Chart} {config input : List String} {t : Transition} :
    t ∈ enabledTransitions chart config input ↔ Enabled chart config input t := by
  unfold enabledTransitions
  simp only [List.mem_filter, decide_eq_true_eq]
  exact ⟨fun h => h.2, fun h => ⟨h.1, h⟩⟩

-- generated(T) is the union of the events each transition in T raises.
def generatedEvents (step : List Transition) : List String :=
  normalizeLabels (step.flatMap Transition.generated)

theorem mem_generatedEvents {step : List Transition} {event : String} :
    event ∈ generatedEvents step ↔ ∃ t ∈ step, event ∈ t.generated := by
  simp [generatedEvents, mem_normalizeLabels]

-- Two transitions are consistent when they are equal or their scopes are
-- orthogonal (Sect. 2.2; reconciled.go transitionsPairConsistent).
def TransitionsConsistent (root : State) (left right : Transition) : Prop :=
  left = right ∨
    ∃ leftScope ∈ transitionScope root left, ∃ rightScope ∈ transitionScope root right,
      Orthogonal root leftScope rightScope

instance (root : State) (left right : Transition) :
    Decidable (TransitionsConsistent root left right) :=
  inferInstanceAs (Decidable (_ ∨ _))

-- A set of transitions is consistent when each pair is.
def ConsistentStep (root : State) (step : List Transition) : Prop :=
  ∀ left ∈ step, ∀ right ∈ step, TransitionsConsistent root left right

instance (root : State) (step : List Transition) : Decidable (ConsistentStep root step) :=
  inferInstanceAs (Decidable (∀ _ ∈ _, _))

-- maximal(T, C, I): no enabled transition outside T is consistent with T.
def Maximal (chart : Chart) (config input : List String) (step : List Transition) : Prop :=
  ∀ t ∈ chart.transitions, Enabled chart config input t -> t ∉ step ->
    ¬ ConsistentStep chart.root (t :: step)

instance (chart : Chart) (config input : List String) (step : List Transition) :
    Decidable (Maximal chart config input step) :=
  inferInstanceAs (Decidable (∀ _ ∈ _, _))

-- validPriority(St, C, I, ≺): no enabled transition outside St has
-- priority over one in St.
def ValidPriority (chart : Chart) (variant : SemanticsVariant) (config input : List String)
    (step : List Transition) : Prop :=
  ∀ t ∈ step, ∀ t' ∈ chart.transitions, Enabled chart config input t' -> t' ∉ step ->
    ¬ higherPriority chart.root variant t' t

instance (chart : Chart) (variant : SemanticsVariant) (config input : List String)
    (step : List Transition) : Decidable (ValidPriority chart variant config input step) :=
  inferInstanceAs (Decidable (∀ _ ∈ _, _))

-- isStep(St, C, I, ≺) (Sect. 2.2, Def. of step). The fixpoint semantics
-- passes I ∪ generated(St) as the input (Sect. 3.2).
def IsStep (chart : Chart) (variant : SemanticsVariant) (config input : List String)
    (step : List Transition) : Prop :=
  (∀ t ∈ step, Enabled chart config input t) ∧
    ConsistentStep chart.root step ∧
    Maximal chart config input step ∧
    ValidPriority chart variant config input step

instance (chart : Chart) (variant : SemanticsVariant) (config input : List String)
    (step : List Transition) : Decidable (IsStep chart variant config input step) :=
  inferInstanceAs (Decidable (_ ∧ _ ∧ _ ∧ _))

-- InScope root t s holds when s is the scope of t or one of its
-- descendants, that is, s ∈ children*(scope(t)).
def InScope (root : State) (transition : Transition) (s : String) : Prop :=
  ∃ scope ∈ transitionScope root transition, Within root s scope

instance (root : State) (transition : Transition) (s : String) :
    Decidable (InScope root transition s) :=
  inferInstanceAs (Decidable (∃ _ ∈ _, _))

-- enters(t) = dcomp(target(t)) ∩ children*(scope(t)).
def entered (root : State) (transition : Transition) : List String :=
  (root.defaultCompletion transition.targets).filter (fun s => decide (InScope root transition s))

-- nextConfig(C, St) = (C \ ∪ children*(scope(t))) ∪ ∪ enters(t).
def nextConfig (root : State) (config : List String) (step : List Transition) : List String :=
  normalizeLabels
    (config.filter (fun s => !step.any (fun t => decide (InScope root t s))) ++
      step.flatMap (entered root))

theorem mem_nextConfig {root : State} {config : List String} {step : List Transition}
    {s : String} :
    s ∈ nextConfig root config step ↔
      (s ∈ config ∧ ∀ t ∈ step, ¬ InScope root t s) ∨ ∃ t ∈ step, s ∈ entered root t := by
  simp [nextConfig, mem_normalizeLabels]

-- consistentSubsets root l lists the sublists of l whose transitions are
-- pairwise consistent, pruning as it goes (reconciled.go
-- consistentSubsets).
def consistentSubsets (root : State) : List Transition -> List (List Transition)
  | [] => [[]]
  | t :: ts =>
      let rest := consistentSubsets root ts
      rest ++ (rest.filter (fun s => s.all (fun u => decide (TransitionsConsistent root t u)))).map
        (t :: ·)

theorem mem_consistentSubsets {root : State} :
    ∀ {l s : List Transition}, s.Sublist l -> ConsistentStep root s -> s ∈ consistentSubsets root l
  | [], _, h, _ => by
      rw [List.sublist_nil.mp h]
      simp [consistentSubsets]
  | t :: ts, s, h, hc => by
      cases h with
      | cons _ h => simp [consistentSubsets, mem_consistentSubsets h hc]
      | cons_cons _ h =>
          rename_i s'
          have hc' : ConsistentStep root s' := fun a ha b hb =>
            hc a (List.mem_cons_of_mem _ ha) b (List.mem_cons_of_mem _ hb)
          have hall : s'.all (fun u => decide (TransitionsConsistent root t u)) = true := by
            simp only [List.all_eq_true, decide_eq_true_eq]
            exact fun u hu => hc t List.mem_cons_self u (List.mem_cons_of_mem _ hu)
          simp only [consistentSubsets, List.mem_append, List.mem_map, List.mem_filter]
          exact Or.inr ⟨s', ⟨mem_consistentSubsets h hc', hall⟩, rfl⟩

-- steps enumerates the steps, each as a sublist of the chart's
-- transitions. For the fixpoint semantics a candidate step St is tested
-- with input I ∪ generated(St) (reconciled.go validSteps).
def stepInput (variant : SemanticsVariant) (input : List String) (step : List Transition) :
    List String :=
  match variant with
  | SemanticsVariant.fixpoint => input ++ generatedEvents step
  | _ => input

def steps (chart : Chart) (variant : SemanticsVariant) (config input : List String) :
    List (List Transition) :=
  let candidates := chart.transitions.filter (fun t => decide (Relevant config t))
  (consistentSubsets chart.root candidates).filter (fun step =>
    decide (IsStep chart variant config (stepInput variant input step) step))

-- Every enumerated step is a step.
theorem steps_sound {chart : Chart} {variant : SemanticsVariant} {config input : List String}
    {step : List Transition} (h : step ∈ steps chart variant config input) :
    IsStep chart variant config (stepInput variant input step) step := by
  unfold steps at h
  simp only [List.mem_filter, decide_eq_true_eq] at h
  exact h.2

-- IsStep depends only on which transitions a step contains.
theorem isStep_congr {chart : Chart} {variant : SemanticsVariant} {config input : List String}
    {step step' : List Transition} (same : ∀ t, t ∈ step ↔ t ∈ step')
    (h : IsStep chart variant config input step) : IsStep chart variant config input step' := by
  obtain ⟨hen, hcons, hmax, hprio⟩ := h
  refine ⟨fun t ht => hen t ((same t).mpr ht), ?_, ?_, ?_⟩
  · intro a ha b hb
    exact hcons a ((same a).mpr ha) b ((same b).mpr hb)
  · intro t ht hent hnot hc
    apply hmax t ht hent (fun h => hnot ((same t).mp h))
    intro a ha b hb
    apply hc a _ b _
    · simp only [List.mem_cons] at ha ⊢
      exact ha.imp id (same a).mp
    · simp only [List.mem_cons] at hb ⊢
      exact hb.imp id (same b).mp
  · intro t ht t' ht' hen' hnot
    exact hprio t ((same t).mpr ht) t' ht' hen' (fun h => hnot ((same t').mp h))

theorem generatedEvents_congr {step step' : List Transition} (same : ∀ t, t ∈ step ↔ t ∈ step')
    (event : String) : event ∈ generatedEvents step ↔ event ∈ generatedEvents step' := by
  simp only [mem_generatedEvents]
  exact ⟨fun ⟨t, ht, he⟩ => ⟨t, (same t).mp ht, he⟩,
    fun ⟨t, ht, he⟩ => ⟨t, (same t).mpr ht, he⟩⟩

theorem isStep_input_congr {chart : Chart} {variant : SemanticsVariant}
    {config input input' : List String} {step : List Transition}
    (same : ∀ e, e ∈ input ↔ e ∈ input')
    (h : IsStep chart variant config input step) : IsStep chart variant config input' step := by
  have hen : ∀ t, Enabled chart config input t ↔ Enabled chart config input' t := by
    intro t
    unfold Enabled
    constructor
    · rintro ⟨h1, h2, h3⟩
      exact ⟨h1, h2, fun e he => (same e).mp (h3 e he)⟩
    · rintro ⟨h1, h2, h3⟩
      exact ⟨h1, h2, fun e he => (same e).mpr (h3 e he)⟩
  obtain ⟨h1, h2, h3, h4⟩ := h
  exact ⟨fun t ht => (hen t).mp (h1 t ht), h2,
    fun t ht he hn => h3 t ht ((hen t).mpr he) hn,
    fun t ht t' ht' he hn => h4 t ht t' ht' ((hen t').mpr he) hn⟩

-- Every step, up to the order of its transitions, is enumerated.
theorem steps_complete {chart : Chart} {variant : SemanticsVariant} {config input : List String}
    {step : List Transition} (h : IsStep chart variant config (stepInput variant input step) step) :
    ∃ step' ∈ steps chart variant config input, ∀ t, t ∈ step' ↔ t ∈ step := by
  let candidates := chart.transitions.filter (fun t => decide (Relevant config t))
  let step' := candidates.filter (fun t => decide (t ∈ step))
  have same : ∀ t, t ∈ step' ↔ t ∈ step := by
    intro t
    simp only [step', candidates, List.mem_filter, decide_eq_true_eq]
    constructor
    · exact fun h => h.2
    · intro ht
      have hen := h.1 t ht
      exact ⟨⟨hen.1, hen.2.1⟩, ht⟩
  refine ⟨step', ?_, same⟩
  unfold steps
  simp only [List.mem_filter, decide_eq_true_eq]
  refine ⟨mem_consistentSubsets List.filter_sublist
    (fun a ha b hb => h.2.1 a ((same a).mp ha) b ((same b).mp hb)), ?_⟩
  have hinput : ∀ e, e ∈ stepInput variant input step ↔ e ∈ stepInput variant input step' := by
    intro e
    cases variant <;> simp only [stepInput, List.mem_append]
    all_goals first
      | exact Iff.rfl
      | exact or_congr Iff.rfl (generatedEvents_congr (fun t => (same t).symm) e)
  exact isStep_input_congr hinput (isStep_congr (fun t => (same t).symm) h)

end SC
