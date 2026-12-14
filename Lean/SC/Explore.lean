import SC.Coincidence
import SC.Completeness
import SC.Legality

/-!
# Reachability under STATEMATE and single-event STATEMATE

Count one move per input arrival or transition step. Search from the initial
valuation, including the unstable valuations inside a reaction. The alphabet
restricts arrivals only. An event raised by a transition remains available
to the next step even if it is absent from the alphabet.
-/

namespace SC

private def externalNames (chart : Chart) (names : List String) : List String :=
  names.eraseDups.filter fun e => decide (e ∉ internalEvents chart)

/-- The external event names that trigger transitions. These suffice
to search for every configuration observable on an external-input run. -/
def Chart.externalTriggers (chart : Chart) : List String :=
  externalNames chart (chart.transitions.filterMap Transition.event)

namespace Explore

/-- Deliver a nonempty set of events together, or one event at a time. -/
inductive Mode where
  | statemate
  | singleEvent
  deriving DecidableEq, Repr

/-- The external-input transition system, before restricting the alphabet. -/
def Mode.system (mode : Mode) (chart : Chart) : STS Valuation :=
  match mode with
  | .statemate => statemateExternalSTS chart
  | .singleEvent => singleEventExternalSTS chart

/-- A chart, a delivery rule and the permitted external names. -/
structure Model where
  chart : Chart
  mode : Mode
  alphabet : List String

/-- A replayable move. An empty step is distinct from an arrival. -/
inductive Action where
  | arrive (events : List String)
  | fire (step : List Transition)
  deriving DecidableEq, Repr

/-- A witness, an inductive invariant, or a depth cutoff. -/
inductive Result where
  | reachable (trace : List Action)
  | unreachable (invariant : List Valuation)
  | unknown
  deriving DecidableEq, Repr

/-- Discard the evidence while keeping a cutoff distinct from a negative answer. -/
def Result.verdict : Result → Option Bool
  | .reachable _ => some true
  | .unreachable _ => some false
  | .unknown => none

namespace Model

/-- Every external trigger is in the search alphabet. Names of internal
events need never be supplied. -/
def CoversInputs (m : Model) : Prop :=
  ∀ t ∈ m.chart.transitions, ∀ e ∈ t.event, e ∉ internalEvents m.chart → e ∈ m.alphabet

instance (m : Model) : Decidable m.CoversInputs :=
  inferInstanceAs (Decidable (∀ _ ∈ _, ∀ _ ∈ _, _ → _))

theorem covers_externalTriggers {chart : Chart} {mode : Mode} :
    (Model.mk chart mode chart.externalTriggers).CoversInputs := by
  intro t ht e he out
  exact List.mem_filter.mpr ⟨List.mem_eraseDups.mpr (List.mem_filterMap.mpr ⟨t, ht, he⟩),
    decide_eq_true out⟩

def initial (m : Model) : Valuation := ⟨m.chart.initial, []⟩

/-- The original transition system with external arrivals restricted to
the given alphabet. Input lists need not be sorted or duplicate-free. -/
def Move (m : Model) (v w : Valuation) : Prop :=
  (m.mode.system m.chart).next v w ∧
  (StatemateStable m.chart v → ∀ e ∈ w.input, e ∈ m.alphabet)

/-- Reach a valuation in exactly `n` moves, including the empty execution. -/
inductive Reaches (m : Model) : Nat → Valuation → Prop where
  | start : Reaches m 0 m.initial
  | next {n : Nat} {v w : Valuation} :
      Reaches m n v → m.Move v w → Reaches m (n + 1) w

/-- An admissible external input. -/
def Batch (m : Model) (xs : List String) : Prop :=
  xs ≠ [] ∧ (m.mode = .singleEvent → xs.length = 1) ∧
    ∀ e ∈ xs, e ∈ m.alphabet ∧ e ∉ internalEvents m.chart

instance (m : Model) (xs : List String) : Decidable (m.Batch xs) :=
  inferInstanceAs (Decidable (_ ∧ _ ∧ ∀ _ ∈ _, _))

/-- Legality of the supplied move, independent of search and enumeration. -/
def Allowed (m : Model) (v : Valuation) : Action → Prop
  | .arrive xs => StatemateStable m.chart v ∧ m.Batch xs
  | .fire step => ¬ StatemateStable m.chart v ∧
      IsStep m.chart .statemate v.config v.input step

instance (m : Model) (v : Valuation) (a : Action) : Decidable (m.Allowed v a) := by
  cases a <;> unfold Allowed <;> infer_instance

/-- Compute the successor, assuming the action is allowed.
Use `replay` to check a proposed execution. -/
def after (m : Model) (v : Valuation) : Action → Valuation
  | .arrive xs => ⟨v.config, xs⟩
  | .fire step => statemateNext m.chart v step

/-- Check an execution starting at a given valuation. -/
def replayFrom (m : Model) : Valuation → List Action → Option Valuation
  | v, [] => some v
  | v, a :: rest =>
    if m.Allowed v a then m.replayFrom (m.after v a) rest else none

/-- Check the actions in order, returning the final valuation on success. -/
def replay (m : Model) (trace : List Action) : Option Valuation :=
  m.replayFrom m.initial trace

variable {m : Model} {v w : Valuation} {a : Action}

theorem move_iff : m.Move v w ↔ ∃ a, m.Allowed v a ∧ m.after v a = w := by
  unfold Move Mode.system
  constructor
  · rintro ⟨step, alphabet⟩
    have arrive {c xs : List String} (hs : StatemateStable m.chart ⟨c, []⟩)
        (ne : xs ≠ []) (one : m.mode = .singleEvent → xs.length = 1)
        (he : ∀ e ∈ xs, e ∈ m.alphabet ∧ e ∉ internalEvents m.chart) :
        ∃ a, m.Allowed ⟨c, []⟩ a ∧ m.after ⟨c, []⟩ a = ⟨c, xs⟩ :=
      ⟨.arrive xs, ⟨hs, ne, one, he⟩, rfl⟩
    cases mode : m.mode <;> rw [mode] at step <;> obtain ⟨move, external⟩ := step
    · cases move with
      | event c xs hs ne =>
        exact arrive hs ne (by simp [mode]) fun e h => ⟨alphabet hs e h, external hs e h⟩
      | step v s hu h => exact ⟨.fire s, ⟨hu, h⟩, rfl⟩
    · cases move with
      | event c x hs =>
        exact arrive hs (by simp) (fun _ => rfl) fun e h => ⟨alphabet hs e h, external hs e h⟩
      | step v s hu h => exact ⟨.fire s, ⟨hu, h⟩, rfl⟩
  · rintro ⟨a, ha, rfl⟩
    cases a with
    | arrive xs =>
      obtain ⟨c, i⟩ := v
      obtain ⟨hs, ne, one, allowed⟩ := ha
      have hi : i = [] := hs.1
      subst i
      refine ⟨?_, fun _ e h => (allowed e h).1⟩
      cases mode : m.mode
      · exact ⟨StatemateMove.event c xs hs ne, fun _ e h => (allowed e h).2⟩
      · obtain ⟨e, rfl⟩ := List.length_eq_one_iff.mp (one mode)
        exact ⟨SingleEventMove.event c e hs, fun _ x h => (allowed x h).2⟩
    | fire s =>
      obtain ⟨hu, hs⟩ := ha
      refine ⟨?_, fun h => absurd h hu⟩
      cases m.mode
      · exact ⟨StatemateMove.step v s hu hs, fun h => absurd h hu⟩
      · exact ⟨SingleEventMove.step v s hu hs, fun h => absurd h hu⟩

private theorem replayFrom_sound {trace : List Action} {n : Nat}
    (hv : m.Reaches n v) (h : m.replayFrom v trace = some w) :
    m.Reaches (n + trace.length) w := by
  induction trace generalizing v n with
  | nil =>
    cases h
    exact hv
  | cons a rest ih =>
    rw [replayFrom] at h
    split at h
    · rename_i ha
      rw [List.length_cons, show n + (rest.length + 1) = n + 1 + rest.length by omega]
      exact ih (hv.next (move_iff.mpr ⟨a, ha, rfl⟩)) h
    · contradiction

theorem replay_sound {trace : List Action} (h : m.replay trace = some v) :
    m.Reaches trace.length v := by
  simpa only [Nat.zero_add] using replayFrom_sound .start h

private theorem replayFrom_snoc {trace : List Action}
    (h : m.replayFrom v trace = some w) (ha : m.Allowed w a) :
    m.replayFrom v (trace ++ [a]) = some (m.after w a) := by
  induction trace generalizing v with
  | nil =>
    cases h
    simp only [List.nil_append, replayFrom, ha, ↓reduceIte]
  | cons b rest ih =>
    simp only [List.cons_append, replayFrom] at h ⊢
    split at h
    · rename_i hb
      rw [ite_eq_left hb]
      exact ih h
    · contradiction

/-- Every finite execution can be replayed, including arrivals with
unsorted or repeated event names. -/
theorem reaches_iff {n : Nat} :
    m.Reaches n v ↔ ∃ trace, trace.length = n ∧ m.replay trace = some v := by
  constructor
  · intro h
    induction h with
    | start => exact ⟨[], rfl, rfl⟩
    | next _ step ih =>
      obtain ⟨t, rfl, path⟩ := ih
      obtain ⟨a, ha, rfl⟩ := move_iff.mp step
      exact ⟨t ++ [a], by simp, replayFrom_snoc path ha⟩
  · rintro ⟨_, rfl, path⟩
    exact replay_sound path

-- Arrival choices are subsets, not permutations. Restrict the alphabet
-- before taking subsets, especially in single-event mode.
private def subsets : List String → List (List String)
  | [] => [[]]
  | x :: xs =>
    let rest := subsets xs
    rest ++ rest.map (x :: ·)

private theorem mem_subsets {xs ys : List String} :
    xs ∈ subsets ys ↔ xs.Sublist ys := by
  constructor
  · induction ys generalizing xs with
    | nil => simp only [subsets, List.mem_singleton, List.sublist_nil, imp_self]
    | cons y ys ih =>
      intro h
      simp only [subsets, List.mem_append, List.mem_map] at h
      rcases h with h | ⟨s, hs, rfl⟩
      · exact .cons y (ih h)
      · exact .cons_cons y (ih hs)
  · intro h
    induction h with
    | slnil => exact List.mem_cons_self
    | cons x _ ih => exact List.mem_append_left _ ih
    | cons_cons x _ ih => exact List.mem_append_right _ (List.mem_map_of_mem ih)

private def external (m : Model) : List String :=
  externalNames m.chart m.alphabet

private theorem mem_external {e : String} :
    e ∈ m.external ↔ e ∈ m.alphabet ∧ e ∉ internalEvents m.chart := by
  simp only [external, externalNames, List.mem_filter, List.mem_eraseDups, decide_eq_true_eq]

private def batches (m : Model) : List (List String) :=
  match m.mode with
  | .statemate => ((subsets m.external).filter fun xs => decide (xs ≠ [])).map normalizeLabels
  | .singleEvent => m.external.map fun e => [e]

private theorem batches_sound {xs} (h : xs ∈ m.batches) : m.Batch xs := by
  unfold batches at h
  cases mode : m.mode <;> rw [mode] at h
  · obtain ⟨ys, hys, rfl⟩ := List.mem_map.mp h
    obtain ⟨sub, ne⟩ := List.mem_filter.mp hys
    obtain ⟨e, he⟩ := List.exists_mem_of_ne_nil ys (of_decide_eq_true ne)
    exact ⟨List.ne_nil_of_mem (mem_normalizeLabels.mpr he), by simp [mode],
      fun _ hx => mem_external.mp ((mem_subsets.mp sub).subset (mem_normalizeLabels.mp hx))⟩
  · obtain ⟨e, he, rfl⟩ := List.mem_map.mp h
    exact ⟨by simp, fun _ => rfl, fun _ hx => List.mem_singleton.mp hx ▸ mem_external.mp he⟩

private theorem batches_complete {xs} (h : m.Batch xs) : normalizeLabels xs ∈ m.batches := by
  obtain ⟨ne, one, allowed⟩ := h
  unfold batches
  cases mode : m.mode
  · let ys := m.external.filter xs.contains
    have same : ∀ e, e ∈ ys ↔ e ∈ xs := by
      intro e
      rw [List.mem_filter, List.contains_iff_mem]
      exact ⟨And.right, fun he => ⟨mem_external.mpr (allowed e he), he⟩⟩
    obtain ⟨e, he⟩ := List.exists_mem_of_ne_nil _ ne
    exact List.mem_map.mpr ⟨ys, List.mem_filter.mpr ⟨mem_subsets.mpr List.filter_sublist,
      decide_eq_true (List.ne_nil_of_mem ((same e).mpr he))⟩, normalizeLabels_congr same⟩
  · obtain ⟨e, rfl⟩ := List.length_eq_one_iff.mp (one mode)
    exact List.mem_map.mpr ⟨e, mem_external.mpr (allowed e List.mem_cons_self), rfl⟩

private def actions (m : Model) (v : Valuation) : List Action :=
  if StatemateStable m.chart v then m.batches.map Action.arrive
  else (steps m.chart .statemate v.config v.input).map Action.fire

-- The initial configuration and nextConfig already fix the order of
-- state names. Only input arriving from the environment needs sorting.
private def key (v : Valuation) : Valuation := ⟨v.config, normalizeLabels v.input⟩

private theorem actions_sound (h : a ∈ m.actions v) : m.Allowed v a := by
  unfold actions at h
  split at h
  · rename_i hs
    obtain ⟨xs, hx, rfl⟩ := List.mem_map.mp h
    exact ⟨hs, batches_sound hx⟩
  · rename_i hu
    obtain ⟨s, hs, rfl⟩ := List.mem_map.mp h
    exact ⟨hu, steps_sound hs⟩

private theorem after_normal (h : a ∈ m.actions v) :
    normalizeLabels (m.after v a).input = (m.after v a).input := by
  unfold actions at h
  split at h
  · obtain ⟨xs, hx, rfl⟩ := List.mem_map.mp h
    unfold batches at hx
    split at hx <;> obtain ⟨_, _, rfl⟩ := List.mem_map.mp hx
    · exact normalizeLabels_idem _
    · rfl
  · obtain ⟨_, _, rfl⟩ := List.mem_map.mp h
    exact normalizeLabels_idem _

private theorem actions_complete (h : m.Move v w) :
    ∃ a ∈ m.actions (key v), m.after (key v) a = key w := by
  obtain ⟨a, ha, rfl⟩ := move_iff.mp h
  have stable : StatemateStable m.chart (key v) ↔ StatemateStable m.chart v := by
    simp only [StatemateStable, key, List.eq_nil_iff_forall_not_mem, mem_normalizeLabels]
  unfold actions
  cases a with
  | arrive xs =>
    rw [ite_eq_left (stable.mpr ha.1)]
    exact ⟨_, List.mem_map_of_mem (batches_complete ha.2), rfl⟩
  | fire s =>
    rw [ite_eq_right (fun h => ha.1 (stable.mp h))]
    have step : IsStep m.chart .statemate v.config (normalizeLabels v.input) s :=
      isStep_input_congr (fun _ => mem_normalizeLabels.symm) ha.2
    obtain ⟨t, ht, _, next, gen⟩ := steps_complete_eq (input := normalizeLabels v.input) step
    refine ⟨.fire t, List.mem_map_of_mem ht, ?_⟩
    have norm : normalizeLabels (generatedEvents s) = generatedEvents s :=
      normalizeLabels_idem _
    simp only [key, after, statemateNext, next, gen, norm]

/-- A finite inductive invariant. Check the initial state, exclusion of
the goal and closure under every possible successor of every member. -/
def Closed (m : Model) (goal : List String → Bool) (vs : List Valuation) : Prop :=
  m.initial ∈ vs ∧ ∀ v ∈ vs, goal v.config = false ∧
    ∀ a ∈ m.actions v, m.after v a ∈ vs

instance (m : Model) (goal : List String → Bool) (vs : List Valuation) :
    Decidable (m.Closed goal vs) :=
  inferInstanceAs (Decidable (_ ∧ ∀ _ ∈ _, _))

/-- The goal holds at some valuation after exactly `n` moves. -/
def Hits (m : Model) (goal : List String → Bool) (n : Nat) : Prop :=
  ∃ v, m.Reaches n v ∧ goal v.config = true

/-- Some finite execution activates the named state. -/
def Activates (m : Model) (state : String) : Prop :=
  ∃ n v, m.Reaches n v ∧ state ∈ v.config

variable {goal : List String → Bool} {vs : List Valuation} {n : Nat}

/-- The invariant contains each reachable valuation with input sorted and deduplicated. -/
theorem Closed.contains (closed : m.Closed goal vs) (h : m.Reaches n v) :
    (⟨v.config, normalizeLabels v.input⟩ : Valuation) ∈ vs := by
  change key v ∈ vs
  induction h with
  | start => exact closed.1
  | next _ step ih =>
    obtain ⟨a, ha, eq⟩ := actions_complete step
    exact eq ▸ (closed.2 _ ih).2 a ha

/-- A checked invariant excludes the goal at every finite depth. -/
theorem Closed.excludes (closed : m.Closed goal vs) (n : Nat) : ¬ m.Hits goal n := by
  rintro ⟨v, h, hit⟩
  exact Bool.eq_false_iff.mp (closed.2 _ (closed.contains h)).1 hit

-- Keep paths in reverse order so all children share their parent's path.
private structure Node where
  here : Valuation
  back : List Action

private def fresh : List Valuation → List Node → List Node
  | _, [] => []
  | seen, x :: xs =>
    if x.here ∈ seen then fresh seen xs
    else x :: fresh (x.here :: seen) xs

private def successors (m : Model) (x : Node) : List Node :=
  (m.actions x.here).map fun a => ⟨m.after x.here a, a :: x.back⟩

private structure Layer where
  past : List Valuation
  frontier : List Node

private def Layer.seen (l : Layer) := l.frontier.map Node.here ++ l.past

private def advance (m : Model) (l : Layer) : Layer :=
  ⟨l.seen, fresh l.seen (l.frontier.flatMap m.successors)⟩

private def loop (m : Model) (goal : List String → Bool) (depth : Nat) (l : Layer) : Result :=
  if l.frontier.isEmpty then .unreachable l.past
  else match l.frontier.find? (fun x => goal x.here.config) with
    | some x => .reachable x.back.reverse
    | none => match depth with
      | 0 => .unknown
      | d + 1 => m.loop goal d (m.advance l)

/-- Search by increasing move count, testing depth zero through `maxDepth`
inclusive. The frontier must be exhausted before reporting unreachability. -/
def search (m : Model) (goal : List String → Bool) (maxDepth : Nat := defaultFuel) : Result :=
  m.loop goal maxDepth ⟨[], [⟨m.initial, []⟩]⟩

-- The first path to each new valuation suffices. Keep the node itself
-- for replay, but compare just its valuation when checking for duplicates.
private theorem fresh_subset {seen : List Valuation} {xs : List Node} :
    fresh seen xs ⊆ xs := by
  induction xs generalizing seen with
  | nil => exact fun _ h => h
  | cons x xs ih =>
    intro y hy
    rw [fresh] at hy
    split at hy
    · exact List.mem_cons_of_mem _ (ih hy)
    · rcases List.mem_cons.mp hy with rfl | h
      · exact List.mem_cons_self
      · exact List.mem_cons_of_mem _ (ih h)

private theorem fresh_cover {xs : List Node} {x : Node} (seen : List Valuation) (hx : x ∈ xs) :
    x.here ∈ (fresh seen xs).map Node.here ++ seen := by
  induction xs generalizing seen with
  | nil => contradiction
  | cons y ys ih =>
    rw [fresh]
    split
    · rename_i hy
      rcases List.mem_cons.mp hx with rfl | h
      · exact List.mem_append_right _ hy
      · exact ih seen h
    · rw [List.map_cons, List.cons_append]
      rcases List.mem_cons.mp hx with rfl | h
      · exact List.mem_cons_self
      · exact List.perm_middle.mem_iff.mp (ih (y.here :: seen) h)

private theorem fresh_nodup {seen : List Valuation} (xs : List Node) (h : seen.Nodup) :
    ((fresh seen xs).map Node.here ++ seen).Nodup := by
  induction xs generalizing seen with
  | nil => exact h
  | cons x xs ih =>
    rw [fresh]
    split
    · exact ih h
    · rename_i hx
      exact (ih (List.nodup_cons.mpr ⟨hx, h⟩)).perm List.perm_middle

-- At depth d, past contains the valuations expanded at earlier depths.
-- All their outgoing edges stay in seen. Every frontier entry carries
-- an actual d-move path. The last two fields bound the number of layers.
private structure Good (m : Model) (goal : List String → Bool) (d : Nat) (l : Layer) : Prop where
  start : m.initial ∈ l.seen
  closed : ∀ v ∈ l.past, ∀ a ∈ m.actions v, m.after v a ∈ l.seen
  miss : ∀ v ∈ l.past, goal v.config = false
  covered : ∀ {k v}, k < d → m.Reaches k v → key v ∈ l.past
  paths : ∀ x ∈ l.frontier, x.back.length = d ∧ m.replay x.back.reverse = some x.here
  normal : ∀ v ∈ l.seen, normalizeLabels v.input = v.input
  known : ∀ v ∈ l.past, ∃ k, m.Reaches k v
  unique : l.seen.Nodup
  count : d ≤ l.past.length

variable {d : Nat} {l : Layer}

private theorem Good.covers (g : Good m goal d l) (le : n ≤ d) (h : m.Reaches n v) :
    key v ∈ l.seen := by
  cases h with
  | start => exact g.start
  | next prev step =>
    obtain ⟨a, ha, eq⟩ := actions_complete step
    exact eq ▸ g.closed _ (g.covered le prev) a ha

private theorem Good.reached (g : Good m goal d l) (v : Valuation) (hv : v ∈ l.seen) :
    ∃ k, m.Reaches k v := by
  rcases List.mem_append.mp hv with h | h
  · obtain ⟨x, hx, rfl⟩ := List.mem_map.mp h
    exact ⟨_, replay_sound (g.paths x hx).2⟩
  · exact g.known v h

private theorem Good.growth (g : Good m goal d l) (ne : l.frontier ≠ []) :
    d < l.seen.length := by
  rw [Layer.seen, List.length_append, List.length_map]
  have count := g.count
  have nonempty := List.length_pos_iff.mpr ne
  omega

private theorem Good.next (g : Good m goal d l) (ne : l.frontier ≠ [])
    (miss : ∀ x ∈ l.frontier, ¬ goal x.here.config = true) :
    Good m goal (d + 1) (m.advance l) := by
  refine ⟨List.mem_append_right _ g.start, ?_, ?_, fun h => g.covers (by omega), ?_,
    ?_, g.reached, fresh_nodup _ g.unique, g.growth ne⟩
  · intro v hv a ha
    rcases List.mem_append.mp hv with h | h
    · obtain ⟨x, hx, rfl⟩ := List.mem_map.mp h
      exact fresh_cover (x := ⟨_, a :: x.back⟩) l.seen
        (List.mem_flatMap.mpr ⟨x, hx, List.mem_map.mpr ⟨a, ha, rfl⟩⟩)
    · exact List.mem_append_right _ (g.closed v h a ha)
  · intro v hv
    rcases List.mem_append.mp hv with h | h
    · obtain ⟨x, hx, rfl⟩ := List.mem_map.mp h
      exact Bool.eq_false_iff.mpr (miss _ hx)
    · exact g.miss v h
  · intro y hy
    obtain ⟨x, hx, h⟩ := List.mem_flatMap.mp (fresh_subset hy)
    obtain ⟨a, ha, rfl⟩ := List.mem_map.mp h
    obtain ⟨len, path⟩ := g.paths x hx
    simp only [List.length_cons, len, List.reverse_cons, replay, true_and]
    exact replayFrom_snoc path (actions_sound ha)
  · intro v hv
    rcases List.mem_append.mp hv with h | h
    · obtain ⟨y, hy, rfl⟩ := List.mem_map.mp h
      obtain ⟨x, _, h⟩ := List.mem_flatMap.mp (fresh_subset hy)
      obtain ⟨a, ha, rfl⟩ := List.mem_map.mp h
      exact after_normal ha
    · exact g.normal _ h

private def Correct (m : Model) (goal : List String → Bool) (limit : Nat) : Result → Prop
  | .reachable trace =>
    (∃ v, m.replay trace = some v ∧ goal v.config = true) ∧
      trace.length ≤ limit ∧ ∀ n, m.Hits goal n → trace.length ≤ n
  | .unreachable states =>
    m.Closed goal states ∧ ∀ v ∈ states, ∃ k, m.Reaches k v
  | .unknown =>
    (∀ n ≤ limit, ¬ m.Hits goal n) ∧
      ∃ states : List Valuation, states.Nodup ∧ limit < states.length ∧
        (∀ v ∈ states, normalizeLabels v.input = v.input) ∧
        ∀ v ∈ states, ∃ k, m.Reaches k v

private theorem Good.exhausted (g : Good m goal d l) (empty : l.frontier = []) (limit : Nat) :
    m.Correct goal limit (.unreachable l.past) := by
  have eq : l.seen = l.past := by rw [Layer.seen, empty, List.map_nil, List.nil_append]
  exact ⟨⟨eq ▸ g.start, fun v hv => ⟨g.miss v hv, fun a ha => eq ▸ g.closed v hv a ha⟩⟩, g.known⟩

private theorem Good.found (g : Good m goal d l) {x : Node}
    (h : l.frontier.find? (fun y => goal y.here.config) = some x) (fuel : Nat) :
    m.Correct goal (d + fuel) (.reachable x.back.reverse) := by
  obtain ⟨len, path⟩ := g.paths x (List.mem_of_find?_eq_some h)
  have eq : x.back.reverse.length = d := List.length_reverse.trans len
  have hit := List.find?_some h
  refine ⟨⟨_, path, hit⟩, by omega, ?_⟩
  rintro k ⟨v, hv, hit⟩
  by_cases lt : k < d
  · exact absurd hit (Bool.eq_false_iff.mp (g.miss (key v) (g.covered lt hv)))
  · omega

private theorem Good.cutoff (g : Good m goal d l) (ne : l.frontier ≠ [])
    (miss : ∀ x ∈ l.frontier, ¬ goal x.here.config = true) :
    m.Correct goal d .unknown := by
  refine ⟨?_, l.seen, g.unique, g.growth ne, g.normal, g.reached⟩
  rintro k le ⟨v, hv, hit⟩
  exact Bool.eq_false_iff.mp ((g.next ne miss).miss _ (g.covers le hv)) hit

private theorem loop_correct (fuel : Nat) {d : Nat} {l : Layer} (g : Good m goal d l) :
    m.Correct goal (d + fuel) (m.loop goal fuel l) := by
  rw [loop.eq_def]
  split
  · rename_i empty
    exact g.exhausted (List.isEmpty_iff.mp empty) _
  · rename_i nonempty
    have ne : l.frontier ≠ [] := fun h => nonempty (List.isEmpty_iff.mpr h)
    split
    · rename_i hit
      exact g.found hit _
    · rename_i none
      have miss := List.find?_eq_none.mp none
      cases fuel with
      | zero => exact g.cutoff ne miss
      | succ fuel =>
        rw [show d + (fuel + 1) = d + 1 + fuel by omega]
        exact loop_correct fuel (g.next ne miss)

private theorem search_correct (m : Model) (goal : List String → Bool) (limit : Nat) :
    m.Correct goal limit (m.search goal limit) := by
  have init : Good m goal 0 ⟨[], [⟨m.initial, []⟩]⟩ := by
    refine ⟨List.mem_cons_self, by simp, by simp, ?_, ?_, ?_, by simp, ?_, Nat.le_refl 0⟩
    · intro n _ lt
      omega
    · intro x hx
      obtain rfl := List.mem_singleton.mp hx
      exact ⟨rfl, rfl⟩
    · intro v hv
      obtain rfl := List.mem_singleton.mp hv
      rfl
    · exact List.nodup_cons.mpr ⟨List.not_mem_nil, List.nodup_nil⟩
  simpa only [Nat.zero_add, search] using loop_correct limit init

variable {limit : Nat} {trace : List Action}

/-- The returned trace replays, fits the budget, and is at least as short
as every execution reaching the goal in the original transition system. -/
theorem search_reachable (h : m.search goal limit = .reachable trace) :
    (∃ v, m.replay trace = some v ∧ goal v.config = true) ∧
      trace.length ≤ limit ∧ ∀ n, m.Hits goal n → trace.length ≤ n := by
  have spec := search_correct m goal limit
  rw [h] at spec
  exact spec

/-- The reported set is closed, excludes the goal and contains only
reachable valuations. Its closure can be checked independently. -/
theorem search_unreachable (h : m.search goal limit = .unreachable vs) :
    m.Closed goal vs ∧ ∀ v ∈ vs, ∃ k, m.Reaches k v := by
  have spec := search_correct m goal limit
  rw [h] at spec
  exact spec

/-- A cutoff excludes hits only through the requested depth. -/
theorem search_unknown (h : m.search goal limit = .unknown) :
    ∀ n ≤ limit, ¬ m.Hits goal n := by
  have spec := search_correct m goal limit
  rw [h] at spec
  exact spec.1

/-- Every execution hitting the goal within the budget produces a witness. -/
theorem search_iff :
    (∃ trace, m.search goal limit = .reachable trace) ↔ ∃ n ≤ limit, m.Hits goal n := by
  constructor
  · rintro ⟨trace, h⟩
    obtain ⟨⟨v, path, hit⟩, le, _⟩ := search_reachable h
    exact ⟨_, le, v, replay_sound path, hit⟩
  · rintro ⟨n, le, hit⟩
    cases h : m.search goal limit with
    | reachable t => exact ⟨t, rfl⟩
    | unreachable _ => exact absurd hit ((search_unreachable h).1.excludes n)
    | unknown => exact absurd hit (search_unknown h n le)

/-- A definite answer decides reachability at any depth. -/
theorem search_verdict {b : Bool} (h : (m.search goal limit).verdict = some b) :
    (∃ n, m.Hits goal n) ↔ b = true := by
  cases eq : m.search goal limit <;> rw [eq] at h
  · cases h
    obtain ⟨v, path, hit⟩ := (search_reachable eq).1
    exact ⟨fun _ => rfl, fun _ => ⟨_, v, replay_sound path, hit⟩⟩
  · cases h
    exact ⟨fun ⟨k, hit⟩ => absurd hit ((search_unreachable eq).1.excludes k),
      fun h => by contradiction⟩
  · contradiction

-- Count normalized valuations without constructing them during search.
-- Each state can be active or inactive. Each event can be present or
-- absent. Most such combinations need never be visited.
private def events (m : Model) := (m.alphabet ++ internalEvents m.chart).eraseDups

/-- A sufficient search depth for any well-formed chart. This is a
worst-case bound. Search stops as soon as it exhausts the frontier. -/
def bound (m : Model) : Nat :=
  2 ^ (m.chart.root.allLabels.length + m.events.length)

private theorem reachable_labels (sc : IsStatechart m.chart) (h : m.Reaches n v) :
    LegalConfiguration m.chart.root v.config ∧ normalizeLabels v.config = v.config ∧
      v.input ⊆ m.events := by
  induction h with
  | start =>
    exact ⟨legal_initialConfiguration sc.unique sc.orDefaults sc.leaves,
      normalized_initialConfiguration _, fun _ h => absurd h List.not_mem_nil⟩
  | next _ hm ih =>
    obtain ⟨a, ha, rfl⟩ := move_iff.mp hm
    cases a with
    | arrive xs =>
      exact ⟨ih.1, ih.2.1, fun e he =>
        List.mem_eraseDups.mpr (List.mem_append_left _ (ha.2.2.2 e he).1)⟩
    | fire s =>
      refine ⟨legal_nextConfig_of_isStep sc ih.1 ha.2, normalized_nextConfig .., ?_⟩
      intro e he
      obtain ⟨t, ht, hgen⟩ := mem_generatedEvents.mp he
      exact List.mem_eraseDups.mpr (List.mem_append_right _
        (List.mem_flatMap.mpr ⟨t, (ha.2.1 t ht).1, hgen⟩))

theorem Reaches.legal (h : m.Reaches n v) (sc : IsStatechart m.chart) :
    LegalConfiguration m.chart.root v.config ∧ normalizeLabels v.config = v.config :=
  ⟨(reachable_labels sc h).1, (reachable_labels sc h).2.1⟩

private theorem length_subsets (xs : List String) : (subsets xs).length = 2 ^ xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [subsets, List.length_append, List.length_map, ih, List.length_cons, Nat.pow_succ, Nat.mul_two]

private theorem mem_sets {xs ys : List String} (normal : normalizeLabels xs = xs)
    (sub : xs ⊆ ys) : xs ∈ (subsets ys).map normalizeLabels := by
  refine List.mem_map.mpr ⟨ys.filter xs.contains, mem_subsets.mpr List.filter_sublist, ?_⟩
  refine Eq.trans (normalizeLabels_congr fun x => ?_) normal
  rw [List.mem_filter, List.contains_iff_mem]
  exact ⟨And.right, fun hx => ⟨sub hx, hx⟩⟩

private theorem length_pairs (cs es : List (List String)) :
    (cs.flatMap fun c => es.map (Valuation.mk c)).length = cs.length * es.length := by
  induction cs with
  | nil => simp only [List.flatMap_nil, List.length_nil, Nat.zero_mul]
  | cons c cs ih =>
    rw [List.flatMap_cons, List.length_append, List.length_map, ih, List.length_cons,
      Nat.succ_mul, Nat.add_comm]

/-- A cutoff is impossible at or above the finite bound. The proof uses
the distinct valuations discovered so far, including pending inputs. -/
theorem search_complete (sc : IsStatechart m.chart) (le : m.bound ≤ limit) :
    m.search goal limit ≠ .unknown := by
  intro h
  have spec := search_correct m goal limit
  rw [h] at spec
  obtain ⟨states, unique, large, normal, reached⟩ := spec.2
  let configs := (subsets m.chart.root.allLabels).map normalizeLabels
  let inputs := (subsets m.events).map normalizeLabels
  have sub : states ⊆ configs.flatMap (fun c => inputs.map (Valuation.mk c)) := by
    intro v hv
    obtain ⟨k, hk⟩ := reached v hv
    obtain ⟨legal, eq, events⟩ := reachable_labels sc hk
    exact List.mem_flatMap.mpr ⟨v.config, mem_sets eq (fun {_} => legal.1 _),
      List.mem_map.mpr ⟨v.input, mem_sets (normal v hv) events, rfl⟩⟩
  have small := unique.length_le_of_subset sub
  rw [length_pairs, List.length_map, List.length_map, length_subsets, length_subsets,
    ← Nat.pow_add] at small
  exact Nat.not_lt.mpr (Nat.le_trans small le) large

end Model
end Explore

/-- Find a shortest execution that activates `target`, or certify that
none exists for this alphabet. `unknown` means the depth bound was reached. -/
def explore (chart : Chart) (mode : Explore.Mode) (alphabet : List String) (target : String)
    (maxDepth : Nat := defaultFuel) : Explore.Result :=
  (Explore.Model.mk chart mode alphabet).search (·.contains target) maxDepth

/-- Use a definite answer as a proof about the original transition system. -/
theorem explore_iff {chart : Chart} {mode : Explore.Mode} {alphabet : List String}
    {target : String} {maxDepth : Nat} {b : Bool}
    (h : (explore chart mode alphabet target maxDepth).verdict = some b) :
    (Explore.Model.mk chart mode alphabet).Activates target ↔ b = true := by
  unfold explore at h
  simpa only [Explore.Model.Hits, Explore.Model.Activates, List.contains_iff_mem] using
    Explore.Model.search_verdict h

end SC
