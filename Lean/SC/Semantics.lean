import SC.Hierarchy

namespace SC

inductive SemanticsVariant where
  | fixpoint
  | statemate
  | singleEventStatemate
  | uml
  deriving DecidableEq, Repr

/-- A transition joins all its sources and forks to all its targets.
An `event` of `none` denotes a completion. The semantics determines
when the events in `generated` become visible (Eshuis 2009, Sect. 2.2). -/
structure Transition where
  label : String
  sources : List String
  targets : List String
  event : Option String
  generated : List String
  deriving DecidableEq, Repr

def Transition.isCompletion (transition : Transition) : Prop :=
  transition.event = none

def Transition.isInternal (internalEvents : List String) (transition : Transition) : Prop :=
  ∃ event, transition.event = some event ∧ event ∈ internalEvents

instance (transition : Transition) : Decidable transition.isCompletion :=
  inferInstanceAs (Decidable (transition.event = none))

-- The scope of a transition is the innermost OR state, or the root,
-- containing all its sources and targets (Sect. 2.2; reconciled.go scope).
def transitionScope (root : State) (transition : Transition) : Option String :=
  match (transition.sources ++ transition.targets).mapM root.pathToRoot with
  | some (path :: paths) =>
      (paths.foldl commonPrefix path).reverse.find? (fun label =>
        label == root.label || root.kindOf label == some StateKind.or)
  | _ => none

def AncestrallyRelated (root : State) (left right : String) : Prop :=
  left = right ∨ IsAncestor root left right ∨ IsAncestor root right left

instance (root : State) (left right : String) : Decidable (AncestrallyRelated root left right) :=
  inferInstanceAs (Decidable (_ ∨ _))

def State.ancestrallyRelated (root : State) (left right : String) : Bool :=
  left == right || root.isAncestor left right || root.isAncestor right left

-- Consistent states can be active together.
def Consistent (root : State) (left right : String) : Prop :=
  AncestrallyRelated root left right ∨ SplitByAndAncestor root left right

instance (root : State) (left right : String) : Decidable (Consistent root left right) :=
  inferInstanceAs (Decidable (_ ∨ _))

-- Orthogonal states lie in different regions of an AND state (the
-- paper's x ⊥ y, Sect. 2.1; reconciled.go orthogonal). SplitByAndAncestor
-- alone also holds when one state is an AND ancestor of the other.
def Orthogonal (root : State) (left right : String) : Prop :=
  ¬ AncestrallyRelated root left right ∧ SplitByAndAncestor root left right

instance (root : State) (left right : String) : Decidable (Orthogonal root left right) :=
  inferInstanceAs (Decidable (_ ∧ _))

-- A set of states is consistent when each pair is ancestrally related or
-- orthogonal (Sect. 2.1; reconciled.go consistent).
def ConsistentSet (root : State) (states : List String) : Prop :=
  ∀ left ∈ states, ∀ right ∈ states, Consistent root left right

instance (root : State) (states : List String) : Decidable (ConsistentSet root states) :=
  inferInstanceAs (Decidable (∀ _ ∈ _, _))

-- Two transitions conflict when their sources can be active together and
-- their scopes are ancestrally related, so that taking one exits the
-- other's scope. Transitions whose scopes lie in different regions of an
-- AND state do not conflict (Sect. 2.2; reconciled.go conflict).
def transitionsConflict (root : State) (left right : Transition) : Prop :=
  left ≠ right ∧
    ConsistentSet root (left.sources ++ right.sources) ∧
    ∃ leftScope ∈ transitionScope root left, ∃ rightScope ∈ transitionScope root right,
      AncestrallyRelated root leftScope rightScope

instance (root : State) (left right : Transition) :
    Decidable (transitionsConflict root left right) :=
  inferInstanceAs (Decidable (_ ∧ _ ∧ _))

def State.transitionsConflictHierarchical (root : State) (left right : Transition) : Bool :=
  decide (left ≠ right) &&
    (left.sources ++ right.sources).all (fun a => (left.sources ++ right.sources).all fun b =>
      root.ancestrallyRelated a b || root.splitByAndAncestor a b) &&
    match transitionScope root left, transitionScope root right with
    | some leftScope, some rightScope => root.ancestrallyRelated leftScope rightScope
    | _, _ => false

def higherPriorityByDepth (depth : Transition -> Nat) (left right : Transition) : Prop :=
  depth left > depth right

-- For priority only, drop a source when another source is its strict
-- descendant. Otherwise {P, a} and {P, b} under parallel P can each have
-- priority over the other. Scope and conflict still use the given chart.
def Transition.withMinimalSources (t : Transition) (root : State) : Transition :=
  { t with sources := t.sources.filter fun a =>
      decide (∀ b ∈ t.sources, ¬ IsAncestor root a b) }

theorem mem_minimalSources {root : State} {t : Transition} {a : String} :
    a ∈ (t.withMinimalSources root).sources ↔
      a ∈ t.sources ∧ ∀ b ∈ t.sources, ¬ IsAncestor root a b := by
  simp only [Transition.withMinimalSources, List.mem_filter, decide_eq_true_eq]

-- The nesting test on two source lists. Each left source must lie
-- within some right source and at least one must be absent on the right.
-- Transitions with unrelated sources, such as those in different
-- orthogonal regions, are unordered (Sect. 2.2, Fig. 3; reconciled.go
-- sourcesNestedInside).
def higherPriorityBySourceNesting (root : State) (left right : Transition) : Prop :=
  (∀ inner ∈ left.sources, ∃ outer ∈ right.sources, inner = outer ∨ IsAncestor root outer inner) ∧
    ∃ inner ∈ left.sources, inner ∉ right.sources

instance (root : State) (left right : Transition) :
    Decidable (higherPriorityBySourceNesting root left right) :=
  inferInstanceAs (Decidable (_ ∧ _))

-- A transition has STATEMATE priority over another when its scope is a
-- strict ancestor of the other's (Sect. 2.2; reconciled.go higherPriority).
def higherPriorityByScope (root : State) (left right : Transition) : Prop :=
  ∃ leftScope ∈ transitionScope root left, ∃ rightScope ∈ transitionScope root right,
    IsAncestor root leftScope rightScope

instance (root : State) (left right : Transition) :
    Decidable (higherPriorityByScope root left right) :=
  inferInstanceAs (Decidable (∃ _ ∈ _, _))

def higherPriority (root : State) (variant : SemanticsVariant) (left right : Transition) : Prop :=
  match variant with
  | SemanticsVariant.fixpoint => higherPriorityByScope root left right
  | SemanticsVariant.statemate => higherPriorityByScope root left right
  | SemanticsVariant.singleEventStatemate => higherPriorityByScope root left right
  | SemanticsVariant.uml =>
      higherPriorityBySourceNesting root (left.withMinimalSources root) (right.withMinimalSources root)

instance (root : State) (variant : SemanticsVariant) (left right : Transition) :
    Decidable (higherPriority root variant left right) := by
  cases variant <;> unfold higherPriority <;> infer_instance

theorem ancestrallyRelated_symmetric
    (root : State)
    (left right : String)
    (h : AncestrallyRelated root left right) :
    AncestrallyRelated root right left := by
  rcases h with h | h | h
  · exact Or.inl h.symm
  · exact Or.inr (Or.inr h)
  · exact Or.inr (Or.inl h)

theorem consistent_symmetric
    (root : State)
    (left right : String)
    (h : Consistent root left right) :
    Consistent root right left := by
  rcases h with h | h
  · exact Or.inl (ancestrallyRelated_symmetric root left right h)
  · exact Or.inr (splitByAndAncestor_symmetric root left right h)

theorem consistentSet_append_comm
    (root : State)
    (left right : List String)
    (h : ConsistentSet root (left ++ right)) :
    ConsistentSet root (right ++ left) := by
  intro a ha b hb
  exact h a (by simp at ha ⊢; exact ha.symm) b (by simp at hb ⊢; exact hb.symm)

theorem transitionsConflict_symmetric
    (root : State)
    (left right : Transition)
    (h : transitionsConflict root left right) :
    transitionsConflict root right left := by
  rcases h with ⟨hne, hcons, leftScope, hleft, rightScope, hright, hrel⟩
  exact ⟨Ne.symm hne, consistentSet_append_comm root _ _ hcons,
    rightScope, hright, leftScope, hleft,
    ancestrallyRelated_symmetric root _ _ hrel⟩

theorem transitionsConflict_irreflexive
    (root : State)
    (transition : Transition) :
    ¬ transitionsConflict root transition transition := by
  intro h
  exact h.1 rfl

theorem higherPriorityBySourceNesting_irreflexive
    (root : State)
    (transition : Transition) :
    ¬ higherPriorityBySourceNesting root transition transition := by
  rintro ⟨_, inner, hmem, hnot⟩
  exact hnot hmem

theorem higherPriorityByDepth_transitive
    (depth : Transition -> Nat)
    (a b c : Transition)
    (hab : higherPriorityByDepth depth a b)
    (hbc : higherPriorityByDepth depth b c) :
    higherPriorityByDepth depth a c := by
  unfold higherPriorityByDepth at *
  exact Nat.lt_trans hbc hab

theorem higherPriorityByDepth_asymmetric
    (depth : Transition -> Nat)
    (left right : Transition)
    (h : higherPriorityByDepth depth left right) :
    ¬ higherPriorityByDepth depth right left := by
  unfold higherPriorityByDepth at *
  exact Nat.lt_asymm h

-- The sources of a transition form an antichain when none is an ancestor
-- of another. A join's sources lie in different regions, so they do.
def SourcesAntichain (root : State) (transition : Transition) : Prop :=
  ∀ a ∈ transition.sources, ∀ b ∈ transition.sources, ¬ IsAncestor root a b

-- Within s outer holds when s is outer or one of its descendants
-- (reconciled.go within).
def Within (root : State) (s outer : String) : Prop :=
  s = outer ∨ IsAncestor root outer s

instance (root : State) (s outer : String) : Decidable (Within root s outer) :=
  inferInstanceAs (Decidable (_ ∨ _))

theorem within_transitive
    (root : State)
    (unique : UniqueLabels root)
    {a b c : String}
    (hab : Within root a b)
    (hbc : Within root b c) :
    Within root a c := by
  rcases hab with rfl | hab
  · exact hbc
  · rcases hbc with rfl | hbc
    · exact Or.inr hab
    · exact Or.inr (isAncestor_transitive root unique c b a hbc hab)

theorem higherPriorityBySourceNesting_transitive
    (root : State)
    (unique : UniqueLabels root)
    (a b c : Transition)
    (antichain : SourcesAntichain root c)
    (hab : higherPriorityBySourceNesting root a b)
    (hbc : higherPriorityBySourceNesting root b c) :
    higherPriorityBySourceNesting root a c := by
  obtain ⟨habAll, inner, hinner, hnotB⟩ := hab
  obtain ⟨hbcAll, -⟩ := hbc
  have nested : ∀ x ∈ a.sources, ∃ z ∈ c.sources, Within root x z := by
    intro x hx
    obtain ⟨y, hy, hxy⟩ := habAll x hx
    obtain ⟨z, hz, hyz⟩ := hbcAll y hy
    exact ⟨z, hz, within_transitive root unique hxy hyz⟩
  refine ⟨nested, inner, hinner, ?_⟩
  intro hinC
  -- inner lies strictly below some b source, which lies within a c
  -- source, so that c source is a strict ancestor of inner, also in c.
  obtain ⟨y, hy, hxy⟩ := habAll inner hinner
  rcases hxy with rfl | hstrict
  · exact hnotB hy
  obtain ⟨z, hz, hyz⟩ := hbcAll y hy
  have hzx : IsAncestor root z inner := by
    rcases hyz with rfl | hyz
    · exact hstrict
    · exact isAncestor_transitive root unique z y inner hyz hstrict
  exact antichain z hz inner hinC hzx

theorem higherPriorityBySourceNesting_asymmetric
    (root : State)
    (unique : UniqueLabels root)
    (left right : Transition)
    (antichain : SourcesAntichain root left)
    (h : higherPriorityBySourceNesting root left right) :
    ¬ higherPriorityBySourceNesting root right left := by
  intro h'
  obtain ⟨hlr, inner, hinner, hnot⟩ := h
  obtain ⟨hrl, -⟩ := h'
  obtain ⟨y, hy, hxy⟩ := hlr inner hinner
  obtain ⟨z, hz, hyz⟩ := hrl y hy
  rcases hxy with rfl | hxy
  · exact hnot hy
  · rcases hyz with rfl | hyz
    · exact antichain y hz inner hinner hxy
    · exact antichain z hz inner hinner (isAncestor_transitive root unique z y inner hyz hxy)

theorem minimalSources_antichain (root : State) (t : Transition) :
    SourcesAntichain root (t.withMinimalSources root) := by
  intro a ha b hb
  exact (mem_minimalSources.mp ha).2 b (mem_minimalSources.mp hb).1

theorem SourcesAntichain.withMinimalSources_eq {root : State} {t : Transition}
    (h : SourcesAntichain root t) : t.withMinimalSources root = t := by
  unfold Transition.withMinimalSources
  rw [List.filter_eq_self.mpr (fun a ha => decide_eq_true (h a ha))]

theorem higherPriority_uml_iff {root : State} {a b : Transition}
    (ha : SourcesAntichain root a) (hb : SourcesAntichain root b) :
    higherPriority root .uml a b ↔ higherPriorityBySourceNesting root a b := by
  simp only [higherPriority, ha.withMinimalSources_eq, hb.withMinimalSources_eq]

theorem higherPriority_uml_transitive {root : State} (unique : UniqueLabels root)
    {a b c : Transition} (hab : higherPriority root .uml a b) (hbc : higherPriority root .uml b c) :
    higherPriority root .uml a c :=
  higherPriorityBySourceNesting_transitive root unique _ _ _ (minimalSources_antichain root c) hab hbc

theorem higherPriority_uml_asymmetric {root : State} (unique : UniqueLabels root)
    {a b : Transition} (h : higherPriority root .uml a b) : ¬ higherPriority root .uml b a :=
  higherPriorityBySourceNesting_asymmetric root unique _ _ (minimalSources_antichain root a) h

end SC
