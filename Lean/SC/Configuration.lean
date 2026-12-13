import SC.Semantics

namespace SC

-- Configurations and default completion (Eshuis 2009, Sect. 2.1).
-- A configuration is a list of state labels read as a set.

def State.parentOf (root : State) (label : String) : Option String :=
  match root.pathToRoot label with
  | some path => last? path.dropLast
  | none => none

def State.childrenOf (root : State) (label : String) : List String :=
  match root.find label with
  | some state => state.childLabels
  | none => []

def State.defaultOf (root : State) (label : String) : Option String :=
  match root.find label with
  | some state => state.defaultTarget
  | none => none

-- insertLabel inserts a label into a sorted list.
def insertLabel (label : String) : List String -> List String
  | [] => [label]
  | l :: ls => if label ≤ l then label :: l :: ls else l :: insertLabel label ls

theorem mem_insertLabel {a label : String} {labels : List String} :
    a ∈ insertLabel label labels ↔ a = label ∨ a ∈ labels := by
  induction labels with
  | nil => simp [insertLabel]
  | cons l ls ih =>
      unfold insertLabel
      split <;> simp [ih, or_left_comm]

-- normalizeLabels sorts labels and drops duplicates, so that equal sets
-- of labels are equal lists. It uses insertion sort, which unlike
-- List.mergeSort the kernel can evaluate, so decide works on concrete
-- charts.
def normalizeLabels (labels : List String) : List String :=
  labels.eraseDups.foldr insertLabel []

theorem mem_normalizeLabels {label : String} {labels : List String} :
    label ∈ normalizeLabels labels ↔ label ∈ labels := by
  unfold normalizeLabels
  rw [← List.mem_eraseDups (a := label) (l := labels)]
  generalize labels.eraseDups = l
  induction l with
  | nil => simp
  | cons x xs ih => simp [mem_insertLabel, ih]

-- A legal configuration contains the root and the parent of each of its
-- states, exactly one child of each OR state it contains and all
-- children of each AND state it contains (configuration.go
-- ValidateConfiguration). The paper defines a configuration as a maximal
-- consistent set (Sect. 2.1); legalConfiguration_statement relates the two.
def LegalConfiguration (root : State) (config : List String) : Prop :=
  (∀ s ∈ config, s ∈ root.allLabels) ∧
    root.label ∈ config ∧
    (∀ s ∈ config, ∀ parent ∈ root.parentOf s, parent ∈ config) ∧
    (∀ s ∈ config, root.kindOf s = some StateKind.or -> root.childrenOf s ≠ [] ->
      ((root.childrenOf s).filter config.contains).length = 1) ∧
    (∀ s ∈ config, root.kindOf s = some StateKind.and ->
      ∀ child ∈ root.childrenOf s, child ∈ config)

instance (root : State) (config : List String) : Decidable (LegalConfiguration root config) :=
  inferInstanceAs (Decidable (_ ∧ _ ∧ _ ∧ _ ∧ _))

-- InDefaultCompletion root states s holds when s is in dcomp(states), the
-- least set D such that
--   states ⊆ D;
--   if s ∈ D and s is not the root, then parent(s) ∈ D;
--   if s ∈ D is an AND state, then children(s) ⊆ D;
--   if s ∈ D is an OR state with no descendant in states, then
--   default(s) ∈ D.
-- The paper's last rule reads "children(s) ∩ X = ∅" (Sect. 2.1), which
-- adds a second child to an OR state whose grandchild is in X, contrary
-- to its own example dcomp({Unblocked}). Go's DefaultCompletion closes X
-- under parents before adding defaults, which is the rule used here.
inductive InDefaultCompletion (root : State) (states : List String) : String -> Prop where
  | base (s : String) : s ∈ states -> InDefaultCompletion root states s
  | parent (s p : String) :
      InDefaultCompletion root states s -> root.parentOf s = some p ->
      InDefaultCompletion root states p
  | andChild (s child : String) :
      InDefaultCompletion root states s -> root.kindOf s = some StateKind.and ->
      child ∈ root.childrenOf s -> InDefaultCompletion root states child
  | orDefault (s d : String) :
      InDefaultCompletion root states s -> root.kindOf s = some StateKind.or ->
      (∀ x ∈ states, ¬ IsAncestor root s x) -> root.defaultOf s = some d ->
      InDefaultCompletion root states d

-- State.completeWithFuel fuel state closed lists state and the states
-- below it that a default completion enters, given the parent-closed
-- set closed (configuration.go DefaultCompletion, complete).
def State.completeWithFuel : Nat -> State -> List String -> List String
  | 0, state, _ => [state.label]
  | fuel + 1, state, closed =>
      state.label ::
        match state.kind with
        | StateKind.and =>
            state.children.flatMap (fun child => State.completeWithFuel fuel child closed)
        | StateKind.or =>
            match state.children.filter (fun child => closed.contains child.label) with
            | [] =>
                match state.children.find? (fun child => some child.label == state.defaultTarget) with
                | some child => State.completeWithFuel fuel child closed
                | none => []
            | active => active.flatMap (fun child => State.completeWithFuel fuel child closed)
        | StateKind.basic => []

-- defaultCompletion root states computes dcomp(states): close states
-- under parents, then complete downward from the root. Unknown labels
-- are dropped, and a set with no known label stays empty.
def State.defaultCompletion (root : State) (states : List String) : List String :=
  match states.flatMap (fun s => (root.pathToRoot s).getD []) with
  | [] => []
  | closed => normalizeLabels (root.completeWithFuel root.size closed)

-- The initial configuration is dcomp({root}) (Sect. 3).
def State.initialConfiguration (root : State) : List String :=
  root.defaultCompletion [root.label]

-- defaultCompletion computes the least set that InDefaultCompletion
-- describes, for a tree with the hierarchy constraints of IsStatechart.
-- completeWithFuel stops at basic states, so it needs BasicLeaves.
-- Proved: HierarchyFacts.mem_defaultCompletion.
def defaultCompletion_statement : Prop :=
  ∀ (root : State) (states : List String) (s : String),
    UniqueLabels root -> AllOrStatesHaveDefault root -> BasicLeaves root ->
    (∀ x ∈ states, x ∈ root.allLabels) ->
    (s ∈ root.defaultCompletion states ↔ InDefaultCompletion root states s)

-- The paper defines configurations as maximal consistent sets (Sect.
-- 2.1). For a tree with the hierarchy constraints of IsStatechart, these
-- are the legal configurations. LegalConfiguration does not constrain
-- the children of a basic state, so it needs BasicLeaves. Proved:
-- HierarchyFacts.legalConfiguration_iff.
def legalConfiguration_statement : Prop :=
  ∀ (root : State) (config : List String),
    UniqueLabels root -> AllOrStatesHaveDefault root -> BasicLeaves root ->
    (LegalConfiguration root config ↔
      (∀ s ∈ config, s ∈ root.allLabels) ∧ ConsistentSet root config ∧
        ∀ s ∈ root.allLabels, s ∉ config -> ¬ ConsistentSet root (s :: config))

end SC
