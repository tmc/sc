namespace SC

/-- A leaf, a choice of one child, or a parallel composition of all children. -/
inductive StateKind where
  | basic
  | or
  | and
  deriving DecidableEq, Repr

inductive HistoryKind where
  | shallow
  | deep
  deriving DecidableEq, Repr

structure History where
  label : String
  kind : HistoryKind
  defaultTarget : String
  deriving Repr

/-- A node of the state hierarchy. Labels identify states throughout
the tree. An OR state's `defaultTarget` names one of its children.
The four execution models do not use `histories`. -/
structure State where
  label : String
  kind : StateKind
  children : List State
  defaultTarget : Option String
  histories : List History
  deriving Repr

/-- Named, single-source input syntax. Use `Chart` for execution and proofs. -/
structure Statechart where
  name : String
  root : State
  events : List String
  transitions : List (String × String × Option String × String)
  deriving Repr

def State.childLabels (state : State) : List String :=
  state.children.map State.label

def State.allLabelsWithFuel : Nat -> State -> List String
  | 0, state => [state.label]
  | fuel + 1, state =>
      state.label :: state.children.flatMap (fun child => State.allLabelsWithFuel fuel child)

mutual
-- State.size counts the states in a tree. It bounds the tree's depth, so
-- it serves as fuel for the recursive searches, and unlike sizeOf it is
-- computable.
def State.size : State -> Nat
  | ⟨_, _, children, _, _⟩ => State.sizeList children + 1

def State.sizeList : List State -> Nat
  | [] => 0
  | state :: states => State.size state + State.sizeList states
end

def State.allLabels (state : State) : List String :=
  State.allLabelsWithFuel state.size state

def State.hasOrDefault (state : State) : Prop :=
  state.kind = StateKind.or ->
    ∃ target, state.defaultTarget = some target ∧ target ∈ state.childLabels

inductive AllOrStatesHaveDefault : State -> Prop where
  | intro
      (state : State)
      (self : state.hasOrDefault)
      (children : ∀ child, child ∈ state.children -> AllOrStatesHaveDefault child) :
      AllOrStatesHaveDefault state

-- BasicLeaves holds when no basic state in the tree has children: the
-- basic states are the leaves (Eshuis 2009, Sect. 2.1). State itself
-- allows a basic state with children.
inductive BasicLeaves : State -> Prop where
  | intro (state : State) (leaf : state.kind = StateKind.basic -> state.children = [])
      (children : ∀ child, child ∈ state.children -> BasicLeaves child) : BasicLeaves state

-- HasLabel state label holds when state or one of its descendants has label.
inductive HasLabel : State -> String -> Prop where
  | self (state : State) : HasLabel state state.label
  | child (state child : State) (label : String) :
      child ∈ state.children -> HasLabel child label -> HasLabel state label

-- UniqueLabels holds when no two states in the tree share a label.
inductive UniqueLabels : State -> Prop where
  | intro
      (state : State)
      (notBelow : ∀ child, child ∈ state.children -> ¬ HasLabel child state.label)
      (disjoint : state.children.Pairwise
        (fun left right => ∀ label, HasLabel left label -> ¬ HasLabel right label))
      (children : ∀ child, child ∈ state.children -> UniqueLabels child) :
      UniqueLabels state

-- Unfolding lemmas for concrete trees: simp with these decides
-- UniqueLabels, AllOrStatesHaveDefault and BasicLeaves for a chart
-- written out in full.

theorem hasLabel_mk {label : String} {kind : StateKind} {children : List State}
    {default : Option String} {histories : List History} {l : String} :
    HasLabel ⟨label, kind, children, default, histories⟩ l ↔
      l = label ∨ ∃ c ∈ children, HasLabel c l := by
  constructor
  · intro h
    cases h with
    | self => exact Or.inl rfl
    | child _ c _ hc h => exact Or.inr ⟨c, hc, h⟩
  · rintro (rfl | ⟨c, hc, h⟩)
    · exact HasLabel.self _
    · exact HasLabel.child _ c l hc h

theorem uniqueLabels_mk {label : String} {kind : StateKind} {children : List State}
    {default : Option String} {histories : List History} :
    UniqueLabels ⟨label, kind, children, default, histories⟩ ↔
      (∀ c ∈ children, ¬ HasLabel c label) ∧
        children.Pairwise (fun a b => ∀ l, HasLabel a l -> ¬ HasLabel b l) ∧
        ∀ c ∈ children, UniqueLabels c := by
  constructor
  · intro h
    cases h with
    | intro _ h1 h2 h3 => exact ⟨h1, h2, h3⟩
  · rintro ⟨h1, h2, h3⟩
    exact UniqueLabels.intro _ h1 h2 h3

theorem allOrStatesHaveDefault_mk {label : String} {kind : StateKind} {children : List State}
    {default : Option String} {histories : List History} :
    AllOrStatesHaveDefault ⟨label, kind, children, default, histories⟩ ↔
      State.hasOrDefault ⟨label, kind, children, default, histories⟩ ∧
        ∀ c ∈ children, AllOrStatesHaveDefault c := by
  constructor
  · intro h
    cases h with
    | intro _ h1 h2 => exact ⟨h1, h2⟩
  · rintro ⟨h1, h2⟩
    exact AllOrStatesHaveDefault.intro _ h1 h2

theorem basicLeaves_mk {label : String} {kind : StateKind} {children : List State}
    {default : Option String} {histories : List History} :
    BasicLeaves ⟨label, kind, children, default, histories⟩ ↔
      (kind = StateKind.basic -> children = []) ∧ ∀ c ∈ children, BasicLeaves c := by
  constructor
  · intro h
    cases h with
    | intro _ h1 h2 => exact ⟨h1, h2⟩
  · rintro ⟨h1, h2⟩
    exact BasicLeaves.intro _ h1 h2

end SC
