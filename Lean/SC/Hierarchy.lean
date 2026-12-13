import SC.Syntax

namespace SC

def commonPrefix {α : Type} [DecidableEq α] : List α -> List α -> List α
  | [], _ => []
  | _, [] => []
  | x :: xs, y :: ys =>
      if x = y then
        x :: commonPrefix xs ys
      else
        []

def State.pathToRootWithFuel : Nat -> State -> String -> Option (List String)
  | 0, state, target =>
      if state.label = target then
        some [state.label]
      else
        none
  | fuel + 1, state, target =>
      if state.label = target then
        some [state.label]
      else
        state.children.findSome? (fun child =>
          match State.pathToRootWithFuel fuel child target with
          | some path => some (state.label :: path)
          | none => none)

def State.pathToRoot (state : State) (target : String) : Option (List String) :=
  State.pathToRootWithFuel state.size state target

def State.depthOf (root : State) (target : String) : Option Nat :=
  match root.pathToRoot target with
  | some path => some (path.length - 1)
  | none => none

def State.contains (root : State) (target : String) : Prop :=
  ∃ path, root.pathToRoot target = some path

def last? : List α -> Option α
  | [] => none
  | [x] => some x
  | _ :: xs => last? xs

def leastCommonAncestor (root : State) (left right : String) : Option String :=
  match root.pathToRoot left, root.pathToRoot right with
  | some leftPath, some rightPath => last? (commonPrefix leftPath rightPath)
  | _, _ => none

def IsAncestor (root : State) (ancestor target : String) : Prop :=
  match root.pathToRoot target with
  | some path => ancestor ∈ path ∧ ancestor ≠ target
  | none => False

instance (root : State) (ancestor target : String) :
    Decidable (IsAncestor root ancestor target) := by
  unfold IsAncestor
  split <;> infer_instance

def State.findWithFuel : Nat -> State -> String -> Option State
  | 0, root, target =>
      if root.label = target then
        some root
      else
        none
  | fuel + 1, root, target =>
      if root.label = target then
        some root
      else
        root.children.findSome? (fun child => State.findWithFuel fuel child target)

def State.find (root : State) (target : String) : Option State :=
  State.findWithFuel root.size root target

def State.kindOf (root : State) (target : String) : Option StateKind :=
  match root.find target with
  | some state => some state.kind
  | none => none

def directChildInPath : List String -> String -> Option String
  | [], _ => none
  | [_], _ => none
  | x :: y :: rest, ancestor =>
      if x = ancestor then
        some y
      else
        directChildInPath (y :: rest) ancestor

def State.directChildUnder (root : State) (ancestor target : String) : Option String :=
  match root.pathToRoot target with
  | some path => directChildInPath path ancestor
  | none => none

def SplitByAndAncestor (root : State) (left right : String) : Prop :=
  match leastCommonAncestor root left right with
  | some ancestor =>
      root.kindOf ancestor = some StateKind.and ∧
        root.directChildUnder ancestor left ≠ root.directChildUnder ancestor right
  | none => False

instance (root : State) (left right : String) :
    Decidable (SplitByAndAncestor root left right) := by
  unfold SplitByAndAncestor
  split <;> infer_instance

def State.splitByAndAncestor (root : State) (left right : String) : Bool :=
  match leastCommonAncestor root left right with
  | some ancestor =>
      root.kindOf ancestor == some StateKind.and &&
        decide (root.directChildUnder ancestor left ≠ root.directChildUnder ancestor right)
  | none => false

def State.isOrthogonal (root : State) (left right : String) : Bool :=
  root.splitByAndAncestor left right

def State.isAncestor (root : State) (ancestor target : String) : Bool :=
  match root.pathToRoot target with
  | some path => decide (ancestor ∈ path ∧ ancestor ≠ target)
  | none => false

theorem commonPrefix_self {α : Type} [DecidableEq α] (xs : List α) :
    commonPrefix xs xs = xs := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
      unfold commonPrefix
      simp [ih]

theorem commonPrefix_comm {α : Type} [DecidableEq α] (xs ys : List α) :
    commonPrefix xs ys = commonPrefix ys xs := by
  induction xs generalizing ys with
  | nil =>
      cases ys <;> rfl
  | cons x xs ih =>
      cases ys with
      | nil => rfl
      | cons y ys =>
          unfold commonPrefix
          by_cases h : x = y
          · subst y
            simp [ih ys]
          · have hyx : y ≠ x := fun hxy => h hxy.symm
            simp [h, hyx]

theorem leastCommonAncestor_comm (root : State) (left right : String) :
    leastCommonAncestor root left right = leastCommonAncestor root right left := by
  unfold leastCommonAncestor
  cases root.pathToRoot left <;> cases root.pathToRoot right <;> simp [commonPrefix_comm]

theorem pathToRoot_self (state : State) :
    state.pathToRoot state.label = some [state.label] := by
  unfold State.pathToRoot
  generalize state.size = fuel
  cases fuel <;> simp [State.pathToRootWithFuel]

theorem depthOf_root (state : State) :
    state.depthOf state.label = some 0 := by
  unfold State.depthOf
  rw [pathToRoot_self]
  simp

theorem not_ancestor_self (root : State) (label : String) :
    ¬ IsAncestor root label label := by
  unfold IsAncestor
  split
  · intro h
    exact h.right rfl
  · intro h
    exact h

theorem splitByAndAncestor_symmetric
    (root : State)
    (left right : String)
    (h : SplitByAndAncestor root left right) :
    SplitByAndAncestor root right left := by
  unfold SplitByAndAncestor at *
  rw [← leastCommonAncestor_comm root left right]
  split at h <;> rename_i hlca
  · exact ⟨h.left, fun same => h.right same.symm⟩
  · exact h

theorem splitByAndAncestor_comm
    (root : State)
    (left right : String) :
    SplitByAndAncestor root left right ↔ SplitByAndAncestor root right left := by
  constructor
  · exact splitByAndAncestor_symmetric root left right
  · exact splitByAndAncestor_symmetric root right left

theorem pathToRootWithFuel_labels :
    ∀ (fuel : Nat) (state : State) (target : String) (path : List String),
      State.pathToRootWithFuel fuel state target = some path ->
      ∀ label, label ∈ path -> HasLabel state label := by
  intro fuel
  induction fuel with
  | zero =>
      intro state target path h label hmem
      simp only [State.pathToRootWithFuel] at h
      split at h
      · cases h
        simp at hmem
        subst hmem
        exact HasLabel.self state
      · cases h
  | succ fuel ih =>
      intro state target path h label hmem
      simp only [State.pathToRootWithFuel] at h
      split at h
      · cases h
        simp at hmem
        subst hmem
        exact HasLabel.self state
      · obtain ⟨pre, child, post, hchildren, hchild, _⟩ := List.findSome?_eq_some_iff.mp h
        split at hchild
        · rename_i sub hsub
          cases hchild
          simp at hmem
          rcases hmem with hmem | hmem
          · subst hmem
            exact HasLabel.self state
          · exact HasLabel.child state child label (by simp [hchildren])
              (ih child target sub hsub label hmem)
        · cases hchild

theorem pathToRootWithFuel_mem :
    ∀ (fuel : Nat) (state : State) (target : String) (path : List String),
      State.pathToRootWithFuel fuel state target = some path -> target ∈ path := by
  intro fuel
  induction fuel with
  | zero =>
      intro state target path h
      simp only [State.pathToRootWithFuel] at h
      split at h
      · rename_i heq
        injection h with h
        subst h
        simp [heq]
      · cases h
  | succ fuel ih =>
      intro state target path h
      simp only [State.pathToRootWithFuel] at h
      split at h
      · rename_i heq
        injection h with h
        subst h
        simp [heq]
      · obtain ⟨_, child, _, _, hchild, _⟩ := List.findSome?_eq_some_iff.mp h
        split at hchild
        · rename_i sub hsub
          injection hchild with hchild
          subst hchild
          exact List.mem_cons_of_mem _ (ih child target sub hsub)
        · cases hchild

theorem pathToRootWithFuel_prefix :
    ∀ (fuel : Nat) (state : State) (target : String) (pre : List String) (label : String)
      (post : List String),
      UniqueLabels state ->
      State.pathToRootWithFuel fuel state target = some (pre ++ label :: post) ->
      State.pathToRootWithFuel fuel state label = some (pre ++ [label]) := by
  intro fuel
  induction fuel with
  | zero =>
      intro state target pre label post _ h
      simp only [State.pathToRootWithFuel] at h ⊢
      split at h
      · injection h with heq
        cases pre with
        | nil =>
            simp at heq
            obtain ⟨hl, _⟩ := heq
            subst hl
            simp
        | cons y ys => simp at heq
      · cases h
  | succ fuel ih =>
      intro state target pre label post hunique h
      cases hunique with
      | intro _ notBelow disjoint uniqueChildren =>
      simp only [State.pathToRootWithFuel] at h ⊢
      split at h
      · injection h with heq
        cases pre with
        | nil =>
            simp at heq
            obtain ⟨hl, _⟩ := heq
            subst hl
            simp
        | cons y ys => simp at heq
      · obtain ⟨before, child, after, hchildren, hchild, hbefore⟩ :=
          List.findSome?_eq_some_iff.mp h
        split at hchild
        · rename_i sub hsub
          injection hchild with heq
          cases pre with
          | nil =>
              simp at heq
              obtain ⟨hl, _⟩ := heq
              subst hl
              simp
          | cons y ys =>
              simp at heq
              obtain ⟨hy, hsub'⟩ := heq
              subst hy
              subst hsub'
              have hmemChild : child ∈ state.children := by simp [hchildren]
              have hlabelChild : HasLabel child label :=
                pathToRootWithFuel_labels fuel child target _ hsub label (by simp)
              have hne : state.label ≠ label := by
                intro heq
                exact notBelow child hmemChild (heq ▸ hlabelChild)
              have hchildPath := ih child target ys label post
                (uniqueChildren child hmemChild) hsub
              have hpairs := (List.pairwise_append.mp (hchildren ▸ disjoint)).2.2
              simp only [hne, ↓reduceIte]
              rw [hchildren, List.findSome?_append,
                (List.findSome?_eq_none_iff (l := before)).mpr ?none]
              · simp [hchildPath]
              case none =>
                intro other hother
                split
                · rename_i p hp
                  exact absurd hlabelChild (hpairs other hother child (by simp) label
                    (pathToRootWithFuel_labels fuel other label p hp label
                      (pathToRootWithFuel_mem fuel other label p hp)))
                · rfl
        · cases hchild

theorem pathToRoot_prefix
    (root : State)
    (unique : UniqueLabels root)
    {target label : String}
    {pre post : List String}
    (h : root.pathToRoot target = some (pre ++ label :: post)) :
    root.pathToRoot label = some (pre ++ [label]) :=
  pathToRootWithFuel_prefix _ root target pre label post unique h

theorem isAncestor_transitive
    (root : State)
    (unique : UniqueLabels root)
    (a b c : String)
    (hab : IsAncestor root a b)
    (hbc : IsAncestor root b c) :
    IsAncestor root a c := by
  unfold IsAncestor at *
  cases hc : root.pathToRoot c with
  | none => simp [hc] at hbc
  | some pathC =>
      simp only [hc] at hbc ⊢
      obtain ⟨hbMem, hbNe⟩ := hbc
      obtain ⟨pre, post, hsplit⟩ := List.append_of_mem hbMem
      subst hsplit
      rw [pathToRoot_prefix root unique hc] at hab
      obtain ⟨haMem, haNe⟩ := hab
      have haPre : a ∈ pre := by
        simp at haMem
        rcases haMem with h | h
        · exact h
        · exact absurd h haNe
      refine ⟨by simp [haPre], ?_⟩
      intro hac
      subst hac
      obtain ⟨r1, r2, hr⟩ := List.append_of_mem haPre
      subst hr
      have hcPath := pathToRoot_prefix root unique
        (target := a) (label := a) (pre := r1) (post := r2 ++ b :: post) (by rw [hc]; simp)
      rw [hc] at hcPath
      simp at hcPath

theorem isAncestor_asymmetric
    (root : State)
    (unique : UniqueLabels root)
    (a b : String)
    (hab : IsAncestor root a b) :
    ¬ IsAncestor root b a := by
  intro hba
  unfold IsAncestor at *
  cases hb : root.pathToRoot b with
  | none => simp [hb] at hab
  | some pathB =>
      simp only [hb] at hab
      obtain ⟨haMem, haNe⟩ := hab
      obtain ⟨pre, post, hsplit⟩ := List.append_of_mem haMem
      subst hsplit
      rw [pathToRoot_prefix root unique hb] at hba
      obtain ⟨hbMem, hbNe⟩ := hba
      have hbPre : b ∈ pre := by
        simp at hbMem
        rcases hbMem with h | h
        · exact h
        · exact absurd h hbNe
      obtain ⟨r1, r2, hr⟩ := List.append_of_mem hbPre
      subst hr
      have hbPath := pathToRoot_prefix root unique
        (target := b) (label := b) (pre := r1) (post := r2 ++ a :: post) (by rw [hb]; simp)
      rw [hb] at hbPath
      simp at hbPath

end SC
