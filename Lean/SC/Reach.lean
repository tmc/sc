namespace SC

-- Several relations in Eshuis 2009 are transitive closures over the
-- finite set of transitions: t ≫+ t' (Sect. 4.1), cycles of completion
-- transitions (C7) and makesRelevant (C12). reachWithin bounds the
-- search so that they are decidable, and transGen_iff_reachable shows
-- the bound loses nothing.

-- reachWithin r nodes n a b holds when b is reachable from a in at most
-- n + 1 r-steps through nodes.
def reachWithin {α : Type} (r : α -> α -> Bool) (nodes : List α) : Nat -> α -> α -> Bool
  | 0, a, b => r a b
  | n + 1, a, b =>
      reachWithin r nodes n a b || nodes.any (fun c => reachWithin r nodes n a c && r c b)

-- Keep both the predicate (the final target need not be in nodes) and
-- its restriction to nodes. Only the latter supplies intermediate vertices.
private def row {α : Type} (r : α -> α -> Bool) (nodes : List α) (a : α) :
    Nat -> (α -> Bool) × List α
  | 0 => (r a, nodes.filter (r a))
  | n + 1 =>
    let (prev, seen) := row r nodes a n
    let next := fun b => prev b || seen.any (fun c => r c b)
    (next, nodes.filter next)

private theorem row_eq {α : Type} (r : α -> α -> Bool) (nodes : List α) (a : α)
    (n : Nat) : row r nodes a n =
      (reachWithin r nodes n a, nodes.filter (reachWithin r nodes n a)) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [row, ih]
    have h : reachWithin r nodes (n + 1) a = fun b =>
        reachWithin r nodes n a b ||
          (nodes.filter (reachWithin r nodes n a)).any (fun c => r c b) := by
      funext b
      rw [reachWithin, List.any_filter]
    rw [h]

def reachable {α : Type} (r : α -> α -> Bool) (nodes : List α) (a b : α) : Bool :=
  (row r nodes a nodes.length).1 b

section
variable {α : Type} (r : α -> α -> Bool) (nodes : List α)

theorem reachWithin_sound :
    ∀ (n : Nat) (a b : α), reachWithin r nodes n a b = true ->
      Relation.TransGen (fun x y => r x y = true) a b := by
  intro n
  induction n with
  | zero =>
      intro a b h
      exact Relation.TransGen.single h
  | succ n ih =>
      intro a b h
      simp only [reachWithin, Bool.or_eq_true, List.any_eq_true, Bool.and_eq_true] at h
      rcases h with h | ⟨c, _, hac, hcb⟩
      · exact ih a b h
      · exact Relation.TransGen.tail (ih a c hac) hcb

theorem reachWithin_succ {n : Nat} {a b : α} (h : reachWithin r nodes n a b = true) :
    reachWithin r nodes (n + 1) a b = true := by
  simp [reachWithin, h]

theorem reachWithin_mono {n m : Nat} {a b : α} (hle : n ≤ m)
    (h : reachWithin r nodes n a b = true) :
    reachWithin r nodes m a b = true := by
  induction hle with
  | refl => exact h
  | step _ ih => exact reachWithin_succ r nodes ih

-- Stable n a holds when a further step reaches nothing new.
private def Stable (n : Nat) (a : α) : Prop :=
  ∀ b, reachWithin r nodes (n + 1) a b = true -> reachWithin r nodes n a b = true

private theorem stable_succ {n : Nat} {a : α} (h : Stable r nodes n a) :
    Stable r nodes (n + 1) a := by
  intro b hb
  rw [reachWithin] at hb
  simp only [Bool.or_eq_true, List.any_eq_true, Bool.and_eq_true] at hb
  rcases hb with hb | ⟨c, hc, hac, hcb⟩
  · exact hb
  · rw [reachWithin]
    simp only [Bool.or_eq_true, List.any_eq_true, Bool.and_eq_true]
    exact Or.inr ⟨c, hc, h c hac, hcb⟩

private theorem stable_add {n : Nat} {a : α} (h : Stable r nodes n a) :
    ∀ j b, reachWithin r nodes (n + j) a b = true -> reachWithin r nodes n a b = true := by
  have hs : ∀ j, Stable r nodes (n + j) a := by
    intro j
    induction j with
    | zero => exact h
    | succ j ih => exact stable_succ r nodes ih
  intro j
  induction j with
  | zero => intro b hb; exact hb
  | succ j ih =>
      intro b hb
      exact ih b (hs j b hb)

theorem filter_length_le {l : List α} {p q : α -> Bool}
    (h : ∀ x ∈ l, p x = true -> q x = true) :
    (l.filter p).length ≤ (l.filter q).length := by
  induction l with
  | nil => simp
  | cons x xs ih =>
      have ih := ih (fun y hy => h y (by simp [hy]))
      have hx := h x (by simp)
      by_cases hp : p x = true
      · simp [hp, hx hp, ih]
      · by_cases hq : q x = true
        · simp [hp, hq]; omega
        · simp [hp, hq, ih]

theorem filter_length_lt {l : List α} {p q : α -> Bool}
    (h : ∀ x ∈ l, p x = true -> q x = true)
    (w : ∃ x ∈ l, q x = true ∧ p x = false) :
    (l.filter p).length < (l.filter q).length := by
  induction l with
  | nil => simp at w
  | cons x xs ih =>
      have hle := filter_length_le (l := xs) (fun y hy => h y (by simp [hy]))
      have hx := h x (by simp)
      obtain ⟨y, hy, hqy, hpy⟩ := w
      rcases List.mem_cons.mp hy with rfl | hy
      · simp [hqy, hpy]; omega
      · have ih := ih (fun z hz => h z (by simp [hz])) ⟨y, hy, hqy, hpy⟩
        by_cases hp : p x = true
        · simp [hp, hx hp, ih]
        · by_cases hq : q x = true
          · simp [hp, hq]; omega
          · simp [hp, hq, ih]

variable (closed : ∀ x y, r x y = true -> y ∈ nodes)
include closed

theorem reachWithin_mem :
    ∀ (n : Nat) (a b : α), reachWithin r nodes n a b = true -> b ∈ nodes := by
  intro n a b h
  induction (reachWithin_sound r nodes n a b h) with
  | single hab => exact closed _ _ hab
  | tail _ hcb => exact closed _ _ hcb

theorem transGen_reachWithin {a b : α}
    (h : Relation.TransGen (fun x y => r x y = true) a b) :
    ∃ n, reachWithin r nodes n a b = true := by
  induction h with
  | single hab => exact ⟨0, hab⟩
  | @tail c d hac hcd ih =>
      obtain ⟨n, hn⟩ := ih
      refine ⟨n + 1, ?_⟩
      simp only [reachWithin, Bool.or_eq_true, List.any_eq_true, Bool.and_eq_true]
      exact Or.inr ⟨c, reachWithin_mem r nodes closed n a c hn, hn, hcd⟩

private theorem saturates (a : α) :
    ∀ n, (∃ m, m < n ∧ Stable r nodes m a) ∨
      n ≤ (nodes.filter (reachWithin r nodes n a)).length := by
  intro n
  induction n with
  | zero => exact Or.inr (Nat.zero_le _)
  | succ n ih =>
      rcases ih with ⟨m, hm, hs⟩ | hcount
      · exact Or.inl ⟨m, by omega, hs⟩
      · by_cases hs : Stable r nodes n a
        · exact Or.inl ⟨n, by omega, hs⟩
        · right
          have hgrow : (nodes.filter (reachWithin r nodes n a)).length <
              (nodes.filter (reachWithin r nodes (n + 1) a)).length := by
            apply filter_length_lt
            · intro x _ hx
              exact reachWithin_succ r nodes hx
            · apply Classical.byContradiction
              intro hno
              apply hs
              intro b hb
              have hbmem := reachWithin_mem r nodes closed (n + 1) a b hb
              cases hbn : reachWithin r nodes n a b
              · exact absurd ⟨b, hbmem, hb, hbn⟩ hno
              · rfl
          omega

theorem reachWithin_length {n : Nat} {a b : α}
    (h : reachWithin r nodes n a b = true) :
    reachable r nodes a b = true := by
  unfold reachable
  rw [row_eq]
  by_cases hle : n ≤ nodes.length
  · exact reachWithin_mono r nodes hle h
  · rcases saturates r nodes closed a (nodes.length + 1) with ⟨m, hm, hs⟩ | hcount
    · have hk := stable_add r nodes hs (n - m) b (by
        have : m + (n - m) = n := by omega
        rw [this]; exact h)
      exact reachWithin_mono r nodes (by omega) hk
    · have := List.length_filter_le (reachWithin r nodes (nodes.length + 1) a) nodes
      omega

-- reachable decides the transitive closure of r when r never leaves nodes.
theorem transGen_iff_reachable (a b : α) :
    Relation.TransGen (fun x y => r x y = true) a b ↔ reachable r nodes a b = true := by
  constructor
  · intro h
    obtain ⟨n, hn⟩ := transGen_reachWithin r nodes closed h
    exact reachWithin_length r nodes closed hn
  · unfold reachable
    rw [row_eq]
    exact reachWithin_sound r nodes _ a b

end

end SC
