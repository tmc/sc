namespace SC

-- Symbolic transition systems, runs, stuttering equivalence and PLTL-X
-- (Eshuis 2009, Sect. 3.1, 5.1 and 5.5).

-- An STS over valuations of type α: initial valuations and a transition
-- predicate (Sect. 3.1).
structure STS (α : Type) where
  init : α -> Prop
  next : α -> α -> Prop

-- A path is an infinite sequence of valuations related by next; a run
-- is a path that starts in an initial valuation (Sect. 3.1, 5.5).
def IsPath {α : Type} (sts : STS α) (π : Nat -> α) : Prop :=
  ∀ i, sts.next (π i) (π (i + 1))

def IsRun {α : Type} (sts : STS α) (π : Nat -> α) : Prop :=
  sts.init (π 0) ∧ IsPath sts π

-- UnstableChain next stable σ σ' holds when σ → σ₁ → ... → σₙ → σ' with
-- every intermediate σᵢ unstable.
inductive UnstableChain {α : Type} (next : α -> α -> Prop) (stable : α -> Prop) :
    α -> α -> Prop where
  | single (a b : α) : next a b -> UnstableChain next stable a b
  | cons (a b c : α) : next a b -> ¬ stable b -> UnstableChain next stable b c ->
      UnstableChain next stable a c

-- σ ⇝ σ': both are stable and σ' is reached from σ through unstable
-- valuations only (Sect. 5.1).
def Leadsto {α : Type} (next : α -> α -> Prop) (stable : α -> Prop) (a b : α) : Prop :=
  stable a ∧ stable b ∧ UnstableChain next stable a b

-- Stuttering equivalence (Sect. 5.1). The runs π and π' are stuttering
-- R-equivalent when there are sequences 0 = i₀ < i₁ < ... and
-- 0 = k₀ < k₁ < ... such that π l R π' m whenever iⱼ ≤ l < iⱼ₊₁ and
-- kⱼ ≤ m < kⱼ₊₁.
def StrictlyIncreasing (i : Nat -> Nat) : Prop :=
  i 0 = 0 ∧ ∀ j, i j < i (j + 1)

def InBlock (i : Nat -> Nat) (j l : Nat) : Prop :=
  i j ≤ l ∧ l < i (j + 1)

def StutteringEquivalent {α β : Type} (R : α -> β -> Prop) (π : Nat -> α) (π' : Nat -> β) :
    Prop :=
  ∃ i k, StrictlyIncreasing i ∧ StrictlyIncreasing k ∧
    ∀ j l m, InBlock i j l -> InBlock k j m -> R (π l) (π' m)

-- PLTL-X: past and future LTL without next and previous (Sect. 5.5).
-- Atoms are in(s) for a state s.
inductive Formula where
  | atom (s : String)
  | and (left right : Formula)
  | not (φ : Formula)
  | until (left right : Formula)
  | since (left right : Formula)
  deriving DecidableEq, Repr

def Formula.atoms : Formula -> List String
  | .atom s => [s]
  | .and φ ψ => φ.atoms ++ ψ.atoms
  | .not φ => φ.atoms
  | .until φ ψ => φ.atoms ++ ψ.atoms
  | .since φ ψ => φ.atoms ++ ψ.atoms

-- Sat holds π j φ: π at position j satisfies φ, where holds σ s means
-- σ |= in(s).
def Sat {α : Type} (holds : α -> String -> Prop) (π : Nat -> α) : Nat -> Formula -> Prop
  | j, .atom s => holds (π j) s
  | j, .and φ ψ => Sat holds π j φ ∧ Sat holds π j ψ
  | j, .not φ => ¬ Sat holds π j φ
  | j, .until φ ψ => ∃ k, j ≤ k ∧ Sat holds π k ψ ∧ ∀ i, j ≤ i -> i < k -> Sat holds π i φ
  | j, .since φ ψ => ∃ k, k ≤ j ∧ Sat holds π k ψ ∧ ∀ i, k < i -> i ≤ j -> Sat holds π i φ

-- STS |= φ: φ holds of every run at position 0 (Sect. 5.5).
def Models {α : Type} (sts : STS α) (holds : α -> String -> Prop) (φ : Formula) : Prop :=
  ∀ π, IsRun sts π -> Sat holds π 0 φ

section Stuttering

variable {i : Nat -> Nat}

theorem strictlyIncreasing_lt (hi : StrictlyIncreasing i) {a b : Nat} (h : a < b) : i a < i b := by
  induction b with
  | zero => omega
  | succ b ih =>
      rcases Nat.lt_succ_iff_lt_or_eq.mp h with h | rfl
      · exact Nat.lt_trans (ih h) (hi.2 b)
      · exact hi.2 a

theorem strictlyIncreasing_le (hi : StrictlyIncreasing i) {a b : Nat} (h : a ≤ b) : i a ≤ i b := by
  rcases Nat.lt_or_eq_of_le h with h | rfl
  · exact Nat.le_of_lt (strictlyIncreasing_lt hi h)
  · exact Nat.le_refl _

-- Every position lies in some block.
theorem exists_inBlock (hi : StrictlyIncreasing i) (l : Nat) : ∃ j, InBlock i j l := by
  induction l with
  | zero => exact ⟨0, by rw [hi.1]; exact Nat.le_refl 0, by have := hi.2 0; omega⟩
  | succ l ih =>
      obtain ⟨j, hj1, hj2⟩ := ih
      by_cases h : l + 1 < i (j + 1)
      · exact ⟨j, by omega, h⟩
      · exact ⟨j + 1, by omega, by have := hi.2 (j + 1); omega⟩

-- Blocks are ordered like the positions in them.
theorem inBlock_le (hi : StrictlyIncreasing i) {j j' l l' : Nat} (h : InBlock i j l)
    (h' : InBlock i j' l') (hl : l ≤ l') : j ≤ j' := by
  apply Classical.byContradiction
  intro hn
  have := strictlyIncreasing_le hi (show j' + 1 ≤ j by omega)
  have := h.1
  have := h'.2
  omega

-- The Until case of Lemma 2, in one direction.
private theorem until_transfer {k : Nat -> Nat} (hi : StrictlyIncreasing i)
    (hk : StrictlyIncreasing k) {Pφ Qφ Pψ Qψ : Nat -> Prop}
    (hφ : ∀ j l m, InBlock i j l -> InBlock k j m -> Pφ l -> Qφ m)
    (hψ : ∀ j l m, InBlock i j l -> InBlock k j m -> Pψ l -> Qψ m)
    {j l m : Nat} (hl : InBlock i j l) (hm : InBlock k j m)
    (h : ∃ p, l ≤ p ∧ Pψ p ∧ ∀ q, l ≤ q -> q < p -> Pφ q) :
    ∃ p, m ≤ p ∧ Qψ p ∧ ∀ q, m ≤ q -> q < p -> Qφ q := by
  obtain ⟨p, hlp, hp, hbefore⟩ := h
  obtain ⟨J, hJ⟩ := exists_inBlock hi p
  have hjJ := inBlock_le hi hl hJ hlp
  rcases Nat.lt_or_eq_of_le hjJ with hjJ | rfl
  · have hkJ : InBlock k J (k J) := ⟨Nat.le_refl _, hk.2 J⟩
    have hmk : m < k J := Nat.lt_of_lt_of_le hm.2 (strictlyIncreasing_le hk hjJ)
    refine ⟨k J, Nat.le_of_lt hmk, hψ J p (k J) hJ hkJ hp, ?_⟩
    intro q hmq hqk
    obtain ⟨J', hJ'⟩ := exists_inBlock hk q
    have hjJ' := inBlock_le hk hm hJ' hmq
    have hJ'J : J' < J := by
      apply Classical.byContradiction
      intro hn
      have := strictlyIncreasing_le hk (show J ≤ J' by omega)
      have := hJ'.1
      omega
    rcases Nat.lt_or_eq_of_le hjJ' with hjJ' | rfl
    · have hiJ' : InBlock i J' (i J') := ⟨Nat.le_refl _, hi.2 J'⟩
      apply hφ J' (i J') q hiJ' hJ'
      apply hbefore
      · exact Nat.le_of_lt (Nat.lt_of_lt_of_le hl.2 (strictlyIncreasing_le hi hjJ'))
      · exact Nat.lt_of_lt_of_le (strictlyIncreasing_lt hi hJ'J) hJ.1
    · apply hφ j l q hl hJ'
      apply hbefore l (Nat.le_refl _)
      exact Nat.lt_of_lt_of_le hl.2 (Nat.le_trans (strictlyIncreasing_le hi hjJ) hJ.1)
  · exact ⟨m, Nat.le_refl _, hψ j p m hJ hm hp, fun q h1 h2 => absurd h2 (by omega)⟩

-- The Since case of Lemma 2, in one direction.
private theorem since_transfer {k : Nat -> Nat} (hi : StrictlyIncreasing i)
    (hk : StrictlyIncreasing k) {Pφ Qφ Pψ Qψ : Nat -> Prop}
    (hφ : ∀ j l m, InBlock i j l -> InBlock k j m -> Pφ l -> Qφ m)
    (hψ : ∀ j l m, InBlock i j l -> InBlock k j m -> Pψ l -> Qψ m)
    {j l m : Nat} (hl : InBlock i j l) (hm : InBlock k j m)
    (h : ∃ p, p ≤ l ∧ Pψ p ∧ ∀ q, p < q -> q ≤ l -> Pφ q) :
    ∃ p, p ≤ m ∧ Qψ p ∧ ∀ q, p < q -> q ≤ m -> Qφ q := by
  obtain ⟨p, hpl, hp, hafter⟩ := h
  obtain ⟨J, hJ⟩ := exists_inBlock hi p
  have hJj := inBlock_le hi hJ hl hpl
  rcases Nat.lt_or_eq_of_le hJj with hJj | rfl
  · have hkJ1 := hk.2 J
    have hkJ : InBlock k J (k (J + 1) - 1) := ⟨by omega, by omega⟩
    have hkm : k (J + 1) ≤ m := Nat.le_trans (strictlyIncreasing_le hk hJj) hm.1
    refine ⟨k (J + 1) - 1, by omega, hψ J p _ hJ hkJ hp, ?_⟩
    intro q hpq hqm
    obtain ⟨J', hJ'⟩ := exists_inBlock hk q
    have hJ1J' : J + 1 ≤ J' := by
      apply Classical.byContradiction
      intro hn
      have := strictlyIncreasing_le hk (show J' + 1 ≤ J + 1 by omega)
      have := hJ'.2
      omega
    have hJ'j := inBlock_le hk hJ' hm hqm
    rcases Nat.lt_or_eq_of_le hJ'j with hJ'j | rfl
    · have hiJ' : InBlock i J' (i J') := ⟨Nat.le_refl _, hi.2 J'⟩
      apply hφ J' (i J') q hiJ' hJ'
      apply hafter
      · exact Nat.lt_of_lt_of_le hJ.2 (strictlyIncreasing_le hi hJ1J')
      · exact Nat.le_trans (Nat.le_of_lt (strictlyIncreasing_lt hi hJ'j)) hl.1
    · apply hφ J' l q hl hJ'
      apply hafter l _ (Nat.le_refl _)
      exact Nat.lt_of_lt_of_le hJ.2 (Nat.le_trans (strictlyIncreasing_le hi hJ1J') hl.1)
  · exact ⟨m, Nat.le_refl _, hψ J p m hJ hm hp, fun q h1 h2 => absurd h2 (by omega)⟩

-- Positions in corresponding blocks satisfy the same formulas, provided
-- R preserves the formula's atoms.
theorem sat_iff_of_blocks {α β : Type} {holds : α -> String -> Prop}
    {holds' : β -> String -> Prop} {R : α -> β -> Prop} {π : Nat -> α} {π' : Nat -> β}
    {k : Nat -> Nat} (hi : StrictlyIncreasing i) (hk : StrictlyIncreasing k)
    (hR : ∀ j l m, InBlock i j l -> InBlock k j m -> R (π l) (π' m)) :
    ∀ (φ : Formula), (∀ s ∈ φ.atoms, ∀ a b, R a b -> (holds a s ↔ holds' b s)) ->
      ∀ j l m, InBlock i j l -> InBlock k j m -> (Sat holds π l φ ↔ Sat holds' π' m φ) := by
  intro φ
  induction φ with
  | atom s =>
      intro hatoms j l m hl hm
      exact hatoms s (by simp [Formula.atoms]) _ _ (hR j l m hl hm)
  | and φ ψ ihφ ihψ =>
      intro hatoms j l m hl hm
      have hφ := ihφ (fun s hs => hatoms s (by simp [Formula.atoms, hs])) j l m hl hm
      have hψ := ihψ (fun s hs => hatoms s (by simp [Formula.atoms, hs])) j l m hl hm
      simp only [Sat]
      exact and_congr hφ hψ
  | not φ ih =>
      intro hatoms j l m hl hm
      simp only [Sat]
      exact not_congr (ih hatoms j l m hl hm)
  | «until» φ ψ ihφ ihψ =>
      intro hatoms j l m hl hm
      have hφ := ihφ (fun s hs => hatoms s (by simp [Formula.atoms, hs]))
      have hψ := ihψ (fun s hs => hatoms s (by simp [Formula.atoms, hs]))
      simp only [Sat]
      constructor
      · exact until_transfer hi hk (fun j l m hl hm => (hφ j l m hl hm).mp)
          (fun j l m hl hm => (hψ j l m hl hm).mp) hl hm
      · exact until_transfer hk hi (fun j l m hl hm => (hφ j m l hm hl).mpr)
          (fun j l m hl hm => (hψ j m l hm hl).mpr) hm hl
  | since φ ψ ihφ ihψ =>
      intro hatoms j l m hl hm
      have hφ := ihφ (fun s hs => hatoms s (by simp [Formula.atoms, hs]))
      have hψ := ihψ (fun s hs => hatoms s (by simp [Formula.atoms, hs]))
      simp only [Sat]
      constructor
      · exact since_transfer hi hk (fun j l m hl hm => (hφ j l m hl hm).mp)
          (fun j l m hl hm => (hψ j l m hl hm).mp) hl hm
      · exact since_transfer hk hi (fun j l m hl hm => (hφ j m l hm hl).mpr)
          (fun j l m hl hm => (hψ j m l hm hl).mpr) hm hl

end Stuttering

-- Stuttering equivalent paths satisfy the same PLTL-X formulas, for any
-- R that preserves the formula's atoms.
theorem sat_iff_of_stutteringEquivalent {α β : Type} {holds : α -> String -> Prop}
    {holds' : β -> String -> Prop} {R : α -> β -> Prop} {π : Nat -> α} {π' : Nat -> β}
    (φ : Formula) (hatoms : ∀ s ∈ φ.atoms, ∀ a b, R a b -> (holds a s ↔ holds' b s))
    (h : StutteringEquivalent R π π') : Sat holds π 0 φ ↔ Sat holds' π' 0 φ := by
  obtain ⟨i, k, hi, hk, hR⟩ := h
  have h0 : ∀ (i : Nat -> Nat), StrictlyIncreasing i -> InBlock i 0 0 := fun i hi =>
    ⟨by rw [hi.1]; exact Nat.le_refl 0, by have := hi.2 0; omega⟩
  exact sat_iff_of_blocks hi hk hR φ hatoms 0 0 0 (h0 i hi) (h0 k hk)

-- Lemma 2 (Sect. 5.5). Let φ(SC) be a PLTL-X property of SC and let π
-- and π' be stuttering R-equivalent paths, where
-- R = {(σ, σ') | ∀ p ∈ AP(SC) : σ |= p ⇔ σ' |= p}. Then
-- π |= φ(SC) ⇔ π' |= φ(SC). Here AP(SC) is given by its states ap.
theorem lemma2 {α β : Type} (holds : α -> String -> Prop) (holds' : β -> String -> Prop)
    (ap : List String) (φ : Formula) (hφ : ∀ s ∈ φ.atoms, s ∈ ap) (π : Nat -> α) (π' : Nat -> β)
    (h : StutteringEquivalent (fun a b => ∀ s ∈ ap, holds a s ↔ holds' b s) π π') :
    Sat holds π 0 φ ↔ Sat holds' π' 0 φ :=
  sat_iff_of_stutteringEquivalent φ (fun s hs _ _ hR => hR s (hφ s hs)) h

end SC
