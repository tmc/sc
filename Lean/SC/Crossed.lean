import SC.Examples
import SC.ExploreRuns

namespace SC.Examples.Crossed
open Explore

-- Theorem 8 for fair runs needs C12 even in the absence of completions.
-- Each of e and f advances one region and resets the other. Receiving
-- both together advances both regions before either reset can run.
def chart : Chart :=
  ⟨orState "root" "P" [andState "P" [
      orState "A" "a0" [leaf "a0", leaf "a1"],
      orState "B" "b0" [leaf "b0", leaf "b1"]], leaf "x1"],
    [tr "a" "a0" "e" "a1", tr "resetA" "a1" "f" "a0",
     tr "b" "b0" "f" "b1", tr "resetB" "b1" "e" "b0",
     ⟨"join", ["a1", "b1"], ["x1"], some "g", []⟩]⟩

-- These and C17 (internal priority) give every chart hypothesis of
-- theorem8Fair_statement except C12.
theorem hypotheses : Theorem5Hypotheses chart := by constructor <;> decide +kernel

theorem constraints : C1 chart ∧ C2 chart ∧ C3 chart ∧ C4 chart ∧ C5 chart ∧ C6Strict chart ∧
    C7 chart ∧ C9 chart ∧ C11 chart := by decide +kernel

theorem cycle : Prec chart (fun _ => True) "e" "f" ∧ Prec chart (fun _ => True) "f" "e" ∧
    ¬ C12Paper chart := by decide +kernel

theorem component :
    ∃ X, SequentialComponent chart.root X ∧ ∀ s ∈ neverX1.atoms, s ∈ X := by
  refine ⟨["root", "P", "A", "a0", "a1", "x1"], ?_⟩
  unfold SequentialComponent
  decide +kernel

-- Fair runs exist. They reach a1, but none reaches the join target.
theorem fair_run : ∃ π, IsRun (umlExternalSTS chart true) π ∧ UMLFair chart true π ∧
    ∃ n, UMLInState (π n) "a1" := by
  have answer : (explore chart .singleEvent chart.externalTriggers "a1").verdict =
      some true := by decide +kernel
  exact (explore_fair_iff hypotheses Model.covers_externalTriggers (by decide) answer).mpr rfl

theorem separation :
    ¬ Models (statemateExternalSTS chart) InState neverX1 ∧
    FairModels (umlExternalSTS chart true) chart true neverX1 := by
  constructor
  · have answer : (explore chart .statemate chart.externalTriggers "x1" 4).verdict =
        some true := by decide +kernel
    obtain ⟨n, _, path, hit⟩ := (explore_iff answer).mpr rfl
    obtain ⟨π, run, eq⟩ := path.run hypotheses.sc
    intro all
    refine all π run ⟨n, Nat.zero_le _, ?_, fun _ _ _ h => h.2 h.1⟩
    show InState (π n) "x1"
    rw [eq]
    exact hit
  · have answer : (explore chart .singleEvent chart.externalTriggers "x1").verdict =
        some false := by decide +kernel
    intro π run fair eventually
    obtain ⟨k, _, hit, _⟩ := eventually
    exact Bool.false_ne_true ((explore_fair_iff hypotheses Model.covers_externalTriggers
      (by decide) answer).mp ⟨π, run, fair, k, hit⟩)

end SC.Examples.Crossed
