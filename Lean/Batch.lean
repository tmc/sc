import SC.Examples
import SC.SingleTrigger

-- Run with lake env lean --run Lean/Batch.lean.
-- Both regions take tick. The left region then completes. Reset needs
-- both regions and cannot join the first step.
open SC SC.Examples

def left := tr "left" "a0" "tick" "a1"
def right := tr "right" "b0" "tick" "b1"
def finish := completion "finish" "a1" "a2"
def reset : Transition := ⟨"reset", ["a2", "b1"], ["P"], some "reset", []⟩

def chart : Chart :=
  ⟨orState "__root__" "P" [andState "P" [
      orState "A" "a0" [leaf "a0", leaf "a1", leaf "a2"],
      orState "B" "b0" [leaf "b0", leaf "b1"]]],
    [left, right, finish, reset]⟩

theorem single : SingleTrigger chart := by decide
theorem hypotheses : Theorem5Hypotheses chart := by constructor <;> decide
example : ¬ C1 chart ∧ ¬ C12Paper chart := by decide +kernel

def batch := ["tick", "reset"]

-- Keeping just tick reproduces the simultaneous reaction. Sending reset
-- afterwards instead gives a second reaction that returns to the start.
example : runStatemate chart chart.initial batch = runStatemate chart chart.initial ["tick"] :=
  by decide +kernel

def afterTick := nextConfig chart.root chart.initial [left, right]
def ready := nextConfig chart.root afterTick [finish]

-- Repeatedly present the batch, then reset.
def phase : Nat → Valuation
  | 0 => ⟨chart.initial, []⟩
  | 1 => ⟨chart.initial, batch⟩
  | 2 => ⟨afterTick, []⟩
  | 3 => ⟨ready, []⟩
  | _ => ⟨ready, ["reset"]⟩

def cycle (n : Nat) := phase (n % 5)

theorem cycle_isRun : IsRun (statemateExternalSTS chart) cycle := by
  refine ⟨rfl, fun n => ?_⟩
  unfold cycle
  rw [← Nat.mod_add_mod]
  have lt := Nat.mod_lt n (show 0 < 5 by decide)
  generalize n % 5 = k at *
  match k with
  | 0 => exact ⟨StatemateMove.event _ batch (by decide) (by decide), by decide⟩
  | 1 => exact ⟨StatemateMove.step (phase 1) [left, right] (by decide) (by decide), by decide⟩
  | 2 => exact ⟨StatemateMove.step (phase 2) [finish] (by decide) (by decide), by decide⟩
  | 3 => exact ⟨StatemateMove.event _ ["reset"] (by decide) (by decide), by decide⟩
  | 4 => exact ⟨StatemateMove.step (phase 4) [reset] (by decide) (by decide), by decide⟩
  | _ + 5 => omega

-- A fair UML run can also reach a2 and b1 together. Transfer the
-- observation from cycle without constructing a UML queue.
def together : Formula := .until (.not (.atom "a2")) (.and (.atom "a2") (.atom "b1"))

example : ¬ FairModels (umlExternalSTS chart true) chart true (.not together) := by
  intro h
  have never := (single.fair (φ := .not together) hypotheses rfl (by decide)).mpr h cycle cycle_isRun
  apply never
  refine ⟨3, by decide, ?_, ?_⟩
  · show "a2" ∈ (cycle 3).config ∧ "b1" ∈ (cycle 3).config
    decide
  · intro i _ hi
    show "a2" ∉ (cycle i).config
    match i with
    | 0 | 1 | 2 => decide
    | _ + 3 => omega

def main : IO Unit := do
  for r in runStatemate chart chart.initial batch do
    IO.println s!"together   {stepLabels r.steps}"
  for r in runSingleEvent chart chart.initial batch do
    IO.println s!"one by one {stepLabels r.steps}"
