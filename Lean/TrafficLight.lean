import SC.Completeness

-- Run with lake env lean --run Lean/TrafficLight.lean.
-- This is the three-state cycle in testdata/traffic_light.json.
open SC

def lamp (color : String) : State := ⟨color, .basic, [], none, []⟩

def timer (src dst : String) : Transition :=
  ⟨src, [src], [dst], some "TIMER", []⟩

def light : Chart where
  root := ⟨"__root__", .or, [lamp "green", lamp "yellow", lamp "red"], some "green", []⟩
  transitions := [timer "green" "yellow", timer "yellow" "red", timer "red" "green"]

-- Each TIMER starts a new reaction. Two events in the same input set
-- would count as one.
def tick (config : List String) : List Reaction :=
  runStatemate light config ["TIMER"]

def yellow : Reaction :=
  ⟨[[timer "green" "yellow"]], ["__root__", "yellow"], false⟩

-- Check the whole first result, including its transition and termination.
theorem first_tick : tick light.initial = [yellow] := by decide

-- The executable result witnesses the inductive reaction relation.
example : StatemateReaction light light.initial ["TIMER"]
    yellow.steps yellow.config := by
  apply runStatemate_sound (r := yellow) (input := ["TIMER"])
  · show yellow ∈ tick light.initial
    rw [first_tick]
    exact List.mem_cons_self
  · rfl

-- Conversely, every first reaction turns the light yellow.
theorem first_tick_unique {steps : List (List Transition)} {final : List String}
    (h : StatemateReaction light light.initial ["TIMER"] steps final) :
    stepSets steps = stepSets yellow.steps ∧ final = yellow.config := by
  obtain ⟨r, hr, covers⟩ := runStatemate_complete h
  change r ∈ tick light.initial at hr
  rw [first_tick, List.mem_singleton] at hr
  subst r
  obtain ⟨same, reached⟩ := covers.of_done rfl
  exact ⟨same.symm, reached.symm⟩

-- A negative answer needs every branch. The search found no first
-- reaction ending at red and none of its branches was cut off.
example : ¬ ∃ steps final, StatemateReaction light light.initial ["TIMER"] steps final ∧
    "red" ∈ final := by
  have h : canFinishIn (tick light.initial) (fun c => "red" ∈ c) = some false := by decide
  simpa using canFinishIn.statemate h

def secondTick : List Reaction :=
  (tick light.initial).flatMap fun r => tick r.config

example : secondTick = [⟨[[timer "yellow" "red"]], ["__root__", "red"], false⟩] := by decide

def main : IO Unit := do
  for r in secondTick do
    for label in r.config do
      IO.println label
