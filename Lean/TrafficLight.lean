import SC.Reactions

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
theorem first_tick : tick light.root.initialConfiguration = [yellow] := by decide

-- The executable result witnesses the inductive reaction relation.
example : StatemateReaction light light.root.initialConfiguration ["TIMER"]
    yellow.steps yellow.config := by
  apply runStatemate_sound (r := yellow) (input := ["TIMER"])
  · show yellow ∈ tick light.root.initialConfiguration
    rw [first_tick]
    exact List.mem_cons_self
  · rfl

def secondTick : List Reaction :=
  (tick light.root.initialConfiguration).flatMap fun r => tick r.config

example : secondTick = [⟨[[timer "yellow" "red"]], ["__root__", "red"], false⟩] := by decide

def main : IO Unit := do
  for r in secondTick do
    for label in r.config do
      IO.println label
