import SC.CompletionJoin

-- Run with lake exe explore [--depth n] [event ...].
open SC SC.Explore SC.Examples.CompletionJoin

private def display (depth : Nat) (alphabet : List String) : IO Unit := do
  IO.println s!"external events {alphabet}"
  match compareDelivery chart alphabet depth with
  | .unknown => IO.println s!"unknown at depth {depth}"
  | .agree => IO.println "both rules reach the same state labels"
  | .different s trace vs =>
    IO.println s!"STATEMATE reaches {s} in {trace.length} moves"
    for a in trace do
      match a with
      | .arrive es => IO.println s!"  arrive {es}"
      | .fire step => IO.println s!"  fire   {step.map Transition.label}"
    IO.println s!"single-event STATEMATE excludes {s} ({vs.length} valuations)"

def main (args : List String) : IO UInt32 := do
  let help := "usage: explore [--depth n] [event ...]"
  if args == ["--help"] then
    IO.println help
    IO.println "compare simultaneous and single-event delivery on CompletionJoin"
    return 0
  let usage : IO UInt32 := do
    IO.eprintln help
    return 2
  let (limit, events) ← match args with
    | ["--depth"] => return ← usage
    | "--depth" :: d :: es =>
      let some n := d.toNat? | return ← usage
      pure (n, es)
    | es => pure (defaultFuel, es)
  let inputs := chart.externalTriggers
  for e in events do
    if e ∉ inputs then
      IO.eprintln s!"unknown external event {e}, choose from {inputs}"
      return ← usage
  display limit (if events.isEmpty then inputs else events.eraseDups)
  return 0
