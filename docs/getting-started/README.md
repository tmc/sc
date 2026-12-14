# Run a statechart

A traffic light has three possible colors. Green is the initial color.
Each `TIMER` event advances it by one position.

```text
green → yellow → red → green
```

Try either route from the repository root. Both print the root and the
active color after two timer events.

## Lean

With [Elan](https://lean-lang.org/install/) installed, build the reaction
model and run the [example](../../Lean/TrafficLight.lean).

```sh
lake build SC.Completeness
lake env lean --run Lean/TrafficLight.lean
```

`tick` calls `runStatemate` with a single event. It returns a list because a
chart can have several possible reactions. Here `first_tick` proves the
evaluator returns exactly one result. By `runStatemate_sound`, that
result is a legal reaction. Could the evaluator have missed another one?
`first_tick_unique` uses `runStatemate_complete` to prove that every
legal first reaction takes the same step and ends at yellow.

For a shorter proof that the first reaction cannot end at red, see
[`canFinishIn`](../../Lean/README.md#executable-reactions). It reports
an unknown result if the search stopped early without finding a match.

Try changing the first transition to go directly from green to red.
Lean rejects the old proof about yellow. Restore the transition and
run `lake test` to check the [library](../../Lean/README.md).

To search across reactions, run `lake exe explore`. This [second
example](../../Lean/README.md#search-across-reactions) finds a state
that a batch of events makes reachable. The search also checks that
no sequence of single events can reach it.

## Go

With Go 1.24 or later, validate the [JSON chart](../../testdata/traffic_light.json)
and run it with the command-line machine.

```sh
go run ./cmd/sc validate testdata/traffic_light.json
go run ./cmd/sc step -e TIMER -e TIMER testdata/traffic_light.json
```

Validation prints `VALID`. The step command prints the active states.

```text
__root__
red
```

Add a third `-e TIMER` before the filename to return to green.

## Why two inputs?

STATEMATE treats a single input as a set of events. Two copies of
`TIMER` in one set count once. Two calls to `tick` give two reactions.
The CLI processes each `-e` as a separate event under the
[runtime rules](../../FORMAL_SEMANTICS.md). The [comparison suite](../../Lean/PROFILES.md)
uses the Go reaction enumerator for a closer comparison of the four models.
