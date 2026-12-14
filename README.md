# Statecharts

[Lean library](Lean/README.md) · [Go packages](https://pkg.go.dev/github.com/tmc/sc) · [Run a chart](docs/getting-started/README.md) · [References](CITATIONS.md)

Can two machines start in the same states, receive the same events, and
finish in different states? A statechart specifies a hierarchy and a set
of transitions. The execution rules decide which transitions can happen
together and when a new event becomes visible.

This repository studies four sets of rules from
[Rik Eshuis, *Reconciling statechart semantics*](https://doi.org/10.1016/j.scico.2008.09.001).
The Lean library defines reactions, finds shortest executions and proves
results about the model. The Go library enumerates reactions and provides a
separate runtime for executing charts.

## Try it

Both examples start at green, take one timer event to yellow and another
to red. Run either from the repository root.

### Lean

Install [Elan](https://lean-lang.org/install/) and use the pinned toolchain.
The library needs only Lean and its bundled libraries.

```sh
lake build
lake test
lake env lean --run Lean/TrafficLight.lean
```

[TrafficLight.lean](Lean/TrafficLight.lean) computes both reactions. It
also proves that a first reaction exists and that **every** first
reaction turns the light yellow. The proofs use the [correspondence
between the evaluator and the rules](Lean/README.md#executable-reactions).
Start with `import SC.Reactions` to run your own chart or `import SC` for
the full library. For a chart with parallel regions, [Batch.lean](Lean/Batch.lean)
shows [when one event suffices](Lean/README.md#when-one-event-suffices)
to reproduce the effect of a whole batch.

### Go

With Go 1.24 or later, validate and step the
[same chart](testdata/traffic_light.json).

```sh
go run ./cmd/sc validate testdata/traffic_light.json
go run ./cmd/sc step -e TIMER -e TIMER testdata/traffic_light.json
```

The Lean program and the Go step command both print the active states.

```text
__root__
red
```

## Find a distinguishing execution

```sh
lake exe explore
```

The [Lean search](Lean/README.md#search-across-reactions) finds a state
that simultaneous input can reach and single-event delivery cannot.
It discovers x1, prints the six moves that reach it and checks the
single-event system over 28 valuations. Lean proves the execution is
shortest. Try `lake exe explore e f` to see what changes without g.

## Compare the rules

In [Figure 1](Lean/SC/Examples.lean), two external events enable
transitions in separate regions. One transition raises an internal
event that enables a third transition. All four models reach the same
configuration, but the steps differ.

| Model | What happens to the three transitions |
| --- | --- |
| Fixpoint | All three fire in one step. |
| STATEMATE | The two external triggers fire together. The internal event triggers the next step. |
| Single-event STATEMATE | Each external event starts a separate reaction. Either order is possible. |
| UML | The queue delivers one event at a time. With internal priority, the raised event goes to the front. |

A [seven-transition example](Lean/README.md#when-a-join-can-fire)
separates the final states. STATEMATE reaches a join that no fixpoint
run can take. The difference depends on which events the environment can
supply. In a [second example](Lean/README.md#when-simultaneous-inputs-cannot-be-serialized),
two external events together put all three sources of a join in place.
No sequence of single events can do that. See the [results](Lean/README.md#results)
and [input assumptions](Lean/README.md#input).

| Question | Start here |
| --- | --- |
| Which states can be active together? | [Configurations](Lean/SC/Configuration.lean) and [legality proofs](Lean/SC/Legality.lean) |
| Can a state ever be reached? | [Search and replay](Lean/SC/Explore.lean) and [fair UML runs](Lean/SC/ExploreRuns.lean) |
| What constitutes a step? | [Step relation and enumeration](Lean/SC/Step.lean) |
| What does a run observe? | [Runs and temporal logic](Lean/SC/Runs.lean) |
| When do the models agree? | [Constraints](Lean/SC/Constraints.lean) and [statements](Lean/SC/Coincidence.lean) |
| How do I use Lean from another project? | [Lake dependency and imports](Lean/README.md#use-the-library) |
| How do I explore alternative reactions in Go? | [ReactionsWithOptions](semantics/v1/reconciled.go) |
| How do I execute a chart with guards and history? | [Runtime rules](FORMAL_SEMANTICS.md) and [examples](semantics/v1/examples/README.md) |
| How are charts exchanged? | [Protocol Buffers](proto/statecharts/v1/statecharts.proto) and [schema reference](docs/statecharts/v1/statecharts.md) |

## Check a change

Run `make` or `make test` for both languages and the comparison suite.
Use `make generate` to regenerate the protocol buffer bindings and
schema reference.

| Command | Requires | Checks |
| --- | --- | --- |
| `lake test` | Lean | Proofs, axiom dependencies, examples and regression tests |
| `make test-lean` | Lean | The same tests plus kernel replay |
| `make test-go` | Go | Vet and package tests |
| `go test -tags lean ./semantics/v1 -run '^TestLean' -count=1` | Both | [Lean and Go agreement](Lean/PROFILES.md) |

For changes to shared semantics, add a chart that distinguishes the
old and new behavior. The comparison checks a finite set of observations.
The proofs concern the Lean definitions. The Go runtime has its own tests.

[MIT license](LICENSE) · [Cite this repository](CITATIONS.md#citing-this-repository)
