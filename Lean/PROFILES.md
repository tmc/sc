# Comparing Lean and Go

The [Lean results](README.md#results) concern the model in `SC`. The Go
[reaction enumerator](../semantics/v1/reconciled.go) and
[constraint checker](../semantics/v1/reconciled_constraints.go) are
**MODELED + TESTED**. The comparison gives finite evidence of agreement.
It excludes the production runtime (`MachineWrapper`). The [search
across reactions](README.md#search-across-reactions) runs entirely in Lean.

## Reproduce

Run from a clean checkout with the toolchain in `lean-toolchain`.

```sh
lake build SC scdiff
lake test
lake env leanchecker SC TrafficLight Batch FindJoin
GOWORK=off go test -tags lean ./semantics/v1 -run '^TestLean' -count=1
python3 Lean/mutate-diff.py
```

The [Go tests](../semantics/v1/lean_test.go) exchange JSON lines with
[scdiff](Diff.lean). The tests reject missing tools, timeouts, invalid
JSON, missing result arrays and incomplete priority matrices. The [mutation check](mutate-diff.py) copies tracked sources to
a temporary directory, tests the baseline, changes one rule at a time,
then restores and retests the baseline. It reports the log directory.
A build failure does not count as detection.

## Observations

* Compare initial configurations and sets of reactions. A reaction records
  the ordered steps, a set of transition labels per step, the final set of
  states and a divergence flag. Branch order is irrelevant.
* Compare ordered queues separately, including repeated events, permutations
  of generated events and both priority settings. A terminating UML reaction
  must empty the Go queue. Lean omits the residual queue.
* Compare nested-source priority and joins in both source orders.
* Compare violation IDs on 26 charts under both priority settings. The
  aggregate uses strict C6 (including self-pairs), C12 over all transitions,
  sets of generated events for C14 and C15, and the Go option for C17.
  [The paper and Go](README.md#paper-and-go) explains these choices.

The reaction tests combine 28 named fixtures with all 24 single-edge charts
on two states, varying source, target, completion or `e`, and zero to two
copies of `raise:i`. Eight input lists, four semantics and two priority
settings give 3,328 comparisons. Empty, repeated and unknown inputs
exercise the API beyond the paper's input domain. The adapter assumes
unique labels, explicit
OR defaults and only `raise:`, `emit:` or `send:` actions. It excludes
guards, state actions, history and explicit transition priorities.

## Distinguishing cases

* [Batch.lean](Batch.lean) lets two regions take tick together. In the
  Go fixture `batch`, e is tick and f is reset. Compare the simultaneous
  reaction with both orders under single-event STATEMATE.
* [Theorems 3 and 4](README.md#when-simultaneous-inputs-cannot-be-serialized)
  use a completion that raises an internal event. [TestReactionsCompletionJoin](../semantics/v1/reconciled_join_test.go)
  checks simultaneous input against both serial orders. Only simultaneous
  input lets the next event fire the join.
* [Theorem 7](README.md#when-a-join-can-fire) has a join that requires
  both `a2` and `b2`. [TestReactionsTheorem7](../semantics/v1/reconciled_join_test.go)
  replays the inputs {i, j}, then {g}. It checks both first steps allowed
  by fixpoint and the one taken by STATEMATE. Only the latter leads to
  `x1`. Lean separately proves the invariant for all fixpoint runs.
* `TestLeanCycle` starts A → B → A in both list orders. STATEMATE and UML
  stop at A after two steps. Lean proves that the keys compare configurations
  and STATEMATE inputs as sets, and UML queues as lists. A repeated valuation
  or the 256-step limit can set the divergence flag. Neither proves
  nontermination.
* `TestLeanPriority` compares {P, a1} and {P, b1} under parallel P. Each
  leaf implies P is active. Comparing the original sources gives priority
  in both directions. With P removed, neither transition preempts the
  other. `TestLeanReactions/redundant-sources` checks both outcomes.
