# Comparing Go and Lean

The [Lean results](README.md#results) concern the model in `SC`. The Go
[reaction enumerator](../semantics/v1/reconciled.go) and
[constraint checker](../semantics/v1/reconciled_constraints.go) are
**MODELED + TESTED**. The comparison gives finite evidence of agreement.
It excludes the production runtime (`MachineWrapper`).

## Reproduce

Run from a clean checkout with the toolchain in `lean-toolchain`.

```sh
lake build SC scdiff
lake env leanchecker SC
GOWORK=off go test -tags lean ./semantics/v1 -run '^TestLean' -count=1
python3 Lean/mutate-diff.py
```

The [Go tests](../semantics/v1/lean_test.go) exchange JSON lines with
[scdiff](Diff.lean). Missing tools, timeouts and malformed replies fail
the tests. The [mutation check](mutate-diff.py) copies tracked sources to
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
* Compare violation IDs on 23 charts under both priority settings. The
  aggregate uses strict C6 (including self-pairs), C12 over all transitions,
  sets of generated events for C14 and C15, and the Go option for C17.
  [The paper and Go](README.md#paper-and-go) explains these choices.

The reaction tests supplement named fixtures with all 24 single-edge charts
on two states, varying source, target, completion or `e`, and zero to two
copies of `raise:i`. Each uses seven input lists, four semantics and two
priority settings. Empty, repeated and unknown inputs exercise the API
beyond the paper's input domain. The adapter assumes unique labels, explicit
OR defaults and only `raise:`, `emit:` or `send:` actions. It excludes
guards, state actions, history and explicit transition priorities.

## Two reproducible differences

* `TestLeanCycleDifference` starts the completion cycle A → B → A in
  `[__root__, A]`. Go compares configuration sets and stops at A after two
  steps. Lean compares lists and stops at B after three. Agreement tests
  sort configurations first. A repeated valuation or the 256-step limit
  can set the divergence flag. Neither proves nontermination.
* `TestLeanSourcePriorityDifference` compares {P, a1} and {P, b1} under
  parallel P. Go removes the redundant ancestor and finds no priority.
  Lean retains P and finds priority in both directions. The agreement
  tests use source sets with no ancestor pairs.

Both tests assert the discrepancy. Passing them means it persists.
