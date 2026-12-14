# Statecharts in Lean

When can a component tell which scheduling rule a statechart uses?
The `SC` library defines four execution models from Rik Eshuis,
[Reconciling statechart semantics](https://doi.org/10.1016/j.scico.2008.09.001),
*Science of Computer Programming* 74 (2009), 65–99. It gives executable
evaluators, proves their relation to the rules and compares infinite runs.

Start with the [traffic light](TrafficLight.lean), a [parallel chart](Batch.lean)
or a [search for a distinguishing execution](#search-across-reactions).
See also the [results by theorem](#results).

## Use the library

Install [Elan](https://lean-lang.org/install/). From the repository root,
build the library, run its tests and replay the compiled proofs.

```sh
lake build
lake test
lake env leanchecker
lake env lean --run Lean/TrafficLight.lean
lake env lean --run Lean/Batch.lean
```

`lake env leanchecker` replays the library. `make test-lean` runs the tests
and replays the library and all three examples.

The [toolchain](../lean-toolchain) pins Lean 4.34.0. The library uses
only Lean and its bundled libraries. Go is needed for the separate
[comparison suite](PROFILES.md).

For a Lake project next to a checkout named `sc`, use the same toolchain
and add this dependency to `lakefile.toml`.

```toml
[[require]]
name = "SC"
path = "../sc"
```

Run `lake update` and `lake build SC`. Use `import SC.Reactions` for
the evaluators, `import SC.Completeness` for their correspondence with
the rules, or `import SC` for the whole library. Import `SC.WellFormed`
to check a chart and `SC.Legality` to prove that a step preserves a legal
configuration (`legal_nextConfig_of_isStep`).

Compare the input assumptions in these two versions of Theorem 7.

```lean
import SC
#print SC.theorem7_statement
#check SC.Examples.theorem7_statement_false
#print SC.theorem7External_statement
#check SC.theorem7External
```

Use `by decide` to check a concrete chart. The [decision procedure](SC/WellFormed.lean)
checks the tree, defaults, endpoints and consistency required by
`IsStatechart`. The kernel checks the resulting proof.

```lean
import SC
open SC SC.Examples

def toggle : Chart :=
  ⟨orState "root" "off" [leaf "off", leaf "on"],
    [tr "start" "off" "press" "on", tr "stop" "on" "press" "off"]⟩

example : IsStatechart toggle := by decide
example : SingleTrigger toggle := by decide
#eval (runStatemate toggle toggle.initial ["press"]).map (·.config)

-- Two copies in one input set count as one press.
example : ¬ ∃ steps final,
    StatemateReaction toggle toggle.initial ["press", "press"] steps final ∧ "off" ∈ final := by
  have h : canFinishIn (runStatemate toggle toggle.initial ["press", "press"])
      (fun c => "off" ∈ c) = some false := by decide
  simpa using canFinishIn.statemate h

example : canFinishIn (runSingleEvent toggle toggle.initial ["press", "press"])
    (fun c => "off" ∈ c) = some true := by decide
```

## Executable reactions

A `Chart` pairs a state hierarchy with a list of transitions.
`chart.initial` gives its initial configuration. A reaction records
the steps, the configuration they reach and a cutoff flag, `diverged`.

| Evaluator | When a generated event can be used |
| --- | --- |
| `runFixpoint` | In the step that generates it |
| `runStatemate` | In the following step, together with the other events generated in this step |
| `runSingleEvent` | As in STATEMATE, with a separate reaction for each incoming event |
| `runUML` | On delivery from the queue, after enabled completion steps |

[Soundness](SC/Reactions.lean) and [completeness](SC/Completeness.lean)
connect each evaluator to its inductive rules. For instance,
`runStatemate_sound` turns a completed result into a legal reaction.
`runStatemate_complete` goes the other way. For every finite reaction,
the results contain either the same steps and final configuration
or a cutoff on a prefix of those steps. `stepSets` preserves step order
and compares the transitions within each step as a set.

A search can stop at a repeated valuation or at the fuel bound
(`defaultFuel`, 256). A cutoff alone cannot establish nontermination.
When all results are complete, `Reaction.Covers.of_done` rules out the
prefix case. [TrafficLight.lean](TrafficLight.lean) uses this to prove
the first reaction is unique. Fixpoint has no cutoff and its reaction
relation requires nonempty input.

To ask whether a reaction can end in a state, pass a decidable
predicate on the final configuration to [`canFinishIn`](SC/Completeness.lean).
In the example above, STATEMATE treats two copies of press as a single
event. The proof rules out ending at off. With the same input,
`runSingleEvent` delivers both presses and returns to off.

A completed witness gives `some true`, even if another branch was cut off.
With no witness, the answer is `some false` if every branch finished and
`none` otherwise. The theorems `canFinishIn.fixpoint` (nonempty input),
`canFinishIn.statemate`, `canFinishIn.singleEvent` and `canFinishIn.uml`
relate either Boolean answer to the existence of a reaction satisfying
the predicate.

## Search across reactions

Which state can simultaneous input reach that single-event delivery can
never reach? [FindJoin.lean](FindJoin.lean) asks this question of
[CompletionJoin](#when-simultaneous-inputs-cannot-be-serialized). The
only input is the chart.

```sh
lake exe explore
```

```text
external events [e, f, g]
STATEMATE reaches x1 in 6 moves
  arrive [e, f]
  fire   [te, tf]
  fire   [tc]
  fire   [ti]
  arrive [g]
  fire   [join]
single-event STATEMATE excludes x1 (28 valuations)
```

Each arrival and each step counts as one move. The initial configuration
is at depth zero. The search observes active states between steps, even
before a reaction finishes. A valuation includes the pending events.
Two visits to the same configuration with different input can have
different successors.

For a particular state, use [`explore`](SC/Explore.lean). For a condition
on several active states, pass a Boolean predicate to `Model.search`.

```lean
import SC.CompletionJoin
open SC SC.Explore SC.Examples.CompletionJoin

def m : Model := ⟨chart, .statemate, chart.externalTriggers⟩

#eval explore chart .statemate ["e", "f", "g"] "x1" 5  -- unknown
#eval (m.search (fun c => c.contains "a2" && c.contains "c1") 4).verdict

example : ¬ (Model.mk chart .singleEvent chart.externalTriggers).Activates "x1" := by
  have h : (explore chart .singleEvent chart.externalTriggers "x1").verdict =
      some false := by decide +kernel
  simpa using explore_iff h
```

| Result | What Lean proves |
| --- | --- |
| `reachable trace` | `m.replay trace` checks the actions against the rules. The trace reaches the goal in the fewest moves (`search_reachable`). |
| `unreachable vs` | `m.Closed goal vs` checks the initial valuation, exclusion of the goal and closure under successors. This rules out a hit at any depth (`Closed.excludes`). |
| `unknown` | No hit through the requested depth (`search_unknown`). |

`Result.verdict` gives `some true`, `some false` and `none` respectively.
The depth limit defaults to 256. For a well-formed chart, `m.bound`
suffices to decide the question (`search_complete`). It counts subsets
of state names paired with subsets of possible pending events. Search
visits only reachable valuations, but batch delivery still enumerates
every nonempty subset of the external alphabet. Use small alphabets.
A depth limit alone places no practical bound on memory.

[`compareDelivery`](SC/Delivery.lean) first exhausts the single-event
system. It then searches STATEMATE for any state missing from that
set. Each search has its own depth budget. `lake exe explore --depth 9`
reports `unknown` because closing the single-event system takes ten
levels. `lake exe explore e f` reports agreement when g is unavailable.
Agreement compares the reachability of individual state names. It says
nothing about their order or which states can occur together.

### From search to runs

The alphabet restricts external arrivals. Generated events remain
available even when absent from the alphabet. `chart.externalTriggers`
covers all external triggers and is the default for `compareDelivery`.

For a well-formed chart, [`search_run_iff`](SC/ExploreRuns.lean) connects
a bounded search with all external-input runs when the alphabet covers
those triggers. Removing irrelevant arrivals can only shorten a path.
Conversely, [progress](SC/Progress.lean) lets a finite witness continue
on an infinite run. The continuation can use names outside the chart,
as allowed by the [input rules](#input).

With the hypotheses of Theorems 5 and 6 and internal priority,
`explore_fair_iff` transfers a definite single-event answer to occurrence
of a state on a fair UML run. The proof uses stuttering equivalence.
It imposes no queue bound and makes no claim about UML move counts.

## Model

- States are named by strings. A configuration is a list of names read as
  a set.
- A transition has lists of sources and targets (joins and forks), an
  optional trigger (none for a completion transition) and a list of the
  events it generates (the paper's set action(t)). E_int
  (`internalEvents`) is the set of events some transition generates.
- The paper does not define an STS for seStatemate; Sect. 4 describes it
  in prose. `singleEventSTS` restricts the Statemate →event transition to
  one event.
- Eshuis discusses ambiguity in UML source nesting (Sect. 2.2, Fig. 3).
  Our UML priority rule drops ancestors of other sources on the same
  transition before comparing sources. With unique labels, priority is
  asymmetric and transitive. On legal configurations, removing those
  ancestors preserves `Relevant` (`relevant_minimalSources_iff`). If both
  source sets are antichains, the rule agrees with the original nesting
  test (`higherPriority_uml_iff`). Scope and conflict use the full sources.
- `umlSTS chart internalPriority` puts generated events at the back of the
  queue, or at the front when `internalPriority` holds. This also puts new
  internal events ahead of older internal events, a stronger rule than C17.
- PLTL-X formulas have atoms in(s), ∧, ¬, U and S. `Models sts holds φ`
  means every run satisfies φ at position 0. Runs start in dcomp({root})
  with no input.
- Statements use the paper's C12, C13, C15 and C17 (`C12Paper`,
  `C13Paper`, `C15Paper`, `C17Paper`).

| File | Contents |
|---|---|
| `Syntax.lean`, `Hierarchy.lean`, `HierarchyFacts.lean` | State trees, paths, ancestry, lca, orthogonality (Sect. 2.1); facts on configurations and default completion |
| `Semantics.lean`, `Step.lean` | Scope, consistency, conflict, priority, steps, nextConfig (Sect. 2.2) |
| `Configuration.lean`, `Legality.lean` | Legal configurations, default completion; steps keep configurations legal |
| `Reactions.lean` | Valuations, moves and reactions of the four semantics; executable reactions and their soundness |
| `Completeness.lean` | Enumeration of every finite reaction up to reported cutoffs |
| `Explore.lean`, `Delivery.lean` | Shortest executions, closed invariants and comparisons of delivery rules |
| `Progress.lean`, `ExploreRuns.lean` | Step existence and the correspondence between finite search and runs |
| `Crossed.lean` | Necessity of C12 for the fair-run comparison |
| `Constraints.lean`, `Reach.lean` | C1–C17 (Sect. 4), decidable |
| `Runs.lean` | STSs, runs, stuttering equivalence, PLTL-X, Lemma 2 |
| `Coincidence.lean` | The STSs, the statements of Sect. 5 and corrected Lemma 1 |
| `Theorem1.lean` | Theorem 1 |
| `Theorem2.lean` | External-input variants of Theorems 2 and 7 |
| `Theorem3.lean` | Theorem 3 |
| `Theorem4.lean` | Theorem 4; the Statemate/seStatemate half of Theorem 8 |
| `Theorem5.lean` | Theorems 5 and 6, Corollary 4; Theorem 8 and Corollary 3 from Theorem 8 per run |
| `Theorem7.lean` | A counterexample to `theorem7_statement` |
| `Theorem8.lean` | Theorem 8 per run, Corollary 3 |
| `Examples.lean` | Witness charts, runs and comparisons with the Go tests |
| `CompletionJoin.lean` | Counterexamples to external-input versions of Theorems 3 and 4 |
| `WellFormed.lean` | Decision procedures for `IsStatechart` and its tree predicates |
| `SingleTrigger.lean` | Selecting a single external event while preserving every configuration and stability observation |

### Input

The paper's →event transitions take a nonempty set of events of E, the
events some transition is triggered by: ∅ ⊂ I′ ⊆ E (3.2, 3.3), and
q′ = enqueue(E′, q) for a nonempty E′ ⊆ E (3.4). Here
`FixpointMove.event`, `StatemateMove.event` and `UMLMove.event` take any
nonempty list of strings and `SingleEventMove.event` any string, so
events outside E, and an event listed twice, are allowed.
`ExternalMove` and `UMLExternalMove` exclude only E_int, so they allow
events outside E too. `IsStatechart` does not require
action(t) ⊆ E_int ⊆ E (2, 2.2.1): `internalEvents` is the set of
generated events, so action(t) ⊆ E_int holds by definition, but a
transition may generate an event that triggers no transition.

This difference matters for matching runs. For example, `theorem5`
supplies a run of the model. No theorem shows that all its inputs stay
in E when those of the given run do. Likewise, equivalence of `Models`
over two enlarged run sets need not survive restriction to smaller sets.
Applying a result to the paper requires checking the input domain and
scheduling assumptions.

For the explicit witnesses below, Lean checks that the generated events belong
to E. It also checks the inputs of the witness reactions and every
position of the witness runs. STATEMATE inputs have no duplicates. A UML
queue can contain the same event from several arrivals. See the last
examples in [Examples.lean](SC/Examples.lean) and `witness_inputs` in
[Theorem7.lean](SC/Theorem7.lean) and [CompletionJoin.lean](SC/CompletionJoin.lean).

## Results

Of the twelve propositions formalized from Sect. 5, two hold as stated
in the model and ten have counterexamples. Seven of the ten have
revisions proved under the [assumptions below](#assumptions-beyond-the-printed-hypotheses).
The other three revisions hold without completion transitions (C1).
With completions, the proposed external-input versions of Theorems 3
and 4 fail. The fair-run version of Theorem 8 remains open. A
[separate sufficient condition](#when-one-event-suffices) covers some
charts with completions.

[Coincidence.lean](SC/Coincidence.lean) gives the statements. For
example, `SC.theorem3_statement` is a proposition and
`SC.Examples.theorem3_statement_false` proves its negation.
[Examples.lean](SC/Examples.lean), [CompletionJoin.lean](SC/CompletionJoin.lean)
and [Theorem7.lean](SC/Theorem7.lean) contain the witnesses. The claims
apply to the [model and input domain](#input) defined here.

| Result | What happens in the model | Proof or revision in `SC` |
| --- | --- | --- |
| Lemma 1 (§5.2) | `lemma1Chart` counts the root twice. It stays active throughout a step. | `mem_foldl_nextConfig` uses the last step that enters or leaves the state. `stepSequence_foldl` connects the fold to steps. |
| Lemma 2 (§5.5) | Stuttering equivalence preserves PLTL-X formulas. | [`lemma2`](SC/Runs.lean) |
| Theorem 1 (§5.2) | In `twiceTriggered`, a loop raises the same event twice. Even strict C6 fails to suffice in `internalInput`. | [`theorem1External`](SC/Theorem1.lean) fixes the external input and assumes a legal start and strict C6. `theorem1_of_quiet` covers charts that generate no events. |
| Theorem 2 (§5.2) | In `twiceTriggered`, STATEMATE changes the component between two unstable valuations. Fixpoint cannot match both stability and state. | [`theorem2External`](SC/Theorem2.lean) compares component states. |
| Theorem 3 (§5.3) | In `internalPair`, either event disables the other. With a [completion](#when-simultaneous-inputs-cannot-be-serialized), even external inputs can resist serialization. | [`theorem3External_of_c1`](SC/Theorem3.lean) |
| Theorem 4 (§5.3) | In `twoEvents`, single-event STATEMATE cannot match stability. [A join](#when-simultaneous-inputs-cannot-be-serialized) separates runs even by state alone. | [`theorem4External_of_c1`, `theorem4Runs_of_c1`](SC/Theorem4.lean) |
| Theorem 5 (§5.4) | Each single-event STATEMATE run has a matching UML run under either queue discipline. | [`theorem5`, `theorem5Fair`, `theorem5External`](SC/Theorem5.lean) |
| Theorem 6 (§5.4) | In `pendingCompletion`, UML receives events forever. With fairness but without C10, `completionPreempted` still fails. | [`theorem6Fair`, `theorem6External`](SC/Theorem5.lean) |
| Theorem 7 (§5.5) | [An internal input makes a join reachable only under STATEMATE.](#when-a-join-can-fire) | [`theorem7External`, `theorem7Runs`](SC/Theorem2.lean) |
| Theorem 8 (§5.5) | In `internalJoin`, newly generated events preempt queued internal events. With external input, `pendingCompletion` fails independently of queue order. | [`theorem8Fair_of_c1`, `theorem8Runs_of_c1`](SC/Theorem8.lean). The UML-to-STATEMATE direction `theorem8RunsUML` holds without C1. |
| Corollary 3 (§5.5) | `internalJoin` fails under the same queue discipline as Theorem 8. | [`corollary3Fair`](SC/Theorem8.lean) |
| Corollary 4 (§5.5) | `descendantAndAncestor` fails without constraints. With the hypotheses of Theorems 5 and 6, `pendingCompletion` still fails. | [`corollary4Fair`](SC/Theorem5.lean) |

### When simultaneous inputs cannot be serialized

[CompletionJoin](SC/CompletionJoin.lean) starts in a0, b0 and c0 in
three parallel regions. A join on g requires a2, b1 and c1. The events
e, f and g are external. Only the completion tc generates i.

| Region | First transition | Second transition |
| --- | --- | --- |
| A | te takes a0 to a1 on e | tc takes a1 to a2 without a trigger and raises i |
| B | tf takes b0 to b1 on f | be takes b1 to b2 on e |
| C | ti takes c0 to c1 on i | cf takes c1 to c2 on f |

| Input | Steps | Active leaves before g | Does g fire the join? |
| --- | --- | --- | --- |
| {e, f} | {te, tf} {tc} {ti} | a2, b1, c1 | Yes |
| e then f | {te} {tc} {ti} {cf, tf} | a2, b1, c2 | No |
| f then e | {tf} {be, te} {tc} {ti} | a2, b2, c1 | No |

The chart satisfies C2–C12 and strict C6. C12 orders e before f
because tf enters the source of be. It misses the reverse dependency.
Transition te enables tc by entering a1. Then tc raises i, and ti
enters the source of cf. The definition of `MakesRelevant` follows
trigger chains followed by completions. Here the trigger follows a
completion.

The [Go test](../semantics/v1/reconciled_join_test.go) checks the three
traces. Lean proves more. `join_not_relevant` rules out **every finite
sequence** of single-event reactions reaching all three source states
together, regardless of list order. It implies `cannot_serialize`.
In the infinite run `witness_isRun`, STATEMATE reaches x1 on g.
`singleEvent_never` excludes x1 from every single-event run. The
difference persists even when we ignore stability. The [search](#search-across-reactions)
finds x1 independently. `CompletionJoin.shortest` proves that no
STATEMATE run reaches it before move six.

These witnesses prove `theorem3External_statement_false` and
`theorem4External_statement_false`. They also rule out the proposed
intermediate claims `theorem3Split_statement`, `theorem3Cascade_statement`
and `theorem4Runs_statement`.

### When a join can fire

[PriorityJoin](SC/Theorem7.lean) starts in two parallel regions at a1
and b1. A join on g can take the machine to x1 only if a2 and b2 are
active together. Two self-loops elsewhere in the chart generate i and j.
The question is whether the environment may supply them too.

| Transition | Source | Trigger | Target | Generates |
| --- | --- | --- | --- | --- |
| ti | a1 | i | a2 | k |
| tj | b1 | j | b2 | l |
| tk | b1 | k | b3 | |
| tl | a1 | l | a3 | |
| gi | b3 | e | b3 | i |
| gj | a3 | f | a3 | j |
| join | a2 and b2 | g | x1 | |

Give STATEMATE {i, j}. It takes ti and tj together. When k and l arrive,
both of their source states are inactive. The next input {g} fires the
join. `witness_isRun` extends this trace to an infinite run.
`witness_inputs` checks event membership and absence of duplicates at
every position.

Fixpoint must account for k and l in the step that generates them.
The states b1 and b2 belong to a nested OR state B0 inside B.
Transition tk leaves B0, so its scope B gives it priority over tj, whose
scope is B0. A step containing ti and tj would enable tk and violate
priority. Taking only one of ti and tj while the other source is active
forces a move out of that source by maximality. The two possible first
steps are {ti, tk} and {tj, tl}.

Checking only those inputs would leave open whether some other fixpoint
run reaches x1. `fixpoint_never` proves by induction that **every**
fixpoint run satisfies G ¬in(x1). `fixpoint_run` supplies an infinite
run, so the universal claim is nonvacuous. This formula observes a
single state and distinguishes the two models.

The chart satisfies C1–C6, even with strict C6. The example relies on
allowing internal events in the input. `theorem7External` proves
equivalence under the external-input restriction and strict C6.
[The Go test](../semantics/v1/reconciled_join_test.go) replays the
two inputs. The invariant is a result about Lean.

### When one event suffices

[SingleTrigger](SC/SingleTrigger.lean) is a sufficient condition proposed
here. Check every pair of consistent external transitions. They must
have the same trigger. Different regions can respond in parallel to
one event. The condition leaves completions unrestricted.

* `SingleTrigger.reaction` starts from a stable configuration and a
  nonempty batch of external events. Some event in the batch gives
  exactly the same sequence of steps and final configuration. Pick the
  trigger of the first step, or any event for an empty step. Subsequent
  steps depend only on the first step's result.
* `SingleTrigger.run` matches every external-input STATEMATE run by a
  single-event run. The configurations and stability agree at **every
  position**, even along an infinite sequence of unstable steps. Every
  event in the matching input belongs to the original input at that
  position. The match may discard unused events.
* `SingleTrigger.fair` adds `IsStatechart`, C8, C10 and C13–C17.
  STATEMATE and fair UML then agree on all PLTL-X formulas over the
  chart's states, including formulas that observe several regions at
  once. This uses the external-input versions of Theorems 5 and 6.

In [Batch.lean](Batch.lean) both regions take tick. The left region
then takes a completion. Reset needs the resulting states a2 and b1.
Run `lake env lean --run Lean/Batch.lean` to compare the deliveries.

```text
together   [[left, right], [finish]]
one by one [[left, right], [finish], [reset]]
one by one [[], [left, right], [finish]]
```

For {tick, reset}, keeping just tick gives the first trace. Delivering
both events separately can also return to the start. The chart fails
C1 and C12. Its repeating run witnesses that a2 and b1 occur together.
The last proof transfers this observation to a fair UML run.

### Why event precedence matters

In [Crossed](SC/Crossed.lean), e advances A and resets B. The event f
advances B and resets A. Simultaneous input {e, f} advances both because
neither reset is enabled at the start. The next g fires the join. With
one event at a time, whichever event comes last resets the other region.

This chart meets the hypotheses of `theorem8Fair_statement` except C12,
even with C1 and strict C6. Each of e and f must precede the other.
`Crossed.separation` proves that every fair external-input UML run avoids
x1 while a STATEMATE run reaches it. `Crossed.fair_run` shows the set of
fair runs is nonempty. Thus dropping C12 changes the result even for the
single-state formula G ¬in(x1).

### What remains open

Does each external-input STATEMATE run have a matching fair UML run
under the hypotheses of `theorem8Runs_statement`? The converse holds
by `theorem8RunsUML`. Together the two directions would imply
`theorem8Fair_statement` by `theorem8Fair_of_runs`.

The reduction via `theorem4Runs_statement` assumes a claim refuted by
`CompletionJoin`. Theorem 8 also requires C16. Under C4 and C16,
a completion cannot trigger any transition of the chart
([`C16.not_triggers`](SC/Constraints.lean)). In this example tc triggers ti.

### Configurations

In `Configuration.lean`, `defaultCompletion_statement` relates
`State.defaultCompletion` to the inductive `InDefaultCompletion` (dcomp,
with the OR rule as in "Paper and Go" below), and
`legalConfiguration_statement` relates `LegalConfiguration` to the
paper's maximal consistent sets. Both are proved for charts meeting
`unique`, `orDefaults` and `leaves`, the first for sets of the chart's
states (`mem_defaultCompletion`, `legalConfiguration_iff`).

## Assumptions beyond the printed hypotheses

Every statement in `Coincidence.lean` assumes `IsStatechart chart`. Its
fields are requirements the paper states in Sect. 2 and does not repeat
in the theorems:

| Field | Requirement | Sect. |
|---|---|---|
| `unique` | states have distinct names | states form a tree (2.1.1) |
| `orDefaults` | each OR state has a default child | 2.1.1 |
| `leaves` | basic states have no children | 2.1.1 |
| `rootOr` | the root is an OR state | 2.1.1 |
| `sources`, `targets` | nonempty, states of the chart | 2.2.1 |
| `consistentSources`, `consistentTargets` | source(t) and target(t) consistent | 2.2.1 |

It omits one requirement of Sect. 2, E_int ⊆ E (see Input).

Before `leaves`, the chart `basicWithRegions` refuted
`theorem1External_statement`; before `consistentTargets`,
`inconsistentFork` refuted `theorem5_statement` and `joinRace`
`theorem3External_statement` (comments at the end of `Examples.lean`).

The corrected statements add:

| Change | In | Rests on (Sect.) |
|---|---|---|
| No input from E_int (`∀ e ∈ input, e ∉ internalEvents chart`, `ExternalMove`, `UMLExternalMove`) | Theorems 1–4, 7, 8 and Corollary 3 | `theorem1Strict_statement_false`, `theorem3_statement_false`, `theorem7_statement_false` and `theorem8_statement_false`. The →event transitions take any events of E (3.2–3.4); the proofs of Theorems 1 and 3 take external events (5.2, 5.3). |
| `LegalConfiguration` of the start | Theorems 1, 3 | Steps are taken in a configuration (2.2.2), a maximal consistent set (2.1.2); `legalConfiguration_iff`. `theorem1_ii_fails_off_configurations` refutes (ii) from an illegal one. |
| `C6Strict`, C6 without t1 ≠ t2 | Theorems 1–4, 7, 8 and Corollary 3 | `theorem1_statement_false`: `twiceTriggered` meets C6 but not C6Strict. Theorem 8 omits C6; its proof uses Theorem 4, which assumes it. |
| `ComponentRelation X`, R_X without the stability conjunct | Theorems 2, 4 | `theorem2_statement_false`, `theorem4_statement_false` |
| Fair UML runs (`UMLFair`, `FairModels`): infinitely many steps | Theorems 6, 8, Corollaries 3, 4 | `theorem6_statement_false`, `theorem8External_statement_false`, `corollary4Intended_statement_false`: a UML run receives events forever and never takes a pending step (3.4). Corollary 3 takes it from Theorem 8, from which the paper derives it (5.5). |
| C10 | Theorem 6 | `theorem6FairPrinted_statement_false`; the paper's proof says C10 is not needed (5.4) |
| Hypotheses of Theorems 5 and 6; φ over the states of SC | Corollary 4 | `corollary4_statement_false`; the paper derives it from Theorems 5 and 6 and writes φ(SC) (5.5) |

C1 excludes completion transitions. The results with suffix `_of_c1`
add this assumption to the external-input versions of Theorems 3 and 4
and to the fair-run version of Theorem 8. The changes above still apply.

## Paper and Go

[The comparison suite](PROFILES.md) pairs the four Lean evaluators with
the reaction enumerator in [semantics/v1](../semantics/v1/reconciled.go).
The comparison covers a restricted chart syntax. The [Go execution
runtime](../FORMAL_SEMANTICS.md) uses different rules.

Differences between the paper, Go (`semantics/v1`) and this model:

- Default completion: read literally, the paper's OR rule, default(s) ∈ D
  when children(s) ∩ X = ∅ (2.1.2), also applies to an OR state s that
  has a lower descendant in X, and then gives s a second child unless
  that descendant lies under default(s). Go's `DefaultCompletion` closes
  X under parents before adding defaults, and `State.defaultCompletion`
  follows it; `InDefaultCompletion` adds default(s) only when no proper
  descendant of s is in X.
- Configurations: `LegalConfiguration` follows Go's
  `ValidateConfiguration`; the paper defines configurations as maximal
  consistent sets (2.1.2). `legalConfiguration_iff` proves they agree
  when `unique`, `orDefaults` and `leaves` hold.
- The paper starts a Statemate reaction in a stable valuation with
  nonempty input (3.3); Go's `runStatemateReaction` checks neither.
- Go's `runUML` queues the events and runs to completion; the paper also
  lets events arrive in unstable valuations (3.4), as `UMLMove.event` does.
- C6: the paper's C6 covers two different transitions (4.1); Go's
  `checkC6` also pairs a transition with itself, as `C6Strict` does.
  `violatedConstraints` checks `C6Strict`.
- C12: both the paper (4.2, `C12Paper`) and Go's `checkC12` range
  `prec` over all transitions (external and internal).
- C14, C15 and repeated events: the paper's action(t) is a set (2.2.1);
  both Go's `generatedEventsForTransition` and Lean's `C14` and
  `C15Paper` deduplicate generated events before counting and comparing
  them.
- C17: the paper requires internal events first under UML (4.3,
  `C17Paper`); Go makes it an option, `UMLInternalPriority`, and reports a
  violation only for charts with both external and internal transitions
  (`C17`).
- Figure 1: the Go test (`TestReconciledFigure1Semantics`) uses an AND
  root; the paper requires an OR root (2.1.1).

`violatedConstraints` follows Go's `CheckReconciledConstraints` and uses
`C6Strict`, `C12Paper`, `C13Paper`, set-based `C14` and `C15Paper`, and
Go's `C17`.

### Deciding reachability for C12

[Reach.lean](SC/Reach.lean) specifies bounded paths by `reachWithin`.
The evaluator shares the reachable intermediate nodes at each depth.
`row_eq` proves by induction that the computed predicate and list agree
with the specification. `transGen_iff_reachable` justifies the finite
bound. For C12, [Constraints.lean](SC/Constraints.lean) filters candidate
transitions by trigger before searching paths. Every edge of
`completionTouchedBy` ends at a completion transition, so the search
needs only those vertices. Both optimizations have equivalence proofs.
`precEdges_eq` shows that membership in the precomputed edge list
decides `precIn`.

## Trust base

[SCTests.lean](SCTests.lean) checks the axiom dependencies of declarations
from the `SC` modules, including private proofs. The allowed axioms are
`propext`, `Classical.choice` and `Quot.sound`. It also checks the types
and axiom lists of selected results. `decide +kernel` reduces in the
kernel. The `#guard` checks run in the interpreter and supply no proofs.

Inspect a declaration directly from the repository root.

```sh
printf 'import SC\n#print axioms SC.runStatemate_complete\n' | lake env lean --stdin
```

Kernel replay checks the proofs against the definitions. Whether these
definitions capture a reading of the paper is a separate question.
The comments on the statements cite the relevant sections.
