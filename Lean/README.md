# Lean formalization of Eshuis 2009

The `SC` library formalizes the four execution models and the coincidence
results in R. Eshuis, [Reconciling statechart semantics](https://doi.org/10.1016/j.scico.2008.09.001),
*Science of Computer Programming* 74 (2009), 65–99. When do different
ways of scheduling the same transitions preserve what a component observes?

[Coincidence.lean](SC/Coincidence.lean) records the propositions as
`*_statement`. Lemma 2 is proved directly in [Runs.lean](SC/Runs.lean).
[Examples.lean](SC/Examples.lean) preserves counterexamples separately
from the proofs under revised hypotheses. See [Comparing Go and Lean](PROFILES.md)
for the executable comparison and its limits.

## Build

From the repository root:

    lake build SC
    lake env leanchecker SC

`lean-toolchain` pins `leanprover/lean4:v4.34.0`. The library uses Lean
core only (no Mathlib). The build also runs the `#guard` checks in
`SC/Examples.lean`.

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
| `Constraints.lean`, `Reach.lean` | C1–C17 (Sect. 4), decidable |
| `Runs.lean` | STSs, runs, stuttering equivalence, PLTL-X, Lemma 2 |
| `Coincidence.lean` | `IsStatechart`, the STSs, the statements of Sect. 5, corrected Lemma 1 |
| `Theorem1.lean` | Theorem 1 |
| `Theorem2.lean` | Theorems 2 and 7 |
| `Theorem3.lean` | Theorem 3 |
| `Theorem4.lean` | Theorem 4; the Statemate/seStatemate half of Theorem 8 |
| `Theorem5.lean` | Theorems 5 and 6, Corollary 4; Theorem 8 and Corollary 3 from Theorem 8 per run |
| `Theorem8.lean` | Theorem 8 per run, Corollary 3 |
| `Examples.lean` | Counterexamples; `#guard` checks against the Go tests |
| `WellFormed.lean` | `WellFormed` for the `Statechart` record of `Syntax.lean`; no result uses it |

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
Applying either a proof or a counterexample to the paper requires checking
its domain and scheduling assumptions.

## Results

Of twelve propositions in the model, Lemma 2 and Theorem 5 are proved.
Nine have counterexamples. Six have proved revisions, and the revisions
of Theorems 3, 4 and 8 require C1 (no completion transitions) in the
current proofs. Theorem 7 remains open in general.

Names are in namespace `SC`. Counterexample charts and disproofs are in
`SC.Examples`. Section numbers are the paper's.

| Result | Status | Lean |
|---|---|---|
| Lemma 1 (5.2) | Counterexample (in `lemma1Chart`, t: A → B from {root, P, A} leaves the root active but counts as entering it, so the sum is 2). CORRECTED AND PROVED (s is active after the steps iff the last step that enters or leaves s enters it, or no step does and s was active). | `lemma1_statement`, `Examples.lemma1_statement_false`; `mem_foldl_nextConfig`, `stepSequence_foldl` |
| Lemma 2 (5.5) | PROVED. | `lemma2` |
| Theorem 1 (5.2) | Counterexample ((ii) fails from the initial configuration of `twiceTriggered`, which meets C1–C6; with C6Strict and a legal configuration it fails on internal input, `internalInput`). CORRECTED AND PROVED (one reaction from a legal configuration, the same nonempty external input on both sides, C6Strict for C6; C4 is not used). The printed form, with the model's ⇝ (see Input), is proved for charts whose transitions generate no events. | `theorem1_statement`, `Examples.theorem1_statement_false`; `theorem1Strict_statement`, `Examples.theorem1Strict_statement_false`; `theorem1External_statement`, `theorem1External`; `theorem1_of_quiet` |
| Theorem 2 (5.2) | Counterexample (R_X requires equal stability, and in `twiceTriggered` a Statemate superstep changes X between two unstable valuations). CORRECTED AND PROVED (external input, C6Strict for C6, R_X without the stability conjunct; C4 is not used). | `theorem2_statement`, `Examples.theorem2_statement_false`; `theorem2External_statement`, `theorem2External` |
| Theorem 3 (5.3) | Counterexample (internal input {i, j} in `internalPair`, which meets C2–C12 and C6Strict). Corrected statement (one reaction from a stable legal configuration to nonempty external input, C6Strict): PROVED with C1; otherwise STATED ONLY (open: `theorem3Cascade_statement`, the steps of internal and completion transitions after the base case of the paper's proof). | `theorem3_statement`, `Examples.theorem3_statement_false`; `theorem3External_statement`, `theorem3External_of_c1`, `theorem3External_of_split`, `theorem3Split_of_cascade` |
| Theorem 4 (5.3) | Counterexample (R_X requires equal stability; `twoEvents`, which meets C1–C12). Corrected statement (external input, C6Strict, R_X without the stability conjunct): PROVED with C1; otherwise STATED ONLY (it follows from Theorem 4 per run, open as Theorem 3 is). | `theorem4_statement`, `Examples.theorem4_statement_false`; `theorem4External_statement`, `theorem4External_of_c1`, `theorem4External_of_runs`; `theorem4Runs_statement`, `theorem4Runs_of_c1` |
| Theorem 5 (5.4) | PROVED over the model's STSs, for either queue discipline; the UML run supplied is not shown to take its input from E (see Input). Also with a fair UML run, and for external input. | `theorem5_statement`, `theorem5`; `theorem5Fair_statement`, `theorem5Fair`; `theorem5External` |
| Theorem 6 (5.4) | Counterexample (in `pendingCompletion` a UML run receives events forever and never takes the enabled completion transition). Still false for fair runs without C10 (`completionPreempted`, which meets C8 and C13–C17). CORRECTED AND PROVED (fair UML runs, C10). Also for external input. | `theorem6_statement`, `Examples.theorem6_statement_false`; `theorem6FairPrinted_statement`, `Examples.theorem6FairPrinted_statement_false`; `theorem6Fair_statement`, `theorem6Fair`; `theorem6External` |
| Theorem 7 (5.5) | STATED ONLY (open with internal input; the paper derives it from Theorem 2, which has a counterexample in this model). Proved for external input with C6Strict, and per run. | `theorem7_statement`; `theorem7External_statement`, `theorem7External`; `theorem7Runs_statement`, `theorem7Runs` |
| Theorem 8 (5.5) | Counterexample (internal input in `internalJoin`, which meets C1–C17 and C6Strict, under `enqueue true`, which puts newly raised internal events ahead of queued ones; C17 asks only that internal events precede external ones). Still false for external input (`pendingCompletion`, which raises no internal events, so queue order does not matter). Corrected statement (external input, C6Strict, fair UML runs): PROVED with C1; otherwise STATED ONLY (it follows from Theorem 4 per run). The UML-to-Statemate half of Theorem 8 per run is proved without C1. | `theorem8_statement`, `Examples.theorem8_statement_false`; `theorem8External_statement`, `Examples.theorem8External_statement_false`; `theorem8Fair_statement`, `theorem8Fair_of_c1`, `theorem8Fair_of_theorem4Runs`; `theorem8Runs_statement`, `theorem8Runs_of_c1`, `theorem8RunsUML` |
| Corollary 3 (5.5) | Counterexample under `enqueue true` (`internalJoin` meets C1–C17; see Theorem 8). CORRECTED AND PROVED (external input, C6Strict for C6, fair UML runs). | `corollary3_statement`, `Examples.corollary3_statement_false`; `corollary3Fair_statement`, `corollary3Fair` |
| Corollary 4 (5.5) | Counterexample (it has no constraints; `descendantAndAncestor` meets C1–C16 except C13). Still false with the hypotheses of Theorems 5 and 6 (`pendingCompletion`). CORRECTED AND PROVED (hypotheses of Theorems 5 and 6, fair UML runs, φ over the states of SC). | `corollary4_statement`, `Examples.corollary4_statement_false`; `corollary4Intended_statement`, `Examples.corollary4Intended_statement_false`; `corollary4Fair_statement`, `corollary4Fair` |

Each counterexample chart is proved to satisfy `IsStatechart`
(`*_isStatechart`), and each disproof discharges every hypothesis of the
statement it refutes. `#guard`s near the end of `Examples.lean` check that
the counterexample charts generate only events in E (the events some
transition is triggered by), that the input of each witness reaction is
in E, and that the input or queue of each witness run is in E at its
first twelve valuations. That later valuations add no new event follows
from how the runs are defined, as a comment there says; no check covers
it. No witness lists an event twice in one →event move.

The open statements reduce as follows:

- `theorem3Cascade_statement` → `theorem3Split_statement`
  (`theorem3Split_of_cascade`) → `theorem3External_statement`
  (`theorem3External_of_split`). The one refutation known, `joinRace` (a
  comment in `Examples.lean`), needs fork targets that are not consistent,
  which Sect. 2.2.1 forbids.
- `theorem4Runs_statement` → `theorem4External_statement`
  (`theorem4External_of_runs`) and `theorem8Runs_statement`
  (`theorem8Runs_of_theorem4Runs`).
- `theorem8Runs_statement` → `theorem8Fair_statement`
  (`theorem8Fair_of_runs`).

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
| No input from E_int (`∀ e ∈ input, e ∉ internalEvents chart`, `ExternalMove`, `UMLExternalMove`) | Theorems 1–4, 8, Corollary 3; the Theorem 7 variant | `theorem1Strict_statement_false`, `theorem3_statement_false`, `theorem8_statement_false`. The →event transitions take any events of E (3.2–3.4); the proofs of Theorems 1 and 3 take external events (5.2, 5.3). |
| `LegalConfiguration` of the start | Theorems 1, 3 | Steps are taken in a configuration (2.2.2), a maximal consistent set (2.1.2); `legalConfiguration_iff`. `theorem1_ii_fails_off_configurations` refutes (ii) from an illegal one. |
| `C6Strict`, C6 without t1 ≠ t2 | Theorems 1–4, 8, Corollary 3; the Theorem 7 variant | `theorem1_statement_false`: `twiceTriggered` meets C6 but not C6Strict. Theorem 8 omits C6; its proof uses Theorem 4, which assumes it. |
| `ComponentRelation X`, R_X without the stability conjunct | Theorems 2, 4 | `theorem2_statement_false`, `theorem4_statement_false` |
| Fair UML runs (`UMLFair`, `FairModels`): infinitely many steps | Theorems 6, 8, Corollaries 3, 4 | `theorem6_statement_false`, `theorem8External_statement_false`, `corollary4Intended_statement_false`: a UML run receives events forever and never takes a pending step (3.4). Corollary 3 takes it from Theorem 8, from which the paper derives it (5.5). |
| C10 | Theorem 6 | `theorem6FairPrinted_statement_false`; the paper's proof says C10 is not needed (5.4) |
| Hypotheses of Theorems 5 and 6; φ over the states of SC | Corollary 4 | `corollary4_statement_false`; the paper derives it from Theorems 5 and 6 and writes φ(SC) (5.5) |

C1 (no completion transitions) is added only in the `*_of_c1` theorems.
For charts without completion transitions, `theorem3External_of_c1`,
`theorem4External_of_c1` and `theorem8Fair_of_c1` prove the open
corrected statements of Theorems 3, 4 and 8 (`theorem3External_statement`,
`theorem4External_statement`, `theorem8Fair_statement`), and
`theorem4Runs_of_c1` and `theorem8Runs_of_c1` the per-run statements
`theorem4Runs_statement` and `theorem8Runs_statement`.

## Paper and Go

`Reactions.lean` gives executable `runFixpoint`, `runStatemate`,
`runSingleEvent` and `runUML`, written after `runFixpoint`,
`runStatemateReaction`, `runSingleEventStatemate` and `runUML` in
`semantics/v1/reconciled.go`. Each reaction `runFixpoint` returns for
nonempty input is a fixpoint reaction (`runFixpoint_sound`). Each
reaction the other three return that is not marked `diverged` (cut off
by the fuel bound or by a repeated valuation) is a reaction of its
semantics (`runStatemate_sound`, `runSingleEvent_sound`,
`runUML_sound`). `runFixpoint` and `runStatemate` sort and deduplicate
the input first. `Examples.lean` replays charts from the Go tests with
`#guard`.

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

### Deciding reachability

[Reach.lean](SC/Reach.lean) specifies bounded paths by `reachWithin`.
The evaluator shares the reachable intermediate nodes at each depth.
`row_eq` proves by induction that the computed predicate and list agree
with the specification. `transGen_iff_reachable` justifies the finite
bound. For C12, `precEdges_eq` in [Constraints.lean](SC/Constraints.lean)
shows that membership in the precomputed edge list decides `precIn`.

## Trust base

The audited theorems use at most `propext`, `Classical.choice` and
`Quot.sound`. The sources contain no
`sorry`, `admit`, `axiom`, `native_decide`, `bv_decide`, `implemented_by`
or `@[extern]`. `decide +kernel` in `Examples.lean` reduces in the kernel
and adds no axioms. The `#guard` checks run in the interpreter; no theorem
depends on them.

To check a declaration:

    printf 'import SC\n#print axioms SC.theorem5\n' | lake env lean --stdin

The kernel does not check that the definitions say what the paper says.
The comment on each printed statement cites its section.
