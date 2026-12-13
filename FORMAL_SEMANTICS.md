# Formal Semantics of Statecharts

This document provides a formal mathematical definition of the semantics of statecharts as implemented in this library. The formalism follows the approach outlined in Harel's original paper [1] and subsequent formalizations [2,3].

## Basic Definitions

### Statechart Structure

A statechart $SC$ is formally defined as a tuple:

$$SC = (S, \rho, \psi, \delta, \gamma, \lambda, \sigma_0)$$

Where:
- $S$ is a finite set of states
- $\rho \subseteq S \times S$ is the hierarchy relation where $(s, s') \in \rho$ indicates $s'$ is a substate of $s$
- $\psi: S \rightarrow \{BASIC, NORMAL, PARALLEL\}$ is a function that assigns a type to each state
- $\delta \subseteq \mathbb{P}(S) \times (E \cup \{\varepsilon\}) \times G \times A \times \mathbb{P}(S) \times \mathbb{Z}$ is the transition relation where $E$ is the set of events, $\varepsilon$ marks an eventless transition, $G$ is the set of guards, $A$ is the set of actions, and the last component is the transition's explicit priority (default 0). A transition has a nonempty set of sources and a possibly empty set of targets.
- $\gamma: S \rightarrow A^* $ maps states to entry/exit actions
- $\lambda: S \rightarrow \mathbb{P}(S)$ maps OR-states to their default substate
- $\sigma_0 \in \mathbb{P}(S)$ is the initial configuration

### Configuration Semantics

A configuration $\sigma \subseteq S$ is a set of states that satisfies the following properties:

1. **Root inclusion**: The root state $r \in \sigma$
2. **Parent inclusion**: $\forall s \in \sigma, s \neq r \implies \exists s' \in \sigma: (s', s) \in \rho$
3. **OR-state child inclusion**: $\forall s \in \sigma, \psi(s) = NORMAL \implies |\{s' \in \sigma : (s, s') \in \rho\}| = 1$
4. **AND-state children inclusion**: $\forall s \in \sigma, \psi(s) = PARALLEL \implies \{s' : (s, s') \in \rho\} \subseteq \sigma$

### Step Semantics

The engine follows the SCXML algorithm. A microstep takes a set of
transitions from a configuration $\sigma$; a macrostep processes one event
as a sequence of microsteps.

For a transition $t = (S_{src}, e, g, a, T, p)$ define:

- the **domain** $dom(t)$: the innermost OR state (or the root) that
  properly contains every state in $S_{src} \cup T$. A targetless
  transition ($T = \emptyset$) has no domain.
- the **exit set** $exit(t, \sigma) = \{s \in \sigma : s \text{ is a proper
  descendant of } dom(t)\}$, empty for a targetless transition.

A microstep in configuration $\sigma$ for event $e$ (or $\varepsilon$):

1. **Enabled transitions**: $t$ is enabled if its event is $e$,
   $S_{src} \subseteq \sigma$, and $g$ evaluates to true. A transition with
   several sources is a join: every source must be active. A guard that
   cannot be evaluated disables only its own transition.

2. **Selection**: for each active atomic state $s$, in document order,
   choose the enabled transition whose source is $s$ or an ancestor of $s$
   with the highest priority $p$, then the deepest source, then the first
   in document order. Two chosen transitions **conflict** when their exit
   sets intersect. Of two conflicting transitions, $t_1$ **preempts** $t_2$
   if $p_1 > p_2$, or $p_1 = p_2$ and a source of $t_1$ is a proper
   descendant of a source of $t_2$; otherwise the one chosen first wins.
   The result is conflict-free and is taken in document order.

3. **Execution**:
   - Record the history of every exited state that has substates.
   - Exit $\bigcup_t exit(t, \sigma)$ innermost first, running exit actions.
   - Run the actions of each selected transition.
   - Enter the targets, the states between each target and its domain, and
     their default completions (or recorded history), outermost first,
     running entry actions.
   - When an OR state's active child is a final state, raise the internal
     event $done.state.s$; when every region of a parallel state is
     complete, raise it for the parallel state. When the top state
     completes, the machine halts.

A **macrostep** for external event $e$ takes the microstep for $e$, then
repeatedly takes eventless microsteps and, when none are enabled, the
microstep for the next raised internal event, until neither applies. The
resulting configuration is stable. A macrostep that has not settled after
1000 microsteps fails. Each microstep is recorded in the step history.

Starting a machine enters its initial configuration outermost first,
runs entry actions, and records `__START__`. If the top state is already
complete, the machine records `__FINAL__` and halts immediately. Otherwise
it settles as a macrostep with no external event. Both startup and any
resulting internal steps belong to macrostep zero.

## Orthogonal Regions

For a state $s$ with $\psi(s) = PARALLEL$ (also known as ORTHOGONAL), all child states are active simultaneously:

1. **Joint microsteps**: transitions in different regions whose exit sets do not intersect are taken together in one microstep.
2. **Cross-region transitions**: a transition that leaves the parallel state exits every region, so it conflicts with any transition inside it.
3. **Joins**: a transition with sources in several regions is enabled only when all of them are active.

## Extensions

### History States

For a state $s$ with a history state $h$, the history mechanism is defined as:

$$\lambda_H(s, \sigma) = \begin{cases}
  \{s' \in \sigma : (s, s') \in \rho\} & \text{if} \exists s' \in \sigma : (s, s') \in \rho \\
  \lambda(s) & \text{otherwise}
\end{cases}$$

### Event Processing

Events are processed in run-to-completion order:

1. An event is processed as a complete macrostep before the next event is considered.
2. Internal events raised during a macrostep are processed within it, after eventless transitions.
3. Every macrostep ends in a stable configuration, where no eventless transition is enabled and no internal event is pending.

`EventProcessor` queues external events by priority and processes each one as a macrostep.

### Reconciled Semantics

`Reactions` implements the reconciled semantics of Eshuis [4], which is a separate model. It enumerates every possible step under the Fixpoint, STATEMATE, single-event STATEMATE and UML variants, instead of choosing one deterministically. In that model, two transitions conflict when their sources can be active together and their scopes are ancestrally related. As in the paper, the scope may be a source or target itself: the scope of a self-loop W → W on an OR state W is W, not W's parent as in Harel and Naamad's STATEMATE, so such a loop has the same STATEMATE priority as other transitions whose scope is W, such as one between two children of W. UML priority orders two transitions only when one source is nested inside the other. By default UML appends generated events to the queue, as in Sect. 3.4 of [4]; `ReconciledOptions.UMLInternalPriority` queues them ahead of all queued events to meet C17, which constrains the semantics rather than the chart, so a C17 report means the configured UML semantics does not meet it. `Reactions` does not check the paper's preconditions for a reaction. Under Fixpoint every runtime is stable, and with no events `Reactions` still takes one step, which may be empty or contain completion transitions, or, in a chart that violates C2, event transitions triggered by events the step generates. Under STATEMATE, external events given to an unstable runtime join the first step's input instead of waiting until the runtime is stable; single-event STATEMATE does the same for each event, and with no events returns the runtime unchanged. With no events, an empty queue and no enabled completion transitions, STATEMATE and UML return one reaction with no steps.

`TestSCXMLStepIsReconciledStep` compares, on a set of small charts, each microstep the SCXML engine takes with the steps the reconciled STATEMATE and UML semantics allow. The SCXML step is an allowed step except in two cases:

1. **STATEMATE, ancestor against descendant.** STATEMATE gives priority to the transition with the outer scope, so a transition from an OR state beats a conflicting one from its substate. SCXML gives priority to the inner source.
2. **UML, explicit priority.** The reconciled semantics has no explicit priority, and UML allows only the transition with the nested source. SCXML takes the transition with the higher explicit priority, even when its source is the outer one.

Both involve conflicting transitions on the same trigger with different sources or scopes. Constraint C13 of [4] rules those out. In every tested chart that meets all of the paper's constraints, the SCXML step is an allowed step under both variants. This is tested, not proved.

### Counterexamples in the Lean model

The [Lean model](Lean/README.md#results) gives counterexamples to nine of
twelve propositions formalized from Sect. 5 of [4]. The witnesses for
Theorem 8 and Corollary 3 depend on the queue order described below.
The model admits a wider input domain. See the [input assumptions](Lean/README.md#input)
before transferring these results to the paper. The [statements](Lean/SC/Coincidence.lean)
and [witnesses](Lean/SC/Examples.lean) are checked separately.

1. **Lemma 1.** In `lemma1Chart`, root{P{A, B}, C}, t: A → B leaves the root active, but the root is in dcomp({P, B}) and not in children*(P), so the sum is 1 − 0 + 1 = 2; the sum also counts a transition taken twice only once (`lemma1_statement_false`). `mem_foldl_nextConfig` replaces the sum: s is active after the steps exactly when the last step that enters or leaves s enters it, or no step does and s was active.
2. **Theorem 1.** `twiceTriggered` meets C1–C6, yet e triggers the self-loop v twice, so STATEMATE takes t: s0 → s and then u: s → s2 on the two i events it raises, while the one fixpoint step takes v once and cannot take u, since s is not active before it (`theorem1_statement_false`). The paper's C6 compares only two different transitions. A strict C6 also pairs a transition with itself, and `CheckReconciledConstraints` checks the strict form. `TestReactionsTheorem1Counterexample` runs the same chart through `Reactions`: the fixpoint reaction ends in s, the STATEMATE reaction takes 4 steps and ends in s2, and apart from C15 and C17, which Theorem 1 does not assume, the only violation reported is the strict C6. Strict C6 is not enough when the input contains internal events (`internalInput`, `theorem1Strict_statement_false`). `theorem1External_statement` adds one reaction from a legal configuration, the same nonempty input with no internal events on both sides, and strict C6.
3. **Theorem 2.** R_X requires related valuations to agree on stability, and the STATEMATE run of `twiceTriggered` leaves s0 between two unstable valuations, which no fixpoint run can match because a fixpoint run reaches an unstable valuation only from a stable one (`theorem2_statement_false`). `theorem2External_statement` adds input with no internal events and strict C6, and drops the stability conjunct from R_X (`ComponentRelation`).
4. **Theorem 3.** In `internalPair`, which meets C2–C12 and strict C6, STATEMATE takes ti and tj together on the internal input {i, j}, while single-event STATEMATE handles one event first and the event it raises takes tk or tl out of the other's source (`theorem3_statement_false`). `theorem3External_statement` adds one reaction from a stable legal configuration to nonempty input with no internal events, and strict C6.
5. **Theorem 4.** In `twoEvents`, which meets C1–C12, STATEMATE leaves a1 on input {e1, e2} into an unstable valuation, while every single-event STATEMATE step that leaves a1 reaches a stable one, so the stability conjunct of R_X cannot be matched (`theorem4_statement_false`). `theorem4External_statement` adds input with no internal events and strict C6, and drops the stability conjunct.
6. **Theorem 6.** UML accepts events in unstable valuations, so in `pendingCompletion` a run that receives x forever never takes the enabled completion transition tc, which every single-event STATEMATE run takes at once (`theorem6_statement_false`); with fair runs it still fails without C10, since in `completionPreempted` UML takes the completion transition tc where single-event STATEMATE takes the conflicting ti that has priority (`theorem6FairPrinted_statement_false`). `theorem6Fair_statement` adds fair UML runs, which take infinitely many steps, and C10.
7. **Theorem 8.** In `internalJoin`, which meets C1–C17 and strict C6, STATEMATE on the internal input {i, j} reaches a2 and b2 together and then x1 through a join, while UML with internal priority handles the raised k or l before the other input event and never enters x1 (`theorem8_statement_false`). The Lean model puts newly raised internal events ahead of internal events already queued; C17 asks only that internal events precede external ones, and with first-in first-out order among internal events UML can take i and j first, reach a2 and b2, and enter x1. With external input Theorem 8 fails on `pendingCompletion` without that queue order (`theorem8External_statement_false`); that the printed statement follows is not itself checked in Lean. `theorem8Fair_statement` adds input with no internal events, strict C6 and fair UML runs.
8. **Corollary 3.** `internalJoin` refutes it as it refutes Theorem 8, with the formula G ¬in(x1) over the sequential component RX (`corollary3_statement_false`), and so only under the same queue order; `pendingCompletion` violates C1 and cannot replace it. `corollary3Fair_statement` adds input with no internal events, strict C6 and fair UML runs.
9. **Corollary 4.** It is printed without hypotheses, and in `descendantAndAncestor`, which meets C1–C16 except C13, single-event STATEMATE never enters Idle while UML does (`corollary4_statement_false`); with the hypotheses of Theorems 5 and 6 (`corollary4Intended_statement`) it still fails on `pendingCompletion` (`corollary4Intended_statement_false`). `corollary4Fair_statement` adds the hypotheses of Theorems 5 and 6, fair UML runs, and formulas over the states of the chart.

Lemma 2, Theorem 5 and every corrected statement above are proved in Lean, except that those of Theorems 3, 4 and 8 are proved only with C1 (`theorem3External_of_c1`, `theorem4External_of_c1`, `theorem8Fair_of_c1`) and are otherwise stated only, and Theorem 7 as printed is stated only; apart from Lemma 2, `mem_foldl_nextConfig` and `theorem1External`, the proofs are about the Lean model's transition systems, which accept more input than the paper's.

## References

[1] D. Harel, "Statecharts: A Visual Formalism for Complex Systems," Science of Computer Programming, vol. 8, no. 3, pp. 231-274, 1987.

[2] M. von der Beeck, "A Structured Operational Semantics for UML-Statecharts," Software and Systems Modeling, vol. 1, no. 2, pp. 130-141, 2002.

[3] E. Mikk, Y. Lakhnech, M. Siegel, "Hierarchical Automata as Model for Statecharts," in Advances in Computing Science - ASIAN'97, pp. 181-196, 1997.

[4] R. Eshuis, [Reconciling statechart semantics](https://doi.org/10.1016/j.scico.2008.09.001), Science of Computer Programming, vol. 74, no. 3, pp. 65-99, 2009.
