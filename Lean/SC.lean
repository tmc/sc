import SC.Syntax
import SC.Hierarchy
import SC.Reach
import SC.Semantics
import SC.Configuration
import SC.Step
import SC.HierarchyFacts
import SC.WellFormed
import SC.Legality
import SC.Progress
import SC.Reactions
import SC.Completeness
import SC.Constraints
import SC.Runs
import SC.Coincidence
import SC.Explore
import SC.Theorem1
import SC.Theorem2
import SC.Theorem3
import SC.Theorem4
import SC.Theorem5
import SC.Delivery
import SC.ExploreRuns
import SC.Theorem7
import SC.Theorem8
import SC.SingleTrigger
import SC.Examples
import SC.CompletionJoin
import SC.Crossed

/-!
# Statecharts

`SC.Chart` pairs a hierarchy of states with transitions. Check a chart
with `SC.IsStatechart`, compute a reaction with `SC.runStatemate`, and use
`SC.runStatemate_sound` and `SC.runStatemate_complete` to relate the
computed results to the rules. `SC.canFinishIn` checks a predicate
on final configurations. `SC.canFinishIn.statemate` turns a definite
answer into a proof about the corresponding reactions.

`SC.explore` searches across reactions. `SC.compareDelivery` finds a
shortest execution that reaches a state single-event delivery cannot.
`SC.explore_fair_iff` relates single-event reachability to fair UML runs
under the hypotheses of Theorems 5 and 6 with internal priority.

`SC.Coincidence` states the comparisons from Eshuis (2009), Sect. 5.
See `Lean/README.md` for the proofs, counterexamples and assumptions.
-/
