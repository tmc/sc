// Package semantics provides the core semantic operations for statecharts.
//
// # Reconciled Paper Semantics
//
// The package implements the four operational semantics that Rik Eshuis
// describes in "Reconciling statechart semantics".
//
//   - fixpoint
//   - Statemate
//   - single-event Statemate
//   - UML
//
// Use [Statechart.Reactions] or [Statechart.ReactionsWithOptions] when you
// need the paper's execution models. [MachineWrapper] and [EventProcessor]
// use the runtime selection rules below.
//
// Internal event generation for the paper semantics engine is represented by
// transition actions whose labels start with `raise:`, `emit:`, or `send:`.
//
// # Runtime selection
//
// For each active leaf, [MachineWrapper.Step] selects the enabled
// transition of highest priority from that leaf or one of its ancestors.
// Ties favor the deeper source and then the earlier transition in document
// order. [Statechart.ResolveConflicts] handles overlapping exit sets.
//
// # Event parameters and observations
//
// Use [MachineWrapper.StepEvent] to pass an event with parameters. Guards
// and CEL actions can read event.name and event.data. A CEL action returns
// a map of assignments to context. A guard or action with source text and
// no explicit expression type defaults to CEL.
//
// [MachineWrapper.Observe] evaluates a named expression over the current
// context and active states. Only observations can use in_state(label).
//
// To take a single step without starting a machine, use
// [Statechart.InitialConfiguration] and [Statechart.InitialContext] with
// [Statechart.FindEnabledTransitionsWithEvent] or
// [Statechart.ExecuteTransitionsWithEvent]. Read the result with
// [Statechart.Observe].
//
// # Entry/Exit Actions
//
// The runtime runs exit actions from the inside out, transition actions
// in document order, and entry actions from the outside in. The single-step
// API also runs registered actions named "exit_" or "entry_" followed by
// the state label.
//
// # Complex Transitions
//
// Advanced transition types are supported:
//
//   - Compound Transitions: Multiple atomic transitions executed atomically
//   - Cross-Region Transitions: Transitions that affect multiple orthogonal regions
//   - Hierarchical Transitions: Transitions crossing multiple hierarchy levels
//
// # Usage Examples
//
// Basic transition execution:
//
//	statechart := semantics.NewStatechart(protoStatechart)
//	result, err := statechart.ExecuteTransitions(config, context, "event_name")
//
// Register custom actions:
//
//	semantics.RegisterGlobalAction("my_action", func(ctx *structpb.Struct) error {
//		// Custom action logic
//		return nil
//	})
//
// Execute compound transitions:
//
//	compound := &semantics.CompoundTransition{
//		Label:       "compound_transition",
//		Transitions: []*sc.Transition{t1, t2},
//		Event:       "COMPOUND_EVENT",
//		Actions:     []*sc.Action{{Label: "compound_action"}},
//	}
//	result, err := statechart.ExecuteCompoundTransition(compound, config, context)
//
// # State Management
//
// The package provides comprehensive state hierarchy management including:
//
//   - Finding least common ancestors
//   - Determining ancestral relationships
//   - Checking orthogonality between states
//   - Configuration validation and default completion
package semantics
