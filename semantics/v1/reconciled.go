package semantics

import (
	"fmt"
	"slices"
	"sort"
	"strconv"
	"strings"

	"github.com/tmc/sc"
	"google.golang.org/protobuf/types/known/structpb"
)

// SemanticsVariant identifies one of the execution models formalized in
// Reconciling Statechart Semantics.
type SemanticsVariant int

const (
	// SemanticsFixpoint models the fixpoint semantics from Section 3.2.
	SemanticsFixpoint SemanticsVariant = iota
	// SemanticsStatemate models the Statemate semantics from Section 3.3.
	SemanticsStatemate
	// SemanticsSingleEventStatemate models the single-event Statemate variant
	// used in Section 4.2 and Section 5.
	SemanticsSingleEventStatemate
	// SemanticsUML models the UML semantics from Section 3.4.
	SemanticsUML
)

func (v SemanticsVariant) String() string {
	switch v {
	case SemanticsFixpoint:
		return "fixpoint"
	case SemanticsStatemate:
		return "statemate"
	case SemanticsSingleEventStatemate:
		return "single-event-statemate"
	case SemanticsUML:
		return "uml"
	default:
		return "unknown"
	}
}

// ReconciledOptions customizes the paper semantics engine.
type ReconciledOptions struct {
	// MaxSteps bounds superstep exploration. Zero selects a conservative default.
	MaxSteps int
	// MaxWork bounds the total search in one ReactionsWithOptions call,
	// across all event orders and branches. Zero leaves the search unlimited.
	// Work counts search nodes and elements scanned or copied in permutations,
	// queues, transition sets, snapshots and reaction paths. This deterministic
	// estimate excludes chart setup, guard and action evaluation, and
	// CheckReconciledConstraints. Time and memory vary with the chart.
	MaxWork int
	// UMLInternalPriority makes the UML semantics meet constraint C17:
	// events a step generates are queued ahead of all queued events,
	// so the most recently generated are processed first.
	// When false, generated events are appended, as in Sect. 3.4,
	// and CheckReconciledConstraints reports C17 for charts with both
	// external and internal transitions.
	UMLInternalPriority bool
}

// ReconciledRuntime is the machine snapshot used by the paper semantics engine.
type ReconciledRuntime struct {
	Configuration *sc.Configuration
	Context       *structpb.Struct
	Queue         []string
}

// ReconciledReaction is one possible reaction under a specific semantics.
type ReconciledReaction struct {
	Variant  SemanticsVariant
	Steps    []*sc.Step
	Final    *ReconciledRuntime
	Diverged bool
}

// Reactions enumerates the possible reactions under one of the semantics
// formalized in the paper.
//
// The implementation follows the paper's restricted syntax:
// transitions are triggered by a single event or by completion (empty event).
// Internal event generation is represented by transition actions whose labels
// use one of the prefixes "raise:", "emit:", or "send:". History
// pseudostates are outside that syntax: transitions into them are never
// taken.
//
// Reactions does not check the paper's preconditions for a reaction.
// ReconciledRuntime holds no input set, so under SemanticsFixpoint every
// runtime is stable, and Reactions takes one step whose input is the
// external events plus the events the step generates. With no events the
// paper has no reaction, but Reactions still takes such a step, which may
// be empty or contain completion transitions. In a chart that violates C2
// the step may also contain event transitions whose triggers the step
// itself generates, so an empty step and a nonempty one can both be
// reactions.
//
// Under SemanticsStatemate, from a stable runtime with no events Reactions
// returns one reaction with no steps. From an unstable runtime it takes the
// paper's steps until the runtime is stable, adding any external events to
// the first step's input, whereas the paper senses them only once the
// runtime is stable. SemanticsSingleEventStatemate does the same for each
// event in turn, in every order, but with no events it returns the runtime
// unchanged, without taking enabled completion transitions. SemanticsUML
// appends the external events to runtime.Queue, in every order, as the
// paper does; with no events, an empty queue and no enabled completion
// transitions it returns one reaction with no steps.
func (s *Statechart) Reactions(variant SemanticsVariant, runtime *ReconciledRuntime, externalEvents ...string) ([]*ReconciledReaction, error) {
	return s.ReactionsWithOptions(variant, runtime, ReconciledOptions{}, externalEvents...)
}

// ReactionsWithOptions enumerates possible reactions under a semantics variant
// using the provided execution options. Exceeding MaxWork returns an error
// and no reactions. Reaching MaxSteps still marks a branch as diverged.
func (s *Statechart) ReactionsWithOptions(variant SemanticsVariant, runtime *ReconciledRuntime, options ReconciledOptions, externalEvents ...string) ([]*ReconciledReaction, error) {
	if s == nil || s.Statechart == nil {
		return nil, fmt.Errorf("statechart is nil")
	}
	if options.MaxSteps <= 0 {
		options.MaxSteps = 256
	}
	if options.MaxWork < 0 {
		return nil, fmt.Errorf("negative reaction work limit %d", options.MaxWork)
	}

	rt, err := s.normalizedRuntime(runtime)
	if err != nil {
		return nil, err
	}

	engine := newReconciledEngine(s, options)
	if err := engine.spend(1 + len(externalEvents) + runtimeSize(rt)); err != nil {
		return nil, err
	}

	switch variant {
	case SemanticsFixpoint:
		return engine.runFixpoint(rt, externalEvents)
	case SemanticsStatemate:
		return engine.runStatemateReaction(rt, externalEvents)
	case SemanticsSingleEventStatemate:
		return engine.runSingleEventStatemate(rt, externalEvents)
	case SemanticsUML:
		return engine.runUML(rt, externalEvents)
	default:
		return nil, fmt.Errorf("unsupported semantics variant %q", variant)
	}
}

type reconciledEngine struct {
	statechart *Statechart
	x          *chartIndex
	options    ReconciledOptions
	work       int
}

// Charge before expanding a search node or allocating its results.
func (e *reconciledEngine) spend(n int) error {
	limit := e.options.MaxWork
	if limit == 0 {
		return nil
	}
	if n > limit-e.work {
		return fmt.Errorf("reaction work limit of %d exceeded", limit)
	}
	e.work += n
	return nil
}

func newReconciledEngine(s *Statechart, options ReconciledOptions) *reconciledEngine {
	return &reconciledEngine{
		statechart: s,
		x:          newChartIndex(s.RootState),
		options:    options,
	}
}

func (e *reconciledEngine) runFixpoint(runtime *ReconciledRuntime, externalEvents []string) ([]*ReconciledReaction, error) {
	input := uniqueSortedStrings(externalEvents)
	steps, err := e.validSteps(runtime.Configuration, runtime.Context, input, SemanticsFixpoint)
	if err != nil {
		return nil, err
	}

	var reactions []*ReconciledReaction
	for _, transitions := range steps {
		result, err := e.executeStep(runtime, input, transitions)
		if err != nil {
			return nil, err
		}
		reactions = append(reactions, &ReconciledReaction{
			Variant: SemanticsFixpoint,
			Steps:   []*sc.Step{result.step},
			Final: &ReconciledRuntime{
				Configuration: cloneConfiguration(result.configuration),
				Context:       e.statechart.cloneContext(result.context),
			},
		})
	}

	return dedupeReactions(reactions), nil
}

func (e *reconciledEngine) runStatemateReaction(runtime *ReconciledRuntime, externalEvents []string) ([]*ReconciledReaction, error) {
	input := uniqueSortedStrings(externalEvents)
	reactions, err := e.runStatemateSuperstep(runtime, input, nil, 0)
	if err != nil {
		return nil, err
	}
	for _, reaction := range reactions {
		reaction.Variant = SemanticsStatemate
	}
	return dedupeReactions(reactions), nil
}

func (e *reconciledEngine) runStatemateSuperstep(runtime *ReconciledRuntime, input []string, seen map[string]bool, depth int) ([]*ReconciledReaction, error) {
	if err := e.spend(1 + len(seen) + len(input) + runtimeSize(runtime)); err != nil {
		return nil, err
	}
	if depth >= e.options.MaxSteps {
		return []*ReconciledReaction{{
			Diverged: true,
			Final: &ReconciledRuntime{
				Configuration: cloneConfiguration(runtime.Configuration),
				Context:       e.statechart.cloneContext(runtime.Context),
			},
		}}, nil
	}

	if seen == nil {
		seen = make(map[string]bool)
	}
	key := statemateKey(runtime.Configuration, input)
	if seen[key] {
		return []*ReconciledReaction{{
			Diverged: true,
			Final: &ReconciledRuntime{
				Configuration: cloneConfiguration(runtime.Configuration),
				Context:       e.statechart.cloneContext(runtime.Context),
			},
		}}, nil
	}

	if stable, err := e.isStableStatemate(runtime.Configuration, runtime.Context, input); err != nil {
		return nil, err
	} else if stable {
		return []*ReconciledReaction{{
			Final: &ReconciledRuntime{
				Configuration: cloneConfiguration(runtime.Configuration),
				Context:       e.statechart.cloneContext(runtime.Context),
			},
		}}, nil
	}

	nextSeen := cloneSeen(seen)
	nextSeen[key] = true

	steps, err := e.validSteps(runtime.Configuration, runtime.Context, input, SemanticsStatemate)
	if err != nil {
		return nil, err
	}

	var reactions []*ReconciledReaction
	for _, transitions := range steps {
		result, err := e.executeStep(runtime, input, transitions)
		if err != nil {
			return nil, err
		}

		subRuntime := &ReconciledRuntime{
			Configuration: result.configuration,
			Context:       result.context,
		}
		subReactions, err := e.runStatemateSuperstep(subRuntime, result.generated, nextSeen, depth+1)
		if err != nil {
			return nil, err
		}
		for _, sub := range subReactions {
			reaction, err := e.join([]*sc.Step{result.step}, sub)
			if err != nil {
				return nil, err
			}
			reactions = append(reactions, reaction)
		}
	}

	return dedupeReactions(reactions), nil
}

func (e *reconciledEngine) runSingleEventStatemate(runtime *ReconciledRuntime, externalEvents []string) ([]*ReconciledReaction, error) {
	if len(externalEvents) == 0 {
		return []*ReconciledReaction{{
			Variant: SemanticsSingleEventStatemate,
			Final:   cloneRuntime(runtime),
		}}, nil
	}

	orders, err := e.uniquePermutations(externalEvents)
	if err != nil {
		return nil, err
	}
	var reactions []*ReconciledReaction
	for _, permutation := range orders {
		if err := e.spend(runtimeSize(runtime)); err != nil {
			return nil, err
		}
		current := []*ReconciledReaction{{
			Variant: SemanticsSingleEventStatemate,
			Final:   cloneRuntime(runtime),
		}}
		for _, event := range permutation {
			var next []*ReconciledReaction
			for _, prefix := range current {
				if prefix.Diverged {
					// Deduplication still visits each step.
					if err := e.spend(1 + len(prefix.Steps)); err != nil {
						return nil, err
					}
					next = append(next, prefix)
					continue
				}
				part, err := e.runStatemateSuperstep(prefix.Final, []string{event}, nil, 0)
				if err != nil {
					return nil, err
				}
				for _, suffix := range part {
					reaction, err := e.join(prefix.Steps, suffix)
					if err != nil {
						return nil, err
					}
					next = append(next, reaction)
				}
			}
			current = dedupeReactions(next)
		}
		reactions = append(reactions, current...)
	}

	for _, reaction := range reactions {
		reaction.Variant = SemanticsSingleEventStatemate
	}
	return dedupeReactions(reactions), nil
}

func (e *reconciledEngine) runUML(runtime *ReconciledRuntime, externalEvents []string) ([]*ReconciledReaction, error) {
	orders, err := e.uniquePermutations(externalEvents)
	if err != nil {
		return nil, err
	}
	var reactions []*ReconciledReaction
	for _, permutation := range orders {
		queued := cloneRuntime(runtime)
		queued.Queue = append(append([]string{}, runtime.Queue...), permutation...)
		part, err := e.runUMLQueue(queued, nil, 0)
		if err != nil {
			return nil, err
		}
		reactions = append(reactions, part...)
	}

	for _, reaction := range reactions {
		reaction.Variant = SemanticsUML
	}
	return dedupeReactions(reactions), nil
}

func (e *reconciledEngine) runUMLQueue(runtime *ReconciledRuntime, seen map[string]bool, depth int) ([]*ReconciledReaction, error) {
	if err := e.spend(1 + len(seen) + runtimeSize(runtime)); err != nil {
		return nil, err
	}
	if depth >= e.options.MaxSteps {
		return []*ReconciledReaction{{
			Diverged: true,
			Final:    cloneRuntime(runtime),
		}}, nil
	}

	if seen == nil {
		seen = make(map[string]bool)
	}
	key := umlKey(runtime.Configuration, runtime.Queue)
	if seen[key] {
		return []*ReconciledReaction{{
			Diverged: true,
			Final:    cloneRuntime(runtime),
		}}, nil
	}

	stable, err := e.isStableUML(runtime.Configuration, runtime.Context)
	if err != nil {
		return nil, err
	}
	if stable && len(runtime.Queue) == 0 {
		return []*ReconciledReaction{{
			Final: cloneRuntime(runtime),
		}}, nil
	}

	nextSeen := cloneSeen(seen)
	nextSeen[key] = true

	var (
		input []string
		tail  []string
	)
	variant := SemanticsUML
	if stable {
		input = []string{runtime.Queue[0]}
		tail = append([]string{}, runtime.Queue[1:]...)
	} else {
		input = nil
		tail = append([]string{}, runtime.Queue...)
	}

	steps, err := e.validSteps(runtime.Configuration, runtime.Context, input, variant)
	if err != nil {
		return nil, err
	}

	var reactions []*ReconciledReaction
	for _, transitions := range steps {
		result, err := e.executeStep(runtime, input, transitions)
		if err != nil {
			return nil, err
		}

		queues, err := e.enqueueGenerated(tail, result.generated)
		if err != nil {
			return nil, err
		}
		for _, queue := range queues {
			subRuntime := &ReconciledRuntime{
				Configuration: result.configuration,
				Context:       result.context,
				Queue:         queue,
			}
			subReactions, err := e.runUMLQueue(subRuntime, nextSeen, depth+1)
			if err != nil {
				return nil, err
			}
			for _, sub := range subReactions {
				reaction, err := e.join([]*sc.Step{result.step}, sub)
				if err != nil {
					return nil, err
				}
				reactions = append(reactions, reaction)
			}
		}
	}

	return dedupeReactions(reactions), nil
}

func (e *reconciledEngine) enqueueGenerated(existing, generated []string) ([][]string, error) {
	if len(generated) == 0 {
		if err := e.spend(1 + len(existing)); err != nil {
			return nil, err
		}
		return [][]string{append([]string{}, existing...)}, nil
	}
	orders, err := e.uniquePermutations(generated)
	if err != nil {
		return nil, err
	}

	var queues [][]string
	for _, permutation := range orders {
		if err := e.spend(1 + len(existing) + len(permutation)); err != nil {
			return nil, err
		}
		if e.options.UMLInternalPriority {
			queue := append([]string{}, permutation...)
			queue = append(queue, existing...)
			queues = append(queues, queue)
			continue
		}

		queue := append([]string{}, existing...)
		queue = append(queue, permutation...)
		queues = append(queues, queue)
	}
	return dedupeQueues(queues), nil
}

func (e *reconciledEngine) validSteps(config *sc.Configuration, context *structpb.Struct, input []string, variant SemanticsVariant) ([][]*sc.Transition, error) {
	var (
		candidates []*sc.Transition
		err        error
	)
	switch variant {
	case SemanticsFixpoint:
		candidates, err = e.relevantTransitions(config, context)
	default:
		candidates, err = e.enabledTransitions(config, context, input)
	}
	if err != nil {
		return nil, err
	}

	if len(candidates) == 0 && len(input) == 0 && variant != SemanticsFixpoint {
		return nil, nil
	}

	subsets, err := e.consistentSubsets(candidates)
	if err != nil {
		return nil, err
	}
	var steps [][]*sc.Transition
	for _, subset := range subsets {
		if err := e.spend(1 + len(input) + len(subset)); err != nil {
			return nil, err
		}
		effectiveInput := uniqueSortedStrings(input)
		if variant == SemanticsFixpoint {
			effectiveInput = unionStrings(effectiveInput, e.generatedEvents(subset))
		}

		ok, err := e.isStep(subset, config, context, effectiveInput, variant)
		if err != nil {
			return nil, err
		}
		if ok {
			steps = append(steps, cloneTransitions(subset))
		}
	}

	if len(steps) == 0 {
		return nil, fmt.Errorf("no valid step for %s semantics", variant)
	}

	return dedupeTransitionSets(steps), nil
}

func (e *reconciledEngine) isStep(transitions []*sc.Transition, config *sc.Configuration, context *structpb.Struct, input []string, variant SemanticsVariant) (bool, error) {
	enabled, err := e.enabledTransitions(config, context, input)
	if err != nil {
		return false, err
	}
	enabledSet := transitionSet(enabled)
	for _, transition := range transitions {
		if !enabledSet[transition] {
			return false, nil
		}
	}

	consistent, err := e.transitionsConsistent(transitions)
	if err != nil || !consistent {
		return false, err
	}

	maximal, err := e.isMaximal(transitions, enabled)
	if err != nil || !maximal {
		return false, err
	}

	return e.validPriority(transitions, enabled, variant)
}

func (e *reconciledEngine) validPriority(step, enabled []*sc.Transition, variant SemanticsVariant) (bool, error) {
	stepSet := transitionSet(step)
	for _, inStep := range step {
		if err := e.spend(len(enabled)); err != nil {
			return false, err
		}
		for _, candidate := range enabled {
			if stepSet[candidate] {
				continue
			}
			higher, err := e.higherPriority(candidate, inStep, variant)
			if err != nil {
				return false, err
			}
			if higher {
				return false, nil
			}
		}
	}
	return true, nil
}

func (e *reconciledEngine) higherPriority(left, right *sc.Transition, variant SemanticsVariant) (bool, error) {
	switch variant {
	case SemanticsFixpoint, SemanticsStatemate, SemanticsSingleEventStatemate:
		leftScope, err := e.scope(left)
		if err != nil {
			return false, err
		}
		rightScope, err := e.scope(right)
		if err != nil {
			return false, err
		}
		if leftScope == rightScope {
			return false, nil
		}
		return e.strictAncestor(leftScope, rightScope)
	case SemanticsUML:
		return e.sourcesNestedInside(left, right)
	default:
		return false, fmt.Errorf("unsupported semantics variant %q", variant)
	}
}

func (e *reconciledEngine) executeStep(runtime *ReconciledRuntime, input []string, transitions []*sc.Transition) (*stepResult, error) {
	if err := e.spend(1 + len(input) + len(transitions) + runtimeSize(runtime)); err != nil {
		return nil, err
	}
	newContext := e.statechart.cloneContext(runtime.Context)
	for _, transition := range transitions {
		for _, action := range transition.Actions {
			if isGeneratedEventAction(action) {
				continue
			}
			if err := e.statechart.ExecuteAction(action, newContext); err != nil {
				return nil, fmt.Errorf("execute action %s: %w", action.Label, err)
			}
		}
	}

	nextConfig, err := e.nextConfiguration(runtime.Configuration, transitions)
	if err != nil {
		return nil, err
	}

	step := &sc.Step{
		Events:                 eventsFromLabels(input),
		Transitions:            cloneTransitions(transitions),
		StartingConfiguration:  cloneConfiguration(runtime.Configuration),
		ResultingConfiguration: cloneConfiguration(nextConfig),
		Context:                e.statechart.cloneContext(newContext),
	}

	return &stepResult{
		step:          step,
		configuration: nextConfig,
		context:       newContext,
		generated:     e.generatedEvents(transitions),
	}, nil
}

func (e *reconciledEngine) nextConfiguration(config *sc.Configuration, transitions []*sc.Transition) (*sc.Configuration, error) {
	if len(transitions) == 0 {
		return cloneConfiguration(config), nil
	}

	current := configurationSet(config)
	for _, transition := range transitions {
		scope, err := e.scope(transition)
		if err != nil {
			return nil, err
		}
		for s := range current {
			if e.within(StateLabel(s), scope) {
				delete(current, s)
			}
		}
	}

	for _, transition := range transitions {
		enters, err := e.enteredStates(transition)
		if err != nil {
			return nil, err
		}
		for _, state := range enters {
			current[string(state)] = true
		}
	}

	return e.configurationFromSet(current)
}

func (e *reconciledEngine) enteredStates(transition *sc.Transition) ([]StateLabel, error) {
	if e.hasHistoryTargets(transition) {
		return nil, fmt.Errorf("history pseudostates are not part of the paper's core syntax")
	}

	target := &sc.Configuration{
		States: stateRefs(transition.To),
	}
	completed, err := DefaultCompletion(e.statechart, target)
	if err != nil {
		return nil, err
	}

	scope, err := e.scope(transition)
	if err != nil {
		return nil, err
	}
	var entered []StateLabel
	for _, state := range completed.States {
		if e.within(StateLabel(state.Label), scope) {
			entered = append(entered, StateLabel(state.Label))
		}
	}
	return entered, nil
}

func (e *reconciledEngine) scope(transition *sc.Transition) (StateLabel, error) {
	all := make([]StateLabel, 0, len(transition.From)+len(transition.To))
	for _, source := range transition.From {
		all = append(all, StateLabel(source))
	}
	for _, target := range transition.To {
		all = append(all, StateLabel(target))
	}
	if len(all) == 0 {
		return "", fmt.Errorf("transition %q has no states", transition.Label)
	}
	for _, s := range all {
		if _, err := e.state(s); err != nil {
			return "", err
		}
	}

	// The scope is the innermost OR state (or the root) containing all of
	// the transition's states. As in the paper, the scope may be a source
	// or target itself: the scope of a self-loop W -> W on an OR state W is
	// W, not W's parent as in Harel and Naamad's STATEMATE. Such a loop has
	// the same STATEMATE priority as other transitions whose scope is W, such
	// as one between two children of W.
	scope := e.x.states[string(all[0])]
	for _, s := range all[1:] {
		for !e.within(s, StateLabel(scope.Label)) {
			scope = e.x.parent[scope.Label]
		}
	}
	for scope.Type != sc.StateTypeNormal && scope != e.x.root {
		scope = e.x.parent[scope.Label]
	}
	return StateLabel(scope.Label), nil
}

// state returns the state labeled s.
func (e *reconciledEngine) state(s StateLabel) (*sc.State, error) {
	st := e.x.states[string(s)]
	if st == nil {
		return nil, fmt.Errorf("state '%s' not found", s)
	}
	return st, nil
}

// within reports whether s is outer or one of its descendants.
func (e *reconciledEngine) within(s, outer StateLabel) bool {
	return s == outer || e.x.isDescendant(string(s), string(outer))
}

// contains reports whether s is outer or one of its descendants, and
// fails if either state does not exist.
func (e *reconciledEngine) contains(outer, s StateLabel) (bool, error) {
	if _, err := e.state(outer); err != nil {
		return false, err
	}
	if _, err := e.state(s); err != nil {
		return false, err
	}
	return e.within(s, outer), nil
}

// ancestrallyRelated reports whether one of a and b contains the other.
func (e *reconciledEngine) ancestrallyRelated(a, b StateLabel) (bool, error) {
	if ok, err := e.contains(a, b); err != nil || ok {
		return ok, err
	}
	return e.within(a, b), nil
}

// orthogonal reports whether a and b are in different regions of a
// parallel state.
func (e *reconciledEngine) orthogonal(a, b StateLabel) (bool, error) {
	related, err := e.ancestrallyRelated(a, b)
	if err != nil || related {
		return false, err
	}
	lca := e.x.parent[string(a)]
	for !e.within(b, StateLabel(lca.Label)) {
		lca = e.x.parent[lca.Label]
	}
	return lca.Type == sc.StateTypeParallel, nil
}

// consistent reports whether states can be active together: every pair
// is ancestrally related or orthogonal.
func (e *reconciledEngine) consistent(states []StateLabel) (bool, error) {
	for i, a := range states {
		for _, b := range states[i+1:] {
			related, err := e.ancestrallyRelated(a, b)
			if err != nil {
				return false, err
			}
			if related {
				continue
			}
			if orthogonal, err := e.orthogonal(a, b); err != nil || !orthogonal {
				return false, err
			}
		}
	}
	return true, nil
}

func (e *reconciledEngine) relevantTransitions(config *sc.Configuration, context *structpb.Struct) ([]*sc.Transition, error) {
	if err := e.spend(len(e.statechart.Transitions)); err != nil {
		return nil, err
	}
	active := configurationSet(config)
	var relevant []*sc.Transition
	for _, transition := range e.statechart.Transitions {
		if e.hasHistoryTargets(transition) {
			continue
		}
		if !allSourcesActive(transition, active) {
			continue
		}
		guardPasses, err := e.guardPasses(transition, context, "")
		if err != nil {
			return nil, err
		}
		if guardPasses {
			relevant = append(relevant, transition)
		}
	}
	return relevant, nil
}

func (e *reconciledEngine) enabledTransitions(config *sc.Configuration, context *structpb.Struct, input []string) ([]*sc.Transition, error) {
	if err := e.spend(len(e.statechart.Transitions) + len(input)); err != nil {
		return nil, err
	}
	active := configurationSet(config)
	inputSet := stringSet(input)

	var enabled []*sc.Transition
	for _, transition := range e.statechart.Transitions {
		if e.hasHistoryTargets(transition) {
			continue
		}
		if !allSourcesActive(transition, active) {
			continue
		}
		if transition.Event != "" && !inputSet[transition.Event] {
			continue
		}
		guardPasses, err := e.guardPasses(transition, context, transition.Event)
		if err != nil {
			return nil, err
		}
		if guardPasses {
			enabled = append(enabled, transition)
		}
	}
	return enabled, nil
}

func (e *reconciledEngine) guardPasses(transition *sc.Transition, context *structpb.Struct, event string) (bool, error) {
	var evt *sc.Event
	if event != "" {
		evt = &sc.Event{Label: event}
	}
	return e.statechart.EvaluateGuardWithTransition(transition.Guard, context, evt, transition)
}

func (e *reconciledEngine) transitionsConsistent(transitions []*sc.Transition) (bool, error) {
	for i := range transitions {
		if err := e.spend(len(transitions) - i - 1); err != nil {
			return false, err
		}
		for j := i + 1; j < len(transitions); j++ {
			ok, err := e.transitionsPairConsistent(transitions[i], transitions[j])
			if err != nil {
				return false, err
			}
			if !ok {
				return false, nil
			}
		}
	}
	return true, nil
}

func (e *reconciledEngine) transitionsPairConsistent(left, right *sc.Transition) (bool, error) {
	if left == right {
		return true, nil
	}
	leftScope, err := e.scope(left)
	if err != nil {
		return false, err
	}
	rightScope, err := e.scope(right)
	if err != nil {
		return false, err
	}
	return e.orthogonal(leftScope, rightScope)
}

func (e *reconciledEngine) conflict(left, right *sc.Transition) (bool, error) {
	if left == right {
		return false, nil
	}
	var sources []StateLabel
	for _, source := range left.From {
		sources = append(sources, StateLabel(source))
	}
	for _, source := range right.From {
		sources = append(sources, StateLabel(source))
	}
	consistent, err := e.consistent(sources)
	if err != nil || !consistent {
		return false, err
	}

	leftScope, err := e.scope(left)
	if err != nil {
		return false, err
	}
	rightScope, err := e.scope(right)
	if err != nil {
		return false, err
	}
	return e.ancestrallyRelated(leftScope, rightScope)
}

func (e *reconciledEngine) isMaximal(step, enabled []*sc.Transition) (bool, error) {
	stepSet := transitionSet(step)
	for _, transition := range enabled {
		if stepSet[transition] {
			continue
		}
		withCandidate := append(cloneTransitions(step), transition)
		consistent, err := e.transitionsConsistent(withCandidate)
		if err != nil {
			return false, err
		}
		if consistent {
			return false, nil
		}
	}
	return true, nil
}

func (e *reconciledEngine) isStableStatemate(config *sc.Configuration, context *structpb.Struct, input []string) (bool, error) {
	if len(input) != 0 {
		return false, nil
	}
	enabled, err := e.enabledTransitions(config, context, nil)
	if err != nil {
		return false, err
	}
	return len(enabled) == 0, nil
}

func (e *reconciledEngine) isStableUML(config *sc.Configuration, context *structpb.Struct) (bool, error) {
	enabled, err := e.enabledTransitions(config, context, nil)
	if err != nil {
		return false, err
	}
	return len(enabled) == 0, nil
}

func (e *reconciledEngine) strictAncestor(ancestor, descendant StateLabel) (bool, error) {
	if ancestor == descendant {
		return false, nil
	}
	return e.contains(ancestor, descendant)
}

// sourcesNestedInside reports whether the sources of inner are nested
// inside those of outer: every minimal source of inner is a minimal source
// of outer or a descendant of one, and some minimal source of inner is not
// a minimal source of outer. Sources that are ancestors of other sources of
// the same transition are ignored, since they do not affect enabledness; on
// antichain source sets this is Lean's higherPriorityBySourceNesting.
func (e *reconciledEngine) sourcesNestedInside(inner, outer *sc.Transition) (bool, error) {
	innerSources, err := e.minimalSources(inner)
	if err != nil {
		return false, err
	}
	outerSources, err := e.minimalSources(outer)
	if err != nil {
		return false, err
	}
	for _, s := range innerSources {
		nested := false
		for _, o := range outerSources {
			ok, err := e.contains(o, s)
			if err != nil {
				return false, err
			}
			if ok {
				nested = true
				break
			}
		}
		if !nested {
			return false, nil
		}
	}
	for _, s := range innerSources {
		if !slices.Contains(outerSources, s) {
			return true, nil
		}
	}
	return false, nil
}

// minimalSources returns the sources of t that are not strict ancestors
// of other sources of t.
func (e *reconciledEngine) minimalSources(t *sc.Transition) ([]StateLabel, error) {
	var sources []StateLabel
	for _, s := range t.From {
		minimal := true
		for _, d := range t.From {
			ancestor, err := e.strictAncestor(StateLabel(s), StateLabel(d))
			if err != nil {
				return nil, err
			}
			if ancestor {
				minimal = false
				break
			}
		}
		if minimal {
			sources = append(sources, StateLabel(s))
		}
	}
	return sources, nil
}

func (e *reconciledEngine) generatedEvents(transitions []*sc.Transition) []string {
	generated := make(map[string]bool)
	for _, transition := range transitions {
		for _, event := range generatedEventsForTransition(transition) {
			generated[event] = true
		}
	}

	var events []string
	for event := range generated {
		events = append(events, event)
	}
	sort.Strings(events)
	return events
}

func (s *Statechart) normalizedRuntime(runtime *ReconciledRuntime) (*ReconciledRuntime, error) {
	if runtime == nil {
		initial, err := s.InitialConfiguration()
		if err != nil {
			return nil, err
		}
		return &ReconciledRuntime{
			Configuration: initial,
			Context: &structpb.Struct{
				Fields: make(map[string]*structpb.Value),
			},
		}, nil
	}

	config := cloneConfiguration(runtime.Configuration)
	if config == nil {
		initial, err := s.InitialConfiguration()
		if err != nil {
			return nil, err
		}
		config = initial
	}
	config, err := DefaultCompletion(s, config)
	if err != nil {
		return nil, err
	}

	context := s.cloneContext(runtime.Context)
	if context == nil {
		context = &structpb.Struct{Fields: make(map[string]*structpb.Value)}
	}

	return &ReconciledRuntime{
		Configuration: config,
		Context:       context,
		Queue:         append([]string{}, runtime.Queue...),
	}, nil
}

func (e *reconciledEngine) configurationFromSet(stateSet map[string]bool) (*sc.Configuration, error) {
	var states []*sc.StateRef
	for label := range stateSet {
		states = append(states, &sc.StateRef{Label: label})
	}

	sorted, err := TopologicalSort(e.statechart, states)
	if err != nil {
		return nil, err
	}
	return &sc.Configuration{States: sorted}, nil
}

type stepResult struct {
	step          *sc.Step
	configuration *sc.Configuration
	context       *structpb.Struct
	generated     []string
}

func runtimeSize(r *ReconciledRuntime) int {
	return len(r.Configuration.GetStates()) + len(r.Context.GetFields()) + len(r.Queue)
}

func cloneRuntime(runtime *ReconciledRuntime) *ReconciledRuntime {
	if runtime == nil {
		return nil
	}
	return &ReconciledRuntime{
		Configuration: cloneConfiguration(runtime.Configuration),
		Context:       cloneContextValue(runtime.Context),
		Queue:         append([]string{}, runtime.Queue...),
	}
}

func cloneContextValue(context *structpb.Struct) *structpb.Struct {
	if context == nil {
		return nil
	}
	fields := make(map[string]*structpb.Value, len(context.Fields))
	for key, value := range context.Fields {
		fields[key] = value
	}
	return &structpb.Struct{Fields: fields}
}

func cloneConfiguration(config *sc.Configuration) *sc.Configuration {
	if config == nil {
		return nil
	}
	states := make([]*sc.StateRef, 0, len(config.States))
	for _, state := range config.States {
		states = append(states, &sc.StateRef{Label: state.Label})
	}
	history := make(map[string]*sc.Configuration, len(config.History))
	for key, value := range config.History {
		history[key] = cloneConfiguration(value)
	}
	return &sc.Configuration{
		States:  states,
		History: history,
	}
}

func cloneTransitions(transitions []*sc.Transition) []*sc.Transition {
	if len(transitions) == 0 {
		return nil
	}
	out := make([]*sc.Transition, len(transitions))
	copy(out, transitions)
	return out
}

// join copies the whole path. Even a linear search can copy a quadratic
// number of steps while unwinding.
func (e *reconciledEngine) join(prefix []*sc.Step, suffix *ReconciledReaction) (*ReconciledReaction, error) {
	n := len(prefix) + len(suffix.Steps)
	if err := e.spend(1 + n + runtimeSize(suffix.Final)); err != nil {
		return nil, err
	}
	steps := make([]*sc.Step, 0, n)
	steps = append(steps, prefix...)
	steps = append(steps, suffix.Steps...)
	return &ReconciledReaction{
		Steps:    steps,
		Final:    cloneRuntime(suffix.Final),
		Diverged: suffix.Diverged,
	}, nil
}

func allSourcesActive(transition *sc.Transition, active map[string]bool) bool {
	if len(transition.From) == 0 {
		return false
	}
	for _, source := range transition.From {
		if !active[source] {
			return false
		}
	}
	return true
}

func configurationSet(config *sc.Configuration) map[string]bool {
	set := make(map[string]bool)
	if config == nil {
		return set
	}
	for _, state := range config.States {
		set[state.Label] = true
	}
	return set
}

func transitionSet(transitions []*sc.Transition) map[*sc.Transition]bool {
	set := make(map[*sc.Transition]bool, len(transitions))
	for _, transition := range transitions {
		set[transition] = true
	}
	return set
}

func stateRefs(labels []string) []*sc.StateRef {
	refs := make([]*sc.StateRef, 0, len(labels))
	for _, label := range labels {
		refs = append(refs, &sc.StateRef{Label: label})
	}
	return refs
}

func eventsFromLabels(labels []string) []*sc.Event {
	events := make([]*sc.Event, 0, len(labels))
	for _, label := range uniqueSortedStrings(labels) {
		events = append(events, &sc.Event{Label: label})
	}
	return events
}

func generatedEventsForTransition(transition *sc.Transition) []string {
	set := make(map[string]bool)
	for _, action := range transition.Actions {
		label := action.GetLabel()
		for _, prefix := range []string{"raise:", "emit:", "send:"} {
			if !strings.HasPrefix(label, prefix) {
				continue
			}
			event := strings.TrimSpace(strings.TrimPrefix(label, prefix))
			if event != "" {
				set[event] = true
			}
			break
		}
	}

	var events []string
	for event := range set {
		events = append(events, event)
	}
	sort.Strings(events)
	return events
}

func isGeneratedEventAction(action *sc.Action) bool {
	if action == nil {
		return false
	}
	for _, prefix := range []string{"raise:", "emit:", "send:"} {
		if strings.HasPrefix(action.Label, prefix) {
			return true
		}
	}
	return false
}

// hasHistoryTargets reports whether transition targets a history
// pseudostate, which is outside the paper's syntax.
func (e *reconciledEngine) hasHistoryTargets(transition *sc.Transition) bool {
	for _, target := range transition.To {
		if target == "" {
			return true
		}
		if h, err := e.statechart.IsHistoryState(StateLabel(target)); err == nil && h {
			return true
		}
	}
	return false
}

// consistentSubsets returns the subsets of transitions, including the
// empty one, whose members are pairwise consistent. Only these can be
// steps, and there are far fewer of them than subsets: transitions within
// one region are never consistent with each other.
func (e *reconciledEngine) consistentSubsets(transitions []*sc.Transition) ([][]*sc.Transition, error) {
	n := len(transitions)
	if err := e.spend(n); err != nil {
		return nil, err
	}
	ok := make([][]bool, n)
	for i := range n {
		if err := e.spend(n); err != nil {
			return nil, err
		}
		ok[i] = make([]bool, n)
		for j := range i {
			c, err := e.transitionsPairConsistent(transitions[i], transitions[j])
			if err != nil {
				return nil, err
			}
			ok[i][j] = c
		}
	}
	var subsets [][]*sc.Transition
	var chosen []int
	var walk func(i int) error
	walk = func(i int) error {
		if err := e.spend(1 + len(chosen)); err != nil {
			return err
		}
		if i == n {
			subset := make([]*sc.Transition, len(chosen))
			for k, c := range chosen {
				subset[k] = transitions[c]
			}
			subsets = append(subsets, subset)
			return nil
		}
		if err := walk(i + 1); err != nil {
			return err
		}
		for _, c := range chosen {
			if !ok[i][c] {
				return nil
			}
		}
		chosen = append(chosen, i)
		err := walk(i + 1)
		chosen = chosen[:len(chosen)-1]
		return err
	}
	if err := walk(0); err != nil {
		return nil, err
	}
	return subsets, nil
}

func uniqueSortedStrings(values []string) []string {
	set := make(map[string]bool, len(values))
	for _, value := range values {
		if value == "" {
			continue
		}
		set[value] = true
	}
	var out []string
	for value := range set {
		out = append(out, value)
	}
	sort.Strings(out)
	return out
}

func unionStrings(left, right []string) []string {
	return uniqueSortedStrings(append(append([]string{}, left...), right...))
}

func stringSet(values []string) map[string]bool {
	set := make(map[string]bool, len(values))
	for _, value := range values {
		set[value] = true
	}
	return set
}

// Walk in lexicographic order. Each distinct permutation takes at most
// a linear scan, even if all the values are equal.
func (e *reconciledEngine) uniquePermutations(values []string) ([][]string, error) {
	if err := e.spend(len(values)); err != nil {
		return nil, err
	}
	p := slices.Clone(values)
	sort.Strings(p)
	var out [][]string
	for {
		if err := e.spend(1 + len(p)); err != nil {
			return nil, err
		}
		out = append(out, append([]string{}, p...))

		// Increase the last element that can grow, then take the
		// smallest possible suffix.
		i := len(p) - 2
		for i >= 0 && p[i] >= p[i+1] {
			i--
		}
		if i < 0 {
			return out, nil
		}
		j := len(p) - 1
		for p[j] <= p[i] {
			j--
		}
		p[i], p[j] = p[j], p[i]
		slices.Reverse(p[i+1:])
	}
}

func statemateKey(config *sc.Configuration, input []string) string {
	return fmt.Sprintf("%s|%s", configKey(config), labelKey(uniqueSortedStrings(input)))
}

func umlKey(config *sc.Configuration, queue []string) string {
	return fmt.Sprintf("%s|%s", configKey(config), labelKey(queue))
}

func configKey(config *sc.Configuration) string {
	var labels []string
	if config != nil {
		for _, state := range config.States {
			labels = append(labels, state.Label)
		}
	}
	sort.Strings(labels)
	return labelKey(labels)
}

func cloneSeen(seen map[string]bool) map[string]bool {
	out := make(map[string]bool, len(seen))
	for key, value := range seen {
		out[key] = value
	}
	return out
}

func dedupeReactions(reactions []*ReconciledReaction) []*ReconciledReaction {
	seen := make(map[string]bool)
	var out []*ReconciledReaction
	for _, reaction := range reactions {
		key := reactionKey(reaction)
		if seen[key] {
			continue
		}
		seen[key] = true
		out = append(out, reaction)
	}
	return out
}

func dedupeTransitionSets(steps [][]*sc.Transition) [][]*sc.Transition {
	seen := make(map[string]bool)
	var out [][]*sc.Transition
	for _, step := range steps {
		key := transitionSetKey(step)
		if seen[key] {
			continue
		}
		seen[key] = true
		out = append(out, step)
	}
	return out
}

func dedupeQueues(queues [][]string) [][]string {
	seen := make(map[string]bool)
	var out [][]string
	for _, queue := range queues {
		key := labelKey(queue)
		if seen[key] {
			continue
		}
		seen[key] = true
		out = append(out, queue)
	}
	return out
}

func reactionKey(reaction *ReconciledReaction) string {
	var steps []string
	for _, step := range reaction.Steps {
		steps = append(steps, transitionSetKey(step.Transitions))
	}
	queue := ""
	finalConfig := ""
	if reaction.Final != nil {
		queue = labelKey(reaction.Final.Queue)
		finalConfig = configKey(reaction.Final.Configuration)
	}
	return fmt.Sprintf("%q|%t|%s|%s", steps, reaction.Diverged, finalConfig, queue)
}

func transitionSetKey(transitions []*sc.Transition) string {
	var labels []string
	for _, transition := range transitions {
		labels = append(labels, transition.Label)
	}
	sort.Strings(labels)
	return labelKey(labels)
}

// Quote labels that could be mistaken for separators or an empty set.
// Ordinary transition names stay readable in diagnostics.
func labelKey(labels []string) string {
	var b strings.Builder
	for i, label := range labels {
		if i > 0 {
			b.WriteByte(',')
		}
		if label == "" || strings.ContainsAny(label, ",|\"") {
			label = strconv.Quote(label)
		}
		b.WriteString(label)
	}
	return b.String()
}
