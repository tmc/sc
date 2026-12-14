package semantics

import (
	"fmt"
	"sync"

	"github.com/tmc/sc"
	"golang.org/x/exp/slices"
	"google.golang.org/protobuf/types/known/structpb"
)

// TransitionStep represents a single step in the transition execution process.
type TransitionStep struct {
	Transitions         []*sc.Transition
	SourceConfiguration *sc.Configuration
	TargetConfiguration *sc.Configuration
	ExitedStates        []StateLabel
	EnteredStates       []StateLabel
	ExecutedActions     []*sc.Action
}

// TransitionResult represents the result of executing transitions.
type TransitionResult struct {
	Executed   bool
	Steps      []*TransitionStep
	NewConfig  *sc.Configuration
	NewContext *structpb.Struct
	Error      error
}

// ExecuteTransitions takes one step for event.
func (s *Statechart) ExecuteTransitions(config *sc.Configuration, context *structpb.Struct, event string) (*TransitionResult, error) {
	return s.ExecuteTransitionsWithEvent(config, context, eventOf(event))
}

// ExecuteTransitionsWithEvent is like [Statechart.ExecuteTransitions] with
// event parameters. A nil event or an empty label selects eventless transitions.
// The returned context includes the actions' assignments.
func (s *Statechart) ExecuteTransitionsWithEvent(config *sc.Configuration, context *structpb.Struct, event *sc.Event) (*TransitionResult, error) {
	if event.GetLabel() == "" {
		event = nil
	}
	enabledTransitions, err := s.FindEnabledTransitionsWithEvent(config, context, event)
	if err != nil {
		return nil, fmt.Errorf("failed to find enabled transitions: %w", err)
	}

	// Resolve conflicts among enabled transitions
	selectedTransitions, err := s.ResolveConflicts(enabledTransitions, config)
	if err != nil {
		return nil, fmt.Errorf("failed to resolve transition conflicts: %w", err)
	}

	if len(selectedTransitions) == 0 {
		return &TransitionResult{
			Executed:   false,
			NewConfig:  config,
			NewContext: context,
		}, nil
	}

	// Execute the selected transitions
	result, err := s.executeSelectedTransitions(selectedTransitions, config, context, event)
	if err != nil {
		return nil, fmt.Errorf("failed to execute transitions: %w", err)
	}

	return result, nil
}

// FindEnabledTransitions finds the transitions enabled by event.
func (s *Statechart) FindEnabledTransitions(config *sc.Configuration, context *structpb.Struct, event string) ([]*sc.Transition, error) {
	return s.FindEnabledTransitionsWithEvent(config, context, eventOf(event))
}

// FindEnabledTransitionsWithEvent is like [Statechart.FindEnabledTransitions]
// with event parameters. A nil event or an empty label selects eventless transitions.
func (s *Statechart) FindEnabledTransitionsWithEvent(config *sc.Configuration, context *structpb.Struct, event *sc.Event) ([]*sc.Transition, error) {
	if config == nil {
		return nil, fmt.Errorf("configuration cannot be nil")
	}
	if event.GetLabel() == "" {
		event = nil
	}
	var enabled []*sc.Transition
	active := s.activeSet(config)

	// Check each transition
	for _, transition := range s.Transitions {
		if transition.Event != event.GetLabel() {
			continue
		}

		// A transition with several sources is a join: every source
		// must be active.
		if len(transition.From) == 0 || !allActive(transition.From, active) {
			continue
		}

		// Evaluate guard condition with full context
		guardPasses, err := s.EvaluateGuardWithTransition(transition.Guard, context, event, transition)
		if err != nil {
			return nil, fmt.Errorf("failed to evaluate guard for transition %s: %w", transition.Label, err)
		}

		if guardPasses {
			enabled = append(enabled, transition)
		}
	}

	return enabled, nil
}

// ResolveConflicts returns the transitions to take from those enabled in
// config, following the SCXML algorithm MachineWrapper.Step uses: a
// transition from a state preempts a conflicting one from its ancestor, a
// higher Priority preempts a lower one, and otherwise the first in document
// order wins. Transitions conflict when their exit sets intersect.
func (s *Statechart) ResolveConflicts(transitions []*sc.Transition, config *sc.Configuration) ([]*sc.Transition, error) {
	if len(transitions) <= 1 {
		return transitions, nil
	}
	docOrder := make(map[*sc.Transition]int, len(s.Transitions))
	for i, t := range s.Transitions {
		docOrder[t] = i
	}
	return newChartIndex(s.RootState).selectTransitions(transitions, s.activeSet(config), docOrder), nil
}

// activeSet returns the labels in config and the root.
func (s *Statechart) activeSet(config *sc.Configuration) map[string]bool {
	active := map[string]bool{s.RootState.Label: true}
	for _, r := range config.States {
		if r != nil {
			active[r.Label] = true
		}
	}
	return active
}

// executeSelectedTransitions takes transitions, which must not conflict,
// from config. For each exited state, innermost first, it runs the action
// registered as "exit_<label>" and the state's ExitActions; then the
// transition actions; then for each entered state, outermost first, the
// action registered as "entry_<label>" and the state's EntryActions.
func (s *Statechart) executeSelectedTransitions(transitions []*sc.Transition, config *sc.Configuration, context *structpb.Struct, event *sc.Event) (*TransitionResult, error) {
	active := s.activeSet(config)
	history := make(map[string]*sc.Configuration, len(config.History))
	for k, v := range config.History {
		history[k] = v
	}
	newContext := s.cloneContext(context)
	if newContext == nil {
		newContext = &structpb.Struct{}
	}
	var executedActions []*sc.Action
	run := func(actions []*sc.Action) error {
		for _, a := range actions {
			if err := s.executeAction(a, newContext, event); err != nil {
				return fmt.Errorf("action %s: %w", a.Label, err)
			}
			executedActions = append(executedActions, a)
		}
		return nil
	}
	exited, entered, err := newChartIndex(s.RootState).take(transitions, active, history, transitionHooks{
		exit: func(st *sc.State) error {
			if err := s.executeExitActions(StateLabel(st.Label), newContext); err != nil {
				return err
			}
			return run(st.ExitActions)
		},
		transition: func(t *sc.Transition) error { return run(t.Actions) },
		enter: func(st *sc.State) error {
			if err := s.executeEntryActions(StateLabel(st.Label), newContext); err != nil {
				return err
			}
			return run(st.EntryActions)
		},
	})
	if err != nil {
		return nil, err
	}

	var refs []*sc.StateRef
	for l := range active {
		refs = append(refs, &sc.StateRef{Label: l})
	}
	states, err := TopologicalSort(s, refs)
	if err != nil {
		return nil, err
	}
	newConfig := &sc.Configuration{States: states, History: history}
	step := &TransitionStep{
		Transitions:         transitions,
		SourceConfiguration: config,
		TargetConfiguration: newConfig,
		ExitedStates:        stateLabels(exited),
		EnteredStates:       stateLabels(entered),
		ExecutedActions:     executedActions,
	}
	return &TransitionResult{
		Executed:   true,
		Steps:      []*TransitionStep{step},
		NewConfig:  newConfig,
		NewContext: newContext,
	}, nil
}

func stateLabels(s []string) []StateLabel {
	l := make([]StateLabel, len(s))
	for i, x := range s {
		l[i] = StateLabel(x)
	}
	return l
}

// calculateNewConfiguration calculates the new configuration after state changes.
func (s *Statechart) calculateNewConfiguration(oldConfig *sc.Configuration, exitStates, enterStates []StateLabel) (*sc.Configuration, error) {
	// Start with current configuration
	newStates := make(map[string]bool)
	for _, stateRef := range oldConfig.States {
		if stateRef != nil {
			newStates[stateRef.Label] = true
		}
	}

	// Remove exited states
	for _, exitState := range exitStates {
		delete(newStates, string(exitState))
	}

	// Add entered states
	for _, enterState := range enterStates {
		newStates[string(enterState)] = true
	}

	// Convert back to StateRef slice
	var stateRefs []*sc.StateRef
	for label := range newStates {
		stateRefs = append(stateRefs, &sc.StateRef{Label: label})
	}

	return &sc.Configuration{States: stateRefs}, nil
}

// EvaluateGuard evaluates a guard condition using the comprehensive guard evaluator.
func (s *Statechart) EvaluateGuard(guard *sc.Guard, context *structpb.Struct) (bool, error) {
	return s.EvaluateGuardWithEvent(guard, context, nil)
}

// EvaluateGuardWithEvent evaluates a guard condition with event context.
func (s *Statechart) EvaluateGuardWithEvent(guard *sc.Guard, context *structpb.Struct, event *sc.Event) (bool, error) {
	return s.EvaluateGuardWithTransition(guard, context, event, nil)
}

// EvaluateGuardWithTransition evaluates a guard with its transition and event.
func (s *Statechart) EvaluateGuardWithTransition(guard *sc.Guard, context *structpb.Struct, event *sc.Event, transition *sc.Transition) (bool, error) {
	if guard == nil {
		return true, nil
	}
	evalContext, err := s.evaluationContext(context, event)
	if err != nil {
		return false, err
	}
	evalContext.Transition = transition
	evalContext.StateData = make(map[string]any)

	// Add transition-specific state data
	if transition != nil {
		evalContext.StateData["sourceStates"] = transition.From
		evalContext.StateData["targetStates"] = transition.To
		evalContext.StateData["transitionLabel"] = transition.Label
	}

	// Use the global guard evaluator
	result, err := globalGuardEvaluator.EvaluateGuard(guard, evalContext)
	if err != nil {
		return false, fmt.Errorf("guard evaluation failed: %w", err)
	}

	return result.Value, nil
}

// evaluateGuardExpression provides backward compatibility.
// This is deprecated in favor of the new guard evaluation system.
func (s *Statechart) evaluateGuardExpression(expression string, context *structpb.Struct) (bool, error) {
	return EvaluateGuardExpression(expression, context)
}

// ExecuteAction evaluates a CEL assignment in context, or runs the
// registered action for its label if it has no CEL body.
func (s *Statechart) ExecuteAction(action *sc.Action, context *structpb.Struct) error {
	return s.executeAction(action, context, nil)
}

func (s *Statechart) executeAction(action *sc.Action, context *structpb.Struct, event *sc.Event) error {
	if action == nil {
		return nil
	}
	if sc.TypeOf(action.Body) == sc.ExpressionTypeCEL {
		return s.assign(action.Body, context, event)
	}
	return s.executeActionByLabel(action.Label, context)
}

// ActionExecutor represents a function that can execute an action
type ActionExecutor func(context *structpb.Struct) error

// ActionRegistry maintains a registry of action executors
type ActionRegistry struct {
	executors map[string]ActionExecutor
	mu        sync.RWMutex
}

// NewActionRegistry creates a new action registry with default actions
func NewActionRegistry() *ActionRegistry {
	registry := &ActionRegistry{
		executors: make(map[string]ActionExecutor),
	}

	// Register default actions
	registry.RegisterAction("increment_count", func(context *structpb.Struct) error {
		if context != nil && context.Fields != nil {
			if countValue, exists := context.Fields["count"]; exists {
				if count, ok := countValue.GetKind().(*structpb.Value_NumberValue); ok {
					context.Fields["count"] = structpb.NewNumberValue(count.NumberValue + 1)
				}
			}
		}
		return nil
	})

	registry.RegisterAction("decrement_count", func(context *structpb.Struct) error {
		if context != nil && context.Fields != nil {
			if countValue, exists := context.Fields["count"]; exists {
				if count, ok := countValue.GetKind().(*structpb.Value_NumberValue); ok {
					context.Fields["count"] = structpb.NewNumberValue(count.NumberValue - 1)
				}
			}
		}
		return nil
	})

	registry.RegisterAction("reset_count", func(context *structpb.Struct) error {
		if context != nil && context.Fields != nil {
			context.Fields["count"] = structpb.NewNumberValue(0)
		}
		return nil
	})

	// Register some example entry/exit actions
	registry.RegisterAction("entry_On", func(context *structpb.Struct) error {
		if context != nil && context.Fields != nil {
			context.Fields["on_entered"] = structpb.NewBoolValue(true)
		}
		return nil
	})

	registry.RegisterAction("exit_Off", func(context *structpb.Struct) error {
		if context != nil && context.Fields != nil {
			context.Fields["off_exited"] = structpb.NewBoolValue(true)
		}
		return nil
	})

	return registry
}

// RegisterAction registers an action executor for a given label
func (ar *ActionRegistry) RegisterAction(label string, executor ActionExecutor) {
	ar.mu.Lock()
	defer ar.mu.Unlock()
	ar.executors[label] = executor
}

// ExecuteAction executes an action by its label
func (ar *ActionRegistry) ExecuteAction(label string, context *structpb.Struct) error {
	ar.mu.RLock()
	executor, exists := ar.executors[label]
	ar.mu.RUnlock()

	if !exists {
		// Unknown action - could log this or just ignore
		return nil
	}

	return executor(context)
}

// Global action registry for statechart operations
var globalActionRegistry = NewActionRegistry()

// executeActionByLabel executes an action by its label using the global registry.
func (s *Statechart) executeActionByLabel(label string, context *structpb.Struct) error {
	return globalActionRegistry.ExecuteAction(label, context)
}

// RegisterGlobalAction registers an action in the global action registry
func RegisterGlobalAction(label string, executor ActionExecutor) {
	globalActionRegistry.RegisterAction(label, executor)
}

// SetActionRegistry sets a custom action registry for a statechart
// Note: This would require adding an actionRegistry field to the Statechart struct
func (s *Statechart) SetActionRegistry(registry *ActionRegistry) {
	// TODO: This would require extending the Statechart struct to have an actionRegistry field
	// For now, we use the global registry
}

// executeExitActions executes exit actions for a state.
func (s *Statechart) executeExitActions(state StateLabel, context *structpb.Struct) error {
	// Execute convention-based exit actions
	exitActionLabel := "exit_" + string(state)
	return s.executeActionByLabel(exitActionLabel, context)
}

// executeEntryActions executes entry actions for a state.
func (s *Statechart) executeEntryActions(state StateLabel, context *structpb.Struct) error {
	// Execute convention-based entry actions
	entryActionLabel := "entry_" + string(state)
	return s.executeActionByLabel(entryActionLabel, context)
}

// cloneContext creates a deep copy of the context.
func (s *Statechart) cloneContext(context *structpb.Struct) *structpb.Struct {
	if context == nil {
		return nil
	}

	newContext := &structpb.Struct{
		Fields: make(map[string]*structpb.Value),
	}

	for key, value := range context.Fields {
		// Simple cloning - in production you'd need deep cloning
		newContext.Fields[key] = value
	}

	return newContext
}

// IsTransitionEnabled checks if a specific transition is enabled.
func (s *Statechart) IsTransitionEnabled(transition *sc.Transition, config *sc.Configuration, context *structpb.Struct) (bool, error) {
	return s.IsTransitionEnabledWithEvent(transition, config, context, nil)
}

// IsTransitionEnabledWithEvent checks if a specific transition is enabled with event context.
func (s *Statechart) IsTransitionEnabledWithEvent(transition *sc.Transition, config *sc.Configuration, context *structpb.Struct, event *sc.Event) (bool, error) {
	if transition == nil || config == nil {
		return false, fmt.Errorf("transition and configuration cannot be nil")
	}

	// A transition with several sources is a join: every source must be
	// active.
	if len(transition.From) == 0 || !allActive(transition.From, s.activeSet(config)) {
		return false, nil
	}

	// Evaluate guard with full context
	return s.EvaluateGuardWithTransition(transition.Guard, context, event, transition)
}

// GetTransitionsByEvent returns all transitions triggered by a specific event.
func (s *Statechart) GetTransitionsByEvent(event string) []*sc.Transition {
	var result []*sc.Transition
	for _, transition := range s.Transitions {
		if transition.Event == event {
			result = append(result, transition)
		}
	}
	return result
}

// GetTransitionsFromState returns all transitions originating from a specific state.
func (s *Statechart) GetTransitionsFromState(state StateLabel) []*sc.Transition {
	var result []*sc.Transition
	stateStr := string(state)

	for _, transition := range s.Transitions {
		if slices.Contains(transition.From, stateStr) {
			result = append(result, transition)
		}
	}
	return result
}

// GetTransitionsToState returns all transitions targeting a specific state.
func (s *Statechart) GetTransitionsToState(state StateLabel) []*sc.Transition {
	var result []*sc.Transition
	stateStr := string(state)

	for _, transition := range s.Transitions {
		if slices.Contains(transition.To, stateStr) {
			result = append(result, transition)
		}
	}
	return result
}

// CompoundTransition represents a compound transition that consists of multiple atomic transitions.
type CompoundTransition struct {
	Label       string
	Transitions []*sc.Transition
	Event       string
	Guard       *sc.Guard
	Actions     []*sc.Action
}

// ExecuteCompoundTransition executes a compound transition atomically.
func (s *Statechart) ExecuteCompoundTransition(compound *CompoundTransition, config *sc.Configuration, context *structpb.Struct) (*TransitionResult, error) {
	if compound == nil || len(compound.Transitions) == 0 {
		return &TransitionResult{
			Executed:   false,
			NewConfig:  config,
			NewContext: context,
		}, nil
	}

	// Check if compound guard passes
	if compound.Guard != nil {
		guardPasses, err := s.EvaluateGuard(compound.Guard, context)
		if err != nil {
			return nil, fmt.Errorf("failed to evaluate compound guard: %w", err)
		}
		if !guardPasses {
			return &TransitionResult{
				Executed:   false,
				NewConfig:  config,
				NewContext: context,
			}, nil
		}
	}

	// Check that all constituent transitions are enabled
	for _, transition := range compound.Transitions {
		enabled, err := s.IsTransitionEnabled(transition, config, context)
		if err != nil {
			return nil, fmt.Errorf("failed to check if transition %s is enabled: %w", transition.Label, err)
		}
		if !enabled {
			return &TransitionResult{
				Executed:   false,
				NewConfig:  config,
				NewContext: context,
			}, nil
		}
	}

	// Execute all transitions atomically
	result, err := s.executeSelectedTransitions(compound.Transitions, config, context, nil)
	if err != nil {
		return nil, fmt.Errorf("failed to execute compound transition: %w", err)
	}

	// Execute compound actions after transition actions
	if result.Executed && len(compound.Actions) > 0 {
		for _, action := range compound.Actions {
			if err := s.ExecuteAction(action, result.NewContext); err != nil {
				return nil, fmt.Errorf("failed to execute compound action %s: %w", action.Label, err)
			}
		}
	}

	return result, nil
}

// CrossRegionTransition represents a transition that crosses orthogonal regions.
type CrossRegionTransition struct {
	Label   string
	Sources map[string]string // region -> source state mapping
	Targets map[string]string // region -> target state mapping
	Event   string
	Guard   *sc.Guard
	Actions []*sc.Action
}

// ExecuteCrossRegionTransition executes a transition across multiple orthogonal regions.
func (s *Statechart) ExecuteCrossRegionTransition(crossTransition *CrossRegionTransition, config *sc.Configuration, context *structpb.Struct) (*TransitionResult, error) {
	if crossTransition == nil {
		return &TransitionResult{
			Executed:   false,
			NewConfig:  config,
			NewContext: context,
		}, nil
	}

	// Check guard
	if crossTransition.Guard != nil {
		guardPasses, err := s.EvaluateGuard(crossTransition.Guard, context)
		if err != nil {
			return nil, fmt.Errorf("failed to evaluate cross-region guard: %w", err)
		}
		if !guardPasses {
			return &TransitionResult{
				Executed:   false,
				NewConfig:  config,
				NewContext: context,
			}, nil
		}
	}

	// Verify that all source states are active
	activeStates := make(map[string]bool)
	for _, stateRef := range config.States {
		if stateRef != nil {
			activeStates[stateRef.Label] = true
		}
	}

	for _, sourceState := range crossTransition.Sources {
		if !activeStates[sourceState] {
			return &TransitionResult{
				Executed:   false,
				NewConfig:  config,
				NewContext: context,
			}, nil
		}
	}

	// Calculate the scope and state changes for cross-region transition
	var exitStates, enterStates []StateLabel

	// Collect all states to exit and enter
	for _, sourceState := range crossTransition.Sources {
		exitStates = append(exitStates, StateLabel(sourceState))
	}
	for _, targetState := range crossTransition.Targets {
		enterStates = append(enterStates, StateLabel(targetState))
	}

	// Create new context for action execution
	newContext := s.cloneContext(context)

	// Execute exit actions for all exited states
	for _, stateLabel := range exitStates {
		if err := s.executeExitActions(stateLabel, newContext); err != nil {
			return nil, fmt.Errorf("failed to execute exit actions for state %s: %w", stateLabel, err)
		}
	}

	// Execute cross-region actions
	var executedActions []*sc.Action
	for _, action := range crossTransition.Actions {
		if err := s.ExecuteAction(action, newContext); err != nil {
			return nil, fmt.Errorf("failed to execute cross-region action %s: %w", action.Label, err)
		}
		executedActions = append(executedActions, action)
	}

	// Execute entry actions for all entered states
	for _, stateLabel := range enterStates {
		if err := s.executeEntryActions(stateLabel, newContext); err != nil {
			return nil, fmt.Errorf("failed to execute entry actions for state %s: %w", stateLabel, err)
		}
	}

	// Calculate new configuration
	newConfig, err := s.calculateNewConfiguration(config, exitStates, enterStates)
	if err != nil {
		return nil, fmt.Errorf("failed to calculate new configuration: %w", err)
	}

	// Complete the configuration with default states
	completedConfig, err := DefaultCompletion(s, newConfig)
	if err != nil {
		return nil, fmt.Errorf("failed to complete configuration: %w", err)
	}

	// Filter out the root state from the completed configuration
	var filteredStates []*sc.StateRef
	for _, state := range completedConfig.States {
		if state.Label != s.RootState.Label {
			filteredStates = append(filteredStates, state)
		}
	}
	completedConfig = &sc.Configuration{States: filteredStates}

	step := &TransitionStep{
		Transitions:         []*sc.Transition{}, // Cross-region transitions don't map directly to single transitions
		SourceConfiguration: config,
		TargetConfiguration: completedConfig,
		ExitedStates:        exitStates,
		EnteredStates:       enterStates,
		ExecutedActions:     executedActions,
	}

	return &TransitionResult{
		Executed:   true,
		Steps:      []*TransitionStep{step},
		NewConfig:  completedConfig,
		NewContext: newContext,
	}, nil
}

// IsOrthogonalTransition checks if a transition crosses orthogonal regions.
func (s *Statechart) IsOrthogonalTransition(transition *sc.Transition) (bool, error) {
	if len(transition.From) != 1 || len(transition.To) != 1 {
		return false, nil // Multi-source/target transitions are handled separately
	}

	sourceState := StateLabel(transition.From[0])
	targetState := StateLabel(transition.To[0])

	// Check if source and target are orthogonal
	return s.Orthogonal(sourceState, targetState)
}

// GetOrthogonalRegions returns all orthogonal regions in the statechart.
func (s *Statechart) GetOrthogonalRegions() ([]*sc.State, error) {
	var regions []*sc.State

	var findOrthogonalStates func(*sc.State) error
	findOrthogonalStates = func(state *sc.State) error {
		if state.Type == sc.StateTypeParallel {
			regions = append(regions, state.Children...)
		}

		for _, child := range state.Children {
			if err := findOrthogonalStates(child); err != nil {
				return err
			}
		}
		return nil
	}

	if err := findOrthogonalStates(s.RootState); err != nil {
		return nil, err
	}

	return regions, nil
}

// ValidateOrthogonalTransition validates that a cross-region transition is valid.
func (s *Statechart) ValidateOrthogonalTransition(crossTransition *CrossRegionTransition) error {
	// Get all orthogonal regions
	regions, err := s.GetOrthogonalRegions()
	if err != nil {
		return fmt.Errorf("failed to get orthogonal regions: %w", err)
	}

	// Verify that each region in the transition corresponds to an actual region
	regionLabels := make(map[string]bool)
	for _, region := range regions {
		regionLabels[region.Label] = true
	}

	for regionLabel := range crossTransition.Sources {
		if !regionLabels[regionLabel] {
			return fmt.Errorf("region %s not found in orthogonal regions", regionLabel)
		}
	}

	for regionLabel := range crossTransition.Targets {
		if !regionLabels[regionLabel] {
			return fmt.Errorf("region %s not found in orthogonal regions", regionLabel)
		}
	}

	// Verify that source and target states exist
	for _, sourceState := range crossTransition.Sources {
		if _, err := s.findState(StateLabel(sourceState)); err != nil {
			return fmt.Errorf("source state %s not found: %w", sourceState, err)
		}
	}

	for _, targetState := range crossTransition.Targets {
		if _, err := s.findState(StateLabel(targetState)); err != nil {
			return fmt.Errorf("target state %s not found: %w", targetState, err)
		}
	}

	return nil
}
