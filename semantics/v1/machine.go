package semantics

import (
	"fmt"
	"slices"
	"sync"
	"time"

	"github.com/tmc/sc"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/types/known/structpb"
)

// MachineWrapper wraps a protobuf Machine and provides runtime execution semantics.
type MachineWrapper struct {
	*sc.Machine
	statechart     *Statechart
	initialContext *structpb.Struct               // restored by Reset
	entered        bool                           // initial configuration entered by Start
	observe        func(exited, entered []string) // called after each microstep, if set
	mu             sync.RWMutex
	errors         []error
}

// NewMachine returns a stopped machine for statechart in its initial
// configuration. If initialContext is nil, the machine starts with a
// copy of the statechart's variables. Reset restores the initial context.
func NewMachine(statechart *Statechart, id string, initialContext *structpb.Struct) (*MachineWrapper, error) {
	if statechart == nil {
		return nil, fmt.Errorf("statechart cannot be nil")
	}
	if id == "" {
		return nil, fmt.Errorf("machine id cannot be empty")
	}

	// Validate the statechart
	if err := statechart.Validate(); err != nil {
		return nil, fmt.Errorf("invalid statechart: %w", err)
	}

	// Create initial configuration
	initialConfig, err := statechart.InitialConfiguration()
	if err != nil {
		return nil, fmt.Errorf("failed to compute initial configuration: %w", err)
	}

	if initialContext == nil {
		initialContext = statechart.InitialContext()
	}

	machine := &sc.Machine{
		Id:            id,
		State:         sc.MachineStateStopped,
		Context:       initialContext,
		Statechart:    statechart.Statechart,
		Configuration: initialConfig,
		StepHistory:   []*sc.Step{},
	}

	return &MachineWrapper{
		Machine:        machine,
		statechart:     statechart,
		initialContext: proto.Clone(initialContext).(*structpb.Struct),
		errors:         []error{},
	}, nil
}

// Start starts the machine. The first Start after NewMachine or Reset
// enters the configuration, running entry actions outermost first as
// SCXML does; a Start after Stop resumes without entering again. If the
// top state is complete, Start halts the machine. Otherwise it takes
// eventless transitions and done.state events until the configuration
// is stable, as Step does.
func (m *MachineWrapper) Start() error {
	if m == nil {
		return fmt.Errorf("machine is nil")
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.State == sc.MachineStateRunning {
		return fmt.Errorf("machine is already running")
	}

	// Validate current configuration
	if err := ValidateConfiguration(m.statechart, m.Configuration); err != nil {
		return fmt.Errorf("invalid configuration: %w", err)
	}

	m.State = sc.MachineStateRunning
	x := newChartIndex(m.statechart.RootState)
	active := m.activeSet()
	var internal []string
	if !m.entered {
		m.entered = true
		var states []*sc.State
		for l := range active {
			if s := x.states[l]; s != nil && s != x.root {
				states = append(states, s)
			}
		}
		slices.SortFunc(states, func(a, b *sc.State) int { return x.order[a.Label] - x.order[b.Label] })
		for _, s := range states {
			if err := m.enter(x, s, active, nil, &internal); err != nil {
				m.addError(err)
				return fmt.Errorf("entering %s: %w", s.Label, err)
			}
		}
	}
	m.addStep(&sc.Step{
		Events:                 []*sc.Event{{Label: "__START__"}},
		Transitions:            []*sc.Transition{},
		StartingConfiguration:  &sc.Configuration{States: []*sc.StateRef{}},
		ResultingConfiguration: m.cloneConfiguration(m.Configuration),
		Context:                m.getContextUnsafe(),
	})
	if m.haltIfFinal(x, active) {
		return nil
	}
	_, err := m.step(x, nil, internal)
	return err
}

// Stop stops the machine and transitions it to the stopped state.
func (m *MachineWrapper) Stop() error {
	if m == nil {
		return fmt.Errorf("machine is nil")
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.State == sc.MachineStateStopped {
		return fmt.Errorf("machine is already stopped")
	}

	m.State = sc.MachineStateStopped
	m.addStep(&sc.Step{
		Events:                 []*sc.Event{{Label: "__STOP__"}},
		Transitions:            []*sc.Transition{},
		StartingConfiguration:  m.cloneConfiguration(m.Configuration),
		ResultingConfiguration: m.cloneConfiguration(m.Configuration),
		Context:                m.getContextUnsafe(),
	})

	return nil
}

// IsRunning returns true if the machine is in the running state.
func (m *MachineWrapper) IsRunning() bool {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.State == sc.MachineStateRunning
}

// IsStopped returns true if the machine is in the stopped state.
func (m *MachineWrapper) IsStopped() bool {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.State == sc.MachineStateStopped
}

// IsFinal reports whether the top state has completed. The top state is
// the root unless it wraps a single compound or parallel state. A compound
// state completes when its active child is final, and a parallel state
// when all its regions have completed.
func (m *MachineWrapper) IsFinal() bool {
	m.mu.RLock()
	defer m.mu.RUnlock()

	x := newChartIndex(m.statechart.RootState)
	return x.isInFinalState(topState(x.root), m.activeSet())
}

// GetCurrentConfiguration returns a copy of the current configuration.
func (m *MachineWrapper) GetCurrentConfiguration() *sc.Configuration {
	m.mu.RLock()
	defer m.mu.RUnlock()

	// Create a deep copy of the configuration
	states := make([]*sc.StateRef, len(m.Configuration.States))
	for i, state := range m.Configuration.States {
		states[i] = &sc.StateRef{Label: state.Label}
	}

	return &sc.Configuration{States: states}
}

// GetContext returns a copy of the current context.
func (m *MachineWrapper) GetContext() *structpb.Struct {
	m.mu.RLock()
	defer m.mu.RUnlock()

	return m.getContextUnsafe()
}

// getContextUnsafe returns a copy of the current context without acquiring locks.
// This should only be called when the caller already holds a lock.
func (m *MachineWrapper) getContextUnsafe() *structpb.Struct {
	if m.Context == nil {
		return &structpb.Struct{Fields: make(map[string]*structpb.Value)}
	}

	// Create a shallow copy of the context
	fields := make(map[string]*structpb.Value)
	if m.Context.Fields != nil {
		for k, v := range m.Context.Fields {
			fields[k] = v
		}
	}

	return &structpb.Struct{Fields: fields}
}

// GetErrors returns any errors that occurred during machine execution.
func (m *MachineWrapper) GetErrors() []error {
	m.mu.RLock()
	defer m.mu.RUnlock()

	errors := make([]error, len(m.errors))
	copy(errors, m.errors)
	return errors
}

// ClearErrors clears any accumulated errors.
func (m *MachineWrapper) ClearErrors() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.errors = []error{}
}

// GetStepHistory returns a copy of the step history.
func (m *MachineWrapper) GetStepHistory() []*sc.Step {
	m.mu.RLock()
	defer m.mu.RUnlock()

	history := make([]*sc.Step, len(m.StepHistory))
	copy(history, m.StepHistory)
	return history
}

// addStep adds a step to the machine's history.
func (m *MachineWrapper) addStep(step *sc.Step) {
	m.StepHistory = append(m.StepHistory, step)
}

// addError adds an error to the machine's error list.
func (m *MachineWrapper) addError(err error) {
	m.errors = append(m.errors, err)
}

// Reset stops the machine and restores the initial configuration and the
// context passed to NewMachine. It clears the step history and errors.
func (m *MachineWrapper) Reset() error {
	m.mu.Lock()
	defer m.mu.Unlock()

	// Compute initial configuration
	initialConfig, err := m.statechart.InitialConfiguration()
	if err != nil {
		return fmt.Errorf("failed to compute initial configuration: %w", err)
	}

	// Reset machine state
	m.State = sc.MachineStateStopped
	m.Configuration = initialConfig
	m.StepHistory = []*sc.Step{}
	m.errors = []error{}
	m.entered = false

	m.Context = proto.Clone(m.initialContext).(*structpb.Struct)

	return nil
}

// maxMicrosteps bounds the microsteps of one macrostep, so that eventless
// transitions that never reach a stable configuration fail the step
// instead of looping forever.
const maxMicrosteps = 1000

// Step processes an event as one macrostep, following SCXML semantics.
// It takes the transitions the event enables, then takes eventless
// transitions and internally raised done.state events until the
// configuration is stable. Each microstep is recorded in the step history.
// An empty eventName takes only eventless transitions.
// Step reports whether any transition was taken.
//
// In each microstep a transition from a state preempts a conflicting one
// from its ancestor, a higher Priority preempts a lower one, and among
// otherwise equal transitions the first in document order wins.
// Transitions in orthogonal regions are taken together unless their exit
// sets intersect. A transition with several sources is a join, enabled
// only when all of them are active.
//
// A guard that cannot be evaluated, such as one in an unsupported
// language or one that names a missing variable, disables its transition
// and is recorded in GetErrors; it does not fail the step.
func (m *MachineWrapper) Step(eventName string) (bool, error) {
	return m.StepEvent(eventOf(eventName))
}

// StepEvent is like [MachineWrapper.Step] with event parameters. Guards
// and actions can read the parameters as event.data. A nil event or
// an empty label takes only eventless transitions.
func (m *MachineWrapper) StepEvent(e *sc.Event) (bool, error) {
	if m == nil {
		return false, fmt.Errorf("machine is nil")
	}
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.State != sc.MachineStateRunning {
		err := fmt.Errorf("machine is not running")
		m.addError(err)
		return false, err
	}

	return m.step(newChartIndex(m.statechart.RootState), e, nil)
}

// eventOf returns an event with label name, or nil if name is empty.
func eventOf(name string) *sc.Event {
	if name == "" {
		return nil
	}
	return &sc.Event{Label: name}
}

// step runs a macrostep for event, which may be nil, and then for the
// internal events already raised (assumes lock is held).
func (m *MachineWrapper) step(x *chartIndex, event *sc.Event, internal []string) (bool, error) {
	docOrder := make(map[*sc.Transition]int, len(m.statechart.Transitions))
	eventless := false
	for i, t := range m.statechart.Transitions {
		docOrder[t] = i
		eventless = eventless || t.Event == ""
	}

	fired := false
	if event.GetLabel() != "" {
		ok, err := m.microstep(x, docOrder, event, &internal)
		if err != nil {
			m.addError(err)
			return fired, err
		}
		fired = ok
	}
	for i := 0; m.State == sc.MachineStateRunning; i++ {
		if i == maxMicrosteps {
			err := fmt.Errorf("configuration not stable after %d microsteps", maxMicrosteps)
			m.addError(err)
			return fired, err
		}
		var ok bool
		var err error
		if eventless { // skip the scan for charts without eventless transitions
			ok, err = m.microstep(x, docOrder, nil, &internal)
		}
		if err == nil && !ok {
			if len(internal) == 0 {
				break
			}
			event := &sc.Event{Label: internal[0]}
			internal = internal[1:]
			ok, err = m.microstep(x, docOrder, event, &internal)
		}
		if err != nil {
			m.addError(err)
			return fired, err
		}
		fired = fired || ok
	}
	return fired, nil
}

// microstep takes the transitions that event, which is nil for
// eventless transitions, enables in the current configuration and
// reports whether there were any. Done events raised by entering final
// states are appended to internal.
func (m *MachineWrapper) microstep(x *chartIndex, docOrder map[*sc.Transition]int, event *sc.Event, internal *[]string) (bool, error) {
	active := m.activeSet()
	var enabled []*sc.Transition
	for _, t := range m.statechart.Transitions {
		if t.Event != event.GetLabel() || len(t.From) == 0 {
			continue
		}
		// A transition with several sources is a join: every source
		// must be active.
		if !allActive(t.From, active) {
			continue
		}
		// A guard that fails to evaluate disables only its own transition.
		// The error is recorded and the step goes on.
		ok, err := m.evaluateGuard(t.Guard, event)
		if err != nil {
			m.addError(fmt.Errorf("guard of transition %s: %w", t.Label, err))
			continue
		}
		if ok {
			enabled = append(enabled, t)
		}
	}
	selected := x.selectTransitions(enabled, active, docOrder)
	if len(selected) == 0 {
		return false, nil
	}

	start := m.cloneConfiguration(m.Configuration)
	if err := m.fire(x, selected, active, event, internal); err != nil {
		return false, fmt.Errorf("failed to execute transitions: %w", err)
	}
	recorded := &sc.Event{Label: event.GetLabel()}
	if p := event.GetParameters(); p != nil {
		recorded.Parameters = proto.Clone(p).(*structpb.Struct)
	}
	m.addStep(&sc.Step{
		Events:                 []*sc.Event{recorded},
		Transitions:            selected,
		StartingConfiguration:  start,
		ResultingConfiguration: m.cloneConfiguration(m.Configuration),
		Context:                m.getContextUnsafe(),
	})

	m.haltIfFinal(x, active)
	return true, nil
}

// Check completion after recording entry and before processing internal events.
func (m *MachineWrapper) haltIfFinal(x *chartIndex, active map[string]bool) bool {
	if !x.isInFinalState(topState(x.root), active) {
		return false
	}
	m.State = sc.MachineStateStopped
	m.addStep(&sc.Step{
		Events:                 []*sc.Event{{Label: "__FINAL__"}},
		Transitions:            []*sc.Transition{},
		StartingConfiguration:  m.cloneConfiguration(m.Configuration),
		ResultingConfiguration: m.cloneConfiguration(m.Configuration),
		Context:                m.getContextUnsafe(),
	})
	return true
}

// A root wrapping a single compound or parallel state delegates completion
// to that state. A lone final leaf completes the root itself.
func topState(root *sc.State) *sc.State {
	if len(root.Children) == 1 && hasSubstates(root.Children[0]) {
		return root.Children[0]
	}
	return root
}

// fire takes transitions triggered by event, which is nil for eventless
// transitions. It adds done events raised on entry to internal.
func (m *MachineWrapper) fire(x *chartIndex, transitions []*sc.Transition, active map[string]bool, event *sc.Event, internal *[]string) error {
	if m.Configuration.History == nil {
		m.Configuration.History = make(map[string]*sc.Configuration)
	}
	exited, entered, err := x.take(transitions, active, m.Configuration.History, transitionHooks{
		exit: func(s *sc.State) error { return m.executeActions(s.ExitActions, event) },
		transition: func(t *sc.Transition) error {
			return m.executeActions(t.Actions, event)
		},
		enter: func(s *sc.State) error { return m.enter(x, s, active, event, internal) },
	})
	if err != nil {
		return err
	}
	if m.observe != nil {
		m.observe(exited, entered)
	}
	return m.setConfiguration(active)
}

// enter runs the entry actions of s, which has just become active, and
// appends the done events that entering it raises to internal.
func (m *MachineWrapper) enter(x *chartIndex, s *sc.State, active map[string]bool, event *sc.Event, internal *[]string) error {
	if err := m.executeActions(s.EntryActions, event); err != nil {
		return err
	}
	p := x.parent[s.Label]
	if !s.IsFinal || p == nil || p == x.root {
		return nil
	}
	*internal = append(*internal, "done.state."+p.Label)
	if gp := x.parent[p.Label]; gp != nil && gp.Type == sc.StateTypeParallel && x.isInFinalState(gp, active) {
		*internal = append(*internal, "done.state."+gp.Label)
	}
	return nil
}

// activeSet returns the labels of the active states.
func (m *MachineWrapper) activeSet() map[string]bool {
	active := make(map[string]bool, len(m.Configuration.States))
	for _, r := range m.Configuration.States {
		if r != nil {
			active[r.Label] = true
		}
	}
	return active
}

// setConfiguration makes active the machine configuration, keeping the
// recorded history.
func (m *MachineWrapper) setConfiguration(active map[string]bool) error {
	refs := make([]*sc.StateRef, 0, len(active))
	for label := range active {
		refs = append(refs, &sc.StateRef{Label: label})
	}
	sorted, err := TopologicalSort(m.statechart, refs)
	if err != nil {
		return err
	}
	m.Configuration = &sc.Configuration{States: sorted, History: m.Configuration.History}
	return nil
}

// cloneConfiguration creates a deep copy of a configuration.
func (m *MachineWrapper) cloneConfiguration(config *sc.Configuration) *sc.Configuration {
	if config == nil {
		return nil
	}

	states := make([]*sc.StateRef, len(config.States))
	for i, state := range config.States {
		states[i] = &sc.StateRef{Label: state.Label}
	}

	return &sc.Configuration{States: states}
}

// evaluateGuard evaluates guard against the current context and the
// triggering event, which is nil for an eventless transition. A nil
// guard is true.
func (m *MachineWrapper) evaluateGuard(guard *sc.Guard, event *sc.Event) (bool, error) {
	if guard == nil {
		return true, nil
	}
	evalContext, err := m.statechart.evaluationContext(m.Context, event)
	if err != nil {
		return false, err
	}
	evalContext.ActiveStates = m.getActiveStateLabels()
	evalContext.Statechart = m.Statechart
	evalContext.TimeContext = &TimeContext{CurrentTime: time.Now().UnixMilli()}
	result, err := globalGuardEvaluator.EvaluateGuard(guard, evalContext)
	if err != nil {
		return false, err
	}
	return result.Value, nil
}

// getActiveStateLabels returns the labels of currently active states
func (m *MachineWrapper) getActiveStateLabels() []string {
	var labels []string
	for _, stateRef := range m.Configuration.States {
		if stateRef != nil {
			labels = append(labels, stateRef.Label)
		}
	}
	return labels
}

// executeActions executes actions in order for event, which may be nil.
func (m *MachineWrapper) executeActions(actions []*sc.Action, event *sc.Event) error {
	for _, a := range actions {
		if err := m.executeAction(a, event); err != nil {
			return fmt.Errorf("action %s: %w", a.Label, err)
		}
	}
	return nil
}

// executeAction executes an action for event, potentially modifying the
// machine context. An action with a CEL body sets the entries of the
// map it evaluates to in the context.
func (m *MachineWrapper) executeAction(action *sc.Action, event *sc.Event) error {
	if sc.TypeOf(action.GetBody()) == sc.ExpressionTypeCEL {
		return m.statechart.assign(action.Body, m.Context, event)
	}
	if action == nil || action.Label == "" {
		return nil // No action to execute
	}

	return m.executeActionByLabel(action.Label)
}

// executeActionByLabel executes an action based on its label.
// This is a simplified implementation for demonstration purposes.
func (m *MachineWrapper) executeActionByLabel(label string) error {
	switch label {
	case "increment_count":
		return m.incrementCount()
	case "decrement_count":
		return m.decrementCount()
	case "reset_count":
		return m.resetCount()
	case "log_entry":
		return m.logEntry()
	case "log_exit":
		return m.logExit()
	default:
		// For unknown actions, we just ignore them (you may want to change this)
		return nil
	}
}

// setCount sets the count field in the context.
func (m *MachineWrapper) setCount(n float64) {
	if m.Context.Fields == nil {
		m.Context.Fields = make(map[string]*structpb.Value)
	}
	m.Context.Fields["count"] = structpb.NewNumberValue(n)
}

// incrementCount increments the count field in the context.
func (m *MachineWrapper) incrementCount() error {
	if count, ok := m.Context.Fields["count"]; ok {
		if numValue, ok := count.GetKind().(*structpb.Value_NumberValue); ok {
			m.setCount(numValue.NumberValue + 1)
			return nil
		}
	}
	// Initialize count if it doesn't exist
	m.setCount(1)
	return nil
}

// decrementCount decrements the count field in the context.
func (m *MachineWrapper) decrementCount() error {
	if count, ok := m.Context.Fields["count"]; ok {
		if numValue, ok := count.GetKind().(*structpb.Value_NumberValue); ok {
			m.setCount(numValue.NumberValue - 1)
			return nil
		}
	}
	// Initialize count if it doesn't exist
	m.setCount(-1)
	return nil
}

// resetCount resets the count field in the context to zero.
func (m *MachineWrapper) resetCount() error {
	m.setCount(0)
	return nil
}

// logEntry logs a state entry (placeholder implementation).
func (m *MachineWrapper) logEntry() error {
	// In a real implementation, this might log to a file or monitoring system
	return nil
}

// logExit logs a state exit (placeholder implementation).
func (m *MachineWrapper) logExit() error {
	// In a real implementation, this might log to a file or monitoring system
	return nil
}

// Validate validates the current state of the machine.
func (m *MachineWrapper) Validate() error {
	m.mu.RLock()
	defer m.mu.RUnlock()

	// Validate the statechart
	if err := m.statechart.Validate(); err != nil {
		return fmt.Errorf("invalid statechart: %w", err)
	}

	// Validate the configuration
	if err := ValidateConfiguration(m.statechart, m.Configuration); err != nil {
		return fmt.Errorf("invalid configuration: %w", err)
	}

	return nil
}
