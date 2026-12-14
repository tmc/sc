package semantics

import (
	"testing"
	"time"

	"github.com/google/go-cmp/cmp"
	"github.com/tmc/sc"
	"google.golang.org/protobuf/testing/protocmp"
	"google.golang.org/protobuf/types/known/structpb"
)

// SendEvent's data reaches guards as event.data.
func TestEventProcessorEventData(t *testing.T) {
	chart := NewStatechart(&sc.Statechart{
		RootState:   root(leaf("A", true), leaf("B", false)),
		Transitions: []*sc.Transition{celGuard(tr("go", "A", "go", "B"), "event.data.k == '+'")},
	})
	config, err := chart.InitialConfiguration()
	if err != nil {
		t.Fatal(err)
	}
	machine := &sc.Machine{Id: "ep", Statechart: chart.Statechart, Configuration: config, Context: &structpb.Struct{}}
	ep := NewEventProcessor(machine)
	ep.EnableTracing()
	data := mustStruct(t, map[string]any{"k": "+"})
	if err := ep.SendEvent("go", data); err != nil {
		t.Fatal(err)
	}
	// The caller can reuse the payload as soon as SendEvent returns.
	data.Fields["k"] = structpb.NewStringValue("-")
	ep.Start()
	defer ep.Stop()
	deadline := time.Now().Add(5 * time.Second)
	for len(ep.GetTrace()) == 0 {
		if time.Now().After(deadline) {
			t.Fatal("event not processed")
		}
		time.Sleep(time.Millisecond)
	}
	for _, tr := range ep.GetTrace() {
		if tr.Error != nil {
			t.Errorf("%s: %v", tr.Event.Event.GetLabel(), tr.Error)
		}
	}
	if got := activeLabels(ep.GetConfiguration()); len(got) != 1 || got[0] != "B" {
		t.Errorf("active = %v, want [B]", got)
	}
}

func TestEventParameters(t *testing.T) {
	tests := []struct {
		name      string
		guard     *sc.Expression
		action    string
		params    map[string]any
		wantFired bool
		want      map[string]any
	}{
		{
			name:      "CEL guard holds",
			guard:     &sc.Expression{Source: "event.data.k == '+'"},
			params:    map[string]any{"k": "+"},
			wantFired: true,
			want:      map[string]any{},
		},
		{
			name:   "CEL guard does not hold",
			guard:  &sc.Expression{Source: "event.data.k == '+'"},
			params: map[string]any{"k": "×"},
			want:   map[string]any{},
		},
		{
			name:      "Starlark guard",
			guard:     &sc.Expression{Type: sc.ExpressionTypeStarlark, Source: "event['data']['d'] == '9'"},
			params:    map[string]any{"d": "9"},
			wantFired: true,
			want:      map[string]any{},
		},
		{
			name:      "action body",
			action:    "{'cur': event.data.d, 'last': event.name}",
			params:    map[string]any{"d": "9"},
			wantFired: true,
			want:      map[string]any{"cur": "9", "last": "go"},
		},
		{
			name:      "no parameters",
			action:    "{'n': size(event.data)}",
			wantFired: true,
			want:      map[string]any{"n": 0},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			goT := tr("go", "A", "go", "B")
			if tt.guard != nil {
				goT.Guard = &sc.Guard{Condition: tt.guard}
			}
			if tt.action != "" {
				goT.Actions = []*sc.Action{celAction(tt.action)}
			}
			chart := NewStatechart(&sc.Statechart{
				RootState:   root(leaf("A", true), leaf("B", false)),
				Transitions: []*sc.Transition{goT},
			})
			e := &sc.Event{Label: "go"}
			if tt.params != nil {
				p, err := structpb.NewStruct(tt.params)
				if err != nil {
					t.Fatal(err)
				}
				e.Parameters = p
			}
			want, err := structpb.NewStruct(tt.want)
			if err != nil {
				t.Fatal(err)
			}
			config, err := chart.InitialConfiguration()
			if err != nil {
				t.Fatal(err)
			}

			enabled, err := chart.FindEnabledTransitionsWithEvent(config, &structpb.Struct{}, e)
			if err != nil {
				t.Fatalf("FindEnabledTransitionsWithEvent: %v", err)
			}
			if got := len(enabled) > 0; got != tt.wantFired {
				t.Errorf("FindEnabledTransitionsWithEvent found %d, want fired %v", len(enabled), tt.wantFired)
			}

			res, err := chart.ExecuteTransitionsWithEvent(config, &structpb.Struct{}, e)
			if err != nil {
				t.Fatalf("ExecuteTransitionsWithEvent: %v", err)
			}
			if res.Executed != tt.wantFired {
				t.Errorf("ExecuteTransitionsWithEvent executed %v, want %v", res.Executed, tt.wantFired)
			}
			if diff := cmp.Diff(want, res.NewContext, protocmp.Transform()); diff != "" {
				t.Errorf("ExecuteTransitionsWithEvent context (-want +got):\n%s", diff)
			}

			m, err := NewMachine(chart, "params", nil)
			if err != nil {
				t.Fatal(err)
			}
			if err := m.Start(); err != nil {
				t.Fatal(err)
			}
			fired, err := m.StepEvent(e)
			if err != nil {
				t.Fatalf("StepEvent: %v", err)
			}
			if errs := m.GetErrors(); len(errs) > 0 {
				t.Errorf("StepEvent errors: %v", errs)
			}
			if fired != tt.wantFired {
				t.Errorf("StepEvent fired %v, want %v", fired, tt.wantFired)
			}
			if diff := cmp.Diff(want, m.GetContext(), protocmp.Transform()); diff != "" {
				t.Errorf("machine context (-want +got):\n%s", diff)
			}
			if !fired {
				return
			}
			h := m.GetStepHistory()
			if diff := cmp.Diff(e, h[len(h)-1].Events[0], protocmp.Transform()); diff != "" {
				t.Errorf("recorded event (-want +got):\n%s", diff)
			}
		})
	}
}

func TestStepEventScope(t *testing.T) {
	a, b, c := leaf("A", true), leaf("B", false), leaf("C", false)
	a.ExitActions = []*sc.Action{celAction("{'exit': event.data.key}")}
	b.EntryActions = []*sc.Action{celAction("{'entry': event.data.key}")}
	goT := tr("go", "A", "go", "B")
	goT.Actions = []*sc.Action{celAction("{'action': event.data.key}")}
	next := tr("next", "B", "", "C")
	next.Actions = []*sc.Action{celAction("{'leaked': has(event.data)}")}
	chart := NewStatechart(&sc.Statechart{
		RootState:   root(a, b, c),
		Transitions: []*sc.Transition{goT, next},
	})
	m := startMachine(t, chart, nil)
	e := &sc.Event{Label: "go", Parameters: mustStruct(t, map[string]any{"key": "blue"})}
	if ok, err := m.StepEvent(e); err != nil || !ok {
		t.Fatalf("StepEvent = %v, %v, want true, nil", ok, err)
	}
	want := map[string]any{"exit": "blue", "action": "blue", "entry": "blue", "leaked": false}
	if diff := cmp.Diff(want, m.GetContext().AsMap()); diff != "" {
		t.Errorf("context (-want +got):\n%s", diff)
	}

	// Reusing the input after StepEvent must leave the recorded event intact.
	e.Parameters.Fields["key"] = structpb.NewStringValue("red")
	h := m.GetStepHistory()
	if len(h) != 3 {
		t.Fatalf("got %d steps, want start, go and next", len(h))
	}
	if got := h[1].GetEvents()[0].GetParameters().GetFields()["key"].GetStringValue(); got != "blue" {
		t.Errorf("recorded key = %q, want blue", got)
	}
	if p := h[2].GetEvents()[0].GetParameters(); p != nil {
		t.Errorf("eventless step recorded parameters %v", p)
	}
}
