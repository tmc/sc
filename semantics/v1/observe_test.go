package semantics

import (
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/tmc/sc"
	"google.golang.org/protobuf/types/known/structpb"
)

func obs(name, expr string) *sc.Observation {
	return &sc.Observation{Name: name, Expression: &sc.Expression{Source: expr}}
}

// observeChart is Calc{Typing, Result}, Error, with a counter n
// incremented by digit.
func observeChart(observations ...*sc.Observation) *sc.Statechart {
	digit := tr("digit", "Typing", "digit", "Typing")
	digit.Actions = []*sc.Action{celAction("{'n': context.n + 1}")}
	return &sc.Statechart{
		RootState: root(
			orState("Calc", true, leaf("Typing", true), leaf("Result", false)),
			leaf("Error", false),
		),
		Transitions: []*sc.Transition{
			digit,
			tr("equals", "Typing", "equals", "Result"),
			tr("fail", "Calc", "fail", "Error"),
		},
		Declarations: []*sc.VariableDeclaration{{Name: "n", Type: sc.VariableTypeInt}},
		Variables:    &structpb.Struct{Fields: map[string]*structpb.Value{"n": structpb.NewNumberValue(0)}},
		Definitions:  []*sc.Definition{def("leaf", nil, "in_state('Typing') ? 'Typing' : in_state('Result') ? 'Result' : 'Error'")},
		Observations: observations,
	}
}

func TestObserve(t *testing.T) {
	tests := []struct {
		name    string
		obs     *sc.Observation
		events  []string
		want    any
		wantErr bool
	}{
		{name: "in_state", obs: obs("calc", "in_state('Calc')"), want: true},
		{name: "in_state after a step", obs: obs("calc", "in_state('Calc')"), events: []string{"fail"}, want: false},
		{name: "definition", obs: obs("leaf", "leaf()"), events: []string{"equals"}, want: "Result"},
		{name: "int stays int", obs: obs("n", "context.n"), events: []string{"digit", "digit"}, want: int64(2)},
		{name: "list", obs: obs("l", "[context.n, 1.5, 'x']"), events: []string{"digit"}, want: []any{int64(1), 1.5, "x"}},
		{name: "map", obs: obs("m", "{'n': context.n}"), want: map[string]any{"n": int64(0)}},
		{
			name:   "display",
			obs:    obs("display", "in_state('Error') ? 'Error' : string(context.n) + (in_state('Result') ? '=' : '')"),
			events: []string{"digit", "equals"},
			want:   "1=",
		},
		{name: "does not compile", obs: obs("bad", "context.n +"), wantErr: true},
		{name: "unknown state is not active", obs: obs("x", "in_state('Nowhere')"), want: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			chart := NewStatechart(observeChart(tt.obs))
			m, err := NewMachine(chart, "observe", nil)
			if err != nil {
				t.Fatal(err)
			}
			if err := m.Start(); err != nil {
				t.Fatal(err)
			}
			config, ctx := m.GetCurrentConfiguration(), m.GetContext()
			for _, e := range tt.events {
				if _, err := m.Step(e); err != nil {
					t.Fatal(err)
				}
				res, err := chart.ExecuteTransitions(config, ctx, e)
				if err != nil {
					t.Fatal(err)
				}
				config, ctx = res.NewConfig, res.NewContext
			}

			got, err := m.Observe(tt.obs.Name)
			sgot, serr := chart.Observe(tt.obs.Name, config, ctx)
			if tt.wantErr {
				if err == nil || serr == nil {
					t.Fatalf("MachineWrapper.Observe = %v, %v; Statechart.Observe = %v, %v; want errors", got, err, sgot, serr)
				}
				return
			}
			if err != nil {
				t.Fatalf("MachineWrapper.Observe: %v", err)
			}
			if serr != nil {
				t.Fatalf("Statechart.Observe: %v", serr)
			}
			if diff := cmp.Diff(tt.want, got); diff != "" {
				t.Errorf("MachineWrapper.Observe (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(tt.want, sgot); diff != "" {
				t.Errorf("Statechart.Observe (-want +got):\n%s", diff)
			}
		})
	}
}

func TestObservationErrors(t *testing.T) {
	tests := []struct {
		name    string
		chart   *sc.Statechart
		invalid bool   // Validate fails
		obs     string // otherwise, an observation to evaluate, or "" to step g
	}{
		{name: "no such observation", chart: observeChart(obs("a", "1")), obs: "b"},
		{name: "defined twice", chart: observeChart(obs("a", "1"), obs("a", "2")), invalid: true},
		{name: "no name", chart: observeChart(obs("", "1")), invalid: true},
		{
			name:    "not CEL",
			chart:   observeChart(&sc.Observation{Name: "a", Expression: &sc.Expression{Type: sc.ExpressionTypeStarlark, Source: "1"}}),
			invalid: true,
		},
		{
			name: "in_state in a guard",
			chart: func() *sc.Statechart {
				c := observeChart()
				c.Transitions = append(c.Transitions, celGuard(tr("g", "Typing", "g", "Result"), "in_state('Typing')"))
				return c
			}(),
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			chart := NewStatechart(tt.chart)
			err := chart.Validate()
			if tt.invalid {
				if err == nil {
					t.Fatal("Validate passed, want error")
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			m, err := NewMachine(chart, "observe", nil)
			if err != nil {
				t.Fatal(err)
			}
			if err := m.Start(); err != nil {
				t.Fatal(err)
			}
			if tt.obs != "" {
				if v, err := m.Observe(tt.obs); err == nil {
					t.Fatalf("Observe(%q) = %v, want error", tt.obs, v)
				}
				return
			}
			if ok, err := m.Step("g"); err == nil && ok && len(m.GetErrors()) == 0 {
				t.Fatalf("Validate passed and g fired, want an error")
			}
		})
	}
}

func TestObservationScope(t *testing.T) {
	// The same source is cached separately for observations and guards.
	const expr = "in_state('Typing')"
	chart := NewStatechart(observeChart(obs("typing", expr)))
	config, err := chart.InitialConfiguration()
	if err != nil {
		t.Fatal(err)
	}
	ctx := chart.InitialContext()
	if got, err := chart.Observe("typing", config, ctx); err != nil || got != true {
		t.Fatalf("Observe = %v, %v, want true, nil", got, err)
	}
	guard := &sc.Guard{Condition: &sc.Expression{Source: expr}}
	if _, err := chart.EvaluateGuard(guard, ctx); err == nil || !strings.Contains(err.Error(), "CEL compile error") {
		t.Errorf("guard using in_state after an observation returned %v, want a compile error", err)
	}
}
