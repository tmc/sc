package semantics

import (
	"slices"
	"testing"

	"github.com/tmc/sc"
	"google.golang.org/protobuf/types/known/structpb"
)

func counterChart() *Statechart {
	inc := tr("inc", "A", "INC", "A")
	inc.Actions = []*sc.Action{{Label: "increment_count"}}
	return newChart(root(leaf("A", true)), inc)
}

func count(t *testing.T, m *MachineWrapper) float64 {
	t.Helper()
	v, ok := m.GetContext().GetFields()["count"]
	if !ok {
		t.Fatalf("context has no count")
	}
	return v.GetNumberValue()
}

func TestResetRestoresInitialContext(t *testing.T) {
	ctx, _ := structpb.NewStruct(map[string]any{"count": 5})
	m, err := NewMachine(counterChart(), "m", ctx)
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Start(); err != nil {
		t.Fatal(err)
	}
	if _, err := m.Step("INC"); err != nil {
		t.Fatal(err)
	}
	if err := m.Reset(); err != nil {
		t.Fatal(err)
	}
	if got := count(t, m); got != 5 {
		t.Errorf("count after Reset = %v, want 5", got)
	}
	// A second run must not change the context Reset restores.
	m.Start()
	m.Step("INC")
	m.Reset()
	if got := count(t, m); got != 5 {
		t.Errorf("count after second Reset = %v, want 5", got)
	}
}

func TestActionsOnNilFields(t *testing.T) {
	for _, label := range []string{"increment_count", "decrement_count", "reset_count"} {
		t.Run(label, func(t *testing.T) {
			chart := counterChart()
			chart.Transitions[0].Actions[0].Label = label
			m, err := NewMachine(chart, "m", &structpb.Struct{})
			if err != nil {
				t.Fatal(err)
			}
			if err := m.Start(); err != nil {
				t.Fatal(err)
			}
			if _, err := m.Step("INC"); err != nil {
				t.Fatal(err)
			}
			count(t, m)
		})
	}
}

func TestStartStepIsSnapshot(t *testing.T) {
	m, err := NewMachine(counterChart(), "m", nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Start(); err != nil {
		t.Fatal(err)
	}
	if _, err := m.Step("INC"); err != nil {
		t.Fatal(err)
	}
	if err := m.Stop(); err != nil {
		t.Fatal(err)
	}
	h := m.GetStepHistory()
	start, stop := h[0], h[len(h)-1]
	if _, ok := start.Context.GetFields()["count"]; ok {
		t.Errorf("__START__ context = %v, want no count", start.Context)
	}
	if start.ResultingConfiguration == m.Configuration || stop.ResultingConfiguration == m.Configuration {
		t.Errorf("__START__ or __STOP__ step shares the live configuration")
	}
	if stop.Context == m.Context {
		t.Errorf("__STOP__ step shares the live context")
	}
}

func TestGuardMetricsBounded(t *testing.T) {
	ge := NewGuardEvaluator()
	g := &sc.Guard{Expression: "1 < 2"}
	for range 3 * maxComplexityScores {
		if _, err := ge.EvaluateGuard(g, &EvaluationContext{}); err != nil {
			t.Fatal(err)
		}
	}
	if n := len(ge.GetMetrics().ComplexityScores); n > maxComplexityScores {
		t.Errorf("len(ComplexityScores) = %d, want at most %d", n, maxComplexityScores)
	}
}

func TestStateEntryExitActions(t *testing.T) {
	act := func(label string) []*sc.Action { return []*sc.Action{{Label: label}} }
	// B{Z}, C{D}: B --E--> C. Each case pairs reset_count with
	// increment_count, which leaves count at 1 only in the right order.
	chart := func(set func(b, z, c, d *sc.State, t *sc.Transition)) *Statechart {
		z := leaf("Z", true)
		b := orState("B", true, z)
		d := leaf("D", true)
		c := orState("C", false, d)
		t := tr("e", "B", "E", "C")
		set(b, z, c, d, t)
		return newChart(root(b, c), t)
	}
	tests := []struct {
		name string
		set  func(b, z, c, d *sc.State, t *sc.Transition)
	}{
		{"exit inner before outer", func(b, z, c, d *sc.State, t *sc.Transition) {
			z.ExitActions = act("reset_count")
			b.ExitActions = act("increment_count")
		}},
		{"exit before transition", func(b, z, c, d *sc.State, t *sc.Transition) {
			b.ExitActions = act("reset_count")
			t.Actions = act("increment_count")
		}},
		{"transition before entry", func(b, z, c, d *sc.State, t *sc.Transition) {
			t.Actions = act("reset_count")
			c.EntryActions = act("increment_count")
		}},
		{"entry outer before default inner", func(b, z, c, d *sc.State, t *sc.Transition) {
			c.EntryActions = act("reset_count")
			d.EntryActions = act("increment_count")
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx, _ := structpb.NewStruct(map[string]any{"count": 7})
			m, err := NewMachine(chart(tt.set), "m", ctx)
			if err != nil {
				t.Fatal(err)
			}
			if err := m.Start(); err != nil {
				t.Fatal(err)
			}
			if _, err := m.Step("E"); err != nil {
				t.Fatal(err)
			}
			if got := count(t, m); got != 1 {
				t.Errorf("count = %v, want 1", got)
			}
		})
	}
}

func TestStartEntersInitialConfiguration(t *testing.T) {
	act := func(label string) []*sc.Action { return []*sc.Action{{Label: label}} }
	a := leaf("A", true)
	a.EntryActions = act("increment_count")
	p := orState("P", true, a)
	p.EntryActions = act("reset_count") // outer entry runs first
	m, err := NewMachine(newChart(root(p)), "m", nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Start(); err != nil {
		t.Fatal(err)
	}
	if got := count(t, m); got != 1 {
		t.Errorf("count after Start = %v, want 1", got)
	}
	// A restart resumes; it does not enter the configuration again.
	m.Stop()
	m.Start()
	if got := count(t, m); got != 1 {
		t.Errorf("count after restart = %v, want 1", got)
	}
	m.Reset()
	m.Start()
	if got := count(t, m); got != 1 {
		t.Errorf("count after Reset and Start = %v, want 1", got)
	}
}

func TestStartSettles(t *testing.T) {
	tests := []struct {
		name  string
		chart *Statechart
		want  []string
	}{{
		name:  "eventless",
		chart: newChart(root(leaf("A", true), leaf("B", false)), tr("ab", "A", "", "B")),
		want:  []string{"B"},
	}, {
		name: "done event",
		chart: newChart(root(
			orState("P", true, initial(final("F"))),
			leaf("Q", false),
		), tr("done", "P", "done.state.P", "Q")),
		want: []string{"Q"},
	}}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := startMachine(t, tt.chart, nil)
			if got := activeLabels(m.GetCurrentConfiguration()); !slices.Equal(got, tt.want) {
				t.Errorf("active after Start = %v, want %v", got, tt.want)
			}
		})
	}
}
