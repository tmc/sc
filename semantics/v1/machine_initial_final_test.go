package semantics

import (
	"slices"
	"testing"

	"github.com/tmc/sc"
	"google.golang.org/protobuf/proto"
)

func TestStartFinal(t *testing.T) {
	done := func(name string) *sc.State {
		s := initial(final(name))
		s.EntryActions = []*sc.Action{{Label: "increment_count"}}
		return s
	}
	tests := []struct {
		name  string
		chart *Statechart
		count float64
	}{
		{"only leaf", newChart(root(done("F"))), 1},
		{"sibling", newChart(root(done("F"), leaf("A", false))), 1},
		{"wrapped", newChart(root(orState("Top", true, done("F")))), 1},
		{"parallel", newChart(root(initial(andState("Top",
			orState("Left", false, done("L")),
			orState("Right", false, done("R")),
		)))), 2},
		// Completion must halt before the parent can take an eventless
		// transition or respond to its own done event.
		{"before internal events", newChart(root(orState("Top", true, done("F"), leaf("A", false))),
			tr("auto", "Top", "", "A"), tr("done", "Top", "done.state.Top", "A")), 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m, err := NewMachine(tt.chart, "test", nil)
			if err != nil {
				t.Fatal(err)
			}
			if err := m.Start(); err != nil {
				t.Fatal(err)
			}
			if !m.IsFinal() || !m.IsStopped() {
				t.Fatalf("after Start: final=%v stopped=%v", m.IsFinal(), m.IsStopped())
			}
			if _, err := m.Step("next"); err == nil {
				t.Error("Step succeeded after completion")
			}
			h := m.GetStepHistory()
			if len(h) != 2 || h[0].Events[0].Label != "__START__" || h[1].Events[0].Label != "__FINAL__" {
				t.Fatalf("history = %v, want start then final", h)
			}
			if len(h[1].Transitions) != 0 || !proto.Equal(h[0].ResultingConfiguration, h[1].StartingConfiguration) ||
				!proto.Equal(h[1].StartingConfiguration, h[1].ResultingConfiguration) {
				t.Errorf("final step changed configuration: %v", h[1])
			}
			if got := count(t, m); got != tt.count {
				t.Errorf("count = %v, want %v", got, tt.count)
			}
			if !proto.Equal(h[0].Context, h[1].Context) || !proto.Equal(h[0].Context, m.GetContext()) {
				t.Errorf("start and final steps should both record the entry actions: %v", h)
			}
			if err := m.Reset(); err != nil {
				t.Fatal(err)
			}
			if err := m.Start(); err != nil {
				t.Fatal(err)
			}
			if !m.IsStopped() || count(t, m) != tt.count || len(m.GetStepHistory()) != 2 {
				t.Errorf("unexpected state after reset: %v", m.Machine)
			}
		})
	}
}

func TestStartFinalAfterEventlessTransition(t *testing.T) {
	chart := newChart(root(leaf("A", true), final("F")), tr("finish", "A", "", "F"))
	m := startMachine(t, chart, nil)
	if !m.IsStopped() || !m.IsFinal() {
		t.Fatal("eventless transition into final did not halt")
	}
	var events []string
	for _, step := range m.GetStepHistory() {
		events = append(events, step.Events[0].Label)
	}
	if !slices.Equal(events, []string{"__START__", "", "__FINAL__"}) {
		t.Errorf("events = %q, want start, eventless, final", events)
	}
}

func TestStartFinalAfterResumeAndReset(t *testing.T) {
	f := final("F")
	f.EntryActions = []*sc.Action{{Label: "increment_count"}}
	m := startMachine(t, newChart(root(leaf("A", true), f), tr("end", "A", "finish", "F")), nil)
	if err := m.Stop(); err != nil {
		t.Fatal(err)
	}
	if err := m.Start(); err != nil || !m.IsRunning() {
		t.Fatalf("resuming live configuration: running=%v err=%v", m.IsRunning(), err)
	}
	if _, err := m.Step("finish"); err != nil {
		t.Fatal(err)
	}
	if err := m.Start(); err != nil {
		t.Fatal(err)
	}
	if !m.IsStopped() || count(t, m) != 1 {
		t.Errorf("resuming final configuration: stopped=%v context=%v", m.IsStopped(), m.GetContext())
	}
	if err := m.Reset(); err != nil {
		t.Fatal(err)
	}
	if err := m.Start(); err != nil {
		t.Fatal(err)
	}
	if !m.IsRunning() || m.IsFinal() || len(m.GetStepHistory()) != 1 {
		t.Errorf("unexpected state after reset: %v", m.Machine)
	}
}

func TestStartNestedFinalContinues(t *testing.T) {
	chart := newChart(root(orState("Job", true, initial(final("F"))), leaf("Next", false)),
		tr("continue", "Job", "next", "Next"))
	m := startMachine(t, chart, nil)
	if m.IsFinal() || !m.IsRunning() {
		t.Fatal("nested final halted the machine")
	}
	if _, err := m.Step("next"); err != nil {
		t.Fatal(err)
	}
	if got := activeLabels(m.GetCurrentConfiguration()); !slices.Equal(got, []string{"Next"}) {
		t.Errorf("active after next = %v, want [Next]", got)
	}
}
