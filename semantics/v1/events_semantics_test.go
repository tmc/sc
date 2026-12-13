package semantics

import (
	"slices"
	"testing"
	"time"

	"github.com/tmc/sc"
	"google.golang.org/protobuf/types/known/structpb"
)

// process sends events to a new processor over machine, waits until it
// has processed them all, and returns the resulting configuration.
func process(t *testing.T, machine *sc.Machine, events ...string) (*EventProcessor, *sc.Configuration) {
	t.Helper()
	ep := NewEventProcessor(machine)
	ep.EnableTracing()
	ep.Start()
	defer ep.Stop()
	for _, e := range events {
		if err := ep.SendEvent(e, nil); err != nil {
			t.Fatal(err)
		}
	}
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		n := 0
		for _, tr := range ep.GetTrace() {
			if tr.Event.Type == EventTypeExternal {
				n++
			}
		}
		if n == len(events) {
			return ep, ep.GetConfiguration()
		}
		time.Sleep(time.Millisecond)
	}
	t.Fatalf("events not processed")
	return nil, nil
}

func TestEventProcessorSemantics(t *testing.T) {
	// N16: the processor takes transitions by the same rules as
	// MachineWrapper.Step.
	tests := []struct {
		name   string
		chart  *Statechart
		events []string
		want   []string
	}{{
		name: "leaving a composite exits its descendants",
		chart: newChart(root(orState("Outer", true, leaf("In", true)), leaf("Other", false)),
			tr("go", "In", "GO", "Other")),
		events: []string{"GO"},
		want:   []string{"Other"},
	}, {
		name: "eventless transitions run to completion",
		chart: newChart(root(leaf("A", true), leaf("B", false), leaf("C", false)),
			tr("ab", "A", "E", "B"), tr("bc", "B", "", "C")),
		events: []string{"E"},
		want:   []string{"C"},
	}, {
		name: "false guard disables its transition",
		chart: newChart(root(leaf("A", true), leaf("B", false), leaf("C", false)),
			withGuard(tr("ab", "A", "E", "B"), "1 > 2"), tr("ac", "A", "E", "C")),
		events: []string{"E"},
		want:   []string{"C"},
	}, {
		name: "entering a composite enters its default",
		chart: newChart(root(leaf("A", true), orState("P", false, leaf("P1", true))),
			tr("ap", "A", "E", "P")),
		events: []string{"E"},
		want:   []string{"P", "P1"},
	}}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx, _ := structpb.NewStruct(map[string]any{"count": 0})
			c, err := tt.chart.InitialConfiguration()
			if err != nil {
				t.Fatal(err)
			}
			m := &sc.Machine{Statechart: tt.chart.Statechart, Configuration: c, Context: ctx}
			_, got := process(t, m, tt.events...)
			if l := activeLabels(got); !slices.Equal(l, tt.want) {
				t.Errorf("configuration = %v, want %v", l, tt.want)
			}
			if err := ValidateConfiguration(tt.chart, got); err != nil {
				t.Errorf("invalid configuration: %v", err)
			}
			if n := ctx.Fields["count"].GetNumberValue(); n != 0 {
				t.Errorf("count = %v; transitions without actions changed it", n)
			}
		})
	}
}

func TestEventProcessorRunsActions(t *testing.T) {
	inc := tr("ab", "A", "E", "B")
	inc.Actions = []*sc.Action{{Label: "increment_count"}}
	b := leaf("B", false)
	b.EntryActions = []*sc.Action{{Label: "increment_count"}}
	chart := newChart(root(leaf("A", true), b), inc)
	ctx, _ := structpb.NewStruct(map[string]any{"count": 0})
	c, _ := chart.InitialConfiguration()
	ep, _ := process(t, &sc.Machine{Statechart: chart.Statechart, Configuration: c, Context: ctx}, "E")
	if n := ctx.Fields["count"].GetNumberValue(); n != 2 {
		t.Errorf("count = %v, want 2", n)
	}
	var entered, exited []string
	for _, tr := range ep.GetTrace() {
		switch tr.Event.Type {
		case EventTypeEntry:
			entered = append(entered, tr.Event.TargetStates...)
		case EventTypeExit:
			exited = append(exited, tr.Event.TargetStates...)
		}
	}
	if !slices.Equal(entered, []string{"B"}) || !slices.Equal(exited, []string{"A"}) {
		t.Errorf("trace entered %v, exited %v; want [B], [A]", entered, exited)
	}
}
