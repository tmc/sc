package semantics

import (
	"slices"
	"sync"
	"testing"

	"github.com/tmc/sc"
	"google.golang.org/protobuf/types/known/structpb"
)

// executeTransitions runs ExecuteTransitions for each event from the
// initial configuration and returns the final configuration.
func executeTransitions(t *testing.T, chart *Statechart, events ...string) *sc.Configuration {
	t.Helper()
	c, err := chart.InitialConfiguration()
	if err != nil {
		t.Fatal(err)
	}
	for _, e := range events {
		r, err := chart.ExecuteTransitions(c, &structpb.Struct{}, e)
		if err != nil {
			t.Fatalf("ExecuteTransitions(%s): %v", e, err)
		}
		c = r.NewConfig
	}
	return c
}

func TestExecuteTransitionsSCXML(t *testing.T) {
	tests := []struct {
		name   string
		chart  *Statechart
		events []string
		want   []string
	}{{
		// N8: the first transition in document order wins a same-source tie.
		name: "same source first in document order",
		chart: newChart(root(leaf("A", true), leaf("B", false), leaf("C", false)),
			tr("b", "A", "E", "B"),
			tr("c", "A", "E", "C"),
		),
		events: []string{"E"},
		want:   []string{"B"},
	}, {
		// N6: transitions in different regions conflict when their exit
		// sets intersect.
		name: "cross-region conflict",
		chart: newChart(root(
			initial(andState("Par",
				orState("R1", false, leaf("a1", true)),
				orState("R2", false, leaf("b1", true), leaf("b2", false)),
			)),
			leaf("Out", false),
		),
			tr("out", "a1", "E", "Out"),
			tr("b", "b1", "E", "b2"),
		),
		events: []string{"E"},
		want:   []string{"Out"},
	}, {
		name: "descendant preempts ancestor",
		chart: newChart(root(
			orState("W", true, leaf("Fetching", true), leaf("Idle", false)),
			leaf("Closed", false),
		),
			tr("close", "W", "CANCEL", "Closed"),
			tr("idle", "Fetching", "CANCEL", "Idle"),
		),
		events: []string{"CANCEL"},
		want:   []string{"Idle", "W"},
	}, {
		name: "orthogonal regions both fire",
		chart: newChart(root(
			initial(andState("Par",
				orState("R1", false, leaf("a1", true), leaf("a2", false)),
				orState("R2", false, leaf("b1", true), leaf("b2", false)),
			)),
		),
			tr("a", "a1", "E", "a2"),
			tr("b", "b1", "E", "b2"),
		),
		events: []string{"E"},
		want:   []string{"Par", "R1", "R2", "a2", "b2"},
	}}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := executeTransitions(t, tt.chart, tt.events...)
			if got := activeLabels(c); !slices.Equal(got, tt.want) {
				t.Errorf("configuration = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestExecuteTransitionsKeepsRoot(t *testing.T) {
	// N17: the new configuration includes the root, as
	// InitialConfiguration does, and is valid.
	chart := newChart(root(leaf("A", true), leaf("B", false)), tr("b", "A", "E", "B"))
	c := executeTransitions(t, chart, "E")
	if !slices.ContainsFunc(c.States, func(r *sc.StateRef) bool { return r.Label == RootState.String() }) {
		t.Errorf("configuration %v lacks the root", activeLabels(c))
	}
	if err := ValidateConfiguration(chart, c); err != nil {
		t.Errorf("ValidateConfiguration: %v", err)
	}
}

func TestExecuteTransitionsStateActions(t *testing.T) {
	// N21: B{Z} --E--> C{D} exits Z then B and enters C then D, running
	// State.ExitActions and State.EntryActions.
	var (
		mu  sync.Mutex
		log []string
	)
	rec := func(label string) []*sc.Action {
		RegisterGlobalAction("etrec:"+label, func(*structpb.Struct) error {
			mu.Lock()
			log = append(log, label)
			mu.Unlock()
			return nil
		})
		return []*sc.Action{{Label: "etrec:" + label}}
	}
	z := leaf("Z", true)
	z.ExitActions = rec("exit Z")
	b := orState("B", true, z)
	b.ExitActions = rec("exit B")
	d := leaf("D", true)
	d.EntryActions = rec("entry D")
	c := orState("C", false, d)
	c.EntryActions = rec("entry C")
	t1 := tr("e", "B", "E", "C")
	t1.Actions = rec("transition")
	executeTransitions(t, newChart(root(b, c), t1), "E")
	want := []string{"exit Z", "exit B", "transition", "entry C", "entry D"}
	if !slices.Equal(log, want) {
		t.Errorf("actions = %v, want %v", log, want)
	}
}

func TestExecuteTransitionsJoin(t *testing.T) {
	chart := newChart(root(
		initial(andState("Par",
			orState("R1", false, leaf("a1", true)),
			orState("R2", false, leaf("b1", true), leaf("b2", false)),
		)),
		leaf("Out", false),
	), &sc.Transition{Label: "join", From: []string{"a1", "b2"}, To: []string{"Out"}, Event: "E"})
	c := executeTransitions(t, chart, "E")
	if got := activeLabels(c); slices.Contains(got, "Out") {
		t.Errorf("configuration = %v; join fired with b2 inactive", got)
	}
}
