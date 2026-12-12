package semantics

import (
	"fmt"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/tmc/sc"
	"google.golang.org/protobuf/testing/protocmp"
)

func TestReactionsWorkLimit(t *testing.T) {
	events := strings.Fields("a b c d e f g h i j")
	start := tr("start", "A", "go", "B")
	for _, event := range events {
		start.Actions = append(start.Actions, &sc.Action{Label: "raise:" + event})
	}
	chart := newChart(root(leaf("A", true), leaf("B", false)), start)

	// Every subset of these transitions is consistent.
	var regions []*sc.State
	var loops []*sc.Transition
	for i := range 20 {
		id := fmt.Sprintf("a%d", i)
		regions = append(regions, orState("r"+id, false, leaf(id, true)))
		loops = append(loops, tr("t"+id, id, "go", id))
	}
	parallel := newChart(root(initial(andState("P", regions...))), loops...)

	// Two choices at each step. Every path is short, but the total
	// number of paths grows exponentially.
	var states []*sc.State
	var edges []*sc.Transition
	for i := range 16 {
		id := fmt.Sprintf("s%d", i)
		states = append(states, leaf(id, i == 0))
		if i > 0 {
			from := states[i-1].Label
			edges = append(edges, tr("left"+id, from, "", id), tr("right"+id, from, "", id))
		}
	}
	branching := newChart(root(states...), edges...)

	for _, tt := range []struct {
		name    string
		chart   *Statechart
		variant SemanticsVariant
		events  []string
		limit   int
	}{
		{"tiny", chart, SemanticsStatemate, []string{"go"}, 2},
		{"external UML", chart, SemanticsUML, events, 50000},
		{"external single event", chart, SemanticsSingleEventStatemate, events, 50000},
		{"generated", chart, SemanticsUML, []string{"go"}, 50000},
		{"consistency matrix", parallel, SemanticsFixpoint, nil, 100},
		{"consistent subsets", parallel, SemanticsStatemate, []string{"go"}, 50000},
		{"branching UML", branching, SemanticsUML, nil, 50000},
		{"branching Statemate", branching, SemanticsStatemate, nil, 50000},
	} {
		t.Run(tt.name, func(t *testing.T) {
			opts := ReconciledOptions{MaxWork: tt.limit}
			got, err := tt.chart.ReactionsWithOptions(tt.variant, nil, opts, tt.events...)
			if got != nil || err == nil || !strings.Contains(err.Error(), fmt.Sprintf("work limit of %d", tt.limit)) {
				t.Fatalf("got %d reactions, %v, want nil and work limit error", len(got), err)
			}
		})
	}
}

func TestReactionsWorkParity(t *testing.T) {
	start := tr("start", "A", "go", "B")
	start.Actions = []*sc.Action{{Label: "raise:finish"}, {Label: "raise:notify"}}
	chart := newChart(root(leaf("A", true), leaf("B", false), leaf("C", false)),
		start, tr("finish", "B", "finish", "C"))
	for _, variant := range []SemanticsVariant{
		SemanticsFixpoint, SemanticsStatemate, SemanticsSingleEventStatemate, SemanticsUML,
	} {
		t.Run(variant.String(), func(t *testing.T) {
			input := []string{"go", "noop", "go"}
			want, err := chart.Reactions(variant, nil, input...)
			if err != nil {
				t.Fatal(err)
			}
			opts := ReconciledOptions{MaxWork: 50000}
			got, err := chart.ReactionsWithOptions(variant, nil, opts, input...)
			if err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff(want, got, protocmp.Transform()); diff != "" {
				t.Errorf("bounded reactions differ (-want +got):\n%s", diff)
			}
			if variant == SemanticsFixpoint {
				return
			}
			opts.MaxSteps = 1
			rs, err := chart.ReactionsWithOptions(variant, nil, opts, "go")
			n := 1
			if variant == SemanticsUML {
				n = 2 // Each ordering of the generated queue survives.
			}
			if err != nil || len(rs) != n {
				t.Fatalf("MaxSteps = 1 produced %d reactions, %v, want %d", len(rs), err, n)
			}
			for _, r := range rs {
				if !r.Diverged || len(r.Steps) != 1 {
					t.Errorf("got %d steps, diverged = %v, want one diverged step", len(r.Steps), r.Diverged)
				}
			}
		})
	}
}

func TestReactionWorkCopies(t *testing.T) {
	e := &reconciledEngine{options: ReconciledOptions{MaxWork: 100}}
	if queues, err := e.enqueueGenerated(make([]string, 100), []string{"a", "b"}); err == nil || queues != nil {
		t.Errorf("copied queues past work limit")
	}
	e = &reconciledEngine{options: ReconciledOptions{MaxWork: 100}}
	suffix := &ReconciledReaction{Steps: make([]*sc.Step, 60), Final: &ReconciledRuntime{}}
	if r, err := e.join(make([]*sc.Step, 60), suffix); err == nil || r != nil {
		t.Errorf("copied steps past work limit")
	}
}

func TestReactionPermutations(t *testing.T) {
	e := &reconciledEngine{options: ReconciledOptions{MaxWork: 100}}
	got, err := e.uniquePermutations([]string{"b", "a", "a"})
	if err != nil {
		t.Fatal(err)
	}
	want := [][]string{{"a", "a", "b"}, {"a", "b", "a"}, {"b", "a", "a"}}
	if diff := cmp.Diff(want, got); diff != "" {
		t.Errorf("event orders (-want +got):\n%s", diff)
	}
}
