package semantics

import (
	"slices"
	"strings"
	"testing"

	"github.com/tmc/sc"
	"google.golang.org/protobuf/types/known/structpb"
)

// A crossCheckCase is a chart within the reconciled paper's syntax (no
// eventless transitions, history or generated events) and events to send
// it. known lists, per variant, the indexes of events for which the SCXML
// microstep is not a step that variant allows.
type crossCheckCase struct {
	name   string
	chart  *Statechart
	events []string
	known  map[SemanticsVariant][]int
}

func crossCheckCases() []crossCheckCase {
	withPriority := func(t *sc.Transition, p int32) *sc.Transition {
		t.Priority = p
		return t
	}
	return []crossCheckCase{{
		name: "same source",
		chart: newChart(root(leaf("A", true), leaf("B", false), leaf("C", false)),
			tr("b", "A", "E", "B"),
			tr("c", "A", "E", "C"),
		),
		events: []string{"E"},
	}, {
		name: "cross-region exit",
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
	}, {
		name: "descendant and ancestor",
		chart: newChart(root(
			orState("W", true, leaf("Fetching", true), leaf("Idle", false)),
			leaf("Closed", false),
		),
			tr("close", "W", "CANCEL", "Closed"),
			tr("idle", "Fetching", "CANCEL", "Idle"),
		),
		events: []string{"CANCEL"},
		// STATEMATE gives the transition with the outer scope priority.
		known: map[SemanticsVariant][]int{SemanticsStatemate: {0}},
	}, {
		name: "ancestor with higher priority",
		chart: newChart(root(
			orState("W", true, leaf("Fetching", true), leaf("Idle", false)),
			leaf("Closed", false),
		),
			withPriority(tr("close", "W", "CANCEL", "Closed"), 1),
			tr("idle", "Fetching", "CANCEL", "Idle"),
		),
		events: []string{"CANCEL"},
		// The reconciled semantics has no explicit priority.
		known: map[SemanticsVariant][]int{SemanticsUML: {0}},
	}, {
		name: "orthogonal regions",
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
	}, {
		name: "self loop and sibling",
		chart: newChart(root(
			orState("W", true, leaf("A", true), leaf("B", false)),
		),
			tr("loop", "W", "E", "W"),
			tr("ab", "A", "E", "B"),
		),
		events: []string{"E"},
	}, {
		name: "join",
		chart: newChart(root(
			initial(andState("Par",
				orState("R1", false, leaf("a1", true)),
				orState("R2", false, leaf("b1", true)),
			)),
			leaf("Out", false),
		),
			&sc.Transition{Label: "join", From: []string{"a1", "b1"}, To: []string{"Out"}, Event: "E"},
		),
		events: []string{"E"},
	}, {
		name:   "four regions",
		chart:  reactionsBenchChart(),
		events: []string{"E", "F", "E"},
		// As in "descendant and ancestor", in each region.
		known: map[SemanticsVariant][]int{SemanticsStatemate: {0}},
	}}
}

// crossCheck steps a machine through events and, before each event,
// reports the transitions Step's microstep took and the steps Reactions
// allows under variant.
func crossCheck(t *testing.T, chart *Statechart, events []string, variant SemanticsVariant) (took []string, allowed [][]string) {
	t.Helper()
	m, err := NewMachine(chart, "crosscheck", &structpb.Struct{})
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Start(); err != nil {
		t.Fatal(err)
	}
	e := newReconciledEngine(chart, ReconciledOptions{MaxSteps: 256})
	for _, ev := range events {
		config := cloneConfiguration(m.Configuration)
		steps, err := e.validSteps(config, &structpb.Struct{}, []string{ev}, variant)
		if err != nil {
			t.Fatalf("validSteps(%s): %v", ev, err)
		}
		n := len(m.StepHistory)
		if _, err := m.Step(ev); err != nil {
			t.Fatalf("Step(%s): %v", ev, err)
		}
		var got []string
		if len(m.StepHistory) > n {
			for _, tr := range m.StepHistory[n].Transitions {
				got = append(got, tr.Label)
			}
		}
		slices.Sort(got)
		took = append(took, strings.Join(got, "+"))
		var as []string
		for _, st := range steps {
			var ls []string
			for _, tr := range st {
				ls = append(ls, tr.Label)
			}
			slices.Sort(ls)
			as = append(as, strings.Join(ls, "+"))
		}
		allowed = append(allowed, as)
	}
	return took, allowed
}

func TestSCXMLStepIsReconciledStep(t *testing.T) {
	// Each microstep Step takes should be one of the steps the reconciled
	// semantics allows. The known exceptions all break constraint C13, so
	// a chart that meets every constraint must have none.
	for _, c := range crossCheckCases() {
		t.Run(c.name, func(t *testing.T) {
			violations, err := c.chart.CheckReconciledConstraints(ReconciledOptions{})
			if err != nil {
				t.Fatal(err)
			}
			for _, v := range []SemanticsVariant{SemanticsStatemate, SemanticsUML} {
				if len(violations) == 0 && len(c.known[v]) > 0 {
					t.Errorf("%s: chart meets every constraint but lists known differences", v)
				}
				took, allowed := crossCheck(t, c.chart, c.events, v)
				for i, ev := range c.events {
					agree := slices.Contains(allowed[i], took[i])
					if want := !slices.Contains(c.known[v], i); agree != want {
						t.Errorf("%s: event %d (%s): Step took %q, %s allows %q", v, i, ev, took[i], v, allowed[i])
					}
				}
			}
		})
	}
}
