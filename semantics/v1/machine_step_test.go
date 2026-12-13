package semantics

import (
	"reflect"
	"sort"
	"testing"

	"github.com/tmc/sc"
)

// A stepTest runs events through a MachineWrapper and checks the
// configuration it settles in.
type stepTest struct {
	name   string
	chart  *Statechart
	start  []string // active states; nil means the initial configuration
	events []string
	want   []string // active states afterwards, without __root__
	fired  []string // labels of the transitions of the last step, if set
}

func runStepTests(t *testing.T, tests []stepTest) {
	t.Helper()
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := startMachine(t, tt.chart, tt.start)
			for _, e := range tt.events {
				if _, err := m.Step(e); err != nil {
					t.Fatalf("Step(%q): %v", e, err)
				}
			}
			if got := activeLabels(m.GetCurrentConfiguration()); !reflect.DeepEqual(got, tt.want) {
				t.Errorf("active = %v, want %v", got, tt.want)
			}
			if err := ValidateConfiguration(tt.chart, m.GetCurrentConfiguration()); err != nil {
				t.Errorf("invalid configuration: %v", err)
			}
			if tt.fired != nil {
				h := m.GetStepHistory()
				var got []string
				for _, tr := range h[len(h)-1].Transitions {
					got = append(got, tr.Label)
				}
				if !reflect.DeepEqual(got, tt.fired) {
					t.Errorf("fired = %v, want %v", got, tt.fired)
				}
			}
		})
	}
}

// startMachine returns a running machine over chart. If active is not nil,
// the machine starts in that configuration.
func startMachine(t *testing.T, chart *Statechart, active []string) *MachineWrapper {
	t.Helper()
	m, err := NewMachine(chart, "test", nil)
	if err != nil {
		t.Fatalf("NewMachine: %v", err)
	}
	if active != nil {
		refs := []*sc.StateRef{{Label: RootState.String()}}
		for _, a := range active {
			refs = append(refs, &sc.StateRef{Label: a})
		}
		m.Configuration = &sc.Configuration{States: refs}
	}
	if err := m.Start(); err != nil {
		t.Fatalf("Start: %v", err)
	}
	return m
}

func activeLabels(c *sc.Configuration) []string {
	var s []string
	for _, r := range c.States {
		if r.Label != RootState.String() {
			s = append(s, r.Label)
		}
	}
	sort.Strings(s)
	return s
}

func root(children ...*sc.State) *sc.State {
	return orState(RootState.String(), false, children...)
}

func tr(label, from, event, to string) *sc.Transition {
	t := &sc.Transition{Label: label, Event: event}
	if from != "" {
		t.From = []string{from}
	}
	if to != "" {
		t.To = []string{to}
	}
	return t
}

func initial(s *sc.State) *sc.State {
	s.IsInitial = true
	return s
}

func final(label string) *sc.State {
	return &sc.State{Label: label, Type: sc.StateTypeBasic, IsFinal: true}
}

func history(label string, deep bool) *sc.State {
	h := &sc.State{Label: label, Type: sc.StateTypeBasic, IsHistory: true, HistoryType: sc.HistoryType_HISTORY_TYPE_SHALLOW}
	if deep {
		h.HistoryType = sc.HistoryType_HISTORY_TYPE_DEEP
	}
	return h
}

func withGuard(t *sc.Transition, expr string) *sc.Transition {
	t.Guard = &sc.Guard{Expression: expr}
	return t
}

func withPriority(t *sc.Transition, p int32) *sc.Transition {
	t.Priority = p
	return t
}

func TestDescendantPreemptsAncestor(t *testing.T) {
	// App{Window{Fetching, Idle}}, Closed: both Window and Fetching handle CANCEL.
	chart := func(ts ...*sc.Transition) *Statechart {
		return newChart(root(
			orState("App", true,
				orState("Window", true, leaf("Fetching", true), leaf("Idle", false)),
			),
			leaf("Closed", false),
		), ts...)
	}
	outer := tr("outer", "Window", "CANCEL", "Closed")
	inner := tr("inner", "Fetching", "CANCEL", "Idle")
	runStepTests(t, []stepTest{
		{
			name:   "ancestor first in document order",
			chart:  chart(outer, inner),
			events: []string{"CANCEL"},
			want:   []string{"App", "Idle", "Window"},
			fired:  []string{"inner"},
		},
		{
			name:   "descendant first in document order",
			chart:  chart(tr("inner", "Fetching", "CANCEL", "Idle"), tr("outer", "Window", "CANCEL", "Closed")),
			events: []string{"CANCEL"},
			want:   []string{"App", "Idle", "Window"},
			fired:  []string{"inner"},
		},
		{
			name:   "descendant guard false",
			chart:  chart(tr("outer", "Window", "CANCEL", "Closed"), withGuard(tr("inner", "Fetching", "CANCEL", "Idle"), "false")),
			events: []string{"CANCEL"},
			want:   []string{"Closed"},
			fired:  []string{"outer"},
		},
		{
			// App{Window{Idle, Working{Loading{Fetching, Parsing}}}, Closed}:
			// taking both left Idle and Closed active in App.
			name: "descendant three levels down",
			chart: newChart(root(
				orState("App", true,
					orState("Window", true,
						leaf("Idle", true),
						orState("Working", false,
							orState("Loading", true, leaf("Fetching", true), leaf("Parsing", false)),
						),
					),
					leaf("Closed", false),
				),
			),
				tr("outer", "Window", "CANCEL", "Closed"),
				tr("inner", "Fetching", "CANCEL", "Idle"),
			),
			start:  []string{"App", "Window", "Working", "Loading", "Fetching"},
			events: []string{"CANCEL"},
			want:   []string{"App", "Idle", "Window"},
			fired:  []string{"inner"},
		},
	})
}

func TestExitSetIsDomainDescendants(t *testing.T) {
	// Shop{Cart{Browsing}, Checkout{Payment{Card}, Done}}
	chart := newChart(root(
		orState("Shop", true,
			orState("Cart", true, leaf("Browsing", true)),
			orState("Checkout", false,
				orState("Payment", true, leaf("Card", true), leaf("Cash", false)),
				leaf("Done", false),
			),
		),
	),
		tr("checkout", "Browsing", "CHECKOUT", "Payment"),
		tr("back", "Payment", "BACK", "Cart"),
	)
	runStepTests(t, []stepTest{
		{
			name:   "leaf into sibling subtree",
			chart:  chart,
			events: []string{"CHECKOUT"},
			want:   []string{"Card", "Checkout", "Payment", "Shop"},
		},
		{
			name:   "composite source exits its descendants",
			chart:  chart,
			events: []string{"CHECKOUT", "BACK"},
			want:   []string{"Browsing", "Cart", "Shop"},
		},
		{
			// Checkout{Cart{Browsing, Editing}, Payment{Card{EnterNumber,
			// EnterCVV}, Wallet}}: exiting only Browsing left Cart active
			// beside Payment.
			name: "leaf into sibling of its parent",
			chart: newChart(root(
				orState("Checkout", true,
					orState("Cart", true, leaf("Browsing", true), leaf("Editing", false)),
					orState("Payment", false,
						orState("Card", true, leaf("EnterNumber", true), leaf("EnterCVV", false)),
						leaf("Wallet", false),
					),
				),
			), tr("checkout", "Browsing", "CHECKOUT", "Payment")),
			events: []string{"CHECKOUT"},
			want:   []string{"Card", "Checkout", "EnterNumber", "Payment"},
		},
	})
}

func TestEnterNonInitialBranch(t *testing.T) {
	// Off, On{AM, FM}
	chart := newChart(root(
		leaf("Off", true),
		orState("On", false, leaf("AM", true), leaf("FM", false)),
	), tr("e", "Off", "E", "FM"))
	runStepTests(t, []stepTest{{
		name:   "into non-initial branch",
		chart:  chart,
		events: []string{"E"},
		want:   []string{"FM", "On"},
	}})
}

func TestTransitionsKeepDocumentOrder(t *testing.T) {
	chart := newChart(root(
		andState("Par",
			orState("R1", false, leaf("a", true), leaf("a2", false)),
			orState("R2", false, leaf("x", true), leaf("x2", false)),
			orState("R3", false, leaf("p", true), leaf("p2", false)),
		),
	),
		tr("a", "a", "E", "a2"),
		tr("x", "x", "E", "x2"),
		tr("p", "p", "E", "p2"),
	)
	for i := 0; i < 50; i++ {
		runStepTests(t, []stepTest{{
			name:   "orthogonal",
			chart:  chart,
			events: []string{"E"},
			want:   []string{"Par", "R1", "R2", "R3", "a2", "p2", "x2"},
			fired:  []string{"a", "x", "p"},
		}})
	}
}

func TestCrossRegionConflict(t *testing.T) {
	chart := func(ts ...*sc.Transition) *Statechart {
		return newChart(root(
			initial(andState("Par",
				orState("R1", false, leaf("a1", true)),
				orState("R2", false, leaf("b1", true), leaf("b2", false)),
			)),
			leaf("Out", false),
		), ts...)
	}
	runStepTests(t, []stepTest{
		{
			name:   "leaving transition first",
			chart:  chart(tr("out", "a1", "E", "Out"), tr("in", "b1", "E", "b2")),
			start:  []string{"Par", "R1", "R2", "a1", "b1"},
			events: []string{"E"},
			want:   []string{"Out"},
			fired:  []string{"out"},
		},
		{
			name:   "leaving transition last",
			chart:  chart(tr("in", "b1", "E", "b2"), tr("out", "a1", "E", "Out")),
			start:  []string{"Par", "R1", "R2", "a1", "b1"},
			events: []string{"E"},
			want:   []string{"Out"},
			fired:  []string{"out"},
		},
	})
}

func TestSameSourceFirstInDocumentOrder(t *testing.T) {
	chart := newChart(root(leaf("A", true), leaf("B", false), leaf("C", false)),
		tr("b", "A", "E", "B"),
		tr("c", "A", "E", "C"),
	)
	runStepTests(t, []stepTest{{
		name:   "machine",
		chart:  chart,
		events: []string{"E"},
		want:   []string{"B"},
		fired:  []string{"b"},
	}})
}

func TestExplicitTransitionPriority(t *testing.T) {
	flat := func(ts ...*sc.Transition) *Statechart {
		return newChart(root(leaf("A", true), leaf("B", false), leaf("C", false)), ts...)
	}
	nested := func(ts ...*sc.Transition) *Statechart {
		return newChart(root(
			orState("P", true, leaf("A", true), leaf("A2", false)),
			leaf("C", false),
		), ts...)
	}
	runStepTests(t, []stepTest{
		{
			name:   "higher priority wins over document order",
			chart:  flat(tr("b", "A", "E", "B"), withPriority(tr("c", "A", "E", "C"), 10)),
			events: []string{"E"},
			want:   []string{"C"},
		},
		{
			name:   "equal priority falls back to document order",
			chart:  flat(withPriority(tr("b", "A", "E", "B"), 3), withPriority(tr("c", "A", "E", "C"), 3)),
			events: []string{"E"},
			want:   []string{"B"},
		},
		{
			name:   "higher priority ancestor beats descendant",
			chart:  nested(tr("inner", "A", "E", "A2"), withPriority(tr("outer", "P", "E", "C"), 1)),
			events: []string{"E"},
			want:   []string{"C"},
		},
	})
}

// TestMultiSourceJoin checks that a transition with several sources is a
// join, enabled only when every source is active [H87, HN96, UML join].
func TestMultiSourceJoin(t *testing.T) {
	chart := newChart(root(
		initial(andState("Par",
			orState("R1", false, leaf("a1", true), leaf("a2", false)),
			orState("R2", false, leaf("b1", true), leaf("b2", false)),
		)),
		leaf("Out", false),
	),
		&sc.Transition{Label: "join", From: []string{"a1", "b2"}, To: []string{"Out"}, Event: "E"},
		tr("b", "b1", "F", "b2"),
	)
	runStepTests(t, []stepTest{
		{
			name:   "one source active",
			chart:  chart,
			events: []string{"E"},
			want:   []string{"Par", "R1", "R2", "a1", "b1"},
		},
		{
			name:   "all sources active",
			chart:  chart,
			events: []string{"F", "E"},
			want:   []string{"Out"},
		},
	})
}

func TestEventlessRunToCompletion(t *testing.T) {
	chain := newChart(root(leaf("A", true), leaf("B", false), leaf("C", false)),
		tr("ab", "A", "E", "B"),
		tr("bc", "B", "", "C"),
	)
	orthogonal := newChart(root(
		initial(andState("Par",
			orState("R1", false, leaf("a", true), leaf("b", false)),
			orState("R2", false, leaf("x", true), leaf("y", false)),
		)),
	),
		tr("ab", "a", "E", "b"),
		tr("xy", "x", "", "y"),
	)
	loop := newChart(root(leaf("A", true), leaf("B", false)),
		tr("ab", "A", "", "B"),
		tr("ba", "B", "", "A"),
	)

	tests := []struct {
		name   string
		chart  *Statechart
		start  []string
		event  string
		want   []string
		steps  [][]string // transitions of each recorded microstep
		events []string   // event of each recorded microstep
	}{
		{
			name:   "eventless after event",
			chart:  chain,
			event:  "E",
			want:   []string{"C"},
			steps:  [][]string{{"ab"}, {"bc"}},
			events: []string{"E", ""},
		},
		{
			name:   "event does not enable eventless",
			chart:  orthogonal,
			start:  []string{"Par", "R1", "R2", "a", "x"},
			event:  "E",
			want:   []string{"Par", "R1", "R2", "b", "y"},
			steps:  [][]string{{"ab"}, {"xy"}},
			events: []string{"E", ""},
		},
		{
			name:   "empty event runs eventless only",
			chart:  chain,
			start:  []string{"B"},
			event:  "",
			want:   []string{"C"},
			steps:  [][]string{{"bc"}},
			events: []string{""},
		},
		{
			name:   "unhandled event still stabilizes",
			chart:  chain,
			start:  []string{"B"},
			event:  "NOPE",
			want:   []string{"C"},
			steps:  [][]string{{"bc"}},
			events: []string{""},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Start settles its configuration, so put the machine in an
			// unsettled one afterwards to see what Step does with it.
			m := startMachine(t, tt.chart, nil)
			if tt.start != nil {
				m.Configuration = refs(append([]string{RootState.String()}, tt.start...)...)
			}
			n := len(m.GetStepHistory())
			if _, err := m.Step(tt.event); err != nil {
				t.Fatalf("Step(%q): %v", tt.event, err)
			}
			if got := activeLabels(m.GetCurrentConfiguration()); !reflect.DeepEqual(got, tt.want) {
				t.Errorf("active = %v, want %v", got, tt.want)
			}
			var steps [][]string
			var events []string
			for _, st := range m.GetStepHistory()[n:] {
				var ts []string
				for _, t := range st.Transitions {
					ts = append(ts, t.Label)
				}
				steps = append(steps, ts)
				events = append(events, st.Events[0].Label)
			}
			if !reflect.DeepEqual(steps, tt.steps) || !reflect.DeepEqual(events, tt.events) {
				t.Errorf("microsteps = %v on %q, want %v on %q", steps, events, tt.steps, tt.events)
			}
		})
	}

	t.Run("unstable", func(t *testing.T) {
		m, err := NewMachine(loop, "m", nil)
		if err != nil {
			t.Fatal(err)
		}
		if err := m.Start(); err == nil {
			t.Errorf("Start on an eventless cycle succeeded, want error")
		}
	})
}

func TestNestedFinalRaisesDone(t *testing.T) {
	job := func(ts ...*sc.Transition) *Statechart {
		return newChart(root(
			orState("Job", true, leaf("Working", true), final("Done")),
			leaf("Next", false),
		), ts...)
	}
	par := newChart(root(
		initial(andState("Par",
			orState("R1", false, leaf("a", true), final("af")),
			orState("R2", false, leaf("b", true), final("bf")),
		)),
		leaf("Other", false),
	),
		tr("a", "a", "E", "af"),
		tr("b", "b", "E", "bf"),
		tr("done", "Par", "done.state.Par", "Other"),
	)
	wrapped := newChart(root(
		orState("Top", true, leaf("A", true), final("F")),
	), tr("f", "A", "E", "F"))

	tests := []struct {
		name    string
		chart   *Statechart
		events  []string
		want    []string
		running bool
	}{
		{
			name:    "done event handled",
			chart:   job(tr("finish", "Working", "FINISH", "Done"), tr("next", "Job", "done.state.Job", "Next")),
			events:  []string{"FINISH"},
			want:    []string{"Next"},
			running: true,
		},
		{
			name:    "done event unhandled",
			chart:   job(tr("finish", "Working", "FINISH", "Done")),
			events:  []string{"FINISH", "SKIP"},
			want:    []string{"Done", "Job"},
			running: true,
		},
		{
			name:    "parallel regions all final",
			chart:   par,
			events:  []string{"E"},
			want:    []string{"Other"},
			running: true,
		},
		{
			name:    "final child of the only top-level state",
			chart:   wrapped,
			events:  []string{"E"},
			want:    []string{"F", "Top"},
			running: false,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			m := startMachine(t, tt.chart, nil)
			for _, e := range tt.events {
				if _, err := m.Step(e); err != nil {
					t.Fatalf("Step(%q): %v", e, err)
				}
			}
			if got := activeLabels(m.GetCurrentConfiguration()); !reflect.DeepEqual(got, tt.want) {
				t.Errorf("active = %v, want %v", got, tt.want)
			}
			if m.IsRunning() != tt.running {
				t.Errorf("IsRunning() = %v, want %v", m.IsRunning(), tt.running)
			}
			if m.IsFinal() == tt.running {
				t.Errorf("IsFinal() = %v, want %v", m.IsFinal(), !tt.running)
			}
		})
	}
}

func TestHistoryOfNestedStates(t *testing.T) {
	// Top{Outer{OuterH, a, b}}, Off: leaving Top must record Outer's history.
	shallow := newChart(root(
		orState("Top", true,
			orState("Outer", true, history("OuterH", false), leaf("a", true), leaf("b", false)),
		),
		leaf("Off", false),
	),
		tr("x", "Top", "X", "Off"),
		tr("y", "Off", "Y", "OuterH"),
	)
	// On{H*, AM{p1, p2}, FM}, Off
	deep := newChart(root(
		orState("On", true,
			history("H", true),
			orState("AM", true, leaf("p1", true), leaf("p2", false)),
			leaf("FM", false),
		),
		leaf("Off", false),
	),
		tr("off", "On", "OFF", "Off"),
		tr("on", "Off", "ON", "H"),
	)
	runStepTests(t, []stepTest{
		{
			name:   "shallow history below the source",
			chart:  shallow,
			start:  []string{"Top", "Outer", "b"},
			events: []string{"X", "Y"},
			want:   []string{"Outer", "Top", "b"},
		},
		{
			name:   "deep history",
			chart:  deep,
			start:  []string{"On", "AM", "p2"},
			events: []string{"OFF", "ON"},
			want:   []string{"AM", "On", "p2"},
		},
		{
			// Radio{Off, On{H, FM{FMPreset1, FMPreset2}, AM{AMPreset1,
			// AMPreset2}}}: restoring AM left Off active beside On.
			name: "shallow history exits the source",
			chart: newChart(root(
				orState("Radio", true,
					leaf("Off", true),
					orState("On", false,
						history("H", false),
						orState("FM", true, leaf("FMPreset1", true), leaf("FMPreset2", false)),
						orState("AM", false, leaf("AMPreset1", true), leaf("AMPreset2", false)),
					),
				),
			),
				tr("on", "Off", "POWER", "H"),
				tr("off", "On", "POWER", "Off"),
			),
			start:  []string{"Radio", "On", "AM", "AMPreset2"},
			events: []string{"POWER", "POWER"},
			want:   []string{"AM", "AMPreset1", "On", "Radio"},
			fired:  []string{"on"},
		},
	})
}

func TestTargetlessTransitionStays(t *testing.T) {
	chart := newChart(root(
		orState("S", true, leaf("A", true), leaf("Bs", false)),
	), &sc.Transition{Label: "count", From: []string{"Bs"}, Event: "E", Actions: []*sc.Action{{Label: "increment_count"}}})
	runStepTests(t, []stepTest{{
		name:   "stays in source",
		chart:  chart,
		start:  []string{"S", "Bs"},
		events: []string{"E"},
		want:   []string{"Bs", "S"},
		fired:  []string{"count"},
	}})

	m := startMachine(t, chart, []string{"S", "Bs"})
	if _, err := m.Step("E"); err != nil {
		t.Fatal(err)
	}
	if got := m.GetContext().Fields["count"].GetNumberValue(); got != 1 {
		t.Errorf("count = %v, want 1", got)
	}
}

func BenchmarkStep(b *testing.B) {
	chart := newChart(root(
		orState("Cycle", true, leaf("S1", true), leaf("S2", false), leaf("S3", false), leaf("S4", false)),
	),
		tr("12", "S1", "NEXT", "S2"),
		tr("23", "S2", "NEXT", "S3"),
		tr("34", "S3", "NEXT", "S4"),
		tr("41", "S4", "NEXT", "S1"),
	)
	m, err := NewMachine(chart, "bench", nil)
	if err != nil {
		b.Fatal(err)
	}
	if err := m.Start(); err != nil {
		b.Fatal(err)
	}
	b.ReportAllocs()
	for b.Loop() {
		if _, err := m.Step("NEXT"); err != nil {
			b.Fatal(err)
		}
	}
}
