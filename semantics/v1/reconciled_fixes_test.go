package semantics

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/sc"
	"google.golang.org/protobuf/types/known/structpb"
)

func TestReactionsIgnoreHistoryTargets(t *testing.T) {
	// N13: history pseudostates are outside the paper's syntax, so a
	// transition into one is not taken, and no reaction enters the
	// pseudostate as a state.
	chart := newChart(root(
		leaf("Off", true),
		orState("On", false, history("OnH", false), leaf("AM", true), leaf("FM", false)),
	), tr("power", "Off", "POWER", "OnH"))
	for _, v := range []SemanticsVariant{SemanticsStatemate, SemanticsUML} {
		rs, err := chart.Reactions(v, nil, "POWER")
		if err != nil {
			t.Fatalf("%v: %v", v, err)
		}
		for _, r := range rs {
			if err := ValidateConfiguration(chart, r.Final.Configuration); err != nil {
				t.Errorf("%v: final %v: %v", v, activeLabels(r.Final.Configuration), err)
			}
		}
	}
}

func TestReactionsStabilityUsesContext(t *testing.T) {
	// N14: A --E--> B, B --[x > 5]--> C with x = 1 settles in B.
	chart := newChart(root(leaf("A", true), leaf("B", false), leaf("C", false)),
		tr("ab", "A", "E", "B"),
		withGuard(tr("bc", "B", "", "C"), "context.x > 5"),
	)
	ctx, _ := structpb.NewStruct(map[string]any{"x": 1})
	for _, v := range []SemanticsVariant{SemanticsStatemate, SemanticsUML} {
		rs, err := chart.Reactions(v, &ReconciledRuntime{Context: ctx}, "E")
		if err != nil {
			t.Fatalf("%v: %v", v, err)
		}
		if len(rs) != 1 || !slices.Equal(activeLabels(rs[0].Final.Configuration), []string{"B"}) {
			var got [][]string
			for _, r := range rs {
				got = append(got, activeLabels(r.Final.Configuration))
			}
			t.Errorf("%v: finals = %v, want [[B]]", v, got)
		}
	}
}

func TestReactionsManyCandidates(t *testing.T) {
	// N15: fixpoint semantics considers every transition from an active
	// state; 64 of them must not overflow the step search.
	var ts []*sc.Transition
	for i := range 64 {
		ts = append(ts, tr(fmt.Sprintf("t%d", i), "A", fmt.Sprintf("e%d", i), "A"))
	}
	chart := newChart(root(leaf("A", true)), ts...)
	rs, err := chart.Reactions(SemanticsFixpoint, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(rs) == 0 {
		t.Errorf("no reactions")
	}
}

func TestReactionsTheorem1Counterexample(t *testing.T) {
	// Theorem 1 of Eshuis 2009 fails on chartC6Self. The chart meets
	// C1-C5 and the paper's C6: the only C6 violation pairs v with
	// itself, which only the strict C6 checks. C15 and C17 are also
	// reported, but Theorem 1 does not assume them. Yet the fixpoint
	// and Statemate reactions to e end in different states.
	chart := chartC6Self()
	vs, err := chart.CheckReconciledConstraints(ReconciledOptions{MaxSteps: 256})
	if err != nil {
		t.Fatal(err)
	}
	var ids []ReconciledConstraintID
	for _, v := range vs {
		ids = append(ids, v.Constraint)
		if v.Constraint == ReconciledConstraintC6 && !strings.Contains(v.Message, "transitions v and v ") {
			t.Errorf("C6 violation %q does not pair v with itself", v.Message)
		}
	}
	slices.Sort(ids)
	if want := []ReconciledConstraintID{ReconciledConstraintC15, ReconciledConstraintC17, ReconciledConstraintC6}; !slices.Equal(ids, want) {
		t.Errorf("violations = %v, want %v", ids, want)
	}

	for _, tt := range []struct {
		variant SemanticsVariant
		steps   int
		final   string
	}{
		{SemanticsFixpoint, 1, "s"},
		{SemanticsStatemate, 4, "s2"},
	} {
		rs, err := chart.Reactions(tt.variant, nil, "e")
		if err != nil {
			t.Fatalf("%v: %v", tt.variant, err)
		}
		if len(rs) != 1 {
			t.Fatalf("%v: %d reactions, want 1", tt.variant, len(rs))
		}
		r := rs[0]
		if len(r.Steps) != tt.steps || !slices.Contains(activeLabels(r.Final.Configuration), tt.final) {
			t.Errorf("%v: %d steps ending in %v, want %d steps ending in %s",
				tt.variant, len(r.Steps), activeLabels(r.Final.Configuration), tt.steps, tt.final)
		}
	}
}

// reactionsBenchChart has four orthogonal regions, each two levels deep,
// with a transition out of each leaf and one leaving each region.
func reactionsBenchChart() *Statechart {
	var regions []*sc.State
	var ts []*sc.Transition
	for i := range 4 {
		r := fmt.Sprintf("r%d", i)
		a, b := r+"a", r+"b"
		regions = append(regions, orState(r, false,
			orState(a, true, leaf(a+"1", true), leaf(a+"2", false)),
			orState(b, false, leaf(b+"1", true)),
		))
		ts = append(ts,
			tr(a+"12", a+"1", "E", a+"2"),
			tr(a+"b", a, "E", b),
			tr(b+"a", b+"1", "F", a+"2"),
		)
	}
	return newChart(root(initial(andState("Par", regions...))), ts...)
}

func BenchmarkReactions(b *testing.B) {
	chart := reactionsBenchChart()
	for _, v := range []SemanticsVariant{SemanticsStatemate, SemanticsUML} {
		b.Run(v.String(), func(b *testing.B) {
			for b.Loop() {
				if _, err := chart.Reactions(v, nil, "E"); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func TestReconciledQueriesMatchStatechart(t *testing.T) {
	// The engine's indexed hierarchy queries must agree with the
	// Statechart methods they replace.
	for name, chart := range map[string]*Statechart{
		"bench":   reactionsBenchChart(),
		"example": exampleStatechart1,
		"cross region": newChart(root(
			initial(andState("Par",
				orState("R1", false, leaf("a1", true)),
				orState("R2", false, leaf("b1", true), leaf("b2", false)),
			)),
			leaf("Out", false),
		),
			tr("out", "a1", "E", "Out"),
			tr("b", "b1", "E", "b2"),
			tr("self", "b1", "E", "b1"),
			tr("par", "Par", "E", "Par"),
			tr("across", "a1", "E", "b2"),
		),
	} {
		t.Run(name, func(t *testing.T) {
			e := newReconciledEngine(chart, ReconciledOptions{})
			var labels []StateLabel
			for l := range e.x.states {
				labels = append(labels, StateLabel(l))
			}
			for _, tr := range chart.Transitions {
				var all []StateLabel
				for _, l := range append(slices.Clone(tr.From), tr.To...) {
					all = append(all, StateLabel(l))
				}
				want, err := chart.LeastCommonAncestor(all...)
				if err != nil {
					t.Fatal(err)
				}
				for {
					st, _ := chart.findState(want)
					if st.Type == sc.StateTypeNormal || want == RootState {
						break
					}
					p, _ := chart.GetParent(want)
					want = StateLabel(p.Label)
				}
				if got, err := e.scope(tr); got != want || err != nil {
					t.Errorf("scope(%s) = %s, %v; want %s", tr.Label, got, err, want)
				}
			}
			for _, a := range labels {
				for _, b := range labels {
					check := func(name string, got bool, gotErr error, want bool, wantErr error) {
						t.Helper()
						if got != want || (gotErr == nil) != (wantErr == nil) {
							t.Errorf("%s(%s, %s) = %v, %v; Statechart says %v, %v", name, a, b, got, gotErr, want, wantErr)
						}
					}
					got, gotErr := e.contains(b, a)
					want, wantErr := chart.Descendant(a, b)
					check("contains", got, gotErr, want, wantErr)
					got, gotErr = e.ancestrallyRelated(a, b)
					want, wantErr = chart.AncestrallyRelated(a, b)
					check("ancestrallyRelated", got, gotErr, want, wantErr)
					got, gotErr = e.orthogonal(a, b)
					want, wantErr = chart.Orthogonal(a, b)
					check("orthogonal", got, gotErr, want, wantErr)
					got, gotErr = e.consistent([]StateLabel{a, b})
					want, wantErr = chart.Consistent(a, b)
					check("consistent", got, gotErr, want, wantErr)
				}
			}
		})
	}
}

func TestUMLPriorityBySourceNesting(t *testing.T) {
	chart := newChart(root(
		initial(andState("P",
			orState("RA", false, orState("A", true, leaf("a1", true), leaf("a2", false))),
			orState("RB", false, leaf("b1", true)),
		)),
		leaf("B", false),
	))
	e := newReconciledEngine(chart, ReconciledOptions{})
	tests := []struct {
		name        string
		left, right []string
		want        bool
	}{
		{"nested", []string{"a1"}, []string{"A"}, true},
		{"outer", []string{"A"}, []string{"a1"}, false},
		{"equal", []string{"a1"}, []string{"a1"}, false},
		{"orthogonal", []string{"a1"}, []string{"b1"}, false},
		{"join below parent", []string{"a1", "b1"}, []string{"P"}, true},
		{"reordered sources", []string{"a1", "A"}, []string{"A", "a1"}, false},
		{"same sources", []string{"A", "a1"}, []string{"A", "a1"}, false},
		{"related sources below ancestor", []string{"A", "a1"}, []string{"P"}, true},
		{"overlapping ancestor sources", []string{"P", "a1"}, []string{"P", "b1"}, false},
		{"overlapping ancestor sources reversed", []string{"P", "b1"}, []string{"P", "a1"}, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			left := &sc.Transition{From: tt.left, To: []string{"B"}, Event: "E"}
			right := &sc.Transition{From: tt.right, To: []string{"B"}, Event: "E"}
			got, err := e.higherPriority(left, right, SemanticsUML)
			if err != nil {
				t.Fatal(err)
			}
			if got != tt.want {
				t.Errorf("higherPriority(%v, %v) = %v, want %v", tt.left, tt.right, got, tt.want)
			}
		})
	}
}

func TestUMLPriorityIgnoresSourceOrder(t *testing.T) {
	// The sources of a transition may include a state and its
	// descendant. Their order must not affect priority, and neither of
	// two transitions with the same sources has priority over the other.
	for _, order := range [][]string{{"A", "a1"}, {"a1", "A"}} {
		chart := newChart(root(
			orState("A", true, leaf("a1", true)),
			leaf("B", false),
			leaf("C", false),
		),
			&sc.Transition{Label: "t1", From: []string{"A", "a1"}, To: []string{"B"}, Event: "E"},
			&sc.Transition{Label: "t2", From: order, To: []string{"C"}, Event: "E"},
		)
		t.Run(fmt.Sprint(order), func(t *testing.T) {
			checkUMLFirstSteps(t, chart, "t1", "t2")
		})
	}
}

func TestUMLPriorityOverlappingAncestorSources(t *testing.T) {
	chart := newChart(root(
		initial(andState("P",
			orState("RA", false, leaf("a1", true)),
			orState("RB", false, leaf("b1", true)),
		)),
		leaf("B", false),
		leaf("C", false),
	),
		&sc.Transition{Label: "t1", From: []string{"P", "a1"}, To: []string{"B"}, Event: "E"},
		&sc.Transition{Label: "t2", From: []string{"P", "b1"}, To: []string{"C"}, Event: "E"},
	)
	checkUMLFirstSteps(t, chart, "t1", "t2")
}

// checkUMLFirstSteps checks that the first steps of the UML reactions
// to E are exactly the steps want, each named by transitionSetKey.
func checkUMLFirstSteps(t *testing.T, chart *Statechart, want ...string) {
	t.Helper()
	rs, err := chart.Reactions(SemanticsUML, nil, "E")
	if err != nil {
		t.Fatalf("Reactions: %v", err)
	}
	var got []string
	for _, r := range rs {
		if len(r.Steps) == 0 {
			t.Fatal("reaction with no steps")
		}
		key := transitionSetKey(r.Steps[0].Transitions)
		if !slices.Contains(got, key) {
			got = append(got, key)
		}
	}
	slices.Sort(got)
	if !slices.Equal(got, want) {
		t.Errorf("first steps = %q, want %q", got, want)
	}
}

func TestReactionsPreconditions(t *testing.T) {
	// Reactions does not check the paper's preconditions for a reaction.
	// In completion, the completion transition ab conflicts with ac on e.
	// In selfRaise, t raises its own trigger, violating C2.
	completion := newChart(root(leaf("A", true), leaf("B", false), leaf("C", false)),
		tr("ab", "A", "", "B"),
		tr("ac", "A", "e", "C"),
	)
	selfRaise := newChart(root(leaf("A", true), leaf("B", false)),
		&sc.Transition{Label: "t", From: []string{"A"}, To: []string{"B"}, Event: "x", Actions: []*sc.Action{{Label: "raise:x"}}},
	)
	at := func(state string, queue ...string) *ReconciledRuntime {
		return &ReconciledRuntime{
			Configuration: &sc.Configuration{States: []*sc.StateRef{{Label: RootState.String()}, {Label: state}}},
			Queue:         queue,
		}
	}
	tests := []struct {
		name    string
		chart   *Statechart
		variant SemanticsVariant
		runtime *ReconciledRuntime
		events  []string
		want    []string // each reaction's steps, then its final state
	}{
		{"fixpoint/stable/no events", completion, SemanticsFixpoint, at("B"), nil, []string{"[] B"}},
		{"fixpoint/completion/no events", completion, SemanticsFixpoint, at("A"), nil, []string{"[ab] B"}},
		{"fixpoint/self-trigger/no events", selfRaise, SemanticsFixpoint, at("A"), nil, []string{"[] A", "[t] B"}},
		{"fixpoint/event", completion, SemanticsFixpoint, at("A"), []string{"e"}, []string{"[ab] B", "[ac] C"}},
		{"statemate/stable/no events", completion, SemanticsStatemate, at("B"), nil, []string{"B"}},
		{"statemate/self-trigger/no events", selfRaise, SemanticsStatemate, at("A"), nil, []string{"A"}},
		{"statemate/unstable/no events", completion, SemanticsStatemate, at("A"), nil, []string{"[ab] B"}},
		{"statemate/unstable/event", completion, SemanticsStatemate, at("A"), []string{"e"}, []string{"[ab] B", "[ac] C"}},
		{"single-event/unstable/no events", completion, SemanticsSingleEventStatemate, at("A"), nil, []string{"A"}},
		{"single-event/unstable/event", completion, SemanticsSingleEventStatemate, at("A"), []string{"e"}, []string{"[ab] B", "[ac] C"}},
		{"uml/stable/no events", selfRaise, SemanticsUML, at("A"), nil, []string{"A"}},
		{"uml/queued/no events", selfRaise, SemanticsUML, at("A", "x"), nil, []string{"[t] [] B"}},
		{"uml/unstable/event", completion, SemanticsUML, at("A"), []string{"e"}, []string{"[ab] [] B"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rs, err := tt.chart.Reactions(tt.variant, tt.runtime, tt.events...)
			if err != nil {
				t.Fatal(err)
			}
			var got []string
			for _, r := range rs {
				var parts []string
				for _, step := range r.Steps {
					var ts []string
					for _, transition := range step.Transitions {
						ts = append(ts, transition.Label)
					}
					slices.Sort(ts)
					parts = append(parts, "["+strings.Join(ts, " ")+"]")
				}
				parts = append(parts, strings.Join(activeLabels(r.Final.Configuration), " "))
				got = append(got, strings.Join(parts, " "))
			}
			slices.Sort(got)
			if !slices.Equal(got, tt.want) {
				t.Errorf("reactions = %q, want %q", got, tt.want)
			}
		})
	}
}

func TestReactionsCompleteRuntimeConfiguration(t *testing.T) {
	// A runtime configuration that names only an OR state is completed
	// with its default child before any step is taken.
	chart := newChart(root(
		leaf("Off", true),
		orState("On", false, leaf("AM", true), leaf("FM", false)),
	), tr("tune", "AM", "TUNE", "FM"))
	rt := &ReconciledRuntime{Configuration: &sc.Configuration{States: []*sc.StateRef{{Label: "On"}}}}
	for _, v := range []SemanticsVariant{SemanticsStatemate, SemanticsUML} {
		rs, err := chart.Reactions(v, rt, "TUNE")
		if err != nil {
			t.Fatalf("%v: %v", v, err)
		}
		if len(rs) != 1 || !slices.Equal(activeLabels(rs[0].Final.Configuration), []string{"FM", "On"}) {
			var got [][]string
			for _, r := range rs {
				got = append(got, activeLabels(r.Final.Configuration))
			}
			t.Errorf("%v: finals = %v, want [[FM On]]", v, got)
		}
	}
}

func TestUMLInternalPriority(t *testing.T) {
	// internalBeforeExternal: e raises i while external f is already queued.
	// With UMLInternalPriority, i is processed before f (reaching b2); without
	// it, i is appended after f (reaching b3).
	internalBeforeExternal := newChart(root(
		initial(andState("P",
			orState("R1", false, leaf("a1", true), leaf("a2", false)),
			orState("R2", false, leaf("b1", true), leaf("b2", false), leaf("b3", false)),
		)),
	),
		&sc.Transition{Label: "t_e", From: []string{"a1"}, To: []string{"a2"}, Event: "e", Actions: []*sc.Action{{Label: "raise:i"}}},
		tr("t_i", "b1", "i", "b2"),
		tr("t_f", "b1", "f", "b3"),
	)

	// lifoPrepend: i raises k while older internal event j is already queued.
	// With UMLInternalPriority, k is prepended ahead of j (LIFO-prepend),
	// so t_k fires before j (reaching b3); without it, j fires first (reaching b2).
	lifoPrepend := newChart(root(
		initial(andState("P",
			orState("R1", false, leaf("a1", true), leaf("a2", false)),
			orState("R2", false, leaf("b1", true), leaf("b2", false), leaf("b3", false)),
		)),
	),
		&sc.Transition{Label: "t_i", From: []string{"a1"}, To: []string{"a2"}, Event: "i", Actions: []*sc.Action{{Label: "raise:k"}}},
		tr("t_j", "b1", "j", "b2"),
		tr("t_k", "b1", "k", "b3"),
	)

	tests := []struct {
		name             string
		chart            *Statechart
		queue            []string
		internalPriority bool
		wantSteps        []string
		wantLeaves       []string
	}{
		{
			name:             "internal ahead of external/priority on",
			chart:            internalBeforeExternal,
			queue:            []string{"e", "f"},
			internalPriority: true,
			wantSteps:        []string{"t_e", "t_i", ""},
			wantLeaves:       []string{"a2", "b2"},
		},
		{
			name:             "internal ahead of external/priority off",
			chart:            internalBeforeExternal,
			queue:            []string{"e", "f"},
			internalPriority: false,
			wantSteps:        []string{"t_e", "t_f", ""},
			wantLeaves:       []string{"a2", "b3"},
		},
		{
			name:             "LIFO prepend among internal/priority on",
			chart:            lifoPrepend,
			queue:            []string{"i", "j"},
			internalPriority: true,
			wantSteps:        []string{"t_i", "t_k", ""},
			wantLeaves:       []string{"a2", "b3"},
		},
		{
			name:             "LIFO prepend among internal/priority off",
			chart:            lifoPrepend,
			queue:            []string{"i", "j"},
			internalPriority: false,
			wantSteps:        []string{"t_i", "t_j", ""},
			wantLeaves:       []string{"a2", "b2"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rs, err := tt.chart.ReactionsWithOptions(
				SemanticsUML,
				&ReconciledRuntime{Queue: tt.queue},
				ReconciledOptions{UMLInternalPriority: tt.internalPriority},
			)
			if err != nil {
				t.Fatalf("ReactionsWithOptions() error = %v", err)
			}
			if len(rs) != 1 {
				t.Fatalf("got %d reactions, want 1", len(rs))
			}
			var gotSteps []string
			for _, step := range rs[0].Steps {
				gotSteps = append(gotSteps, transitionSetKey(step.Transitions))
			}
			if !slices.Equal(gotSteps, tt.wantSteps) {
				t.Errorf("steps = %q, want %q", gotSteps, tt.wantSteps)
			}
			assertActiveLeafStates(t, rs[0].Final.Configuration, tt.wantLeaves...)
		})
	}
}
