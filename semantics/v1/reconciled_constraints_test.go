package semantics

import (
	"reflect"
	"slices"
	"sort"
	"strings"
	"testing"

	"github.com/tmc/sc"
)

func TestCheckReconciledConstraints_FindsEachConstraint(t *testing.T) {
	tests := []struct {
		name string
		id   ReconciledConstraintID
		opts ReconciledOptions
		make func() *Statechart
	}{
		{
			name: "C1",
			id:   ReconciledConstraintC1,
			opts: ReconciledOptions{MaxSteps: 256, UMLInternalPriority: true},
			make: chartC1,
		},
		{
			name: "C2",
			id:   ReconciledConstraintC2,
			opts: ReconciledOptions{MaxSteps: 256, UMLInternalPriority: true},
			make: chartC2,
		},
		{
			name: "C3",
			id:   ReconciledConstraintC3,
			opts: ReconciledOptions{MaxSteps: 256, UMLInternalPriority: true},
			make: chartC3,
		},
		{
			name: "C4",
			id:   ReconciledConstraintC4,
			opts: ReconciledOptions{MaxSteps: 256, UMLInternalPriority: true},
			make: chartC4,
		},
		{
			name: "C5",
			id:   ReconciledConstraintC5,
			opts: ReconciledOptions{MaxSteps: 256, UMLInternalPriority: true},
			make: chartC5,
		},
		{
			name: "C6",
			id:   ReconciledConstraintC6,
			opts: ReconciledOptions{MaxSteps: 256, UMLInternalPriority: true},
			make: chartC6,
		},
		{
			name: "C6 self",
			id:   ReconciledConstraintC6,
			opts: ReconciledOptions{MaxSteps: 256, UMLInternalPriority: true},
			make: chartC6Self,
		},
		{
			name: "C7",
			id:   ReconciledConstraintC7,
			opts: ReconciledOptions{MaxSteps: 256, UMLInternalPriority: true},
			make: chartC7,
		},
		{
			name: "C8",
			id:   ReconciledConstraintC8,
			opts: ReconciledOptions{MaxSteps: 256, UMLInternalPriority: true},
			make: chartC8,
		},
		{
			name: "C9",
			id:   ReconciledConstraintC9,
			opts: ReconciledOptions{MaxSteps: 256, UMLInternalPriority: true},
			make: chartC9,
		},
		{
			name: "C10",
			id:   ReconciledConstraintC10,
			opts: ReconciledOptions{MaxSteps: 256, UMLInternalPriority: true},
			make: chartC10,
		},
		{
			name: "C11",
			id:   ReconciledConstraintC11,
			opts: ReconciledOptions{MaxSteps: 256, UMLInternalPriority: true},
			make: chartC11,
		},
		{
			name: "C12",
			id:   ReconciledConstraintC12,
			opts: ReconciledOptions{MaxSteps: 256, UMLInternalPriority: true},
			make: chartC12,
		},
		{
			name: "C12 internal-external",
			id:   ReconciledConstraintC12,
			opts: ReconciledOptions{MaxSteps: 256, UMLInternalPriority: true},
			make: chartC12InternalExternal,
		},
		{
			name: "C12 internal-internal",
			id:   ReconciledConstraintC12,
			opts: ReconciledOptions{MaxSteps: 256, UMLInternalPriority: true},
			make: chartC12Internal,
		},
		{
			name: "C13",
			id:   ReconciledConstraintC13,
			opts: ReconciledOptions{MaxSteps: 256, UMLInternalPriority: true},
			make: chartC13,
		},
		{
			name: "C13 completion",
			id:   ReconciledConstraintC13,
			opts: ReconciledOptions{MaxSteps: 256, UMLInternalPriority: true},
			make: chartC13Completion,
		},
		{
			name: "C14",
			id:   ReconciledConstraintC14,
			opts: ReconciledOptions{MaxSteps: 256, UMLInternalPriority: true},
			make: chartC14,
		},
		{
			name: "C15",
			id:   ReconciledConstraintC15,
			opts: ReconciledOptions{MaxSteps: 256, UMLInternalPriority: true},
			make: chartC15,
		},
		{
			name: "C15 completion",
			id:   ReconciledConstraintC15,
			opts: ReconciledOptions{MaxSteps: 256, UMLInternalPriority: true},
			make: chartC15Completion,
		},
		{
			name: "C16",
			id:   ReconciledConstraintC16,
			opts: ReconciledOptions{MaxSteps: 256, UMLInternalPriority: true},
			make: chartC16,
		},
		{
			name: "C17",
			id:   ReconciledConstraintC17,
			opts: ReconciledOptions{MaxSteps: 256},
			make: chartC3,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			violations, err := tt.make().CheckReconciledConstraints(tt.opts)
			if err != nil {
				t.Fatalf("CheckReconciledConstraints() error = %v", err)
			}
			if !hasConstraint(violations, tt.id) {
				t.Fatalf("CheckReconciledConstraints() missing %s in %+v", tt.id, violations)
			}
		})
	}
}

func TestC12ViolationsDeterministic(t *testing.T) {
	tests := []struct {
		name string
		opts ReconciledOptions
		make func() *Statechart
	}{
		{
			name: "two states four events",
			opts: ReconciledOptions{UMLInternalPriority: true},
			make: func() *Statechart {
				return newChart(
					root(leaf("A", true), leaf("B", false)),
					tr("t1", "A", "e1", "B"),
					tr("t2", "B", "e2", "A"),
					tr("t3", "A", "e3", "B"),
					tr("t4", "B", "e4", "A"),
				)
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			first, err := tt.make().CheckReconciledConstraints(tt.opts)
			if err != nil {
				t.Fatalf("CheckReconciledConstraints() error = %v", err)
			}
			for i := 0; i < 50; i++ {
				got, err := tt.make().CheckReconciledConstraints(tt.opts)
				if err != nil {
					t.Fatalf("CheckReconciledConstraints() error = %v", err)
				}
				if !reflect.DeepEqual(got, first) {
					t.Fatalf("CheckReconciledConstraints() run %d = %+v, first run = %+v", i, got, first)
				}
			}
		})
	}
}

// TestC13CompletionScopes shows why C13 must cover completion
// transitions: Statemate takes only out, whose scope is the root, but
// UML can also take in, which no Statemate run matches.
func TestC13CompletionScopes(t *testing.T) {
	tests := []struct {
		variant SemanticsVariant
		want    []string
	}{
		{SemanticsStatemate, []string{"B,__root__"}},
		{SemanticsUML, []string{"A,__root__,a2", "B,__root__"}},
	}
	for _, tt := range tests {
		t.Run(tt.variant.String(), func(t *testing.T) {
			reactions, err := chartC13Completion().Reactions(tt.variant, nil)
			if err != nil {
				t.Fatalf("Reactions() error = %v", err)
			}
			seen := make(map[string]bool)
			var got []string
			for _, reaction := range reactions {
				key := strings.Join(labels(reaction.Final.Configuration), ",")
				if !seen[key] {
					seen[key] = true
					got = append(got, key)
				}
			}
			sort.Strings(got)
			if !slices.Equal(got, tt.want) {
				t.Fatalf("final configurations = %q, want %q", got, tt.want)
			}
		})
	}
}

func hasConstraint(violations []ReconciledConstraintViolation, want ReconciledConstraintID) bool {
	for _, violation := range violations {
		if violation.Constraint == want {
			return true
		}
	}
	return false
}

// TestC12MakesRelevantThroughCompletionCycle checks that L makes T2
// relevant through the completion cycle c1, c2, whatever the order in
// which the transitions are declared.
func TestC12MakesRelevantThroughCompletionCycle(t *testing.T) {
	L := &sc.Transition{Label: "L", From: []string{"s0"}, To: []string{"a"}, Event: "e"}
	c1 := &sc.Transition{Label: "c1", From: []string{"a"}, To: []string{"b"}}
	c2 := &sc.Transition{Label: "c2", From: []string{"b"}, To: []string{"a", "y"}}
	T1 := &sc.Transition{Label: "T1", From: []string{"b"}, To: []string{"d"}, Event: "f"}
	T2 := &sc.Transition{Label: "T2", From: []string{"y"}, To: []string{"s0"}, Event: "g"}

	tests := []struct {
		name        string
		transitions []*sc.Transition
	}{
		{"cycle first", []*sc.Transition{c2, c1, L, T1, T2}},
		{"external first", []*sc.Transition{L, c1, c2, T1, T2}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			chart := newChart(
				root(
					leaf("s0", true),
					leaf("b", false),
					leaf("d", false),
					andState("P",
						orState("R1", false, leaf("a", true)),
						orState("R2", false, leaf("x", true), leaf("y", false)),
					),
				),
				tt.transitions...,
			)
			violations, err := chart.CheckReconciledConstraints(ReconciledOptions{UMLInternalPriority: true})
			if err != nil {
				t.Fatalf("CheckReconciledConstraints() error = %v", err)
			}
			if !hasConstraint(violations, ReconciledConstraintC12) {
				t.Fatalf("CheckReconciledConstraints() missing %s in %+v", ReconciledConstraintC12, violations)
			}
		})
	}
}

func chartC1() *Statechart {
	return newChart(
		orState("__root__", true, leaf("A", true), leaf("B", false)),
		&sc.Transition{Label: "complete", From: []string{"A"}, To: []string{"B"}},
	)
}

func chartC2() *Statechart {
	return newChart(
		andState("__root__",
			orState("left", true, leaf("A", true), leaf("B", false)),
			orState("right", false, leaf("C", true), leaf("D", false)),
		),
		&sc.Transition{Label: "t1", From: []string{"A"}, To: []string{"B"}, Event: "e", Actions: []*sc.Action{{Label: "raise:i"}}},
		&sc.Transition{Label: "t2", From: []string{"C"}, To: []string{"D"}, Event: "i", Actions: []*sc.Action{{Label: "raise:e"}}},
	)
}

func chartC3() *Statechart {
	return newChart(
		andState("__root__",
			orState("left", true, leaf("A", true), leaf("B", false), leaf("C", false)),
			orState("right", false, leaf("D", true), leaf("E", false)),
		),
		&sc.Transition{Label: "external", From: []string{"A"}, To: []string{"B"}, Event: "e"},
		&sc.Transition{Label: "internal", From: []string{"A"}, To: []string{"C"}, Event: "i"},
		&sc.Transition{Label: "generate", From: []string{"D"}, To: []string{"E"}, Event: "f", Actions: []*sc.Action{{Label: "raise:i"}}},
	)
}

func chartC4() *Statechart {
	return newChart(
		orState("__root__", true, leaf("A", true), leaf("B", false), leaf("C", false)),
		&sc.Transition{Label: "trigger", From: []string{"A"}, To: []string{"B"}, Event: "e", Actions: []*sc.Action{{Label: "raise:i"}}},
		&sc.Transition{Label: "inconsistent", From: []string{"B"}, To: []string{"C"}, Event: "i"},
	)
}

func chartC5() *Statechart {
	return newChart(
		andState("__root__",
			orState("left", true, leaf("A", true), leaf("B", false), leaf("C", false)),
			orState("right", false, leaf("D", true), leaf("E", false)),
		),
		&sc.Transition{Label: "external", From: []string{"A"}, To: []string{"B"}, Event: "f"},
		&sc.Transition{Label: "internal", From: []string{"B"}, To: []string{"C"}, Event: "i"},
		&sc.Transition{Label: "trigger", From: []string{"D"}, To: []string{"E"}, Event: "e", Actions: []*sc.Action{{Label: "raise:i"}}},
	)
}

func chartC6() *Statechart {
	return newChart(
		andState("__root__",
			orState("left", true, leaf("A", true), leaf("B", false)),
			orState("middle", false, leaf("D", true), leaf("E", false)),
			orState("right", false, leaf("X", true), leaf("Y", false), leaf("Z", false)),
		),
		&sc.Transition{Label: "left_e", From: []string{"A"}, To: []string{"B"}, Event: "e", Actions: []*sc.Action{{Label: "raise:i"}}},
		&sc.Transition{Label: "middle_f", From: []string{"D"}, To: []string{"E"}, Event: "f", Actions: []*sc.Action{{Label: "raise:j"}}},
		&sc.Transition{Label: "right_i", From: []string{"X"}, To: []string{"Y"}, Event: "i"},
		&sc.Transition{Label: "right_j", From: []string{"X"}, To: []string{"Z"}, Event: "j"},
	)
}

// chartC6Self takes v twice under Statemate: a and c both raise p.
// Each time v raises i, first taking t and then u. The fixpoint step
// takes v once and never takes u, so the two semantics end in s and s2.
func chartC6Self() *Statechart {
	par := andState("par",
		orState("RA", false, leaf("a1", true), leaf("a2", false)),
		orState("RB", false, leaf("b1", true), leaf("b2", false)),
		orState("RV", false, leaf("w1", true)),
		orState("RC", false, leaf("c1", true), leaf("c2", false)),
		orState("RS", false, leaf("s0", true), leaf("s", false), leaf("s2", false)),
	)
	par.IsInitial = true
	return newChart(
		orState("__root__", true, par),
		&sc.Transition{Label: "a", From: []string{"a1"}, To: []string{"a2"}, Event: "e", Actions: []*sc.Action{{Label: "raise:p"}}},
		&sc.Transition{Label: "b", From: []string{"b1"}, To: []string{"b2"}, Event: "e", Actions: []*sc.Action{{Label: "raise:q"}}},
		&sc.Transition{Label: "v", From: []string{"w1"}, To: []string{"w1"}, Event: "p", Actions: []*sc.Action{{Label: "raise:i"}}},
		&sc.Transition{Label: "c", From: []string{"c1"}, To: []string{"c2"}, Event: "q", Actions: []*sc.Action{{Label: "raise:p"}}},
		&sc.Transition{Label: "t", From: []string{"s0"}, To: []string{"s"}, Event: "i"},
		&sc.Transition{Label: "u", From: []string{"s"}, To: []string{"s2"}, Event: "i"},
	)
}

func chartC7() *Statechart {
	return newChart(
		orState("__root__", true, leaf("A", true), leaf("B", false)),
		&sc.Transition{Label: "ab", From: []string{"A"}, To: []string{"B"}},
		&sc.Transition{Label: "ba", From: []string{"B"}, To: []string{"A"}},
	)
}

func chartC8() *Statechart {
	return newChart(
		andState("__root__",
			orState("left", true, leaf("A", true), leaf("B", false), leaf("C", false)),
			orState("right", false, leaf("D", true), leaf("E", false)),
		),
		&sc.Transition{Label: "complete", From: []string{"A"}, To: []string{"B"}},
		&sc.Transition{Label: "internal", From: []string{"B"}, To: []string{"C"}, Event: "i"},
		&sc.Transition{Label: "generate", From: []string{"D"}, To: []string{"E"}, Event: "e", Actions: []*sc.Action{{Label: "raise:i"}}},
	)
}

func chartC9() *Statechart {
	return newChart(
		orState("__root__", true, leaf("A", true), leaf("B", false), leaf("C", false)),
		&sc.Transition{Label: "external", From: []string{"A"}, To: []string{"B"}, Event: "e"},
		&sc.Transition{Label: "complete", From: []string{"A"}, To: []string{"C"}},
	)
}

func chartC10() *Statechart {
	return newChart(
		andState("__root__",
			orState("left", true, leaf("A", true), leaf("B", false), leaf("C", false)),
			orState("right", false, leaf("D", true), leaf("E", false)),
		),
		&sc.Transition{Label: "complete", From: []string{"A"}, To: []string{"B"}},
		&sc.Transition{Label: "internal", From: []string{"A"}, To: []string{"C"}, Event: "i"},
		&sc.Transition{Label: "generate", From: []string{"D"}, To: []string{"E"}, Event: "e", Actions: []*sc.Action{{Label: "raise:i"}}},
	)
}

func chartC11() *Statechart {
	return newChart(
		orState("__root__", true,
			orState("P", true, leaf("A", true), leaf("B", false)),
			leaf("C", false),
		),
		&sc.Transition{Label: "ab", From: []string{"A"}, To: []string{"B"}},
		&sc.Transition{Label: "pc", From: []string{"P"}, To: []string{"C"}},
	)
}

func chartC12() *Statechart {
	return newChart(
		orState("__root__", true, leaf("A", true), leaf("B", false)),
		&sc.Transition{Label: "ab", From: []string{"A"}, To: []string{"B"}, Event: "e"},
		&sc.Transition{Label: "ba", From: []string{"B"}, To: []string{"A"}, Event: "f"},
	)
}

func chartC12InternalExternal() *Statechart {
	return newChart(
		andState("__root__",
			orState("left", true, leaf("A", true), leaf("B", false), leaf("C", false)),
			orState("mid", false, leaf("X", true), leaf("Y", false)),
			orState("right", false, leaf("D", true), leaf("E", false)),
		),
		&sc.Transition{Label: "t_e", From: []string{"A"}, To: []string{"B"}, Event: "e"},
		&sc.Transition{Label: "t_i1", From: []string{"A"}, To: []string{"C"}, Event: "i"},
		&sc.Transition{Label: "t_i2", From: []string{"X"}, To: []string{"Y"}, Event: "i"},
		&sc.Transition{Label: "t_i3", From: []string{"B"}, To: []string{"A"}, Event: "i"},
		&sc.Transition{Label: "gen", From: []string{"D"}, To: []string{"E"}, Event: "f", Actions: []*sc.Action{{Label: "raise:i"}}},
	)
}

func chartC12Internal() *Statechart {
	return newChart(
		andState("__root__",
			orState("left", true, leaf("A", true), leaf("B", false), leaf("C", false)),
			orState("mid", false, leaf("X", true), leaf("Y", false), leaf("Z", false)),
			orState("right", false, leaf("D", true), leaf("E", false)),
		),
		&sc.Transition{Label: "li", From: []string{"A"}, To: []string{"B"}, Event: "i"},
		&sc.Transition{Label: "lj", From: []string{"A"}, To: []string{"C"}, Event: "j"},
		&sc.Transition{Label: "mi", From: []string{"X"}, To: []string{"Y"}, Event: "i"},
		&sc.Transition{Label: "mj", From: []string{"X"}, To: []string{"Z"}, Event: "j"},
		&sc.Transition{Label: "gen", From: []string{"D"}, To: []string{"E"}, Event: "e", Actions: []*sc.Action{{Label: "raise:i"}, {Label: "raise:j"}}},
	)
}

func chartC13() *Statechart {
	return newChart(
		orState("__root__", true,
			orState("P", true, leaf("A", true), leaf("B", false)),
			leaf("C", false),
		),
		&sc.Transition{Label: "ab", From: []string{"A"}, To: []string{"B"}, Event: "e"},
		&sc.Transition{Label: "pc", From: []string{"P"}, To: []string{"C"}, Event: "e"},
	)
}

// chartC13Completion has two conflicting completion transitions with
// the same source but different scopes: in has scope A, out has scope
// the root.
func chartC13Completion() *Statechart {
	return newChart(
		orState("__root__", true,
			orState("A", true, leaf("a1", true), leaf("a2", false)),
			leaf("B", false),
		),
		&sc.Transition{Label: "in", From: []string{"a1"}, To: []string{"a2"}},
		&sc.Transition{Label: "out", From: []string{"a1"}, To: []string{"B"}},
	)
}

func chartC14() *Statechart {
	return newChart(
		orState("__root__", true, leaf("A", true), leaf("B", false)),
		&sc.Transition{
			Label:   "generate-many",
			From:    []string{"A"},
			To:      []string{"B"},
			Event:   "e",
			Actions: []*sc.Action{{Label: "raise:i"}, {Label: "raise:j"}},
		},
	)
}

func chartC15() *Statechart {
	return newChart(
		andState("__root__",
			orState("left", true, leaf("A", true), leaf("B", false)),
			orState("right", false, leaf("D", true), leaf("E", false)),
		),
		&sc.Transition{Label: "left_e", From: []string{"A"}, To: []string{"B"}, Event: "e", Actions: []*sc.Action{{Label: "raise:i"}}},
		&sc.Transition{Label: "right_e", From: []string{"D"}, To: []string{"E"}, Event: "e", Actions: []*sc.Action{{Label: "raise:j"}}},
	)
}

func chartC15Completion() *Statechart {
	return newChart(
		andState("__root__",
			orState("left", true, leaf("A", true), leaf("B", false)),
			orState("right", false, leaf("D", true), leaf("E", false)),
		),
		&sc.Transition{Label: "ca", From: []string{"A"}, To: []string{"B"}, Actions: []*sc.Action{{Label: "raise:i"}}},
		&sc.Transition{Label: "cb", From: []string{"D"}, To: []string{"E"}, Actions: []*sc.Action{{Label: "raise:j"}}},
	)
}

func chartC16() *Statechart {
	return newChart(
		andState("__root__",
			orState("left", true, leaf("A", true), leaf("B", false)),
			orState("middle", false, leaf("D", true), leaf("E", false)),
			orState("right", false, leaf("F", true), leaf("G", false)),
		),
		&sc.Transition{Label: "complete", From: []string{"A"}, To: []string{"B"}},
		&sc.Transition{Label: "internal", From: []string{"D"}, To: []string{"E"}, Event: "i"},
		&sc.Transition{Label: "generate", From: []string{"F"}, To: []string{"G"}, Event: "e", Actions: []*sc.Action{{Label: "raise:i"}}},
	)
}

func newChart(root *sc.State, transitions ...*sc.Transition) *Statechart {
	return NewStatechart(&sc.Statechart{
		RootState:   root,
		Transitions: transitions,
	})
}

func leaf(label string, initial bool) *sc.State {
	return &sc.State{
		Label:     label,
		Type:      sc.StateTypeBasic,
		IsInitial: initial,
	}
}

func orState(label string, initial bool, children ...*sc.State) *sc.State {
	return &sc.State{
		Label:     label,
		Type:      sc.StateTypeNormal,
		IsInitial: initial,
		Children:  children,
	}
}

func andState(label string, children ...*sc.State) *sc.State {
	return &sc.State{
		Label:    label,
		Type:     sc.StateTypeParallel,
		Children: children,
	}
}
