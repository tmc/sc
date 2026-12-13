package semantics

import (
	"slices"
	"strings"
	"testing"

	"github.com/tmc/sc"
)

// The chart in Lean/SC/Theorem7.lean. The transitions gi and gj make
// i and j internal events even though this run supplies them as input.
func priorityJoin() *Statechart {
	raise := func(label, from, event, to, generated string) *sc.Transition {
		t := tr(label, from, event, to)
		t.Actions = []*sc.Action{{Label: "raise:" + generated}}
		return t
	}
	return newChart(
		orState("__root__", false,
			initial(andState("P",
				orState("A", false, leaf("a1", true), leaf("a2", false), leaf("a3", false)),
				orState("B", false,
					orState("B0", true, leaf("b1", true), leaf("b2", false)),
					leaf("b3", false)))),
			leaf("x1", false)),
		raise("ti", "a1", "i", "a2", "k"),
		raise("tj", "b1", "j", "b2", "l"),
		tr("tk", "b1", "k", "b3"),
		tr("tl", "a1", "l", "a3"),
		raise("gi", "b3", "e", "b3", "i"),
		raise("gj", "a3", "f", "a3", "j"),
		&sc.Transition{Label: "join", From: []string{"a2", "b2"}, Event: "g", To: []string{"x1"}},
	)
}

// Replay the two inputs of the Lean witness. Only the Lean invariant
// rules out x1 for every fixpoint run.
func TestReactionsTheorem7(t *testing.T) {
	c := priorityJoin()
	vs, err := c.CheckReconciledConstraints(ReconciledOptions{})
	if err != nil {
		t.Fatal(err)
	}
	for _, v := range vs {
		switch v.Constraint {
		case ReconciledConstraintC1, ReconciledConstraintC2, ReconciledConstraintC3,
			ReconciledConstraintC4, ReconciledConstraintC5, ReconciledConstraintC6:
			t.Errorf("unexpected violation: %v", v)
		}
	}

	checkJoin(t, c, []string{"i", "j"}, SemanticsFixpoint, false, "{ti,tk}", "{tj,tl}")
	checkJoin(t, c, []string{"i", "j"}, SemanticsStatemate, true, "{ti,tj} {}")
}

// The chart in Lean/SC/CompletionJoin.lean. Entering a1 enables the
// completion tc, which raises i in the following step.
func completionJoin() *Statechart {
	tc := tr("tc", "a1", "", "a2")
	tc.Actions = []*sc.Action{{Label: "raise:i"}}
	return newChart(
		orState("__root__", false,
			initial(andState("P",
				orState("A", false, leaf("a0", true), leaf("a1", false), leaf("a2", false)),
				orState("B", false, leaf("b0", true), leaf("b1", false), leaf("b2", false)),
				orState("C", false, leaf("c0", true), leaf("c1", false), leaf("c2", false)))),
			leaf("x1", false)),
		tr("te", "a0", "e", "a1"), tc,
		tr("tf", "b0", "f", "b1"), tr("be", "b1", "e", "b2"),
		tr("ti", "c0", "i", "c1"), tr("cf", "c1", "f", "c2"),
		&sc.Transition{Label: "join", From: []string{"a2", "b1", "c1"}, Event: "g", To: []string{"x1"}},
	)
}

func TestReactionsCompletionJoin(t *testing.T) {
	c := completionJoin()
	vs, err := c.CheckReconciledConstraints(ReconciledOptions{UMLInternalPriority: true})
	if err != nil {
		t.Fatal(err)
	}
	// Theorems 3 and 4 require C2 through C12. Theorem 8 also
	// requires C16, which rules out this example.
	var ids []ReconciledConstraintID
	for _, v := range vs {
		ids = append(ids, v.Constraint)
	}
	slices.Sort(ids)
	if want := []ReconciledConstraintID{ReconciledConstraintC1, ReconciledConstraintC16}; !slices.Equal(ids, want) {
		t.Errorf("violations = %v, want %v", ids, want)
	}
	checkJoin(t, c, []string{"e", "f"}, SemanticsStatemate, true, "{te,tf} {tc} {ti}")
	checkJoin(t, c, []string{"e", "f"}, SemanticsSingleEventStatemate, false,
		"{te} {tc} {ti} {cf,tf}", "{tf} {be,te} {tc} {ti}")
}

// Check all traces of the first reaction, then try the join on g.
func checkJoin(t *testing.T, c *Statechart, input []string, variant SemanticsVariant, reaches bool, want ...string) {
	t.Helper()
	t.Run(variant.String(), func(t *testing.T) {
		rs, err := c.Reactions(variant, nil, input...)
		if err != nil {
			t.Fatal(err)
		}
		var traces []string
		for _, r := range rs {
			if r.Diverged {
				t.Fatalf("reaction to %v diverged", input)
			}
			var steps []string
			for _, s := range r.Steps {
				steps = append(steps, "{"+transitionSetKey(s.Transitions)+"}")
			}
			traces = append(traces, strings.Join(steps, " "))
			after, err := c.Reactions(variant, r.Final, "g")
			if err != nil {
				t.Fatal(err)
			}
			if len(after) != 1 || after[0].Diverged {
				t.Fatalf("want one terminating reaction to g, got %v", after)
			}
			got := labels(after[0].Final.Configuration)
			if slices.Contains(got, "x1") != reaches {
				t.Errorf("after %v and g reached %v, want x1 active = %t", steps, got, reaches)
			}
		}
		slices.Sort(traces)
		if !slices.Equal(traces, want) {
			t.Errorf("traces = %q, want %q", traces, want)
		}
	})
}
