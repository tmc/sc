package semantics

import (
	"slices"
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

	for _, tt := range []struct {
		variant SemanticsVariant
		first   []string
		reaches bool
	}{
		{SemanticsFixpoint, []string{"ti,tk", "tj,tl"}, false},
		{SemanticsStatemate, []string{"ti,tj"}, true},
	} {
		t.Run(tt.variant.String(), func(t *testing.T) {
			rs, err := c.Reactions(tt.variant, nil, "i", "j")
			if err != nil {
				t.Fatal(err)
			}
			var first []string
			for _, r := range rs {
				if r.Diverged {
					t.Fatal("first reaction diverged")
				}
				if len(r.Steps) == 0 {
					t.Fatal("empty reaction to i and j")
				}
				first = append(first, transitionSetKey(r.Steps[0].Transitions))
				after, err := c.Reactions(tt.variant, r.Final, "g")
				if err != nil {
					t.Fatal(err)
				}
				if len(after) != 1 || after[0].Diverged {
					t.Fatalf("want one terminating reaction to g, got %v", after)
				}
				got := labels(after[0].Final.Configuration)
				if slices.Contains(got, "x1") != tt.reaches {
					t.Errorf("after %v and g reached %v, want x1 active = %t", labels(r.Final.Configuration), got, tt.reaches)
				}
			}
			slices.Sort(first)
			if !slices.Equal(first, tt.first) {
				t.Errorf("first steps = %q, want %q", first, tt.first)
			}
		})
	}
}
