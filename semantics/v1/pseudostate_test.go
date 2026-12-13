package semantics

import (
	"slices"
	"testing"

	"github.com/tmc/sc"
)

func refs(labels ...string) *sc.Configuration {
	c := &sc.Configuration{}
	for _, l := range labels {
		c.States = append(c.States, &sc.StateRef{Label: l})
	}
	return c
}

func TestHistoryIsNeverDefaultChild(t *testing.T) {
	// On{Hist (marked initial), AM (initial), FM}
	chart := newChart(root(
		leaf("Off", true),
		orState("On", false, initial(history("Hist", false)), leaf("AM", true), leaf("FM", false)),
	))
	c, err := DefaultCompletion(chart, refs(RootState.String(), "On"))
	if err != nil {
		t.Fatal(err)
	}
	if got := activeLabels(c); !slices.Equal(got, []string{"AM", "On"}) {
		t.Errorf("DefaultCompletion({On}) = %v, want [AM On]", got)
	}
	if d, err := chart.Default("On"); err != nil || d != "AM" {
		t.Errorf("Default(On) = %v, %v; want AM, nil", d, err)
	}
	if err := chart.Validate(); err == nil {
		t.Errorf("Validate accepted an initial history state")
	}
}

func TestParallelCompletionSkipsHistory(t *testing.T) {
	chart := newChart(root(
		initial(andState("Par",
			orState("R1", false, leaf("a", true)),
			orState("R2", false, leaf("b", true)),
			history("ParH", false),
		)),
	))
	c, err := chart.InitialConfiguration()
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"Par", "R1", "R2", "a", "b"}
	if got := activeLabels(c); !slices.Equal(got, want) {
		t.Errorf("InitialConfiguration = %v, want %v", got, want)
	}
	if err := ValidateConfiguration(chart, c); err != nil {
		t.Errorf("ValidateConfiguration(%v) = %v", want, err)
	}
}

func TestValidateConfigurationRejectsMalformed(t *testing.T) {
	chart := newChart(root(
		leaf("Off", true),
		orState("On", false, history("Hs", false), leaf("AM", true), leaf("FM", false)),
	))
	r := RootState.String()
	tests := []struct {
		name   string
		config *sc.Configuration
	}{
		{"empty", refs()},
		{"history pseudostate", refs(r, "On", "Hs")},
		{"missing root", refs("Off")},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if err := ValidateConfiguration(chart, tt.config); err == nil {
				t.Errorf("ValidateConfiguration accepted %v", tt.name)
			}
		})
	}
	if err := ValidateConfiguration(chart, refs(r, "On", "FM")); err != nil {
		t.Errorf("ValidateConfiguration({On,FM}) = %v", err)
	}
}

func TestOrthogonalExcludesAncestors(t *testing.T) {
	chart := newChart(root(
		initial(andState("Par",
			orState("R1", false, leaf("a", true)),
			orState("R2", false, leaf("b", true)),
		)),
	))
	tests := []struct {
		x, y StateLabel
		want bool
	}{
		{"Par", "R1", false},
		{"R1", "Par", false},
		{"Par", "a", false},
		{"R1", "R2", true},
		{"a", "b", true},
		{"a", "a", false},
	}
	for _, tt := range tests {
		got, err := chart.Orthogonal(tt.x, tt.y)
		if err != nil || got != tt.want {
			t.Errorf("Orthogonal(%s, %s) = %v, %v; want %v", tt.x, tt.y, got, err, tt.want)
		}
	}
}

func TestValidateRejectsMalformedTransitions(t *testing.T) {
	states := func() *sc.State { return root(leaf("A", true), leaf("B", false)) }
	tests := []struct {
		name string
		t    *sc.Transition
		ok   bool
	}{
		{"no source", tr("t", "", "E", "B"), false},
		{"root target", tr("t", "A", "E", RootState.String()), false},
		{"root source", tr("t", RootState.String(), "E", "B"), false},
		{"targetless", tr("t", "A", "E", ""), true},
		{"ordinary", tr("t", "A", "E", "B"), true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := newChart(states(), tt.t).Validate()
			if (err == nil) != tt.ok {
				t.Errorf("Validate = %v, want ok=%v", err, tt.ok)
			}
		})
	}
}

func TestNewStatechartLeavesInputAlone(t *testing.T) {
	// N33: NewStatechart must not rename the caller's root or mark its
	// states initial.
	in := &sc.Statechart{RootState: &sc.State{
		Label:    "top",
		Children: []*sc.State{{Label: "A"}},
	}}
	s := NewStatechart(in)
	if in.RootState.Label != "top" || in.RootState.Children[0].IsInitial {
		t.Errorf("NewStatechart changed its input: root %q, A.IsInitial %v", in.RootState.Label, in.RootState.Children[0].IsInitial)
	}
	if s.RootState.Label != RootState.String() || !s.RootState.Children[0].IsInitial {
		t.Errorf("NewStatechart did not normalize its copy")
	}
}
