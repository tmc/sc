package validation

import (
	"testing"

	"github.com/tmc/sc"
)

func TestTransitionAlternatives(t *testing.T) {
	for _, tt := range []struct {
		name          string
		first, second *sc.Guard
		p, q          int32
		wantError     bool
	}{
		{"guard and priority", &sc.Guard{Expression: "false"}, &sc.Guard{Expression: "true"}, 100, 1, false},
		{"guard only", &sc.Guard{Expression: "false"}, &sc.Guard{Expression: "true"}, 0, 0, false},
		{"fallback", &sc.Guard{Expression: "ready"}, nil, 0, 0, false},
		{"priority only", nil, nil, 1, 100, false},
		{"unconditional tie", nil, nil, 1, 1, true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			chart := &sc.Statechart{Transitions: []*sc.Transition{
				{From: []string{"a"}, To: []string{"b"}, Event: "go", Guard: tt.first, Priority: tt.p},
				{From: []string{"a"}, To: []string{"c"}, Event: "go", Guard: tt.second, Priority: tt.q},
			}}
			if err := validateDeterministicTransitionSelection(chart); (err != nil) != tt.wantError {
				t.Fatalf("validation error = %v, want error %v", err, tt.wantError)
			}
		})
	}
}
