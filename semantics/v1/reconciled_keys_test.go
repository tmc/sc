package semantics

import (
	"testing"

	"github.com/tmc/sc"
)

func TestReconciledKeyBoundaries(t *testing.T) {
	step := func(labels ...string) *sc.Step {
		s := new(sc.Step)
		for _, label := range labels {
			s.Transitions = append(s.Transitions, &sc.Transition{Label: label})
		}
		return s
	}
	key := func(steps ...*sc.Step) string {
		return reactionKey(&ReconciledReaction{Steps: steps})
	}
	config := func(labels ...string) *sc.Configuration {
		return &sc.Configuration{States: stateRefs(labels)}
	}
	for _, tt := range []struct{ name, a, b string }{
		{"simultaneous", key(step("x,y")), key(step("x", "y"))},
		{"successive", key(step("x/y")), key(step("x"), step("y"))},
		{"empty step", key(), key(step())},
		{"unnamed", key(step()), key(step(""))},
		{"active", configKey(config("a,b")), configKey(config("a", "b"))},
		{"field", umlKey(config("a|b"), []string{"c"}), umlKey(config("a"), []string{"b|c"})},
		{"input", statemateKey(nil, []string{"a,b"}), statemateKey(nil, []string{"a", "b"})},
		{"queue", umlKey(nil, []string{"a,b"}), umlKey(nil, []string{"a", "b"})},
	} {
		if tt.a == tt.b {
			t.Errorf("%s: distinct observations have key %q", tt.name, tt.a)
		}
	}
	if key(step("y", "x,")) != key(step("x,", "y")) {
		t.Error("permuting simultaneous transitions changed the key")
	}
	// Both orders of a and a,a used to give a,a,a.
	if got := len(dedupeQueues([][]string{{"a", "a,a"}, {"a,a", "a"}})); got != 2 {
		t.Errorf("got %d queues, want 2", got)
	}
}
