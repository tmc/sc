package semantics

import (
	"strings"
	"testing"

	"github.com/tmc/sc"
	"google.golang.org/protobuf/types/known/structpb"
)

func withCondition(t *sc.Transition, typ sc.ExpressionType, source string) *sc.Transition {
	t.Guard = &sc.Guard{Condition: &sc.Expression{Type: typ, Source: source}}
	return t
}

func TestConditionGuardsEvaluated(t *testing.T) {
	chart := func(g *sc.Transition) *Statechart {
		return newChart(root(leaf("A", true), leaf("B", false), leaf("C", false)),
			g, tr("c", "A", "E", "C"))
	}
	runStepTests(t, []stepTest{{
		name:   "cel false",
		chart:  chart(withCondition(tr("b", "A", "E", "B"), sc.ExpressionTypeCEL, "1 > 2")),
		events: []string{"E"},
		want:   []string{"C"},
	}, {
		name:   "cel true",
		chart:  chart(withCondition(tr("b", "A", "E", "B"), sc.ExpressionTypeCEL, "2 > 1")),
		events: []string{"E"},
		want:   []string{"B"},
	}, {
		name:   "cel event",
		chart:  chart(withCondition(tr("b", "A", "E", "B"), sc.ExpressionTypeCEL, `event.name == "E"`)),
		events: []string{"E"},
		want:   []string{"B"},
	}, {
		name:   "starlark false",
		chart:  chart(withCondition(tr("b", "A", "E", "B"), sc.ExpressionTypeStarlark, "1 > 2")),
		events: []string{"E"},
		want:   []string{"C"},
	}, {
		// A raw condition cannot be evaluated, so it fails its transition.
		name:   "raw",
		chart:  chart(withCondition(tr("b", "A", "E", "B"), sc.ExpressionTypeRaw, "true")),
		events: []string{"E"},
		want:   []string{"C"},
	}, {
		// An unspecified type with a source is CEL.
		name:   "unspecified false",
		chart:  chart(withCondition(tr("b", "A", "E", "B"), sc.ExpressionTypeUnspecified, "1 > 2")),
		events: []string{"E"},
		want:   []string{"C"},
	}, {
		name:   "unspecified true",
		chart:  chart(withCondition(tr("b", "A", "E", "B"), sc.ExpressionTypeUnspecified, "2 > 1")),
		events: []string{"E"},
		want:   []string{"B"},
	}})
}

func TestGuardCacheKeyedByLanguage(t *testing.T) {
	ge := NewGuardEvaluator()
	ctx := func() *EvaluationContext {
		vars, _ := structpb.NewStruct(map[string]any{"x": 1})
		return &EvaluationContext{Variables: vars}
	}
	// "context.x === 1" is JavaScript; as Go it does not parse.
	r, err := ge.EvaluateGuard(&sc.Guard{Expression: "context.x === 1", Language: "js"}, ctx())
	if err != nil || !r.Value {
		t.Fatalf("js guard = %v, %v; want true, nil", r, err)
	}
	if _, err := ge.EvaluateGuard(&sc.Guard{Expression: "context.x === 1", Language: "go"}, ctx()); err == nil {
		t.Fatalf("go guard after js guard: got nil error, want parse error")
	}
}

func TestUnknownGuardLanguage(t *testing.T) {
	tests := []struct {
		name  string
		guard *sc.Guard
	}{
		{"python", &sc.Guard{Expression: "true", Language: "python"}},
		{"xstate", &sc.Guard{Expression: "isValid", Language: "xstate"}},
		{"raw condition", &sc.Guard{Condition: &sc.Expression{Type: sc.ExpressionTypeRaw, Source: "true"}}},
		{"empty condition", &sc.Guard{Condition: &sc.Expression{}}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r, err := NewGuardEvaluator().EvaluateGuard(tt.guard, &EvaluationContext{})
			if err == nil {
				t.Fatalf("EvaluateGuard = %v, nil; want error", r.Value)
			}
		})
	}
}

func TestGuardErrorFailsOnlyItsTransition(t *testing.T) {
	chart := newChart(root(leaf("A", true), leaf("B", false), leaf("C", false)),
		withGuard(tr("b", "A", "E", "B"), "context.missing > 1"),
		tr("c", "A", "E", "C"),
	)
	m := startMachine(t, chart, nil)
	if _, err := m.Step("E"); err != nil {
		t.Fatalf("Step: %v", err)
	}
	if got := activeLabels(m.Configuration); strings.Join(got, ",") != "C" {
		t.Errorf("active = %v, want [C]", got)
	}
	errs := m.GetErrors()
	if len(errs) != 1 || !strings.Contains(errs[0].Error(), "transition b") {
		t.Errorf("errors = %v, want one error for transition b", errs)
	}
}

func TestGuardValueExpressions(t *testing.T) {
	vars, _ := structpb.NewStruct(map[string]any{"x": 1, "name": "bob"})
	tests := []struct {
		expr, lang string
		want       bool
	}{
		{"context.x > -1", "", true},
		{"x > -1", "", true},
		{"context.x + 1 > 1", "", true},
		{"context.x * 2 == 2", "", true},
		{"context.x - 3 < -1", "", true},
		{"(context.x) > 0", "", true},
		{"-context.x < 0", "", true},
		{"!(context.x > 0) == false", "", true},
		{`context.name + "!" == "bob!"`, "", true},
		{"context.name === 'bob'", "js", true},
		{`context.name === 'it\'s'`, "js", false},
		{`In("A")`, "", true},
		{`In("B")`, "", false},
	}
	for _, tt := range tests {
		ctx := &EvaluationContext{Variables: vars, ActiveStates: []string{"__root__", "A"}}
		r, err := NewGuardEvaluator().EvaluateGuard(&sc.Guard{Expression: tt.expr, Language: tt.lang}, ctx)
		if err != nil {
			t.Errorf("%s: %v", tt.expr, err)
			continue
		}
		if r.Value != tt.want {
			t.Errorf("%s = %v, want %v", tt.expr, r.Value, tt.want)
		}
	}
}

func TestInPredicate(t *testing.T) {
	chart := newChart(root(
		initial(andState("Par",
			orState("R1", false, leaf("a1", true), leaf("a2", false)),
			orState("R2", false, leaf("b1", true), leaf("b2", false)),
		)),
	),
		withGuard(tr("a", "a1", "E", "a2"), `In("b2")`),
		tr("b", "b1", "F", "b2"),
	)
	runStepTests(t, []stepTest{{
		name:   "blocked",
		chart:  chart,
		events: []string{"E"},
		want:   []string{"Par", "R1", "R2", "a1", "b1"},
	}, {
		name:   "enabled",
		chart:  chart,
		events: []string{"F", "E"},
		want:   []string{"Par", "R1", "R2", "a2", "b2"},
	}})
}

func TestGuardComparisonsTyped(t *testing.T) {
	vars, _ := structpb.NewStruct(map[string]any{
		"a": nil, "b": nil, "n": 5, "flag": true, "s10": "10", "s9": "9",
	})
	tests := []struct {
		expr    string
		want    bool
		wantErr bool
	}{
		{"a == b", true, false},
		{"a <= b", true, false},
		{"a >= b", true, false},
		{"a < b", false, false},
		{"a != n", true, false},
		{"a < n", false, true},
		{`n == "5"`, false, false},
		{`n != "5"`, true, false},
		{`flag == "true"`, false, false},
		{"flag == true", true, false},
		{"s10 > s9", false, false}, // strings compare as strings
		{"n > 4", true, false},
		{`n < "6"`, false, true},
		{"flag < true", false, true},
	}
	for _, tt := range tests {
		r, err := NewGuardEvaluator().EvaluateGuard(&sc.Guard{Expression: tt.expr}, &EvaluationContext{Variables: vars})
		if tt.wantErr {
			if err == nil {
				t.Errorf("%s = %v, want error", tt.expr, r.Value)
			}
			continue
		}
		if err != nil {
			t.Errorf("%s: %v", tt.expr, err)
			continue
		}
		if r.Value != tt.want {
			t.Errorf("%s = %v, want %v", tt.expr, r.Value, tt.want)
		}
	}
}

func TestCELProgramCached(t *testing.T) {
	ge := NewGuardEvaluator()
	g := &sc.Guard{Condition: &sc.Expression{Type: sc.ExpressionTypeCEL, Source: "context.x > 0"}}
	vars, _ := structpb.NewStruct(map[string]any{"x": 1})
	for i, want := range []bool{false, true} {
		r, err := ge.EvaluateGuard(g, &EvaluationContext{Variables: vars})
		if err != nil {
			t.Fatal(err)
		}
		if !r.Value || r.CacheHit != want {
			t.Errorf("evaluation %d = %v, CacheHit %v; want true, %v", i, r.Value, r.CacheHit, want)
		}
	}
}

func BenchmarkCELGuard(b *testing.B) {
	ge := NewGuardEvaluator()
	g := &sc.Guard{Condition: &sc.Expression{Type: sc.ExpressionTypeCEL, Source: "context.x > 0"}}
	vars, _ := structpb.NewStruct(map[string]any{"x": 1})
	ctx := &EvaluationContext{Variables: vars}
	for b.Loop() {
		if _, err := ge.EvaluateGuard(g, ctx); err != nil {
			b.Fatal(err)
		}
	}
}
