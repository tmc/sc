package semantics

import (
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/tmc/sc"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/testing/protocmp"
	"google.golang.org/protobuf/types/known/structpb"
)

// runAssign runs the transition A -go-> B with action body action, then
// the transition B -check-> C guarded by check, if any, in both
// interpreters. It returns the context and whether check held, and fails
// t if the interpreters disagree.
func runAssign(t *testing.T, def *sc.Statechart, action, check string) (ctx *structpb.Struct, held bool, err error) {
	t.Helper()
	goT := tr("go", "A", "go", "B")
	goT.Actions = []*sc.Action{celAction(action)}
	def.RootState = root(leaf("A", true), leaf("B", false), leaf("C", false))
	def.Transitions = []*sc.Transition{goT}
	if check != "" {
		def.Transitions = append(def.Transitions, celGuard(tr("check", "B", "check", "C"), check))
	}
	chart := NewStatechart(def)
	if err := chart.Validate(); err != nil {
		return nil, false, err
	}

	config, err := chart.InitialConfiguration()
	if err != nil {
		t.Fatal(err)
	}
	res, serr := chart.ExecuteTransitions(config, chart.InitialContext(), "go")
	if serr == nil && check != "" {
		res, serr = chart.ExecuteTransitions(res.NewConfig, res.NewContext, "check")
		if serr == nil {
			held = res.Executed
		}
	}

	m, err := NewMachine(chart, "typed", nil)
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Start(); err != nil {
		t.Fatal(err)
	}
	_, merr := m.Step("go")
	mheld := false
	if merr == nil && check != "" {
		mheld, merr = m.Step("check")
		if errs := m.GetErrors(); merr == nil && len(errs) > 0 {
			merr = errs[0]
		}
	}
	if (serr == nil) != (merr == nil) {
		t.Fatalf("ExecuteTransitions error %v, Step error %v", serr, merr)
	}
	if serr != nil {
		return nil, false, serr
	}
	if mheld != held {
		t.Errorf("check held: ExecuteTransitions %v, Step %v", held, mheld)
	}
	if diff := cmp.Diff(res.NewContext, m.GetContext(), protocmp.Transform()); diff != "" {
		t.Errorf("contexts differ (-ExecuteTransitions +Step):\n%s", diff)
	}
	return proto.Clone(res.NewContext).(*structpb.Struct), held, nil
}

// An integer written to an undeclared variable is stored as a number if
// it is in JSON's safe range, |n| ≤ 2^53-1, and is otherwise an error.
// (cel-go would store it as a decimal string, changing its type.)
func TestAssignExactIntegers(t *testing.T) {
	tests := []struct {
		name    string
		action  string
		want    map[string]any
		wantErr bool
	}{
		{name: "small", action: "{'n': 7}", want: map[string]any{"n": 7}},
		{name: "2^53-1", action: "{'n': 9007199254740991}", want: map[string]any{"n": 9007199254740991.0}},
		{name: "-(2^53-1)", action: "{'n': -9007199254740991}", want: map[string]any{"n": -9007199254740991.0}},
		{name: "2^53", action: "{'n': 9007199254740992}", wantErr: true},
		{name: "2^53+1", action: "{'n': 9007199254740993}", wantErr: true},
		{name: "nested", action: "{'p': [{'n': 9007199254740993}]}", wantErr: true},
		{name: "uint", action: "{'n': 9007199254740993u}", wantErr: true},
		{name: "double", action: "{'n': 9007199254740993.0}", want: map[string]any{"n": 9007199254740992.0}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, _, err := runAssign(t, &sc.Statechart{}, tt.action, "")
			if tt.wantErr {
				if err == nil {
					t.Fatalf("got %v, want error", got.AsMap())
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff(mustStruct(t, tt.want), got, protocmp.Transform()); diff != "" {
				t.Errorf("context (-want +got):\n%s", diff)
			}
		})
	}
}

func TestTypedVariables(t *testing.T) {
	decl := func(name string, ty sc.VariableType) *sc.VariableDeclaration {
		return &sc.VariableDeclaration{Name: name, Type: ty}
	}
	tests := []struct {
		name      string
		decls     []*sc.VariableDeclaration
		variables map[string]any
		action    string
		check     string // a CEL guard evaluated after the action
		starlark  string // a Starlark guard evaluated after the action
		want      map[string]any
		wantErr   bool
	}{
		{
			name:      "int arithmetic",
			decls:     []*sc.VariableDeclaration{decl("n", sc.VariableTypeInt)},
			variables: map[string]any{"n": 1},
			action:    "{'n': context.n + 1}",
			check:     "context.n == 2 && type(context.n) == int",
			starlark:  "context['n'] + 1 == 3",
			want:      map[string]any{"n": "2"},
		},
		{
			name:      "int beyond 2^53",
			decls:     []*sc.VariableDeclaration{decl("n", sc.VariableTypeInt)},
			variables: map[string]any{"n": "9007199254740993"},
			action:    "{'n': context.n + 1}",
			check:     "context.n == 9007199254740994",
			starlark:  "context['n'] == 9007199254740994",
			want:      map[string]any{"n": "9007199254740994"},
		},
		{
			name:      "int overflow",
			decls:     []*sc.VariableDeclaration{decl("n", sc.VariableTypeInt)},
			variables: map[string]any{"n": "9223372036854775807"},
			action:    "{'n': context.n + 1}",
			wantErr:   true,
		},
		{
			name:      "int assigned a double",
			decls:     []*sc.VariableDeclaration{decl("n", sc.VariableTypeInt)},
			variables: map[string]any{"n": 1},
			action:    "{'n': 2.0}",
			wantErr:   true,
		},
		{
			name:      "undeclared number is a double",
			variables: map[string]any{"n": 1},
			action:    "{'n': context.n + 1.0}",
			check:     "type(context.n) == double",
			want:      map[string]any{"n": 2},
		},
		{
			name:      "undeclared number plus int",
			variables: map[string]any{"n": 1},
			action:    "{'n': context.n + 1}",
			wantErr:   true,
		},
		{
			name:      "double",
			decls:     []*sc.VariableDeclaration{decl("x", sc.VariableTypeDouble)},
			variables: map[string]any{"x": 0.5},
			action:    "{'x': context.x * 3.0}",
			check:     "context.x == 1.5",
			want:      map[string]any{"x": 1.5},
		},
		{
			name:      "double assigned an int",
			decls:     []*sc.VariableDeclaration{decl("x", sc.VariableTypeDouble)},
			variables: map[string]any{"x": 0.5},
			action:    "{'x': 1}",
			wantErr:   true,
		},
		{
			name:    "string assigned an int",
			decls:   []*sc.VariableDeclaration{decl("s", sc.VariableTypeString)},
			action:  "{'s': 1}",
			wantErr: true,
		},
		{
			name:   "bool",
			decls:  []*sc.VariableDeclaration{decl("b", sc.VariableTypeBool)},
			action: "{'b': true}",
			check:  "context.b",
			want:   map[string]any{"b": true},
		},
		{
			name:   "list of ints is a list of doubles",
			decls:  []*sc.VariableDeclaration{decl("p", sc.VariableTypeList)},
			action: "{'p': [1, 2]}",
			check:  "context.p[1] == 2.0",
			want:   map[string]any{"p": []any{1, 2}},
		},
		{
			name:    "map assigned a list",
			decls:   []*sc.VariableDeclaration{decl("m", sc.VariableTypeMap)},
			action:  "{'m': [1]}",
			wantErr: true,
		},
		{
			name:      "initial value of the wrong type",
			decls:     []*sc.VariableDeclaration{decl("n", sc.VariableTypeInt)},
			variables: map[string]any{"n": 1.5},
			action:    "{}",
			wantErr:   true,
		},
		{
			name:    "declared twice",
			decls:   []*sc.VariableDeclaration{decl("n", sc.VariableTypeInt), decl("n", sc.VariableTypeString)},
			action:  "{}",
			wantErr: true,
		},
		{
			name:    "no type",
			decls:   []*sc.VariableDeclaration{decl("n", sc.VariableTypeUnspecified)},
			action:  "{}",
			wantErr: true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			def := &sc.Statechart{Declarations: tt.decls}
			if tt.variables != nil {
				def.Variables = mustStruct(t, tt.variables)
			}
			got, held, err := runAssign(t, def, tt.action, tt.check)
			if tt.wantErr {
				if err == nil {
					t.Fatalf("got %v, want error", got.AsMap())
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff(mustStruct(t, tt.want), got, protocmp.Transform()); diff != "" {
				t.Errorf("context (-want +got):\n%s", diff)
			}
			if tt.check != "" && !held {
				t.Errorf("%s does not hold", tt.check)
			}
			if tt.starlark != "" {
				chart := NewStatechart(def)
				ok, err := chart.EvaluateGuard(&sc.Guard{Condition: &sc.Expression{Type: sc.ExpressionTypeStarlark, Source: tt.starlark}}, got)
				if err != nil || !ok {
					t.Errorf("Starlark %s = %v, %v; want true", tt.starlark, ok, err)
				}
			}
		})
	}
}
