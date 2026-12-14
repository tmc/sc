package semantics

import (
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/tmc/sc"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/testing/protocmp"
	"google.golang.org/protobuf/types/known/structpb"
)

func celAction(source string) *sc.Action {
	return &sc.Action{Body: &sc.Expression{Type: sc.ExpressionTypeCEL, Source: source}}
}

func celGuard(t *sc.Transition, expr string) *sc.Transition {
	t.Guard = &sc.Guard{Condition: &sc.Expression{Type: sc.ExpressionTypeCEL, Source: expr}}
	return t
}

func TestAssign(t *testing.T) {
	tests := []struct {
		name    string
		context map[string]any
		actions []string
		want    map[string]any
		wantErr bool
	}{
		{
			name:    "swap sees the context before the action",
			context: map[string]any{"a": 1, "b": 2, "c": 3},
			actions: []string{"{'a': context.b, 'b': context.a}"},
			want:    map[string]any{"a": 2, "b": 1, "c": 3},
		},
		{
			name:    "cutover",
			context: map[string]any{"active": "blue", "target": "green", "previous": ""},
			actions: []string{"{'active': context.target, 'previous': context.active, 'target': ''}"},
			want:    map[string]any{"active": "green", "target": "", "previous": "blue"},
		},
		{
			name:    "later actions see earlier ones",
			context: map[string]any{"n": 1},
			actions: []string{"{'n': context.n + 1.0}", "{'m': context.n * 10.0}"},
			want:    map[string]any{"n": 2, "m": 20},
		},
		{
			name:    "event",
			actions: []string{"{'last': event.name}"},
			want:    map[string]any{"last": "go"},
		},
		{
			name:    "not a map",
			actions: []string{"1"},
			wantErr: true,
		},
		{
			name:    "key not a string",
			actions: []string{"{1: 2}"},
			wantErr: true,
		},
		{
			name:    "missing variable",
			actions: []string{"{'a': context.missing}"},
			wantErr: true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx, err := structpb.NewStruct(tt.context)
			if err != nil {
				t.Fatal(err)
			}
			before := ctx.AsMap()
			tr := tr("t", "A", "go", "B")
			for _, a := range tt.actions {
				tr.Actions = append(tr.Actions, celAction(a))
			}
			chart := NewStatechart(&sc.Statechart{
				RootState:   root(leaf("A", true), leaf("B", false)),
				Transitions: []*sc.Transition{tr},
			})
			config, err := chart.InitialConfiguration()
			if err != nil {
				t.Fatal(err)
			}

			// The stateless and machine interpreters agree.
			res, err := chart.ExecuteTransitions(config, ctx, "go")
			if tt.wantErr {
				if err == nil {
					t.Errorf("ExecuteTransitions succeeded, want error")
				}
			} else if err != nil {
				t.Fatalf("ExecuteTransitions: %v", err)
			}

			m, err := NewMachine(chart, "assign", proto.Clone(ctx).(*structpb.Struct))
			if err != nil {
				t.Fatal(err)
			}
			if err := m.Start(); err != nil {
				t.Fatal(err)
			}
			_, merr := m.Step("go")
			if tt.wantErr {
				if merr == nil {
					t.Errorf("Step succeeded, want error")
				}
				return
			}
			if merr != nil {
				t.Fatalf("Step: %v", merr)
			}

			want, err := structpb.NewStruct(tt.want)
			if err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff(want, res.NewContext, protocmp.Transform()); diff != "" {
				t.Errorf("ExecuteTransitions context (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(want, m.GetContext(), protocmp.Transform()); diff != "" {
				t.Errorf("machine context (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(before, ctx.AsMap()); diff != "" {
				t.Errorf("ExecuteTransitions changed its input context (-before +after):\n%s", diff)
			}
		})
	}
}

// An assignment sets variables that later guards read.
func TestAssignThenGuard(t *testing.T) {
	arm := tr("arm", "A", "arm", "A")
	arm.Actions = []*sc.Action{celAction("{'armed': true}")}
	chart := NewStatechart(&sc.Statechart{
		RootState: root(leaf("A", true), leaf("B", false)),
		Transitions: []*sc.Transition{
			arm,
			celGuard(tr("fire", "A", "fire", "B"), "context.armed"),
		},
		Variables: &structpb.Struct{Fields: map[string]*structpb.Value{"armed": structpb.NewBoolValue(false)}},
	})
	m, err := NewMachine(chart, "arm", chart.GetVariables())
	if err != nil {
		t.Fatal(err)
	}
	if err := m.Start(); err != nil {
		t.Fatal(err)
	}
	for _, step := range []struct {
		event string
		want  bool
	}{
		{"fire", false},
		{"arm", true},
		{"fire", true},
	} {
		got, err := m.Step(step.event)
		if err != nil {
			t.Fatal(err)
		}
		if got != step.want {
			t.Errorf("Step(%q) = %v, want %v", step.event, got, step.want)
		}
	}
	if got := activeLabels(m.GetCurrentConfiguration()); !cmp.Equal(got, []string{"B"}) {
		t.Errorf("active = %v, want [B]", got)
	}
}

// An action body with no type is CEL.
func TestAssignUnspecifiedType(t *testing.T) {
	ab := tr("ab", "A", "go", "B")
	ab.Actions = []*sc.Action{{Body: &sc.Expression{Source: "{'n': 1}"}}}
	chart := NewStatechart(&sc.Statechart{
		RootState:   root(leaf("A", true), leaf("B", false)),
		Transitions: []*sc.Transition{ab},
	})
	config, err := chart.InitialConfiguration()
	if err != nil {
		t.Fatal(err)
	}
	res, err := chart.ExecuteTransitions(config, &structpb.Struct{}, "go")
	if err != nil {
		t.Fatal(err)
	}
	if got := res.NewContext.GetFields()["n"].GetNumberValue(); got != 1 {
		t.Errorf("n = %v, want 1", got)
	}
}

func TestAssignRejectsPartialUpdate(t *testing.T) {
	chart := NewStatechart(&sc.Statechart{
		Declarations: []*sc.VariableDeclaration{{Name: "n", Type: sc.VariableTypeInt}},
	})
	ctx := mustStruct(t, map[string]any{"x": "old", "n": 1})
	before := proto.Clone(ctx)
	if err := chart.ExecuteAction(celAction("{'x': 'new', 'n': 'bad'}"), ctx); err == nil {
		t.Fatal("assignment of a string to an int succeeded")
	}
	if diff := cmp.Diff(before, ctx, protocmp.Transform()); diff != "" {
		t.Errorf("failed assignment changed context (-before +after):\n%s", diff)
	}
}
