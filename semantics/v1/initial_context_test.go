package semantics

import (
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/tmc/sc"
	"google.golang.org/protobuf/testing/protocmp"
	"google.golang.org/protobuf/types/known/structpb"
)

func TestInitialContext(t *testing.T) {
	tests := []struct {
		name      string
		variables map[string]any // nil: none declared
		initial   map[string]any // nil: NewMachine gets nil
		want      map[string]any // the context after Start
		wantStep  map[string]any // the context after inc
	}{
		{
			name:      "variables",
			variables: map[string]any{"n": 1, "s": "x"},
			want:      map[string]any{"n": 1, "s": "x"},
			wantStep:  map[string]any{"n": 2, "s": "x"},
		},
		{
			name:     "no variables",
			want:     map[string]any{},
			wantStep: map[string]any{"n": 1},
		},
		{
			name:      "context replaces variables",
			variables: map[string]any{"n": 1, "s": "x"},
			initial:   map[string]any{"n": 5},
			want:      map[string]any{"n": 5},
			wantStep:  map[string]any{"n": 6},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			inc := tr("inc", "A", "inc", "A")
			inc.Actions = []*sc.Action{celAction("{'n': has(context.n) ? context.n + 1.0 : 1.0}")}
			def := &sc.Statechart{
				RootState:   root(leaf("A", true)),
				Transitions: []*sc.Transition{inc},
			}
			if tt.variables != nil {
				v, err := structpb.NewStruct(tt.variables)
				if err != nil {
					t.Fatal(err)
				}
				def.Variables = v
			}
			chart := NewStatechart(def)
			vars := chart.GetVariables().AsMap()
			var initial *structpb.Struct
			if tt.initial != nil {
				var err error
				if initial, err = structpb.NewStruct(tt.initial); err != nil {
					t.Fatal(err)
				}
			}
			want := mustStruct(t, tt.want)
			if tt.initial == nil {
				if diff := cmp.Diff(want, chart.InitialContext(), protocmp.Transform()); diff != "" {
					t.Errorf("InitialContext (-want +got):\n%s", diff)
				}
			}

			m, err := NewMachine(chart, "init", initial)
			if err != nil {
				t.Fatal(err)
			}
			if err := m.Start(); err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff(want, m.GetContext(), protocmp.Transform()); diff != "" {
				t.Errorf("after Start (-want +got):\n%s", diff)
			}
			if _, err := m.Step("inc"); err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff(mustStruct(t, tt.wantStep), m.GetContext(), protocmp.Transform()); diff != "" {
				t.Errorf("after inc (-want +got):\n%s", diff)
			}
			if diff := cmp.Diff(vars, chart.GetVariables().AsMap()); diff != "" {
				t.Errorf("stepping changed the chart's variables (-before +after):\n%s", diff)
			}
			if err := m.Reset(); err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff(want, m.GetContext(), protocmp.Transform()); diff != "" {
				t.Errorf("after Reset (-want +got):\n%s", diff)
			}
		})
	}
}

func mustStruct(t *testing.T, m map[string]any) *structpb.Struct {
	t.Helper()
	s, err := structpb.NewStruct(m)
	if err != nil {
		t.Fatal(err)
	}
	return s
}
