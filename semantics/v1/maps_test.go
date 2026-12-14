package semantics

import (
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/tmc/sc"
	"google.golang.org/protobuf/testing/protocmp"
	"google.golang.org/protobuf/types/known/structpb"
)

// A notes store keyed by id: actions create, update, and delete entries
// of a map in the context.
func TestMapUpdates(t *testing.T) {
	// put(m, k, v) is m with k set to v, whether or not m has k.
	put := def("put", []string{"m", "k", "v"},
		"(m.transformList(k2, v2, [k2, v2]).filter(e, e[0] != k) + [[k, v]]).transformMapEntry(i, e, {e[0]: e[1]})")
	tests := []struct {
		name    string
		action  string
		params  map[string]any
		want    map[string]any
		wantErr bool
	}{
		{
			name:   "create",
			action: "{'notes': put(context.notes, event.data.id, event.data.text)}",
			params: map[string]any{"id": "c", "text": "new"},
			want:   map[string]any{"a": "one", "b": "two", "c": "new"},
		},
		{
			name:   "update with put",
			action: "{'notes': put(context.notes, event.data.id, event.data.text)}",
			params: map[string]any{"id": "a", "text": "uno"},
			want:   map[string]any{"a": "uno", "b": "two"},
		},
		{
			name:   "update with transformMap",
			action: "{'notes': context.notes.transformMap(k, v, k == event.data.id ? event.data.text : v)}",
			params: map[string]any{"id": "b", "text": "dos"},
			want:   map[string]any{"a": "one", "b": "dos"},
		},
		{
			name:   "delete",
			action: "{'notes': context.notes.transformMap(k, v, k != event.data.id, v)}",
			params: map[string]any{"id": "a"},
			want:   map[string]any{"b": "two"},
		},
		{
			name:   "delete missing",
			action: "{'notes': context.notes.transformMap(k, v, k != event.data.id, v)}",
			params: map[string]any{"id": "z"},
			want:   map[string]any{"a": "one", "b": "two"},
		},
		{
			name:   "two-variable all",
			action: "{'ok': context.notes.all(k, v, size(v) == 3)}",
			want:   nil,
		},
		{
			name:    "duplicate key",
			action:  "{'notes': [['a', 1], ['a', 2]].transformMapEntry(i, e, {e[0]: e[1]})}",
			wantErr: true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			set := tr("set", "Running", "set", "Running")
			set.Actions = []*sc.Action{celAction(tt.action)}
			notes := map[string]any{"a": "one", "b": "two"}
			chart := NewStatechart(&sc.Statechart{
				RootState:    root(leaf("Running", true)),
				Transitions:  []*sc.Transition{set},
				Declarations: []*sc.VariableDeclaration{{Name: "notes", Type: sc.VariableTypeMap}},
				Variables:    mustStruct(t, map[string]any{"notes": notes}),
				Definitions:  []*sc.Definition{put},
			})
			if err := chart.Validate(); err != nil {
				t.Fatal(err)
			}
			e := &sc.Event{Label: "set"}
			if tt.params != nil {
				e.Parameters = mustStruct(t, tt.params)
			}
			want := map[string]any{"notes": tt.want}
			if tt.want == nil {
				want = map[string]any{"notes": notes, "ok": true}
			}

			m, err := NewMachine(chart, "notes", nil)
			if err != nil {
				t.Fatal(err)
			}
			if err := m.Start(); err != nil {
				t.Fatal(err)
			}
			_, merr := m.StepEvent(e)
			config, err := chart.InitialConfiguration()
			if err != nil {
				t.Fatal(err)
			}
			res, serr := chart.ExecuteTransitionsWithEvent(config, chart.InitialContext(), e)
			if tt.wantErr {
				if merr == nil || serr == nil {
					t.Fatalf("StepEvent error %v, ExecuteTransitionsWithEvent error %v; want errors", merr, serr)
				}
				return
			}
			if merr != nil {
				t.Fatalf("StepEvent: %v", merr)
			}
			if serr != nil {
				t.Fatalf("ExecuteTransitionsWithEvent: %v", serr)
			}
			for _, got := range []*structpb.Struct{m.GetContext(), res.NewContext} {
				if diff := cmp.Diff(mustStruct(t, want), got, protocmp.Transform()); diff != "" {
					t.Errorf("context (-want +got):\n%s", diff)
				}
			}
		})
	}
}
