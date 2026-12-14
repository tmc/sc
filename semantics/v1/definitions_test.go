package semantics

import (
	"testing"

	"github.com/google/go-cmp/cmp"
	"github.com/tmc/sc"
	"google.golang.org/protobuf/testing/protocmp"
)

func def(name string, params []string, body string) *sc.Definition {
	return &sc.Definition{Name: name, Params: params, Body: &sc.Expression{Source: body}}
}

func TestDefinitions(t *testing.T) {
	sq := def("sq", []string{"x"}, "x * x")
	tests := []struct {
		name    string
		defs    []*sc.Definition
		vars    map[string]any
		expr    string // assigned to r
		check   string // a guard evaluated afterwards
		want    any
		wantErr bool
	}{
		{name: "call", defs: []*sc.Definition{sq}, expr: "sq(3.0)", want: 9},
		{name: "argument is an expression, not text", defs: []*sc.Definition{sq}, expr: "sq(1.0 + 2.0)", want: 9},
		{name: "guard", defs: []*sc.Definition{sq}, expr: "1.0", check: "sq(context.r + 1.0) == 4.0", want: 1},
		{name: "no parameters", defs: []*sc.Definition{def("zero", nil, "'0'")}, expr: "zero() + zero()", want: "00"},
		{name: "context", defs: []*sc.Definition{def("cur", nil, "context.cur")}, vars: map[string]any{"cur": "9"}, expr: "cur() + '!'", want: "9!"},
		{
			name: "definitions call definitions",
			defs: []*sc.Definition{def("quad", []string{"x"}, "sq(sq(x))"), sq},
			expr: "quad(2.0)",
			want: 16,
		},
		{
			name: "bound variables do not capture arguments",
			defs: []*sc.Definition{def("addAll", []string{"l", "y"}, "l.map(x, x + y)")},
			expr: "[10.0].map(x, addAll([1.0, 2.0], x))",
			want: []any{[]any{11, 12}},
		},
		{
			name: "bind does not capture arguments",
			defs: []*sc.Definition{def("plus", []string{"a", "b"}, "cel.bind(t, a, t + b)")},
			expr: "cel.bind(t, 1.0, plus(2.0, t))",
			want: 3,
		},
		{
			name: "parameter shadowed by a bound variable",
			defs: []*sc.Definition{def("f", []string{"x"}, "[1.0].map(x, x + 10.0)[0] + x")},
			expr: "f(100.0)",
			want: 111,
		},
		{name: "wrong number of arguments", defs: []*sc.Definition{sq}, expr: "sq(1.0, 2.0)", wantErr: true},
		{name: "recursive", defs: []*sc.Definition{def("f", []string{"x"}, "f(x)")}, expr: "1", wantErr: true},
		{
			name:    "mutually recursive",
			defs:    []*sc.Definition{def("f", []string{"x"}, "g(x)"), def("g", []string{"x"}, "f(x)")},
			expr:    "1",
			wantErr: true,
		},
		{name: "invalid name", defs: []*sc.Definition{def("x.y", nil, "0")}, expr: "1", wantErr: true},
		{name: "invalid parameter", defs: []*sc.Definition{def("f", []string{"true"}, "0")}, expr: "1", wantErr: true},
		{name: "defined twice", defs: []*sc.Definition{sq, sq}, expr: "1", wantErr: true},
		{name: "builtin name", defs: []*sc.Definition{def("size", []string{"x"}, "0")}, expr: "1", wantErr: true},
		{name: "macro name", defs: []*sc.Definition{def("has", []string{"x"}, "0")}, expr: "1", wantErr: true},
		{name: "in_state", defs: []*sc.Definition{def("in_state", []string{"x"}, "0")}, expr: "1", wantErr: true},
		{name: "in_state in a guard's definition", defs: []*sc.Definition{def("f", nil, "in_state('A')")}, expr: "f()", wantErr: true},
		{name: "parameter named context", defs: []*sc.Definition{def("f", []string{"context"}, "0")}, expr: "1", wantErr: true},
		{name: "repeated parameter", defs: []*sc.Definition{def("f", []string{"x", "x"}, "x")}, expr: "1", wantErr: true},
		{name: "body does not parse", defs: []*sc.Definition{def("f", nil, "(")}, expr: "1", wantErr: true},
		{
			name:    "body not CEL",
			defs:    []*sc.Definition{{Name: "f", Body: &sc.Expression{Type: sc.ExpressionTypeStarlark, Source: "1"}}},
			expr:    "1",
			wantErr: true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			chart := &sc.Statechart{Definitions: tt.defs}
			want := map[string]any{"r": tt.want}
			if tt.vars != nil {
				chart.Variables = mustStruct(t, tt.vars)
				for k, v := range tt.vars {
					want[k] = v
				}
			}
			got, held, err := runAssign(t, chart, "{'r': "+tt.expr+"}", tt.check)
			if tt.wantErr {
				if err == nil {
					t.Fatalf("got %v, want error", got.AsMap())
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if diff := cmp.Diff(mustStruct(t, want), got, protocmp.Transform()); diff != "" {
				t.Errorf("context (-want +got):\n%s", diff)
			}
			if tt.check != "" && !held {
				t.Errorf("%s does not hold", tt.check)
			}
		})
	}
}

// Two charts that define the same name differently do not share
// compiled expressions.
func TestDefinitionsPerChart(t *testing.T) {
	for _, tt := range []struct {
		body string
		want float64
	}{
		{"x + 1.0", 2},
		{"x * 10.0", 10},
		{"x + 1.0", 2},
	} {
		chart := &sc.Statechart{Definitions: []*sc.Definition{def("f", []string{"x"}, tt.body)}}
		got, _, err := runAssign(t, chart, "{'r': f(1.0)}", "")
		if err != nil {
			t.Fatal(err)
		}
		if r := got.GetFields()["r"].GetNumberValue(); r != tt.want {
			t.Errorf("f = %s: f(1.0) = %v, want %v", tt.body, r, tt.want)
		}
	}
}
