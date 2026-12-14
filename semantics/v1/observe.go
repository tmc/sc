package semantics

import (
	"fmt"
	"maps"
	"slices"

	"github.com/google/cel-go/cel"
	"github.com/google/cel-go/common"
	"github.com/google/cel-go/common/ast"
	"github.com/google/cel-go/common/operators"
	"github.com/google/cel-go/common/types"
	"github.com/google/cel-go/common/types/ref"
	"github.com/google/cel-go/common/types/traits"
	"github.com/tmc/sc"
	"google.golang.org/protobuf/types/known/structpb"
)

// statesVar is the variable that holds the active state labels for
// in_state. Source text cannot spell it.
const statesVar = "@states"

// inStateMacro expands in_state(s) to s in @states.
var inStateMacro = cel.GlobalMacro("in_state", 1, func(eh cel.MacroExprFactory, _ ast.Expr, args []ast.Expr) (ast.Expr, *common.Error) {
	return eh.NewCall(operators.In, args[0], eh.NewIdent(statesVar)), nil
})

// Observe evaluates a named observation over config and context.
// An observation can test membership in config with in_state(label).
// It returns a Go value, preserving integers in lists and maps.
func (s *Statechart) Observe(name string, config *sc.Configuration, context *structpb.Struct) (any, error) {
	if s == nil || s.GetRootState() == nil || config == nil {
		return nil, fmt.Errorf("observation %s requires a chart and configuration", name)
	}
	var expr *sc.Expression
	for _, o := range s.GetObservations() {
		if o.GetName() == name {
			expr = o.GetExpression()
			break
		}
	}
	if expr == nil {
		return nil, fmt.Errorf("no observation %s", name)
	}
	if sc.TypeOf(expr) != sc.ExpressionTypeCEL {
		return nil, fmt.Errorf("observation %s is not CEL", name)
	}
	ec, err := s.evaluationContext(context, nil)
	if err != nil {
		return nil, err
	}
	prg, _, err := globalGuardEvaluator.celProgram(expr.GetSource(), ec.defs, true)
	if err != nil {
		return nil, fmt.Errorf("observation %s: %w", name, err)
	}
	vars, err := guardVariables(ec)
	if err != nil {
		return nil, fmt.Errorf("observation %s: %w", name, err)
	}
	vars[statesVar] = slices.Collect(maps.Keys(s.activeSet(config)))
	out, _, err := prg.Eval(vars)
	if err != nil {
		return nil, fmt.Errorf("observation %s: %w", name, err)
	}
	v, err := goValue(out)
	if err != nil {
		return nil, fmt.Errorf("observation %s: %w", name, err)
	}
	return v, nil
}

// Observe evaluates a named observation on the machine's current state.
// See [Statechart.Observe].
func (m *MachineWrapper) Observe(name string) (any, error) {
	if m == nil || m.Machine == nil {
		return nil, fmt.Errorf("machine is nil")
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.statechart.Observe(name, m.Configuration, m.Context)
}

// checkObservations reports observations without a name, with a name
// used twice, or whose expression is not CEL.
func (s *Statechart) checkObservations() error {
	seen := make(map[string]bool)
	for _, o := range s.GetObservations() {
		switch name := o.GetName(); {
		case name == "":
			return fmt.Errorf("observation has no name")
		case seen[name]:
			return fmt.Errorf("observation %s defined twice", name)
		case sc.TypeOf(o.GetExpression()) != sc.ExpressionTypeCEL:
			return fmt.Errorf("observation %s is not CEL", name)
		default:
			seen[name] = true
		}
	}
	return nil
}

// goValue converts a CEL value to Go, keeping integers as integers.
func goValue(v ref.Val) (any, error) {
	switch v := v.(type) {
	case types.Int:
		return int64(v), nil
	case types.Uint:
		return uint64(v), nil
	case types.Double:
		return float64(v), nil
	case types.String:
		return string(v), nil
	case types.Bool:
		return bool(v), nil
	case types.Bytes:
		return []byte(v), nil
	case types.Null:
		return nil, nil
	case traits.Mapper:
		m := make(map[string]any)
		for it := v.Iterator(); it.HasNext() == types.True; {
			k := it.Next()
			ks, ok := k.(types.String)
			if !ok {
				return nil, fmt.Errorf("map key %v is not a string", k)
			}
			x, err := goValue(v.Get(k))
			if err != nil {
				return nil, err
			}
			m[string(ks)] = x
		}
		return m, nil
	case traits.Lister:
		l := []any{}
		for it := v.Iterator(); it.HasNext() == types.True; {
			x, err := goValue(it.Next())
			if err != nil {
				return nil, err
			}
			l = append(l, x)
		}
		return l, nil
	}
	x, err := v.ConvertToNative(valueType)
	if err != nil {
		return nil, err
	}
	return x.(*structpb.Value).AsInterface(), nil
}
