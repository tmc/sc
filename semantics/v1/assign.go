package semantics

import (
	"fmt"
	"maps"

	"github.com/google/cel-go/common/types"
	"github.com/google/cel-go/common/types/traits"
	"github.com/tmc/sc"
	"google.golang.org/protobuf/types/known/structpb"
)

// assign evaluates a CEL body as a single assignment. Convert all the
// values before changing the context. This lets an action swap two
// variables and keeps a type error from leaving half an update.
func (s *Statechart) assign(body *sc.Expression, ctx *structpb.Struct, event *sc.Event) error {
	if ctx == nil {
		return fmt.Errorf("assignment to nil context")
	}
	ec, err := s.evaluationContext(ctx, event)
	if err != nil {
		return err
	}
	prg, _, err := globalGuardEvaluator.celProgram(body.GetSource(), ec.defs, false)
	if err != nil {
		return err
	}
	vars, err := guardVariables(ec)
	if err != nil {
		return err
	}
	out, _, err := prg.Eval(vars)
	if err != nil {
		return fmt.Errorf("CEL eval error: %w", err)
	}
	m, ok := out.(traits.Mapper)
	if !ok {
		return fmt.Errorf("assignment must be a map with string keys, got %v", out.Type())
	}
	set := make(map[string]*structpb.Value)
	for it := m.Iterator(); it.HasNext() == types.True; {
		k := it.Next()
		name, ok := k.(types.String)
		if !ok {
			return fmt.Errorf("assignment must be a map with string keys, got key %v", k)
		}
		x, err := ec.types.encode(string(name), m.Get(k))
		if err != nil {
			return err
		}
		set[string(name)] = x
	}
	if ctx.Fields == nil {
		ctx.Fields = make(map[string]*structpb.Value)
	}
	maps.Copy(ctx.Fields, set)
	return nil
}
