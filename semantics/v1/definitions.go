package semantics

import (
	"fmt"
	"slices"
	"strconv"
	"sync"
	"sync/atomic"

	"github.com/google/cel-go/cel"
	"github.com/google/cel-go/common"
	"github.com/google/cel-go/common/ast"
	"github.com/tmc/sc"
)

// definitions are a statechart's compiled Definitions: a CEL macro for
// each, which expands a call into the definition's body.
type definitions struct {
	macros []cel.Macro
}

// definitionCache holds a statechart's compiled definitions.
type definitionCache struct {
	once     sync.Once
	compiled *definitions
	err      error
}

// definitions returns s's compiled definitions, or nil if it has none.
// A statechart made by NewStatechart compiles them once.
func (s *Statechart) definitions() (*definitions, error) {
	if len(s.GetDefinitions()) == 0 {
		return nil, nil
	}
	if s.defs == nil {
		return compileDefinitions(s.GetDefinitions())
	}
	s.defs.once.Do(func() {
		s.defs.compiled, s.defs.err = compileDefinitions(s.GetDefinitions())
	})
	return s.defs.compiled, s.defs.err
}

// compileDefinitions checks defs and returns their macros. Each body is
// parsed with the macros of the definitions it calls, which are compiled
// first, so a macro's template has no calls left to expand.
func compileDefinitions(defs []*sc.Definition) (*definitions, error) {
	base, err := observationEnv()
	if err != nil {
		return nil, err
	}
	// Use the CEL parser so literals, keywords and qualified names cannot
	// stand for a parameter or the name of a global macro.
	identifier := func(name string) bool {
		a, issues := base.Parse(name)
		if issues.Err() != nil {
			return false
		}
		e := a.NativeRep().Expr()
		return e.Kind() == ast.IdentKind && e.AsIdent() == name
	}
	reserved := map[string]bool{"context": true, "event": true}
	for name := range base.Functions() {
		reserved[name] = true
	}
	for _, m := range base.Macros() {
		reserved[m.Function()] = true
	}
	byName := make(map[string]*sc.Definition)
	calls := make(map[string][]string) // definitions each body calls
	for _, d := range defs {
		name := d.GetName()
		switch {
		case name == "":
			return nil, fmt.Errorf("definition has no name")
		case !identifier(name):
			return nil, fmt.Errorf("invalid definition name %q", name)
		case byName[name] != nil:
			return nil, fmt.Errorf("definition %s: defined twice", name)
		case reserved[name]:
			return nil, fmt.Errorf("definition %s: name is reserved", name)
		}
		for i, p := range d.GetParams() {
			if !identifier(p) || p == "context" || p == "event" || slices.Contains(d.GetParams()[:i], p) {
				return nil, fmt.Errorf("definition %s: invalid parameter %q", name, p)
			}
		}
		if sc.TypeOf(d.GetBody()) != sc.ExpressionTypeCEL {
			return nil, fmt.Errorf("definition %s: body is not CEL", name)
		}
		byName[name] = d
	}
	for _, d := range defs {
		a, iss := base.Parse(d.GetBody().GetSource())
		if iss.Err() != nil {
			return nil, fmt.Errorf("definition %s: %w", d.GetName(), iss.Err())
		}
		ast.PostOrderVisit(a.NativeRep().Expr(), ast.NewExprVisitor(func(e ast.Expr) {
			if e.Kind() == ast.CallKind && !e.AsCall().IsMemberFunction() && byName[e.AsCall().FunctionName()] != nil {
				calls[d.GetName()] = append(calls[d.GetName()], e.AsCall().FunctionName())
			}
		}))
	}

	// Compile in dependency order, rejecting cycles.
	out := &definitions{}
	state := make(map[string]int) // 1: compiling, 2: compiled
	var compile func(name string, path []string) error
	compile = func(name string, path []string) error {
		switch state[name] {
		case 1:
			return fmt.Errorf("definition %s is recursive: %v", name, append(path, name))
		case 2:
			return nil
		}
		state[name] = 1
		for _, c := range calls[name] {
			if err := compile(c, append(path, name)); err != nil {
				return err
			}
		}
		env, err := base.Extend(cel.Macros(out.macros...))
		if err != nil {
			return err
		}
		d := byName[name]
		a, iss := env.Parse(d.GetBody().GetSource())
		if iss.Err() != nil {
			return fmt.Errorf("definition %s: %w", name, iss.Err())
		}
		out.macros = append(out.macros, definitionMacro(name, d.GetParams(), a.NativeRep().Expr()))
		state[name] = 2
		return nil
	}
	for _, d := range defs {
		if err := compile(d.GetName(), nil); err != nil {
			return nil, err
		}
	}

	return out, nil
}

// definitionMacro returns the macro that expands name(args...) into
// body with params replaced by args.
func definitionMacro(name string, params []string, body ast.Expr) cel.Macro {
	return cel.GlobalMacro(name, len(params), func(eh cel.MacroExprFactory, _ ast.Expr, args []ast.Expr) (ast.Expr, *common.Error) {
		bind := make(map[string]ast.Expr, len(params))
		for i, p := range params {
			bind[p] = args[i]
		}
		return substitute(eh, body, bind, nil)
	})
}

// fresh numbers the variables that expansions bind.
var fresh atomic.Int64

// substitute returns a copy of e, made with eh, in which a free
// identifier named in bind is replaced by a copy of its expression.
// Variables that e binds are renamed to fresh names, which source text
// cannot spell, so that they cannot capture a variable of an argument;
// rename maps the bound names in scope to their new names.
func substitute(eh cel.MacroExprFactory, e ast.Expr, bind map[string]ast.Expr, rename map[string]string) (ast.Expr, *common.Error) {
	sub := func(x ast.Expr) (ast.Expr, *common.Error) { return substitute(eh, x, bind, rename) }
	subs := func(xs []ast.Expr) ([]ast.Expr, *common.Error) {
		out := make([]ast.Expr, len(xs))
		for i, x := range xs {
			y, err := sub(x)
			if err != nil {
				return nil, err
			}
			out[i] = y
		}
		return out, nil
	}
	switch e.Kind() {
	case ast.IdentKind:
		name := e.AsIdent()
		if r, ok := rename[name]; ok {
			return eh.NewIdent(r), nil
		}
		if x, ok := bind[name]; ok {
			return eh.Copy(x), nil
		}
		return eh.NewIdent(name), nil
	case ast.LiteralKind:
		return eh.NewLiteral(e.AsLiteral()), nil
	case ast.SelectKind:
		s := e.AsSelect()
		x, err := sub(s.Operand())
		if err != nil {
			return nil, err
		}
		if s.IsTestOnly() {
			return eh.NewPresenceTest(x, s.FieldName()), nil
		}
		return eh.NewSelect(x, s.FieldName()), nil
	case ast.CallKind:
		c := e.AsCall()
		args, err := subs(c.Args())
		if err != nil {
			return nil, err
		}
		if c.IsMemberFunction() {
			target, err := sub(c.Target())
			if err != nil {
				return nil, err
			}
			return eh.NewMemberCall(c.FunctionName(), target, args...), nil
		}
		return eh.NewCall(c.FunctionName(), args...), nil
	case ast.ListKind:
		l := e.AsList()
		if len(l.OptionalIndices()) > 0 {
			return nil, eh.NewError(e.ID(), "optional list elements are not supported in definitions")
		}
		elems, err := subs(l.Elements())
		if err != nil {
			return nil, err
		}
		return eh.NewList(elems...), nil
	case ast.MapKind:
		var entries []ast.EntryExpr
		for _, en := range e.AsMap().Entries() {
			m := en.AsMapEntry()
			k, err := sub(m.Key())
			if err != nil {
				return nil, err
			}
			v, err := sub(m.Value())
			if err != nil {
				return nil, err
			}
			entries = append(entries, eh.NewMapEntry(k, v, m.IsOptional()))
		}
		return eh.NewMap(entries...), nil
	case ast.StructKind:
		s := e.AsStruct()
		var fields []ast.EntryExpr
		for _, en := range s.Fields() {
			f := en.AsStructField()
			v, err := sub(f.Value())
			if err != nil {
				return nil, err
			}
			fields = append(fields, eh.NewStructField(f.Name(), v, f.IsOptional()))
		}
		return eh.NewStruct(s.TypeName(), fields...), nil
	case ast.ComprehensionKind:
		c := e.AsComprehension()
		// The range and initial value are outside the scope of the
		// variables the comprehension binds.
		iterRange, err := sub(c.IterRange())
		if err != nil {
			return nil, err
		}
		accuInit, err := sub(c.AccuInit())
		if err != nil {
			return nil, err
		}
		// The result sees the accumulator; the loop also sees the
		// iteration variables.
		inner := make(map[string]string, len(rename)+3)
		for k, v := range rename {
			inner[k] = v
		}
		accu := freshName(c.AccuVar())
		inner[c.AccuVar()] = accu
		result, err := substitute(eh, c.Result(), bind, inner)
		if err != nil {
			return nil, err
		}
		iter := freshName(c.IterVar())
		inner[c.IterVar()] = iter
		var iter2 string
		if c.HasIterVar2() {
			iter2 = freshName(c.IterVar2())
			inner[c.IterVar2()] = iter2
		}
		cond, err := substitute(eh, c.LoopCondition(), bind, inner)
		if err != nil {
			return nil, err
		}
		step, err := substitute(eh, c.LoopStep(), bind, inner)
		if err != nil {
			return nil, err
		}
		if c.HasIterVar2() {
			return eh.NewComprehensionTwoVar(iterRange, iter, iter2, accu, accuInit, cond, step, result), nil
		}
		return eh.NewComprehension(iterRange, iter, accu, accuInit, cond, step, result), nil
	}
	return nil, eh.NewError(e.ID(), fmt.Sprintf("unsupported expression in definition: %v", e.Kind()))
}

// freshName returns a new variable name derived from name.
func freshName(name string) string {
	return "@def" + strconv.FormatInt(fresh.Add(1), 10) + "_" + name
}
