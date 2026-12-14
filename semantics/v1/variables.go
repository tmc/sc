package semantics

import (
	"fmt"
	"math"
	"reflect"
	"strconv"

	"github.com/google/cel-go/common/types"
	"github.com/google/cel-go/common/types/ref"
	"github.com/google/cel-go/common/types/traits"
	"github.com/tmc/sc"
	"google.golang.org/protobuf/types/known/structpb"
)

// maxSafeInt is the largest integer n such that every integer of
// magnitude at most n is exactly a double: 2⁵³−1, JSON's
// Number.MAX_SAFE_INTEGER.
const maxSafeInt = 1<<53 - 1

// varTypes maps declared context variables to their types.
type varTypes map[string]sc.VariableType

// varTypes returns the declared types of s's variables, or nil if it
// declares none.
func (s *Statechart) varTypes() varTypes {
	decls := s.GetDeclarations()
	if len(decls) == 0 {
		return nil
	}
	vt := make(varTypes, len(decls))
	for _, d := range decls {
		vt[d.GetName()] = d.GetType()
	}
	return vt
}

// checkDeclarations reports a declaration without a name or a type, a
// variable declared twice, and an initial value that does not have its
// variable's declared type.
func (s *Statechart) checkDeclarations() error {
	seen := make(map[string]bool)
	for _, d := range s.GetDeclarations() {
		name := d.GetName()
		if name == "" {
			return fmt.Errorf("variable declaration has no name")
		}
		if seen[name] {
			return fmt.Errorf("variable %s declared twice", name)
		}
		seen[name] = true
		if typeName(d.GetType()) == "dyn" {
			return fmt.Errorf("variable %s has invalid type %v", name, d.GetType())
		}
		if v, ok := s.GetVariables().GetFields()[name]; ok {
			if _, err := decodeVar(name, d.GetType(), v); err != nil {
				return fmt.Errorf("initial value: %w", err)
			}
		}
	}
	return nil
}

// decode returns ctx as expressions see it: ctx.AsMap, with each
// declared variable converted to its type, so that an INT variable is
// an int64.
func (vt varTypes) decode(ctx *structpb.Struct) (map[string]any, error) {
	m := ctx.AsMap()
	for name, ty := range vt {
		v, ok := ctx.GetFields()[name]
		if !ok {
			continue
		}
		x, err := decodeVar(name, ty, v)
		if err != nil {
			return nil, err
		}
		m[name] = x
	}
	return m, nil
}

// decodeVar returns the value of variable name, of type ty, stored as v.
func decodeVar(name string, ty sc.VariableType, v *structpb.Value) (any, error) {
	switch ty {
	case sc.VariableTypeInt:
		switch k := v.GetKind().(type) {
		case *structpb.Value_StringValue:
			n, err := strconv.ParseInt(k.StringValue, 10, 64)
			if err != nil {
				return nil, fmt.Errorf("variable %s is int, got %q", name, k.StringValue)
			}
			return n, nil
		case *structpb.Value_NumberValue:
			f := k.NumberValue
			if f != math.Trunc(f) || math.Abs(f) > maxSafeInt {
				return nil, fmt.Errorf("variable %s is int, got %v", name, f)
			}
			return int64(f), nil
		}
	case sc.VariableTypeDouble:
		if _, ok := v.GetKind().(*structpb.Value_NumberValue); ok {
			return v.GetNumberValue(), nil
		}
	case sc.VariableTypeString:
		if _, ok := v.GetKind().(*structpb.Value_StringValue); ok {
			return v.GetStringValue(), nil
		}
	case sc.VariableTypeBool:
		if _, ok := v.GetKind().(*structpb.Value_BoolValue); ok {
			return v.GetBoolValue(), nil
		}
	case sc.VariableTypeList:
		if _, ok := v.GetKind().(*structpb.Value_ListValue); ok {
			return v.AsInterface(), nil
		}
	case sc.VariableTypeMap:
		if _, ok := v.GetKind().(*structpb.Value_StructValue); ok {
			return v.AsInterface(), nil
		}
	default:
		return v.AsInterface(), nil
	}
	return nil, fmt.Errorf("variable %s is %s, got %s", name, typeName(ty), kindName(v))
}

// encode returns the value stored for v assigned to variable name.
func (vt varTypes) encode(name string, v ref.Val) (*structpb.Value, error) {
	ty := vt[name]
	ok := true
	switch ty {
	case sc.VariableTypeInt:
		if n, isInt := v.(types.Int); isInt {
			return structpb.NewStringValue(strconv.FormatInt(int64(n), 10)), nil
		}
		ok = false
	case sc.VariableTypeDouble:
		_, ok = v.(types.Double)
	case sc.VariableTypeString:
		_, ok = v.(types.String)
	case sc.VariableTypeBool:
		_, ok = v.(types.Bool)
	case sc.VariableTypeList:
		_, ok = v.(traits.Lister)
	case sc.VariableTypeMap:
		_, ok = v.(traits.Mapper)
	}
	if !ok {
		return nil, fmt.Errorf("variable %s is %s, got %v", name, typeName(ty), v.Type())
	}
	x, err := toValue(v)
	if err != nil {
		return nil, fmt.Errorf("variable %s: %w", name, err)
	}
	return x, nil
}

var valueType = reflect.TypeOf(&structpb.Value{})

// toValue converts v to a protobuf value. Numbers become doubles, and
// an integer must be exactly a double: |n| ≤ 2⁵³−1.
func toValue(v ref.Val) (*structpb.Value, error) {
	switch v := v.(type) {
	case types.Int:
		if v > maxSafeInt || v < -maxSafeInt {
			return nil, fmt.Errorf("integer %d is not exactly a double; declare the variable int", int64(v))
		}
		return structpb.NewNumberValue(float64(v)), nil
	case types.Uint:
		if v > maxSafeInt {
			return nil, fmt.Errorf("integer %d is not exactly a double", uint64(v))
		}
		return structpb.NewNumberValue(float64(v)), nil
	case traits.Mapper:
		fields := make(map[string]*structpb.Value)
		for it := v.Iterator(); it.HasNext() == types.True; {
			k := it.Next()
			ks, ok := k.(types.String)
			if !ok {
				return nil, fmt.Errorf("map key %v is not a string", k)
			}
			x, err := toValue(v.Get(k))
			if err != nil {
				return nil, err
			}
			fields[string(ks)] = x
		}
		return structpb.NewStructValue(&structpb.Struct{Fields: fields}), nil
	case traits.Lister:
		var values []*structpb.Value
		for it := v.Iterator(); it.HasNext() == types.True; {
			x, err := toValue(it.Next())
			if err != nil {
				return nil, err
			}
			values = append(values, x)
		}
		return structpb.NewListValue(&structpb.ListValue{Values: values}), nil
	}
	x, err := v.ConvertToNative(valueType)
	if err != nil {
		return nil, err
	}
	return x.(*structpb.Value), nil
}

func typeName(ty sc.VariableType) string {
	switch ty {
	case sc.VariableTypeInt:
		return "int"
	case sc.VariableTypeDouble:
		return "double"
	case sc.VariableTypeString:
		return "string"
	case sc.VariableTypeBool:
		return "bool"
	case sc.VariableTypeList:
		return "list"
	case sc.VariableTypeMap:
		return "map"
	}
	return "dyn"
}

func kindName(v *structpb.Value) string {
	switch v.GetKind().(type) {
	case *structpb.Value_NullValue:
		return "null"
	case *structpb.Value_NumberValue:
		return "number"
	case *structpb.Value_StringValue:
		return "string"
	case *structpb.Value_BoolValue:
		return "bool"
	case *structpb.Value_StructValue:
		return "map"
	case *structpb.Value_ListValue:
		return "list"
	}
	return "nothing"
}
