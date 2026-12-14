package semantics

import (
	"github.com/tmc/sc"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/types/known/structpb"
)

// Statechart wraps a statechart and provides a simple interface for evaluating semantics.
type Statechart struct {
	*sc.Statechart

	defs *definitionCache
}

// NewStatechart returns a statechart for a copy of the definition,
// normalized: the root is labeled __root__, state types are inferred, and
// a root with a single child and no initial child makes it initial. The
// definition itself is not changed. Treat the resulting chart as immutable.
func NewStatechart(statechart *sc.Statechart) *Statechart {
	if statechart == nil {
		statechart = &sc.Statechart{}
	}
	s := &Statechart{Statechart: proto.Clone(statechart).(*sc.Statechart)}
	if len(s.Definitions) != 0 {
		s.defs = new(definitionCache)
	}
	// Ensures that the RootState is present if otherwise not.
	if s.RootState == nil {
		s.RootState = &sc.State{}
	}
	// Ensures the label of the root state is expected:
	s.RootState.Label = RootState.String()
	_ = normalizeStateTypes(s.Statechart)
	if s.RootState.Type == sc.StateTypeNormal && len(s.RootState.Children) == 1 && !hasInitialChild(s.RootState) {
		s.RootState.Children[0].IsInitial = true
	}
	return s
}

// InitialContext returns a copy of the initial variables, or an empty
// context if the chart declares none.
func (s *Statechart) InitialContext() *structpb.Struct {
	if v := s.GetVariables(); v != nil {
		return proto.Clone(v).(*structpb.Struct)
	}
	return &structpb.Struct{Fields: make(map[string]*structpb.Value)}
}

func hasInitialChild(state *sc.State) bool {
	for _, child := range state.Children {
		if child.IsInitial {
			return true
		}
	}
	return false
}
