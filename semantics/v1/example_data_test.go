package semantics_test

import (
	"fmt"
	"log"

	"github.com/tmc/sc"
	semantics "github.com/tmc/sc/semantics/v1"
	"google.golang.org/protobuf/types/known/structpb"
)

func door() *semantics.Statechart {
	return semantics.NewStatechart(&sc.Statechart{
		RootState: &sc.State{Type: sc.StateTypeOR, Children: []*sc.State{
			{Label: "Closed", Type: sc.StateTypeBasic, IsInitial: true},
			{Label: "Open", Type: sc.StateTypeBasic},
		}},
		Variables: key("blue"),
		Transitions: []*sc.Transition{{
			Label: "open", Event: "unlock", From: []string{"Closed"}, To: []string{"Open"},
			Guard: &sc.Guard{Condition: &sc.Expression{Source: "event.data.key == context.key"}},
		}},
		Observations: []*sc.Observation{{
			Name: "open", Expression: &sc.Expression{Source: "in_state('Open')"},
		}},
	})
}

func key(color string) *structpb.Struct {
	return &structpb.Struct{Fields: map[string]*structpb.Value{
		"key": structpb.NewStringValue(color),
	}}
}

func startDoor() *semantics.MachineWrapper {
	m, err := semantics.NewMachine(door(), "door", nil)
	if err != nil {
		log.Fatal(err)
	}
	if err := m.Start(); err != nil {
		log.Fatal(err)
	}
	return m
}

func ExampleMachineWrapper_StepEvent() {
	m := startDoor()
	fmt.Println(m.StepEvent(&sc.Event{Label: "unlock", Parameters: key("red")}))
	fmt.Println(m.StepEvent(&sc.Event{Label: "unlock", Parameters: key("blue")}))
	// Output:
	// false <nil>
	// true <nil>
}

func ExampleMachineWrapper_Observe() {
	m := startDoor()
	fmt.Println(m.Observe("open"))
	if _, err := m.StepEvent(&sc.Event{Label: "unlock", Parameters: key("blue")}); err != nil {
		log.Fatal(err)
	}
	fmt.Println(m.Observe("open"))
	// Output:
	// false <nil>
	// true <nil>
}

func ExampleStatechart_InitialContext() {
	ctx := door().InitialContext()
	fmt.Println(ctx.AsMap()["key"])
	// Output: blue
}

func ExampleStatechart_Observe() {
	chart := door()
	config, err := chart.InitialConfiguration()
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(chart.Observe("open", config, chart.InitialContext()))
	// Output: false <nil>
}

func ExampleStatechart_FindEnabledTransitionsWithEvent() {
	chart := door()
	config, err := chart.InitialConfiguration()
	if err != nil {
		log.Fatal(err)
	}
	e := &sc.Event{Label: "unlock", Parameters: key("blue")}
	enabled, err := chart.FindEnabledTransitionsWithEvent(config, chart.InitialContext(), e)
	if err != nil {
		log.Fatal(err)
	}
	for _, t := range enabled {
		fmt.Println(t.Label)
	}
	// Output: open
}

func ExampleStatechart_ExecuteTransitionsWithEvent() {
	chart := door()
	config, err := chart.InitialConfiguration()
	if err != nil {
		log.Fatal(err)
	}
	e := &sc.Event{Label: "unlock", Parameters: key("blue")}
	step, err := chart.ExecuteTransitionsWithEvent(config, chart.InitialContext(), e)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(chart.Observe("open", step.NewConfig, step.NewContext))
	// Output: true <nil>
}
