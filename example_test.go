package sc_test

import (
	"fmt"

	"github.com/tmc/sc"
)

func ExampleTypeOf() {
	e := &sc.Expression{Source: "event.data.key == context.key"}
	fmt.Println(sc.TypeOf(e) == sc.ExpressionTypeCEL)
	// Output: true
}
