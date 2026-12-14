package miningv1_test

import (
	"encoding/hex"
	"fmt"
	"testing"

	miningv1 "github.com/tmc/sc/gen/mining/v1"
	"google.golang.org/protobuf/encoding/prototext"
	"google.golang.org/protobuf/proto"
)

func ExampleEventLog() {
	var log miningv1.EventLog
	err := prototext.Unmarshal([]byte(`
		traces {
			id: "door"
			observation_trace { observations { sequence: 1 observed_event: "open" } }
		}
	`), &log)
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, trace := range log.GetTraces() {
		for _, obs := range trace.GetObservationTrace().GetObservations() {
			fmt.Println(trace.GetId(), obs.GetSequence(), obs.GetObservedEvent())
		}
	}
	// Output: door 1 open
}

// A log from a producer using the original observation trace schema.
func TestObservationTrace(t *testing.T) {
	data, err := hex.DecodeString("1a300a017442140a120a0673746174757312081a0670696e6e65643a150a1318013202676f3a0b0a090a017812041a026f6b")
	if err != nil {
		t.Fatal(err)
	}
	var log miningv1.EventLog
	if err := proto.Unmarshal(data, &log); err != nil {
		t.Fatal(err)
	}

	const text = `
	traces {
		id: "t"
		metadata { fields { key: "status" value { string_value: "pinned" } } }
		observation_trace {
			observations {
				sequence: 1
				observed_event: "go"
				attributes { fields { key: "x" value { string_value: "ok" } } }
			}
		}
	}`
	var want miningv1.EventLog
	if err := prototext.Unmarshal([]byte(text), &want); err != nil {
		t.Fatal(err)
	}
	if !proto.Equal(&log, &want) {
		t.Errorf("decoded log = %v, want %v", &log, &want)
	}
}
