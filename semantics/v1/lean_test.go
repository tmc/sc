//go:build lean

package semantics

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tmc/sc"
)

// Tests built with the lean tag require the toolchain in lean-toolchain.
type leanProcess struct {
	cmd   *exec.Cmd
	stdin io.WriteCloser
	out   *json.Decoder
}

// Build once per test binary. Each test still gets its own process.
var leanBinary = sync.OnceValues(func() (string, error) {
	dir, err := filepath.Abs("../..")
	if err != nil {
		return "", err
	}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
	defer cancel()
	build := exec.CommandContext(ctx, "lake", "build", "scdiff")
	build.Dir = dir
	if out, err := build.CombinedOutput(); err != nil {
		return "", fmt.Errorf("lake build scdiff: %w\n%s", err, out)
	}
	return filepath.Join(dir, ".lake/build/bin/scdiff"), nil
})

func startLean(t *testing.T) *leanProcess {
	t.Helper()
	bin, err := leanBinary()
	if err != nil {
		t.Fatal(err)
	}
	p := &leanProcess{cmd: exec.CommandContext(t.Context(), bin)}
	p.cmd.Stderr = os.Stderr
	p.stdin, err = p.cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	stdout, err := p.cmd.StdoutPipe()
	if err != nil {
		p.stdin.Close()
		t.Fatal(err)
	}
	p.out = json.NewDecoder(stdout)
	if err := p.cmd.Start(); err != nil {
		p.stdin.Close()
		stdout.Close()
		t.Fatal(err)
	}
	t.Cleanup(func() {
		p.stdin.Close()
		p.cmd.Process.Kill()
		p.cmd.Wait()
	})
	return p
}

type leanState struct {
	Label         string   `json:"label"`
	Kind          string   `json:"kind"`
	Children      []string `json:"children"`
	DefaultTarget string   `json:"defaultTarget"`
}

type leanTransition struct {
	Label     string   `json:"label"`
	Sources   []string `json:"sources"`
	Targets   []string `json:"targets"`
	Event     string   `json:"event"`
	Generated []string `json:"generated"`
}

type leanRequest struct {
	Op          string           `json:"op"`
	States      []leanState      `json:"states"`
	Root        string           `json:"root"`
	Transitions []leanTransition `json:"transitions"`
	Config      []string         `json:"config"`
	Input       []string         `json:"input"`
	Queue       []string         `json:"queue"`
	Variant     SemanticsVariant `json:"variant"`
	Priority    bool             `json:"priority"`
}

// Preserve raw sources and repeated raise actions. Normalizing either here
// would hide exactly the model/implementation differences we want to see.
func leanChart(t *testing.T, c *Statechart) leanRequest {
	t.Helper()
	r := leanRequest{Root: c.RootState.Label, Transitions: []leanTransition{}}
	labels := make(map[string]bool)
	var visit func(*sc.State)
	visit = func(s *sc.State) {
		if s.Label == "" || labels[s.Label] {
			t.Fatalf("empty or duplicate state label %q", s.Label)
		}
		labels[s.Label] = true
		row := leanState{Label: s.Label, Kind: "basic", Children: []string{}}
		if s.IsHistory || s.IsFinal || len(s.EntryActions)+len(s.ExitActions) != 0 {
			t.Fatalf("state %q is outside the bridge's restricted syntax", s.Label)
		}
		switch s.Type {
		case sc.StateTypeBasic:
			if len(s.Children) != 0 {
				t.Fatalf("basic state %q has children", s.Label)
			}
		case sc.StateTypeParallel:
			row.Kind = "and"
		case sc.StateTypeNormal:
			row.Kind = "or"
		default:
			t.Fatalf("unknown state type %v on %q", s.Type, s.Label)
		}
		for _, child := range s.Children {
			row.Children = append(row.Children, child.Label)
			if child.IsInitial {
				if row.DefaultTarget != "" {
					t.Fatalf("multiple defaults under %q", s.Label)
				}
				row.DefaultTarget = child.Label
			}
		}
		if row.Kind == "or" && row.DefaultTarget == "" {
			t.Fatalf("missing OR default under %q", s.Label)
		}
		r.States = append(r.States, row)
		for _, child := range s.Children {
			visit(child)
		}
	}
	visit(c.RootState)
	transitions := make(map[string]bool)
	for _, tr := range c.Transitions {
		if tr.Label == "" || transitions[tr.Label] {
			t.Fatalf("empty or duplicate transition label %q", tr.Label)
		}
		transitions[tr.Label] = true
		if tr.Guard != nil || tr.Priority != 0 || len(tr.From) == 0 || len(tr.To) == 0 {
			t.Fatalf("transition %q is outside the bridge's restricted syntax", tr.Label)
		}
		for _, name := range append(slices.Clone(tr.From), tr.To...) {
			if !labels[name] {
				t.Fatalf("unknown state %q on transition %q", name, tr.Label)
			}
		}
		row := leanTransition{tr.Label, tr.From, tr.To, tr.Event, []string{}}
		for _, a := range tr.Actions {
			found := false
			for _, prefix := range []string{"raise:", "emit:", "send:"} {
				if strings.HasPrefix(a.Label, prefix) {
					e := strings.TrimSpace(strings.TrimPrefix(a.Label, prefix))
					if e == "" {
						t.Fatalf("empty generated event on %q", tr.Label)
					}
					row.Generated = append(row.Generated, e)
					found = true
					break
				}
			}
			if !found || a.Expression != "" {
				t.Fatalf("action %q is outside the bridge's restricted syntax", a.Label)
			}
		}
		r.Transitions = append(r.Transitions, row)
	}
	return r
}

func (p *leanProcess) call(t *testing.T, r leanRequest, result any) {
	t.Helper()
	// Lean's List decoder expects arrays, rather than JSON null.
	r.Config = append([]string{}, r.Config...)
	r.Input = append([]string{}, r.Input...)
	r.Queue = append([]string{}, r.Queue...)
	b, err := json.Marshal(r)
	if err != nil {
		t.Fatal(err)
	}
	type answer struct {
		Result json.RawMessage `json:"result"`
		Error  string          `json:"error"`
	}
	var a answer
	done := make(chan error, 1)
	go func() {
		if _, err := p.stdin.Write(append(b, '\n')); err != nil {
			done <- err
			return
		}
		done <- p.out.Decode(&a)
	}()
	select {
	case err := <-done:
		if err != nil {
			p.cmd.Process.Kill()
			t.Fatalf("Lean %s: %v", r.Op, err)
		}
	case <-time.After(15 * time.Second):
		p.cmd.Process.Kill()
		<-done // Wait for the decoder before the next subtest can use it.
		t.Fatalf("Lean %s timed out", r.Op)
	}
	if a.Error != "" {
		t.Fatalf("Lean %s: %s", r.Op, a.Error)
	}
	// An empty array is a valid result. JSON null would silently
	// decode to a nil slice and compare equal to an empty array.
	if len(a.Result) == 0 || a.Result[0] != '[' {
		t.Fatalf("Lean %s: expected array, got %s", r.Op, a.Result)
	}
	if err := json.Unmarshal(a.Result, result); err != nil {
		t.Fatalf("Lean %s: decode %s: %v", r.Op, a.Result, err)
	}
}

type leanReaction struct {
	Steps    [][]string `json:"steps"`
	Config   []string   `json:"config"`
	Diverged bool       `json:"diverged"`
}

// A reaction is a sequence of transition sets, not one flat transition
// set. Only configurations and the transitions within each step are sets.
func reactionKeys(rs []leanReaction) []string {
	keys := make([]string, 0, len(rs))
	for _, r := range rs {
		r.Config = sortedLabels(r.Config)
		steps := make([][]string, len(r.Steps))
		for i, step := range r.Steps {
			steps[i] = sortedLabels(step)
		}
		r.Steps = steps
		b, _ := json.Marshal(r)
		keys = append(keys, string(b))
	}
	slices.Sort(keys)
	return slices.Compact(keys)
}

func sortedLabels(labels []string) []string {
	labels = append([]string{}, labels...)
	slices.Sort(labels)
	return slices.Compact(labels)
}

func goReactionOutputs(t *testing.T, rs []*ReconciledReaction) []leanReaction {
	t.Helper()
	out := make([]leanReaction, 0, len(rs))
	for _, r := range rs {
		row := leanReaction{Diverged: r.Diverged}
		for _, step := range r.Steps {
			var labels []string
			for _, tr := range step.Transitions {
				labels = append(labels, tr.Label)
			}
			row.Steps = append(row.Steps, labels)
		}
		for _, s := range r.Final.Configuration.States {
			row.Config = append(row.Config, s.Label)
		}
		if !r.Diverged && r.Variant == SemanticsUML && len(r.Final.Queue) != 0 {
			t.Fatalf("terminated UML reaction has nonempty queue: %v", r.Final.Queue)
		}
		out = append(out, row)
	}
	return out
}

func TestLeanReactions(t *testing.T) {
	p := startLean(t)
	type testCase struct {
		name  string
		chart func() *Statechart
	}
	cases := []testCase{
		{"completion", chartC1},
		{"internal-cycle", chartC2},
		{"external-internal-conflict", chartC3},
		{"cascade", chartC4},
		{"parallel-cascade", chartC5},
		{"regenerated-input", chartC6},
		{"completion-cycle", chartC7},
		{"completion-internal", chartC8},
		{"completion-external-conflict", chartC9},
		{"completion-internal-conflict", chartC10},
		{"completion-nondeterminism", chartC11},
		{"same-source-choice", leanChoiceChart},
		{"prec-cycle", chartC12},
		{"source-scope", chartC13},
		{"completion-source-scope", chartC13Completion},
		{"multiple-generated", chartC14},
		{"generated-conflict", chartC15},
		{"completion-generated-conflict", chartC15Completion},
		{"completion-consistency", chartC16},
		{"nested-priority", leanPriorityChart},
		{"join-priority", leanJoinChart},
		{"theorem7", priorityJoin},
		{"completion-join", completionJoin},
		{"batch", leanBatchChart},
		{"redundant-sources", leanRedundantChart},
		{"join-source-order", func() *Statechart {
			c := leanJoinChart()
			slices.Reverse(c.Transitions[0].From)
			return c
		}},
		{"queue-order", leanQueueChart},
		{"json-labels", leanLabelsChart},
	}
	// Enumerate small charts independently of the handwritten examples:
	// all single edges on two states, with an event or completion trigger,
	// and zero, one or two copies of the same generated event.
	for source := 0; source < 2; source++ {
		for target := 0; target < 2; target++ {
			for _, event := range []string{"", "e"} {
				for copies := 0; copies <= 2; copies++ {
					cases = append(cases, testCase{fmt.Sprintf("generated/%d-%d/event=%q/raises=%d", source, target, event, copies), func() *Statechart {
						names := []string{"A", "B"}
						transition := tr("t", names[source], event, names[target])
						for n := 0; n < copies; n++ {
							transition.Actions = append(transition.Actions, &sc.Action{Label: "raise:i"})
						}
						return newChart(orState("__root__", false, leaf("A", true), leaf("B", false)), transition)
					}})
				}
			}
		}
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			c := tc.chart()
			r := leanChart(t, c)
			r.Op = "initial"
			var initial []string
			p.call(t, r, &initial)
			rt, err := c.normalizedRuntime(nil)
			if err != nil {
				t.Fatal(err)
			}
			var goInitial []string
			for _, s := range rt.Configuration.States {
				goInitial = append(goInitial, s.Label)
			}
			if !slices.Equal(sortedLabels(initial), sortedLabels(goInitial)) {
				t.Fatalf("initial: Go %v, Lean %v", goInitial, initial)
			}
			r.Config = goInitial
			r.Op = "reactions"
			inputs := [][]string{nil, {"e"}, {"e", "f"}, {"f", "e"}, {"e", "e"}, {"i"}, {"i", "j"}, {"unknown"}}
			for v := SemanticsFixpoint; v <= SemanticsUML; v++ {
				for _, priority := range []bool{false, true} {
					for i, input := range inputs {
						t.Run(fmt.Sprintf("%s/priority=%t/input=%d", v, priority, i), func(t *testing.T) {
							r.Variant, r.Priority, r.Input = v, priority, input
							var got []leanReaction
							p.call(t, r, &got)
							want, err := c.ReactionsWithOptions(v, rt, ReconciledOptions{UMLInternalPriority: priority}, input...)
							if err != nil {
								t.Fatal(err)
							}
							goKeys, leanKeys := reactionKeys(goReactionOutputs(t, want)), reactionKeys(got)
							if !slices.Equal(goKeys, leanKeys) {
								t.Fatalf("input %q: Go %s\nLean %s", input, goKeys, leanKeys)
							}
						})
					}
				}
			}
		})
	}
}

// These fixtures distinguish nested UML priority from outer-scope
// STATEMATE priority, and front insertion from FIFO queueing.
func leanPriorityChart() *Statechart {
	return newChart(orState("__root__", false, orState("P", true, leaf("A", true), leaf("B", false)), leaf("X", false)),
		tr("outer", "P", "e", "X"), tr("inner", "A", "e", "B"))
}

// P is already active whenever either leaf is active. Comparing raw
// sources gives each transition priority over the other.
func leanRedundantChart() *Statechart {
	return newChart(root(initial(andState("P",
		orState("RA", false, leaf("a1", true)),
		orState("RB", false, leaf("b1", true)))), leaf("B", false), leaf("C", false)),
		&sc.Transition{Label: "t1", From: []string{"P", "a1"}, To: []string{"B"}, Event: "e"},
		&sc.Transition{Label: "t2", From: []string{"P", "b1"}, To: []string{"C"}, Event: "e"})
}

// Lean/Batch.lean with the standard input names e (tick) and f (reset).
func leanBatchChart() *Statechart {
	return newChart(root(initial(andState("P",
		orState("A", false, leaf("a0", true), leaf("a1", false), leaf("a2", false)),
		orState("B", false, leaf("b0", true), leaf("b1", false))))),
		tr("left", "a0", "e", "a1"), tr("right", "b0", "e", "b1"),
		tr("finish", "a1", "", "a2"),
		&sc.Transition{Label: "reset", From: []string{"a2", "b1"}, To: []string{"P"}, Event: "f"})
}

func leanQueueChart() *Statechart {
	raise := tr("raise", "A", "e", "B")
	raise.Actions = []*sc.Action{{Label: "raise:i"}}
	return newChart(orState("__root__", false, leaf("A", true), leaf("B", false), leaf("C", false), leaf("D", false)),
		raise, tr("internal", "B", "i", "C"), tr("external", "B", "f", "D"))
}

func leanJoinChart() *Statechart {
	return newChart(root(initial(andState("P",
		orState("RA", false, leaf("a1", true), leaf("a2", false)),
		orState("RB", false, leaf("b1", true), leaf("b2", false)))), leaf("X", false), leaf("Y", false)),
		&sc.Transition{Label: "join", From: []string{"a1", "b1"}, To: []string{"X"}, Event: "e"},
		tr("parent", "P", "e", "Y"))
}

func leanChoiceChart() *Statechart {
	return newChart(orState("__root__", false, leaf("A", true), leaf("B", false), leaf("C", false)),
		tr("left", "A", "e", "B"), tr("right", "A", "e", "C"))
}

func leanLabelsChart() *Statechart {
	return newChart(orState("__root__", false, leaf("a [\"雪\"]", true), leaf("b\nend", false)),
		tr("step [\"雪\"]", "a [\"雪\"]", "e", "b\nend"))
}

func TestLeanEnqueue(t *testing.T) {
	p := startLean(t)
	c := leanQueueChart()
	r := leanChart(t, c)
	r.Op = "enqueue"
	for _, priority := range []bool{false, true} {
		for _, queue := range [][]string{nil, {"old-internal", "external"}, {"e", "e"}} {
			for _, generated := range [][]string{nil, {"i"}, {"i", "j"}} {
				r.Priority, r.Queue, r.Input = priority, queue, generated
				var got [][]string
				p.call(t, r, &got)
				want, err := newReconciledEngine(c, ReconciledOptions{UMLInternalPriority: priority}).enqueueGenerated(queue, generated)
				if err != nil {
					t.Fatal(err)
				}
				keys := func(queues [][]string) []string {
					var out []string
					for _, q := range queues {
						b, _ := json.Marshal(append([]string{}, q...))
						out = append(out, string(b))
					}
					slices.Sort(out)
					return slices.Compact(out)
				}
				if !slices.Equal(keys(got), keys(want)) {
					t.Fatalf("priority=%t queue=%q generated=%q: Go %q, Lean %q", priority, queue, generated, want, got)
				}
			}
		}
	}
}

func TestLeanQueuedReactions(t *testing.T) {
	p := startLean(t)
	for _, chart := range []func() *Statechart{leanQueueChart, chartC1, chartC7} {
		c := chart()
		r := leanChart(t, c)
		r.Op, r.Variant = "reactions", SemanticsUML
		rt, err := c.normalizedRuntime(nil)
		if err != nil {
			t.Fatal(err)
		}
		for _, s := range rt.Configuration.States {
			r.Config = append(r.Config, s.Label)
		}
		for _, priority := range []bool{false, true} {
			for _, queue := range [][]string{{"e", "f"}, {"f", "e"}, {"e", "e"}, {"i", "e", "f"}} {
				for _, input := range [][]string{nil, {"e"}, {"f"}} {
					r.Priority, r.Queue, r.Input = priority, queue, input
					var got []leanReaction
					p.call(t, r, &got)
					rt.Queue = queue
					want, err := c.ReactionsWithOptions(SemanticsUML, rt, ReconciledOptions{UMLInternalPriority: priority}, input...)
					if err != nil {
						t.Fatal(err)
					}
					goKeys, leanKeys := reactionKeys(goReactionOutputs(t, want)), reactionKeys(got)
					if !slices.Equal(goKeys, leanKeys) {
						t.Fatalf("priority=%t queue=%q input=%q: Go %s\nLean %s", priority, queue, input, goKeys, leanKeys)
					}
				}
			}
		}
	}
}

func TestLeanPriority(t *testing.T) {
	p := startLean(t)
	for _, c := range []*Statechart{leanPriorityChart(), leanJoinChart(), leanRedundantChart()} {
		r := leanChart(t, c)
		r.Op = "priority"
		for v := SemanticsFixpoint; v <= SemanticsUML; v++ {
			r.Variant = v
			var got [][]bool
			p.call(t, r, &got)
			if len(got) != len(c.Transitions) {
				t.Fatalf("Lean priority: got %d rows, want %d", len(got), len(c.Transitions))
			}
			e := newReconciledEngine(c, ReconciledOptions{})
			for i, a := range c.Transitions {
				if len(got[i]) != len(c.Transitions) {
					t.Fatalf("Lean priority row %d: got %d columns, want %d", i, len(got[i]), len(c.Transitions))
				}
				for j, b := range c.Transitions {
					want, err := e.higherPriority(a, b, v)
					if err != nil {
						t.Fatal(err)
					}
					if got[i][j] != want {
						t.Errorf("%s %s > %s: Go %t, Lean %t", v, a.Label, b.Label, want, got[i][j])
					}
				}
			}
		}
	}
}

// The two transitions generate the same set, with different multiplicities.
func leanDuplicateRaise() *Statechart {
	c := chartC15()
	c.Transitions[1].Actions = []*sc.Action{{Label: "raise:i"}, {Label: "raise:i"}}
	return c
}

func TestLeanConstraints(t *testing.T) {
	p := startLean(t)
	for _, tt := range []struct {
		name  string
		chart func() *Statechart
	}{
		{"C1", chartC1},
		{"C2", chartC2},
		{"C3", chartC3},
		{"C4", chartC4},
		{"C5", chartC5},
		{"C6", chartC6},
		{"C7", chartC7},
		{"C8", chartC8},
		{"C9", chartC9},
		{"C10", chartC10},
		{"C11", chartC11},
		{"C12", chartC12},
		{"C13", chartC13},
		{"C14", chartC14},
		{"C15", chartC15},
		{"C16", chartC16},
		{"C6-self", chartC6Self},
		{"C12-internal-external", chartC12InternalExternal},
		{"C12-internal", chartC12Internal},
		{"C13-completion", chartC13Completion},
		{"C14-C15-repeated", leanDuplicateRaise},
		{"C15-completion", chartC15Completion},
		{"theorem7", priorityJoin},
		{"completion-join", completionJoin},
		{"batch", leanBatchChart},
		{"choice", leanChoiceChart},
	} {
		t.Run(tt.name, func(t *testing.T) {
			c := tt.chart()
			r := leanChart(t, c)
			r.Op = "constraints"
			for _, priority := range []bool{false, true} {
				r.Priority = priority
				var got []int
				p.call(t, r, &got)
				violations, err := c.CheckReconciledConstraints(ReconciledOptions{UMLInternalPriority: priority})
				if err != nil {
					t.Fatal(err)
				}
				want := []int{}
				for _, v := range violations {
					n, err := strconv.Atoi(strings.TrimPrefix(string(v.Constraint), "C"))
					if err != nil {
						t.Fatal(err)
					}
					want = append(want, n)
				}
				slices.Sort(want)
				want = slices.Compact(want)
				if !slices.Equal(got, want) {
					t.Fatalf("priority=%t: Go %v, Lean %v", priority, want, got)
				}
			}
		})
	}
}

// The cycle A → B → A must return to A after two steps even when the
// supplied configuration lists the parent first and nextConfig sorts it.
func TestLeanCycle(t *testing.T) {
	p := startLean(t)
	c := chartC7()
	r := leanChart(t, c)
	r.Op = "reactions"
	for _, config := range [][]string{{"__root__", "A"}, {"A", "__root__"}} {
		r.Config = config
		rt := &ReconciledRuntime{Configuration: &sc.Configuration{States: stateRefs(config)}}
		for _, v := range []SemanticsVariant{SemanticsStatemate, SemanticsUML} {
			r.Variant = v
			var got []leanReaction
			p.call(t, r, &got)
			rs, err := c.Reactions(v, rt)
			if err != nil {
				t.Fatal(err)
			}
			want := goReactionOutputs(t, rs)
			if len(want) != 1 || !want[0].Diverged || len(want[0].Steps) != 2 ||
				!slices.Equal(sortedLabels(want[0].Config), []string{"A", "__root__"}) ||
				!slices.Equal(reactionKeys(got), reactionKeys(want)) {
				t.Errorf("%s from %v: Go %v, Lean %v", v, config, want, got)
			}
		}
	}
}

// The comparison preserves step order and ignores the order of
// transitions within a step and states within a configuration.
func TestLeanReactionProjection(t *testing.T) {
	a := []leanReaction{{Steps: [][]string{{"a", "b"}, {"c"}}, Config: []string{"A", "B"}}}
	b := []leanReaction{{Steps: [][]string{{"b", "a"}, {"c"}}, Config: []string{"B", "A"}}}
	if !slices.Equal(reactionKeys(a), reactionKeys(b)) {
		t.Fatal("set order changed reaction")
	}
	b[0].Steps = [][]string{{"c"}, {"a", "b"}}
	if slices.Equal(reactionKeys(a), reactionKeys(b)) {
		t.Fatal("step order was lost")
	}
	b = []leanReaction{{Steps: a[0].Steps, Config: a[0].Config, Diverged: true}}
	if slices.Equal(reactionKeys(a), reactionKeys(b)) {
		t.Fatal("divergence was lost")
	}
}
