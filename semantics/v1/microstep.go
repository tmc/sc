package semantics

import (
	"fmt"
	"slices"
	"sort"

	"github.com/tmc/sc"
)

// A chartIndex holds the structure of a statechart for the duration of
// one step, so that parent and ancestor lookups do not search the tree.
type chartIndex struct {
	root   *sc.State
	states map[string]*sc.State
	parent map[string]*sc.State
	order  map[string]int // document (pre-order) position
	depth  map[string]int
}

func newChartIndex(root *sc.State) *chartIndex {
	x := &chartIndex{
		root:   root,
		states: make(map[string]*sc.State),
		parent: make(map[string]*sc.State),
		order:  make(map[string]int),
		depth:  make(map[string]int),
	}
	var walk func(s *sc.State, depth int)
	walk = func(s *sc.State, depth int) {
		x.states[s.Label] = s
		x.order[s.Label] = len(x.order)
		x.depth[s.Label] = depth
		for _, c := range s.Children {
			x.parent[c.Label] = s
			walk(c, depth+1)
		}
	}
	walk(root, 0)
	return x
}

// isDescendant reports whether s is a proper descendant of anc.
func (x *chartIndex) isDescendant(s, anc string) bool {
	for p := x.parent[s]; p != nil; p = x.parent[p.Label] {
		if p.Label == anc {
			return true
		}
	}
	return false
}

// isCompound reports whether s is an OR state with substates.
// The root is always compound.
func (x *chartIndex) isCompound(s *sc.State) bool {
	return s == x.root || (s.Type == sc.StateTypeNormal && hasSubstates(s))
}

// isAtomic reports whether s has no substates.
func isAtomic(s *sc.State) bool {
	return !hasSubstates(s)
}

// hasSubstates reports whether s has children other than history pseudostates.
func hasSubstates(s *sc.State) bool {
	for _, c := range s.Children {
		if !c.IsHistory {
			return true
		}
	}
	return false
}

// initialChild returns the default child of the compound state s.
// History pseudostates are never default children.
func initialChild(s *sc.State) (*sc.State, error) {
	for _, c := range s.Children {
		if c.IsInitial && !c.IsHistory {
			return c, nil
		}
	}
	return nil, fmt.Errorf("OR-state %s has no default child", s.Label)
}

// domain returns the transition domain of t: the innermost compound state
// that contains its sources and targets. A targetless transition has no
// domain and exits and enters nothing.
func (x *chartIndex) domain(t *sc.Transition) string {
	if len(t.To) == 0 || len(t.From) == 0 {
		return ""
	}
	others := append(slices.Clone(t.From[1:]), t.To...)
	for p := x.parent[t.From[0]]; p != nil; p = x.parent[p.Label] {
		if !x.isCompound(p) {
			continue
		}
		if !slices.ContainsFunc(others, func(s string) bool { return !x.isDescendant(s, p.Label) }) {
			return p.Label
		}
	}
	return x.root.Label
}

// allActive reports whether every state in labels is active.
func allActive(labels []string, active map[string]bool) bool {
	for _, l := range labels {
		if !active[l] {
			return false
		}
	}
	return true
}

// exitSet returns the active states that t exits.
func (x *chartIndex) exitSet(t *sc.Transition, active map[string]bool) map[string]bool {
	exit := make(map[string]bool)
	d := x.domain(t)
	if d == "" {
		return exit
	}
	for s := range active {
		if x.isDescendant(s, d) {
			exit[s] = true
		}
	}
	return exit
}

// maxSourceDepth returns the depth of the deepest source of t.
func (x *chartIndex) maxSourceDepth(t *sc.Transition) int {
	d := -1
	for _, s := range t.From {
		d = max(d, x.depth[s])
	}
	return d
}

// preempts reports whether t1 wins a conflict with t2: it has a higher
// priority or, at equal priority, a source nested inside a source of t2.
func (x *chartIndex) preempts(t1, t2 *sc.Transition) bool {
	if t1.Priority != t2.Priority {
		return t1.Priority > t2.Priority
	}
	for _, s1 := range t1.From {
		for _, s2 := range t2.From {
			if x.isDescendant(s1, s2) {
				return true
			}
		}
	}
	return false
}

// selectTransitions chooses the transitions to take from those enabled,
// following the SCXML algorithm. For each active atomic state in document
// order it picks the best enabled transition whose source is that state or
// one of its ancestors: the highest priority, then the deepest source,
// then the first in document order. It then drops every transition whose
// exit set intersects that of a transition that preempts it. The result
// is in document order.
func (x *chartIndex) selectTransitions(enabled []*sc.Transition, active map[string]bool, docOrder map[*sc.Transition]int) []*sc.Transition {
	if len(enabled) == 0 {
		return nil
	}
	var atomic []string
	for s := range active {
		if st := x.states[s]; st != nil && isAtomic(st) {
			atomic = append(atomic, s)
		}
	}
	sort.Slice(atomic, func(i, j int) bool { return x.order[atomic[i]] < x.order[atomic[j]] })

	var chosen []*sc.Transition
	for _, a := range atomic {
		var best *sc.Transition
		for _, t := range enabled {
			if !slices.ContainsFunc(t.From, func(s string) bool { return s == a || x.isDescendant(a, s) }) {
				continue
			}
			if best == nil || t.Priority > best.Priority ||
				t.Priority == best.Priority && x.maxSourceDepth(t) > x.maxSourceDepth(best) {
				best = t
			}
		}
		if best != nil && !slices.Contains(chosen, best) {
			chosen = append(chosen, best)
		}
	}

	var filtered []*sc.Transition
	exits := make(map[*sc.Transition]map[string]bool)
	for _, t := range chosen {
		exits[t] = x.exitSet(t, active)
	}
	for _, t1 := range chosen {
		preempted := false
		var beaten []*sc.Transition
		for _, t2 := range filtered {
			if !intersects(exits[t1], exits[t2]) {
				continue
			}
			if x.preempts(t1, t2) {
				beaten = append(beaten, t2)
			} else {
				preempted = true
				break
			}
		}
		if preempted {
			continue
		}
		filtered = slices.DeleteFunc(filtered, func(t *sc.Transition) bool { return slices.Contains(beaten, t) })
		filtered = append(filtered, t1)
	}
	sort.Slice(filtered, func(i, j int) bool { return docOrder[filtered[i]] < docOrder[filtered[j]] })
	return filtered
}

func intersects(a, b map[string]bool) bool {
	for k := range a {
		if b[k] {
			return true
		}
	}
	return false
}

// entrySet returns the states that transitions enter, given the active
// configuration after their exit sets are removed and the recorded
// history. The result includes default descendants and the ancestors
// between each target and its transition's domain.
func (x *chartIndex) entrySet(transitions []*sc.Transition, history map[string]*sc.Configuration) (map[string]bool, error) {
	enter := make(map[string]bool)

	var addDescendants func(s *sc.State) error
	var addAncestors func(s *sc.State, anc string) error

	// enterHistory enters the configuration recorded for the parent of the
	// history pseudostate h, or the parent's default if none is recorded.
	enterHistory := func(h *sc.State) error {
		p := x.parent[h.Label]
		if p == nil {
			return fmt.Errorf("history state %s has no parent", h.Label)
		}
		var stored []*sc.State
		if c := history[p.Label]; c != nil {
			for _, r := range c.States {
				if s := x.states[r.Label]; s != nil && x.isDescendant(s.Label, p.Label) {
					stored = append(stored, s)
				}
			}
		}
		var restore []*sc.State
		for _, s := range stored {
			if h.HistoryType == sc.HistoryType_HISTORY_TYPE_DEEP {
				// Restore the innermost recorded states; entering them
				// brings back their ancestors.
				if !slices.ContainsFunc(stored, func(d *sc.State) bool { return x.isDescendant(d.Label, s.Label) }) {
					restore = append(restore, s)
				}
			} else if x.parent[s.Label] == p {
				restore = append(restore, s)
			}
		}
		if len(restore) == 0 {
			if p.Type == sc.StateTypeParallel {
				for _, c := range p.Children {
					if !c.IsHistory {
						restore = append(restore, c)
					}
				}
			} else {
				c, err := initialChild(p)
				if err != nil {
					return err
				}
				restore = append(restore, c)
			}
		}
		for _, s := range restore {
			if err := addDescendants(s); err != nil {
				return err
			}
			if err := addAncestors(s, p.Label); err != nil {
				return err
			}
		}
		return nil
	}

	addDescendants = func(s *sc.State) error {
		if s.IsHistory {
			return enterHistory(s)
		}
		enter[s.Label] = true
		switch {
		case s.Type == sc.StateTypeParallel:
			for _, c := range s.Children {
				if c.IsHistory || slices.ContainsFunc(keys(enter), func(e string) bool { return e == c.Label || x.isDescendant(e, c.Label) }) {
					continue
				}
				if err := addDescendants(c); err != nil {
					return err
				}
			}
		case x.isCompound(s):
			c, err := initialChild(s)
			if err != nil {
				return err
			}
			return addDescendants(c)
		}
		return nil
	}

	addAncestors = func(s *sc.State, anc string) error {
		for p := x.parent[s.Label]; p != nil && p.Label != anc; p = x.parent[p.Label] {
			enter[p.Label] = true
			if p.Type != sc.StateTypeParallel {
				continue
			}
			for _, c := range p.Children {
				if c.IsHistory || slices.ContainsFunc(keys(enter), func(e string) bool { return e == c.Label || x.isDescendant(e, c.Label) }) {
					continue
				}
				if err := addDescendants(c); err != nil {
					return err
				}
			}
		}
		return nil
	}

	// Enter every target before any ancestor, so that a parallel
	// ancestor does not default-enter a region another target enters.
	for _, t := range transitions {
		if x.domain(t) == "" {
			continue
		}
		for _, label := range t.To {
			s := x.states[label]
			if s == nil {
				return nil, fmt.Errorf("target state %s not found", label)
			}
			if err := addDescendants(s); err != nil {
				return nil, err
			}
		}
	}
	for _, t := range transitions {
		d := x.domain(t)
		if d == "" {
			continue
		}
		for _, label := range t.To {
			if err := addAncestors(x.states[label], d); err != nil {
				return nil, err
			}
		}
	}
	return enter, nil
}

func keys(m map[string]bool) []string {
	s := make([]string, 0, len(m))
	for k := range m {
		s = append(s, k)
	}
	return s
}

// inDocumentOrder returns the labels in set sorted by document order.
func (x *chartIndex) inDocumentOrder(set map[string]bool) []string {
	s := keys(set)
	sort.Slice(s, func(i, j int) bool { return x.order[s[i]] < x.order[s[j]] })
	return s
}

// isInFinalState reports whether s has completed: a compound state whose
// active child is a final state, or a parallel state whose regions have
// all completed.
func (x *chartIndex) isInFinalState(s *sc.State, active map[string]bool) bool {
	switch {
	case s.Type == sc.StateTypeParallel:
		for _, c := range s.Children {
			if !c.IsHistory && !x.isInFinalState(c, active) {
				return false
			}
		}
		return true
	case x.isCompound(s):
		for _, c := range s.Children {
			if active[c.Label] && c.IsFinal {
				return true
			}
		}
	}
	return false
}

// transitionHooks are the actions run as transitions are taken.
type transitionHooks struct {
	exit       func(s *sc.State) error      // after s is recorded, before it leaves
	transition func(t *sc.Transition) error // between exits and entries
	enter      func(s *sc.State) error      // after s joins the configuration
}

// take takes transitions, which must not conflict, from the configuration
// active, updating active and history in place. It records the history
// of every exited state with substates, exits the exit sets innermost
// first, runs the transitions in order, and enters the entry set
// outermost first. It returns the exited and entered states in the order
// they were exited and entered.
func (x *chartIndex) take(transitions []*sc.Transition, active map[string]bool, history map[string]*sc.Configuration, h transitionHooks) (exited, entered []string, err error) {
	exit := make(map[string]bool)
	for _, t := range transitions {
		for s := range x.exitSet(t, active) {
			exit[s] = true
		}
	}

	// Record history for every exited state before any of them leaves.
	for s := range exit {
		if st := x.states[s]; hasSubstates(st) {
			var refs []*sc.StateRef
			for _, label := range x.inDocumentOrder(active) {
				if x.isDescendant(label, s) {
					refs = append(refs, &sc.StateRef{Label: label})
				}
			}
			history[s] = &sc.Configuration{States: refs}
		}
	}

	exited = x.inDocumentOrder(exit)
	slices.Reverse(exited)
	for _, s := range exited {
		if err := h.exit(x.states[s]); err != nil {
			return nil, nil, fmt.Errorf("exiting %s: %w", s, err)
		}
		delete(active, s)
	}

	for _, t := range transitions {
		if err := h.transition(t); err != nil {
			return nil, nil, fmt.Errorf("transition %s: %w", t.Label, err)
		}
	}

	enter, err := x.entrySet(transitions, history)
	if err != nil {
		return nil, nil, err
	}
	entered = x.inDocumentOrder(enter)
	for _, s := range entered {
		active[s] = true
		if err := h.enter(x.states[s]); err != nil {
			return nil, nil, fmt.Errorf("entering %s: %w", s, err)
		}
	}
	return exited, entered, nil
}
