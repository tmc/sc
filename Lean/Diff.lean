import Lean
import SC.Constraints

-- JSON-lines adapter for the existing executable model. This module is
-- test infrastructure, not a replacement semantics or part of a proof.
namespace SCDiff

open Lean SC

structure StateInput where
  label : String
  kind : String
  children : List String
  defaultTarget : String
  deriving FromJson

structure TransitionInput where
  label : String
  sources : List String
  targets : List String
  event : String
  generated : List String
  deriving FromJson

structure Request where
  op : String
  states : List StateInput
  root : String
  transitions : List TransitionInput
  config : List String
  input : List String
  queue : List String
  variant : Nat
  priority : Bool
  deriving FromJson

-- References keep the wire format flat. Fuel rejects cycles in the
-- adapter's input instead of silently truncating the hierarchy.
def buildState (rows : List StateInput) : Nat → String → Except String State
  | 0, _ => .error "state hierarchy is cyclic or too deep"
  | fuel + 1, label => do
      let some s := rows.find? (·.label == label)
        | throw s!"unknown state {label}"
      let kind ← match s.kind with
        | "basic" => pure StateKind.basic
        | "or" => pure StateKind.or
        | "and" => pure StateKind.and
        | _ => throw s!"unknown state kind {s.kind}"
      let children ← s.children.mapM (buildState rows fuel)
      return ⟨s.label, kind, children,
        if s.defaultTarget.isEmpty then none else some s.defaultTarget, []⟩

def chart (r : Request) : Except String Chart := do
  let root ← buildState r.states r.states.length r.root
  let transitions := r.transitions.map fun t =>
    Transition.mk t.label t.sources t.targets
      (if t.event.isEmpty then none else some t.event) t.generated
  return ⟨root, transitions⟩

structure ReactionOutput where
  steps : List (List String)
  config : List String
  diverged : Bool
  deriving ToJson

def reactionOutput (r : Reaction) : ReactionOutput :=
  ⟨r.steps.map (·.map Transition.label), r.config, r.diverged⟩

def variant (n : Nat) : Except String SemanticsVariant :=
  match n with
  | 0 => pure .fixpoint
  | 1 => pure .statemate
  | 2 => pure .singleEventStatemate
  | 3 => pure .uml
  | _ => throw "unknown semantics variant"

def run (r : Request) : Except String Json := do
  let c ← chart r
  match r.op with
  | "initial" => return toJson c.root.initialConfiguration
  | "priority" =>
      let v ← variant r.variant
      return toJson (c.transitions.map fun a => c.transitions.map fun b =>
        decide (higherPriority c.root v a b))
  | "enqueue" =>
      return toJson (((permutations r.input).eraseDups).map fun order =>
        enqueue r.priority order r.queue)
  | "constraints" =>
      return toJson ((violatedConstraints c r.priority).map fun id =>
        allConstraintIDs.idxOf id + 1)
  | "reactions" =>
      let v ← variant r.variant
      let reactions := match v with
        | .fixpoint => runFixpoint c r.config r.input
        | .statemate => runStatemate c r.config r.input
        | .singleEventStatemate => runSingleEvent c r.config r.input
        | .uml => runUML c r.priority r.config r.queue r.input
      return toJson (reactions.map reactionOutput)
  | _ => throw s!"unknown operation {r.op}"

def answer (line : String) : Json :=
  match Json.parse line >>= fromJson? >>= run with
  | .ok result => Json.mkObj [("result", result)]
  | .error err => Json.mkObj [("error", toJson err)]

end SCDiff

def main : IO Unit := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  repeat
    let line ← stdin.getLine
    if line.isEmpty then break
    stdout.putStrLn (SCDiff.answer line).compress
    stdout.flush
