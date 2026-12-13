#!/usr/bin/env python3
"""Mutation-check the Go/Lean bridge in an isolated source copy.

Usage: python3 Lean/mutate-diff.py
Logs remain under ~/tmp/sc/YYYYMMDD-lean-mutations/run-*/.
The source copy and build output are removed on exit. The working tree
is never mutated. A compile error or failed tool invocation is not a kill.
"""

import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile


# name, file, unique old text, new text, test that must report a mismatch
MUTATIONS = [
    ("go-queue-order", "semantics/v1/reconciled.go",
     "if e.options.UMLInternalPriority {", "if !e.options.UMLInternalPriority {",
     "TestLeanEnqueue"),
    ("go-uml-priority", "semantics/v1/reconciled.go",
     "return e.sourcesNestedInside(left, right)",
     "return e.higherPriority(left, right, SemanticsStatemate)", "TestLeanPriority"),
    ("go-completion-event", "semantics/v1/reconciled.go",
     "for _, event := range generatedEventsForTransition(transition) {",
     'if transition.Event == "" { continue }\n\t\t'
     "for _, event := range generatedEventsForTransition(transition) {",
     "TestLeanReactions"),
    ("go-C6-self", "semantics/v1/reconciled_constraints.go",
     "for _, right := range a.transitions[i:] {",
     "for _, right := range a.transitions[i+1:] {", "TestLeanConstraints"),
    ("go-C12-permissive", "semantics/v1/reconciled_constraints.go",
     "violations = append(violations, analyzer.checkC12()...)", "", "TestLeanConstraints"),
    ("go-C13-permissive", "semantics/v1/reconciled_constraints.go",
     "if sameStrings(left.From, right.From) && a.scopes[left] == a.scopes[right] {",
     "if true {", "TestLeanConstraints"),
    ("go-C13-restrictive", "semantics/v1/reconciled_constraints.go",
     "if sameStrings(left.From, right.From) && a.scopes[left] == a.scopes[right] {",
     "if false {", "TestLeanConstraints"),
    ("lean-C14-restrictive", "Lean/SC/Constraints.lean",
     "(normalizeLabels t.generated).length ≤ 1", "t.generated.length ≤ 1", "TestLeanConstraints"),
    ("lean-C15-restrictive", "Lean/SC/Constraints.lean",
     "normalizeLabels t1.generated = normalizeLabels t2.generated",
     "t1.generated.Perm t2.generated", "TestLeanConstraints"),
    ("go-raw-sources", "semantics/v1/reconciled.go",
     "if ancestor {", "if ancestor && false {", "TestLeanPriority"),
    ("lean-cycle-order", "Lean/SC/Reactions.lean",
     "internalPriority fuel (v.cycleKey :: seen)", "internalPriority fuel (v :: seen)", "TestLeanCycle"),
    ("lean-queue-order", "Lean/SC/Reactions.lean",
     "if internalPriority then generated ++ queue else queue ++ generated",
     "if internalPriority then queue ++ generated else generated ++ queue",
     "TestLeanEnqueue"),
]


def main():
    root = Path(__file__).resolve().parent.parent
    base = Path.home() / "tmp/sc" / (datetime.date.today().strftime("%Y%m%d") + "-lean-mutations")
    base.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="run-", dir=base))
    scratch = Path(tempfile.mkdtemp())
    tree = scratch / "tree"
    tree.mkdir()
    temp = scratch / "tmp"
    temp.mkdir()
    env = dict(os.environ, GOWORK="off", TMPDIR=str(temp))
    print(f"logs: {work}", flush=True)

    def run(name, test):
        cmd = ["go", "test", "-tags", "lean", "./semantics/v1", "-count=1", "-run", test]
        with (work / (name + ".log")).open("w") as log:
            process = subprocess.Popen(cmd, cwd=tree, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            try:
                return process.wait(timeout=300)
            except BaseException:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                raise

    rows = []
    try:
        # Copy tracked sources, including staged additions and working edits.
        names = subprocess.check_output(
            ["git", "ls-files", "-z"], cwd=root)
        hashes = {}
        for name in names.decode().split("\0")[:-1]:
            src = root / name
            if src.is_file():
                dst = tree / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                hashes[name] = hashlib.sha256(dst.read_bytes()).hexdigest()
        (work / "sources.json").write_text(json.dumps(hashes, sort_keys=True, indent=2) + "\n")
        if run("baseline", "^TestLean") != 0:
            raise RuntimeError("baseline failed; no mutation results are valid")
        for name, file, old, new, test in MUTATIONS:
            path = tree / file
            source = path.read_text()
            if source.count(old) != 1:
                raise RuntimeError(f"{name}: old text must occur exactly once")
            path.write_text(source.replace(old, new, 1))
            try:
                status = run(name, "^" + test + "$")
                log = (work / (name + ".log")).read_text()
                if status == 0:
                    result = "SURVIVED"
                elif ("--- FAIL: " + test) in log and "Go " in log and "Lean " in log:
                    result = "killed"
                else:
                    raise RuntimeError(f"{name}: infrastructure/build failure; see log")
                rows.append(f"{name}\t{result}")
                (work / "results.tsv").write_text("\n".join(rows) + "\n")
                print(rows[-1], flush=True)
            finally:
                path.write_text(source)
        # Rebuild the restored model, then check the full suite again.
        if run("restored", "^TestLean") != 0:
            raise RuntimeError("restored baseline failed")
        (work / "results.tsv").write_text("\n".join(rows) + "\n")
        return 1 if any("SURVIVED" in r for r in rows) else 0
    finally:
        # Never leave source mutations or throwaway build output behind.
        shutil.rmtree(scratch)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.SubprocessError) as err:
        print(f"mutate-diff: {err}", file=sys.stderr)
        sys.exit(2)
