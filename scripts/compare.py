#!/usr/bin/env python3
# =============================================================================
# compare.py — compare two states of the crate
# =============================================================================
# Builds and runs the examples of two states of the crate, then compares all
# they print and every file they write, byte for byte (#273). A state is a
# tag, a branch or a commit; without HEAD, the second state is the working
# tree, uncommitted changes included.
#
# Usage:
#   scripts/compare.py examples BASE [HEAD] [--only NAME]...
#
#   --only NAME    compare this example alone; can be repeated
#
# Environment, passed on to run-examples.sh:
#   FEATURES   cargo features (default parallel,serde,vtk,sparse)
#   TIMEOUT    limit per example, in the format of timeout(1) (default 30m)
#
# How it runs:
#   - scripts/run-examples.sh, of the repository this script is in, builds and
#     runs the examples of both states;
#   - a commit is checked out in a temporary worktree of the repository;
#   - each state is built from scratch in a target of its own. With a shared
#     one, Cargo may rebuild nothing, and the comparison then holds whatever
#     the change;
#   - worktrees and targets are removed at the end, after an error or an
#     interruption too. A `kill -9` leaves them: `git worktree list` shows
#     them, `git worktree remove --force` removes them.
#
# What an identical example proves: the examples print rounded values, and
# draw them rounded. Each run also prints a `fingerprint:` line, a hash of the
# bits of its saved states and times (rsc/diagnostics/fingerprint.rs). An
# example whose two states print it is identical to the last bit. When one
# state only prints it (a commit older than the fingerprint), the line is left
# out and the report counts the example as compared on its printed digits.
#
# Range: from v0.10.0. Earlier commits have no versioned Cargo.lock (DT-067),
# so a difference could come from a dependency; they are refused.
#
# Output, under target/compare/<date>:
#   report.txt            the report, also printed
#   base/, head/          logs/ and files/<example>/ of each state
#
# Exits with 0 when every example present in both states is identical, 1 when
# one differs, fails or times out, 2 when a state cannot be built or there is
# nothing to compare, 128 plus the signal when interrupted.
#
# Python 3.10 or later, standard library only.
# =============================================================================

from __future__ import annotations

import argparse
import difflib
import os
import shutil
import signal
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import FrameType

ROOT = Path(__file__).resolve().parent.parent
RUN_EXAMPLES = ROOT / "scripts" / "run-examples.sh"

IDENTICAL, DIFFERENT, CANNOT_COMPARE = 0, 1, 2

FINGERPRINT = b"fingerprint: "
# Lines of a log difference shown in the report; the logs hold the rest.
SHOWN_LINES = 20


class CannotCompare(Exception):
    """A state cannot be resolved, checked out or built."""


# ── States ───────────────────────────────────────────────────────────────────


def git(*arguments: str) -> str:
    """Standard output of a git command run in the repository."""
    done = subprocess.run(
        ["git", "-C", str(ROOT), *arguments], capture_output=True, text=True
    )
    if done.returncode != 0:
        raise CannotCompare(f"git {' '.join(arguments)}: {done.stderr.strip()}")
    return done.stdout.strip()


@dataclass
class State:
    """One of the two sides of the comparison."""

    side: str  # "base" or "head": name of its directory
    commit: str | None  # None for the working tree
    label: str

    @classmethod
    def of_revision(cls, side: str, revision: str) -> State:
        try:
            commit = git("rev-parse", "--verify", "--end-of-options", revision + "^{commit}")
        except CannotCompare:
            raise CannotCompare(f"{revision}: no such commit, tag or branch") from None
        if not git("ls-tree", "--name-only", commit, "Cargo.lock"):
            raise CannotCompare(
                f"{revision}: no versioned Cargo.lock, a difference could come from a"
                " dependency (the range starts at v0.10.0)"
            )
        subject = git("log", "-1", "--format=%h %s", commit)
        return cls(side, commit, f"{revision} ({subject})")

    @classmethod
    def of_working_tree(cls, side: str) -> State:
        changes = len(git("status", "--porcelain").splitlines())
        described = f"{changes} uncommitted change(s)" if changes else "no uncommitted change"
        return cls(side, None, f"working tree ({git('log', '-1', '--format=%h %s')}; {described})")


@contextmanager
def source_tree(state: State, directory: Path) -> Iterator[Path]:
    """The sources of `state`; those of a commit in a temporary worktree."""
    if state.commit is None:
        yield ROOT
        return
    tree = directory / f"{state.side}-tree"
    try:
        git("worktree", "add", "--detach", str(tree), state.commit)
        yield tree
    finally:
        # Not through git(): the clean-up goes on after a failure.
        subprocess.run(
            ["git", "-C", str(ROOT), "worktree", "remove", "--force", str(tree)],
            capture_output=True,
        )
        shutil.rmtree(tree, ignore_errors=True)
        subprocess.run(["git", "-C", str(ROOT), "worktree", "prune"], capture_output=True)


def examples_of(tree: Path) -> set[str]:
    return {path.stem for path in (tree / "examples").glob("*.rs")}


# ── Runs ─────────────────────────────────────────────────────────────────────


def stop(process: subprocess.Popen[bytes]) -> None:
    """Stops a run and all it started, which share its process group."""
    for request in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, request)
        except ProcessLookupError:
            break
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            continue
    process.wait()


def run_examples(state: State, tree: Path, directory: Path, only: list[str]) -> dict[str, str]:
    """Builds and runs the examples of a state; the result of each by name."""
    output = directory / state.side
    target = directory / f"{state.side}-target"
    command = [str(RUN_EXAMPLES), "--source", str(tree), "--separate"]
    for name in only:
        command += ["--only", name]
    command.append(str(output))
    # A group of its own, for stop() to reach cargo and the example under way.
    process = subprocess.Popen(
        command,
        env={**os.environ, "CARGO_TARGET_DIR": str(target)},
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        code = process.wait()
    except BaseException:
        stop(process)
        raise
    finally:
        shutil.rmtree(target, ignore_errors=True)
    if code not in (0, 1):
        raise CannotCompare(f"{state.label}: the examples cannot be built or run")
    results = {}
    for line in (output / "logs" / "_summary.txt").read_text().splitlines():
        name, result, _duration = line.split()
        results[name] = result
    return results


# ── Comparison ───────────────────────────────────────────────────────────────


@dataclass
class Comparison:
    """What differs between the two runs of one example."""

    lines: list[str]
    to_the_last_bit: bool


def read_log(directory: Path, side: str, name: str) -> list[bytes]:
    log = directory / side / "logs" / f"{name}.log"
    return log.read_bytes().splitlines() if log.exists() else []


def files_of(directory: Path, side: str, name: str) -> dict[str, Path]:
    root = directory / side / "files" / name
    return {str(p.relative_to(root)): p for p in sorted(root.rglob("*")) if p.is_file()}


def compare_example(directory: Path, name: str) -> Comparison:
    base, head = (read_log(directory, side, name) for side in ("base", "head"))
    printed = [any(line.startswith(FINGERPRINT) for line in log) for log in (base, head)]
    if printed[0] != printed[1]:
        base, head = (
            [line for line in log if not line.startswith(FINGERPRINT)] for log in (base, head)
        )
    lines: list[str] = []
    if base != head:
        before, after = (
            [line.decode(errors="backslashreplace") for line in log] for log in (base, head)
        )
        difference = list(difflib.unified_diff(before, after, "base", "head", n=0, lineterm=""))
        lines += difference[:SHOWN_LINES]
        if len(difference) > SHOWN_LINES:
            lines.append(f"... {len(difference) - SHOWN_LINES} more line(s), see logs/{name}.log")
    base_files, head_files = (files_of(directory, side, name) for side in ("base", "head"))
    for path in sorted(base_files.keys() | head_files.keys()):
        if path not in head_files:
            lines.append(f"{path}: written by base only")
        elif path not in base_files:
            lines.append(f"{path}: written by head only")
        elif base_files[path].read_bytes() != head_files[path].read_bytes():
            lines.append(f"{path}: contents differ")
    return Comparison(lines, all(printed))


def report(
    directory: Path, states: list[State], results: list[dict[str, str]], notes: list[str]
) -> int:
    """Writes and prints the report; the exit code it leads to."""
    base, head = results
    lines = [f"base: {states[0].label}", f"head: {states[1].label}", *notes, ""]
    different = failed = rounded = 0
    both = sorted(base.keys() & head.keys())
    for name in both:
        comparison = compare_example(directory, name)
        verdict = "different" if comparison.lines else "identical"
        different += bool(comparison.lines)
        if (base[name], head[name]) != ("OK", "OK"):
            failed += 1
            verdict += f", base {base[name]}, head {head[name]}"
        if not comparison.to_the_last_bit:
            rounded += 1
            verdict += " (printed digits)"
        lines.append(f"{name:<36} {verdict}")
        lines += [f"    {line}" for line in comparison.lines]
    for side, alone in (("base", base.keys() - head.keys()), ("head", head.keys() - base.keys())):
        for name in sorted(alone):
            state = base if side == "base" else head
            failed += state[name] != "OK"
            lines.append(f"{name:<36} in {side} only, {state[name]}")
    lines += [
        "",
        f"{len(both)} example(s) in both states: {len(both) - different} identical,"
        f" {different} different; {failed} failed",
    ]
    if rounded:
        lines.append(
            f"{rounded} compared on their printed digits: no fingerprint in one state or in both"
        )
    text = "\n".join(lines) + "\n"
    (directory / "report.txt").write_text(text)
    print(f"\n{text}\nReport, logs and files in {directory}")
    if not both:
        print("No example is in both states: nothing was compared", file=sys.stderr)
        return CANNOT_COMPARE
    return DIFFERENT if different or failed else IDENTICAL


def compare_examples(arguments: argparse.Namespace) -> int:
    states = [
        State.of_revision("base", arguments.base),
        State.of_revision("head", arguments.head)
        if arguments.head
        else State.of_working_tree("head"),
    ]
    directory = ROOT / "target" / "compare" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    directory.mkdir(parents=True)
    with (
        source_tree(states[0], directory) as base_tree,
        source_tree(states[1], directory) as head_tree,
    ):
        trees = [base_tree, head_tree]
        available = [examples_of(tree) for tree in trees]
        for name in arguments.only:
            if name not in available[0] | available[1]:
                raise CannotCompare(f"{name}: no such example in either state")
        notes = []
        if len({(tree / "Cargo.lock").read_bytes() for tree in trees}) > 1:
            notes.append("Cargo.lock differs: a difference may come from a dependency")
        results: list[dict[str, str]] = []
        for state, tree, names in zip(states, trees, available):
            print(f"== {state.side}: {state.label}", flush=True)
            only = sorted(names.intersection(arguments.only))
            if arguments.only and not only:
                results.append({})
                continue
            results.append(run_examples(state, tree, directory, only))
    return report(directory, states, results, notes)


# ── Command line ─────────────────────────────────────────────────────────────


def interrupt(number: int, _frame: FrameType | None) -> None:
    # An exception, for the worktrees to be removed on the way out. Further
    # signals are ignored meanwhile.
    for handled in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(handled, signal.SIG_IGN)
    print("Interrupted, cleaning up", file=sys.stderr)
    raise SystemExit(128 + number)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare two states of the crate.")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    examples = commands.add_parser("examples", help="compare what the examples print and write")
    examples.add_argument("base", metavar="BASE", help="tag, branch or commit")
    examples.add_argument(
        "head", metavar="HEAD", nargs="?", help="tag, branch or commit (default: the working tree)"
    )
    examples.add_argument(
        "--only", metavar="NAME", action="append", default=[], help="compare this example alone"
    )
    arguments = parser.parse_args()
    for handled in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(handled, interrupt)
    try:
        return compare_examples(arguments)
    except CannotCompare as error:
        print(f"compare.py: {error}", file=sys.stderr)
        return CANNOT_COMPARE


if __name__ == "__main__":
    sys.exit(main())
