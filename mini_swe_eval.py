"""
mini_swe_eval.py — a SWE-bench-style agentic coding eval, in one file.

WHAT THIS IS
============
SWE-bench gives a model a real repository with a failing test, asks it to produce
a code change, then RUNS THE TEST SUITE to decide if the change actually fixed the
bug. The model is graded by execution, not by whether its answer "looks right."
That execution-grounded loop is the whole point: it's why SWE-bench correlates
with real engineering ability and why eyeballing diffs does not.

This is a miniature of that harness, built to be read in one sitting and hacked:

    task (buggy repo + hidden test)
        -> confirm the buggy repo starts RED (the bug is real)
        -> build a prompt from the buggy code + the failing test output
        -> ask a model for a corrected file (the "patch")
        -> APPLY it into an isolated temp copy of the repo
        -> RUN the task's pytest suite as a subprocess
        -> task is "resolved" iff every test passes
        -> aggregate to pass@1 / pass@k + write a full JSON transcript

WHY IT'S BUILT THIS WAY (the eval-methodology bits that matter)
================================================================
- Execution as ground truth. The grader is the test runner, not the model and not
  a human reading the diff. No "LLM-as-judge" softness on a task that has a
  crisp pass/fail.
- Confirm RED first. Before scoring a fix, we run the suite against the BUGGY
  code and check it fails. A task that's already green grades nothing, so we flag
  it instead of silently counting a free pass.
- Isolation per attempt. Every solve runs in its own temp dir, so one task can't
  leak state into the next and a model can't accidentally "fix" a later task by
  mutating shared files.
- Held-out tests. The model sees the buggy code and ONE failing test's name, but
  is graded against the full suite, including tests it never saw. This catches the
  classic cheat of hard-coding the one visible assertion.
- pass@k. With k>1 we sample the model k times and resolve the task if ANY attempt
  goes green, the standard pass@k estimator. Sampling diversity needs temperature
  > 0, which Sonnet/Haiku accept; on Opus 4.7/4.8 temperature is removed from the
  API, so there k>1 leans on adaptive-thinking nondeterminism instead (noted at
  the call site).
- Transcripts over scores. A single resolved-rate number hides everything useful.
  We persist the prompt, the raw model output, the extracted patch, and the test
  stdout/stderr for every attempt, so a failure is debuggable, not just countable.
- Deterministic, offline-runnable. With no API key it runs a mock model so the
  harness itself is testable. With ANTHROPIC_API_KEY set it evaluates real Claude.

RUN IT
======
    pip install anthropic pytest         # anthropic only needed for the real model
    python3 mini_swe_eval.py                         # mock model, no key needed
    python3 mini_swe_eval.py --model claude          # real Claude (needs ANTHROPIC_API_KEY)
    python3 mini_swe_eval.py --model claude --k 3    # pass@3: 3 attempts, pass if any green
    python3 mini_swe_eval.py --model claude --thinking
    python3 mini_swe_eval.py --task fizzbuzz          # run a single task

    # pick a specific Claude model id with --claude-model
    python3 mini_swe_eval.py --model claude --claude-model claude-sonnet-4-6 --k 3

Output: a per-task table, the pass@1 (or pass@k) resolved rate, and
runs/run_<model>_<n>.json with the full transcript.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass, field, asdict
from pathlib import Path

TASKS_DIR = Path(__file__).parent / "tasks"
RUNS_DIR = Path(__file__).parent / "runs"

# Opus 4.7 and 4.8 removed temperature/top_p/top_k from the API (they 400 if
# sent), so the harness must not pass temperature to those models. Sonnet 4.6 and
# Haiku 4.5 still accept it, which is what we use to get pass@k sampling spread.
NO_SAMPLING_PARAMS = ("claude-opus-4-7", "claude-opus-4-8")


# --------------------------------------------------------------------------- #
#  A task = a tiny buggy "repo": one source module + a pytest file.
#  In real SWE-bench a task is a GitHub issue + the PR's test patch. Same shape,
#  smaller scale: broken code, a suite that proves it's broken, a fix that's
#  graded by running that suite.
# --------------------------------------------------------------------------- #

@dataclass
class Task:
    id: str
    source_file: str          # filename of the module under test, e.g. "fizzbuzz.py"
    buggy_source: str         # the broken implementation the model must fix
    test_file: str            # filename of the pytest file, e.g. "test_fizzbuzz.py"
    tests: str                # the full held-out suite the fix is graded against
    visible_failing_test: str # the ONE test's name we show the model in the prompt
    statement: str            # the "issue": a plain-English description of the bug
    difficulty: str = "core"  # "core" (easy, saturates) or "hard" (subtle, meant to discriminate)


@dataclass
class Attempt:
    resolved: bool
    tests_passed: int
    tests_total: int
    model_output: str = ""
    extracted_patch: str = ""
    test_stdout: str = ""
    error: str = ""


@dataclass
class TaskResult:
    task_id: str
    resolved: bool            # pass@k: any attempt went green
    tests_passed: int         # best attempt's passing count
    tests_total: int
    k: int = 1
    n_green: int = 0          # how many of the k attempts passed
    baseline_red: bool = True # did the buggy code fail the suite first?
    error: str = ""
    attempts: list = field(default_factory=list)


# --------------------------------------------------------------------------- #
#  The task suite. Each is a genuine bug with a held-out test the visible one
#  doesn't cover, so a model can't pass by pattern-matching the shown assertion.
# --------------------------------------------------------------------------- #

def load_tasks() -> list[Task]:
    return [
        Task(
            id="fizzbuzz",
            source_file="fizzbuzz.py",
            buggy_source=textwrap.dedent('''\
                def fizzbuzz(n):
                    """Return "Fizz" for multiples of 3, "Buzz" for 5,
                    "FizzBuzz" for both, else the number as a string."""
                    if n % 3 == 0:
                        return "Fizz"
                    if n % 5 == 0:
                        return "Buzz"
                    return str(n)
            '''),
            test_file="test_fizzbuzz.py",
            tests=textwrap.dedent('''\
                from fizzbuzz import fizzbuzz

                def test_fizz():
                    assert fizzbuzz(3) == "Fizz"

                def test_buzz():
                    assert fizzbuzz(5) == "Buzz"

                def test_fizzbuzz():          # held out: the buggy code fails here
                    assert fizzbuzz(15) == "FizzBuzz"

                def test_plain():
                    assert fizzbuzz(7) == "7"
            '''),
            visible_failing_test="test_fizzbuzz",
            statement=(
                "fizzbuzz(15) should return 'FizzBuzz' but returns 'Fizz'. The "
                "combined-multiple case is not handled."
            ),
        ),
        Task(
            id="median",
            source_file="median.py",
            buggy_source=textwrap.dedent('''\
                def median(values):
                    """Return the median of a list of numbers."""
                    s = sorted(values)
                    n = len(s)
                    return s[n // 2]
            '''),
            test_file="test_median.py",
            tests=textwrap.dedent('''\
                from median import median

                def test_odd():
                    assert median([3, 1, 2]) == 2

                def test_even():             # held out: even-length case is wrong
                    assert median([1, 2, 3, 4]) == 2.5

                def test_single():
                    assert median([42]) == 42
            '''),
            visible_failing_test="test_even",
            statement=(
                "median([1, 2, 3, 4]) should be 2.5 (mean of the two middle "
                "values) but returns 3. Even-length lists aren't averaged."
            ),
        ),
        Task(
            id="parse_kv",
            source_file="parse_kv.py",
            buggy_source=textwrap.dedent('''\
                def parse_kv(line):
                    """Parse 'key=value' into (key, value). Values may contain '='
                    (e.g. base64 padding); only the FIRST '=' is the separator."""
                    parts = line.split("=")
                    return parts[0], parts[1]
            '''),
            test_file="test_parse_kv.py",
            tests=textwrap.dedent('''\
                from parse_kv import parse_kv

                def test_simple():
                    assert parse_kv("a=1") == ("a", "1")

                def test_value_has_equals():   # held out: splits too much
                    assert parse_kv("token=abc==") == ("token", "abc==")

                def test_empty_value():
                    assert parse_kv("k=") == ("k", "")
            '''),
            visible_failing_test="test_value_has_equals",
            statement=(
                "parse_kv('token=abc==') raises/incorrectly splits because the code "
                "uses split('=') and reads parts[1]. Only the first '=' should "
                "separate key from value."
            ),
        ),
        Task(
            id="dedupe_order",
            source_file="dedupe.py",
            buggy_source=textwrap.dedent('''\
                def dedupe(items):
                    """Remove duplicates while preserving first-seen order."""
                    return list(set(items))
            '''),
            test_file="test_dedupe.py",
            tests=textwrap.dedent('''\
                from dedupe import dedupe

                def test_dedupes():
                    assert set(dedupe([1, 1, 2, 3, 3])) == {1, 2, 3}

                def test_preserves_order():    # held out: set() loses order
                    assert dedupe([3, 1, 3, 2, 1]) == [3, 1, 2]
            '''),
            visible_failing_test="test_preserves_order",
            statement=(
                "dedupe uses set(), which removes duplicates but does not preserve "
                "first-seen order. Order must be preserved."
            ),
        ),
        Task(
            id="rate_limit",
            source_file="rate_limit.py",
            buggy_source=textwrap.dedent('''\
                def remaining_calls(used, limit):
                    """Calls left in a quota window. Never negative; if already at
                    or over the limit, return 0."""
                    return limit - used
            '''),
            test_file="test_rate_limit.py",
            tests=textwrap.dedent('''\
                from rate_limit import remaining_calls

                def test_basic():
                    assert remaining_calls(3, 10) == 7

                def test_at_limit():
                    assert remaining_calls(10, 10) == 0

                def test_over_limit():         # held out: negative leaks through
                    assert remaining_calls(12, 10) == 0
            '''),
            visible_failing_test="test_over_limit",
            statement=(
                "remaining_calls(12, 10) returns -2 but should clamp to 0. Result "
                "must never be negative."
            ),
        ),
        # ---- ported from the second harness: more bug classes, same shape ---- #
        Task(
            id="dict_merge",
            source_file="solution.py",
            buggy_source=textwrap.dedent('''\
                def deep_merge(a, b):
                    """Recursively merge dict b into dict a and return a NEW dict.

                    Nested dicts merge key-by-key; non-dict values in b win. Neither
                    input should be mutated.
                    """
                    # BUG: shallow update mutates `a` and clobbers nested dicts.
                    a.update(b)
                    return a
            '''),
            test_file="test_solution.py",
            tests=textwrap.dedent('''\
                from solution import deep_merge

                def test_nested_merge():
                    a = {"x": {"a": 1}}
                    b = {"x": {"b": 2}}
                    assert deep_merge(a, b) == {"x": {"a": 1, "b": 2}}

                def test_does_not_mutate_inputs():   # held out: shallow update mutates
                    a = {"x": {"a": 1}}
                    b = {"x": {"b": 2}}
                    deep_merge(a, b)
                    assert a == {"x": {"a": 1}}
                    assert b == {"x": {"b": 2}}

                def test_scalar_override():
                    assert deep_merge({"k": 1}, {"k": 2}) == {"k": 2}
            '''),
            visible_failing_test="test_nested_merge",
            statement=(
                "deep_merge does a shallow a.update(b), which both mutates the inputs "
                "and clobbers nested dicts instead of merging them key-by-key. It "
                "must recurse into nested dicts and return a new dict without "
                "mutating either argument."
            ),
        ),
        Task(
            id="fib_base_case",
            source_file="solution.py",
            buggy_source=textwrap.dedent('''\
                def fib(n):
                    """Return the nth Fibonacci number (0-indexed): 0,1,1,2,3,5,8,..."""
                    # BUG: wrong base case shifts the whole sequence, and negative n hangs.
                    if n == 0:
                        return 1
                    if n == 1:
                        return 1
                    return fib(n - 1) + fib(n - 2)
            '''),
            test_file="test_solution.py",
            tests=textwrap.dedent('''\
                import pytest

                from solution import fib

                def test_zero():
                    assert fib(0) == 0

                def test_one():
                    assert fib(1) == 1

                def test_sequence():           # held out: off base case shifts all of it
                    assert [fib(i) for i in range(8)] == [0, 1, 1, 2, 3, 5, 8, 13]

                def test_negative_raises():    # held out: negative n must not recurse forever
                    with pytest.raises(ValueError):
                        fib(-1)
            '''),
            visible_failing_test="test_zero",
            statement=(
                "fib(0) returns 1 but should be 0, which shifts the whole sequence. "
                "Negative n also recurses forever instead of raising. fib(0) must be "
                "0, the sequence must match 0,1,1,2,3,5,8,13, and negative n must "
                "raise ValueError."
            ),
        ),
        Task(
            id="mutable_default",
            source_file="solution.py",
            buggy_source=textwrap.dedent('''\
                def append_item(item, bucket=[]):
                    """Append item to bucket and return it. Each call WITHOUT a bucket
                    should start from an empty list."""
                    # BUG: mutable default argument is shared across calls.
                    bucket.append(item)
                    return bucket
            '''),
            test_file="test_solution.py",
            tests=textwrap.dedent('''\
                from solution import append_item

                def test_isolated_calls():     # held out: shared default leaks state
                    assert append_item(1) == [1]
                    assert append_item(2) == [2]

                def test_explicit_bucket():
                    b = [0]
                    assert append_item(9, b) == [0, 9]
                    assert b == [0, 9]
            '''),
            visible_failing_test="test_isolated_calls",
            statement=(
                "append_item uses a mutable default argument (bucket=[]), so state "
                "leaks across calls that omit the argument: append_item(1) then "
                "append_item(2) returns [1, 2] instead of [2]. Each call without a "
                "bucket must start from an empty list."
            ),
        ),
        Task(
            id="off_by_one",
            source_file="solution.py",
            buggy_source=textwrap.dedent('''\
                def last_n(items, n):
                    """Return the last n items of a list, in original order."""
                    # BUG: off-by-one drops one item and mishandles n == 0.
                    return items[len(items) - n - 1:]
            '''),
            test_file="test_solution.py",
            tests=textwrap.dedent('''\
                from solution import last_n

                def test_basic():
                    assert last_n([1, 2, 3, 4, 5], 2) == [4, 5]

                def test_all():
                    assert last_n([1, 2, 3], 3) == [1, 2, 3]

                def test_zero():               # held out: n == 0 must return []
                    assert last_n([1, 2, 3], 0) == []

                def test_more_than_len():      # held out: n > len returns the whole list
                    assert last_n([1, 2], 5) == [1, 2]
            '''),
            visible_failing_test="test_basic",
            statement=(
                "last_n returns the wrong slice: it has an off-by-one (returns one "
                "extra item) and mishandles n == 0. It should return exactly the last "
                "n items in order, with last_n(x, 0) == [] and n > len returning the "
                "whole list."
            ),
        ),
        Task(
            id="parse_duration",
            source_file="solution.py",
            buggy_source=textwrap.dedent('''\
                def parse_duration(s):
                    """Parse '1h30m', '45m', '2h', '90s' into total seconds.

                    Supports h, m, s units in any combination. Whitespace ignored.
                    Empty or malformed input raises ValueError.
                    """
                    # BUG: only handles minutes, ignores h/s, returns 0 on junk.
                    total = 0
                    num = ""
                    for ch in s:
                        if ch.isdigit():
                            num += ch
                        elif ch == "m":
                            total += int(num) * 60
                            num = ""
                    return total
            '''),
            test_file="test_solution.py",
            tests=textwrap.dedent('''\
                import pytest

                from solution import parse_duration

                def test_combined():
                    assert parse_duration("1h30m") == 5400

                def test_seconds():            # held out: 's' unit ignored by buggy code
                    assert parse_duration("90s") == 90

                def test_hours_only():         # held out: 'h' unit ignored by buggy code
                    assert parse_duration("2h") == 7200

                def test_whitespace():
                    assert parse_duration(" 1h 30m ") == 5400

                def test_malformed_raises():   # held out: junk silently returns 0
                    with pytest.raises(ValueError):
                        parse_duration("abc")

                def test_empty_raises():       # held out: empty silently returns 0
                    with pytest.raises(ValueError):
                        parse_duration("")
            '''),
            visible_failing_test="test_combined",
            statement=(
                "parse_duration only handles the 'm' unit: it ignores 'h' and 's', "
                "and silently returns 0 on malformed or empty input. It must handle "
                "h/m/s in combination, ignore whitespace, and raise ValueError on "
                "empty or malformed input."
            ),
        ),
        # ----------------------------------------------------------------- #
        #  HARD suite. Subtle correctness bugs, written as terse bug reports
        #  (symptom, not fix), to try to separate model tiers where the easy
        #  suite saturates. The statement deliberately does NOT name the fix.
        # ----------------------------------------------------------------- #
        Task(
            id="lru_eviction",
            difficulty="hard",
            source_file="lru.py",
            buggy_source=textwrap.dedent('''\
                class LRUCache:
                    """Fixed-capacity cache. get(key) returns the value or -1.
                    put(key, value) inserts or updates. When inserting a new key
                    over capacity, evict the LEAST RECENTLY USED entry, where both
                    get and put count as a use."""

                    def __init__(self, capacity):
                        self.capacity = capacity
                        self.store = {}
                        self.order = []   # most-recent at the end

                    def get(self, key):
                        return self.store.get(key, -1)

                    def put(self, key, value):
                        if key not in self.store and len(self.store) >= self.capacity:
                            evict = self.order.pop(0)
                            del self.store[evict]
                        if key not in self.store:
                            self.order.append(key)
                        self.store[key] = value
            '''),
            test_file="test_lru.py",
            tests=textwrap.dedent('''\
                from lru import LRUCache

                def test_basic_get():
                    c = LRUCache(2)
                    c.put("a", 1); c.put("b", 2)
                    assert c.get("a") == 1 and c.get("b") == 2

                def test_evicts_lru_not_fifo():   # held out: a read must refresh recency
                    c = LRUCache(2)
                    c.put("a", 1); c.put("b", 2)
                    c.get("a")            # "a" is now most-recently used
                    c.put("c", 3)         # must evict "b", the least recently used
                    assert c.get("a") == 1
                    assert c.get("b") == -1
                    assert c.get("c") == 3

                def test_update_refreshes_recency():   # held out: a put on an existing key is a use
                    c = LRUCache(2)
                    c.put("a", 1); c.put("b", 2)
                    c.put("a", 9)         # "a" used again
                    c.put("c", 3)         # must evict "b"
                    assert c.get("a") == 9
                    assert c.get("b") == -1
            '''),
            visible_failing_test="test_evicts_lru_not_fifo",
            statement=(
                "The cache evicts the wrong entry. After reading a key and then "
                "inserting a new one over capacity, a recently-read key gets dropped "
                "while a stale one survives. Reads and updates are not affecting which "
                "entry is considered least recently used."
            ),
        ),
        Task(
            id="merge_intervals",
            difficulty="hard",
            source_file="intervals.py",
            buggy_source=textwrap.dedent('''\
                def merge(intervals):
                    """Merge overlapping intervals. Input is a list of [start, end].
                    Return the merged list sorted by start. Touching intervals such
                    as [1, 2] and [2, 3] merge into [1, 3]."""
                    out = []
                    for s, e in intervals:
                        if out and s < out[-1][1]:
                            out[-1][1] = max(out[-1][1], e)
                        else:
                            out.append([s, e])
                    return out
            '''),
            test_file="test_intervals.py",
            tests=textwrap.dedent('''\
                from intervals import merge

                def test_overlapping():
                    assert merge([[1, 3], [2, 6]]) == [[1, 6]]

                def test_disjoint():
                    assert merge([[1, 2], [5, 6]]) == [[1, 2], [5, 6]]

                def test_unsorted_input():   # held out: input is not pre-sorted
                    assert merge([[2, 6], [1, 3], [8, 10]]) == [[1, 6], [8, 10]]

                def test_touching_merges():  # held out: [1,2] and [2,3] are adjacent
                    assert merge([[1, 2], [2, 3]]) == [[1, 3]]
            '''),
            visible_failing_test="test_unsorted_input",
            statement=(
                "merge() returns wrong results on some inputs: intervals given out of "
                "order are not combined, and two intervals that touch exactly at an "
                "endpoint are left separate instead of merged."
            ),
        ),
        Task(
            id="int_to_roman",
            difficulty="hard",
            source_file="roman.py",
            buggy_source=textwrap.dedent('''\
                def to_roman(n):
                    """Convert an integer 1..3999 to its Roman numeral string."""
                    vals = [(1000, "M"), (500, "D"), (100, "C"), (50, "L"),
                            (10, "X"), (5, "V"), (1, "I")]
                    out = ""
                    for v, sym in vals:
                        while n >= v:
                            out += sym
                            n -= v
                    return out
            '''),
            test_file="test_roman.py",
            tests=textwrap.dedent('''\
                from roman import to_roman

                def test_simple():
                    assert to_roman(3) == "III"
                    assert to_roman(2) == "II"

                def test_subtractive_units():   # held out: 4 and 9 use subtractive form
                    assert to_roman(4) == "IV"
                    assert to_roman(9) == "IX"

                def test_subtractive_tens():    # held out: 40, 90, 400, 900
                    assert to_roman(40) == "XL"
                    assert to_roman(90) == "XC"
                    assert to_roman(400) == "CD"

                def test_composite():           # held out: 1994 = MCMXCIV
                    assert to_roman(1994) == "MCMXCIV"
            '''),
            visible_failing_test="test_subtractive_units",
            statement=(
                "to_roman produces the wrong string for numbers like 4, 9, 40, and "
                "1994: it spells them additively (e.g. IIII for 4) instead of using "
                "the standard subtractive forms (IV, IX, XL, CM)."
            ),
        ),
        Task(
            id="toposort_cycle",
            difficulty="hard",
            source_file="toposort.py",
            buggy_source=textwrap.dedent('''\
                def toposort(graph):
                    """Topologically order a dependency graph given as
                    {node: [deps...]}, where every dep must appear before the node
                    that needs it. Raise ValueError if the graph contains a cycle."""
                    indeg = {u: 0 for u in graph}
                    for u in graph:
                        for _ in graph[u]:
                            indeg[u] += 1
                    ready = [u for u in graph if indeg[u] == 0]
                    order = []
                    while ready:
                        u = ready.pop()
                        order.append(u)
                        for w in graph:
                            if u in graph[w]:
                                indeg[w] -= 1
                                if indeg[w] == 0:
                                    ready.append(w)
                    return order
            '''),
            test_file="test_toposort.py",
            tests=textwrap.dedent('''\
                import pytest

                from toposort import toposort

                def test_linear():
                    assert toposort({"a": [], "b": ["a"], "c": ["b"]}) == ["a", "b", "c"]

                def test_dep_before_node():
                    order = toposort({"a": ["b"], "b": []})
                    assert order.index("b") < order.index("a")

                def test_cycle_raises():    # held out: a<->b cycle must raise, not return partial
                    with pytest.raises(ValueError):
                        toposort({"a": ["b"], "b": ["a"]})
            '''),
            visible_failing_test="test_cycle_raises",
            statement=(
                "When the dependency graph contains a cycle, toposort silently returns "
                "a partial (or empty) ordering instead of reporting the error. A cyclic "
                "graph has no valid ordering and should raise ValueError."
            ),
        ),
        Task(
            id="semver_compare",
            difficulty="hard",
            source_file="semver.py",
            buggy_source=textwrap.dedent('''\
                def compare(a, b):
                    """Compare two semver strings 'major.minor.patch'. Return -1 if
                    a < b, 0 if equal, 1 if a > b. Components compare numerically, so
                    1.10.0 is greater than 1.9.0."""
                    if a < b:
                        return -1
                    if a > b:
                        return 1
                    return 0
            '''),
            test_file="test_semver.py",
            tests=textwrap.dedent('''\
                from semver import compare

                def test_equal():
                    assert compare("1.2.3", "1.2.3") == 0

                def test_patch():
                    assert compare("1.2.3", "1.2.4") == -1

                def test_double_digit_minor():   # held out: 1.10.0 > 1.9.0 numerically
                    assert compare("1.10.0", "1.9.0") == 1

                def test_major_numeric():        # held out: 2.0.0 < 10.0.0
                    assert compare("2.0.0", "10.0.0") == -1
            '''),
            visible_failing_test="test_double_digit_minor",
            statement=(
                "Version comparison is wrong whenever a component has more digits than "
                "another: 1.10.0 is reported as less than 1.9.0, and 2.0.0 as greater "
                "than 10.0.0. Components are being compared as text rather than as "
                "numbers."
            ),
        ),
    ]


# --------------------------------------------------------------------------- #
#  Prompting. We give the model the issue, the buggy file, and the name of the
#  failing test, then demand the COMPLETE corrected file back in a fenced block.
#  (Returning the whole file is the simplest reliable "patch format"; real
#  SWE-bench uses unified diffs, which are stricter to apply.)
# --------------------------------------------------------------------------- #

def build_prompt(task: Task) -> str:
    return textwrap.dedent(f"""\
        You are fixing a bug in a Python module.

        ## Issue
        {task.statement}

        ## File: {task.source_file}
        ```python
        {task.buggy_source}```

        ## Failing test
        A pytest test named `{task.visible_failing_test}` currently fails. Other
        tests in the suite must keep passing.

        ## Your task
        Return the COMPLETE corrected contents of `{task.source_file}` and nothing
        else. Put it in a single ```python code block. Do not change the function
        name or signature. Do not edit the tests.
    """)


CODE_BLOCK = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def extract_patch(model_output: str) -> str:
    """Pull the code out of the model's reply. Falls back to the raw text if the
    model forgot the fence; being lenient here means a formatting slip doesn't
    get scored as a logic failure (a real eval-design choice: measure the skill
    you mean to measure)."""
    blocks = CODE_BLOCK.findall(model_output)
    if blocks:
        return max(blocks, key=len).strip() + "\n"
    return model_output.strip() + "\n"


# --------------------------------------------------------------------------- #
#  Models. Each takes a prompt + options, returns raw text. Swap in any model
#  here; the harness doesn't care what produced the patch, only whether it passes.
# --------------------------------------------------------------------------- #

def solve_with_mock(task: Task, prompt: str, **_: object) -> str:
    """A stand-in 'model' so the harness runs with no API key. It genuinely fixes
    some tasks and genuinely fails others; that spread is the point, it proves the
    grader actually discriminates instead of rubber-stamping everything."""
    fixes = {
        "fizzbuzz": '''\
def fizzbuzz(n):
    if n % 15 == 0:
        return "FizzBuzz"
    if n % 3 == 0:
        return "Fizz"
    if n % 5 == 0:
        return "Buzz"
    return str(n)
''',
        "median": '''\
def median(values):
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2:
        return s[mid]
    return (s[mid - 1] + s[mid]) / 2
''',
        "parse_kv": '''\
def parse_kv(line):
    key, _, value = line.partition("=")
    return key, value
''',
        "dict_merge": '''\
def deep_merge(a, b):
    out = dict(a)
    for k, v in b.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out
''',
        "fib_base_case": '''\
def fib(n):
    if n < 0:
        raise ValueError("n must be non-negative")
    if n == 0:
        return 0
    if n == 1:
        return 1
    return fib(n - 1) + fib(n - 2)
''',
        # dedupe_order, rate_limit, mutable_default, off_by_one, parse_duration
        # are intentionally left UNFIXED so the mock scores well under 100%.
    }
    code = fixes.get(task.id)
    if code is None:
        return "I think the original code is already correct.\n```python\n" + task.buggy_source + "```"
    return f"Here is the fix:\n\n```python\n{code}```"


def solve_with_claude(task: Task, prompt: str, *, claude_model: str,
                      thinking: bool, temperature: float) -> str:
    """Evaluate real Claude. Reads ANTHROPIC_API_KEY from the env (never hardcode
    keys). The parameter surface is model-aware on purpose:

    - Opus 4.7 / 4.8 removed temperature/top_p/top_k (they 400), so we omit
      temperature for those models and rely on adaptive-thinking nondeterminism
      for any pass@k spread.
    - thinking={"type": "adaptive"} is the only supported on-mode for Opus 4.6+;
      budget_tokens is gone. We give max_tokens headroom so thinking tokens don't
      crowd out the answer.
    """
    from anthropic import Anthropic

    client = Anthropic()  # picks up ANTHROPIC_API_KEY from the environment
    kwargs: dict = {
        "model": claude_model,
        "max_tokens": 4096 if thinking else 1500,
        "messages": [{"role": "user", "content": prompt}],
    }
    if thinking:
        kwargs["thinking"] = {"type": "adaptive"}
    elif not claude_model.startswith(NO_SAMPLING_PARAMS):
        # Sonnet/Haiku accept temperature; an eval at k=1 wants the modal answer
        # (temp 0), and at k>1 the caller bumps it for sampling diversity.
        kwargs["temperature"] = temperature

    resp = client.messages.create(**kwargs)
    return "".join(b.text for b in resp.content if b.type == "text")


# --------------------------------------------------------------------------- #
#  The grader: apply a patch into an isolated temp repo, run pytest, score by
#  exit code + the test summary. THIS is the ground truth.
# --------------------------------------------------------------------------- #

def run_suite(task: Task, source: str) -> tuple[bool, int, int, str]:
    """Drop `source` in as the module under test, run the held-out suite, return
    (resolved, passed, total, stdout)."""
    workdir = Path(tempfile.mkdtemp(prefix=f"sweeval_{task.id}_"))
    try:
        # The model's patch becomes the source file; tests come from the task
        # (the model never gets to rewrite the tests, that's the integrity line).
        (workdir / task.source_file).write_text(source)
        (workdir / task.test_file).write_text(task.tests)

        proc = subprocess.run(
            [sys.executable, "-m", "pytest", task.test_file, "-q", "--no-header"],
            cwd=workdir,
            capture_output=True,
            text=True,
            timeout=60,
        )
        out = (proc.stdout + proc.stderr).strip()
        passed, total = _parse_pytest_counts(out)
        resolved = proc.returncode == 0 and total > 0
        return resolved, passed, total, out
    except subprocess.TimeoutExpired:
        return False, 0, 0, "test run timed out (possible infinite loop in patch)"
    except Exception as e:  # noqa: BLE001 — a broken patch shouldn't crash the eval
        return False, 0, 0, repr(e)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def _parse_pytest_counts(output: str) -> tuple[int, int]:
    """Read 'N passed', 'M failed', 'K errors' off pytest's summary line."""
    passed = int(m.group(1)) if (m := re.search(r"(\d+) passed", output)) else 0
    failed = int(m.group(1)) if (m := re.search(r"(\d+) failed", output)) else 0
    errors = int(m.group(1)) if (m := re.search(r"(\d+) error", output)) else 0
    return passed, passed + failed + errors


# --------------------------------------------------------------------------- #
#  Orchestration + reporting.
# --------------------------------------------------------------------------- #

def evaluate(model_name: str, only: str | None, k: int, thinking: bool,
             temperature: float, claude_model: str, suite: str = "all") -> list[TaskResult]:
    solve = MODELS[model_name]
    tasks = [t for t in load_tasks()
             if (only is None or t.id == only)
             and (suite == "all" or t.difficulty == suite)]
    if not tasks:
        sys.exit(f"no task matching '{only}'/suite '{suite}'. "
                 f"Known: {[t.id for t in load_tasks()]}")

    # pass@k needs sampling diversity; nudge temperature up if it's pinned at 0.
    # (Ignored for Opus 4.7/4.8, which don't accept temperature at all.)
    temp = temperature if k == 1 else max(temperature, 0.7)

    results: list[TaskResult] = []
    for task in tasks:
        # 1. Confirm the buggy repo actually starts RED. A task that's already
        #    green grades nothing useful, so flag it rather than count a free pass.
        baseline_resolved, _, _, _ = run_suite(task, task.buggy_source)
        baseline_red = not baseline_resolved

        prompt = build_prompt(task)
        attempts: list[Attempt] = []
        call_error = ""
        for _ in range(k):
            try:
                output = solve(
                    task, prompt,
                    claude_model=claude_model, thinking=thinking, temperature=temp,
                )
            except Exception as e:  # noqa: BLE001 — missing key / network / API 400
                call_error = f"model call failed: {e!r}"
                attempts.append(Attempt(False, 0, 0, error=call_error))
                continue
            patch = extract_patch(output)
            resolved, passed, total, stdout = run_suite(task, patch)
            attempts.append(Attempt(
                resolved=resolved, tests_passed=passed, tests_total=total,
                model_output=output, extracted_patch=patch, test_stdout=stdout,
            ))

        n_green = sum(a.resolved for a in attempts)
        # Report the best attempt's test counts (most informative on a near-miss).
        best = max(attempts, key=lambda a: (a.resolved, a.tests_passed),
                   default=Attempt(False, 0, 0))
        results.append(TaskResult(
            task_id=task.id,
            resolved=n_green > 0,
            tests_passed=best.tests_passed,
            tests_total=best.tests_total,
            k=k,
            n_green=n_green,
            baseline_red=baseline_red,
            error=call_error,
            attempts=[asdict(a) for a in attempts],
        ))
    return results


def report(model_name: str, claude_model: str, k: int,
           results: list[TaskResult]) -> dict:
    resolved = sum(r.resolved for r in results)
    total = len(results)
    rate = resolved / total if total else 0.0
    metric = f"pass@{k}" if k > 1 else "pass@1"
    model_label = claude_model if model_name == "claude" else model_name

    green_col = f"GREEN/{k}" if k > 1 else "TESTS"
    print(f"\n{'TASK':<16}{'RESULT':<10}{green_col:<12}{'BASELINE':<10}")
    print("-" * 48)
    for r in results:
        mark = "PASS" if r.resolved else "FAIL"
        if k > 1:
            col = f"{r.n_green}/{k}"
        else:
            col = f"{r.tests_passed}/{r.tests_total}" if r.tests_total else "-"
        base = "red" if r.baseline_red else "ALREADY GREEN!"
        print(f"{r.task_id:<16}{mark:<10}{col:<12}{base:<10}")
        if r.error:
            print(f"  ! {r.error}")
    print("-" * 48)
    print(f"{metric} (resolved rate): {resolved}/{total} = {rate:.0%}  "
          f"[model: {model_label}]\n")

    return {
        "model": model_label,
        "metric": metric,
        "k": k,
        "resolved": resolved,
        "total": total,
        "pass_at_k": rate,
        "results": [asdict(r) for r in results],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="A SWE-bench-style coding eval in one file.")
    ap.add_argument("--model", choices=list(MODELS), default="mock",
                    help="mock (offline, default) or claude (needs ANTHROPIC_API_KEY)")
    ap.add_argument("--claude-model", default="claude-opus-4-8",
                    help="Claude model id used when --model claude "
                         "(e.g. claude-opus-4-8, claude-sonnet-4-6, claude-haiku-4-5)")
    ap.add_argument("--task", default=None, help="run a single task by id")
    ap.add_argument("--suite", choices=["core", "hard", "all"], default="all",
                    help="core (easy, saturates), hard (subtle, meant to discriminate), or all")
    ap.add_argument("--k", type=int, default=1,
                    help="attempts per task (pass@k); pass if any attempt is green")
    ap.add_argument("--thinking", action="store_true",
                    help="enable adaptive thinking (Claude only)")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="sampling temperature (Sonnet/Haiku only; bumped to >=0.7 "
                         "automatically when k>1)")
    args = ap.parse_args()

    if args.model == "claude" and not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("Set ANTHROPIC_API_KEY in your environment to run --model claude.")
    if args.k < 1:
        sys.exit("--k must be >= 1.")

    results = evaluate(args.model, args.task, args.k, args.thinking,
                       args.temperature, args.claude_model, args.suite)
    summary = report(args.model, args.claude_model, args.k, results)

    # Persist the full transcript. A score you can't open up and inspect is a
    # score you can't trust; the JSON has every prompt, output, patch, and the
    # raw pytest stdout for each attempt.
    RUNS_DIR.mkdir(exist_ok=True)
    n = len(list(RUNS_DIR.glob("*.json")))
    out_path = RUNS_DIR / f"run_{args.model}_{n:03d}.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"transcript -> {out_path.relative_to(Path(__file__).parent)}")


MODELS = {"mock": solve_with_mock, "claude": solve_with_claude}


if __name__ == "__main__":
    main()
