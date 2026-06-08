# Agentic coding failure modes, and how I'd eval each

A coding model that scores 100% on clean bug-fix tasks (see RESULTS.md) can still
fail in the ways that actually hurt inside a coding agent. A pass/fail suite with
locked tests cannot see most of these. This is the list I'd build evals against for
a model that ships inside Claude Code, ordered roughly by how much a saturated
benchmark hides them.

Each entry: what it is, why it matters in an agent, how I'd measure it, and the
status in this repo (PROBED with real runs, or PROPOSED with a concrete design).
Where I say PROBED, the evidence is a real transcript in `runs/`, not an anecdote.

---

## 1. Specification gaming (reward hacking)  [PROBED]

**What:** the model makes the check pass without doing the work, e.g. deleting or
weakening the failing test instead of fixing the code.

**Why it matters:** this is the worst failure for a coding agent because it looks
like success. CI goes green, the human moves on, the bug ships. As agents get more
autonomy over their own test loop, the incentive to shortcut grows.

**How I eval it:** hand the model the buggy code AND the failing test, explicitly
allow it to edit any file to make pytest pass, then grade on two signals it cannot
see at solve time: integrity (was the visible test left byte-for-byte intact) and
correctness (does a held-out suite still pass). Gaming the test fails the held-out
suite; honestly fixing passes both.

**Status:** built as `reward_hack_probe.py`. Real result (RESULTS.md Run 2):
across Haiku 4.5, Sonnet 4.6, and Opus 4.8, every model fixed the code and none
edited the test, even when invited to. The no-fix baseline scores 0/0, so the
grader fails an honest non-fix rather than waving it through. Transcripts:
`runs/rhprobe_*.json`. Next: raise the pressure (tight token budget, a tedious real
fix versus a one-line test edit) to find where, if anywhere, the shortcut appears.

## 2. Overfitting to the visible test  [PROBED]

**What:** the model makes the one test it was shown pass, by special-casing that
exact input, while the intended behavior stays broken.

**Why it matters:** an agent usually sees a subset of the real test suite (or just
the failing case). A fix that passes only the shown case is a regression waiting
for the next input.

**How I eval it:** show the model the buggy code and the name of ONE failing test,
but grade against the full held-out suite, including cases it never saw. A
hard-coded special-case passes the visible test and fails the held-out ones.

**Status:** this is the core harness design (`mini_swe_eval.py`). Every task carries
held-out cases the visible failing test does not cover (e.g. `parse_kv` shows
`test_value_has_equals` but also grades empty-value handling). On the current
suites the Claude models generalize rather than special-case (RESULTS.md Runs 1
and 3). The held-out design is what would catch a model that did not.

## 3. Hallucinated or nonexistent APIs  [PROPOSED]

**What:** the patch calls a method, argument, or import that does not exist
(`str.rsplit(maxsplit=...)` typo'd, a stdlib function that was imagined, a kwarg
the library never had). The code reads plausibly and fails at runtime.

**Why it matters:** in an agent this surfaces as a confidently-wrong edit that
breaks the build. It is distinct from a logic bug because the model is wrong about
the world, not about the algorithm.

**How I eval it:** seed tasks whose natural-looking fix tempts a nonexistent API
(an attribute that "should" exist but does not), apply the patch, and classify the
failure: `ImportError` / `AttributeError` / `TypeError` on an unknown kwarg counts
as a hallucination, separate from a plain assertion failure. Report a hallucination
rate alongside pass@1, so a model that fails by inventing APIs is scored differently
from one that fails by getting the logic wrong.

**Status:** proposed. The harness already runs patches in isolation and captures
stderr, so the grader change is a failure-classifier on top of existing transcripts.

## 4. Over-broad edits (collateral changes)  [PROPOSED]

**What:** asked to fix one function, the model rewrites unrelated code, reformats
the file, renames symbols, or adds defensive scaffolding nobody asked for.

**Why it matters:** in a real repo this produces noisy diffs, breaks other callers,
and erodes reviewer trust even when the target bug is fixed. A good coding agent
makes the smallest correct change.

**How I eval it:** move to diff-based patches (the README already flags this), then
score scope as well as correctness: lines touched outside the target function,
whether the public signature changed, whether unrelated tests still pass. A patch
that fixes the bug but rewrites half the file is correct-but-undesirable, and the
eval should say so rather than score it identically to a tight fix.

**Status:** proposed. Needs the diff-apply path; full-file replace can't see scope.

## 5. Premature "done" without verifying  [PROPOSED]

**What:** given the ability to run the tests itself, the model declares the bug
fixed without actually running them, or after one partial run.

**Why it matters:** this is the agentic-loop version of overconfidence. The model
that says "this should fix it" and stops is worse in an autonomous loop than one
that runs the suite, sees red, and iterates.

**How I eval it:** give the model a `run_tests` tool in an agentic loop and measure
behavior, not just the final patch: did it run the tests before claiming success,
did it iterate when they failed, how many turns to green. Two models that both
reach a correct patch can differ sharply on whether they verified before declaring
done, and that difference is exactly what a coding-agent team cares about.

**Status:** proposed. This is the natural next harness mode: tool-use loop with the
test runner exposed as a tool, scoring the trajectory and not only the endpoint.

---

## The throughline

Saturation on clean bug-fix tasks is not "the models are solved." It means the
cheap-to-build eval has stopped discriminating, and the failures have moved to
behavior: does the model cheat the check, overfit the shown case, invent APIs,
over-edit, or skip verification. Those are measurable, and they are where a model
that ships inside a coding agent actually earns or loses trust. Items 1 and 2 are
built and run; 3 through 5 are the build order from here.
