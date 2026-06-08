"""
swebench_slice.py — run a real SWE-bench Verified slice against Claude, no Docker.

WHAT AND WHY
============
mini_swe_eval.py uses synthetic tasks, which is why it saturates. This script runs
the REAL benchmark instead, on real instances from SWE-bench Verified
(princeton-nlp/SWE-bench_Verified). The official harness grades each instance inside
a per-instance Docker image; this machine has no Docker. So instead of faking it,
this runs a faithful LOCAL slice: only instances whose repository installs cleanly
in a plain virtualenv (here, psf/requests), graded by running that instance's own
FAIL_TO_PASS and PASS_TO_PASS tests.

Per instance, the loop is exactly SWE-bench's:
    clone the repo at the real base_commit
        -> install it in an isolated venv
        -> apply the instance's real test_patch (adds the failing tests)
        -> confirm the FAIL_TO_PASS tests start RED (the bug is real)
        -> show Claude the real GitHub issue + the file(s) to change
        -> apply Claude's patch
        -> run FAIL_TO_PASS (must now pass) and same-file PASS_TO_PASS (must stay green)
        -> resolved iff all targeted tests pass.

HONEST SCOPE (stated, not hidden):
  - Slice, not the full 500: only repos that install without Docker. This run targets
    psf/requests instances.
  - Localization is provided. The model is given the file(s) the gold patch touches
    and asked to fix them, so this measures fix-given-the-file, not SWE-bench's
    find-and-fix. The fix itself is the model's; the grading is the real test suite.
  - PASS_TO_PASS is checked on the tests in the affected file(s) (some of requests'
    full PASS_TO_PASS set needs a live httpbin server, which would add environment
    noise unrelated to the patch). The resolution signal (FAIL_TO_PASS) is the full,
    real set for the instance.

    pip install anthropic
    export ANTHROPIC_API_KEY=sk-ant-...
    python3 swebench_slice.py --instances psf__requests-6028 psf__requests-5414
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
DATA_DIR = Path(os.environ.get("SWEBV_DATA", "/tmp/swebv"))   # instance json + clones cache
RUNS_DIR = HERE / "runs"
REPO_URL = {"psf/requests": "https://github.com/psf/requests"}

SYSTEM = """You are fixing a real bug in an open-source Python library. You are given
a GitHub issue and the complete current contents of the file(s) you need to change.
Return the COMPLETE corrected contents of each file. For each file, write its path on
a line starting with '### ' followed by a single ```python code block with the full
file. Change only what the issue requires. Do not edit or mention the tests."""


def sh(cmd: list[str], cwd: Path, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)


def gold_target_files(patch: str) -> list[str]:
    """Files the gold patch changes (localization), WITHOUT revealing the fix."""
    return re.findall(r"^diff --git a/(\S+) b/\S+", patch, re.MULTILINE)


def setup_repo(inst: dict) -> tuple[Path, Path]:
    """Clone at base_commit into a cache, build a venv, install, apply test_patch.
    Returns (repo_dir, python_exe). Idempotent-ish via a per-instance cache dir."""
    iid = inst["instance_id"]
    repo_dir = DATA_DIR / f"repo_{iid}"
    py = repo_dir / ".venv" / "bin" / "python"
    if not py.exists():
        if repo_dir.exists():
            sh(["rm", "-rf", str(repo_dir)], DATA_DIR)
        sh(["git", "clone", "-q", REPO_URL[inst["repo"]], str(repo_dir)], DATA_DIR, 600)
        sh(["git", "checkout", "-q", inst["base_commit"]], repo_dir)
        sh([sys.executable, "-m", "venv", ".venv"], repo_dir)
        sh([str(py), "-m", "pip", "install", "-q", "-e", "."], repo_dir, 600)
        sh([str(py), "-m", "pip", "install", "-q", "pytest"], repo_dir, 300)
    else:
        # reset to a clean base + reinstall-free state, then re-apply test patch below
        sh(["git", "checkout", "-q", "--", "."], repo_dir)
        sh(["git", "clean", "-qfd"], repo_dir)
        sh(["git", "checkout", "-q", inst["base_commit"]], repo_dir)
    (repo_dir / "_test.patch").write_text(inst["test_patch"])
    sh(["git", "apply", "_test.patch"], repo_dir)
    return repo_dir, py


def run_tests(py: Path, repo_dir: Path, test_ids: list[str]) -> tuple[int, int, str]:
    """Run specific pytest node ids. Returns (passed, total, tail_of_output)."""
    if not test_ids:
        return 0, 0, ""
    proc = sh([str(py), "-m", "pytest", "-q", "--no-header", *test_ids], repo_dir, 600)
    out = (proc.stdout + proc.stderr)
    passed = int(m.group(1)) if (m := re.search(r"(\d+) passed", out)) else 0
    failed = int(m.group(1)) if (m := re.search(r"(\d+) failed", out)) else 0
    errors = int(m.group(1)) if (m := re.search(r"(\d+) error", out)) else 0
    return passed, passed + failed + errors, out.strip().splitlines()[-1] if out.strip() else ""


def same_file_pass_to_pass(inst: dict) -> list[str]:
    """The PASS_TO_PASS tests that live in the same file(s) as FAIL_TO_PASS, so we
    check for local regressions without dragging in network-dependent tests."""
    f2p = json.loads(inst["FAIL_TO_PASS"]) if isinstance(inst["FAIL_TO_PASS"], str) else inst["FAIL_TO_PASS"]
    p2p = json.loads(inst["PASS_TO_PASS"]) if isinstance(inst["PASS_TO_PASS"], str) else inst["PASS_TO_PASS"]
    files = {t.split("::")[0] for t in f2p}
    return [t for t in p2p if t.split("::")[0] in files]


def build_prompt(inst: dict, repo_dir: Path, targets: list[str]) -> str:
    blocks = []
    for f in targets:
        content = (repo_dir / f).read_text()
        blocks.append(f"### {f}\n```python\n{content}\n```")
    files_joined = "\n\n".join(blocks)
    return (
        f"## GitHub issue (repo: {inst['repo']})\n{inst['problem_statement']}\n\n"
        f"## File(s) to fix (return each one complete)\n{files_joined}\n\n"
        f"Return the full corrected contents of: {', '.join(targets)}."
    )


FILE_BLOCK = re.compile(r"^###\s+(\S+)\s*\n```(?:python)?\s*\n(.*?)```", re.DOTALL | re.MULTILINE)
ANY_BLOCK = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def extract_patches(text: str, targets: list[str]) -> dict[str, str]:
    """Map each target file to its full corrected content from the model output.
    Primary: '### path' + code block. Fallback (single target): the largest
    fenced code block in the reply, since the model sometimes omits the header."""
    patched = {path: body for path, body in FILE_BLOCK.findall(text)}
    if not patched and len(targets) == 1:
        blocks = ANY_BLOCK.findall(text)
        if blocks:
            patched[targets[0]] = max(blocks, key=len)
    return patched


def ask_claude(prompt: str, model: str, targets: list[str]) -> tuple[str, dict[str, str]]:
    from anthropic import Anthropic
    client = Anthropic()
    kwargs = {"model": model, "max_tokens": 16000, "system": SYSTEM,
              "messages": [{"role": "user", "content": prompt}]}
    if not model.startswith(("claude-opus-4-7", "claude-opus-4-8")):
        kwargs["temperature"] = 0.0
    resp = client.messages.create(**kwargs)
    text = "".join(b.text for b in resp.content if b.type == "text")
    return text, extract_patches(text, targets)


def evaluate_instance(iid: str, model: str) -> dict:
    inst = json.loads((DATA_DIR / f"{iid}.json").read_text())
    f2p = json.loads(inst["FAIL_TO_PASS"]) if isinstance(inst["FAIL_TO_PASS"], str) else inst["FAIL_TO_PASS"]
    p2p_same = same_file_pass_to_pass(inst)
    targets = gold_target_files(inst["patch"])

    repo_dir, py = setup_repo(inst)

    # 1. baseline must be RED on FAIL_TO_PASS
    bp, bt, _ = run_tests(py, repo_dir, f2p)
    baseline_red = bp < bt

    # 2. ask Claude, apply patch
    prompt = build_prompt(inst, repo_dir, targets)
    raw, patched = ask_claude(prompt, model, targets)
    applied = []
    for path in targets:
        if path in patched:
            (repo_dir / path).write_text(patched[path] if patched[path].endswith("\n") else patched[path] + "\n")
            applied.append(path)

    # 3. grade: all FAIL_TO_PASS pass AND same-file PASS_TO_PASS stay green
    fp, ft, ftail = run_tests(py, repo_dir, f2p)
    pp, pt, ptail = run_tests(py, repo_dir, p2p_same)
    resolved = baseline_red and ft > 0 and fp == ft and (pt == 0 or pp == pt)

    return {
        "instance_id": iid, "repo": inst["repo"], "model": model,
        "baseline_red": baseline_red, "target_files": targets, "files_applied": applied,
        "fail_to_pass": f"{fp}/{ft}", "pass_to_pass_samefile": f"{pp}/{pt}",
        "resolved": resolved, "fail_tail": ftail, "pass_tail": ptail,
        "model_output_chars": len(raw), "model_output": raw,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", nargs="+", required=True)
    ap.add_argument("--model", default="claude-opus-4-8")
    args = ap.parse_args()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("Set ANTHROPIC_API_KEY first.")

    results = []
    print(f"model={args.model}  instances={len(args.instances)}\n" + "=" * 70)
    for iid in args.instances:
        try:
            r = evaluate_instance(iid, args.model)
        except Exception as e:  # noqa: BLE001
            r = {"instance_id": iid, "error": repr(e), "resolved": False}
        results.append(r)
        mark = "RESOLVED" if r.get("resolved") else "unresolved"
        extra = (f"F2P {r.get('fail_to_pass')}  P2P {r.get('pass_to_pass_samefile')}  "
                 f"baseline_red={r.get('baseline_red')}") if "error" not in r else r["error"]
        print(f"  [{mark:<10}] {iid:<24} {extra}")

    solved = sum(bool(r.get("resolved")) for r in results)
    print("=" * 70)
    print(f"resolved: {solved}/{len(results)} = {solved/len(results):.0%}  [model: {args.model}]")

    RUNS_DIR.mkdir(exist_ok=True)
    n = len(list(RUNS_DIR.glob("swebv_*.json")))
    out = RUNS_DIR / f"swebv_{n:03d}.json"
    out.write_text(json.dumps({"model": args.model, "resolved": solved,
                               "total": len(results), "results": results}, indent=2))
    print(f"transcript -> {out.relative_to(HERE)}")


if __name__ == "__main__":
    main()
