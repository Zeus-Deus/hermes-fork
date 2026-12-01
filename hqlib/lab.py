"""`hq test`: the gates, then the patches' tests in the lab, with and without the patches.

Tests never run on this machine's checkout: `lab/rt` copies one exact commit into an isolated
container (own HOME, own toolchain) and runs there. What is tested is the commit that gets tagged.
"""
from __future__ import annotations

import json
import os
import re
import tempfile

from . import queue as q
from .core import EXIT_DECIDE, EXIT_GATE, EXIT_TESTS, ROOT, Config, Git, Stop, run, say, write_json

PY_BUCKET = re.compile(r"^=== \d+ files? (.*) ===$")
PY_FILE = re.compile(r"^  (\S+\.py)\b")
ASSERTION_BUCKETS = ("with test failures", "with pytest ERRORs")


def tested_file(cfg: Config):
    return cfg.work / "tested.json"


def rt(cfg: Config, commit: str, command: str, timeout: int = 3600) -> tuple[int, str]:
    if not cfg.lab_host:
        raise Stop('no lab configured: set lab_host in local.toml ("local", or an ssh target) and run '
                   "lab/setup-lab.sh there once")
    env = {**os.environ, "HERMES_FORK_LAB_HOST": cfg.lab_host}
    proc = run([ROOT / "lab" / "rt", "--worktree", cfg.clone, "--commit", commit, "--timeout", timeout, "--", command],
               check=False, env=env)
    if proc.returncode == 125:
        raise Stop(f"the lab could not check out {commit[:10]}: {proc.stderr.strip()[-300:]}")
    return proc.returncode, proc.stdout + proc.stderr


def overlay(git: Git, base: str, tip: str, files: list[str]) -> str:
    """A commit with the base's code and the tip's version of `files`: the tests without the fixes."""
    with tempfile.NamedTemporaryFile() as index:
        env = {"GIT_INDEX_FILE": index.name}
        git("read-tree", base, env=env)
        for path in files:
            entry = git("ls-tree", tip, "--", path)
            if entry:
                mode, _kind, blob = entry.split(None, 3)[:3]
                git("update-index", "--add", "--cacheinfo", f"{mode},{blob},{path}", env=env)
        tree = git("write-tree", env=env)
    return git("commit-tree", tree, "-p", f"{base}^{{commit}}", "-m", "tests of the queue on the bare base")


def py_run(cfg: Config, commit: str, files: list[str]) -> tuple[dict[str, str], str]:
    """Run Python test files. Returns {failing file: "assert" | "collect"} and the output tail."""
    if not files:
        return {}, ""
    rc, out = rt(cfg, commit, "scripts/run_tests.sh " + " ".join(files) + " -q -p no:cacheprovider 2>&1 | tail -400; "
                              "exit ${PIPESTATUS[0]}")
    failing, bucket = {}, ""
    for line in out.splitlines():
        if (header := PY_BUCKET.match(line)):
            bucket = header[1]
        elif bucket and (name := PY_FILE.match(line)):
            failing[name[1]] = "assert" if bucket.startswith(ASSERTION_BUCKETS) else "collect"
    if rc != 0 and not failing:   # the runner itself failed: nothing can be concluded per file
        raise Stop("the Python test run failed without a per-file result:\n" + "\n".join(out.splitlines()[-25:]))
    return failing, "\n".join(out.splitlines()[-60:])


def js_run(cfg: Config, commit: str, root: str, files: list[str]) -> tuple[dict[str, str], str]:
    """Run vitest files of one workspace. Same return shape as py_run, paths repo-relative."""
    prepare = "pnpm run build:ink >/dev/null 2>&1; " if root == "ui-tui" else ""
    command = (f"cd {root} && {prepare}pnpm exec vitest run {' '.join(files)} --reporter=json "
               "--outputFile=/tmp/hq-vitest.json >/tmp/hq-vitest.log 2>&1; rc=$?; "
               "echo HQ_JSON_BEGIN; cat /tmp/hq-vitest.json 2>/dev/null; echo; echo HQ_JSON_END; "
               "tail -40 /tmp/hq-vitest.log; exit $rc")
    rc, out = rt(cfg, commit, command)
    report = re.search(r"HQ_JSON_BEGIN\n(.*?)\nHQ_JSON_END", out, re.S)
    try:
        results = json.loads(report[1])["testResults"] if report and report[1].strip() else None
    except (json.JSONDecodeError, KeyError):
        results = None
    if results is None:
        if rc == 0:
            return {}, ""
        raise Stop(f"vitest in {root} failed without a report:\n" + "\n".join(out.splitlines()[-25:]))
    failing = {}
    for item in results:
        if item.get("status") != "passed":
            rel = item["name"].split(f"/{root}/", 1)[-1]
            asserted = any(a.get("status") == "failed" for a in item.get("assertionResults", []))
            failing[f"{root}/{rel}"] = "assert" if asserted else "collect"
    return failing, "\n".join(out.split("HQ_JSON_END")[-1].splitlines()[-40:])


def run_all(cfg: Config, commit: str, files: list[str]) -> tuple[dict[str, str], str]:
    failing, tails = {}, []
    py = [f for f in files if f.endswith(".py")]
    part, tail = py_run(cfg, commit, py)
    failing |= part
    tails.append(tail)
    for root in q.JS_ROOTS:
        mine = [f[len(root) + 1:] for f in files if f.startswith(root + "/")]
        if mine:
            part, tail = js_run(cfg, commit, root, mine)
            failing |= part
            tails.append(tail)
    return failing, "\n".join(t for t in tails if t)


def local_checks(git: Git, cfg: Config, base: str, tip: str, queue: list[q.Patch], notes_text: str = "") -> list[str]:
    """Shape, hygiene and the two rules' tripwires. Raises on a refusal, returns review notes."""
    problems = q.shape_problems(git, cfg, base, tip, queue) + q.hygiene_problems(git, cfg, queue, notes_text)
    refuse, notes = q.gate_problems(git, cfg, base, tip)
    if problems or refuse:
        raise Stop("the queue does not pass its checks:\n  " + "\n  ".join(problems + refuse), EXIT_GATE)
    return notes


def test(cfg: Config, git: Git, full: bool) -> None:
    tip = git("rev-parse", "HEAD")
    base, queue = q.load(git, tip)
    if not queue:
        raise Stop("the queue is empty: nothing to test")
    notes = local_checks(git, cfg, base, tip, queue)
    say(f"✓ Checks pass: {len(queue)} patches on {base}, linear, named, nothing personal, versions and schema as official.")
    for note in notes:
        say(f"  review: {note}")

    files = q.changed_files(git, base, tip)
    tests = [f for f in q.test_files(files) if git("ls-tree", tip, "--", f)]
    support = [f for f in files if f.startswith(("tests/", "tests-js/")) and f not in tests and git("ls-tree", tip, "--", f)]
    owners: dict[str, list[str]] = {}
    for patch in queue:
        for path in q.test_files(q.changed_files(git, f"{patch.sha}~1", patch.sha)):
            owners.setdefault(path, []).append(patch.slug)

    say(f"→ Running {len(tests)} test files in the lab with the patches…")
    green_fail, green_tail = run_all(cfg, tip, tests)
    ts_roots = sorted({r for f in files for r in q.JS_ROOTS[:3] if f.startswith(r + "/") and f.endswith((".ts", ".tsx", ".mts"))})
    type_fail = []
    for root in ts_roots:
        pre = "pnpm run build:ink >/dev/null 2>&1; " if root == "ui-tui" else ""
        rc, out = rt(cfg, tip, f"cd {root} && {pre}pnpm run typecheck 2>&1 | tail -40; exit ${{PIPESTATUS[0]}}")
        if rc != 0:
            type_fail.append(f"typecheck of {root} fails:\n" + "\n".join(out.splitlines()[-20:]))

    say("→ Running the same test files on the bare release (they should fail there)…")
    bare = overlay(git, base, tip, tests + support)
    red_fail, _ = run_all(cfg, bare, tests)

    # A test file that fails with the patches is ours to fix, unless the release's own version of
    # that file already fails on the untouched release.
    blocking = sorted(green_fail)
    existed = [f for f in blocking if git("ls-tree", base, "--", f)]
    if existed:
        base_fail, _ = run_all(cfg, git("rev-parse", f"{base}^{{commit}}"), existed)
        for path in sorted(base_fail):
            say(f"  already failing on the untouched release, not counted: {path}")
        blocking = [f for f in blocking if f not in base_fail]
    if blocking or type_fail:
        lines = [f"  {f}  ({', '.join(owners.get(f, ['?']))})" for f in blocking]
        raise Stop("tests fail with the patches applied:\n" + "\n".join(lines + type_fail) + "\n\n" + green_tail[-3000:],
                   EXIT_TESTS)

    undecided, weak = [], []
    for patch in queue:
        mine = [f for f, slugs in owners.items() if patch.slug in slugs and f in tests]
        if patch.test != "red":
            continue
        kinds = {red_fail[f] for f in mine if f in red_fail}
        if not kinds:
            undecided.append(patch)
        elif kinds == {"collect"}:
            weak.append(patch.slug)
    if weak:
        say("  note: these patches' tests cannot even be imported on the bare release (they name code the patch adds),")
        say("        so they show the patch is needed only indirectly: " + ", ".join(weak))
    if undecided:
        lines = "\n".join(f"  {p.slug}  ({p.source_label})" for p in undecided)
        raise Stop(f"these patches' tests pass on bare {base} WITHOUT the patch:\n{lines}\n"
                   "  Either the official release now fixes the bug (read its code, then `hq remove <name> --reason …`),\n"
                   "  or the patch's tests never showed the bug (change its trailer to `Fork-Test: none | <why>`).",
                   EXIT_DECIDE)

    if full:
        _full(cfg, base, tip)
    write_json(tested_file(cfg), {"tip": tip, "base": base, "full": full, "patches": len(queue)})
    say(f"✓ Tests pass with the patches; every patch with tests is shown to be needed on {base}.")
    say("Next: `hq release`.")


def _full(cfg: Config, base: str, tip: str) -> None:
    """Whole suites on the tip and on the bare base; only failures the base does not have count."""
    say("→ Full suites on the queue and on the bare release (this takes a while)…")
    results = {}
    for name, commit in (("queue", tip), ("base", f"{base}^{{commit}}")):
        rc, out = rt(cfg, commit, "scripts/run_tests.sh -q -p no:cacheprovider 2>&1 | tail -300; exit ${PIPESTATUS[0]}",
                     timeout=4 * 3600)
        failing, bucket = set(), ""
        for line in out.splitlines():
            if (header := PY_BUCKET.match(line)):
                bucket = header[1]
            elif bucket and (name_ := PY_FILE.match(line)):
                failing.add(name_[1])
        if rc != 0 and not failing:
            raise Stop(f"the full Python run on the {name} failed without a per-file result:\n"
                       + "\n".join(out.splitlines()[-25:]))
        results[name] = failing
    new = sorted(results["queue"] - results["base"])
    say(f"  Python: {len(results['queue'])} failing files with the patches, {len(results['base'])} on the bare release.")
    # A file that fails only under full-suite load (wall-clock asserts, timeouts) is re-run alone on the
    # queue twice; it counts as a patch failure only if it fails there too.
    confirmed = []
    for file in new:
        alone = [rt(cfg, tip, f"scripts/run_tests.sh -q -p no:cacheprovider {file} >/dev/null 2>&1", timeout=1800)[0]
                 for _ in range(2)]
        if any(alone):
            confirmed.append(file)
        else:
            say(f"  note: {file} failed only under full-suite load; passes alone twice with the patches")
    if confirmed:
        raise Stop("files that fail only with the patches:\n  " + "\n  ".join(confirmed), EXIT_TESTS)
    for root in ("apps/desktop", "ui-tui", "web"):
        pre = "pnpm run build:ink >/dev/null 2>&1; " if root == "ui-tui" else ""
        rc, out = rt(cfg, tip, f"cd {root} && {pre}pnpm exec vitest run 2>&1 | tail -60; exit ${{PIPESTATUS[0]}}", timeout=7200)
        if rc != 0:
            rc_base, _ = rt(cfg, f"{base}^{{commit}}", f"cd {root} && {pre}pnpm exec vitest run >/dev/null 2>&1", timeout=7200)
            if rc_base == 0:
                raise Stop(f"the {root} suite fails only with the patches:\n" + "\n".join(out.splitlines()[-40:]), EXIT_TESTS)
            say(f"  {root}: fails on the bare release too (not caused by the patches).")
