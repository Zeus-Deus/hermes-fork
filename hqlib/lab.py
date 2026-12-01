"""`hq test`: the gates, then the patches' tests in the lab, with and without the patches.

Tests never run on this machine's checkout: `lab/rt` copies one exact commit into an isolated
container (own HOME, own toolchain) and runs there. What is tested is the commit that gets tagged.
"""
from __future__ import annotations

import os
import shlex
import tempfile
import time

from . import evidence, queue as q
from .core import EXIT_DECIDE, EXIT_GATE, EXIT_TESTS, ROOT, Config, Git, Stop, run, say, write_json

# Keep the real summary and the *entire* final table. A tail can lose its first
# bucket (or the summary) and turn an incomplete baseline into a release waiver.
PY_REPORT = r"""awk '
{diag[NR%12]=$0}
!summary && /^\[[ 0-9.]+% .*\] (✓|✗) / {finished++}
/^=== Summary:/ && !summary {summary=$0}
/^=== Failure output ===$/ {dump=1}
dump && /^--- .*\.py ---$/ {n=0; table=0}
dump && /^=== [0-9]+ files? / {table=1}
table {rows[++n]=$0}
END {if (!summary) for(i=NR>12 ? NR-11 : 1;i<=NR;i++) print diag[i%12] > "/dev/stderr";
     print summary; for(i=1;i<=n;i++) print rows[i]; print "HQ_COMPLETED", finished+0}'"""


def tested_file(cfg: Config):
    return cfg.work / "tested.json"


def lab_process(cfg: Config, commit: str, command: str, timeout: int, kind='', fresh=False):
    if not cfg.lab_host:
        raise Stop('no lab configured: set lab_host in local.toml ("local", or an ssh target) and run '
                   "lab/setup-lab.sh there once")
    env = {**os.environ, "HERMES_FORK_LAB_HOST": cfg.lab_host}
    extra = ["--evidence", cfg.work / "suite-cache", kind] if kind else []
    start = time.monotonic()
    proc = run([ROOT / "lab" / "rt", "--worktree", cfg.clone, "--commit", commit, "--timeout", timeout,
                *extra, *(["--fresh"] if fresh else []), "--", command], check=False, env=env)
    if kind:
        for line in proc.stderr.splitlines():
            if line.startswith("hq evidence:") and line not in (evidence.HIT, "hq evidence: executed"):
                say(f"  {line}")
        hit = evidence.HIT in proc.stderr.splitlines()
        say(f"  {kind} {commit[:10]}: {'cache hit' if hit else 'executed'} ({time.monotonic() - start:.1f}s)")
    if proc.returncode == 125:
        raise Stop(f"the lab could not check out {commit[:10]}: {proc.stderr.strip()[-300:]}")
    return proc


def rt(cfg: Config, commit: str, command: str, timeout: int = 3600) -> tuple[int, str]:
    proc = lab_process(cfg, commit, command, timeout)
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


def python_result(cfg, commit, files, *, suite=False, fresh=False):
    command = ("unset HERMES_TEST_PATHS HERMES_TEST_SLICE; "
               f"scripts/run_tests.sh -q -p no:cacheprovider {shlex.join(files)} 2>&1 | {PY_REPORT}; "
               'rc=("${PIPESTATUS[@]}"); (( rc[1] == 0 )) || exit 2; exit "${rc[0]}"')
    proc = lab_process(cfg, commit, command, 14400 if suite else 3600, "python" if suite else "", fresh)
    try:
        failed = evidence.failures(proc.returncode, proc.stdout, suite=suite)
    except ValueError as error:
        raise Stop(f"inconclusive Python run at {commit[:10]}: {error}\n{proc.stdout[-1500:]}\n{proc.stderr[-500:]}") from error
    return failed, proc


def py_run(cfg: Config, commit: str, files: list[str]) -> tuple[dict[str, str], str]:
    if not files:
        return {}, ""
    failed, proc = python_result(cfg, commit, files)
    return failed, proc.stdout[-2000:]


# Reduce vitest's large JSON inside the slot. A stale report or a process error is not
# evidence that a root was already red on the base.
JS_REPORT = """import json, sys
with open(sys.argv[1]) as f:
    report = json.load(f)
rows = report['testResults']
if not rows or type(report['success']) is not bool or (report['success'] and not report['numPassedTests']):
    sys.exit('empty or invalid vitest report')
failed = {}
for row in rows:
    if row['status'] not in ('passed', 'pending', 'skipped'):
        failed[row['name']] = 'assert' if any(a['status'] == 'failed' for a in row['assertionResults']) else 'collect'
print(json.dumps([len(rows), report['success'], failed]))"""


def js_run(cfg: Config, commit: str, root: str, files: list[str], *, suite=False, fresh=False) -> tuple[dict[str, str], str]:
    prepare = "pnpm run build:ink >&2 || exit 2; " if root == "ui-tui" else ""
    command = (f"cd {shlex.quote(root)} || exit 2; {prepare}" +
               "d=$(mktemp -d) || exit 2; trap 'rm -rf \"$d\"' EXIT; "
               f"pnpm exec vitest run {shlex.join(files)} --no-cache --reporter=json "
               '--outputFile="$d/report" >"$d/log" 2>&1; rc=$?; '
               f'python3 -I -c {shlex.quote(JS_REPORT)} "$d/report" || {{ tail -40 "$d/log" >&2; exit 2; }}; '
               'exit "$rc"')
    proc = lab_process(cfg, commit, command, 7200 if suite else 3600, "vitest" if suite else "", fresh)
    try:
        failed = evidence.js_failures(proc.returncode, proc.stdout)
    except (ValueError, TypeError) as error:
        raise Stop(f"inconclusive vitest run in {root}: {error}\n{proc.stderr[-1500:]}") from error
    return {f"{root}/{name.split('/' + root + '/', 1)[-1]}": kind for name, kind in failed.items()}, proc.stderr[-1500:]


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


def gate_identity(cfg: Config) -> str:
    files = [*sorted((ROOT / 'hqlib').glob('*.py')), ROOT / 'lab/rt', ROOT / 'lab/fingerprint.py']
    return evidence.digest([cfg.lab_host, *(p.read_text() for p in files)])


def test(cfg: Config, git: Git, full: bool, quick=False) -> None:
    tested_file(cfg).unlink(missing_ok=True)
    gate = gate_identity(cfg)
    tip = git("rev-parse", "HEAD")
    base, queue = q.load(git, tip)
    base_sha = git("rev-parse", f"{base}^{{commit}}")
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
        pre = "pnpm run build:ink >/dev/null 2>&1 || exit 2; " if root == "ui-tui" else ""
        rc, out = rt(cfg, tip, f"cd {root} || exit 2; {pre}pnpm run typecheck 2>&1 | tail -40; exit ${{PIPESTATUS[0]}}")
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

    if quick:
        say("✓ Patch tests pass. Run `hq test` for a release gate.")
        return
    _full(cfg, base_sha, tip, fresh=full)
    if gate != gate_identity(cfg) or base_sha != git("rev-parse", f"{base}^{{commit}}"):
        raise Stop("the gate or the official base changed while testing; rerun `hq test`", EXIT_GATE)
    write_json(tested_file(cfg), {"tip": tip, "base": base, "base_sha": base_sha, "full": True,
                                  "gate": gate, "patches": len(queue)})
    say(f"✓ Tests pass with the patches; every patch with tests is shown to be needed on {base}.")
    say("Next: `hq release`.")


def _full(cfg: Config, base: str, tip: str, fresh: bool) -> None:
    say("→ Comparing the full suites on the queue and the bare release…")
    queue_fail, _ = python_result(cfg, tip, [], suite=True, fresh=fresh)
    base_fail = {}
    if queue_fail or fresh:
        base_fail, proc = python_result(cfg, base, [], suite=True, fresh=fresh)
        common = sorted(queue_fail.keys() & base_fail.keys())
        if common and evidence.HIT in proc.stderr.splitlines():
            # A historical flaky base failure is not a permanent exemption. Only
            # waive it if the untouched base still fails in this file today.
            still_failing, _ = py_run(cfg, base, common)
            base_fail = {f: base_fail[f] for f in common if still_failing.get(f) == base_fail[f]}
    new = sorted(f for f, kind in queue_fail.items() if base_fail.get(f) != kind)
    say(f"  Python: {len(queue_fail)} failing files with the patches, {len(new)} not explained by the base.")
    confirmed = []
    for file in new:
        alone = [py_run(cfg, tip, [file])[0] for _ in range(2)]
        if any(alone):
            confirmed.append(file)
        else:
            say(f"  note: {file} failed only under full-suite load; passes alone twice with the patches")
    if confirmed:
        raise Stop("files that fail only with the patches:\n  " + "\n  ".join(confirmed), EXIT_TESTS)
    for root in ("apps/desktop", "ui-tui", "web"):
        say(f"→ Full vitest: {root}")
        failed, _ = js_run(cfg, tip, root, [], suite=True, fresh=fresh)
        if failed:
            baseline, _ = js_run(cfg, base, root, [], suite=True, fresh=fresh)
            new = sorted(f for f, kind in failed.items() if baseline.get(f) != kind)
            if new:
                raise Stop(f"{root} files failing only with the patches:\n  " + "\n  ".join(new), EXIT_TESTS)
