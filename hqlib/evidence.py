"""Local full-suite evidence. Invoked by rt *while it holds the checked-out slot's lock*.

Never store an infrastructure error, raw pytest tracebacks, or a failing vitest exit as evidence.
The cache is private to the release manager, not mounted into the lab.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
HIT = 'hq evidence: cache hit'
SUMMARY = re.compile(r'^=== Summary: ([1-9]\d*) files, (\d+) tests passed, (\d+) failed(.*?) '
                     r'\([^()]*% complete\) in [\d.]+s \(\d+ workers\) ===$')
HEADER = re.compile(r'^=== ([1-9]\d*) files? (.+) ===$')
FILE = re.compile(r'^  ([^\s]+\.py)(?:  .*?)?$')


def failures(rc: int, output: str, *, suite=False) -> dict[str, str]:
    """Accept only the complete final table, cross-checked against the runner's file counts."""
    lines = output.strip('\n').splitlines()
    summary = SUMMARY.fullmatch(lines[0]) if lines else None
    if not summary or rc not in (0, 1) or ((suite or rc == 0) and not int(summary[2])):
        raise ValueError('missing completed Python suite summary')
    if lines[-1] != 'HQ_COMPLETED ' + summary[1]:
        raise ValueError('not all discovered files reported completion')
    declared = re.search(r'; FAILED: (\d+) of (\d+) files?', summary[4])
    total = int(declared[1]) if declared else 0
    if (bool(rc) != bool(total) or (declared and declared[2] != summary[1]) or
            (not total and int(summary[3])) or total > int(summary[1])):
        raise ValueError('exit status and summary disagree')
    missing = 0
    result = {}
    bucket = ""
    for line in lines[1:-1]:
        if m := HEADER.fullmatch(line):
            if missing:
                raise ValueError('partial failure bucket')
            missing = int(m[1])
            bucket = "assert" if m[2].startswith(("with test failures", "with pytest ERRORs")) else "collect"
        elif (m := FILE.fullmatch(line)) and missing and m[1] not in result:
            result[m[1]] = bucket
            missing -= 1
        else:
            raise ValueError('invalid failure table')
    if missing or len(result) != total:
        raise ValueError('incomplete failure table')
    return result


def js_failures(rc, text):
    count, passed, failed = json.loads(text)
    if (type(count) is not int or count < 1 or type(failed) is not dict or len(failed) > count
            or any(not name or kind not in ('assert', 'collect') for name, kind in failed.items())
            or rc not in (0, 1) or passed is not (rc == 0) or bool(failed) != bool(rc)):
        raise ValueError('vitest status and report disagree')
    return failed


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def cached(directory, inputs, kind, fresh, fingerprint, execute):
    before = fingerprint()
    key = digest([inputs, before, kind])
    path = directory / (key + '.json')
    def valid(rc, text):
        if kind == 'python':
            failures(rc, text, suite=True)
        elif kind == 'vitest' and rc == 0:
            js_failures(rc, text)
        else:
            raise ValueError('not a passing vitest run')
    if before and not fresh:
        try:
            rc, text, checksum = json.loads(path.read_text())
            if type(rc) is not int or not isinstance(text, str) or checksum != digest([key, rc, text]):
                raise ValueError('bad cache record')
            valid(rc, text)
            return rc, text, True
        except (OSError, ValueError, TypeError):
            pass
    # Do not let a failed or interrupted refresh leave its old green evidence behind.
    if before:
        path.unlink(missing_ok=True)
    rc, text = execute()
    try:
        valid(rc, text)
    except (ValueError, TypeError):
        return rc, text, False
    if before and fingerprint() != before:
        print('hq evidence: toolchain changed during run; result not saved', file=sys.stderr)
        return rc, text, False
    if before:
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode='w', dir=directory, delete=False) as f:
            json.dump([rc, text, digest([key, rc, text])], f)
        Path(f.name).replace(path)
    return rc, text, False


def main():
    directory, kind, fresh, sha, host, slot, seconds = sys.argv[1:]
    script = sys.stdin.read()
    container = 'hfl-slot' + slot
    prefix = [] if host == 'local' else ['ssh', '-o', 'BatchMode=yes', host]
    def remote(command, stdin=None):
        return subprocess.run(prefix + (['bash', '-c', command] if not prefix else [command]),
                              input=stdin, text=True, stdout=subprocess.PIPE)
    runner = shlex.join(['podman', 'exec', '-i', '-w', '/work', container, 'timeout', '-k', '15', seconds, 'bash', '-s'])
    probe = (ROOT / 'lab/fingerprint.py').read_text()
    def fingerprint():
        # Use the same activation as the command. No repository code is imported by the probe.
        cmd = shlex.join(['podman', 'inspect', '-f', '{{.Id}} {{.Image}}', container]) + ' && ' + runner
        # Tests/builds are not supposed to leave tracked source changed in the slot.
        clean = (f'test "$(git rev-parse HEAD)" = {shlex.quote(sha)} && '
                 'git diff --quiet HEAD -- || exit 1')
        p = remote(cmd, script.split('\n', 1)[0] + '\n' + clean +
                   "\nexec /usr/bin/python3 -I - <<'HQ_PROBE'\n" + probe + '\nHQ_PROBE\n')
        if p.returncode == 0 and re.fullmatch(r'[0-9a-f]{64} [0-9a-f]{64}\n[0-9a-f]{64}\n', p.stdout):
            return p.stdout
        print('hq evidence: no stable fingerprint; running without reuse', file=sys.stderr)
        return None
    def execute():
        p = remote(runner, script)
        return p.returncode, p.stdout
    inputs = [sha, host, slot, seconds, script, probe, Path(__file__).read_text(), (ROOT / 'lab/rt').read_text()]
    rc, text, hit = cached(Path(directory), inputs, kind, fresh == '1', fingerprint, execute)
    print(HIT if hit else 'hq evidence: executed', file=sys.stderr)
    sys.stdout.write(text)
    return rc


if __name__ == '__main__':
    sys.exit(main())
