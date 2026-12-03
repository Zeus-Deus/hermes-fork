"""Read-only verification of the approved cold shadow run; never execute its artifacts."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
import re
import subprocess
from zipfile import BadZipFile, ZipFile
import zlib

from .core import EXIT_GATE, Stop

REPO = 'Zeus-Deus/hermes-fork-ci'
REPO_ID = 1481063189
SHADOW_SHA = 'c8b23884273e667506ce1bb1b5ce123bcc412698'  # Not the current tools tip.
RUN_ID = 47010082343
ATTEMPT = 1  # A rerun is a different execution even though GitHub reuses the run ID.
TIP = 'a7d044aa4ab4ff723befb810a5f9afb1adc71329'
BASE = 'a6d60eda2aa6d0bf59189a79647ca8e35600a141'
BASE_TAG = 'v0.23.6'
URL = f'https://github.com/{REPO}/actions/runs/{RUN_ID}'
ROOT = f'actions/runs/{RUN_ID}'
SHARDS = range(1, 13)
REQUIRED = {'prepare', 'verdict', *(f'tests ({i})' for i in SHARDS),
            *(f'tests ({lane})' for lane in ('apps/desktop', 'ui-tui', 'web', 'patch')),
            *(f'rehearsals ({case})' for case in ('no-record', 'lc-c-cli', 'official-to-fork',
                                                  'fork-then-official,official-base'))}


def _require(ok, message):
    if not ok:
        raise Stop('hosted verdict: ' + message, EXIT_GATE)


def _get(path):
    try:
        return subprocess.run(['gh', 'api', '--hostname', 'github.com', f'repos/{REPO}/{path}'],
                              capture_output=True, check=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise Stop(f'hosted verdict: cannot fetch {path}', EXIT_GATE) from exc


def _run():
    run = json.loads(_get(ROOT))
    for key, expected in {'id': RUN_ID, 'run_attempt': ATTEMPT, 'workflow_id': 438631433,
                          'path': '.github/workflows/shadow.yml', 'event': 'workflow_dispatch',
                          'head_sha': SHADOW_SHA, 'head_branch': 'tools', 'html_url': URL,
                          'status': 'completed', 'conclusion': 'success'}.items():
        _require(run.get(key) == expected, 'wrong run ' + key)
    for key in ('repository', 'head_repository'):
        _require(run[key]['full_name'] == REPO and run[key]['id'] == REPO_ID, 'wrong repository')


def _rows(path, key):
    # The pinned workflow fits one page; do not silently verify a partial response.
    page = json.loads(_get(f'{ROOT}/{path}?per_page=100'))
    rows = page[key]
    _require(isinstance(rows, list) and len(rows) == page['total_count'], 'incomplete ' + key)
    return rows


def _jobs():
    jobs = _rows(f'attempts/{ATTEMPT}/jobs', 'jobs')
    _require(Counter(j['name'] for j in jobs) == Counter(REQUIRED | {'incident'}),
             'missing, duplicate or unexpected job')
    for job in jobs:
        name = job['name']
        _require(job['run_id'] == RUN_ID and job['run_attempt'] == ATTEMPT
                 and job['head_sha'] == SHADOW_SHA and job['head_branch'] == 'tools', 'stale job: ' + name)
        _require(job['status'] == 'completed' and job['conclusion'] == (
            'skipped' if name == 'incident' else 'success'), 'unexpected job result: ' + name)
        if name == 'verdict':
            for step in ('Run python3 -m hqlib.hosted union "$TIP"', 'Require each named job and matrix leg'):
                _require([(s['status'], s['conclusion']) for s in job['steps'] if s['name'] == step]
                         == [('completed', 'success')], 'missing or unsuccessful verdict step: ' + step)


def _archive(row, members):
    origin = row['workflow_run']
    _require(origin['id'] == RUN_ID and origin['head_sha'] == SHADOW_SHA and origin['head_branch'] == 'tools'
             and origin['repository_id'] == origin['head_repository_id'] == REPO_ID, 'stale artifact')
    _require(row['expired'] is False and type(row['id']) is int and row['id'] > 0
             and 0 < row['size_in_bytes'] <= 2_000_000, 'unavailable or oversized artifact')
    data = _get(f"actions/artifacts/{row['id']}/zip")
    _require(len(data) == row['size_in_bytes'] and 'sha256:' + sha256(data).hexdigest() == row['digest'],
             'artifact digest or size mismatch')
    with ZipFile(BytesIO(data)) as archive:
        _require(Counter(archive.namelist()) == Counter(members), 'unexpected archive members')
        _require(all(0 < info.file_size <= 2_000_000 for info in archive.infolist()), 'invalid member size')
        return {name: archive.read(name) for name in members}


def _files(value):
    _require(isinstance(value, list) and value and all(isinstance(p, str) and p for p in value),
             'missing or malformed test file list')
    return value


def _evidence():
    rows = _rows('artifacts', 'artifacts')
    expected = [f'incident-{ATTEMPT}', f'candidate-{ATTEMPT}', *(f'shard-{ATTEMPT}-{i}' for i in SHARDS)]
    _require(Counter(row['name'] for row in rows) == Counter(expected), 'wrong attempt or missing artifacts')
    artifacts = {row['name']: row for row in rows}
    facts = json.loads(_archive(artifacts[expected[0]], ['incident.json'])['incident.json'])
    _require((facts['tip'], facts['base'], facts['base_tag']) == (TIP, BASE, BASE_TAG), 'wrong prepared candidate')
    candidate = _archive(artifacts[expected[1]], ['manifest.json', 'candidate.bundle'])
    # The pinned prepare job writes one prerequisite and one candidate ref. Read only the header.
    header, separator, pack = candidate['candidate.bundle'].partition(b'\n\n')
    _require(separator and pack.startswith(b'PACK') and re.fullmatch(
        rb'# v2 git bundle\n-' + BASE.encode() + rb' [^\n]*\n' + TIP.encode() + rb' refs/heads/candidate', header),
        'bundle does not advertise the requested tip and base')
    manifest = _files(json.loads(candidate['manifest.json']))
    _require(len(set(manifest)) == len(manifest), 'duplicate candidate manifest entry')
    completed = Counter()
    for i in SHARDS:
        member = f'shard-{i}.json'
        report = json.loads(_archive(artifacts[f'shard-{ATTEMPT}-{i}'], [member])[member])
        _require(type(report['slice']) is int and report['slice'] == i and report['tip'] == TIP, 'stale shard')
        completed.update(_files(report['files']))
    _require(completed == Counter(manifest), 'shard union differs from candidate manifest')
    return len(manifest)


def verify_verdict(run_id, tip, base_sha):
    """Return JSON-ready evidence for the approved execution, or raise Stop(EXIT_GATE)."""
    _require(run_id in (RUN_ID, str(RUN_ID)) and type(run_id) in (str, int), 'unapproved run ID')
    _require((tip, base_sha) == (TIP, BASE), 'unapproved tip or base SHA')
    try:
        _run()
        _jobs()
        count = _evidence()
        _run()  # A rerun could have started while fetching reports.
    except (ValueError, KeyError, TypeError, AttributeError, BadZipFile, RuntimeError, EOFError,
            RecursionError, zlib.error, NotImplementedError) as exc:
        raise Stop('hosted verdict: malformed remote evidence', EXIT_GATE) from exc
    return {'url': URL, 'run_id': RUN_ID, 'run_attempt': ATTEMPT, 'repository': REPO,
            'workflow_sha': SHADOW_SHA, 'tip': TIP, 'base_sha': BASE, 'base_tag': BASE_TAG,
            'required_jobs': sorted(REQUIRED), 'shards': len(SHARDS), 'python_files': count}
