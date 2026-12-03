"""Dispatch the live release drill on the read-only CI controller, not the distribution repo."""
import json
import re
import time
import uuid

from .core import EXIT_GATE, Stop, run, say
from .hosted_verdict import REPO

SHA = '0f578e84f74e102edf2151142aebcd3992cf8845'
WORKFLOW = 'live-rehearsal.yml'
LEGS = {'candidate': ('fork-then-official,official-base',),
        'published': ('official-to-fork', 'previous-build', 'no-record')}


def api(path):
    return json.loads(run(['gh', 'api', '--hostname', 'github.com', f'repos/{REPO}/{path}']).stdout)


def controller():
    if api('git/ref/heads/tools')['object']['sha'] != SHA:
        raise Stop('live rehearsal controller changed; review and pin it before publishing', EXIT_GATE)


def dispatch(state, stage):
    controller()
    request = uuid.uuid4().hex
    inputs = {k: state[k] for k in ('tag', 'tip', 'tag_object', 'base', 'previous')}
    inputs.update(stage=stage, request_id=request)
    url = run(['gh', 'workflow', 'run', WORKFLOW, '--repo', f'github.com/{REPO}', '--ref', 'tools', '--json'],
              stdin=json.dumps(inputs)).stdout.strip()
    match = re.fullmatch(rf'https://github\.com/{re.escape(REPO)}/actions/runs/([1-9][0-9]*)', url)
    if not match:
        raise Stop('dispatch did not return an identifiable rehearsal run; refusing to advance', EXIT_GATE)
    say(f'→ {stage} rehearsal: {url}')
    return {'id': int(match[1]), 'request': request, 'url': url}


def wait(state, stage, receipt):
    root = f"actions/runs/{receipt['id']}"
    expected = {'workflow_id': 439390900, 'path': '.github/workflows/' + WORKFLOW, 'head_sha': SHA,
                'event': 'workflow_dispatch', 'head_branch': 'tools', 'id': receipt['id'], 'run_attempt': 1,
                'display_title': f"live {stage} {state['tag']} {state['tip']} {receipt['request']}",
                'html_url': receipt['url']}
    start = time.monotonic()
    deadline = start + 115 * 60
    while True:
        try:
            data = api(root)
        except Stop as exc:
            # Dispatch can return the permanent run URL before the read replica sees it.
            if 'HTTP 404' not in str(exc) or time.monotonic() - start >= 60:
                raise
            time.sleep(3)
            continue
        if (any(data.get(k) != v for k, v in expected.items()) or
                any(data.get(k, {}).get('full_name') != REPO for k in ('repository', 'head_repository'))):
            # Fields such as the display title can lag while a just-dispatched run is queued.
            if data.get('status') != 'completed' and time.monotonic() - start < 60:
                time.sleep(3)
                continue
            raise Stop('rehearsal identity changed: ' + receipt['url'], EXIT_GATE)
        if data['status'] == 'completed':
            break
        if time.monotonic() >= deadline:
            raise Stop('timed out waiting for ' + receipt['url'], EXIT_GATE)
        time.sleep(20)
    jobs = api(root + '/attempts/1/jobs?per_page=100')
    names = sorted(f'live {stage} / {leg}' for leg in LEGS[stage])
    if (data['conclusion'] != 'success' or jobs['total_count'] != len(names) or
            sorted(j['name'] for j in jobs['jobs']) != names or
            any(j['status'] != 'completed' or j['conclusion'] != 'success' or j['head_sha'] != SHA
                or j['run_id'] != receipt['id'] or j['run_attempt'] != 1 for j in jobs['jobs'])):
        raise Stop('live rehearsal did not pass all required jobs: ' + receipt['url'], EXIT_GATE)
