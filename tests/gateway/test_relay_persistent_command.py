"""``/reasoning persistent`` from any client, and a real Persistent turn, on a real owner process.

Stock clients (the phone app, the terminal UI) get no new control, so the existing ``/reasoning`` command
takes ``persistent`` as a word: it turns the chat's switch on when the chat's custom Responses endpoint
offers it and says why not otherwise, a bare ``/reasoning`` reports it, an ordinary level turns it off.
A person's turn on that chat reaches the relay as a Persistent request. Nothing of the mode is written to
config.yaml or the session store.
"""
import asyncio
import json
from pathlib import Path
import signal
import threading
import time
from http.server import ThreadingHTTPServer

import pytest

from tests.fakes.providers.openai_responses import FakeResponsesServer, _handler_for
from tests.gateway.fixtures.local_recovery_probe import child_env, daemon, rpc, websocket

MODE = "## Overview\n\nYou are now in persistent mode for this session."
LEVELS = [{"effort": e} for e in ("low", "medium", "high", "persistent")]


def _row(slug, levels):
    return {"slug": slug, "context_window": 272_000, "supported_reasoning_levels": levels, "model_messages": {
        "persistent_instructions": MODE, "persistent_turn_budget": {
            "instructions": "Be persistent.", "deadline_template": "The task deadline is {{ deadline }}.",
            "budget_seconds": 86400}}}


CATALOG = {"models": [_row("gpt-a", LEVELS), _row("gpt-plain", LEVELS[:3])]}


class Relay(FakeResponsesServer):
    """The loopback Responses relay plus its Codex-shaped ``/models`` catalog: ``gpt-a`` offers Persistent,
    ``gpt-plain`` does not."""

    def __enter__(self):
        base = _handler_for(self)

        class Handler(base):
            def do_GET(self):
                if '/models?client_version=' in self.path:
                    self._json(200, CATALOG)
                    return
                super().do_GET()

        self._server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self


def _stored(home):
    """config.yaml and every database / JSON file the owner keeps."""
    return b''.join(p.read_bytes() for p in sorted(home.rglob('*'))
                    if p.is_file() and (p.name == 'config.yaml' or '.db' in p.name or p.suffix == '.json'))


def _run(tmp_path, model, steps):
    root = Path(__file__).resolve().parents[2]
    home, user, work = tmp_path / 'state', tmp_path / 'user', tmp_path / 'work'
    home.mkdir(mode=0o700)
    user.mkdir()
    work.mkdir()
    out = {}
    with Relay(default_text='RELAY_ACK') as relay:
        config = {'gateway': {'multiplex_profiles': False},
                  'model': {'provider': 'relay', 'default': model},
                  'providers': {'relay': {'api': relay.base_url, 'api_key': 'sk-relay', 'transport': 'codex_responses',
                                          'discover_models': False, 'models': ['gpt-a', 'gpt-plain']}},
                  'auxiliary': {'title_generation': {'enabled': False}}, 'model_catalog': {'enabled': False}}
        (home / 'config.yaml').write_text(json.dumps(config))
        before = (home / 'config.yaml').read_bytes()
        env = child_env()
        env.update(HOME=str(user), USERPROFILE=str(user), HERMES_HOME=str(home), PYTHONPATH=str(root),
                   PYTHONUNBUFFERED='1')

        async def probe(desc):
            async with websocket(home, desc) as ws:
                created = await rpc(ws, 'session.create', request_id='persistent', source='cli', toolsets=[],
                                    cwd=str(work))
                sid = created['result']['session_id']
                for label, method, params in steps:
                    if method == 'turn':
                        await rpc(ws, 'prompt.submit', session_id=sid, input_id=label, text=params['text'])
                        deadline = time.monotonic() + 45
                        while True:
                            snap = (await rpc(ws, 'session.resume', session_id=sid))['result']
                            # A tool-less request is answered as the fake's auxiliary call ("Fake title").
                            shown = json.dumps(snap['messages'])
                            if not snap['running'] and not snap['pending'] and (
                                    'RELAY_ACK' in shown or 'Fake title' in shown) and params['text'] in shown:
                                break
                            assert time.monotonic() < deadline, ('turn never settled', snap)
                            await asyncio.sleep(.1)
                        out[label] = [r['body'] for r in relay.requests if r['path'].endswith('/responses')
                                      and params['text'] in json.dumps(r['body'].get('input'))][-1]
                        continue
                    reply = await rpc(ws, method, session_id=sid, **params)
                    result = reply.get('result')
                    out[label] = ((result.get('output') if method == 'slash.exec' else result)
                                  if result is not None else 'ERR:' + reply.get('error', {}).get('message', ''))

        with daemon(root, home, env, barrier=False) as (proc, desc):
            asyncio.run(probe(desc))
            proc.send_signal(signal.SIGINT)
            proc.wait(timeout=20)
    return out, (home / 'config.yaml').read_bytes() == before, _stored(home)


def _exec(label, command):
    return (label, 'slash.exec', {'command': command})


def _get(label):
    return (label, 'config.get', {'key': 'persistent_reasoning'})


def _developer_texts(body):
    return [part.get('text', '') for item in body.get('input') or () if item.get('role') == 'developer'
            for part in item.get('content') or ()]


@pytest.mark.platforms("linux")
def test_reasoning_persistent_turns_the_chat_switch_on_and_an_ordinary_level_off(tmp_path):
    out, config_unchanged, stored = _run(tmp_path, 'gpt-a', [
        _get('offered'),
        _exec('global', 'reasoning persistent --global'), _get('after global'),
        _exec('on', 'reasoning persistent'), _get('get on'), _exec('status', 'reasoning'),
        ('effort while on', 'config.get', {'key': 'reasoning'}),
        ('persistent turn', 'turn', {'text': 'PERSISTENT_TURN'}),
        _exec('high', 'reasoning high'), _get('get high'), _exec('status high', 'reasoning'),
        ('ordinary turn', 'turn', {'text': 'ORDINARY_TURN'}),
        ('typed on', 'config.set', {'key': 'reasoning', 'value': 'persistent'}), _get('get typed'),
        ('switch off', 'config.set', {'key': 'persistent_reasoning', 'value': False}), _get('get off'),
    ])
    assert out['offered']['value'] is False, out['offered']
    assert 'never saved' in out['global'] and out['after global']['value'] is False, out
    assert 'Persistent mode is on for this chat' in out['on'] and out['get on']['value'] is True, out
    assert 'Persistent (' in out['status'], out['status']
    assert out['effort while on']['value'] != 'persistent'  # never an effort value
    # The person's turn reached the relay as a Persistent request; the next one, after /reasoning high, did not.
    persistent, ordinary = out['persistent turn'], out['ordinary turn']
    assert persistent['reasoning'] == {'effort': 'disabled', 'summary': 'auto'}, persistent.get('reasoning')
    texts = _developer_texts(persistent)
    assert any(t.startswith('<persistent_mode>') for t in texts), texts
    assert any(t.startswith('<developer_instructions>Be persistent.') for t in texts), texts
    assert (ordinary.get('reasoning') or {}).get('effort') != 'disabled'
    assert not any('<persistent_mode>' in t for t in _developer_texts(ordinary))
    assert out['get high']['value'] is False and 'Persistent' not in out['status high'], out
    assert out['typed on'] == {'key': 'reasoning', 'value': 'persistent', 'scope': 'session'}, out['typed on']
    assert out['get typed']['value'] is True and out['get off']['value'] is False, out
    # After a decorated request went out: nothing of the mode in config.yaml or the session store.
    assert config_unchanged
    for marker in (b'persistent_reasoning', b'<persistent_mode>', b'You are now in persistent mode',
                   b'The task deadline is'):
        assert marker not in stored, marker


@pytest.mark.platforms("linux")
def test_reasoning_persistent_explains_in_one_line_where_it_is_not_offered(tmp_path):
    out, config_unchanged, _stored_bytes = _run(tmp_path, 'gpt-plain', [
        _get('offered'), _exec('on', 'reasoning persistent'), _get('after'),
        ('typed', 'config.set', {'key': 'reasoning', 'value': 'persistent'}),
    ])
    assert out['offered']['value'] is None, out['offered']
    assert 'not offered for this model' in out['on'] and '\n' not in out['on'].strip(), out['on']
    assert out['after']['value'] is None and out['typed'] == 'ERR:persistent_unavailable', out
    assert config_unchanged
