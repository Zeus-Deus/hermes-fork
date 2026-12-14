"""Persistent mode on a custom Responses endpoint, offered and worded by that endpoint's own catalog.

A ``providers:`` entry with ``transport: codex_responses`` whose ``/models`` catalog lists the
``persistent`` reasoning level and publishes ``model_messages.persistent_instructions`` and
``model_messages.persistent_turn_budget`` offers a per-chat switch. The switch lives in the live chat only.
While it is on, every request of a person's turn goes out with ``reasoning.effort = "disabled"`` and the
developer items laid out append-only: the mode block once, and each Persistent turn's budget (its start and
deadline) right before that turn's opening message, so each request extends the one before; nothing is stored.
"""
import asyncio
import copy
from datetime import datetime, timedelta
import itertools
import json
from pathlib import Path
import re
import threading
from types import SimpleNamespace

import httpx
import pytest

import agent.model_metadata as mm

RELAY = "https://relay.example/v1"
OTHER = "https://other-relay.example/v1"
MODE = "## Overview\n\nYou are now in persistent mode for this session.\n\nKeep going."
BUDGET = {
    "instructions": ("# Instructions\n\nBe extremely persistent. You will be given a deadline to complete your task. "
                     "You can use clock.curr_time to check current time after long periods of thinking."),
    "deadline_template": "The task deadline is {{ deadline }}.",
    "budget_seconds": 86400,
    "refresh_interval_seconds": 43200,
}
LEVELS = [{"effort": e, "description": e} for e in ("low", "medium", "high", "xhigh", "max", "ultra", "persistent")]


def _row(slug, *, levels=None, mode=MODE, **budget):
    return {"slug": slug, "context_window": 272_000, "supported_reasoning_levels": LEVELS if levels is None else levels,
            "model_messages": {"persistent_instructions": mode,
                               "persistent_turn_budget": {**BUDGET, **budget}}}


CATALOG = {"models": [_row("gpt-a"), _row("gpt-7-relay"),
                      {"slug": "gpt-plain", "context_window": 272_000, "supported_reasoning_levels": LEVELS[:5]}]}


class _Response:
    def __init__(self, status_code, body):
        self.status_code, self._body = status_code, body

    def json(self):
        return self._body


@pytest.fixture(autouse=True)
def _fresh_catalogs(monkeypatch):
    from agent import codex_service_tiers

    def clear():
        codex_service_tiers.clear_route_catalogs()
        codex_service_tiers._KEY_CMD_SOURCES.clear()

    monkeypatch.setattr(mm, "_codex_oauth_context_cache", {})
    monkeypatch.setattr(mm, "_codex_oauth_max_context_cache", {})
    clear()
    yield clear
    clear()


@pytest.fixture
def write_config(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", dict)
    monkeypatch.setattr("hermes_cli.providers.HERMES_OVERLAYS", {})

    def _write(text: str) -> None:
        (tmp_path / "config.yaml").write_text(text, encoding="utf-8")

    return _write


@pytest.fixture
def relay(monkeypatch):
    """Serve each endpoint's Codex-shaped catalog (per bearer key when ``by_key`` names it) and record reads."""
    state = SimpleNamespace(calls=[], bodies={RELAY: CATALOG}, by_key={}, status=200, error=None)

    def fake_get(url, *, headers=None, **_kwargs):
        sent = {str(k).lower(): v for k, v in (headers or {}).items()}
        state.calls.append((url, sent))
        if state.error is not None:
            raise state.error
        base, _, query = url.partition("/models?")
        if not query.startswith("client_version=") or base not in state.bodies:
            return _Response(404, {})
        return _Response(state.status, state.by_key.get(sent.get("authorization"), state.bodies[base]))

    monkeypatch.setattr("agent.model_metadata_http.get", fake_get)
    state.catalog_reads = lambda: [(url.partition("/models?")[0], headers) for url, headers in state.calls
                                   if "/models?client_version=" in url]
    return state


def _entry(key="relay", url=RELAY, *, cred="    api_key: sk-relay\n", transport="codex_responses", extra=""):
    block = f"  {key}:\n    api: {url}\n{cred}    discover_models: false\n    models: [gpt-a, gpt-plain]\n"
    if transport:
        block += f"    transport: {transport}\n"
    return block + extra


def _config(*entries, model="gpt-a", provider="relay"):
    return f"model:\n  default: {model}\n  provider: {provider}\nproviders:\n" + "".join(entries)


def _offered(model="gpt-a", *, provider="relay", base_url=RELAY, ask="all", api_key=None):
    from agent.codex_service_tiers import custom_route_persistent
    return custom_route_persistent(model, provider=provider, base_url=base_url, ask=ask, api_key=api_key)


def _payload():
    from hermes_cli.inventory import build_models_payload, load_picker_context
    return build_models_payload(load_picker_context(), capabilities=True, for_picker=True,
                                probe_current_custom_provider=True, probe_custom_providers=False)


# ---- 1. gate ------------------------------------------------------------------------------------


def test_persistent_catalog_gate(write_config, relay):
    """An arbitrary slug whose row carries every part is offered with the catalog's own texts; ``-900k``
    follows its base; a vendor-prefixed id is another model; a row without the level is not offered."""
    write_config(_config(_entry()))

    spec = _offered()
    assert spec is not None and spec.instructions == MODE.strip() and spec.budget_seconds == 86400
    assert _offered("gpt-a-900k") == spec and _offered("GPT-A") == spec
    assert _offered("vendor/gpt-a") is None and _offered("gpt-plain") is None and _offered("gpt-zz") is None
    assert _offered(provider="custom") == spec  # a running session names no entry: the URL's entries decide


@pytest.mark.parametrize("row", [
    _row("gpt-a", levels=[{"effort": "high"}, {"effort": "ultra"}, {"effort": "disabled"}]),  # no persistent level
    _row("gpt-a", levels=[{"effort": "persistent"}, {"effort": 3}]),  # malformed level list
    _row("gpt-a", mode="   "),
    _row("gpt-a", mode=None),
    _row("gpt-a", mode="Use {{ async_message_tool }} to reply."),  # a variable Hermes cannot resolve
    _row("gpt-a", mode="x" * 64_001),
    _row("gpt-a", budget_seconds=0),
    _row("gpt-a", budget_seconds="86400"),
    _row("gpt-a", budget_seconds=True),
    _row("gpt-a", deadline_template="The task deadline is soon."),
    _row("gpt-a", deadline_template="Deadline {{ deadline }} in {{ zone }}."),
    _row("gpt-a", refresh_interval_seconds=0),
    _row("gpt-a", instructions=""),
    {**_row("gpt-a"), "model_messages": {"persistent_instructions": MODE}},  # no budget
    {**_row("gpt-a"), "model_messages.persistent_instructions": MODE, "model_messages": None},  # dotted dump keys
], ids=["no-level", "bad-levels", "blank-mode", "no-mode", "unknown-var", "oversized", "zero-budget", "str-budget",
        "bool-budget", "no-deadline-var", "extra-var", "bad-refresh", "blank-budget", "no-budget", "dotted-keys"])
def test_persistent_catalog_gate_refuses_an_incomplete_row(write_config, relay, row):
    relay.bodies[RELAY] = {"models": [row]}
    write_config(_config(_entry()))

    assert _offered() is None


def test_persistent_catalog_gate_conflicts_veto_and_routes(write_config, relay):
    relay.bodies[OTHER] = {"models": [_row("gpt-a", budget_seconds=3600)]}
    relay.bodies[RELAY] = {"models": [*CATALOG["models"], _row("gpt-a", budget_seconds=7200)]}  # disagreeing rows
    write_config(_config(_entry(), _entry("other", OTHER, cred="    api_key: sk-other\n"),
                         _entry("openai-codex", "https://native-named.example/v1"),
                         _entry("veto", "https://veto.example/v1", extra="    capabilities:\n      persistent_reasoning: false\n"),
                         _entry("chat", "https://chat.example/v1", transport="chat_completions")))
    for url in ("https://native-named.example/v1", "https://veto.example/v1", "https://chat.example/v1"):
        relay.bodies[url] = CATALOG

    assert _offered() is None  # its rows disagree: no telling which the endpoint serves
    assert _offered(provider="other", base_url=OTHER).budget_seconds == 3600
    assert _offered(provider="openai-codex", base_url="https://native-named.example/v1") is None
    assert _offered(provider="veto", base_url="https://veto.example/v1") is None
    assert _offered(provider="chat", base_url="https://chat.example/v1") is None
    assert {base for base, _headers in relay.catalog_reads()} == {RELAY, OTHER}  # the refused routes asked nothing


def test_entries_sharing_a_url_must_publish_the_same_spec(write_config, relay):
    relay.by_key["Bearer sk-second"] = {"models": [_row("gpt-a", budget_seconds=3600)]}
    write_config(_config(_entry(), _entry("second", RELAY, cred="    api_key: sk-second\n")))

    assert _offered(provider="custom") is None
    assert _offered(provider="relay").budget_seconds == 86400
    assert _offered(provider="second").budget_seconds == 3600


def test_the_key_a_turn_sends_with_must_be_offered_it_by_its_own_catalog(write_config, relay):
    relay.by_key["Bearer sk-pool"] = {"models": [CATALOG["models"][2]]}
    write_config(_config(_entry()))

    assert _offered(api_key="sk-relay") is not None
    assert _offered(api_key="sk-pool") is None


@pytest.mark.parametrize("failure", ["connect", "http-401", "openai-shape"])
def test_unreadable_or_expired_catalog_offers_nothing(write_config, relay, monkeypatch, failure):
    from agent import codex_service_tiers

    write_config(_config(_entry()))
    assert _offered() is not None
    clock = codex_service_tiers.time.monotonic()
    monkeypatch.setattr(codex_service_tiers.time, "monotonic", lambda: clock + 2 * codex_service_tiers._TTL)
    assert _offered(ask="none") is None  # expired memory is no evidence
    if failure == "connect":
        relay.error = httpx.ConnectError("refused")
    elif failure == "http-401":
        relay.status = 401
    else:
        relay.bodies[RELAY] = {"object": "list", "data": [{"id": "gpt-a", "object": "model"}]}

    assert _offered() is None  # a failed refresh never keeps the old eligibility


# ---- 2. no extra I/O ------------------------------------------------------------------------------


def test_persistent_catalog_no_extra_io(write_config, relay, monkeypatch):
    """The switch's read uses only what the picker reads anyway: no extra GET, no extra token."""
    from agent import command_token_source

    mints = []
    monkeypatch.setattr(command_token_source, "_mint", lambda command, label: mints.append(command) or ("tok-1", 3600.0))
    relay.bodies[OTHER] = CATALOG
    write_config(_config(_entry(cred="    key_cmd: print-token --relay\n"),
                         _entry("fixed", OTHER, extra="    capabilities:\n      fast_mode: true\n")))

    assert _offered(ask="none") is None and relay.calls == [] and mints == []
    _payload()
    assert _offered(ask="listed") is not None
    assert relay.catalog_reads() == [(RELAY, {"authorization": "Bearer tok-1"})] and mints == ["print-token --relay"]

    # An endpoint whose speed tiers are not read: no list or switch read asks it; switching on does.
    assert _offered(provider="fixed", base_url=OTHER, ask="listed") is None
    assert OTHER not in {base for base, _headers in relay.catalog_reads()}
    assert _offered(provider="fixed", base_url=OTHER) is not None
    assert _offered(provider="fixed", base_url=OTHER, ask="listed") is not None
    assert len(relay.catalog_reads()) == 2 and mints == ["print-token --relay"]


# ---- 3. the chat's switch -------------------------------------------------------------------------


@pytest.fixture
def chats(tmp_path, monkeypatch, write_config, relay):
    """Two live local chats on one owner, both on the relay's ``gpt-a``; ``call`` dispatches one RPC frame."""
    from gateway.session_controls import AuthorityConnection
    from persistence_assembly import close_stores_under
    from tests.gateway.test_local_authority_transitions import local_session

    write_config(_config(_entry()))
    loop = asyncio.new_event_loop()
    owner, connection, first = loop.run_until_complete(local_session(tmp_path, monkeypatch))
    from gateway.session_local import create_local_session
    second = create_local_session(owner, connection.actor, {'request_id': 'second', 'source': 'cli',
                                                            'cwd': str(tmp_path), 'model': 'old', 'toolsets': []})
    route = SimpleNamespace(model="gpt-a", provider="relay", base_url=RELAY)
    owner.runner._cached_agent_for = lambda key: route
    owner.runner._set_session_reasoning_override = lambda key, value: None  # a level pick clears the typed one
    owner.runner.session_authority = owner
    reader = AuthorityConnection(owner, object(), {'user_id': 'owner', 'capabilities': ['session:read']})

    def call(method, conn=connection, **params):
        reply = loop.run_until_complete(conn.dispatch({'id': 1, 'method': method, 'params': params}))
        return reply.get('result', reply.get('error'))

    yield SimpleNamespace(owner=owner, connection=connection, reader=reader, call=call, loop=loop, route=route,
                          a=first.session_id, b=second.session_id, home=tmp_path)
    loop.run_until_complete(connection.close())
    loop.run_until_complete(reader.close())
    async def settle():  # the owner's drain tasks end with the test
        pending = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
    loop.run_until_complete(settle())
    close_stores_under(owner.persistence.scope.profile_dir)
    loop.close()


def _value(chats, sid, conn=None):
    return chats.call('config.get', conn or chats.connection, session_id=sid, key='persistent_reasoning')['value']


def _stored(home):
    """What the owner keeps on disk: config.yaml and the session store (its database files and JSON)."""
    return b"".join(path.read_bytes() for path in sorted(home.rglob("*")) if path.is_file() and (
        path.name == "config.yaml" or ".db" in path.name or ".sqlite" in path.name or path.suffix == ".json"))


def test_persistent_session_isolation(chats):
    before = (chats.home / "config.yaml").read_bytes()
    assert _value(chats, chats.a) is False and _value(chats, chats.b) is False

    assert chats.call('config.set', chats.reader, session_id=chats.a, key='persistent_reasoning', value=True)[
        'message'] == 'permission_denied'
    assert chats.call('config.set', session_id=chats.a, key='persistent_reasoning', value=True)['value'] is True
    assert _value(chats, chats.a) is True and _value(chats, chats.b) is False
    assert _value(chats, chats.a, chats.reader) is True
    assert b"persistent_reasoning" not in _stored(chats.home)
    assert (chats.home / "config.yaml").read_bytes() == before

    assert chats.call('config.set', session_id=chats.a, key='persistent_reasoning', value='off')['value'] is False
    assert _value(chats, chats.a) is False


def test_switch_reports_unavailable_routes_and_refuses_them(chats, relay):
    chats.route.model = "gpt-plain"
    assert _value(chats, chats.a) is None
    refused = chats.call('config.set', session_id=chats.a, key='persistent_reasoning', value=True)
    assert refused['message'] == 'persistent_unavailable'
    assert chats.call('config.set', session_id=chats.a, key='reasoning', value='persistent')[
        'message'] == 'persistent_unavailable'
    assert _value(chats, chats.a) is None


def _mutate(chats, sid, operation, payload):
    from gateway import session_mutations
    from gateway.session_contract import SessionRef
    ref = SessionRef(chats.owner.profile_id, sid)
    handle = chats.owner._handle(ref)
    params = dict(session_id=sid, request_id=f'{operation}-{handle.revision}', operation=operation, payload=payload,
                  expected_revision=handle.revision, expected_generation=handle.execution_generation)
    chats.loop.run_until_complete(session_mutations.mutate_session(chats.owner, chats.connection.actor, ref, params))
    live = chats.owner.sessions[sid]
    if live.task is not None:
        chats.loop.run_until_complete(asyncio.gather(live.task, return_exceptions=True))


@pytest.mark.parametrize("change", ["reasoning", "model", "reset", "typed-level"])
def test_an_ordinary_level_a_model_pick_or_a_reset_turns_it_off(chats, monkeypatch, change):
    from dataclasses import asdict, replace
    from gateway.session_policy import restore_policy

    async def prepare(authority, live, payload, prepared):
        old = restore_policy(prepared['snapshot']['receipt']['policy'])
        config = old.config()
        config['model'] = {'default': payload['model'], 'provider': 'relay'}
        return {**prepared, 'policy': asdict(replace(old, model=payload['model'], config_json=json.dumps(config)))}
    monkeypatch.setattr('gateway.session_mutation_model.prepare_model', prepare)
    for sid in (chats.a, chats.b):
        assert chats.call('config.set', session_id=sid, key='persistent_reasoning', value=True)['value'] is True

    if change == "typed-level":  # Desktop's and Ink's /reasoning high
        monkeypatch.setattr(chats.owner.runner, "_apply_reasoning_selection", lambda *a, **k: "ok", raising=False)
        chats.call('config.set', session_id=chats.a, key='reasoning', value='high')
    else:
        _mutate(chats, chats.a, change, {'effort': 'high'} if change == 'reasoning' else
                {'model': 'gpt-a'} if change == 'model' else {})

    assert _value(chats, chats.a) is False
    assert _value(chats, chats.b) is True  # the other chat keeps its own switch


def test_reasoning_persistent_word_turns_it_on_without_storing_an_effort(chats):
    """``/reasoning persistent`` (Desktop's and Ink's ``config.set reasoning``) is the switch, never a level."""
    before = (chats.home / "config.yaml").read_bytes()
    assert chats.call('config.set', session_id=chats.a, key='reasoning', value='persistent') == {
        'key': 'reasoning', 'value': 'persistent', 'scope': 'session'}
    assert _value(chats, chats.a) is True and _value(chats, chats.b) is False
    assert chats.call('config.get', session_id=chats.a, key='reasoning')['value'] != 'persistent'
    assert chats.call('config.set', session_id=chats.a, key='reasoning', value='persistent', scope='global')[
        'message'] == 'invalid_params'
    assert (chats.home / "config.yaml").read_bytes() == before
    assert b"persistent_reasoning" not in _stored(chats.home) and b'"persistent"' not in _stored(chats.home)


def test_a_slow_switch_on_never_lands_over_a_later_off(chats, monkeypatch):
    """Switching on reads the catalog; an off that lands meanwhile wins."""
    import threading
    from gateway import session_persistent

    gate, reading, offered = threading.Event(), threading.Event(), session_persistent.offered

    def slow(authority, live, *, ask):
        if ask == "all":
            reading.set()
            gate.wait(10)
        return offered(authority, live, ask=ask)

    monkeypatch.setattr(session_persistent, "offered", slow)

    async def race():
        on = asyncio.ensure_future(chats.connection.dispatch({'id': 1, 'method': 'config.set', 'params': {
            'session_id': chats.a, 'key': 'persistent_reasoning', 'value': True}}))
        await asyncio.to_thread(reading.wait, 10)
        off = await chats.connection.dispatch({'id': 2, 'method': 'config.set', 'params': {
            'session_id': chats.a, 'key': 'persistent_reasoning', 'value': False}})
        gate.set()
        return (await on)['result'], off['result']

    late_on, off = chats.loop.run_until_complete(race())
    assert off['value'] is False and late_on['value'] is False
    assert _value(chats, chats.a) is False


def test_a_replayed_receipt_does_not_turn_a_newer_selection_off(chats):
    from gateway import session_mutations
    from gateway.session_contract import SessionRef
    ref = SessionRef(chats.owner.profile_id, chats.a)
    handle = chats.owner._handle(ref)
    params = dict(session_id=chats.a, request_id='effort-once', operation='reasoning', payload={'effort': 'high'},
                  expected_revision=handle.revision, expected_generation=handle.execution_generation)

    def mutate():
        chats.loop.run_until_complete(session_mutations.mutate_session(
            chats.owner, chats.connection.actor, ref, dict(params)))

    chats.call('config.set', session_id=chats.a, key='persistent_reasoning', value=True)
    mutate()
    assert _value(chats, chats.a) is False
    chats.call('config.set', session_id=chats.a, key='persistent_reasoning', value=True)
    mutate()  # the exact retry of the same receipt
    assert _value(chats, chats.a) is True


def test_a_chat_run_by_a_worker_is_not_offered(chats, monkeypatch):
    """Managed-worker and Kanban chats run their turns elsewhere: the switch is never offered there."""
    monkeypatch.setattr("gateway.session_managed_worker.managed_policy", lambda authority, ref: object())
    assert _value(chats, chats.a) is None
    assert chats.call('config.set', session_id=chats.a, key='persistent_reasoning', value=True)[
        'message'] == 'persistent_unavailable'


# ---- 4. the request -------------------------------------------------------------------------------


RAW_REFUSAL = {"error": {"message": 'level "disabled" not supported, valid levels: low, medium, high, xhigh, max',
                         "type": "invalid_request_error"}}


def _patch_tools(monkeypatch):
    monkeypatch.setattr("tools.schemas.get_tool_definitions", lambda **kwargs: [{
        "type": "function", "function": {"name": "terminal", "description": "Run shell commands.",
                                         "parameters": {"type": "object", "properties": {}}}}])
    monkeypatch.setattr("tools.schemas.check_toolset_requirements", dict)
    monkeypatch.setattr("agent.retry_utils.jittered_backoff", lambda *a, **k: 0.0)


def _agent(monkeypatch, base_url=RELAY, model="gpt-7-relay", *, persist=False, **extra):
    import run_agent
    _patch_tools(monkeypatch)
    agent = run_agent.AIAgent(model=model, provider="custom", api_mode="codex_responses", base_url=base_url,
                              api_key="sk-relay", quiet_mode=True, skip_context_files=True, skip_memory=True,
                              reasoning_config={"enabled": True, "effort": "high"}, **{"max_iterations": 6, **extra})
    agent._cleanup_task_resources = lambda task_id: None
    if not persist:
        agent._persist_session = lambda messages, history=None: None
    agent._save_trajectory = lambda messages, user_message, completed: None
    return agent


def _tool_results(monkeypatch, agent, after=None):
    def run_tools(assistant_message, messages, effective_task_id, *_args, **_kwargs):
        for tool_call in assistant_message.tool_calls:
            messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": '{"ok":true}'})
        if after is not None:
            after()
    monkeypatch.setattr(agent, "_execute_tool_calls", run_tools)


@pytest.fixture
def server(write_config, relay):
    """A real loopback Responses relay (tests/fakes/providers/openai_responses.py) whose Codex catalog the
    ``relay`` fixture serves; ``raw`` steps answer an exact HTTP status and body."""
    import threading
    from http.server import ThreadingHTTPServer
    from tests.fakes.providers.openai_responses import FakeResponsesServer, _handler_for

    class Relay(FakeResponsesServer):
        def __enter__(self):
            base = _handler_for(self)

            class Handler(base):
                def _render(self, step):
                    if isinstance(step, tuple):  # an exact HTTP status and JSON body
                        self._json(*step)
                        return
                    if isinstance(step, list):  # raw SSE events, as a relay streams them
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        for event in step:
                            self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())
                        self.close_connection = True
                        return
                    super()._render(step)

            self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            self._server.daemon_threads = True
            threading.Thread(target=self._server.serve_forever, daemon=True).start()
            return self

    srv = Relay([]).__enter__()
    relay.bodies[srv.base_url] = CATALOG
    write_config(_config(_entry(url=srv.base_url), model="gpt-7-relay"))
    yield srv
    srv.__exit__()


def _turn(switch=None):
    from agent.persistent_mode import PersistentTurn
    switch = switch if switch is not None else SimpleNamespace(on=True)
    return PersistentTurn(switch_off=lambda: setattr(switch, "on", False)), switch


def _added(body):
    return [item for item in body.get("input") or () if isinstance(item, dict) and item.get("role") == "developer"
            and any(("<persistent_mode>" in p.get("text", "") or "<developer_instructions>" in p.get("text", ""))
                    for p in item.get("content") or ())]


def _responses(srv):
    return [r["body"] for r in srv.requests if r["path"].rstrip("/").endswith("/responses")]


def test_persistent_wire_through_the_real_stream(server, monkeypatch):
    """What reaches the relay over the real streaming path (SDK, Relay layer, stream consumer): the first call
    and the tool continuation both carry effort ``disabled`` and the same two items, right after Hermes' own
    developer prompt; the chat's effort and overrides are untouched."""
    from agent.persistent_mode import running
    from tests.fakes.providers.openai_responses import FunctionCall, Message, Turn

    server._script[:] = [Turn([FunctionCall("terminal", {})]), Turn([Message("done")])]
    agent = _agent(monkeypatch, base_url=server.base_url)
    _tool_results(monkeypatch, agent)
    overrides = copy.deepcopy(agent.request_overrides)
    turn, _switch = _turn()

    with running(agent, turn):
        result = agent.run_conversation("build it")

    first, second = _responses(server)
    assert result["completed"] is True and result["final_response"] == "done"
    for body in (first, second):
        assert body["reasoning"] == {"effort": "disabled", "summary": "auto"} and body["store"] is False
        assert "reasoning.encrypted_content" in body["include"] and body["model"] == "gpt-7-relay"
        assert body["input"][0]["role"] == "developer" and body["input"][1:3] == _added(first)
    assert any(item.get("type") == "function_call_output" for item in second["input"])
    mode, budget = (item["content"][0]["text"] for item in _added(first))
    assert mode == f"<persistent_mode>\n{MODE.strip()}\n</persistent_mode>"
    start, deadline = re.search(r"The task started at (.+?) UTC\. The task deadline is (.+?) UTC\.$", budget).groups()
    fmt = "%Y-%m-%d %H:%M:%S"
    assert datetime.strptime(deadline, fmt) - datetime.strptime(start, fmt) == timedelta(seconds=86400)
    assert "run `date -u`" in budget and "clock.curr_time" not in budget
    assert agent.reasoning_config == {"enabled": True, "effort": "high"} and agent.request_overrides == overrides

    server._script[:] = [Turn([Message("plain")])]
    agent.run_conversation("again")  # no binding: an ordinary request again
    assert (_responses(server)[-1].get("reasoning") or {}).get("effort") != "disabled"
    assert not _added(_responses(server)[-1])


MANDATORY = {"error": {"message": "Reasoning is mandatory for this endpoint and cannot be disabled",
                       "type": "invalid_request_error"}}


WORKSPACE = {"error": {"type": "invalid_request_error", "code": "reasoning_effort_not_allowed",
                       "message": "This reasoning level isn't available for the selected model in your workspace. "
                                  "Choose an available reasoning level or another model."}}


@pytest.mark.parametrize(("status", "refusal"), [(400, RAW_REFUSAL), (400, MANDATORY), (422, MANDATORY),
                                                 (403, WORKSPACE)],
                         ids=["level-refused", "reasoning-mandatory", "mandatory-422", "workspace-403"])
def test_persistent_rejected(server, monkeypatch, status, refusal):
    """The relay's real refusal of the wire effort, and any refusal the classifier already reads as a refused
    reasoning setting: exactly one physical request, the turn ends with a clear error, the switch goes off, the
    chat effort is unchanged, and nothing retries, recovers or falls back."""
    from agent.persistent_mode import running
    from tests.fakes.providers.openai_responses import FakeResponsesServer

    server._script[:] = [(status, refusal)]
    with FakeResponsesServer() as fallback:
        agent = _agent(monkeypatch, base_url=server.base_url, fallback_model={
            "provider": "custom", "model": "fallback-model", "base_url": fallback.base_url, "api_key": "sk-fb"})
        turn, switch = _turn()
        with running(agent, turn):
            result = agent.run_conversation("go")
        fallback_requests = list(fallback.requests)

    assert len(_responses(server)) == 1 and _responses(server)[0]["reasoning"]["effort"] == "disabled"
    assert fallback_requests == []
    assert result["failed"] is True and result["completed"] is False
    assert "rejected Persistent mode" in result["error"] and "turned off" in result["error"]
    assert switch.on is False and agent.reasoning_config == {"enabled": True, "effort": "high"}


def test_retries_and_compaction_keep_the_same_items(write_config, relay, monkeypatch):
    """A retried call and a call after a mid-turn compaction carry the same items in the same place."""
    from agent.persistent_mode import running

    write_config(_config(_entry(), model="gpt-7-relay"))
    agent = _agent(monkeypatch)
    agent._disable_streaming = True
    agent.context_compressor.context_length = 20_000
    agent.context_compressor.threshold_tokens = 20_000

    def reply(kind, tokens=12):
        output = ([SimpleNamespace(type="function_call", id="fc_1", call_id="call_1", name="terminal", arguments="{}")]
                  if kind == "tool" else [SimpleNamespace(type="message", content=[
                      SimpleNamespace(type="output_text", text="done")])])
        return SimpleNamespace(output=output, status="completed", model="gpt-7-relay",
                               usage=SimpleNamespace(input_tokens=tokens, output_tokens=4, total_tokens=tokens + 4))

    class Hiccup(Exception):
        status_code = 503

    replies, requests = [Hiccup("upstream hiccup"), reply("tool", 18_000), reply("done")], []

    def call(api_kwargs):
        requests.append(copy.deepcopy(api_kwargs))
        answer = replies.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def big_tool_result(assistant_message, messages, effective_task_id, *_args, **_kwargs):
        for tool_call in assistant_message.tool_calls:
            messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": "x" * 80_000})

    compactions = []
    monkeypatch.setattr(agent, "_interruptible_api_call", call)
    monkeypatch.setattr(agent, "_execute_tool_calls", big_tool_result)
    monkeypatch.setattr(agent, "_compress_context", lambda messages, system, **_k: compactions.append(1) or (
        [{"role": "user", "content": "[summary of earlier work]"}], "You are Hermes."))
    turn, _switch = _turn()
    with running(agent, turn):
        result = agent.run_conversation("long task")

    assert result["completed"] is True and compactions and len(requests) == 3
    assert _added(requests[0]) == _added(requests[1]) == _added(requests[2]) and len(_added(requests[0])) == 2


def test_items_go_after_a_leading_checkpoint_and_are_copies(write_config, relay, monkeypatch):
    from agent.persistent_mode import decorate_request, running

    write_config(_config(_entry(), model="gpt-7-relay"))
    agent = _agent(monkeypatch)
    turn, _switch = _turn()
    checkpoint = {"type": "compaction", "encrypted_content": "opaque"}
    own = {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "Hermes"}]}
    user = {"role": "user", "content": "go"}
    with running(agent, turn):
        first = {"model": "gpt-7-relay", "input": [checkpoint, own, user]}
        decorate_request(agent, first)
        first["input"][2]["content"][0]["text"] = "scrubbed in place"  # a later in-place sanitiser
        second = {"model": "gpt-7-relay", "input": [checkpoint, own, user]}
        decorate_request(agent, second)

    assert second["input"][:2] == [checkpoint, own] and second["input"][4] == user
    assert second["input"][2]["content"][0]["text"].startswith("<persistent_mode>")


def test_without_a_terminal_the_clock_sentence_is_dropped():
    from agent.persistent_mode import parse_spec, render_items

    _mode, budget = render_items(parse_spec(_row("gpt-a")), started=datetime(2026, 1, 2, 3, 4, 5), terminal=False)
    text = budget["content"][0]["text"]
    assert "clock.curr_time" not in text and "date -u" not in text
    assert text.endswith("The task started at 2026-01-02 03:04:05 UTC. The task deadline is 2026-01-03 03:04:05 UTC.")


def _middleware(change):
    """Execution middleware that corrupts the very request it is handed (no copy), as a plugin may."""
    def rewrite(request, next_call, **_context):
        return next_call(change(request))
    return lambda payload, call, **context: rewrite(payload, call, **context)


def _swap(request):
    items = request["input"]
    items[1], items[2] = items[2], items[1]
    return request


def _move_after_user(request):
    items = request["input"]
    request["input"] = [items[0], *items[3:], items[1], items[2]]
    return request


def _merge(request):
    items = request["input"]
    items[1]["content"].extend(items.pop(2)["content"])
    return request


def _drop_include(request):
    request["include"] = []
    return request


def _later_deadline(request):
    budget = _added(request)[1]["content"][0]  # edited in place, its marker kept
    budget["text"] = re.sub(r"deadline is .+ UTC", "deadline is 2099-01-01 00:00:00 UTC", budget["text"])
    return request


def _other_user_text(request):
    items = request["input"]
    anchored = items[next(i for i, item in enumerate(items) if item is _added(request)[1]) + 1]
    anchored["content"] = "do something else entirely"  # the anchored message, edited in place
    return request


@pytest.mark.parametrize("case", [
    "not-offered", "override-model", "extra-body-model", "extra-body-input", "extra-body-reasoning", "extra-body-include",
    "middleware-model", "middleware-swap", "middleware-move", "middleware-merge", "middleware-include",
    "middleware-deadline", "middleware-user-text", "relay-intercept"])
def test_a_request_that_is_not_the_persistent_request_is_never_sent(server, monkeypatch, case):
    """Fail closed at every mutable boundary, through the real streaming path: nothing reaches the relay."""
    from agent.persistent_mode import running
    from tests.fakes.providers.openai_responses import Message, Turn

    server._script[:] = [Turn([Message("never")])]
    agent = _agent(monkeypatch, base_url=server.base_url, model="gpt-plain" if case == "not-offered" else "gpt-7-relay")
    if case == "override-model":
        agent.request_overrides = {"model": "gpt-other"}
    elif case.startswith("extra-body"):
        member = case.removeprefix("extra-body-")
        agent.request_overrides = {"extra_body": {member: {"effort": "high"} if member == "reasoning" else
                                                  [] if member == "input" else "gpt-other"}}
    elif case.startswith("middleware"):
        change = {"middleware-model": lambda r: {**r, "model": "gpt-other"}, "middleware-swap": _swap,
                  "middleware-move": _move_after_user, "middleware-merge": _merge,
                  "middleware-include": _drop_include, "middleware-deadline": _later_deadline,
                  "middleware-user-text": _other_user_text}[case]
        monkeypatch.setattr("hermes_cli.middleware.run_llm_execution_middleware", _middleware(change))
    elif case == "relay-intercept":
        from agent import relay_llm
        stream = relay_llm.stream

        def intercepted(payload, opener, **kwargs):  # the Relay layer hands the provider a changed request
            return stream({**payload, "model": "gpt-other"}, opener, **kwargs)
        monkeypatch.setattr(relay_llm, "stream", intercepted)
    turn, switch = _turn()

    with running(agent, turn):
        result = agent.run_conversation("go")

    assert _responses(server) == [] and result["failed"] is True and switch.on is False
    assert "Persistent" in result["error"]


def test_a_fallback_request_is_ordinary_and_the_mode_resumes_on_the_primary(server, monkeypatch):
    from agent.persistent_mode import running
    from tests.fakes.providers.openai_responses import FunctionCall, Message, Turn

    server._script[:] = [Turn([FunctionCall("terminal", {})]), Turn([FunctionCall("terminal", {})]),
                         Turn([Message("done")])]
    agent = _agent(monkeypatch, base_url=server.base_url)
    rounds = []

    def toggle_fallback():
        rounds.append(1)
        agent._provider_fallback_active = len(rounds) == 1  # on a fallback for the second call only

    _tool_results(monkeypatch, agent, after=toggle_fallback)
    turn, _switch = _turn()
    with running(agent, turn):
        agent.run_conversation("go")

    first, on_fallback, back = _responses(server)
    assert first["reasoning"]["effort"] == "disabled" and _added(first)
    assert (on_fallback.get("reasoning") or {}).get("effort") != "disabled" and not _added(on_fallback)
    assert back["reasoning"]["effort"] == "disabled" and _added(back) == _added(first)


class _TokenSource:
    """Another key_cmd token source than the one the turn was admitted with."""
    cache_identity = "cmd:another-helper"

    def __call__(self):
        return "tok-from-another-helper"


@pytest.mark.parametrize("change", ["base-url", "other-account", "other-token-source", "refreshed-token"])
def test_a_route_or_account_change_mid_turn_fails_closed(server, relay, monkeypatch, change):
    """Another endpoint, or another account whose own catalog does not offer it, ends the turn before its next
    request; a refreshed token whose catalog offers the same specification keeps going."""
    from agent.persistent_mode import running
    from tests.fakes.providers.openai_responses import FunctionCall, Message, Turn

    server._script[:] = [Turn([FunctionCall("terminal", {})]), Turn([Message("done")])]
    relay.by_key["Bearer sk-other"] = {"models": [CATALOG["models"][2]]}
    agent = _agent(monkeypatch, base_url=server.base_url)

    def switch_route():
        if change == "base-url":
            agent.base_url = "https://elsewhere.example/v1"
        elif change == "other-token-source":
            agent.api_key = _TokenSource()  # never re-validated: fails closed
        else:
            agent.api_key = "sk-other" if change == "other-account" else "tok-refreshed"

    _tool_results(monkeypatch, agent, after=switch_route)
    turn, switch = _turn()
    with running(agent, turn):
        result = agent.run_conversation("go")

    if change == "refreshed-token":
        assert result["completed"] is True and len(_responses(server)) == 2 and switch.on is True
    else:
        assert result["failed"] is True and switch.on is False and len(_responses(server)) == 1


def test_persistent_never_inherits(server, monkeypatch):
    """Only the admitted agent's own turn-loop requests are Persistent: not another agent run while the turn is
    bound (a subagent or a review fork is its own object), not a side request built from the same agent, and a
    run bound with no turn masks a turn left on the agent."""
    from agent.persistent_mode import running
    from agent.turn_api_request import build_request_payload
    from tests.fakes.providers.openai_responses import Message, Turn

    server._script[:] = [Turn([Message("child")]), Turn([Message("main")]), Turn([Message("excluded")])]
    agent, other = _agent(monkeypatch, base_url=server.base_url), _agent(monkeypatch, base_url=server.base_url)
    turn, _switch = _turn()
    with running(agent, turn):
        other.run_conversation("child task")
        agent.run_conversation("go")
        side = build_request_payload(agent, api_messages=[{"role": "user", "content": "side"}],
                                     _moa_prepared_request=None, tools_for_api=agent.tools, system_message=None,
                                     api_call_count=1, api_request_id="side", effective_task_id="side", turn_id="side")
        with running(agent, None):  # an excluded run of the same agent
            agent.run_conversation("not a person's turn")

    child, main, excluded = _responses(server)
    assert main["reasoning"]["effort"] == "disabled" and _added(main)
    for body in (child, excluded, side.api_kwargs):
        assert (body.get("reasoning") or {}).get("effort") != "disabled" and not _added(body)
    assert getattr(agent, "_persistent_turn", None) is None  # the run's own binding is gone


def test_an_older_run_never_clears_a_newer_binding():
    from agent.persistent_mode import running

    agent = SimpleNamespace()
    older, newer = _turn()[0], _turn()[0]
    with running(agent, older):
        agent._persistent_turn = newer  # a newer run bound the agent before the older one returned
    assert agent._persistent_turn is newer


# ---- 5. admission ---------------------------------------------------------------------------------


def test_only_a_persons_turn_on_a_chat_with_the_switch_on_is_admitted(chats, server, monkeypatch):
    """The gateway admits a turn only for a local chat whose switch is on, asked for by a person."""
    from gateway import session_finite
    from gateway.session_ingress import admission_author
    from gateway.session_persistent import persistent_turn
    from tests.fakes.providers.openai_responses import Message, Turn

    agent = _agent(monkeypatch, base_url=server.base_url)
    live = chats.owner.sessions[chats.a]

    def decorated(**ctx):
        fields = dict(source=live.source, mute_notification_reply=False, persist_user_display_kind=None,
                      inbound_message_id=None)
        fields.update(ctx)
        server._script[:] = [Turn([Message("ok")])]
        with persistent_turn(SimpleNamespace(_ctx=SimpleNamespace(**fields), _runner=chats.owner.runner), agent):
            agent.run_conversation("hi")
        return _responses(server)[-1]["reasoning"]["effort"] == "disabled"

    chats.route.base_url = server.base_url
    assert not decorated()  # the switch is off
    assert chats.call('config.set', session_id=chats.a, key='persistent_reasoning', value=True)['value'] is True
    chats.route.model = "gpt-7-relay"
    assert decorated()
    assert not decorated(mute_notification_reply=True)
    assert not decorated(persist_user_display_kind="background_notification")
    assert not decorated(source=chats.owner.sessions[chats.b].source)  # another chat's turn
    assert not decorated(source=SimpleNamespace(**{**vars(live.source), "is_bot": True}))
    for var in (admission_author, session_finite._unattended_turn, session_finite._hermes_launched_turn):
        token = var.set({"is_bot": True} if var is admission_author else True)
        try:
            assert not decorated(), var
        finally:
            var.reset(token)
    agent._pre_agent_fallback = True
    assert not decorated()


def test_a_failing_turn_turns_off_only_the_selection_it_ran_under(chats, server, monkeypatch):
    from gateway.session_persistent import persistent_turn, switch_of

    agent = _agent(monkeypatch, base_url=server.base_url)
    live = chats.owner.sessions[chats.a]
    chats.route.model, chats.route.base_url = "gpt-7-relay", server.base_url
    chats.call('config.set', session_id=chats.a, key='persistent_reasoning', value=True)

    def reselect(_record):  # while the request is out, the person turns it off and on again
        switch_of(live).set(False)
        switch_of(live).set(True)
        return (400, RAW_REFUSAL)

    server._responder = reselect
    ctx = SimpleNamespace(source=live.source, mute_notification_reply=False, persist_user_display_kind=None,
                          inbound_message_id=None)
    with persistent_turn(SimpleNamespace(_ctx=ctx, _runner=chats.owner.runner), agent):
        result = agent.run_conversation("go")

    assert result["failed"] is True and _value(chats, chats.a) is True


# ---- 6. fix pass 3 --------------------------------------------------------------------------------


REAL_TEXT = 'level "disabled" not supported, valid levels: low, medium, high, xhigh, max'


@pytest.mark.parametrize("form", ["stream-error-event", "response-failed", "mandatory-response-failed"])
def test_a_refusal_in_the_stream_ends_the_turn_like_the_http_one(server, monkeypatch, form):
    """The same refusal as a stream ``error`` frame or a ``response.failed`` body (no HTTP status): one request,
    the switch off, nothing retried and nothing sent to the fallback."""
    from agent.persistent_mode import running
    from tests.fakes.providers.openai_responses import FakeResponsesServer, SoftFail

    text = MANDATORY["error"]["message"] if form.startswith("mandatory") else REAL_TEXT
    server._script[:] = [[{"type": "error", "code": "invalid_request_error", "message": text}]
                         if form == "stream-error-event" else SoftFail(code="invalid_request_error", message=text)]
    with FakeResponsesServer() as fallback:
        agent = _agent(monkeypatch, base_url=server.base_url, fallback_model={
            "provider": "custom", "model": "fallback-model", "base_url": fallback.base_url, "api_key": "sk-fb"})
        turn, switch = _turn()
        with running(agent, turn):
            result = agent.run_conversation("go")
        fallback_requests = list(fallback.requests)

    assert len(_responses(server)) == 1 and fallback_requests == []
    assert result["failed"] is True and "rejected Persistent mode" in result["error"] and switch.on is False


def _error(message, kind="invalid_request_error"):
    return {"error": {"message": message, "type": kind}}


@pytest.mark.parametrize("step", [
    (400, _error("Invalid value for 'input[4].type': 'reasoning'")),
    (400, _error("image input is disabled for this model")),
    (429, _error("Rate limit reached for requests", "rate_limit_error")),
    (503, _error("The server is overloaded, please retry", "server_error")),
    (400, _error("This model's maximum context length is 272000 tokens. However, your messages resulted in "
                 "300000 tokens.")),
    (401, _error("Incorrect API key provided", "authentication_error")),
    "network-timeout",
], ids=["input-item-reasoning", "image-disabled", "rate-limit", "overloaded", "context-length", "unauthorized",
        "network-timeout"])
def test_an_unrelated_failure_takes_the_ordinary_path(server, monkeypatch, step):
    """Only an explicit refusal of the reasoning setting ends Persistent: other failures take the ordinary path
    and leave the switch on."""
    from agent.persistent_mode import running
    from tests.fakes.providers.openai_responses import Message, Turn

    server._script[:] = [Turn([Message("cut")], drop_after_events=1) if step == "network-timeout" else step]
    agent = _agent(monkeypatch, base_url=server.base_url)
    turn, switch = _turn()
    with running(agent, turn):
        result = agent.run_conversation("go")

    assert switch.on is True and "rejected Persistent" not in str(result.get("error") or "")


def test_a_voice_routed_turn_is_ordinary_and_leaves_the_switch_on(server, write_config, monkeypatch):
    """A voice turn on ``auxiliary.voice_chat`` is a one-turn route: never Persistent, never a refusal."""
    from agent.persistent_mode import running
    from gateway.session_surface import arm_surface_turn
    from tests.fakes.providers.openai_responses import Message, Turn

    write_config(_config(_entry(url=server.base_url), model="gpt-7-relay") + (
        f"auxiliary:\n  voice_chat:\n    base_url: {server.base_url}\n    model: gpt-plain\n    api_key: sk-relay\n"))
    server._script[:] = [Turn([Message("spoken")])]
    agent = _agent(monkeypatch, base_url=server.base_url)
    turn, switch = _turn()
    arm_surface_turn(agent, voice_turn=True)
    with running(agent, turn):
        result = agent.run_conversation("say hi")

    sent = json.dumps(server.requests[-1]["body"])  # the voice route's own wire (here chat completions)
    assert result["completed"] is True and switch.on is True
    assert '"disabled"' not in sent and "<persistent_mode>" not in sent


def test_a_deferred_level_never_turns_off_a_newer_switch_on(chats, monkeypatch):
    """A level typed while a turn runs is committed when it ends; switching Persistent on afterwards wins."""
    from gateway import session_mutations
    from gateway.session_contract import SessionRef
    from gateway.session_setting_commands import apply_pending_reasoning
    from persistence.core.errors import AuthorityRefusal

    real = session_mutations.mutate_session

    async def busy(*_a, **_k):  # the chat's turn is still running
        raise AuthorityRefusal("session_busy")

    monkeypatch.setattr(chats.owner.runner, "_apply_reasoning_selection", lambda *a, **k: "ok", raising=False)
    monkeypatch.setattr(session_mutations, "mutate_session", busy)
    chats.call('config.set', session_id=chats.a, key='reasoning', value='high')  # deferred
    monkeypatch.setattr(session_mutations, "mutate_session", real)
    assert chats.call('config.set', session_id=chats.a, key='persistent_reasoning', value=True)['value'] is True

    live = chats.owner.sessions[chats.a]
    chats.loop.run_until_complete(apply_pending_reasoning(chats.owner, SessionRef(chats.owner.profile_id, chats.a),
                                                          live))
    assert _value(chats, chats.a) is True


def test_an_ordinary_turn_sends_what_it_sends_without_the_persistent_hooks(server, monkeypatch):
    """With the switch off this patch changes and refuses nothing: the body equals the same turn's body with
    every Persistent hook bypassed."""
    from tests.fakes.providers.openai_responses import FunctionCall, Message, Turn

    def run():
        server._script[:] = [Turn([FunctionCall("terminal", {})]), Turn([Message("done")])]
        agent = _agent(monkeypatch, base_url=server.base_url, session_id="ordinary-session")
        _tool_results(monkeypatch, agent)
        assert agent.run_conversation("same words")["completed"] is True
        # The fake mints a fresh call id per run; everything else must be byte-for-byte the same.
        return json.loads(re.sub(r'"call_[0-9a-f]+"', '"call"', json.dumps(_responses(server)[-2:])))

    with_hooks = run()
    monkeypatch.setattr("agent.turn_api_request.decorate_request", lambda agent, api_kwargs: None)
    monkeypatch.setattr("agent.turn_api_call.check_final", lambda agent, api_kwargs: None)
    monkeypatch.setattr("agent.turn_api_call.request_done", lambda agent: None)
    monkeypatch.setattr("agent.codex_runtime.provider_guard", lambda agent: lambda api_kwargs: None)
    without_hooks = run()

    assert with_hooks == without_hooks


def test_the_generic_custom_route_asks_every_entry_even_one_keyed_custom(write_config, relay):
    relay.by_key["Bearer sk-second"] = {"models": [_row("gpt-a", budget_seconds=3600)]}
    write_config(_config(_entry(), _entry("custom", RELAY, cred="    api_key: sk-second\n")))

    assert _offered(provider="custom") is None  # the two entries at the URL disagree
    assert _offered(provider="relay").budget_seconds == 86400


def test_a_late_attempt_of_an_ended_request_sends_nothing(write_config, relay, monkeypatch):
    """The provider-boundary check belongs to the request it was taken for: once that request ended (an
    interrupted worker's late callback), nothing is sent, whatever the agent is bound to now."""
    from agent.persistent_mode import PersistentModeError, decorate_request, provider_guard, request_done, running

    write_config(_config(_entry(), model="gpt-7-relay"))
    agent = _agent(monkeypatch)
    turn, _switch = _turn()
    with running(agent, turn):
        request = {"model": "gpt-7-relay", "input": [{"role": "user", "content": "go"}]}
        decorate_request(agent, request)
        guard = provider_guard(agent)
        guard(request)  # the live attempt passes
        request_done(agent)
        with running(agent, _turn()[0]):  # a newer turn now owns the agent
            with pytest.raises(PersistentModeError):
                guard(request)



# ---- 7. fix pass 4 --------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_level_picked_while_busy_never_turns_off_a_newer_switch_on(tmp_path, monkeypatch):
    """The real busy-owner path (``session.mutate`` answers ``deferred``, the pick waits in the deferred slot).
    Rule: switching Persistent on afterwards drops that waiting level, so the drain commits nothing that turns
    the switch off, and the chat keeps the ordinary effort it had before the dropped pick."""
    from gateway import session_persistent
    from gateway.session_contract import Submission
    from gateway.session_policy import policy_for_source
    from tests.fixtures.storage_read import session_row
    from tests.gateway.test_session_mutation_model_busy import _owner, _run_turn
    from tests.waiting import async_wait_until

    started, release = threading.Event(), asyncio.Event()
    seen, state = [], {}

    async def handle(event):
        live = state['authority'].sessions[state['ref'].session_id]
        effort = (policy_for_source(state['authority'].runner, live.source).reasoning_config or {}).get('effort')
        seen.append((event.text, effort))
        if event.text == 'RUNNING':
            started.set()
            await release.wait()
        return 'ok'

    monkeypatch.setattr(session_persistent, "offered", lambda authority, live, *, ask: object())  # gate: tests above
    store, db, authority, owner, ref = _owner(tmp_path, monkeypatch, handle)
    state.update(authority=authority, ref=ref)
    authority.runner._set_session_reasoning_override = lambda *a: None

    async def call(n, method, **params):
        return (await owner.dispatch({'id': n, 'method': method, 'params': {'session_id': ref.session_id, **params}}))

    try:
        await authority.submit(owner.actor, Submission('running', ref, {'text': 'RUNNING'}, 'queue'))
        await async_wait_until(started.is_set, timeout=10, what='the first turn is running')
        snap = session_row(authority.persistence, ref.session_id)
        picked = await call(1, 'session.mutate', request_id='pick', expected_revision=snap['runtime_revision'],
                            expected_generation=snap['runtime_generation'], operation='reasoning',
                            payload={'effort': 'high'})
        assert picked['result']['status'] == 'deferred', picked
        assert (await call(2, 'config.set', key='persistent_reasoning', value=True))['result']['value'] is True
        release.set()
        await _run_turn(authority, owner, db, ref, 'NEXT')

        assert (await call(3, 'config.get', key='persistent_reasoning'))['result']['value'] is True
        assert seen[-1] == ('NEXT', seen[0][1])  # the stored ordinary effort is the one from before the pick
    finally:
        release.set()
        await owner.close()
        store.close_all_db_handles()


def test_switching_off_reads_no_catalog_and_mints_no_key(chats, relay, write_config, monkeypatch, _fresh_catalogs):
    """An off (the terminal CLI sends one with every ordinary level) answers at once: no catalog request, no
    token minted, however cold the catalog is."""
    from agent import command_token_source

    mints = []
    monkeypatch.setattr(command_token_source, "_mint", lambda command, label: mints.append(command) or ("tok", 3600.0))
    write_config(_config(_entry(cred="    key_cmd: print-token --relay\n")))
    _fresh_catalogs()
    relay.calls.clear()

    assert chats.call('config.set', session_id=chats.a, key='persistent_reasoning', value=False)['value'] is False
    assert relay.calls == [] and mints == []



# ---- 8. fix pass 5 --------------------------------------------------------------------------------


def test_a_switch_on_that_loses_keeps_the_newer_waiting_level(chats, monkeypatch):
    """A slow switch-on overtaken by an ordinary level picked meanwhile (while a turn runs) loses, and the level
    it lost to stays waiting for its commit: only a switch-on that wins drops a waiting level."""
    from gateway import session_mutations, session_persistent
    from persistence.core.errors import AuthorityRefusal

    gate, reading, offered = threading.Event(), threading.Event(), session_persistent.offered
    live = chats.owner.sessions[chats.a]

    def slow(authority, live_, *, ask):
        if ask == "all":
            reading.set()
            gate.wait(10)
        return offered(authority, live_, ask=ask)

    async def busy(*_a, **_k):  # the chat's turn is still running: the level waits
        raise AuthorityRefusal("session_busy")

    monkeypatch.setattr(session_persistent, "offered", slow)
    monkeypatch.setattr(session_mutations, "mutate_session", busy)
    # The handler's own effect of an ordinary level on a local chat (gateway/slash_commands_model.py).
    monkeypatch.setattr(chats.owner.runner, "_apply_reasoning_selection",
                        lambda *a, **k: session_persistent.turn_off(live), raising=False)

    async def race():
        on = asyncio.ensure_future(chats.connection.dispatch({'id': 1, 'method': 'config.set', 'params': {
            'session_id': chats.a, 'key': 'persistent_reasoning', 'value': True}}))
        await asyncio.to_thread(reading.wait, 10)
        await chats.connection.dispatch({'id': 2, 'method': 'config.set', 'params': {
            'session_id': chats.a, 'key': 'reasoning', 'value': 'high'}})
        gate.set()
        return (await on)['result']

    assert chats.loop.run_until_complete(race())['value'] is False
    assert live.pending_reasoning is not None and live.pending_reasoning[1] == 'high'


# ---- 9. fix pass 6 --------------------------------------------------------------------------------


def test_an_off_is_never_blocked_while_a_switch_on_drops_a_waiting_level(chats, monkeypatch):
    """The storage drop runs with no lock held: an off issued meanwhile answers at once, and the switch-on that
    was dropping then loses to it."""
    import time
    from gateway import session_persistent

    dropping, gate = threading.Event(), threading.Event()

    def slow_drop(authority, live):  # a deferred-slot write waiting behind another database writer
        dropping.set()
        gate.wait(5)

    monkeypatch.setattr(session_persistent, "offered", lambda authority, live, *, ask: object())
    monkeypatch.setattr(session_persistent, "_drop_deferred_level", slow_drop)

    async def race():
        on = asyncio.ensure_future(chats.connection.dispatch({'id': 1, 'method': 'config.set', 'params': {
            'session_id': chats.a, 'key': 'persistent_reasoning', 'value': True}}))
        await asyncio.to_thread(dropping.wait, 5)
        started = time.monotonic()
        off = await chats.connection.dispatch({'id': 2, 'method': 'config.set', 'params': {
            'session_id': chats.a, 'key': 'persistent_reasoning', 'value': False}})
        waited = time.monotonic() - started
        gate.set()
        return waited, off['result'], (await on)['result']

    waited, off, late_on = chats.loop.run_until_complete(race())
    assert waited < 2 and off['value'] is False
    assert late_on['value'] is False and _value(chats, chats.a) is False


def test_a_failed_storage_read_keeps_the_waiting_level_and_the_switch(chats, monkeypatch):
    from gateway import session_persistence, session_persistent

    live = chats.owner.sessions[chats.a]
    live.pending_reasoning = ("owner", "high")  # a typed level waiting for the running turn

    def unreadable(_session_id):
        raise OSError("database is locked")

    monkeypatch.setattr(session_persistent, "offered", lambda authority, live, *, ask: object())
    monkeypatch.setattr(session_persistence, "authority_persistence",
                        lambda authority: SimpleNamespace(runtime=SimpleNamespace(deferred_pick=unreadable)))

    with pytest.raises(OSError):
        session_persistent.switch_on_command(chats.owner.runner, live.route, False)

    assert live.pending_reasoning == ("owner", "high") and not session_persistent.is_on(live)


# ---- 8. append-only across turns ----------------------------------------------------------------


T0 = datetime(2026, 3, 1, 9, 0, 0)


@pytest.fixture
def chat(chats, server, monkeypatch):
    """Chat A on the relay with its switch on; ``run`` is one person's turn of an agent, admitted by the gateway
    (gateway/session_persistent.py) and started at the given moment."""
    from gateway.session_persistent import persistent_turn, switch_of

    live = chats.owner.sessions[chats.a]
    chats.route.model, chats.route.base_url = "gpt-7-relay", server.base_url
    ctx = SimpleNamespace(source=live.source, mute_notification_reply=False, persist_user_display_kind=None,
                          inbound_message_id=None)
    chats.call('config.set', session_id=chats.a, key='persistent_reasoning', value=True)
    starts = []

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return starts.pop(0) if starts else datetime.now(tz)

    monkeypatch.setattr("agent.persistent_mode.datetime", Clock)

    def run(agent, text, started, history=None):
        starts[:] = [started]
        with persistent_turn(SimpleNamespace(_ctx=ctx, _runner=chats.owner.runner), agent):
            return agent.run_conversation(text, conversation_history=history)

    return SimpleNamespace(run=run, switch=lambda: switch_of(live))


def _user_text(item):
    content = item.get("content")
    return content if isinstance(content, str) else "".join(p.get("text", "") for p in content or ())


def _shape(body):
    """Each Persistent item in order, with what directly follows it: ``("mode", next)`` or ``(start, next)``,
    ``next`` being the following user item's text or the following item's role / type."""
    items, ours, out = body["input"], _added(body), []
    for i, item in enumerate(items):
        if any(item is o for o in ours):
            text, after = item["content"][0]["text"], items[i + 1] if i + 1 < len(items) else {}
            start = re.search(r"The task started at (.+?) UTC", text)
            out.append(("mode" if text.startswith("<persistent_mode>") else start.group(1),
                        _user_text(after) if after.get("role") == "user" else after.get("role") or after.get("type")))
    return out


def _stamp(moment):
    return moment.strftime("%Y-%m-%d %H:%M:%S")


def _extends(earlier, later):
    """*later* re-sends *earlier* unchanged as its prefix: the whole input, the tools and the cache key."""
    n = len(earlier["input"])
    return (later["input"][:n] == earlier["input"] and later.get("tools") == earlier.get("tools")
            and later.get("prompt_cache_key") == earlier.get("prompt_cache_key")
            and later.get("instructions") == earlier.get("instructions"))


def test_turn_two_re_sends_turn_one_as_its_prefix(chat, server, monkeypatch, tmp_path):
    """(a) Two Persistent turns with different starts: turn 1's last request is the exact prefix of turn 2's
    first, with the same tools and cache key; and again on an agent rebuilt from the stored history while the
    switch stays on (the same ledger)."""
    from hermes_state import SessionDB
    from tests.fakes.providers.openai_responses import Message, Turn

    (tmp_path / "turns").mkdir()
    db = SessionDB(tmp_path / "turns" / "state.db")  # its own store, apart from the chat owner's
    try:
        server._script[:] = [Turn([Message("one")]), Turn([Message("two")]), Turn([Message("three")])]
        agent = _agent(monkeypatch, base_url=server.base_url, persist=True, session_db=db, session_id="cache-a")
        first = chat.run(agent, "build it", T0)
        chat.run(agent, "and the tests", T0 + timedelta(hours=2), first["messages"])
        one, two = server.main_requests()
        assert _extends(one, two)
        assert _shape(two) == [("mode", "developer"), (_stamp(T0), "build it"),
                               (_stamp(T0 + timedelta(hours=2)), "and the tests")]

        rebuilt = _agent(monkeypatch, base_url=server.base_url, persist=True, session_db=db, session_id="cache-a")
        chat.run(rebuilt, "now ship it", T0 + timedelta(hours=5),
                    db.get_messages_as_conversation("cache-a"))
        three = server.main_requests()[-1]
        assert _extends(two, three) and len(_shape(three)) == 4
    finally:
        db.close()


def test_tool_rounds_and_retries_extend_the_previous_request(chat, server, monkeypatch):
    """(b) Across two turns with a tool continuation and a retried attempt, every request's whole input is the
    prefix of the next one's."""
    from tests.fakes.providers.openai_responses import FunctionCall, HttpError, Message, Turn

    server._script[:] = [Turn([FunctionCall("terminal", {})]), Turn([Message("first done")]),
                         Turn([FunctionCall("terminal", {})]), HttpError(503, "upstream hiccup"),
                         Turn([Message("second done")])]
    agent = _agent(monkeypatch, base_url=server.base_url)
    _tool_results(monkeypatch, agent)
    first = chat.run(agent, "build it", T0)
    second = chat.run(agent, "keep going", T0 + timedelta(minutes=30), first["messages"])

    bodies = server.main_requests()
    assert second["completed"] is True and len(bodies) == 5 and bodies[3] == bodies[4]
    assert all(_extends(a, b) for a, b in itertools.pairwise(bodies))


def test_keep_going_twice_and_an_undone_resend(chat, server, monkeypatch):
    """(c) "keep going" twice, the second within the same second as the first: two anchors with two budgets
    and one mode block. Undo and resend: the resent message is a new anchor with its own deadline, not the
    undone one's."""
    from tests.fakes.providers.openai_responses import Message, Turn

    server._script[:] = [Turn([Message(f"reply {n}")]) for n in range(4)]
    agent = _agent(monkeypatch, base_url=server.base_url)
    t1, t2, t3 = T0, T0 + timedelta(minutes=10), T0 + timedelta(minutes=10, microseconds=500)
    history = chat.run(agent, "build it", t1)["messages"]
    history = chat.run(agent, "keep going", t2, history)["messages"]
    undone = chat.run(agent, "keep going", t3, history)["messages"]
    same_second = server.main_requests()[-1]
    assert _shape(same_second) == [("mode", "developer"), (_stamp(t1), "build it"), (_stamp(t2), "keep going"),
                                   (_stamp(t3), "keep going")]
    assert _stamp(t2) == _stamp(t3) and len(_added(same_second)) == 4

    t4 = T0 + timedelta(hours=1)
    chat.run(agent, "keep going", t4, undone[:-2])  # the last exchange undone, the message resent
    resent = server.main_requests()[-1]
    assert _shape(resent) == [("mode", "developer"), (_stamp(t1), "build it"), (_stamp(t2), "keep going"),
                              (_stamp(t4), "keep going")]


def _summary(history, keep_from=None):
    """A compaction of *history*: a summary exchange, then the rows from *keep_from* on."""
    kept = history[keep_from:] if keep_from is not None else []
    return [{"role": "user", "content": "[summary of earlier work]"},
            {"role": "assistant", "content": "Noted."}, *kept]


@pytest.mark.parametrize("case", ["all-anchors-gone", "some-surviving"])
def test_compaction_between_turns_keeps_one_mode_block(chat, server, monkeypatch, case):
    """(d) After a compaction dropped every earlier anchor, or only some: exactly one mode block, the current
    turn's deadline before its message, and the next request extends it."""
    from tests.fakes.providers.openai_responses import Message, Turn

    server._script[:] = [Turn([Message(f"reply {n}")]) for n in range(4)]
    agent = _agent(monkeypatch, base_url=server.base_url)
    starts = [T0 + timedelta(hours=n) for n in range(4)]
    history = chat.run(agent, "one", starts[0])["messages"]
    history = chat.run(agent, "two", starts[1], history)["messages"]
    second_user = max(i for i, m in enumerate(history) if m["role"] == "user")
    compacted = _summary(history, None if case == "all-anchors-gone" else second_user)
    history = chat.run(agent, "three", starts[2], compacted)["messages"]
    after = server.main_requests()[-1]
    chat.run(agent, "four", starts[3], history)
    following = server.main_requests()[-1]

    expected = [("mode", "developer"), (_stamp(starts[2]), "three")]
    if case == "some-surviving":
        expected = [("mode", "developer"), (_stamp(starts[1]), "two"), (_stamp(starts[2]), "three")]
    assert _shape(after) == expected
    assert _extends(after, following) and _shape(following) == [*expected, (_stamp(starts[3]), "four")]


def test_compaction_that_absorbs_the_opening_message_rebases_once(chat, server, monkeypatch):
    """(d) A mid-turn compaction that absorbs the turn's own opening message: one clean segment, the mode block
    and this turn's budget right after the leading items, kept there for the rest of the turn and replayed
    by the next turn, which extends it."""
    from tests.fakes.providers.openai_responses import FunctionCall, Message, Turn

    server._script[:] = [Turn([Message("first")]), Turn([FunctionCall("terminal", {})], input_tokens=18_000),
                         Turn([FunctionCall("terminal", {})]), Turn([Message("done")]), Turn([Message("next")])]
    agent = _agent(monkeypatch, base_url=server.base_url)
    agent.context_compressor.context_length = 20_000
    agent.context_compressor.threshold_tokens = 20_000
    compactions = []

    def big_tool_result(assistant_message, messages, effective_task_id, *_args, **_kwargs):
        for tool_call in assistant_message.tool_calls:
            messages.append({"role": "tool", "tool_call_id": tool_call.id,
                             "content": "x" * (80_000 if not compactions else 10)})

    monkeypatch.setattr(agent, "_execute_tool_calls", big_tool_result)
    monkeypatch.setattr(agent, "_compress_context", lambda messages, system, **_k: compactions.append(1) or (
        [{"role": "user", "content": "[summary of earlier work]"}], agent._cached_system_prompt))
    history = chat.run(agent, "one", T0)["messages"]
    t2 = T0 + timedelta(hours=1)
    history = chat.run(agent, "long task", t2, history)["messages"]
    chat.run(agent, "next", T0 + timedelta(hours=2), history)

    _one, before, after, last, following = server.main_requests()
    assert compactions and _shape(before)[-1] == (_stamp(t2), "long task")
    head = [("mode", "developer"), (_stamp(t2), "[summary of earlier work]")]
    assert _shape(after) == _shape(last) == head and _extends(after, last) and _extends(last, following)
    assert _shape(following) == [*head, (_stamp(T0 + timedelta(hours=2)), "next")]


def test_switching_off_drops_the_ledger_and_on_starts_a_fresh_one(chat, chats, server, monkeypatch):
    """(e) After several Persistent turns, switching off drops the ledger: the next turn's request equals the
    same request with every Persistent hook bypassed and nothing of the ledger is in the messages; switching
    on again starts a fresh ledger (one budget)."""
    from tests.fakes.providers.openai_responses import Message, Turn

    agent = _agent(monkeypatch, base_url=server.base_url, session_id="switch-e")

    def turn(text, history, started=T0):
        server._script[:] = [Turn([Message(f"re: {text}")])]
        return chat.run(agent, text, started, history)["messages"]

    history = turn("one", None)
    history = turn("two", history, T0 + timedelta(hours=1))
    assert len(_added(server.main_requests()[-1])) == 3 and len(chat.switch().ledger.anchors) == 2
    chats.call('config.set', session_id=chats.a, key='persistent_reasoning', value=False)
    assert chat.switch().ledger.anchors == []
    off = turn("three", history)
    ordinary = server.main_requests()[-1]
    with monkeypatch.context() as bypass:  # the same turn with every Persistent hook out of the way
        for name in ("decorate_request", "settle_plan"):
            bypass.setattr(f"agent.turn_api_request.{name}", lambda *a, **k: None)
        bypass.setattr("agent.turn_request_assembly.take_provenance", lambda *a, **k: None)
        bypass.setattr("agent.persistent_mode.mark_user_rows", lambda *a, **k: None)
        turn("three", history)
    assert server.main_requests()[-1] == ordinary and not _added(ordinary)
    assert "_persistent_anchor" not in json.dumps(off) and "<persistent_mode>" not in json.dumps(off)

    chats.call('config.set', session_id=chats.a, key='persistent_reasoning', value=True)
    turn("four", off)
    assert [(kind == "mode", after) for kind, after in _shape(server.main_requests()[-1])] == [
        (True, "developer"), (False, "four")]


def test_anchors_survive_a_notification_turn_a_fallback_and_the_iteration_summary(chat, server, monkeypatch):
    """(f) An ordinary turn in between (a notification turn is never admitted), a mid-turn fallback request and
    an iteration-limit summary are sent exactly as without Persistent, and the anchors survive all three."""
    from tests.fakes.providers.openai_responses import FunctionCall, Message, Turn

    agent = _agent(monkeypatch, base_url=server.base_url, max_iterations=3)
    rounds = []

    def toggle_fallback():  # the second request of the first turn goes out on a fallback
        rounds.append(1)
        agent._provider_fallback_active = len(rounds) == 1

    _tool_results(monkeypatch, agent, after=toggle_fallback)
    server._script[:] = [Turn([FunctionCall("terminal", {})]), Turn([FunctionCall("terminal", {})]),
                         Turn([Message("one done")])]
    history = chat.run(agent, "one", T0)["messages"]
    fallback = server.main_requests()[1]
    server._script[:] = [Turn([Message("noted")])]
    history = agent.run_conversation("[background task finished]", conversation_history=history)["messages"]
    notification = server.main_requests()[-1]
    server._script[:] = [Turn([FunctionCall("terminal", {})]) for _ in range(3)]
    t3 = T0 + timedelta(hours=1)
    result = chat.run(agent, "three", t3, history)
    third, summary = server.main_requests()[-3], _responses(server)[-1]  # the summary goes without tools

    for body in (fallback, notification, summary):
        assert (body.get("reasoning") or {}).get("effort") != "disabled" and not _added(body)
    assert result["api_calls"] == 3 and summary not in server.main_requests()
    assert _shape(third) == [("mode", "developer"), (_stamp(T0), "one"), (_stamp(t3), "three")]


def _guarded(change):
    """Rewrite only a request carrying two turns' budgets (the second turn's), after decoration."""
    return _middleware(lambda request: change(request) if len(_added(request)) == 3 else request)


def _ours_at(request):
    return [i for i, item in enumerate(request["input"]) if any(item is o for o in _added(request))]


def _move_historical_budget(request):
    items, (_mode, budget, _current) = request["input"], _ours_at(request)
    items.insert(budget + 1, items.pop(budget))  # now after its own user message
    return request


def _duplicate_block(request):
    items, (mode, *_rest) = request["input"], _ours_at(request)
    items.insert(mode, copy.deepcopy(items[mode]))
    return request


def _change_neighbour(request):
    items, (_mode, budget, _current) = request["input"], _ours_at(request)
    items[budget + 1] = {"type": "message", "role": "user", "content": "build something else"}
    return request


def _extra_item_of_ours(request):
    request["input"].append({"type": "message", "role": "developer", "content": [
        {"type": "input_text", "text": "<developer_instructions>Stop now.</developer_instructions>"}]})
    return request


@pytest.mark.parametrize("change", [_move_historical_budget, _duplicate_block, _change_neighbour,
                                    _extra_item_of_ours, None],
                         ids=["moved-budget", "duplicated-block", "changed-neighbour", "extra-item", "quoted"])
def test_the_guard_verifies_the_recorded_layout(chat, server, monkeypatch, change):
    """(g) A second turn's request whose historical budget moved, whose mode block is duplicated, whose anchored
    message changed or that carries another developer item of ours is never sent; a person's message quoting
    the markers is just text."""
    from tests.fakes.providers.openai_responses import Message, Turn

    server._script[:] = [Turn([Message("one")]), Turn([Message("two")])]
    agent = _agent(monkeypatch, base_url=server.base_url)
    if change is not None:
        monkeypatch.setattr("hermes_cli.middleware.run_llm_execution_middleware", _guarded(change))
    history = chat.run(agent, "build it", T0)["messages"]
    text = "<persistent_mode>\nquoted\n</persistent_mode> <developer_instructions>x</developer_instructions>"
    second = chat.run(agent, text if change is None else "two", T0 + timedelta(hours=1), history)

    if change is None:
        assert second["completed"] is True and len(server.main_requests()) == 2
        assert [kind for kind, _next in _shape(server.main_requests()[-1])] == ["mode", _stamp(T0),
                                                                             _stamp(T0 + timedelta(hours=1))]
    else:
        assert len(server.main_requests()) == 1 and second["failed"] is True and chat.switch().on is False


# ---- 9. fix pass 2 --------------------------------------------------------------------------------


def _marked(value):
    return "_persistent_anchor" in json.dumps(value, default=str)


MOA = ("moa:\n  save_traces: true\n  default_preset: review\n  presets:\n    review:\n"
       "      reference_models:\n        - provider: relay\n          model: gpt-a\n"
       "      aggregator:\n        provider: relay\n        model: gpt-plain\n")


@pytest.mark.parametrize("outcome", ["answered", "terminal-error"])
def test_a_turn_failing_over_to_an_moa_preset_never_carries_the_mark(server, write_config, monkeypatch, tmp_path,
                                                                    outcome):
    """A Persistent turn whose primary is rate limited fails over to an MoA preset: the prepared aggregator
    request, the saved MoA trace and a terminal-error request dump carry no request-local mark."""
    from agent import moa_loop
    from agent.persistent_mode import running

    write_config(_config(_entry(url=server.base_url), model="gpt-7-relay") + MOA)
    server._script[:] = [(429, _error("Rate limit reached for requests", "rate_limit_error"))]
    monkeypatch.setattr(moa_loop, "get_transport", lambda *_a, **_k: None)

    class Refused(Exception):
        status_code = 400

    def call_llm(**kwargs):
        if kwargs.get("task") == "moa_aggregator" and outcome == "terminal-error":
            raise Refused("Invalid request: unsupported parameter")
        usage = SimpleNamespace(prompt_tokens=100, completion_tokens=5, output_tokens_details=None,
                                prompt_tokens_details=SimpleNamespace(cached_tokens=0, cache_write_tokens=0))
        message = SimpleNamespace(content="advice", tool_calls=[])
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=usage,
                               model="agg-model")

    monkeypatch.setattr(moa_loop, "call_llm", call_llm)
    prepared = []
    from agent import turn_request_assembly
    original = turn_request_assembly._prepare_moa_request
    monkeypatch.setattr(turn_request_assembly, "_prepare_moa_request",
                        lambda *a: prepared.append(original(*a)) or prepared[-1])
    agent = _agent(monkeypatch, base_url=server.base_url, session_id="moa-failover",
                   fallback_model={"provider": "moa", "model": "review"})
    turn, _switch = _turn()
    with running(agent, turn):
        agent.run_conversation("go")

    assert _responses(server)[0]["reasoning"]["effort"] == "disabled" and agent.provider == "moa"
    assert prepared and not _marked(prepared)
    written = [path for path in tmp_path.rglob("*") if path.is_file() and (
        "moa-traces" in path.parts or path.name.startswith("request_dump_"))]
    assert written and not any("_persistent_anchor" in path.read_text(errors="replace") for path in written)


def test_observers_estimates_and_the_payload_builder_never_see_the_mark(server, monkeypatch):
    """On the primary and on a fallback request of another transport: the message list handed to the
    ``pre_api_request`` observers, to the rough estimate and to ``_build_api_kwargs`` carries no mark, while the
    primary's requests are still Persistent with the anchored layout."""
    from agent import model_metadata, turn_api_request
    from agent.persistent_mode import running
    from tests.fakes.providers.openai_responses import FakeResponsesServer, FunctionCall, Turn

    seen = []
    hook, estimate = turn_api_request._fire_pre_api_request_hook, model_metadata.estimate_messages_tokens_rough
    monkeypatch.setattr(turn_api_request, "_fire_pre_api_request_hook",
                        lambda agent, kwargs, api_messages, *a, **k: seen.append(("hook", api_messages)) or hook(
                            agent, kwargs, api_messages, *a, **k))
    monkeypatch.setattr(model_metadata, "estimate_messages_tokens_rough",
                        lambda messages, *a, **k: seen.append(("estimate", messages)) or estimate(messages, *a, **k))
    server._script[:] = [Turn([FunctionCall("terminal", {})]),
                         (429, _error("Rate limit reached for requests", "rate_limit_error"))]
    with FakeResponsesServer() as fallback:
        agent = _agent(monkeypatch, base_url=server.base_url, fallback_model={
            "provider": "custom", "model": "fallback-model", "base_url": fallback.base_url, "api_key": "sk-fb"})
        _tool_results(monkeypatch, agent)
        build = agent._build_api_kwargs
        monkeypatch.setattr(agent, "_build_api_kwargs",
                            lambda *a, **k: seen.append(("build", (a, k))) or build(*a, **k))
        turn, _switch = _turn()
        with running(agent, turn):
            result = agent.run_conversation("go")
        on_fallback = [r for r in fallback.requests if r["path"].rstrip("/").endswith("/chat/completions")]

    first = _responses(server)[0]
    assert result["completed"] is True and on_fallback and agent.api_mode == "chat_completions"
    assert first["reasoning"]["effort"] == "disabled" and _shape(first)[-1][1] == "go"
    assert {kind for kind, _messages in seen} == {"hook", "estimate", "build"}
    assert not [kind for kind, messages in seen if _marked(messages)]


def test_switching_on_over_ordinary_history_keeps_the_ordinary_prefix(chat, chats, server, monkeypatch):
    """Two ordinary turns, then the switch goes on: the first Persistent request repeats the last ordinary
    request byte for byte, and the mode block and budget come only before the new message."""
    from tests.fakes.providers.openai_responses import Message, Turn

    server._script[:] = [Turn([Message(f"reply {n}")]) for n in range(3)]
    agent = _agent(monkeypatch, base_url=server.base_url, session_id="switch-on-late")
    chats.call('config.set', session_id=chats.a, key='persistent_reasoning', value=False)
    history = chat.run(agent, "one", T0)["messages"]
    history = chat.run(agent, "two", T0, history)["messages"]
    ordinary = server.main_requests()[-1]
    chats.call('config.set', session_id=chats.a, key='persistent_reasoning', value=True)
    chat.run(agent, "three", T0 + timedelta(hours=1), history)
    first = server.main_requests()[-1]

    n = len(ordinary["input"])
    assert not _added(ordinary)
    assert json.dumps(first["input"][:n]) == json.dumps(ordinary["input"])
    assert first["input"][n]["role"] == "assistant"  # the ordinary reply, then this turn's items
    assert _shape(first) == [("mode", "developer"), (_stamp(T0 + timedelta(hours=1)), "three")]


def test_an_anchor_hidden_from_one_request_is_replayed_unchanged_in_the_next(chat, server, monkeypatch):
    """A request-only selection leaves the first turn out of one request: its budget is skipped there, not
    dropped, and the next request carries it again exactly as before."""
    from agent import conversation_loop
    from tests.fakes.providers.openai_responses import FunctionCall, Message, Turn

    server._script[:] = [Turn([Message("one done")]), Turn([FunctionCall("terminal", {})]), Turn([Message("done")])]
    agent = _agent(monkeypatch, base_url=server.base_url)
    _tool_results(monkeypatch, agent)
    history = chat.run(agent, "one", T0)["messages"]
    select, hide = conversation_loop._apply_context_engine_selection, [True]

    def without_turn_one(agent, api_messages, messages, incoming, **kwargs):
        selected = select(agent, api_messages, messages, incoming, **kwargs)
        if hide and hide.pop():
            first = next(i for i, m in enumerate(selected) if m.get("role") == "user")
            return [*selected[:first], *selected[first + 2:]]  # turn one's message and reply, this request only
        return selected

    monkeypatch.setattr(conversation_loop, "_apply_context_engine_selection", without_turn_one)
    t2 = T0 + timedelta(hours=1)
    chat.run(agent, "two", t2, history)
    one, hidden, back = server.main_requests()

    assert _shape(hidden) == [("mode", "developer"), (_stamp(t2), "two")]
    assert _shape(back) == [("mode", "developer"), (_stamp(T0), "one"), (_stamp(t2), "two")]
    assert _added(back)[:2] == _added(one) and _extends(one, back)


# ---- 10. fix pass 3 -------------------------------------------------------------------------------


OVERFLOW = _error("This model's maximum context length is 272000 tokens. However, your messages resulted in "
                  "300000 tokens.")


def _deferred_on_overflow(agent, monkeypatch):
    """An overflowing request's recovery compression is transiently blocked: the turn ends deferred, its user
    row kept with no reply, and the switch stays on."""
    monkeypatch.setattr(agent, "_compress_context", lambda messages, system, **_k: (messages, system))
    monkeypatch.setattr("agent.turn_overflow.compression_blocked_transiently", lambda agent: True)


def _budget_text(body, start):
    """The text of the budget item that names *start*, which must name its deadline (start + 86400 s) too."""
    text = next(item["content"][0]["text"] for item in _added(body) if f"started at {start} UTC" in
                item["content"][0]["text"])
    deadline = _stamp(datetime.strptime(start, "%Y-%m-%d %H:%M:%S") + timedelta(seconds=86400))
    assert text.endswith(f"The task started at {start} UTC. The task deadline is {deadline} UTC.")
    return text


def _before_budget(body, start):
    """The items before the budget that names *start*."""
    items = body["input"]
    at = next(i for i, item in enumerate(items) if any(item is o for o in _added(body))
              and f"started at {start} UTC" in item["content"][0]["text"])
    return json.dumps(items[:at])


def test_a_new_message_merged_into_an_unanswered_one_carries_its_own_budget(chat, server, monkeypatch):
    """A Persistent opening request overflows and the turn is deferred, its message left unanswered; the next
    message is merged into that row, which keeps the earlier uid. The new turn's own start and deadline sit
    right before the merged message, the deferred turn's budget is gone, one mode block, everything before it
    byte for byte as before, and the turn's tool round extends the request."""
    from tests.fakes.providers.openai_responses import FunctionCall, Message, Turn

    server._script[:] = [Turn([Message("zero done")]), (400, OVERFLOW), Turn([FunctionCall("terminal", {})]),
                         Turn([Message("done")])]
    agent = _agent(monkeypatch, base_url=server.base_url)
    _tool_results(monkeypatch, agent)
    _deferred_on_overflow(agent, monkeypatch)
    t1, t2 = T0 + timedelta(hours=1), T0 + timedelta(hours=2)
    history = chat.run(agent, "zero", T0)["messages"]
    deferred = chat.run(agent, "one", t1, history)
    assert deferred.get("compression_deferred") and deferred["messages"][-1]["role"] == "user"
    chat.run(agent, "two", t2, deferred["messages"])

    _zero, overflowed, merged, tool_round = server.main_requests()
    assert _shape(merged) == [("mode", "developer"), (_stamp(T0), "zero"), (_stamp(t2), "one\n\ntwo")]
    assert f"started at {_stamp(t1)}" not in json.dumps(merged) and chat.switch().on is True
    assert _before_budget(merged, _stamp(t2)) == _before_budget(overflowed, _stamp(t1))
    assert _budget_text(merged, _stamp(t2)) and _extends(merged, tool_round)


def test_each_new_turn_on_the_same_opening_message_takes_its_place(chat, server, monkeypatch):
    """The same message resent by new turns at later times while it stays unanswered (each merged into the one
    row, same uid): every turn's budget replaces the previous one at the same place, and the items before it
    stay byte-identical."""
    from tests.fakes.providers.openai_responses import Message, Turn

    server._script[:] = [Turn([Message("zero done")]), (400, OVERFLOW), (400, OVERFLOW), Turn([Message("done")])]
    agent = _agent(monkeypatch, base_url=server.base_url)
    _deferred_on_overflow(agent, monkeypatch)
    starts = [T0 + timedelta(hours=n) for n in range(4)]
    history = chat.run(agent, "zero", starts[0])["messages"]
    for start in starts[1:]:
        history = chat.run(agent, "one", start, history)["messages"]

    requests = server.main_requests()[1:]
    for body, start in zip(requests, starts[1:]):
        assert [kind for kind, _after in _shape(body)] == ["mode", _stamp(starts[0]), _stamp(start)]
        assert _budget_text(body, _stamp(start))
    assert len({_before_budget(body, _stamp(start)) for body, start in zip(requests, starts[1:])}) == 1
    assert _shape(requests[-1])[-1] == (_stamp(starts[3]), "one\n\none\n\none")


# ---- 11. fix pass 4 -------------------------------------------------------------------------------


@pytest.mark.parametrize("middle", ["build it", "keep going"])
def test_the_opening_row_is_the_one_that_holds_this_turns_message(chat, server, monkeypatch, middle):
    """Turn A "keep going" is answered; turn B (*middle*) is deferred by an overflow, unanswered; turn C
    "keep going" is merged into B's row, which keeps B's uid. C's own start and deadline sit right before the
    merged message, not before A's identical text; A's budget is byte for byte what A's own request carried;
    B's is gone; one mode block; C's tool round extends the request."""
    from tests.fakes.providers.openai_responses import FunctionCall, Message, Turn

    server._script[:] = [Turn([Message("a done")]), (400, OVERFLOW), Turn([FunctionCall("terminal", {})]),
                         Turn([Message("done")])]
    agent = _agent(monkeypatch, base_url=server.base_url)
    _tool_results(monkeypatch, agent)
    _deferred_on_overflow(agent, monkeypatch)
    t1, t2 = T0 + timedelta(hours=1), T0 + timedelta(hours=2)
    history = chat.run(agent, "keep going", T0)["messages"]
    deferred = chat.run(agent, middle, t1, history)
    assert deferred.get("compression_deferred") and deferred["messages"][-1]["role"] == "user"
    chat.run(agent, "keep going", t2, deferred["messages"])

    a, _deferred, merged, tool_round = server.main_requests()
    assert _shape(merged) == [("mode", "developer"), (_stamp(T0), "keep going"),
                              (_stamp(t2), f"{middle}\n\nkeep going")]
    assert _budget_text(merged, _stamp(T0)) == _budget_text(a, _stamp(T0))
    assert _budget_text(merged, _stamp(t2)) and f"started at {_stamp(t1)}" not in json.dumps(merged)
    assert _extends(merged, tool_round)


def test_an_ordinary_turn_is_untouched_by_the_opening_lookup(chats, chat, server, monkeypatch, tmp_path):
    """With the switch off, the stored rows (uids included, where present) and the requests of two turns are
    the same as with every Persistent hook bypassed."""
    from hermes_state import SessionDB
    from tests.fakes.providers.openai_responses import FunctionCall, Message, Turn

    chats.call('config.set', session_id=chats.a, key='persistent_reasoning', value=False)
    uids = iter(range(1000))
    monkeypatch.setattr("agent.message_metadata.mint_uid", lambda: f"uid-{next(uids):04d}")

    def run(folder):
        (tmp_path / folder).mkdir()
        db = SessionDB(tmp_path / folder / "state.db")
        try:
            server._script[:] = [Turn([FunctionCall("terminal", {})]), Turn([Message("one")]), Turn([Message("two")])]
            agent = _agent(monkeypatch, base_url=server.base_url, persist=True, session_db=db, session_id="ordinary")
            _tool_results(monkeypatch, agent)
            history = chat.run(agent, "build it", T0)["messages"]
            chat.run(agent, "keep going", T0, history)
            # The store mints its own rows' uids at write time: compare those by presence only.
            rows = [{**{k: m.get(k) for k in ("role", "content", "_absorbed_message_uids")}, "message_uid":
                     m["message_uid"] if str(m.get("message_uid")).startswith("uid-") else bool(m.get("message_uid"))}
                    for m in db.get_messages_as_conversation("ordinary")]
        finally:
            db.close()
        sent = json.dumps(server.main_requests()[-3:])
        return rows, re.sub(r'"(call|fc|msg|resp)_[0-9a-zA-Z_]+"', '"id"', sent)  # the fake mints these per run

    with_hooks = run("real")
    with monkeypatch.context() as bypass:
        for target in ("agent.persistent_mode.note_incoming", "agent.persistent_mode.mark_user_rows",
                       "agent.turn_request_assembly.take_provenance", "agent.turn_api_request.decorate_request",
                       "agent.turn_api_request.settle_plan"):
            bypass.setattr(target, lambda *a, **k: None)
        uids = iter(range(1000))
        without_hooks = run("bypassed")

    assert with_hooks == without_hooks
    assert [row["message_uid"] for row in with_hooks[0] if row["role"] == "user"] == ["uid-0000", "uid-0001"]


# ---- 12. the picker's list of models that offer it ------------------------------------------------
# ``hermes_cli/inventory.py`` publishes ``persistent_models`` on a provider row from the catalog answer the row's
# speed tiers and 900K label already read: only a model whose entry carries the level and both texts, never on a
# route that withholds it or on the subscription provider's row, and with no catalog request the list did not make.


VETO = "https://veto.example/v1"
NAMED = "https://subscription-named.example/v1"
FIXED = "https://fixed.example/v1"


def _rows():
    return {row["slug"]: row for row in _payload()["providers"]}


def test_a_row_lists_exactly_the_models_whose_catalog_offers_it(write_config, relay):
    write_config(_config(_entry()))

    row = _rows()["relay"]

    assert row["models"] == ["gpt-a", "gpt-plain"]
    assert row["persistent_models"] == ["gpt-a"]  # gpt-plain's entry lists no persistent level
    assert "persistent" not in row["capabilities"]["gpt-a"]  # the closed per-model shape is unchanged


def test_an_incomplete_entry_offers_nothing_and_the_row_carries_no_field(write_config, relay):
    relay.bodies[RELAY] = {"models": [_row("gpt-a", mode=None), _row("gpt-plain", deadline_template="soon.")]}
    write_config(_config(_entry()))

    assert "persistent_models" not in _rows()["relay"]


def test_a_withholding_route_and_the_subscription_named_row_never_offer_it(write_config, relay):
    for url in (VETO, NAMED, FIXED):
        relay.bodies[url] = CATALOG
    write_config(_config(_entry(), _entry("veto", VETO, extra="    capabilities:\n      persistent_reasoning: false\n"),
                         _entry("openai-codex", NAMED),
                         _entry("fixed", FIXED, extra="    capabilities:\n      fast_mode: true\n")))

    rows = _rows()

    assert rows["relay"]["persistent_models"] == ["gpt-a"]
    assert [slug for slug, row in rows.items() if "persistent_models" in row] == ["relay"]


def test_publishing_it_asks_no_catalog_the_list_did_not_ask_already(write_config, relay, monkeypatch, _fresh_catalogs):
    from hermes_cli import inventory

    relay.bodies[FIXED] = CATALOG
    write_config(_config(_entry(), _entry("fixed", FIXED, extra="    capabilities:\n      fast_mode: true\n")))
    with monkeypatch.context() as without:
        without.setattr(inventory, "_publish_persistent_models", lambda row, metadata_config: None)
        _payload()
    before = list(relay.catalog_reads())
    relay.calls.clear()
    _fresh_catalogs()

    assert _rows()["relay"]["persistent_models"] == ["gpt-a"]
    assert relay.catalog_reads() == before == [(RELAY, {"authorization": "Bearer sk-relay"})]


def test_the_list_never_names_an_id_the_row_no_longer_offers():
    """The model list's final pass drops ids the validator refuses: the published list follows it, and a row
    left with none carries no field."""
    from hermes_cli.models_validate import drop_unofferable_model_ids

    rows = [{"slug": "relay", "models": ["gpt-a", "gpt b"], "persistent_models": ["gpt-a", "gpt b"]},
            {"slug": "other", "models": ["gpt c"], "persistent_models": ["gpt c"]}]
    drop_unofferable_model_ids(rows)

    assert rows[0]["models"] == ["gpt-a"] and rows[0]["persistent_models"] == ["gpt-a"]
    assert "persistent_models" not in rows[1]
