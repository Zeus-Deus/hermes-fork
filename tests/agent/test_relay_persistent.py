"""Persistent mode on a custom Responses endpoint, offered and worded by that endpoint's own catalog.

A ``providers:`` entry with ``transport: codex_responses`` whose ``/models`` catalog lists the
``persistent`` reasoning level and publishes ``model_messages.persistent_instructions`` and
``model_messages.persistent_turn_budget`` offers a per-chat switch. The switch lives in the live chat only.
While it is on, every request of a person's turn goes out with ``reasoning.effort = "disabled"`` and two
developer items (the mode, then the turn budget with its deadline); nothing is stored anywhere.
"""
import asyncio
import copy
from datetime import datetime, timedelta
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


def _agent(monkeypatch, base_url=RELAY, model="gpt-7-relay", **extra):
    import run_agent
    _patch_tools(monkeypatch)
    agent = run_agent.AIAgent(model=model, provider="custom", api_mode="codex_responses", base_url=base_url,
                              api_key="sk-relay", quiet_mode=True, max_iterations=6, skip_context_files=True,
                              skip_memory=True, reasoning_config={"enabled": True, "effort": "high"}, **extra)
    agent._cleanup_task_resources = lambda task_id: None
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
    def rewrite(request, next_call, **_context):
        return next_call(change(copy.deepcopy(request)))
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


@pytest.mark.parametrize("case", [
    "not-offered", "override-model", "extra-body-model", "extra-body-input", "extra-body-reasoning", "extra-body-include",
    "middleware-model", "middleware-swap", "middleware-move", "middleware-merge", "middleware-include",
    "relay-intercept"])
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
                  "middleware-include": _drop_include}[case]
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
