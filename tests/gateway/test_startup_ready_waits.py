"""READY waits only for work somebody is owed.

Desktop shows its chat list once the gateway is READY. The turn-machinery warm-up (#99373) held READY on
every start, with no turn to run. Still no turn or inbound message runs on cold machinery.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import gateway.run as gateway_run
from gateway.platforms.base import MessageEvent, MessageType
from tests.gateway.restart_test_helpers import make_restart_runner, make_restart_source
from tests.waiting import async_wait_until


def _boot_runner(monkeypatch):
    runner, adapter = make_restart_runner()
    runner._startup_restore_in_progress = True
    runner._startup_restore_queue = []
    runner._startup_restore_tasks = []
    runner._session_db_init_error = None
    runner._start_post_connect_services = AsyncMock()
    runner._claim_pending_obligations = AsyncMock(return_value=[])
    runner._send_restart_notification = AsyncMock()
    runner._replay_pending_planned_restart_notification = AsyncMock()
    runner._redeliver_claimed_obligations = AsyncMock(return_value=0)
    runner._schedule_resume_pending_sessions = lambda platform=None: 0
    runner._send_session_db_warning_notifications = AsyncMock()
    monkeypatch.setattr(gateway_run, "_restart_notification_pending", lambda: False)
    monkeypatch.setattr(gateway_run, "_planned_restart_notification_pending", lambda: False)
    monkeypatch.setattr("gateway.shutdown_flush.recover_gateway_pending", lambda runner: 0)
    monkeypatch.setattr("gateway.run_runtime.recover_gateway_native_sessions", AsyncMock())
    monkeypatch.setattr("gateway.cron_store_notices.install_cron_store_notices", lambda *a: None)
    monkeypatch.setattr("hermes_cli.mem_trim.freeze_boot_heap", lambda **k: None)
    return runner, adapter


@pytest.mark.asyncio
async def test_ready_does_not_wait_for_the_warmup_but_inbound_still_does(monkeypatch):
    runner, adapter = _boot_runner(monkeypatch)
    warm = asyncio.Event()
    runner._startup_warmup_task = asyncio.create_task(warm.wait())
    handled: list[str] = []

    async def handle(event):
        handled.append(event.text)

    adapter.handle_message = handle

    await asyncio.wait_for(runner._start_finish_wiring(0), timeout=10)

    early = MessageEvent(text="early-bird", message_type=MessageType.TEXT,
                         source=make_restart_source(chat_id="fresh-boot-chat"))
    assert await runner._handle_message(early) is None
    assert runner._startup_restore_queue == [early]
    assert handled == []

    warm.set()
    await async_wait_until(lambda: not runner._startup_restore_in_progress)
    assert handled == ["early-bird"]


@pytest.mark.asyncio
async def test_a_message_parked_during_boot_holds_an_idle_restart(monkeypatch):
    """It lives in memory only, so a restart that took the gateway for idle would lose it."""
    from gateway.run_watchers_idle import any_buffered_input
    runner, adapter = _boot_runner(monkeypatch)
    adapter.handle_message = AsyncMock()
    warm = asyncio.Event()
    runner._startup_warmup_task = asyncio.create_task(warm.wait())
    await asyncio.wait_for(runner._start_finish_wiring(0), timeout=10)
    assert any_buffered_input(runner) is False

    await runner._handle_message(MessageEvent(
        text="early-bird", message_type=MessageType.TEXT, source=make_restart_source(chat_id="c-1")))
    assert any_buffered_input(runner) is True

    warm.set()
    await async_wait_until(lambda: not runner._startup_restore_in_progress)
    assert any_buffered_input(runner) is False


@pytest.mark.asyncio
async def test_a_stuck_warmup_is_waited_for_once(monkeypatch):
    from gateway.session_runtime_workers import await_boot_warmup
    monkeypatch.setenv("HERMES_STARTUP_WARMUP_TIMEOUT", "0.05")
    runner, _adapter = make_restart_runner()
    stuck = runner._startup_warmup_task = asyncio.create_task(asyncio.Event().wait())
    waits: list[float] = []
    real_wait = runner._wait_bounded_or_release

    async def counted(tasks, timeout, *args, **kwargs):
        waits.append(timeout)
        return await real_wait(tasks, timeout, *args, **kwargs)

    runner._wait_bounded_or_release = counted
    for _turn in range(3):
        await asyncio.wait_for(await_boot_warmup(runner), timeout=10)
    assert len(waits) == 1
    assert not stuck.done()
    stuck.cancel()


@pytest.mark.asyncio
async def test_a_turn_claimed_before_the_warmup_ends_waits_for_it(monkeypatch):
    from gateway import session_ingress
    warm = asyncio.Event()
    runner, _adapter = make_restart_runner()
    runner._startup_warmup_task = asyncio.create_task(warm.wait())
    ran: list[str] = []

    async def claimed(authority, ref, row):
        ran.append(row["admission_id"])
        return "done"

    monkeypatch.setattr(session_ingress, "_execute_claimed", claimed)
    turn = asyncio.create_task(session_ingress.execute_admission(
        SimpleNamespace(runner=runner), SimpleNamespace(session_id="s-1"), {"admission_id": "a-1"}))
    for _ in range(5):
        await asyncio.sleep(0)
    assert ran == []

    warm.set()
    assert await asyncio.wait_for(turn, timeout=10) == "done"
    assert ran == ["a-1"]


@pytest.mark.asyncio
@pytest.mark.parametrize("verb, params", [
    ("background", {"text": "hi"}), ("btw", {"text": "hi"}), ("preview_restart", {"url": "http://127.0.0.1:1"})])
async def test_a_side_agent_waits_for_the_warmup_too(monkeypatch, verb, params):
    """/bg, /btw and the preview restart build an agent beside the FIFO, so they hold on their own."""
    from gateway import session_tui_side as side
    warm = asyncio.Event()
    runner, _adapter = make_restart_runner()
    runner._startup_warmup_task = asyncio.create_task(warm.wait())
    authority = SimpleNamespace(runner=runner, agent=lambda ref: None)
    spawned: list[str] = []
    monkeypatch.setattr(side, "_admit", lambda *a, **k: (SimpleNamespace(), SimpleNamespace(), "hi", "task-1"))
    monkeypatch.setattr(side, "_side_text", AsyncMock(return_value="hi"))
    monkeypatch.setattr(side, "_side_files", AsyncMock(return_value=[]))
    monkeypatch.setattr("gateway.session_local_recovery.transcript_target", lambda *a: "s-1")
    monkeypatch.setattr(side, "_spawn", lambda *a, **k: spawned.append(a[2]) or {"task_id": a[2]})

    call = asyncio.create_task(getattr(side, verb)(
        SimpleNamespace(authority=authority), SimpleNamespace(session_id="s-1"), params))
    for _ in range(5):
        await asyncio.sleep(0)
    assert spawned == []

    warm.set()
    assert (await asyncio.wait_for(call, timeout=10))["task_id"] == "task-1"


@pytest.mark.asyncio
@pytest.mark.parametrize("trigger", ["turn", "inbound", "hold over"])
async def test_a_held_back_warmup_starts_when_it_is_needed(monkeypatch, trigger):
    """A Desktop gateway keeps the warm-up off the CPU while the chat list loads, never past a need."""
    from gateway.session_runtime_workers import await_boot_warmup
    runner, adapter = _boot_runner(monkeypatch)
    adapter.handle_message = AsyncMock()
    runner._sdk_warmup_delay_secs = 0.05 if trigger == "hold over" else 60.0
    started: list[str] = []
    monkeypatch.setattr(gateway_run, "_warm_turn_machinery_sync", lambda: started.append("warm") or 1)
    monkeypatch.setattr("agent.turn_preload.finish_boot_warmup_after", AsyncMock())

    runner._start_startup_warmup()
    await asyncio.wait_for(runner._start_finish_wiring(0), timeout=10)
    if trigger != "hold over":
        assert started == []
    if trigger == "turn":
        await asyncio.wait_for(await_boot_warmup(runner), timeout=10)
        assert started == ["warm"]
    elif trigger == "inbound":
        await runner._handle_message(MessageEvent(
            text="early-bird", message_type=MessageType.TEXT, source=make_restart_source(chat_id="c-1")))

    await async_wait_until(lambda: not runner._startup_restore_in_progress)
    assert started == ["warm"]
    assert adapter.handle_message.await_count == (trigger == "inbound")


@pytest.mark.asyncio
async def test_the_late_heap_freeze_covers_a_held_back_warmup_too(monkeypatch):
    """The dashboard mounts first. What the warm-up and the SDK load after it must leave the full scan as well."""
    from gateway import run_api
    runner = SimpleNamespace()
    mount = run_api.GatewayDashboardMount(runner, SimpleNamespace())
    runner.session_api = SimpleNamespace(app=mount)
    monkeypatch.setattr(mount, "ensure", AsyncMock())
    loaded = ["dashboard"]
    frozen: list[list[str]] = []
    monkeypatch.setattr("hermes_cli.mem_trim.freeze_late_boot_heap", lambda **k: frozen.append(list(loaded)))
    wanted = asyncio.Event()

    async def load_sdk():
        await asyncio.sleep(0)
        loaded.append("sdk")

    async def warm_up():
        await wanted.wait()
        loaded.append("turn machinery")
        runner._sdk_warmup_task = asyncio.create_task(load_sdk())

    runner._startup_warmup_task = asyncio.create_task(warm_up())
    run_api.warm_gateway_dashboard(runner)
    await async_wait_until(lambda: bool(frozen))
    assert frozen == [["dashboard"]]

    wanted.set()
    await asyncio.wait_for(runner._gateway_dashboard_warmup, timeout=10)
    assert frozen == [["dashboard"], ["dashboard", "turn machinery", "sdk"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("watched", [True, False])
async def test_an_edit_made_while_the_warmup_runs_is_applied_when_it_ends(monkeypatch, watched):
    """READY starts the platform watch before the warm-up ends, so its start-up check can miss that edit."""
    runner, _adapter = _boot_runner(monkeypatch)
    warm = asyncio.Event()
    runner._startup_warmup_task = asyncio.create_task(warm.wait())
    runner._primary_platform_signature = ("boot",) if watched else None
    runner._reconcile_primary_platforms_if_changed = AsyncMock()
    await asyncio.wait_for(runner._start_finish_wiring(0), timeout=10)
    held = next(task for task in asyncio.all_tasks()
                if getattr(task.get_coro(), "__name__", "") == "_finish_startup_restore_after_hold")
    await asyncio.sleep(0)
    runner._reconcile_primary_platforms_if_changed.assert_not_awaited()

    warm.set()
    await asyncio.wait_for(held, timeout=10)
    assert runner._startup_restore_in_progress is False
    assert runner._reconcile_primary_platforms_if_changed.await_count == int(watched)
