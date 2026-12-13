"""A chat's Persistent switch (agent/persistent_mode.py), held by its live session and nowhere else.

``config.get`` / ``config.set`` ``persistent_reasoning`` read and flip it: ``None`` = not offered on the chat's
route (or a chat whose turns do not run through this owner's runner: managed workers, Kanban cards, cron),
``False`` = off, ``True`` = on. ``/reasoning persistent`` turns it on (``config.set reasoning`` and the
messaging handler run by ``slash.exec``); an ordinary level, an applied model pick and an applied reset turn
it off (``session_mutations``, ``slash_commands_model``). Every change bumps the switch's generation, so a
slow switch-on never lands over a later change and a failing turn turns off only the selection it ran under.
Never written to config.yaml or the session store: an official build has nothing to read back, and a
gateway restart turns it off. The chat's ordinary effort stays underneath, unchanged. While it stays on, the
switch also holds the chat's ledger (what its Persistent requests replay, agent/persistent_mode.py); every
change replaces the ledger, so nothing of it outlives the selection it was built under.
"""
import asyncio
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
import threading

from agent.persistent_mode import PersistentLedger
from persistence.core.errors import AuthorityRefusal

KEY = 'persistent_reasoning'
WORD = 'persistent'
_ON_WORDS = {'1': True, 'on': True, 'true': True, '0': False, 'off': False, 'false': False}
NOT_OFFERED = ('Persistent mode is not offered for this model on this endpoint (its catalog does not list it), '
               'so nothing changed.')
NOT_GLOBAL = 'Persistent mode is per chat and never saved: use /reasoning persistent without --global.'
NOT_LOCAL = 'Persistent mode is only available in app and terminal chats, not in this chat.'
TURNED_ON = ('Persistent mode is on for this chat from the next message. Any ordinary level '
             '(/reasoning high, ...) turns it off.')
SUPERSEDED = 'Persistent mode was changed again while this request ran; that later change stands.'


@dataclass
class PersistentSwitch:
    on: bool = False
    generation: int = 0
    ledger: PersistentLedger = field(default_factory=PersistentLedger, repr=False, compare=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def set(self, on, *, unless_changed_since=None):
        """Set the switch; with *unless_changed_since*, only when nothing changed it since that generation.
        Returns whether it was set. The lock covers only this in-memory compare-and-set."""
        with self._lock:
            if unless_changed_since is not None and self.generation != unless_changed_since:
                return False
            self.on, self.generation, self.ledger = bool(on), self.generation + 1, PersistentLedger()
            return True


def switch_of(live):
    """The chat's switch (``LiveSession.persistent_reasoning``), made on first use."""
    if live.persistent_reasoning is None:
        live.persistent_reasoning = PersistentSwitch()
    return live.persistent_reasoning


def is_on(live):
    return live is not None and switch_of(live).on


def turn_off(live):
    """An ordinary level, an applied model pick or an applied reset: the chat's Persistent mode ends."""
    if live is not None and live.persistent_reasoning is not None:
        live.persistent_reasoning.set(False)


def _chat_route(authority, live, policy):
    """``(model, provider, base_url)`` the chat's next turn runs on, as ``service_tier_options`` reads it."""
    from gateway.session_contract import SessionRef
    agent = authority.agent(SessionRef(authority.profile_id, live.source.chat_id))
    config, model = policy.effective(authority, secrets=False) if policy else ({}, None)
    route = config.get('model') or {}
    provider, base_url = route.get('provider'), route.get('base_url')
    if policy is None or not policy.follows_profile:
        model = getattr(agent, 'model', None) or model
        provider = getattr(agent, 'provider', None) or provider
        base_url = getattr(agent, 'base_url', None) or base_url
    return model, provider, base_url


def _runs_here(authority, live, policy):
    """Whether this chat's turns run through this owner's turn runner, the only place Persistent applies: not a
    managed worker or a Kanban card (gateway/session_managed_worker.py), not a cron session."""
    from gateway.session_contract import SessionRef
    from gateway.session_managed_worker import managed_policy
    if policy is not None and policy.source == 'cron':
        return False
    try:
        return managed_policy(authority, SessionRef(authority.profile_id, live.source.chat_id)) is None
    except AuthorityRefusal:
        return False


def offered(authority, live, *, ask):
    """The Persistent specification the local chat's route offers, else None (a messaging chat, a history
    mount or a chat run elsewhere never). *ask*: ``listed`` reads the one catalog the model picker's own lookup
    reads, at most once per cache lifetime, exactly as that lookup does; ``all`` may ask every deciding entry's
    catalog (an explicit switch-on). Blocking: call off the loop."""
    from gateway.config import Platform
    if live.source is None or getattr(live.source, 'platform', None) != Platform.LOCAL:
        return None
    from agent.codex_service_tiers import custom_route_persistent
    from gateway.run import _profile_runtime_scope
    from gateway.session_policy import policy_for_source
    with _profile_runtime_scope(Path(authority.profile_id)):
        policy = policy_for_source(authority.runner, live.source)
        if not _runs_here(authority, live, policy):
            return None
        model, provider, base_url = _chat_route(authority, live, policy)
        return custom_route_persistent(model, provider=provider, base_url=base_url, ask=ask)


def _drop_deferred_level(authority, live):
    """An ordinary level picked while a turn runs waits for that turn to end, as ``live.pending_reasoning`` (a typed
    ``/reasoning``) or in the deferred slot (``session_deferred_pick``, a picked level). Switching Persistent on
    after it is the newer choice: the level is dropped, so the chat keeps its earlier ordinary effort and the
    drain's commit cannot turn the switch off. A deferred model pick stays. Blocking SQLite."""
    from gateway.session_persistence import authority_persistence
    runtime = authority_persistence(authority).runtime
    stored = runtime.deferred_pick(live.source.chat_id)
    if stored is not None and 'reasoning' in stored.pick:
        pick = {k: v for k, v in stored.pick.items() if k != 'reasoning'}
        if 'application_id' in pick:
            runtime.replace_deferred_pick(live.source.chat_id, stored=stored.stored, pick=pick)
        else:
            runtime.forget_deferred_pick(live.source.chat_id, stored=stored.stored)
    live.pending_reasoning = None  # only once the stored slot is dealt with: a failed read keeps it waiting


def _turn_on(authority, live, seen):
    """On, unless something changed the switch since *seen*. A switch-on that has already lost touches nothing;
    otherwise the waiting ordinary level is dropped (storage, with no lock held: an off on the loop is never
    blocked by it), then the switch is set. A change landing between the drop and the set makes the set lose;
    the level is then gone too, which is acceptable: that change is itself newer than the level.
    Blocking: off the loop."""
    switch = switch_of(live)
    if switch.generation != seen:
        return False
    _drop_deferred_level(authority, live)
    return switch.set(True, unless_changed_since=seen)


async def _switch_on(authority, live):
    """Turn the chat's switch on when its route offers it; a change made meanwhile wins. Refuses otherwise."""
    seen = switch_of(live).generation
    if await asyncio.to_thread(offered, authority, live, ask='all') is None:
        raise AuthorityRefusal('persistent_unavailable', detail=NOT_OFFERED)
    return await asyncio.to_thread(_turn_on, authority, live, seen)


async def persistent_config(connection, ref, params, *, write=False):
    """``config.get`` / ``config.set`` ``persistent_reasoning`` of one chat (``session:read`` /
    ``session:control``). A read may read the endpoint's catalog once per cache lifetime, as the model picker's
    own lookup does (a switch that vanished when the cache expired would be worse); switching on re-reads it."""
    value = params.get('value')
    on = value if isinstance(value, bool) else _ON_WORDS.get(str(value).strip().lower())
    allowed = {'session_id', 'profile', 'key'} | ({'value'} if write else set())
    if set(params) - allowed or not ref.session_id or (write and on is None):
        raise AuthorityRefusal('invalid_params')
    from gateway.session_busy_controls import authorize
    authorize(connection, ref, params, 'session:control' if write else 'session:read')
    authority = connection.authority
    live = authority.sessions[ref.session_id]
    if write and on:
        await _switch_on(authority, live)
    elif write:  # off needs no catalog read (an ordinary level in the terminal CLI sends it)
        turn_off(live)
        return {'key': KEY, 'value': False, 'scope': 'session'}
    if is_on(live):  # switched on only where offered and run here; each turn re-reads the catalog
        return {'key': KEY, 'value': True, 'scope': 'session'}
    spec = await asyncio.to_thread(offered, authority, live, ask='listed')
    return {'key': KEY, 'value': False if spec is not None else None, 'scope': 'session'}


def _authority_live(runner, session_key):
    from gateway.config import Platform
    from gateway.session_authorities import all_authorities
    for authority in all_authorities(runner):
        for live in list(getattr(authority, 'sessions', {}).values()):
            if live.route == session_key and getattr(live.source, 'platform', None) == Platform.LOCAL:
                return authority, live
    return None, None


def switch_on_command(runner, session_key, persist_global):
    """``/reasoning persistent`` typed in a chat (the messaging handler, run by ``slash.exec``): the reply.
    Blocking (a catalog read): call off the loop."""
    if persist_global:
        return NOT_GLOBAL
    authority, live = _authority_live(runner, session_key)
    if live is None:
        return NOT_LOCAL
    seen = switch_of(live).generation
    if offered(authority, live, ask='all') is None:
        return NOT_OFFERED
    return TURNED_ON if _turn_on(authority, live, seen) else SUPERSEDED


async def switch_on_setting(connection, ref, scope):
    """``config.set reasoning persistent`` (Desktop's and Ink's typed ``/reasoning persistent``)."""
    if scope == 'global':
        raise AuthorityRefusal('invalid_params', detail=NOT_GLOBAL)
    authority = connection.authority
    live = authority.sessions[ref.session_id]
    if not await _switch_on(authority, live):
        raise AuthorityRefusal('persistent_superseded', detail=SUPERSEDED)
    return {'key': 'reasoning', 'value': WORD, 'scope': 'session'}


def _persons_turn(turn):
    """A person asked for this turn: not a notification or machinery turn, not a bot's, not unattended, not
    one a Hermes turn launched, not a turn that names its own route (``/model --once``, an API route)."""
    from gateway.session_cli_turn import turn_selects_route
    from gateway.session_finite import hermes_launched_turn, unattended_turn
    from gateway.session_ingress import admission_author
    ctx = turn._ctx
    author = admission_author.get() or {}
    return not (ctx.mute_notification_reply or ctx.persist_user_display_kind or author.get('is_bot')
                or getattr(ctx.source, 'is_bot', False) or unattended_turn() or hermes_launched_turn()
                or turn_selects_route(turn))


@contextmanager
def persistent_turn(turn, agent):
    """Run one turn of *agent* as Persistent when its local chat has the switch on and a person asked for the
    turn; any other turn runs with no binding (masking one a previous run left). The route is decided at the
    turn's first request that is not on a fallback (agent/persistent_mode.py). A route that does not offer it
    ends the turn and turns off the selection this turn ran under, never a newer one."""
    from agent.persistent_mode import PersistentTurn, running
    from gateway.session_setting_commands import local_live
    runner = getattr(turn, '_runner', None)  # a turn run without a gateway has no live chat: never Persistent
    live = local_live(runner, turn._ctx.source) if runner is not None else None
    chosen = None
    if is_on(live) and not getattr(agent, '_pre_agent_fallback', False) and _persons_turn(turn):
        switch = switch_of(live)
        with switch._lock:  # admitted only under a selection that is on, with exactly that selection's ledger
            on, generation, ledger = switch.on, switch.generation, switch.ledger
        if on:
            chosen = PersistentTurn(switch_off=lambda: switch.set(False, unless_changed_since=generation),
                                    ledger=ledger)
    with running(agent, chosen):
        yield
