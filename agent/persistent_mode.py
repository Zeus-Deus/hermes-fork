"""Persistent mode on a custom Responses endpoint: the catalog's specification, the turn it runs in and
the requests that turn sends.

The endpoint's own Codex-shaped ``/models`` catalog decides whether a model offers it and supplies its texts:
``supported_reasoning_levels`` lists ``persistent`` and ``model_messages`` carries
``persistent_instructions`` and ``persistent_turn_budget`` (parsed into :class:`PersistentSpec` by
``agent/codex_service_tiers.py``). A turn the gateway admits (``gateway/session_persistent.py``) runs under
:func:`running`; every main-loop request of that turn is sent with ``reasoning.effort = "disabled"``
(Codex's wire name for Persistent) and developer items laid out append-only, as Codex keeps them: the mode
block once, and each Persistent turn's budget right before that turn's opening user message (anchored by
its ``message_uid``), every item rendered once and replayed exactly, so a request's whole ``input`` stays a
prefix of the next one's and the provider's prompt cache holds across turns. Nothing here is written to
config or the session store; the requests carrying the items are seen by whatever sees requests (request
dumps on a terminal provider error, enabled hooks).
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
import hashlib
import json
import logging
import re
from typing import Any, Callable, Iterator, Optional

logger = logging.getLogger(__name__)

PERSISTENT_LEVEL = "persistent"
WIRE_EFFORT = "disabled"
# ``providers.<name>.capabilities.persistent_reasoning: false`` withholds it on that endpoint.
CAPABILITY = "persistent_reasoning"
# Catalog text becomes developer instructions: bounded, and a budget long enough to be a real date.
_MAX_TEXT_CHARS = 64_000
_MAX_BUDGET_SECONDS = 366 * 86400
_DEADLINE = "{{ deadline }}"
_APPROVAL_CHANNEL = "{{ approval_request_channel }}"  # Codex substitutes "" when it has no approval tool
_CLOCK_SENTENCE = re.compile(r"[^.!?\n]*clock\.curr_time[^.!?\n]*[.!?]?")
_ENCRYPTED_REASONING = "reasoning.encrypted_content"
# ``extra_body`` members the SDK merges over the request's own fields.
_OVERRIDDEN = frozenset({"model", "input", "reasoning", "include"})
# A refusal of the reasoning setting, by its explicit wording only: the wire effort named as a level or effort
# (the relay: 'level "disabled" not supported, valid levels: ...'; OpenAI: ``reasoning.effort``), "reasoning is
# mandatory ... cannot be disabled", the workspace code ``reasoning_effort_not_allowed``. Never the bare word
# ("image input is disabled") nor a history item typed ``reasoning`` ("Invalid value for 'input[4].type'").
_REJECTION = re.compile(r'\blevel\W{0,4}disabled\b|\beffort\b[^.\n]{0,40}\bdisabled\b|\bdisabled\b[^.\n]{0,40}\beffort\b'
                        r'|valid (?:reasoning )?levels|reasoning[ ._]effort|reasoning is mandatory'
                        r'|\breasoning\b[^.\n]{0,60}cannot be disabled')


UNAVAILABLE = ("Persistent mode is not available for this model on this endpoint right now, so it was turned off "
               "for this chat. Send the message again to run it at the chat's normal reasoning effort.")
_CHANGED = ("This request could not be sent as Persistent (its route, key or contents changed), so Persistent "
            "mode was turned off for this chat. Send the message again to run it at the chat's normal effort.")
_REJECTED = ("The endpoint rejected Persistent mode, so it was turned off for this chat. Send the message again "
             "to run it at the chat's normal reasoning effort.")


class PersistentModeError(RuntimeError):
    """A Persistent turn that cannot be sent as Persistent: it ends with this message and the switch goes off."""


@dataclass(frozen=True)
class PersistentSpec:
    instructions: str
    budget_instructions: str
    deadline_template: str
    budget_seconds: int


def advertised_reasoning_levels(entry: dict[str, Any]) -> frozenset[str] | None:
    """``supported_reasoning_levels`` effort slugs advertised by the Codex catalog, or None if absent/malformed."""
    levels = entry.get("supported_reasoning_levels")
    if not isinstance(levels, list):
        return None
    parsed: set[str] = set()
    for item in levels:
        if isinstance(item, dict) and isinstance(item.get("effort"), str) and item["effort"].strip():
            parsed.add(item["effort"].strip().lower())
        elif isinstance(item, str) and item.strip():
            parsed.add(item.strip().lower())
        else:
            return None
    return frozenset(parsed)


def _text(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() and len(value) <= _MAX_TEXT_CHARS else None


def parse_spec(entry: dict[str, Any]) -> PersistentSpec | None:
    """The row's Persistent specification, or None unless every part Hermes renders is present and usable:
    the level, both texts, a positive budget, a deadline template naming ``{{ deadline }}``, a positive
    refresh interval when one is given, and no other template variable left unresolved."""
    if PERSISTENT_LEVEL not in (advertised_reasoning_levels(entry) or ()):
        return None
    messages = entry.get("model_messages")
    if not isinstance(messages, dict) or not isinstance(budget := messages.get("persistent_turn_budget"), dict):
        return None
    instructions = _text(messages.get("persistent_instructions"))
    budget_instructions, template = _text(budget.get("instructions")), _text(budget.get("deadline_template"))
    seconds, refresh = budget.get("budget_seconds"), budget.get("refresh_interval_seconds")
    if (instructions is None or budget_instructions is None or template is None
            or type(seconds) is not int or not 0 < seconds <= _MAX_BUDGET_SECONDS
            or (refresh is not None and (type(refresh) is not int or refresh <= 0))):
        return None
    instructions = instructions.replace(_APPROVAL_CHANNEL, "")
    if (_DEADLINE not in template or "{{" in template.replace(_DEADLINE, "")
            or "{{" in instructions or "{{" in budget_instructions):
        return None
    return PersistentSpec(instructions, budget_instructions, template, seconds)


def _utc(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%d %H:%M:%S UTC")


def _clock_guidance(text: str, terminal: bool) -> str:
    """Codex's ``clock.curr_time`` tool does not exist here: with a terminal the model runs ``date -u``,
    without one the sentence goes."""
    def replace(match: re.Match) -> str:
        if not terminal:
            return ""
        return match.group(0).replace("use clock.curr_time", "run `date -u`").replace("clock.curr_time", "`date -u`")
    return _CLOCK_SENTENCE.sub(replace, text).strip()


def _developer_item(text: str) -> dict[str, Any]:
    return {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": text}]}


def render_items(spec: PersistentSpec, *, started: datetime, terminal: bool) -> tuple[dict, dict]:
    """The turn's two developer items, as Codex words them: the mode instructions, then the turn budget
    with the turn's start and its deadline (both UTC)."""
    deadline = spec.deadline_template.replace(_DEADLINE, _utc(started + timedelta(seconds=spec.budget_seconds)))
    budget = (f"<developer_instructions>{_clock_guidance(spec.budget_instructions, terminal)}</developer_instructions>"
              f"\n\nThe task started at {_utc(started)}. {deadline}")
    return _developer_item(f"<persistent_mode>\n{spec.instructions}\n</persistent_mode>"), _developer_item(budget)


def _route(agent: Any) -> tuple:
    return getattr(agent, "provider", None), getattr(agent, "base_url", None), getattr(agent, "model", None)


def _credential(agent: Any) -> tuple:
    """The sending credential's identity: a key_cmd token source stays one credential across its refreshed
    tokens; a literal key (a pool row, an explicit key) is itself, together with its pool entry."""
    key, entry = getattr(agent, "api_key", None), getattr(agent, "_credential_pool_entry_id", None)
    if callable(key):
        return entry, "source", getattr(key, "cache_identity", None) or id(key)
    return entry, "key", hashlib.sha256(str(key or "").encode()).hexdigest()


def _lookup(agent: Any) -> Optional[PersistentSpec]:
    """The route's specification as the endpoint's catalog publishes it, read with the key this request uses."""
    from agent.codex_service_tiers import custom_route_persistent
    key = getattr(agent, "api_key", None)
    return custom_route_persistent(getattr(agent, "model", None), provider=getattr(agent, "provider", None),
                                   base_url=getattr(agent, "base_url", None), ask="all",
                                   api_key=key if isinstance(key, str) else None)


@dataclass
class PersistentLedger:
    """What a chat's Persistent requests replay, held with its switch (gateway/session_persistent.py) and in
    memory only: the specification the mode block was rendered from, that block, the budget of the turn that
    last started a clean segment (``head``: sent right after the request's leading items), and one anchor per
    later Persistent turn, in turn order: the opening user message's ``message_uid`` -> the budget item that
    turn rendered. No user text, no history. Any change of the switch replaces it with a fresh one, so a turn
    admitted under an older selection only ever writes into a ledger nobody reads any more."""
    spec: Optional[PersistentSpec] = None
    mode: Optional[dict] = None
    head: Optional[dict] = None
    anchors: list = field(default_factory=list)


@dataclass
class PersistentTurn:
    """One person's turn on a chat with the switch on. Its route is admitted at its first main-loop request
    that is not on a fallback (the primary is restored by then); ``refusal`` set: that route does not offer
    it, so the turn ends with that message. The items are rendered once and copied into each request, so
    every request of the turn carries the same bytes. ``incoming_uid`` is the uid of the message that started
    the turn, taken before any repair can merge it; ``opening_uid`` is the uid of the row that holds it at the
    turn's first request assembly; ``provenance``: the uid of each user row of the latest assembled
    request (None: no mark); ``rebased``: that message left the request (compaction) or the specification
    changed, so the turn's items sit at the head for the rest of the turn. ``plan``: the current request's
    ``(position, item as rendered, digest of the item after it)`` for each inserted item, what the guards
    verify; nothing in it is reachable from the request."""
    switch_off: Callable[[], None]
    ledger: PersistentLedger = field(default_factory=PersistentLedger)
    incoming_uid: Optional[str] = None
    opening_uid: Optional[str] = None
    opening_seen: bool = False
    rebased: bool = False
    plan: tuple = ()
    provenance: Optional[list] = None
    _kinds: tuple = ()
    started: datetime = field(default_factory=lambda: datetime.now(UTC).replace(microsecond=0))
    spec: Optional[PersistentSpec] = None
    route: Optional[tuple] = None
    credential: Any = None
    wire_model: str = ""
    refusal: str = ""
    sending: bool = False  # the request in flight was built as a Persistent request
    _items: tuple = ()

    def items(self, agent: Any) -> tuple:
        spec = self.spec
        if not self._items and spec is not None:
            terminal = "terminal" in (getattr(agent, "valid_tool_names", None) or ())
            self._items = render_items(spec, started=self.started, terminal=terminal)
        return self._items


@contextmanager
def running(agent: Any, turn: Optional[PersistentTurn]) -> Iterator[None]:
    """Bind *turn* (None for a turn that is not Persistent) to *agent* for one ``run_conversation``. On the
    agent object itself, so a subagent or a review fork never sees it; cleared afterwards only if this run
    still owns the binding."""
    agent._persistent_turn = turn
    try:
        yield
    finally:
        if getattr(agent, "_persistent_turn", None) is turn:
            agent._persistent_turn = None


def _admitted(agent: Any) -> Optional[PersistentTurn]:
    """The bound turn when this request is to be Persistent; None with no turn or on a fallback (a fallback
    model is never Persistent, and the mode resumes when the primary returns). Any other change of route,
    or a credential whose own catalog does not offer the same specification, fails closed."""
    turn = getattr(agent, "_persistent_turn", None)
    # A voice turn routed through ``auxiliary.voice_chat`` is a one-turn route: never Persistent, never a refusal.
    if (turn is None or getattr(agent, "_provider_fallback_active", False)
            or getattr(agent, "_voice_route_state", None) is not None):
        return None
    if turn.route is None and not turn.refusal:
        from agent.model_metadata import strip_codex_context_variant_suffix
        turn.spec, turn.route, turn.credential = _lookup(agent), _route(agent), _credential(agent)
        turn.wire_model = strip_codex_context_variant_suffix(str(getattr(agent, "model", "") or ""))
        turn.refusal = "" if turn.spec is not None else UNAVAILABLE
    if turn.refusal:
        raise PersistentModeError(turn.refusal)
    if getattr(agent, "api_mode", None) != "codex_responses" or _route(agent) != turn.route:
        raise PersistentModeError(_CHANGED)
    credential = _credential(agent)
    if credential != turn.credential:
        # A literal key is re-checked against its own catalog; another token source is never vouched for.
        if callable(getattr(agent, "api_key", None)) or _lookup(agent) != turn.spec:
            raise PersistentModeError(_CHANGED)
        turn.credential = credential
    return turn


def _splice_at(items: list) -> int:
    """After any leading compaction checkpoints and Hermes' own developer prompt: before every conversation
    item, so never between a tool call and its result."""
    at = 0
    while at < len(items) and isinstance(items[at], dict) and items[at].get("type") == "compaction":
        at += 1
    if (at < len(items) and isinstance(items[at], dict)
            and items[at].get("role") == "developer" and items[at].get("type") in (None, "message")):
        at += 1
    return at


# Request-local provenance: while a request is assembled, each user row of its copy carries its canonical
# ``message_uid`` (``build_api_messages``) until :func:`take_provenance` takes the marks off, inside the assembly
# right after the last step that rewrites or merges rows; never sent, never stored, never seen by MoA, hooks or
# estimates.
_ANCHOR = "_persistent_anchor"


def _may_decorate(agent: Any, moa_config: Any) -> bool:
    """Whether this request can be a Persistent one: the primary Responses route, not a fallback, a voice route
    or an inline MoA turn. Only such a request carries marks at all."""
    return (not moa_config and getattr(agent, "api_mode", None) == "codex_responses"
            and not getattr(agent, "_provider_fallback_active", False)
            and getattr(agent, "_voice_route_state", None) is None)


def note_incoming(agent: Any, user_msg: Any) -> None:
    """For a bound Persistent turn: the incoming message's own uid (``stamp_message_uid``: minted early,
    idempotent), before alternation repair can merge it into another row. An ordinary turn is not touched."""
    turn = getattr(agent, "_persistent_turn", None)
    if turn is not None and isinstance(user_msg, dict):
        from agent.message_metadata import stamp_message_uid
        turn.incoming_uid = stamp_message_uid(user_msg)


def _opening_row_uid(canonical: list, incoming: Optional[str]) -> Optional[str]:
    """The uid of the user row that holds the incoming message: the row itself, or the row it was merged
    into (its absorbed uids name it). Found by identity, never by text; None when no row holds it."""
    from agent.message_metadata import ABSORBED_MESSAGE_UIDS, MESSAGE_UID
    for msg in reversed(canonical) if incoming else ():
        absorbed = msg.get(ABSORBED_MESSAGE_UIDS) if isinstance(msg, dict) else None
        if isinstance(msg, dict) and msg.get("role") == "user" and (
                msg.get(MESSAGE_UID) == incoming or isinstance(absorbed, list) and incoming in absorbed):
            uid = msg.get(MESSAGE_UID)
            return uid if isinstance(uid, str) and uid else None
    return None


def mark_user_rows(agent: Any, canonical: list, api_messages: list, moa_config: Any = None) -> None:
    """For a bound Persistent turn: resolve its opening row once, and mark each user row of the request copy
    (one per canonical row) with its uid. A row a later step absorbs (an adjacent-user merge keeps the first
    row's keys) or replaces (a context engine) loses its mark: that anchor is not visible in this request,
    never guessed."""
    turn = getattr(agent, "_persistent_turn", None)
    if turn is None:
        return
    from agent.message_metadata import MESSAGE_UID
    if not turn.opening_seen:
        turn.opening_seen = True
        turn.opening_uid = _opening_row_uid(canonical, turn.incoming_uid)
    if not _may_decorate(agent, moa_config):
        return
    for msg, api_msg in zip(canonical, api_messages):
        if isinstance(msg, dict) and msg.get("role") == "user" and msg.get(MESSAGE_UID) and isinstance(api_msg, dict):
            api_msg[_ANCHOR] = msg[MESSAGE_UID]


def take_provenance(agent: Any, api_messages: list) -> None:
    """Take the marks off *api_messages* in place and keep each user row's uid, in order, on the bound turn
    for every request built from this assembly (its retries included)."""
    turn = getattr(agent, "_persistent_turn", None)
    if turn is None:
        return
    uids = []
    for msg in api_messages:
        if isinstance(msg, dict):
            uid = msg.pop(_ANCHOR, None)
            if msg.get("role") == "user":
                uids.append(uid)
    turn.provenance = uids


def _is_user_item(item: Any) -> bool:
    return isinstance(item, dict) and item.get("role") == "user" and item.get("type") in (None, "message")


def _is_ours(item: Any) -> bool:
    """A developer item this module inserts (developer items only: user, assistant and tool text may quote
    the markers freely)."""
    if not isinstance(item, dict) or item.get("role") != "developer" or item.get("type") not in (None, "message"):
        return False
    content = item.get("content")
    first = content[0] if isinstance(content, list) and content else content
    text = first.get("text") if isinstance(first, dict) else first
    return isinstance(text, str) and text.startswith(("<persistent_mode>", "<developer_instructions>"))


def _layout(turn: PersistentTurn, items: list, mode: dict, budget: dict) -> list:
    """``[(position in items, item, what must follow it)]`` in order: the segment head (mode block, head budget)
    after the leading items, then each visible anchor's budget right before its user item, with the mode
    block before the earliest of them when there is no head. The turn's own opening message not visible
    (compaction or an adjacent-user merge absorbed it, no provenance) or a changed specification starts a clean
    segment: earlier anchors forgotten, this turn's budget the head, for the rest of the turn too. An opening
    message an earlier turn already anchored (a new message merged into an unanswered one, a resend) takes
    this turn's budget in that anchor's place, so everything before it keeps its bytes."""
    ledger, uid, provenance = turn.ledger, turn.opening_uid, turn.provenance
    if ledger.spec != turn.spec:
        turn.rebased = turn.rebased or ledger.spec is not None
        ledger.spec, ledger.mode, ledger.head, ledger.anchors = turn.spec, mode, None, []
    users = [i for i, item in enumerate(items) if _is_user_item(item)]
    visible = ({u: i for u, i in zip(provenance, users) if u}
               if provenance is not None and len(provenance) == len(users) else {})
    if not turn.rebased and (not uid or uid not in visible):
        turn.rebased = True
    if turn.rebased and ledger.head is not budget:
        ledger.head, ledger.anchors = budget, []
    elif not turn.rebased:
        at = next((n for n, (known, _item) in enumerate(ledger.anchors) if known == uid), None)
        if at is None:
            ledger.anchors.append((uid, budget))
        elif ledger.anchors[at][1] is not budget:
            ledger.anchors[at] = (uid, budget)
    placed = sorted((visible[u], item) for u, item in ledger.anchors if u in visible)
    head = _splice_at(items)
    layout = [(head, ledger.mode, "ours"), (head, ledger.head, "any")] if ledger.head is not None else []
    for at, item in placed:
        if not layout:
            layout.append((at, ledger.mode, "ours"))
        layout.append((at, item, "user"))
    return layout


def _digest(item: Any) -> str:
    return hashlib.sha256(json.dumps(item, sort_keys=True, default=str).encode("utf-8", "surrogatepass")).hexdigest()


def _record_plan(turn: PersistentTurn, items: list, kinds: list) -> str:
    """Verify every inserted item is where the layout put it in *items* (in order, nothing extra of ours, each
    followed by what it must precede) and record that as the plan the guards compare; '' when it holds."""
    ours = [i for i, item in enumerate(items) if _is_ours(item)]
    if [items[i] for i in ours] != [item for item, _kind in kinds]:
        return "items"
    plan = []
    for n, (i, (item, kind)) in enumerate(zip(ours, kinds)):
        follower = items[i + 1] if i + 1 < len(items) else None
        if kind == "user" and not _is_user_item(follower) or kind == "ours" and (n + 1 >= len(ours)
                                                                                    or ours[n + 1] != i + 1):
            return "neighbour"
        plan.append((i, item, _digest(follower)))
    turn.plan = tuple(plan)
    return ""


def decorate_request(agent: Any, api_kwargs: dict[str, Any]) -> None:
    """Make a main-loop request of an admitted turn a Persistent request (called before sanitization and
    preflight). Never touches ``agent.reasoning_config`` or ``request_overrides``."""
    bound = getattr(agent, "_persistent_turn", None)
    if bound is not None:
        bound.sending = False
    turn = _admitted(agent)
    if turn is None:
        return
    # A provider ``extra_body`` member wins over the top-level field in the SDK's merge.
    if _OVERRIDDEN & set(api_kwargs.get("extra_body") or {}) or api_kwargs.get("model") != turn.wire_model:
        raise PersistentModeError(UNAVAILABLE)
    api_kwargs["reasoning"] = {"effort": WIRE_EFFORT, "summary": "auto"}
    include = [item for item in (api_kwargs.get("include") or ()) if item != _ENCRYPTED_REASONING]
    api_kwargs["include"] = [*include, _ENCRYPTED_REASONING]
    items = api_kwargs.get("input")
    if not isinstance(items, list):
        raise PersistentModeError(_CHANGED)
    mode, budget = turn.items(agent)
    layout = _layout(turn, items, mode, budget)
    decorated, at = [], 0
    for position, item, _kind in layout:
        decorated += [*items[at:position], copy.deepcopy(item)]
        at = position
    api_kwargs["input"] = decorated + items[at:]
    turn._kinds = tuple((item, kind) for _at, item, kind in layout)
    if _record_plan(turn, api_kwargs["input"], list(turn._kinds)):
        raise PersistentModeError(_CHANGED)
    turn.sending = True


def settle_plan(agent: Any, api_kwargs: Any) -> None:
    """After sanitization and preflight, before any middleware: the inserted items survived exactly and in
    place; record their positions in this normalized layout, the one both guards compare against."""
    turn = getattr(agent, "_persistent_turn", None)
    if turn is None or not turn.sending:
        return
    items = api_kwargs.get("input") if isinstance(api_kwargs, dict) else None
    if not isinstance(items, list) or _record_plan(turn, items, list(turn._kinds)):
        turn.sending = False
        raise PersistentModeError(_CHANGED)


def _request_problem(turn: PersistentTurn, api_kwargs: Any) -> str:
    """What makes *api_kwargs* not the Persistent request it was built as ('' when it still is)."""
    if not isinstance(api_kwargs, dict):
        return "request"
    extra = api_kwargs.get("extra_body") or {}
    if not isinstance(extra, dict) or _OVERRIDDEN & set(extra):
        return "extra_body"
    if api_kwargs.get("model") != turn.wire_model:
        return "model"
    if api_kwargs.get("reasoning") != {"effort": WIRE_EFFORT, "summary": "auto"}:
        return "reasoning"
    if _ENCRYPTED_REASONING not in (api_kwargs.get("include") or ()):
        return "include"
    items = api_kwargs.get("input")
    if not isinstance(items, list) or not turn.plan:
        return "input"
    ours = [i for i, item in enumerate(items) if _is_ours(item)]
    if [(i, items[i], _digest(items[i + 1] if i + 1 < len(items) else None)) for i in ours] != list(turn.plan):
        return "items"
    return ""


def _refuse_unless_intact(agent: Any, turn: PersistentTurn, api_kwargs: Any) -> None:
    problem = ("ended" if not turn.sending else "route" if _route(agent) != turn.route
               else _request_problem(turn, api_kwargs))
    if problem:
        turn.sending = False
        logger.warning("Persistent request refused before sending: %s", problem)
        raise PersistentModeError(_CHANGED)


def check_final(agent: Any, api_kwargs: Any) -> None:
    """After the execution middleware: a request built as Persistent still is exactly that, or the turn ends
    instead of sending it."""
    turn = getattr(agent, "_persistent_turn", None)
    if turn is not None and turn.sending:
        _refuse_unless_intact(agent, turn, api_kwargs)


def provider_guard(agent: Any) -> Callable[[Any], None]:
    """Taken when a physical request starts: every attempt of it, right before the SDK call (after Relay
    intercepts), is checked against the turn it was built for, never a later binding; once that request has
    ended (an interrupted worker's late callback) nothing is sent."""
    turn = getattr(agent, "_persistent_turn", None)
    if turn is None or not turn.sending:
        return lambda api_kwargs: None
    return lambda api_kwargs: _refuse_unless_intact(agent, turn, api_kwargs)


def request_done(agent: Any) -> None:
    """The main-loop request left (or failed): a later request built elsewhere (the iteration-limit summary)
    is not checked as Persistent."""
    turn = getattr(agent, "_persistent_turn", None)
    if turn is not None:
        turn.sending = False


def _error_text(error: Any) -> str:
    body = getattr(error, "body", None)
    return " ".join(str(part) for part in (error, getattr(error, "message", ""),
                                            json.dumps(body, default=str) if body is not None else "")).lower()


def _rejects_effort(error: Any) -> bool:
    """The endpoint refused the reasoning setting, by the wording above, in every form the error arrives in:
    HTTP 400/403/422, or no status (a stream ``error`` frame, a ``response.failed`` body)."""
    return getattr(error, "status_code", None) in (None, 400, 403, 422) and bool(_REJECTION.search(_error_text(error)))


class _StreamRefusal(Exception):
    status_code = None


def refused_response(agent: Any, response: Any, api_kwargs: Any) -> Optional[str]:
    """:func:`failed_turn` for a refusal that came back as a ``response.failed`` body instead of an error."""
    error = getattr(response, "error", None)
    if getattr(response, "status", None) != "failed" or error is None:
        return None
    text = error if isinstance(error, (str, dict)) else {"message": getattr(error, "message", ""), "error": str(error)}
    return failed_turn(agent, _StreamRefusal(json.dumps(text, default=str)), api_kwargs)


def failure_result(message: str, messages: Any, api_calls: Any) -> dict[str, Any]:
    """The turn's result when Persistent ends it: failed, not retryable."""
    return {"final_response": message, "messages": messages, "api_calls": api_calls, "completed": False,
            "failed": True, "error": message, "failure_reason": "persistent_mode_unavailable",
            "failure_retryable": False}


def failed_turn(agent: Any, api_error: Any, api_kwargs: Any) -> Optional[str]:
    """The message that ends the turn when *api_error* is a Persistent failure (the switch turned off), else
    None. A refused effort ends at once: no retry, no fallback, no reasoning recovery, no other effort."""
    turn = getattr(agent, "_persistent_turn", None)
    if turn is None:
        return None
    if isinstance(api_error, PersistentModeError):
        message = str(api_error)
    elif (turn.route is not None and not getattr(agent, "_provider_fallback_active", False)
            and isinstance(api_kwargs, dict) and (api_kwargs.get("reasoning") or {}).get("effort") == WIRE_EFFORT
            and _rejects_effort(api_error)):
        clean = getattr(agent, "_clean_error_message", None)
        detail = clean(str(api_error)) if callable(clean) else str(api_error)[:300]
        message = f"{_REJECTED} ({detail})"
    else:
        return None
    turn.sending = False
    turn.switch_off()
    return message
