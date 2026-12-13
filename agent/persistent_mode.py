"""Persistent mode on a custom Responses endpoint: the catalog's specification, the turn it runs in and
the requests that turn sends.

The endpoint's own Codex-shaped ``/models`` catalog decides whether a model offers it and supplies its texts:
``supported_reasoning_levels`` lists ``persistent`` and ``model_messages`` carries
``persistent_instructions`` and ``persistent_turn_budget`` (parsed into :class:`PersistentSpec` by
``agent/codex_service_tiers.py``). A turn the gateway admits (``gateway/session_persistent.py``) runs under
:func:`running`; every main-loop request of that turn is sent with ``reasoning.effort = "disabled"``
(Codex's wire name for Persistent) and two developer items rendered once per turn, so every request of the
turn carries the same bytes. Nothing here is written to config or the session store; the requests carrying
the items are seen by whatever sees requests (request dumps on a terminal provider error, enabled hooks).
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
class PersistentTurn:
    """One person's turn on a chat with the switch on. Its route is admitted at its first main-loop request
    that is not on a fallback (the primary is restored by then); ``refusal`` set: that route does not offer
    it, so the turn ends with that message. The items are rendered once and copied into each request, so
    every request of the turn carries the same bytes."""
    switch_off: Callable[[], None]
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


def _splice_at(items: list, first: Any) -> int:
    """After any leading compaction checkpoints and Hermes' own developer prompt: before every conversation
    item, so never between a tool call and its result."""
    at = 0
    while at < len(items) and isinstance(items[at], dict) and items[at].get("type") == "compaction":
        at += 1
    if (at < len(items) and items[at] != first and isinstance(items[at], dict)
            and items[at].get("role") == "developer" and items[at].get("type") in (None, "message")):
        at += 1
    return at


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
    if isinstance(items, list):
        at = _splice_at(items, None)
        api_kwargs["input"] = [*items[:at], *copy.deepcopy(turn.items(agent)), *items[at:]]
    turn.sending = True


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
    items, expected = api_kwargs.get("input"), list(turn._items)
    if not isinstance(items, list) or len(expected) != 2:
        return "input"
    at = _splice_at(items, expected[0])
    if items[at:at + 2] != expected or sum(item in expected for item in items) != 2:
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
