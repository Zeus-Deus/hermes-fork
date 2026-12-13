"""``/reasoning persistent`` in the classic terminal CLI: the chat's Persistent switch, which its gateway
session holds (``config.set`` / ``config.get persistent_reasoning``, gateway/session_persistent.py).

Never an effort: the CLI's ``reasoning_config`` is not touched, no agent is rebuilt and nothing is saved. An
ordinary level turns the switch off; a bare ``/reasoning`` reports it.
"""
from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

WORD = "persistent"
NOT_GLOBAL = "Persistent mode is per chat and never saved: use /reasoning persistent without --global."
NO_SESSION = "Persistent mode needs this chat's gateway session, which is not available."
OLD_GATEWAY = "This gateway does not support Persistent mode; update it to use /reasoning persistent."
NOT_OFFERED = ("Persistent mode is not offered for this model on this endpoint (its catalog does not list it), "
               "so nothing changed.")
TURNED_ON = ("Persistent mode is on for this chat from the next message. Any ordinary level "
             "(/reasoning high, ...) turns it off.")
SUPERSEDED = "Persistent mode was changed again while this request ran; that later change stands."
_REASONS = {"invalid_params": OLD_GATEWAY, "persistent_unavailable": NOT_OFFERED}


def _session(cli: Any, *, start: bool) -> tuple[Any, Any]:
    """``(connection, session_id)`` of the chat's gateway session; *start* builds the agent when none yet."""
    if getattr(cli, "agent", None) is None and start and not cli._init_agent():
        return None, None
    agent = getattr(cli, "agent", None)
    return getattr(agent, "connection", None), getattr(agent, "session_id", None)


def switch_on(cli: Any, explicit_global: bool) -> str:
    """The reply line to ``/reasoning persistent [--global]``."""
    from hermes_cli.gateway_client import GatewayClientError, GatewayRPCError
    if explicit_global:
        return NOT_GLOBAL
    connection, session_id = _session(cli, start=True)
    if connection is None or not session_id:
        return NO_SESSION
    try:
        result = connection.call("config.set", session_id=session_id, key="persistent_reasoning", value=True,
                                 timeout=30)
    except GatewayRPCError as exc:
        return _REASONS.get(str(exc), f"Persistent mode was not turned on: {exc}")
    except GatewayClientError as exc:
        return f"Persistent mode was not turned on: {exc}"
    # The owner's answer is the switch as it now stands: a change that landed meanwhile wins.
    value = result.get("value") if isinstance(result, dict) else None
    return TURNED_ON if value is True else NOT_OFFERED if value is None else SUPERSEDED


def is_on(cli: Any) -> bool:
    """Whether the chat's gateway session has the switch on (False when unknown: no session, older gateway)."""
    from hermes_cli.gateway_client import GatewayClientError
    connection, session_id = _session(cli, start=False)
    if connection is None or not session_id:
        return False
    try:
        result = connection.call("config.get", session_id=session_id, key="persistent_reasoning", timeout=10)
    except GatewayClientError:
        return False
    return isinstance(result, dict) and result.get("value") is True


def switch_off(cli: Any) -> None:
    """An ordinary level was chosen: the switch goes off now (the level's commit turns it off at the owner too)."""
    from hermes_cli.gateway_client import GatewayClientError
    connection, session_id = _session(cli, start=False)
    if connection is None or not session_id:
        return
    try:
        connection.call("config.set", session_id=session_id, key="persistent_reasoning", value=False, timeout=10)
    except GatewayClientError as exc:  # an older gateway has no switch to turn off
        logger.debug("config.set persistent_reasoning false failed: %s", exc)
