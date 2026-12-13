"""``/reasoning persistent`` in the classic terminal CLI: the chat's gateway-held Persistent switch.

The word is handled before the effort parser and sent to the chat's gateway session as the session-scoped
``persistent_reasoning`` setting; ``--global`` is refused, the status reports it, an ordinary level turns it
off, nothing is saved and the CLI's own ``reasoning_config`` is never touched.
"""
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from hermes_cli.cli_commands_mixin import CLICommandsMixin
from hermes_cli.gateway_client import GatewayRPCError


class _Connection:
    """The CLI's gateway connection: answers ``config.get/set persistent_reasoning`` like an owner (or refuses
    the key like an official / older one)."""

    def __init__(self, *, knows_key=True, offered=True, answer=None):
        self.calls, self.on, self.knows_key, self.offered = [], False, knows_key, offered
        self.answer = answer  # what a switch-on reports, when a later change landed meanwhile

    def call(self, method, *, timeout=None, **params):
        self.calls.append((method, params))
        if params.get("key") != "persistent_reasoning":
            return {}
        if not self.knows_key:
            raise GatewayRPCError("invalid_params")
        if method == "config.set":
            if params["value"] and not self.offered:
                raise GatewayRPCError("persistent_unavailable")
            self.on = params["value"] is True
            if self.answer is not None:
                self.on = self.answer
        return {"key": "persistent_reasoning", "value": self.on}


def _cli(connection):
    agent = SimpleNamespace(connection=connection, session_id="chat-1", release_calls=0)
    agent.release = lambda: setattr(agent, "release_calls", agent.release_calls + 1)
    return SimpleNamespace(reasoning_config={"enabled": True, "effort": "high"}, show_reasoning=False,
                           reasoning_full=False, agent=agent, provider="relay", model="gpt-a", base_url=None,
                           _init_agent=lambda **_kw: True)


def _run(cli, command):
    with patch("cli.save_config_value") as save, patch("cli._cprint") as cprint:
        CLICommandsMixin._handle_reasoning_command(cli, command)
    return " ".join(str(c.args[0]) for c in cprint.call_args_list), save


def test_persistent_turns_the_chat_switch_on_and_a_level_turns_it_off():
    connection = _Connection()
    cli = _cli(connection)
    agent = cli.agent

    shown, save = _run(cli, "/reasoning persistent")
    assert "Persistent mode is on for this chat" in shown
    assert ("config.set", {"session_id": "chat-1", "key": "persistent_reasoning", "value": True}) in connection.calls
    assert cli.reasoning_config == {"enabled": True, "effort": "high"} and cli.agent is agent  # not rebuilt
    save.assert_not_called()

    status, _save = _run(cli, "/reasoning")
    assert "Persistent (" in status

    _run(cli, "/reasoning low")
    assert connection.on is False and cli.reasoning_config["effort"] == "low"


@pytest.mark.parametrize(("command", "connection", "expected"), [
    ("/reasoning persistent --global", _Connection(), "never saved"),
    ("/reasoning persistent", _Connection(knows_key=False), "does not support Persistent mode"),
    ("/reasoning persistent", _Connection(offered=False), "not offered for this model"),
])
def test_refusals_say_why_in_one_line(command, connection, expected):
    cli = _cli(connection)

    shown, save = _run(cli, command)

    assert expected in shown and connection.on is False
    assert cli.reasoning_config == {"enabled": True, "effort": "high"}
    save.assert_not_called()
    status, _save = _run(cli, "/reasoning")
    assert "Persistent" not in status  # an older gateway, or a switch never turned on: the ordinary level


def test_on_is_reported_only_when_the_gateway_answers_true():
    """A switch-on overtaken by a later off, model pick or reset answers false: the CLI says so."""
    connection = _Connection(answer=False)

    shown, _save = _run(_cli(connection), "/reasoning persistent")

    assert "changed again" in shown and "is on for this chat" not in shown
