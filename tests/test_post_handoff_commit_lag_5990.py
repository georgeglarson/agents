"""Before/after for #5990 option C: the post-handoff EOU / commit-lag regression.

The reporter (404n0signal, #5990 comment 2) measured: pre-handoff user turns commit at
~0.6s (endpointing), but every POST-handoff turn commits at ~14.9s (the `user_away_timeout`
backstop firing because endpointing was broken). Root cause per #6207: the STT wall-clock
anchor (`_input_started_at`) was reset/re-anchored across a handoff, throwing
`stt_last_speaking_time` into the future so the turn never endpoints.

This measures final-user-transcript -> user-turn-committed lag, pre-handoff vs post-handoff,
at the AgentSession level (version-agnostic public API). Expectation:
  - pre-#6207 (0fdada7da / 1.6.3): post-handoff lag >> pre-handoff  (STALL reproduced)
  - current main (1.6.4, post-#6207): post-handoff lag ~= pre-handoff (FIXED)

Characterization only (prints a per-turn lag table; read with -s). virtual_time patches
time.time() (the bug's basis) onto the virtual clock, so this is deterministic.
"""

from __future__ import annotations

import asyncio
import logging

import pytest

from livekit.agents import Agent, RunContext, function_tool
from livekit.agents.llm import FunctionToolCall

from .fake_session import FakeActions, create_session, run_session

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]

SESSION_TIMEOUT = 90


def _text(item: object) -> str:
    for attr in ("text_content", "content"):
        v = getattr(item, attr, None)
        if isinstance(v, str):
            return v
        if isinstance(v, list):
            parts = [p for p in v if isinstance(p, str)]
            if parts:
                return " ".join(parts)
    return repr(item)[:40]


class Specialist(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="specialist; call search for each property query")
        self.searches: list[str] = []

    @function_tool
    async def search(self, ctx: RunContext, query: str) -> str:
        """Search property listings."""
        self.searches.append(query)
        return f"no listings for {query}"


class Root(Agent):
    def __init__(self, specialist: Specialist) -> None:
        super().__init__(instructions="receptionist; transfer on any property ask")
        self._s = specialist

    @function_tool
    async def transfer(self, ctx: RunContext) -> Agent:
        """Hand off to the specialist."""
        return self._s


def _call(name: str, args: str, cid: str) -> FunctionToolCall:
    return FunctionToolCall(name=name, arguments=args, call_id=cid)


async def test_post_handoff_commit_lag(caplog: pytest.LogCaptureFixture) -> None:
    specialist = Specialist()
    root = Root(specialist)

    finals: dict[str, float] = {}          # transcript -> t_final (last final wins)
    commits: list[tuple[float, str]] = []  # (t_commit, user text) in order

    def on_tx(ev: object) -> None:
        if getattr(ev, "is_final", False):
            finals[getattr(ev, "transcript", "")] = asyncio.get_event_loop().time()

    def on_item(ev: object) -> None:
        item = getattr(ev, "item", None)
        if getattr(item, "role", None) == "user":
            commits.append((asyncio.get_event_loop().time(), _text(item)))

    actions = FakeActions()
    # turn 1 (PRE-handoff): triggers the transfer
    actions.add_user_speech(0.5, 1.5, "please transfer me to a specialist", stt_delay=0.2)
    actions.add_llm("", tool_calls=[_call("transfer", "{}", "1")])
    # turn 2 (POST-handoff): first specialist request
    actions.add_user_speech(3.0, 4.0, "search oak road", stt_delay=0.2)
    actions.add_llm("", input="search oak road", tool_calls=[_call("search", '{"query": "oak road"}', "2")])
    actions.add_llm("nothing on oak road", input="no listings for oak road")
    actions.add_tts(0.5, input="nothing on oak road")
    # turn 3 (POST-handoff): second specialist request
    actions.add_user_speech(6.0, 7.0, "search elm street", stt_delay=0.2)
    actions.add_llm("", input="search elm street", tool_calls=[_call("search", '{"query": "elm street"}', "3")])
    actions.add_llm("nothing on elm street", input="no listings for elm street")
    actions.add_tts(0.5, input="nothing on elm street")

    session = create_session(actions, speed_factor=1.0, extra_kwargs={"max_tool_steps": 3})
    session.on("user_input_transcribed", on_tx)
    session.on("conversation_item_added", on_item)

    with caplog.at_level(logging.WARNING):
        # drain_delay must exceed user_away_timeout (default 15s) so a stalled turn resolves
        await asyncio.wait_for(run_session(session, root, drain_delay=25), timeout=SESSION_TIMEOUT)

    def commit_time(text_needle: str) -> float | None:
        for t, txt in commits:
            if text_needle in txt:
                return t
        return None

    print("\n[commit-lag] turn                         final     commit    LAG")
    for label, needle in [
        ("1 PRE-handoff  (transfer)", "transfer me"),
        ("2 POST-handoff (oak road)", "oak road"),
        ("3 POST-handoff (elm street)", "elm street"),
    ]:
        tf = next((v for k, v in finals.items() if needle in k), None)
        tc = commit_time(needle)
        lag = f"{tc - tf:6.2f}s" if (tf is not None and tc is not None) else "  n/a "
        fs = f"{tf:7.2f}" if tf is not None else "   -   "
        cs = f"{tc:7.2f}" if tc is not None else "STALLED"
        print(f"[commit-lag] {label:<28} {fs}  {cs}  {lag}")
    print(f"[commit-lag] specialist.searches={specialist.searches}")
