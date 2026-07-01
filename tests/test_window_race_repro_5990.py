"""Keyless hermetic reproduction of the livekit/agents#5990 handoff-window race.

Verified mechanism: when a tool returns an ``Agent`` (a handoff), the outgoing activity
is not fenced against new user turns for a window -- from when ``update_agent`` sets
``_new_turns_blocked`` through the ``drain()`` that runs the old agent's ``on_exit`` and
swaps the activity. A user turn that commits inside that window is delivered to the
OUTGOING agent, which no longer has the target agent's tools, so the follow-up tool call
is stranded and never runs. That is the reporter's "follow-up tool call after a handoff
hangs."

Real streaming-LLM latency opens this window naturally; ``test_repro_realllm_5990.py``
(needs an OpenAI key) reproduces the exact zero-tool loop end to end. Under pytest virtual
time the activity swap resolves instantly, so this test forces the window open
deterministically by holding the outgoing agent inside ``on_exit`` while a follow-up user
turn is delivered by the fake STT/VAD, then releasing. The schedule is controlled; the
follow-up arrives as a normal turn and the assertion is black-box -- the specialist's
``search`` never executes.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging

import pytest

from livekit.agents import Agent, RunContext, function_tool
from livekit.agents.llm import FunctionToolCall
from livekit.agents.voice.transcription.synchronizer import _SyncedAudioOutput

from .fake_session import FakeActions, create_session

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]

SESSION_TIMEOUT = 30
DROP_LOG = "skipping user input, speech scheduling is paused"


class Specialist(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="specialist; call search for each property query")
        self.searches: list[str] = []

    @function_tool
    async def search(self, ctx: RunContext, query: str) -> str:
        """Search property listings."""
        self.searches.append(query)
        return f"no listings for {query}"


async def test_followup_tool_stranded_by_handoff_window(
    caplog: pytest.LogCaptureFixture,
) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()
    specialist = Specialist()

    class Root(Agent):
        def __init__(self) -> None:
            super().__init__(instructions="receptionist; transfer on any property ask")

        @function_tool
        async def transfer(self, ctx: RunContext) -> Agent:
            """Hand off to the specialist."""
            return specialist

        async def on_exit(self) -> None:
            # hold the handoff window open until the follow-up turn has landed
            entered.set()
            await release.wait()

    root = Root()

    actions = FakeActions()
    # turn 1: ask to transfer -> the LLM calls the handoff tool
    actions.add_user_speech(0.5, 1.5, "please transfer me to a specialist", stt_delay=0.2)
    actions.add_llm("", tool_calls=[FunctionToolCall(name="transfer", arguments="{}", call_id="1")])
    # turn 2 (follow-up): a normal specialist request that lands during the handoff window
    actions.add_user_speech(3.0, 4.0, "search oak road", stt_delay=0.2)
    actions.add_llm(
        "",
        input="search oak road",
        tool_calls=[FunctionToolCall(name="search", arguments='{"query": "oak road"}', call_id="2")],
    )
    actions.add_llm("nothing on oak road", input="no listings for oak road")
    actions.add_tts(0.5, input="nothing on oak road")

    session = create_session(actions, speed_factor=5.0, extra_kwargs={"max_tool_steps": 3})
    stt = session.stt
    audio_input = session.input.audio
    transcription_sync = (
        session.output.audio._synchronizer
        if isinstance(session.output.audio, _SyncedAudioOutput)
        else None
    )
    try:
        await session.start(root)
        audio_input.push(0.1)  # type: ignore[union-attr]

        with caplog.at_level(logging.WARNING):
            # wait until the handoff is paused inside the old agent's on_exit (window open)
            await asyncio.wait_for(entered.wait(), timeout=SESSION_TIMEOUT)
            old_activity = session._activity
            assert old_activity is not None
            assert old_activity._new_turns_blocked is True  # the window is open

            # advance virtual time so the follow-up turn (t=3.0) is delivered by the fake
            # STT/VAD and hits the outgoing activity while the window is held open
            await asyncio.sleep(1.5)
            release.set()  # let the handoff finish

            await asyncio.wait_for(stt.fake_user_speeches_done, timeout=SESSION_TIMEOUT)  # type: ignore[union-attr]

        await asyncio.sleep(1.0)
        with contextlib.suppress(RuntimeError):
            await session.drain()
    finally:
        await session.aclose()
        if transcription_sync is not None:
            await transcription_sync.aclose()

    dropped = [r for r in caplog.records if DROP_LOG in r.message]
    print(f"\n[window-race] current agent: {type(session.current_agent).__name__}")
    print(f"[window-race] specialist.searches: {specialist.searches}")
    print(f"[window-race] drop-log fired: {len(dropped)}x")

    # the handoff itself completes...
    assert type(session.current_agent).__name__ == "Specialist"
    # ...but on current main this assertion FAILS: the follow-up turn committed inside the
    # handoff window, was routed to the outgoing Root (which lacks `search`), and never
    # reached the Specialist -- exactly the reporter's stranded follow-up tool call.
    assert specialist.searches == ["oak road"], (
        f"#5990 reproduced: the handoff completed (current agent is Specialist) but the "
        f"follow-up tool turn was stranded in the handoff window -- specialist.search never "
        f"ran (searches={specialist.searches}, drop-log fired {len(dropped)}x)."
    )
