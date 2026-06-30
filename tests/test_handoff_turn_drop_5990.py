"""Reproduction + diagnosis for livekit/agents #5990.

Bug: after an Agent handoff, a follow-up tool-call turn intermittently hangs — the
tool never executes and no reply commits, until the caller disconnects.

The suspected chokepoint is the end-of-turn drop in
``AgentActivity.on_end_of_turn`` (``agent_activity.py``): while ``_new_turns_blocked``
is set during the ``update_agent()`` transition window and the session is not closing,
the turn ``info`` is discarded — the ``# TODO(theomonnom): should we "forward" this
new turn`` site.

These tests are written diagnostic-first (issue #5990 is repro-gated; the maintainer
could not reproduce it). ``test_eot_dropped_*`` pins the *mechanism* deterministically;
``test_handoff_followup_*`` drives the reporter's full topology to confirm whether the
drop is what actually strands the follow-up turn.
"""

from __future__ import annotations

import asyncio
import logging

import pytest

from livekit.agents import Agent, RunContext, function_tool
from livekit.agents.llm import FunctionToolCall
from livekit.agents.voice.audio_recognition import _EndOfTurnInfo, _EndOfTurnMetrics
from livekit.agents.voice.transcription.synchronizer import _SyncedAudioOutput

from .fake_session import FakeActions, create_session, run_session

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]

SESSION_TIMEOUT = 30
DROP_LOG = "skipping user input, speech scheduling is paused"


def _eot(transcript: str) -> _EndOfTurnInfo:
    return _EndOfTurnInfo(
        skip_reply=False,
        new_transcript=transcript,
        transcript_confidence=1.0,
        metrics=_EndOfTurnMetrics(
            started_speaking_at=None,
            stopped_speaking_at=None,
            transcription_delay=None,
            end_of_turn_delay=None,
        ),
    )


# ---------------------------------------------------------------------------
# Mechanism: the end-of-turn drop during the handoff window (deterministic)
# ---------------------------------------------------------------------------


async def test_eot_dropped_during_handoff_window(caplog: pytest.LogCaptureFixture) -> None:
    """Pins the suspected chokepoint deterministically.

    With ``_new_turns_blocked=True`` (the window ``update_agent()`` opens) and the
    session NOT closing, a fresh end-of-turn is silently discarded: no
    ``_user_turn_completed_atask`` is scheduled and the transcript never reaches the
    chat context. Documents current (buggy) behavior — Phase 2 turns this into the
    forward-and-replay assertion.
    """
    actions = FakeActions()
    actions.add_user_speech(0.5, 1.5, "hello", stt_delay=0.2)
    actions.add_llm("hi", ttft=0.1, duration=0.1)
    actions.add_tts(0.5, ttfb=0.1, duration=0.1)

    agent = Agent(instructions="test agent")
    session = create_session(actions, speed_factor=5.0)
    await session.start(agent)
    transcription_sync = (
        session.output.audio._synchronizer
        if isinstance(session.output.audio, _SyncedAudioOutput)
        else None
    )
    try:
        activity = session._activity
        assert activity is not None

        # the window update_agent() opens on the old activity
        activity._new_turns_blocked = True

        before = activity._user_turn_completed_atask
        with caplog.at_level(logging.WARNING):
            committed = activity.on_end_of_turn(_eot("transfer me to the specialist"))

        # the turn is "committed" (consumed) but no turn-completion work is scheduled
        assert committed is True
        assert activity._user_turn_completed_atask is before  # nothing new scheduled
        # ...and the dropped transcript never reached the chat context
        joined = " ".join(
            i.text_content or "" for i in agent.chat_ctx.items if i.type == "message"
        )
        assert "transfer me to the specialist" not in joined
        # the drop is logged, not surfaced
        assert any(DROP_LOG in r.message for r in caplog.records)
    finally:
        await session.aclose()
        if transcription_sync is not None:
            await transcription_sync.aclose()


# ---------------------------------------------------------------------------
# Behavioral: the reporter's topology — root hands off, follow-up tool turns
# ---------------------------------------------------------------------------


class SpecialistAgent(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="property specialist; call search_listings per query")
        self.searches: list[str] = []

    @function_tool
    async def search_listings(self, ctx: RunContext, query: str) -> str:
        """Search property listings for a road/area."""
        self.searches.append(query)
        return f"no listings for {query}"


class RootAgent(Agent):
    def __init__(self, specialist: SpecialistAgent) -> None:
        super().__init__(instructions="receptionist; hand off to the specialist on any property ask")
        self._specialist = specialist

    @function_tool
    async def transfer_to_specialist(self, ctx: RunContext) -> Agent:
        """Hand off to the property specialist."""
        return self._specialist


async def test_handoff_followup_tools_execute(caplog: pytest.LogCaptureFixture) -> None:
    """Drive the reporter's flow: handoff, then two follow-up tool turns.

    Diagnostic: asserts both follow-up ``search_listings`` calls execute. If a turn is
    stranded, ``specialist.searches`` is short and the ``DROP_LOG`` warning tells us the
    EOT-drop is the cause (vs a downstream generation loop — Correction 2 in the plan).
    """
    specialist = SpecialistAgent()
    root = RootAgent(specialist)

    actions = FakeActions()
    # turn 1 — ask to transfer; LLM returns the handoff tool call
    actions.add_user_speech(0.5, 1.5, "transfer me", stt_delay=0.2)
    actions.add_llm(
        "",
        tool_calls=[FunctionToolCall(name="transfer_to_specialist", arguments="{}", call_id="1")],
    )
    # turn 2 — first specialist tool turn (the one that "usually works")
    actions.add_user_speech(3.0, 4.0, "search oak road", stt_delay=0.2)
    actions.add_llm(
        "",
        input="search oak road",
        tool_calls=[
            FunctionToolCall(
                name="search_listings", arguments='{"query": "oak road"}', call_id="2"
            )
        ],
    )
    actions.add_llm("nothing on oak road", input="no listings for oak road")
    actions.add_tts(0.5, input="nothing on oak road")
    # turn 3 — the follow-up tool turn the reporter says hangs
    actions.add_user_speech(6.0, 7.0, "search elm street", stt_delay=0.2)
    actions.add_llm(
        "",
        input="search elm street",
        tool_calls=[
            FunctionToolCall(
                name="search_listings", arguments='{"query": "elm street"}', call_id="3"
            )
        ],
    )
    actions.add_llm("nothing on elm street", input="no listings for elm street")
    actions.add_tts(0.5, input="nothing on elm street")

    session = create_session(actions, speed_factor=5.0, extra_kwargs={"max_tool_steps": 3})
    with caplog.at_level(logging.WARNING):
        await run_session(session, root, drain_delay=5)

    dropped = [r for r in caplog.records if DROP_LOG in r.message]
    # Diagnostic surface — printed on failure so we can read the actual interleaving
    print(f"\nsearches executed: {specialist.searches}")
    print(f"drop-log fired: {len(dropped)} time(s)")

    assert specialist.searches == ["oak road", "elm street"], (
        f"follow-up tool turn(s) stranded; executed={specialist.searches}; "
        f"drop-log fired {len(dropped)}x"
    )


async def test_followup_eot_dropped_in_real_handoff_window(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Force the race deterministically and observe what the drop actually does.

    ``drain()`` runs the old agent's ``on_exit`` BEFORE it pauses scheduling or detaches
    the reused streams, and before ``AgentSession`` swaps ``_activity`` to the new
    activity. So blocking in ``on_exit`` holds the handoff window fully open: the old
    activity is still current, ``_new_turns_blocked`` is True, audio still routes to it.
    A follow-up end-of-turn delivered now hits the real drop path.

    What this pins (Correction 2 in the plan): the dropped turn produces **silence** —
    no ``_user_turn_completed_atask``, no generation, the specialist never sees it. That
    is NOT the reporter's signature (a ``generate_reply`` created, then 8-10 identical
    tiny outputs). Evidence the EOT-drop is a real latent gap but likely a *separate*
    bug from the loop the reporter hit.
    """
    release = asyncio.Event()
    entered = asyncio.Event()

    specialist = SpecialistAgent()

    class HoldingRoot(RootAgent):
        async def on_exit(self) -> None:
            entered.set()
            await release.wait()

    root = HoldingRoot(specialist)

    actions = FakeActions()
    actions.add_user_speech(0.5, 1.5, "transfer me", stt_delay=0.2)
    actions.add_llm(
        "",
        tool_calls=[FunctionToolCall(name="transfer_to_specialist", arguments="{}", call_id="1")],
    )

    session = create_session(actions, speed_factor=5.0)
    transcription_sync = (
        session.output.audio._synchronizer
        if isinstance(session.output.audio, _SyncedAudioOutput)
        else None
    )
    try:
        await session.start(root)
        session.input.audio.push(0.1)  # type: ignore[union-attr]

        # wait until the handoff is paused inside the old agent's on_exit
        with caplog.at_level(logging.WARNING):
            await asyncio.wait_for(entered.wait(), timeout=SESSION_TIMEOUT)

            old_activity = session._activity
            assert old_activity is not None
            assert old_activity._new_turns_blocked is True  # window is open

            before = old_activity._user_turn_completed_atask
            # a follow-up turn lands in the window, exactly like the real AudioRecognition
            committed = old_activity.on_end_of_turn(_eot("now search elm street"))

            # the drop: consumed, but no work scheduled and nothing generated
            assert committed is True
            assert old_activity._user_turn_completed_atask is before

            release.set()  # let the handoff finish

        await asyncio.wait_for(session.drain(), timeout=SESSION_TIMEOUT)
    finally:
        await session.aclose()
        if transcription_sync is not None:
            await transcription_sync.aclose()

    dropped = [r for r in caplog.records if DROP_LOG in r.message]
    print(f"\n[real-window] drop-log fired: {len(dropped)}x")
    print(f"[real-window] specialist.searches after handoff: {specialist.searches}")

    # the follow-up was dropped during the window and never reached the new specialist
    assert "elm street" not in specialist.searches
    assert len(dropped) >= 1
