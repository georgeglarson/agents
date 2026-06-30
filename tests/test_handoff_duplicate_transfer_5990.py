"""Hermetic regression test for the CONFIRMED #5990 root cause.

#5990's hang is NOT the end-of-turn drop (that is an adjacent, maintainer-acknowledged
gap, guarded separately in ``test_handoff_turn_drop_5990.py``). Phase-2 instrumentation
of the real-LLM repro confirmed the actual cause:

A real LLM emits the SAME handoff tool call multiple times in one turn (parallel /
duplicate tool calls). Each call returns the same target ``Agent``, so the tool-output
loop in ``AgentActivity`` sees more than one ``AgentTask`` and the
``"expected to receive only one AgentTask"`` guard sets ``ignore_task_switch=True``.
That discards the handoff entirely: ``update_agent`` is never called, the target agent
never starts, and every follow-up tool turn is stranded -> the reporter's loop / hang.

This was invisible to the earlier hermetic tests because the scripted ``FakeLLM`` emitted
exactly one ``transfer`` call; only a real LLM produced the duplicates. Scripting two
identical ``transfer`` calls reproduces it deterministically, no keys / audio / LiveKit
server needed. The real-LLM repro (``test_repro_realllm_5990.py``) stays as the faithful
live gate that also proves the post-fix chat context is valid for the OpenAI API.
"""

from __future__ import annotations

import asyncio
import logging

import pytest

from .fake_session import FakeActions, create_session, run_session
from .test_handoff_loop_repro_5990 import Root, Specialist, _call

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]

SESSION_TIMEOUT = 30


async def test_duplicate_transfer_calls_complete_handoff(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Two identical ``transfer`` calls in one turn must still complete the handoff.

    The pre-fix guard treats the second same-target ``AgentTask`` as an error and aborts
    the switch, so the Specialist never runs and its follow-up ``search`` is stranded.
    """
    specialist = Specialist()
    root = Root(specialist)

    actions = FakeActions()
    # Handoff turn: the LLM emits `transfer` TWICE in one turn -- the #5990 trigger
    # (parallel duplicate handoff calls, both returning the same Specialist instance).
    actions.add_user_speech(0.5, 1.4, "transfer me to a specialist", stt_delay=0.1)
    actions.add_llm("", tool_calls=[_call("transfer", "{}", "1"), _call("transfer", "{}", "2")])
    # Follow-up turn the specialist must handle (the reporter's stranded tool turn).
    actions.add_user_speech(2.0, 2.9, "please search oak road", stt_delay=0.1)
    actions.add_llm(
        "",
        input="please search oak road",
        tool_calls=[_call("search", '{"query": "oak road"}', "3")],
    )
    actions.add_llm("nothing on oak road", input="no listings for oak road", duration=0.4)
    actions.add_tts(0.6, input="nothing on oak road")

    session = create_session(actions, speed_factor=5.0, extra_kwargs={"max_tool_steps": 3})

    with caplog.at_level(logging.WARNING):
        await asyncio.wait_for(run_session(session, root, drain_delay=6), timeout=SESSION_TIMEOUT)

    # The duplicate same-target transfer calls must still complete the handoff...
    assert type(session.current_agent).__name__ == "Specialist"
    # ...so the specialist's follow-up tool actually executes (the #5990 symptom).
    assert specialist.searches == ["oak road"]
