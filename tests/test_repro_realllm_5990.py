"""Hybrid live repro for #5990 (George-approved option A): deterministic fake
audio/STT scaffold + REAL openai.LLM for real streaming latency.

Why hybrid: 5 hermetic conditions (virtual time) never reproduced the loop because
virtual time collapses the handoff window. A real LLM introduces real streaming
latency, which is the timing that opens the race between the post-handoff turn's
generation/tool-exec and the activity swap. STT stays a PREFLIGHT-emitting fake so the
preemptive cascade engages deterministically; only the LLM (and TTS) are real.

Run (bounded PAYG):
  OPENAI_API_KEY=$(pass show ai/openai) uv run pytest --plugin openai \\
    tests/test_repro_realllm_5990.py -q -s

Watches N attempts for the reporter's loop signature: a follow-up tool turn where the
tool never executes (function_tools_executed missing / search stranded) and/or the
generate_reply count balloons on one turn.
"""

from __future__ import annotations

import asyncio
import logging
import os

import pytest

from livekit.agents import Agent, RunContext, function_tool
from livekit.plugins import openai

from . import fake_session
from .fake_session import FakeActions, create_session, run_session
from .test_handoff_loop_repro_5990 import Root, Specialist, _StreamingFakeSTT

pytestmark = [pytest.mark.plugin("openai")]

SESSION_TIMEOUT = 60
DROP_LOG = "skipping user input, speech scheduling is paused"
N_ATTEMPTS = int(os.environ.get("N_ATTEMPTS", "2"))


def _item_desc(item: object) -> str:
    t = getattr(item, "type", "?")
    role = getattr(item, "role", "")
    if t == "function_call":
        return f"TOOLCALL:{getattr(item, 'name', '?')}({getattr(item, 'arguments', '')})"
    if t == "function_call_output":
        return f"TOOLOUT:{str(getattr(item, 'output', ''))[:40]}"
    if t == "message":
        txt = getattr(item, "text_content", "") or ""
        return f"MSG[{role}]:{txt[:50]}"
    return f"{t}:{role}"


@pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="needs OPENAI_API_KEY")
async def test_realllm_handoff_followup_loop(caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch_stt = pytest.MonkeyPatch()
    monkeypatch_stt.setattr(fake_session, "FakeSTT", _StreamingFakeSTT)

    results: list[dict] = []
    try:
        for attempt in range(1, N_ATTEMPTS + 1):
            specialist = Specialist()
            root = Root(specialist)

            actions = FakeActions()
            actions.add_user_speech(0.5, 1.6, "I need a property on Oak Road", stt_delay=0.15)
            # follow-up tool turns, tight gaps to stress the post-handoff window
            actions.add_user_speech(2.2, 3.1, "now search Elm Street", stt_delay=0.15)
            actions.add_user_speech(3.6, 4.5, "and also Ash Lane", stt_delay=0.15)

            session = create_session(
                actions,
                speed_factor=1.0,  # REAL time — real LLM latency must not be virtualized
                turn_handling={"preemptive_generation": {"preemptive_tts": True}},
                extra_kwargs={"max_tool_steps": 3},
            )
            # swap in the REAL LLM + TTS (real streaming latency is the point)
            session._llm = openai.LLM(model="gpt-4.1-mini")
            session._tts = openai.TTS()

            counts = {"usage": 0, "fte": 0, "created": 0}
            items: list[str] = []
            session.on(
                "session_usage_updated", lambda _e: counts.__setitem__("usage", counts["usage"] + 1)
            )
            session.on(
                "function_tools_executed", lambda _e: counts.__setitem__("fte", counts["fte"] + 1)
            )
            session.on(
                "speech_created", lambda _e: counts.__setitem__("created", counts["created"] + 1)
            )
            session.on("conversation_item_added", lambda e: items.append(_item_desc(e.item)))

            caplog.clear()
            with caplog.at_level(logging.WARNING):
                try:
                    await asyncio.wait_for(
                        run_session(session, root, drain_delay=4), timeout=SESSION_TIMEOUT
                    )
                except asyncio.TimeoutError:
                    pass  # a hang IS a candidate repro — record it

            dropped = sum(1 for r in caplog.records if DROP_LOG in r.message)
            rec = {
                "attempt": attempt,
                "searches": list(specialist.searches),
                **counts,
                "drop": dropped,
            }
            results.append(rec)
            print(
                f"[realllm {attempt}/{N_ATTEMPTS}] searches={rec['searches']} "
                f"usage={rec['usage']} fte={rec['fte']} created={rec['created']} drop={rec['drop']}"
            )
            print(f"    conversation: {items}")
    finally:
        monkeypatch_stt.undo()

    print("\n=== summary ===")
    for r in results:
        print(r)
    stranded = [r for r in results if len(r["searches"]) < 1]
    print(f"\nattempts with NO specialist search at all: {len(stranded)}/{N_ATTEMPTS}")

    # RED until #5990 is fixed: post-handoff, the specialist must execute the tools it
    # is asked for. Today it executes NONE (generations loop, nothing commits). The
    # standalone control proves the same specialist+LLM works without a handoff.
    assert any(r["searches"] for r in results), (
        "#5990 reproduced: across all attempts the post-handoff specialist executed "
        f"ZERO search tools (results={results}). Standalone control executes them fine "
        "-> the handoff path strands follow-up tool turns."
    )


@pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="needs OPENAI_API_KEY")
async def test_realllm_specialist_standalone_control() -> None:
    """CONTROL: the SAME Specialist + real LLM, but as the ROOT agent (no handoff).

    If search executes here but not after a handoff, the handoff path is the culprit
    (isolates the bug). If it also fails here, the scenario/LLM is the problem, not #5990.
    """
    monkeypatch_stt = pytest.MonkeyPatch()
    monkeypatch_stt.setattr(fake_session, "FakeSTT", _StreamingFakeSTT)
    try:
        specialist = Specialist()
        actions = FakeActions()
        actions.add_user_speech(0.5, 1.6, "please search Elm Street", stt_delay=0.15)
        actions.add_user_speech(2.6, 3.6, "and also Ash Lane", stt_delay=0.15)

        session = create_session(
            actions,
            speed_factor=1.0,
            turn_handling={"preemptive_generation": {"preemptive_tts": True}},
            extra_kwargs={"max_tool_steps": 3},
        )
        session._llm = openai.LLM(model="gpt-4.1-mini")
        session._tts = openai.TTS()
        items: list[str] = []
        session.on("conversation_item_added", lambda e: items.append(_item_desc(e.item)))

        await asyncio.wait_for(
            run_session(session, specialist, drain_delay=4), timeout=SESSION_TIMEOUT
        )
        print(f"\n[control standalone] searches={specialist.searches}")
        print(f"    conversation: {items}")
        # GREEN now: the same specialist + LLM executes its tools fine without a handoff.
        # The asymmetry vs the handoff test isolates #5990 to the handoff path.
        assert specialist.searches, (
            "control failed: specialist didn't search even standalone -> scenario/LLM "
            f"problem, not the handoff bug (searches={specialist.searches})"
        )
    finally:
        monkeypatch_stt.undo()
