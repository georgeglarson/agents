"""Real-LLM reproduction of livekit/agents#5990 (self-contained, drop into tests/).

A root agent hands off to a specialist, then a follow-up turn asks the specialist to
search. After the handoff the specialist runs its search ZERO times: the model keeps
generating but the tool never fires. The standalone control (the same specialist + LLM,
no handoff) runs the search fine, isolating the fault to the handoff path.

Virtual-time hermetic tests never reproduced this, because virtual time collapses the
handoff window. A real streaming LLM introduces the latency that opens the race between
the post-handoff turn and the activity swap. STT/TTS stay fakes; only the LLM (and TTS)
are real. The fake STT emits PREFLIGHT transcripts so preemptive generation engages the
way a real streaming STT (deepgram, assemblyai, ...) drives it.

Run (needs an OpenAI key):
  OPENAI_API_KEY=sk-... uv run pytest --plugin openai tests/test_repro_5990.py -q -s
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import time

import pytest

from livekit.agents import Agent, LanguageCode, RunContext, function_tool
from livekit.agents.stt import SpeechData, SpeechEvent, SpeechEventType
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions
from livekit.plugins import openai

from . import fake_session
from .fake_session import FakeActions, create_session, run_session
from .fake_stt import FakeRecognizeStream, FakeSTT

pytestmark = [pytest.mark.plugin("openai")]

SESSION_TIMEOUT = 60
DROP_LOG = "skipping user input, speech scheduling is paused"
N_ATTEMPTS = int(os.environ.get("N_ATTEMPTS", "2"))
N_PREFLIGHT = 6


class _StreamingFakeStream(FakeRecognizeStream):
    """Emits a stream of PREFLIGHT (growing-prefix) transcripts then a FINAL, per speech."""

    def _send_preflight(self, text: str) -> None:
        self._event_ch.send_nowait(
            SpeechEvent(
                type=SpeechEventType.PREFLIGHT_TRANSCRIPT,
                alternatives=[SpeechData(text=text, language=LanguageCode(""))],
            )
        )

    async def _fake_user_speech_task(self) -> None:
        if not self._stt._fake_user_speeches:
            return
        await self._input_ch.recv()
        start = time.perf_counter()

        def now() -> float:
            return time.perf_counter() - start

        for sp in self._stt._fake_user_speeches:
            if not sp.transcript:
                ft = sp.end_time + sp.stt_delay
                if now() < ft:
                    await asyncio.sleep(ft - now())
                continue

            words = sp.transcript.split()
            span = sp.end_time - sp.start_time
            for k in range(1, N_PREFLIGHT + 1):
                frac = k / (N_PREFLIGHT + 1)
                t_emit = sp.start_time + span * frac
                if now() < t_emit:
                    await asyncio.sleep(t_emit - now())
                upto = max(1, round(len(words) * frac))
                self._send_preflight(" ".join(words[:upto]))

            ft = sp.end_time + sp.stt_delay
            if now() < ft:
                await asyncio.sleep(ft - now())
            self.send_fake_transcript(sp.transcript, is_final=True)

        with contextlib.suppress(asyncio.InvalidStateError):
            self._stt._done_fut.set_result(None)


class _StreamingFakeSTT(FakeSTT):
    """FakeSTT that advertises interim results and emits PREFLIGHT transcripts."""

    def __init__(self, *, fake_user_speeches=None, **_: object) -> None:
        super().__init__(fake_user_speeches=fake_user_speeches)
        # advertise streaming interim results so preemptive generation engages
        self._capabilities.interim_results = True

    def stream(
        self,
        *,
        language: str | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> _StreamingFakeStream:
        s = _StreamingFakeStream(stt=self, conn_options=conn_options)
        self._stream_ch.send_nowait(s)
        return s


class Specialist(Agent):
    def __init__(self) -> None:
        super().__init__(instructions="specialist; call search per property query")
        self.searches: list[str] = []

    @function_tool
    async def search(self, ctx: RunContext, query: str) -> str:
        """Search listings."""
        self.searches.append(query)
        return f"no listings for {query}"


class Root(Agent):
    def __init__(self, specialist: Specialist) -> None:
        super().__init__(instructions="receptionist; transfer on property ask")
        self._s = specialist

    @function_tool
    async def transfer(self, ctx: RunContext) -> Agent:
        """Hand off to the specialist."""
        return self._s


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
async def test_realllm_handoff_followup_stranded(caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch_stt = pytest.MonkeyPatch()
    monkeypatch_stt.setattr(fake_session, "FakeSTT", _StreamingFakeSTT)

    results: list[dict] = []
    try:
        for attempt in range(1, N_ATTEMPTS + 1):
            tasks_before = set(asyncio.all_tasks())
            specialist = Specialist()
            root = Root(specialist)

            actions = FakeActions()
            actions.add_user_speech(0.5, 1.6, "I need a property on Oak Road", stt_delay=0.15)
            # follow-up tool turns, tight gaps to stress the post-handoff window
            actions.add_user_speech(2.2, 3.1, "now search Elm Street", stt_delay=0.15)
            actions.add_user_speech(3.6, 4.5, "and also Ash Lane", stt_delay=0.15)

            session = create_session(
                actions,
                speed_factor=1.0,  # REAL time -- real LLM latency must not be virtualized
                turn_handling={"preemptive_generation": {"preemptive_tts": True}},
                extra_kwargs={"max_tool_steps": 3},
            )
            # swap in the REAL LLM + TTS (real streaming latency is the point)
            session._llm = openai.LLM(model="gpt-4.1-mini")
            session._tts = openai.TTS()

            counts = {"usage": 0, "fte": 0, "created": 0}
            items: list[str] = []
            session.on(
                "session_usage_updated", lambda _e, c=counts: c.__setitem__("usage", c["usage"] + 1)
            )
            session.on(
                "function_tools_executed", lambda _e, c=counts: c.__setitem__("fte", c["fte"] + 1)
            )
            session.on(
                "speech_created", lambda _e, c=counts: c.__setitem__("created", c["created"] + 1)
            )
            session.on("conversation_item_added", lambda e, it=items: it.append(_item_desc(e.item)))

            caplog.clear()
            with caplog.at_level(logging.WARNING):
                try:
                    await asyncio.wait_for(
                        run_session(session, root, drain_delay=4), timeout=SESSION_TIMEOUT
                    )
                except asyncio.TimeoutError:
                    pass  # a hang IS a candidate repro -- record it

            # the reproduced handoff loop can leave a dangling generation task; cancel
            # whatever this attempt spawned so it does not outlive the attempt
            leftover = [
                t
                for t in asyncio.all_tasks() - tasks_before
                if not t.done() and t is not asyncio.current_task()
            ]
            for t in leftover:
                t.cancel()
            if leftover:
                await asyncio.gather(*leftover, return_exceptions=True)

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

    # RED until #5990 is fixed: post-handoff the specialist must run the tools it is asked
    # for. Today it runs NONE (generations loop, nothing commits). The standalone control
    # below proves the same specialist + LLM works without a handoff.
    assert any(r["searches"] for r in results), (
        "#5990 reproduced: across all attempts the post-handoff specialist executed "
        f"ZERO search tools (results={results}). Standalone control executes them fine "
        "-> the handoff path strands follow-up tool turns."
    )


@pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="needs OPENAI_API_KEY")
async def test_realllm_specialist_standalone_control() -> None:
    """CONTROL: the SAME Specialist + real LLM, but as the ROOT agent (no handoff).

    Search executes here but not after a handoff -> the handoff path is the culprit. If it
    also failed here, the scenario/LLM would be the problem, not #5990.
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
        # GREEN: the same specialist + LLM runs its tools fine without a handoff. The
        # asymmetry vs the handoff test isolates #5990 to the handoff path.
        assert specialist.searches, (
            "control failed: specialist didn't search even standalone -> scenario/LLM "
            f"problem, not the handoff bug (searches={specialist.searches})"
        )
    finally:
        monkeypatch_stt.undo()
