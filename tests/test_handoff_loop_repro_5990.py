"""Faithful hermetic reproduction attempt for the #5990 loop.

The earlier hermetic tests stayed clean because ``FakeSTT`` emits
``INTERIM_TRANSCRIPT`` events, but the preemptive-generation cascade that produces the
reporter's 8-10 identical ``generate_reply`` outputs is driven by
``PREFLIGHT_TRANSCRIPT`` events (``audio_recognition.py``:1112 -> on_preemptive_generation).
Real streaming STTs (deepgram stt_v2, assemblyai, cartesia, soniox) emit PREFLIGHT; the
fake didn't. This STT does — so it drives the same cascade real STT drives, on the same
event type, without keys/audio/LiveKit.

Probe: drive the reporter's topology (root -> specialist handoff, then a follow-up
tool turn) with a *stream* of PREFLIGHT transcripts + preemptive generation enabled, and
watch whether the follow-up turn loops (generate_reply created, function_tools_executed
never fires).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time

import pytest

from livekit.agents import NOT_GIVEN, Agent, LanguageCode, RunContext, function_tool
from livekit.agents.llm import FunctionToolCall
from livekit.agents.stt import SpeechData, SpeechEvent, SpeechEventType
from livekit.agents.types import DEFAULT_API_CONNECT_OPTIONS, APIConnectOptions

from . import fake_session
from .fake_session import FakeActions, create_session, run_session
from .fake_stt import FakeRecognizeStream, FakeSTT

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]

SESSION_TIMEOUT = 30
DROP_LOG = "skipping user input, speech scheduling is paused"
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


def _call(name: str, args: str, cid: str) -> FunctionToolCall:
    return FunctionToolCall(name=name, arguments=args, call_id=cid)


@pytest.mark.parametrize("preemptive", [True, False])
async def test_handoff_followup_loop_with_preflight(
    preemptive: bool, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    # swap the harness STT for the PREFLIGHT-emitting one
    monkeypatch.setattr(fake_session, "FakeSTT", _StreamingFakeSTT)

    specialist = Specialist()
    root = Root(specialist)

    actions = FakeActions()
    actions.add_user_speech(0.5, 1.4, "transfer me to a specialist", stt_delay=0.1)
    actions.add_llm("", tool_calls=[_call("transfer", "{}", "1")])
    # follow-up tool turns after the handoff
    for i, q in enumerate(["oak road", "elm street"], start=2):
        t = 0.6 + i * 1.2
        actions.add_user_speech(t, t + 0.9, f"please search {q}", stt_delay=0.1)
        actions.add_llm(
            "",
            input=f"please search {q}",
            tool_calls=[_call("search", f'{{"query": "{q}"}}', str(i))],
        )
        actions.add_llm(f"nothing on {q}", input=f"no listings for {q}", duration=0.4)
        actions.add_tts(0.6, input=f"nothing on {q}")

    pg = {"preemptive_tts": True} if preemptive else {"enabled": False}
    session = create_session(
        actions,
        speed_factor=5.0,
        turn_handling={"preemptive_generation": pg},
        extra_kwargs={"max_tool_steps": 3},
    )

    counts = {"usage": 0, "fte": 0, "created": 0}
    session.on("session_usage_updated", lambda _e: counts.__setitem__("usage", counts["usage"] + 1))
    session.on("function_tools_executed", lambda _e: counts.__setitem__("fte", counts["fte"] + 1))
    session.on("speech_created", lambda _e: counts.__setitem__("created", counts["created"] + 1))

    with caplog.at_level(logging.WARNING):
        await asyncio.wait_for(run_session(session, root, drain_delay=6), timeout=SESSION_TIMEOUT)

    dropped = [r for r in caplog.records if DROP_LOG in r.message]

    # Characterization: even with the faithful PREFLIGHT-driven preemptive cascade
    # engaged, the handoff + follow-up tool turns complete correctly. The reporter's
    # loop needs the cascade to COINCIDE with the handoff window (real-timing race),
    # which virtual time collapses -> the loop is not reproduced here.
    assert specialist.searches == ["oak road", "elm street"]  # both execute, no stranding
    assert counts["fte"] == 3  # handoff transfer + 2 searches all fired
    assert len(dropped) == 0
    if preemptive:
        # confirm the cascade actually engaged (many preemptive speeches created)
        assert counts["created"] > counts["fte"]
