"""Chase the ACTUAL #5990 hang on the version that has it: 1.5.17.

Context (from the verbatim issue thread): the reporter says the hang is a 1.5.9->1.5.17
regression — 1.5.8 does NOT hang, and 1.6.0 (#6049) FIXED it. The maintainer (longcw)
tested 1.5.8 and 1.6.0 — the two CLEAN versions — and couldn't reproduce; they never
tested 1.5.17. So the honest chase is: reproduce the hang HERE on 1.5.17, then confirm
it's gone on 1.5.8 and 1.6.x.

Reporter's symptom (verbatim): after a root->specialist handoff, the specialist's FIRST
search executes and replies; then on a FOLLOW-UP tool-call turn it intermittently hangs —
`generate_reply` created, `session_usage_updated` repeats an identical ~13-token output
~8-10x, NO `function_tools_executed`, no assistant message, agent stuck until the caller
disconnects. Intermittent (sometimes the 1st post-handoff call, sometimes a later one).
"reproduces reliably under real audio with quick follow-up turns; may not surface with a
mock LLM." Reproduces with preemptive_generation on AND off.

Method: the reporter's EXACT agents, a REAL openai.LLM(gpt-4.1-mini) (real streaming
latency is what surfaces it), scripted fake PREFLIGHT STT / VAD / TTS, and a realistic
multi-turn call (transfer + several spaced follow-up searches). Diagnostic — asserts no
outcome; prints the per-attempt distribution so intermittency is visible.

Run:
  OPENAI_API_KEY=sk-... N_ATTEMPTS=6 uv run pytest --plugin openai \
      tests/test_hang_repro_5990.py -q -s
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

SESSION_TIMEOUT = 90  # script ends ~26s + drain; a full wedge-hang trips this
N_ATTEMPTS = int(os.environ.get("N_ATTEMPTS", "6"))
N_PREFLIGHT = 6
# the reporter's loop signature: a generate_reply that repeats ~8-10 identical tiny
# outputs with no tool exec. usage climbing well past (searches + replies) flags it.
LOOP_USAGE_FLAG = 6


class _StreamingFakeStream(FakeRecognizeStream):
    """Emit growing-prefix PREFLIGHT transcripts then a FINAL, per speech — mirrors a real
    streaming STT (deepgram nova-3) so preemptive generation engages the way it did for the
    reporter."""

    def _send_preflight(self, text: str) -> None:
        self._event_ch.send_nowait(
            SpeechEvent(
                type=SpeechEventType.PREFLIGHT_TRANSCRIPT,
                alternatives=[SpeechData(language=LanguageCode(""), text=text)],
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
    def __init__(self, *, fake_user_speeches=None, **_: object) -> None:
        super().__init__(fake_user_speeches=fake_user_speeches)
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


# --- The reporter's EXACT agents (verbatim instructions from the #5990 thread) ----------
_ALL_SEARCHES: list[str] = []
_ENTERED: list[str] = []


class SpecialistAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "You are a property specialist. Whenever the caller names a road or area, "
                "call search_listings for it. Call the tool again for each new property "
                "they ask about."
            )
        )

    async def on_enter(self) -> None:
        _ENTERED.append("specialist")

    @function_tool
    async def search_listings(self, ctx: RunContext, query: str) -> str:
        """Search property listings for a given road/area."""
        _ALL_SEARCHES.append(query)
        return f"No listings matched '{query}'."


class RootAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "You are a receptionist. As soon as the caller asks about a property, "
                "hand off to the specialist."
            )
        )

    async def on_enter(self) -> None:
        _ENTERED.append("root")

    @function_tool
    async def transfer_to_specialist(self, ctx: RunContext) -> Agent:
        """Hand off to the property specialist."""
        return SpecialistAgent()


# Realistic call: property A triggers handoff; then several spaced follow-up searches
# (a caller naming roads one after another). Spacing is conversational, NOT tight — the
# reporter's hang is on ordinary post-handoff turns, not turns racing the swap.
_TURNS = [
    (0.5, 1.6, "I'm looking for a property on Oak Road"),
    (2.2, 3.0, "search Elm Street for me"),
    (3.5, 4.3, "now try Maple Avenue"),
    (4.8, 5.6, "what about Birch Lane"),
    (6.1, 6.9, "also Cedar Court"),
    (7.4, 8.2, "and Pine Street"),
]
N_FOLLOWUPS = len(_TURNS) - 1  # everything after the transfer turn


def _script() -> FakeActions:
    actions = FakeActions()
    for start, end, text in _TURNS:
        actions.add_user_speech(start, end, text, stt_delay=0.15)
    return actions


def _item_desc(item: object) -> str:
    t = getattr(item, "type", "?")
    role = getattr(item, "role", "")
    if t == "function_call":
        return f"TOOLCALL:{getattr(item, 'name', '?')}"
    if t == "message":
        return f"MSG[{role}]:{(getattr(item, 'text_content', '') or '')[:32]}"
    return f"{t}:{role}"


async def _run_one(*, attempt: int) -> dict:
    _ALL_SEARCHES.clear()
    _ENTERED.clear()
    tasks_before = set(asyncio.all_tasks())

    session = create_session(
        _script(),
        speed_factor=1.0,  # REAL time — real LLM latency is the trigger
        turn_handling={"preemptive_generation": {"preemptive_tts": True}},
        extra_kwargs={"max_tool_steps": 3},
    )
    session._llm = openai.LLM(model="gpt-4.1-mini")
    session._tts = openai.TTS()

    counts = {"usage": 0, "fte": 0, "created": 0}
    items: list[str] = []
    session.on("session_usage_updated", lambda _e, c=counts: c.__setitem__("usage", c["usage"] + 1))
    session.on("function_tools_executed", lambda _e, c=counts: c.__setitem__("fte", c["fte"] + 1))
    session.on("speech_created", lambda _e, c=counts: c.__setitem__("created", c["created"] + 1))
    session.on("conversation_item_added", lambda e, it=items: it.append(_item_desc(e.item)))

    t0 = time.perf_counter()
    timed_out = False
    try:
        await asyncio.wait_for(run_session(session, RootAgent(), drain_delay=4), timeout=SESSION_TIMEOUT)
    except asyncio.TimeoutError:
        timed_out = True  # a full wedge-hang
    duration_s = round(time.perf_counter() - t0, 2)

    leftover = [
        t for t in asyncio.all_tasks() - tasks_before
        if not t.done() and t is not asyncio.current_task()
    ]
    for t in leftover:
        t.cancel()
    if leftover:
        await asyncio.gather(*leftover, return_exceptions=True)

    searches = list(_ALL_SEARCHES)
    # hang signature: fewer searches than follow-ups asked for, OR a full wedge (timeout),
    # OR the generate-loop (usage climbs well past what the executed searches explain).
    missed = max(0, N_FOLLOWUPS - len(searches))
    loop_suspected = counts["usage"] >= LOOP_USAGE_FLAG and counts["fte"] < len(searches) + 1
    hang_suspected = timed_out or missed > 0 or loop_suspected
    return {
        "attempt": attempt,
        "searches": searches,
        "n_searches": len(searches),
        "missed_followups": missed,
        "entered": list(_ENTERED),
        **counts,
        "timed_out": timed_out,
        "loop_suspected": loop_suspected,
        "hang_suspected": hang_suspected,
        "duration_s": duration_s,
        "items": items,
    }


def _print_attempt(r: dict) -> None:
    tags = []
    if r["timed_out"]:
        tags.append("WEDGE-TIMEOUT")
    if r["missed_followups"]:
        tags.append(f"MISSED {r['missed_followups']}/{N_FOLLOWUPS}")
    if r["loop_suspected"]:
        tags.append("LOOP?")
    tag = ("  <-- " + " ".join(tags)) if tags else ""
    print(
        f"[hang {r['attempt']}] searches={r['n_searches']}/{N_FOLLOWUPS} {r['searches']} "
        f"entered={r['entered']} usage={r['usage']} fte={r['fte']} created={r['created']} "
        f"dur={r['duration_s']}s{tag}"
    )
    print(f"    convo: {r['items']}")


@pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="needs OPENAI_API_KEY")
async def test_hang_repro_5990(caplog: pytest.LogCaptureFixture) -> None:
    """Diagnostic on 1.5.17 — never asserts an outcome. Read the mechanism off the data.

    Reproduced-hang tells:
      * hang_suspected on some attempts + intermittent (not all) = matches the report.
      * usage >> (searches + replies) with fte flat on an attempt = the generate-loop.
      * a WEDGE-TIMEOUT = the full stuck-until-disconnect hang.
    If NO attempt shows any hang tell across N runs, this harness doesn't surface it even on
    1.5.17 — say so; the reporter's real-audio/SIP timing may be needed.
    """
    monkeypatch_stt = pytest.MonkeyPatch()
    monkeypatch_stt.setattr(fake_session, "FakeSTT", _StreamingFakeSTT)
    results: list[dict] = []
    try:
        with caplog.at_level(logging.WARNING):
            for attempt in range(1, N_ATTEMPTS + 1):
                r = await _run_one(attempt=attempt)
                results.append(r)
                _print_attempt(r)
    finally:
        monkeypatch_stt.undo()

    hung = [r for r in results if r["hang_suspected"]]
    wedged = sum(1 for r in results if r["timed_out"])
    print("\n=== 1.5.17 hang-chase summary (mechanism, not verdict) ===")
    print(
        f"  attempts={len(results)} · hang-suspected {len(hung)}/{len(results)} · "
        f"wedge-timeouts {wedged}/{len(results)} · "
        f"searches per attempt: {[r['n_searches'] for r in results]}"
    )
    print(
        "  INTERPRET: intermittent hang tells (some but not all) = REPRODUCED the report.\n"
        "  all clean = harness doesn't surface it on 1.5.17 (real-audio timing may be needed)."
    )
    # never asserts an outcome (it's a diagnostic); assert only that data was collected.
    assert len(results) == N_ATTEMPTS
