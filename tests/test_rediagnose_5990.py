"""Honest re-diagnosis of livekit/agents#5990 — MEASURES the mechanism, claims nothing.

Supersedes tests/test_repro_5990_sc.py (v3), which failed an adversarial audit on four
counts. This harness answers each blocker directly:

  B1 (the killer): v3 grepped ONE of five "...scheduling is paused" skip-logs
     ("skipping user input", agent_activity.py:2120). A follow-up turn skipped in the
     handoff/drain window fires a DIFFERENT line — 2228 or 2262 (inside
     _user_turn_completed_task) — so v3's `drop=0` never meant "no skip". Here we
     categorize EVERY skip site (2120/2215/2228/2262/2335) separately, and also record
     whether the turn reached generation and whether the transfer tool was even called.

  B2: #5990 is a HANG. v3 caught TimeoutError and `pass`ed, recording nothing. Here we
     record timed_out (bool) + wall-clock duration explicitly, so "hung" is distinct from
     "terminated cleanly with no search".

  B3: v3's control differed in wording, gaps, AND turn count. Here treatment and control
     run the IDENTICAL script (same utterances, same timing, same structure, same agent
     instructions, same search tool); the ONLY difference is whether `transfer` returns an
     Agent (→ activity swap / handoff) or a string (→ no swap). That isolates the handoff.

  B4: v3's `assert any(r["searches"])` PASSES (reads as "not reproduced") the moment one
     attempt executes a search — likely under real-LLM nondeterminism. This is a
     diagnostic: it never asserts an outcome, it prints the full per-attempt distribution.
     Read the mechanism off the data; do not let a green/red mislead.

Run (needs an OpenAI key; real LLM latency is the point — do NOT virtualize time):
  OPENAI_API_KEY=sk-... N_ATTEMPTS=5 uv run pytest --plugin openai \
      tests/test_rediagnose_5990.py -q -s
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
N_ATTEMPTS = int(os.environ.get("N_ATTEMPTS", "2"))
N_PREFLIGHT = 6

# B1 — the FIVE distinct "scheduling is paused"-family skip sites in agent_activity.py.
# A skipped follow-up turn can land on ANY of these; v3 only watched the first.
SKIP_LOGS = {
    "skip_2120_eot": "skipping user input, speech scheduling is paused",
    "skip_2215_uninterruptible": "skipping reply to user input, current speech generation cannot be interrupted",  # noqa: E501
    "skip_2228_before_outc": "skipping on_user_turn_completed, speech scheduling is paused",
    "skip_2262_after_outc": "skipping reply to user input, speech scheduling is paused",
    "skip_2335_turn_exceeded": "skipping user turn exceeded, speech scheduling is paused",
}


class _StreamingFakeStream(FakeRecognizeStream):
    """Emits a stream of PREFLIGHT (growing-prefix) transcripts then a FINAL, per speech.

    PREFLIGHT is what real streaming STTs (deepgram v2, assemblyai, ...) emit and what
    drives preemptive generation — the fake needs it to exercise the real cascade.
    """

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


# --- Agents -------------------------------------------------------------------
# B3: ONE agent class for both arms. Identical instructions, identical `search` tool.
# The ONLY thing that changes between treatment and control is what `transfer` returns:
# an Agent (→ handoff/activity-swap) vs a string (→ no swap). Nothing else differs, so a
# treatment-vs-control asymmetry can only be the handoff.

_SHARED_INSTRUCTIONS = (
    "You are a real-estate assistant. When the user asks about a property, call the "
    "search tool with their query. If the user first asks to be connected to a "
    "specialist, call the transfer tool once."
)

# module-level marker so an agent's on_enter can announce which activity actually ran
_ENTERED: list[str] = []


class Assistant(Agent):
    """Carries `search`. In the handoff arm this is the specialist reached via transfer;
    in the control arm the same class (as the front agent) answers directly."""

    def __init__(self, name: str, handoff_target: "Assistant | None") -> None:
        super().__init__(instructions=_SHARED_INSTRUCTIONS)
        self._name = name
        self._target = handoff_target
        self.searches: list[str] = []

    async def on_enter(self) -> None:
        _ENTERED.append(self._name)

    @function_tool
    async def search(self, ctx: RunContext, query: str) -> str:
        """Search property listings for the given query."""
        self.searches.append(query)
        return f"no listings found for {query}"

    @function_tool
    async def transfer(self, ctx: RunContext):
        """Connect the user to the property specialist."""
        if self._target is not None:
            return self._target  # Agent -> activity swap (the handoff under test)
        return "You're already speaking with the specialist."  # str -> no swap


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


# IDENTICAL script for both arms (B3). Utterances, gaps, and turn count all match.
def _script() -> FakeActions:
    actions = FakeActions()
    actions.add_user_speech(0.5, 1.6, "I need a property on Oak Road", stt_delay=0.15)
    actions.add_user_speech(2.2, 3.1, "now search Elm Street", stt_delay=0.15)
    actions.add_user_speech(3.6, 4.5, "and also Ash Lane", stt_delay=0.15)
    return actions


async def _run_one(*, handoff: bool, attempt: int, caplog: pytest.LogCaptureFixture) -> dict:
    """Run one attempt. handoff=True → transfer returns an Agent (swap); False → control."""
    _ENTERED.clear()
    tasks_before = set(asyncio.all_tasks())

    if handoff:
        specialist = Assistant("specialist", handoff_target=None)
        entry = Assistant("root", handoff_target=specialist)
        answer_agent = specialist  # the specialist is where search should run
    else:
        entry = Assistant("root", handoff_target=None)
        answer_agent = entry  # no swap; the same agent answers the follow-ups

    session = create_session(
        _script(),
        speed_factor=1.0,  # REAL time — real LLM latency must not be virtualized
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

    caplog.clear()
    t0 = time.perf_counter()
    timed_out = False
    with caplog.at_level(logging.WARNING):
        try:
            await asyncio.wait_for(
                run_session(session, entry, drain_delay=4), timeout=SESSION_TIMEOUT
            )
        except asyncio.TimeoutError:
            timed_out = True  # B2: a HANG — record it explicitly, do not swallow silently
    duration_s = round(time.perf_counter() - t0, 2)

    leftover = [
        t
        for t in asyncio.all_tasks() - tasks_before
        if not t.done() and t is not asyncio.current_task()
    ]
    for t in leftover:
        t.cancel()
    if leftover:
        await asyncio.gather(*leftover, return_exceptions=True)

    # B1: count EACH skip site separately, not just the EOT-drop line.
    skips = {
        key: sum(1 for r in caplog.records if msg in r.message) for key, msg in SKIP_LOGS.items()
    }
    transfer_calls = sum(1 for it in items if it.startswith("TOOLCALL:transfer"))
    search_calls = sum(1 for it in items if it.startswith("TOOLCALL:search"))

    return {
        "arm": "handoff" if handoff else "control",
        "attempt": attempt,
        "searches": list(answer_agent.searches),
        "transfer_toolcalls": transfer_calls,  # step 2: did the model even ask to transfer?
        "search_toolcalls": search_calls,  # did the model even ask to search?
        "entered": list(_ENTERED),  # which activities actually started (handoff completed?)
        **counts,  # usage / fte (function_tools_executed) / created (speech_created)
        **skips,  # B1: per-site skip counts
        "timed_out": timed_out,  # B2: real hang?
        "duration_s": duration_s,
        "items": items,
    }


def _print_attempt(r: dict) -> None:
    hangtag = "  <-- TIMED OUT (hang)" if r["timed_out"] else ""
    skipsum = {k: v for k, v in r.items() if k.startswith("skip_") and v}
    print(
        f"[{r['arm']} {r['attempt']}] searches={r['searches']} "
        f"transfer_calls={r['transfer_toolcalls']} search_calls={r['search_toolcalls']} "
        f"entered={r['entered']} usage={r['usage']} fte={r['fte']} created={r['created']} "
        f"dur={r['duration_s']}s skips={skipsum or '{}'}{hangtag}"
    )
    print(f"    convo: {r['items']}")


@pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="needs OPENAI_API_KEY")
async def test_rediagnose_5990(caplog: pytest.LogCaptureFixture) -> None:
    """Diagnostic — never asserts an outcome (B4). Prints the mechanism; read it off the data.

    Runs N_ATTEMPTS of the handoff arm and N_ATTEMPTS of the identical-script control arm.
    What to read from the output:
      * control searches non-empty, handoff searches empty  -> asymmetry IS the handoff (B3)
      * any timed_out=True                                   -> the real HANG occurs (B2)
      * when a follow-up is lost, which skip_* fired          -> WHERE it's dropped (B1)
      * transfer_toolcalls==0 on a "stranded" attempt         -> model just didn't transfer,
                                                                 NOT a framework bug (step 2)
    """
    monkeypatch_stt = pytest.MonkeyPatch()
    monkeypatch_stt.setattr(fake_session, "FakeSTT", _StreamingFakeSTT)
    handoff_results: list[dict] = []
    control_results: list[dict] = []
    try:
        for attempt in range(1, N_ATTEMPTS + 1):
            r = await _run_one(handoff=True, attempt=attempt, caplog=caplog)
            handoff_results.append(r)
            _print_attempt(r)
        for attempt in range(1, N_ATTEMPTS + 1):
            r = await _run_one(handoff=False, attempt=attempt, caplog=caplog)
            control_results.append(r)
            _print_attempt(r)
    finally:
        monkeypatch_stt.undo()

    def _summary(label: str, rs: list[dict]) -> None:
        no_search = sum(1 for r in rs if not r["searches"])
        hangs = sum(1 for r in rs if r["timed_out"])
        entered_specialist = sum(1 for r in rs if "specialist" in r["entered"])
        skip_totals: dict[str, int] = {}
        for r in rs:
            for k in SKIP_LOGS:
                if r[k]:
                    skip_totals[k] = skip_totals.get(k, 0) + r[k]
        print(
            f"  {label}: no-search {no_search}/{len(rs)} · hangs {hangs}/{len(rs)} · "
            f"specialist-entered {entered_specialist}/{len(rs)} · skips {skip_totals or '{}'}"
        )

    print("\n=== re-diagnosis summary (mechanism, not verdict) ===")
    _summary("handoff", handoff_results)
    _summary("control", control_results)
    print(
        "\nINTERPRET (do NOT claim a repro unless the data proves the mechanism):\n"
        "  - handoff strands + control clean + a skip_* fired = framework skip (real bug).\n"
        "  - both arms search fine = no bug this run (model behavior / not reproduced).\n"
        "  - no hang anywhere = symptom differs from the reporter's HANG; say so honestly.\n"
        "  - transfer_toolcalls==0 on stranded attempts = model didn't transfer, not a bug."
    )

    # B4: assert only that we COLLECTED data, never a particular outcome.
    assert len(handoff_results) == N_ATTEMPTS and len(control_results) == N_ATTEMPTS
