"""Honest re-diagnosis of livekit/agents#5990 — MEASURES the mechanism, claims nothing.

Supersedes tests/test_repro_5990_sc.py (v3), which failed an adversarial audit on four
counts. This harness answers each blocker directly:

  B1 (the killer): v3 grepped ONE of five "...scheduling is paused" skip-logs
     ("skipping user input", agent_activity.py:2120). A follow-up turn skipped in the
     handoff/drain window fires a DIFFERENT line — 2228 or 2262 (inside
     _user_turn_completed_task) — so v3's `drop=0` never meant "no skip". Here we
     categorize EVERY skip site (2120/2215/2228/2262/2335) separately, and rely on
     `entered` + `fte` (never a conversation-trace scrape) to see what actually ran.

  B2: #5990 is a HANG. v3 caught TimeoutError and `pass`ed, recording nothing. Here we
     record timed_out (bool) + wall-clock duration explicitly, so "hung" is distinct from
     "terminated cleanly with no search".

  B3: v3's control differed in wording, gaps, AND turn count. Here treatment and control
     run the IDENTICAL script (same utterances, same timing, same structure). The ONLY
     difference is whether a handoff occurs: treatment enters via a Root that must
     transfer; control makes the Specialist the entry agent. The Specialist is the sole
     search-owner in BOTH arms, so its search list is a valid apples-to-apples metric.

  B4: v3's `assert any(r["searches"])` PASSES (reads as "not reproduced") the moment one
     attempt executes a search — likely under real-LLM nondeterminism. This is a
     diagnostic: it never asserts an outcome, it prints the full per-attempt distribution.
     Read the mechanism off the data; do not let a green/red mislead.

Run-1 (2026-07-01) was INCONCLUSIVE: an earlier version gave Root a search tool, so the
model answered without ever transferring and no handoff was exercised (specialist-entered
0/5). Fixed here — Root has NO search tool and is instructed to transfer any property
request (the v3 shape that reliably triggered the handoff).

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
# module-level marker so an agent's on_enter can announce which activity actually ran.
# entered == ['root', 'specialist'] means the handoff COMPLETED (specialist activity ran).
_ENTERED: list[str] = []


class Specialist(Agent):
    """The ONLY agent that can search. In the handoff arm it is reached via transfer; in
    the control arm it is the ENTRY agent (identical script, no handoff). Because it owns
    search in both arms, its search list is a valid apples-to-apples metric (B3)."""

    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "You are a property specialist. When the user asks about a property, "
                "call the search tool with their query."
            )
        )
        self.searches: list[str] = []

    async def on_enter(self) -> None:
        _ENTERED.append("specialist")

    @function_tool
    async def search(self, ctx: RunContext, query: str) -> str:
        """Search property listings for the given query."""
        self.searches.append(query)
        return f"no listings found for {query}"


class Root(Agent):
    """Receptionist with NO search tool — forced to hand off any property request.

    Run-1's inconclusive bug was giving Root a search tool: the model answered directly
    and never transferred, so no handoff was exercised. v3's Root (transfer-only) reliably
    triggered the handoff; restored here.
    """

    def __init__(self, specialist: Specialist) -> None:
        super().__init__(
            instructions=(
                "You are a receptionist. You CANNOT search for properties yourself. For "
                "ANY property request, immediately call the transfer tool to connect the "
                "user to the specialist."
            )
        )
        self._specialist = specialist

    async def on_enter(self) -> None:
        _ENTERED.append("root")

    @function_tool
    async def transfer(self, ctx: RunContext) -> Agent:
        """Connect the user to the property specialist."""
        return self._specialist  # Agent -> activity swap (the handoff under test)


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


# TIGHT: follow-ups arrive right after turn-1 (2.2s/3.6s) — likely mid-swap.
def _script_tight() -> FakeActions:
    actions = FakeActions()
    actions.add_user_speech(0.5, 1.6, "I need a property on Oak Road", stt_delay=0.15)
    actions.add_user_speech(2.2, 3.1, "now search Elm Street", stt_delay=0.15)
    actions.add_user_speech(3.6, 4.5, "and also Ash Lane", stt_delay=0.15)
    return actions


# SPACED: same utterances, but follow-ups land WELL AFTER the swap should have settled
# (9s/15s). If the handoff arm STILL strands here, it's a real bug, not a tight-timing race.
def _script_spaced() -> FakeActions:
    actions = FakeActions()
    actions.add_user_speech(0.5, 1.6, "I need a property on Oak Road", stt_delay=0.15)
    actions.add_user_speech(9.0, 10.0, "now search Elm Street", stt_delay=0.15)
    actions.add_user_speech(15.0, 16.0, "and also Ash Lane", stt_delay=0.15)
    return actions


async def _run_one(*, arm: str, handoff: bool, script_fn, attempt: int, caplog) -> dict:
    """Run one attempt. handoff=True → Root must transfer to Specialist; False → Specialist
    is the entry agent (no handoff). The Specialist is the search-owner in BOTH arms."""
    _ENTERED.clear()
    tasks_before = set(asyncio.all_tasks())

    specialist = Specialist()
    entry: Agent = Root(specialist) if handoff else specialist

    session = create_session(
        script_fn(),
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

    # B1: count EACH skip site separately (getMessage() so interpolation is applied).
    skips = {
        key: sum(1 for r in caplog.records if msg in r.getMessage())
        for key, msg in SKIP_LOGS.items()
    }
    # DIAG-EOT/DIAG-GEN traces (temporary agent_activity.py instrumentation) — WHICH agent
    # activity received each turn + which toolset generated. This is what run-2 couldn't see.
    diag = [r.getMessage() for r in caplog.records if r.getMessage().startswith("DIAG")]

    return {
        "arm": arm,
        "attempt": attempt,
        "searches": list(specialist.searches),  # specialist owns search in BOTH arms
        "entered": list(_ENTERED),  # ['root','specialist'] = handoff completed; ['root'] = stranded
        **counts,  # usage / fte (function_tools_executed — reliable tool-exec count) / created
        **skips,  # B1: per-site skip counts
        "timed_out": timed_out,  # B2: real hang?
        "duration_s": duration_s,
        "diag": diag,
        "items": items,  # NB: conversation trace does NOT include tool calls; rely on fte/searches
    }


def _print_attempt(r: dict) -> None:
    hangtag = "  <-- TIMED OUT (hang)" if r["timed_out"] else ""
    skipsum = {k: v for k, v in r.items() if k.startswith("skip_") and v}
    print(
        f"[{r['arm']} {r['attempt']}] searches={r['searches']} "
        f"entered={r['entered']} usage={r['usage']} fte={r['fte']} created={r['created']} "
        f"dur={r['duration_s']}s skips={skipsum or '{}'}{hangtag}"
    )
    print(f"    convo: {r['items']}")
    for d in r["diag"]:
        print(f"    {d}")


@pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="needs OPENAI_API_KEY")
async def test_rediagnose_5990(caplog: pytest.LogCaptureFixture) -> None:
    """Diagnostic — never asserts an outcome (B4). Prints the mechanism; read it off the data.

    Three arms, N_ATTEMPTS each:
      * handoff-tight  — follow-ups at 2.2s/3.6s (likely mid-swap)
      * handoff-spaced — same utterances at 9s/15s (well after the swap settles)
      * control        — specialist as entry agent, no handoff (baseline that should work)

    What to read (via the DIAG-EOT/DIAG-GEN traces from the temp instrumentation):
      * a follow-up's DIAG-EOT shows agent=Root  -> turn mis-routed to the outgoing root
        (which has no search tool) = the unfenced-window mis-route, WITHOUT a skip-log.
      * handoff-tight strands but handoff-spaced is clean -> tight-timing swap race.
      * handoff-spaced ALSO strands -> a real bug independent of timing.
      * any timed_out=True -> the reporter's HANG; none -> symptom differs, say so.
    """
    monkeypatch_stt = pytest.MonkeyPatch()
    monkeypatch_stt.setattr(fake_session, "FakeSTT", _StreamingFakeSTT)
    arms = [
        ("handoff-tight", True, _script_tight),
        ("handoff-spaced", True, _script_spaced),
        ("control", False, _script_tight),
    ]
    results: dict[str, list[dict]] = {name: [] for name, _, _ in arms}
    try:
        for name, handoff, script_fn in arms:
            for attempt in range(1, N_ATTEMPTS + 1):
                r = await _run_one(
                    arm=name, handoff=handoff, script_fn=script_fn, attempt=attempt, caplog=caplog
                )
                results[name].append(r)
                _print_attempt(r)
    finally:
        monkeypatch_stt.undo()

    def _summary(label: str, rs: list[dict]) -> None:
        no_search = sum(1 for r in rs if not r["searches"])
        partial = sum(1 for r in rs if 0 < len(r["searches"]) < 3)
        hangs = sum(1 for r in rs if r["timed_out"])
        entered_specialist = sum(1 for r in rs if "specialist" in r["entered"])
        skip_totals: dict[str, int] = {}
        for r in rs:
            for k in SKIP_LOGS:
                if r[k]:
                    skip_totals[k] = skip_totals.get(k, 0) + r[k]
        print(
            f"  {label}: no-search {no_search}/{len(rs)} · partial {partial}/{len(rs)} · "
            f"hangs {hangs}/{len(rs)} · specialist-entered {entered_specialist}/{len(rs)} · "
            f"skips {skip_totals or '{}'}"
        )

    print("\n=== re-diagnosis summary (mechanism, not verdict) ===")
    for name, _, _ in arms:
        _summary(name, results[name])
    print(
        "\nINTERPRET (do NOT claim a repro unless the data proves the mechanism):\n"
        "  - a follow-up DIAG-EOT with agent=Root = turn mis-routed to the outgoing root.\n"
        "  - tight strands + spaced clean = tight-timing swap race (matches #5990's window).\n"
        "  - spaced ALSO strands = real bug independent of timing.\n"
        "  - no hang anywhere = symptom differs from the reporter's HANG; say so honestly."
    )

    # B4: assert only that we COLLECTED data, never a particular outcome.
    assert all(len(v) == N_ATTEMPTS for v in results.values())
