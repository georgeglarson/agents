"""Empirical answer to livekit/agents #6204 (scrub PII before the transcript
leaves for the LLM) using only hooks that ship today.

Two behaviours, both driven through the real pipeline
(FakeSTT -> stt_node -> AgentActivity -> preemptive generation / on_user_turn_completed
-> generate_reply -> LLM), capturing exactly what the LLM is handed:

  * `on_user_turn_completed` redaction LEAKS the raw transcript, because
    preemptive generation (ON by default) already fired the LLM with the raw
    text before the hook runs. -> test_on_user_turn_completed_leaks_*

  * redacting in `stt_node` mutates the transcript UPSTREAM of the preemptive
    fork, so even the preemptive request carries only redacted text. This is
    the honest #6204 answer. -> test_stt_node_redaction_*

The `redact()` fn and the agents here are written to drop unchanged into a
console-mode example agent for the live (audible) demo.
"""

from __future__ import annotations

import re
from collections.abc import AsyncGenerator, AsyncIterable

import pytest

from livekit import rtc
from livekit.agents import Agent, AgentSession, LanguageCode, ModelSettings, TurnHandlingOptions
from livekit.agents.llm.chat_context import ChatContext, ChatMessage
from livekit.agents.stt import SpeechData, SpeechEvent, SpeechEventType

from .fake_session import FakeActions, create_session, run_session

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]


# --- reusable redactor (drops into a console demo unchanged) ---
_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")

# transcript-bearing events whose text feeds the LLM (and any preemptive call)
_TRANSCRIPT_EVENTS = (
    SpeechEventType.INTERIM_TRANSCRIPT,
    SpeechEventType.PREFLIGHT_TRANSCRIPT,
    SpeechEventType.FINAL_TRANSCRIPT,
)


def redact(text: str) -> str:
    text = _SSN.sub("[US_SSN]", text)
    text = _EMAIL.sub("[EMAIL]", text)
    return text


def redact_chat_history(ctx: ChatContext) -> None:
    """End-of-call redaction (#6050): scrub PII from messages already at rest in a
    ChatContext, in place. Wire via JobContext.add_shutdown_callback over
    session.history. Same context-free caveats as redact(). Only redacts the str
    parts of ChatMessage content; FunctionCall args / FunctionCallOutput output are
    a separate concern (a tool that returned PII) and not covered here."""
    for item in ctx.items:
        if isinstance(item, ChatMessage):
            for i, part in enumerate(item.content):
                if isinstance(part, str):
                    item.content[i] = redact(part)


async def redact_transcript_events(
    source: AsyncIterable[SpeechEvent],
) -> AsyncGenerator[SpeechEvent, None]:
    """Scrub the text of every transcript-bearing event before it flows downstream.
    Covers INTERIM/PREFLIGHT/FINAL — preflight is the one that drives preemptive
    generation on STTs that support it, so it must be scrubbed too. Non-transcript
    events (start/end of speech, usage) pass through untouched."""
    async for event in source:
        if event.type in _TRANSCRIPT_EVENTS:
            for alt in event.alternatives:
                alt.text = redact(alt.text)
        yield event


class TurnHookRedactingAgent(Agent):
    """Redacts in `on_user_turn_completed` — the hook the #6204 thread reaches for.
    Too late: preemptive generation already sent the raw transcript."""

    def __init__(self) -> None:
        super().__init__(instructions="you are a test agent")

    async def on_user_turn_completed(self, turn_ctx: ChatContext, new_message: ChatMessage) -> None:
        for i, part in enumerate(new_message.content):
            if isinstance(part, str):
                new_message.content[i] = redact(part)


class SttNodeRedactingAgent(Agent):
    """Redacts in `stt_node`, upstream of the preemptive-generation fork, so the
    raw transcript never reaches the LLM even with preemptive generation on."""

    def __init__(self) -> None:
        super().__init__(instructions="you are a test agent")

    async def stt_node(
        self, audio: AsyncIterable[rtc.AudioFrame], model_settings: ModelSettings
    ) -> AsyncGenerator[SpeechEvent, None]:
        async for event in redact_transcript_events(
            Agent.default.stt_node(self, audio, model_settings)
        ):
            yield event


RAW = "my social security number is 123-45-6789 and my email is jane@example.com"
REDACTED = "my social security number is [US_SSN] and my email is [EMAIL]"


async def _user_text_seen_by_llm(
    agent: Agent, *, turn_handling: TurnHandlingOptions | None = None
) -> str:
    """Drive one user turn through `agent` (preemptive generation ON by default)
    and return every user message text the LLM was actually handed, joined —
    across the preemptive call and any committed re-call."""
    actions = FakeActions()
    actions.add_user_speech(0.0, 1.0, transcript=RAW)
    # canned reply keyed to the redacted text; the raw preemptive call (if any)
    # is still captured below before it reaches the FakeLLM.
    actions.add_llm(content="Understood, noted.", input=REDACTED)
    actions.add_tts(0.5)

    session = create_session(actions, turn_handling=turn_handling)

    captured: list[ChatContext] = []
    _orig_chat = session.llm.chat

    def _capturing_chat(**kwargs):
        captured.append(kwargs["chat_ctx"].copy())
        return _orig_chat(**kwargs)

    session.llm.chat = _capturing_chat  # type: ignore[method-assign]

    await run_session(session, agent)

    assert captured, "LLM.chat was never called"
    user_texts = [
        item.text_content
        for ctx in captured
        for item in ctx.items
        if getattr(item, "type", None) == "message" and getattr(item, "role", None) == "user"
    ]
    assert user_texts, "no user message reached the LLM"
    return "\n".join(t for t in user_texts if t)


async def test_on_user_turn_completed_leaks_raw_via_preemptive_generation() -> None:
    """The trap: redacting in `on_user_turn_completed` does NOT keep raw PII from
    the LLM, because preemptive generation already fired with the raw transcript."""
    seen = await _user_text_seen_by_llm(TurnHookRedactingAgent())

    # the redacted re-call did happen (the hook ran) ...
    assert "[US_SSN]" in seen and "[EMAIL]" in seen, f"redacted re-call missing: {seen!r}"
    # ... but the raw preemptive request reached the LLM first — the leak:
    assert "123-45-6789" in seen, f"expected raw SSN to leak via preemptive gen: {seen!r}"
    assert "jane@example.com" in seen, f"expected raw email to leak via preemptive gen: {seen!r}"


async def test_stt_node_redaction_keeps_raw_from_llm_even_with_preemptive() -> None:
    """The answer: redacting in `stt_node` keeps raw PII out of the LLM entirely,
    preemptive generation included — the transcript is scrubbed before the fork."""
    seen = await _user_text_seen_by_llm(SttNodeRedactingAgent())

    assert "[US_SSN]" in seen and "[EMAIL]" in seen, f"redaction missing: {seen!r}"
    assert "123-45-6789" not in seen, f"RAW SSN leaked despite stt_node redaction: {seen!r}"
    assert "jane@example.com" not in seen, f"RAW email leaked despite stt_node redaction: {seen!r}"


async def test_on_user_turn_completed_is_clean_when_preemptive_generation_disabled() -> None:
    """The escape hatch: with preemptive generation OFF, `on_user_turn_completed`
    redaction is enough — there is no early raw request for it to miss."""
    seen = await _user_text_seen_by_llm(
        TurnHookRedactingAgent(),
        turn_handling={"preemptive_generation": {"enabled": False}},
    )

    assert "[US_SSN]" in seen and "[EMAIL]" in seen, f"redaction missing: {seen!r}"
    assert "123-45-6789" not in seen, f"RAW SSN leaked with preemptive off: {seen!r}"
    assert "jane@example.com" not in seen, f"RAW email leaked with preemptive off: {seen!r}"


async def _aiter(events: list[SpeechEvent]) -> AsyncGenerator[SpeechEvent, None]:
    for event in events:
        yield event


async def test_redact_transcript_events_scrubs_preflight_interim_and_final() -> None:
    """Unit guard for the redaction transform: every transcript-bearing event type
    is scrubbed — PREFLIGHT included, since it drives preemptive generation on STTs
    that support it (audio_recognition.py:1112) — while non-transcript events pass
    through untouched. The end-to-end test above exercises the final-transcript
    trigger; audio_recognition reads `alternatives[0].text` identically for the
    preflight trigger, so scrubbing it here covers that path too."""

    def _raw() -> list[SpeechData]:
        return [SpeechData(text=RAW, language=LanguageCode(""))]

    source = [
        SpeechEvent(type=SpeechEventType.START_OF_SPEECH),
        SpeechEvent(type=SpeechEventType.INTERIM_TRANSCRIPT, alternatives=_raw()),
        SpeechEvent(type=SpeechEventType.PREFLIGHT_TRANSCRIPT, alternatives=_raw()),
        SpeechEvent(type=SpeechEventType.FINAL_TRANSCRIPT, alternatives=_raw()),
    ]

    out = [event async for event in redact_transcript_events(_aiter(source))]

    # non-transcript event passes through untouched (no alternatives to mangle)
    assert out[0].type == SpeechEventType.START_OF_SPEECH
    assert out[0].alternatives == []

    # interim, PREFLIGHT, and final are all scrubbed
    for event in out[1:]:
        assert event.alternatives[0].text == REDACTED
        assert "123-45-6789" not in event.alternatives[0].text
        assert "jane@example.com" not in event.alternatives[0].text


# --- #6050: redact PII at rest (end-of-call), from data already in session.history ---


def _history_text(session: AgentSession) -> str:
    """Every committed message's text currently sitting in session.history, joined."""
    return "\n".join(
        item.text_content or ""
        for item in session.history.items
        if getattr(item, "type", None) == "message"
    )


async def test_end_of_call_redaction_scrubs_pii_at_rest_in_session_history() -> None:
    """#6050 (redact at rest / end-of-call): a plain agent commits the raw user turn
    to `session.history`; the end-of-call pass — the `add_shutdown_callback` target,
    handed the live history ChatContext (agent_session.py:565 returns `self._chat_ctx`,
    not a copy) — must redact it in place. This proves only the at-rest mechanism;
    detector accuracy carries the same context-free caveats as `redact()`."""
    actions = FakeActions()
    actions.add_user_speech(0.0, 1.0, transcript=RAW)
    actions.add_llm(content="Understood, noted.", input=RAW)
    actions.add_tts(0.5)

    session = create_session(actions)
    # plain agent, NO in-band redaction hook: PII lands raw in the committed history.
    await run_session(session, Agent(instructions="you are a test agent"))

    # precondition: the raw user turn really is committed at rest in session.history
    before = _history_text(session)
    assert "123-45-6789" in before and "jane@example.com" in before, (
        f"expected raw PII committed to session.history, got: {before!r}"
    )

    # the #6050 end-of-call pass over the live history context
    redact_chat_history(session.history)

    after = _history_text(session)
    assert "[US_SSN]" in after and "[EMAIL]" in after, f"redaction missing: {after!r}"
    assert "123-45-6789" not in after, f"RAW SSN left at rest in history: {after!r}"
    assert "jane@example.com" not in after, f"RAW email left at rest in history: {after!r}"
