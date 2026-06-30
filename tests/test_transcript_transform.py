"""Feature tests for `AgentSession(transcript_transform=...)` — the STT-agnostic
transcript redaction primitive proposed in livekit/agents #6050.

Design pinned by the cypher rounds (vault: livekit-6050-cypher-round2-synthesis):
a single session-level callback `(text, ctx) -> str | Awaitable[str]`, applied at
two internal seams (the STT handler `_on_stt_event` and the realtime
`_on_input_audio_transcription_completed`) so captions, recording, logs, the chat
context, and the LLM input all read the transformed text. Fail-closed by default;
the framework neutralizes the latent token copies (`SpeechData.words` /
`source_texts` / `target_texts`) when the text changes.

These drive the real pipeline through the hermetic FakeSTT/FakeLLM harness — they
test the framework feature, not the userland `stt_node`-override workaround that
`test_pii_redaction_demo.py` already covers.
"""

from __future__ import annotations

import asyncio
import logging
import re

import pytest

from livekit.agents import Agent, AgentSession, llm
from livekit.agents.stt import SpeechData, SpeechEvent, SpeechEventType
from livekit.agents.types import TimedString
from livekit.agents.voice.agent_activity import AgentActivity
from livekit.agents.voice.transcript_transform import (
    REDACTION_PLACEHOLDER,
    apply_to_speech_event,
)

from .fake_session import FakeActions, create_session, run_session

pytestmark = [pytest.mark.unit, pytest.mark.virtual_time, pytest.mark.no_concurrent]


_SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")

RAW = "my social security number is 123-45-6789"
REDACTED = "my social security number is [US_SSN]"


def _redact(text: str, ctx: object) -> str:
    """Minimal digit-SSN redactor. The pinned signature is `(text, ctx)`; ctx
    carries is_final/language/source. This test only needs the text path."""
    return _SSN.sub("[US_SSN]", text)


def _history_text(session: AgentSession) -> str:
    return "\n".join(
        item.text_content or ""
        for item in session.history.items
        if getattr(item, "type", None) == "message"
    )


async def _close_test_session(session: AgentSession) -> None:
    await session.aclose()
    audio_output = session.output.audio
    synchronizer = getattr(audio_output, "_synchronizer", None)
    if synchronizer is not None:
        await synchronizer.aclose()


async def test_transcript_transform_redacts_final_before_chat_ctx() -> None:
    """Behavior 1 (STT final): a session-level `transcript_transform` redacts the
    final user transcript before it is committed to the chat context. The LLM is
    set up to receive the REDACTED text (proving the redaction landed upstream of
    the model), and the committed history must hold the redacted form, never raw."""
    actions = FakeActions()
    actions.add_user_speech(0.0, 1.0, transcript=RAW)
    actions.add_llm(content="Understood.", input=REDACTED)
    actions.add_tts(0.5)

    session = create_session(actions, extra_kwargs={"transcript_transform": _redact})
    await run_session(session, Agent(instructions="you are a test agent"))

    history = _history_text(session)
    assert "[US_SSN]" in history, f"redaction missing from history: {history!r}"
    assert "123-45-6789" not in history, f"RAW SSN reached the chat context: {history!r}"


# --- pure-function behaviors: neutralization / fail-policy / async, on hand-built
#     SpeechEvents (the fake STT never populates `words`, so the latent-token-copy
#     and error paths are tested here, directly against the seam's core). ---


def _final_event(text: str) -> SpeechEvent:
    """A FINAL SpeechEvent carrying the latent second copies of the text:
    `words` (timed tokens) and `source_texts`/`target_texts` (translation segments)."""
    return SpeechEvent(
        type=SpeechEventType.FINAL_TRANSCRIPT,
        alternatives=[
            SpeechData(
                language="en",
                text=text,
                words=[TimedString(tok) for tok in text.split()],
                source_texts=[text],
                target_texts=[text],
            )
        ],
    )


async def test_neutralizes_token_copies_when_text_changes() -> None:
    """Behavior 3: redacting the text must also wipe the latent copies — a text-only
    redaction leaves the SSN sitting in `words`/`source_texts`/`target_texts`."""
    ev = _final_event(RAW)
    await apply_to_speech_event(ev, _redact, fail_open=False)
    alt = ev.alternatives[0]
    assert alt.text == REDACTED
    assert alt.words is None, "words[] retained raw tokens after redaction"
    assert alt.source_texts is None, "source_texts retained raw text after redaction"
    assert alt.target_texts is None, "target_texts retained raw text after redaction"


async def test_no_neutralization_when_text_unchanged() -> None:
    """Behavior 3b: a no-op transform must NOT destroy word timing — only clear the
    copies when the text actually changed."""
    clean = "the weather is fine today"
    ev = _final_event(clean)
    await apply_to_speech_event(ev, _redact, fail_open=False)
    alt = ev.alternatives[0]
    assert alt.text == clean
    assert alt.words is not None, "word timing wiped on a no-op transform"


async def test_fail_closed_default_substitutes_placeholder() -> None:
    """Behavior 6: a transform that raises must NOT leak raw text — fail closed to a
    placeholder, and the latent copies go with it."""

    def boom(text: str, ctx: object) -> str:
        raise RuntimeError("redactor service down")

    ev = _final_event(RAW)
    await apply_to_speech_event(ev, boom, fail_open=False)
    alt = ev.alternatives[0]
    assert alt.text == REDACTION_PLACEHOLDER
    assert "123-45-6789" not in alt.text
    assert alt.words is None


async def test_fail_open_passes_through_raw() -> None:
    """Behavior 7: explicit opt-out — on error, pass the raw text through unchanged
    (the documented availability-over-safety footgun)."""

    def boom(text: str, ctx: object) -> str:
        raise RuntimeError("redactor service down")

    ev = _final_event(RAW)
    await apply_to_speech_event(ev, boom, fail_open=True)
    alt = ev.alternatives[0]
    assert alt.text == RAW
    assert alt.words is not None, "fail-open passthrough must leave the event pristine"


async def test_async_transform_is_awaited() -> None:
    """Behavior 8: an async transform (e.g. an external DLP call) is awaited."""

    async def aredact(text: str, ctx: object) -> str:
        return _SSN.sub("[US_SSN]", text)

    ev = _final_event(RAW)
    await apply_to_speech_event(ev, aredact, fail_open=False)
    assert ev.alternatives[0].text == REDACTED


@pytest.mark.parametrize(
    "ev_type",
    [SpeechEventType.INTERIM_TRANSCRIPT, SpeechEventType.PREFLIGHT_TRANSCRIPT],
)
async def test_interim_and_preflight_are_transformed(ev_type: SpeechEventType) -> None:
    """Behavior 2: non-final transcripts are transformed too. Preemptive generation
    fires off the interim/preflight before the final, so a finals-only seam would
    race raw text into the LLM."""
    ev = SpeechEvent(type=ev_type, alternatives=[SpeechData(language="en", text=RAW)])
    await apply_to_speech_event(ev, _redact, fail_open=False)
    assert ev.alternatives[0].text == REDACTED


async def test_non_str_return_is_treated_as_failure() -> None:
    """Hardening: a buggy transform that returns a non-str (e.g. None) must NOT set
    `alt.text = None` — that would crash downstream consumers far from the cause. Treat
    it as a failure: fail-closed substitutes the placeholder, never the raw text."""

    def returns_none(text: str, ctx: object) -> str:
        return None  # type: ignore[return-value]  # the userland bug we guard against

    ev = _final_event(RAW)
    await apply_to_speech_event(ev, returns_none, fail_open=False)
    alt = ev.alternatives[0]
    assert alt.text == REDACTION_PLACEHOLDER, f"non-str return not guarded: {alt.text!r}"
    assert alt.words is None


async def test_non_str_return_fail_open_passes_raw() -> None:
    """Hardening (fail-open): a non-str return is a transform fault, so fail-open passes
    the original text through unchanged rather than committing the bad value."""

    def returns_int(text: str, ctx: object) -> str:
        return 123  # type: ignore[return-value]

    ev = _final_event(RAW)
    await apply_to_speech_event(ev, returns_int, fail_open=True)
    assert ev.alternatives[0].text == RAW


async def test_non_transcript_event_untouched() -> None:
    """A non-transcript event (usage, end-of-speech) carries no text to redact and
    must pass through without error."""
    ev = SpeechEvent(type=SpeechEventType.RECOGNITION_USAGE, alternatives=[])
    await apply_to_speech_event(ev, _redact, fail_open=False)  # no-op, must not raise


async def test_unset_transform_leaves_transcript_raw() -> None:
    """Behavior 10: the feature is opt-in. With no transform configured, the raw
    transcript reaches the chat context unchanged (regression guard)."""
    actions = FakeActions()
    actions.add_user_speech(0.0, 1.0, transcript=RAW)
    actions.add_llm(content="Understood.", input=RAW)
    actions.add_tts(0.5)

    session = create_session(actions)  # no transcript_transform
    await run_session(session, Agent(instructions="you are a test agent"))

    history = _history_text(session)
    assert "123-45-6789" in history, f"raw transcript altered with no transform set: {history!r}"


# --- realtime seam (behavior 5): the second internal seam, the realtime model's
#     server-side transcription handler `_on_input_audio_transcription_completed`.
#     It runs on a sync `rtc.EventEmitter` listener, so an async transform can't be
#     awaited inline; the seam schedules an ordered redact-then-commit task (the (b)
#     design pinned in livekit-6050-build-plan). These drive the handler directly on
#     a real AgentActivity (the realtime suite is live-provider only — no
#     FakeRealtimeModel — and the handler body is the unit under change). ---


async def _drain_input_transcription(activity: AgentActivity) -> None:
    """Await the seam's scheduled redact-then-commit chain. The no-op (no transform)
    path commits inline and sets no task, so this is a no-op there."""
    task = getattr(activity, "_input_transcription_atask", None)
    if task is not None:
        await task


def _realtime_event(
    text: str, *, item_id: str, is_final: bool = True
) -> llm.InputTranscriptionCompleted:
    return llm.InputTranscriptionCompleted(item_id=item_id, transcript=text, is_final=is_final)


async def test_realtime_async_transform_redacts_before_chat_ctx() -> None:
    """Behavior 5: a configured (async) transform redacts the realtime transcript
    before it reaches the chat context AND before it is emitted to caption/transcript
    consumers. Async is the point of the (b) design — the sync handler must schedule
    and await the transform, never commit the raw text it was handed."""

    async def aredact(text: str, ctx: object) -> str:
        return _SSN.sub("[US_SSN]", text)

    session = create_session(FakeActions(), extra_kwargs={"transcript_transform": aredact})
    agent = Agent(instructions="you are a test agent")
    activity = AgentActivity(agent, session)

    transcribed: list[str] = []
    committed: list[str] = []
    session.on("user_input_transcribed", lambda ev: transcribed.append(ev.transcript))
    session.on("conversation_item_added", lambda ev: committed.append(ev.item.text_content or ""))

    try:
        activity._on_input_audio_transcription_completed(_realtime_event(RAW, item_id="item-1"))
        await _drain_input_transcription(activity)

        assert committed == [REDACTED], f"chat ctx did not get redacted text: {committed!r}"
        assert transcribed == [REDACTED], f"emitted transcript not redacted: {transcribed!r}"
        assert all("123-45-6789" not in t for t in transcribed + committed), "RAW SSN leaked"
    finally:
        await _close_test_session(session)


async def test_realtime_transform_preserves_event_order() -> None:
    """Behavior 5 (ordering): two final transcripts arrive in order; the first one's
    transform is slow, the second's fast. A naive per-event `create_task` would let
    the fast second commit ahead of the slow first and scramble history. The seam
    must serialize commits so the committed order matches arrival order."""

    async def aredact(text: str, ctx: object) -> str:
        # first utterance's redaction is slow; second's is immediate
        if "first" in text:
            await asyncio.sleep(1.0)
        return _SSN.sub("[US_SSN]", text)

    session = create_session(FakeActions(), extra_kwargs={"transcript_transform": aredact})
    agent = Agent(instructions="you are a test agent")
    activity = AgentActivity(agent, session)

    committed: list[str] = []
    session.on("conversation_item_added", lambda ev: committed.append(ev.item.text_content or ""))

    try:
        activity._on_input_audio_transcription_completed(
            _realtime_event("the first ssn is 123-45-6789", item_id="item-1")
        )
        activity._on_input_audio_transcription_completed(
            _realtime_event("the second ssn is 987-65-4321", item_id="item-2")
        )
        await _drain_input_transcription(activity)

        assert committed == [
            "the first ssn is [US_SSN]",
            "the second ssn is [US_SSN]",
        ], f"realtime commits out of arrival order: {committed!r}"
    finally:
        await _close_test_session(session)


async def test_realtime_commit_error_is_logged_not_orphaned(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The realtime commit now runs in a fire-and-forget task. A failure in the commit
    path must be logged (not vanish) and must not leave an unretrieved task exception —
    draining the chain returns cleanly, and a subsequent event still commits."""

    async def aredact(text: str, ctx: object) -> str:
        return _SSN.sub("[US_SSN]", text)

    session = create_session(FakeActions(), extra_kwargs={"transcript_transform": aredact})
    agent = Agent(instructions="you are a test agent")
    activity = AgentActivity(agent, session)

    calls = {"n": 0}
    real_commit = activity._commit_input_transcription

    def flaky_commit(text: str, ev: llm.InputTranscriptionCompleted) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("commit blew up")
        real_commit(text, ev)

    activity._commit_input_transcription = flaky_commit  # type: ignore[method-assign]

    committed: list[str] = []
    session.on("conversation_item_added", lambda ev: committed.append(ev.item.text_content or ""))

    try:
        with caplog.at_level(logging.ERROR, logger="livekit.agents"):
            activity._on_input_audio_transcription_completed(_realtime_event(RAW, item_id="item-1"))
            activity._on_input_audio_transcription_completed(
                _realtime_event("ssn 987-65-4321", item_id="item-2")
            )
            await _drain_input_transcription(activity)  # must not raise

        assert any(r.levelno >= logging.ERROR for r in caplog.records), "commit error not logged"
        assert committed == ["ssn [US_SSN]"], f"chain died after one failure: {committed!r}"
    finally:
        await _close_test_session(session)


# --- realtime integration (through AgentSession.start + a hermetic FakeRealtimeModel):
#     proves the seam works end-to-end via the real wiring, symmetric with the STT
#     behavior-1 test, and pins the documented provider-mirror limitation. ---


def _mirror_text(rt_session: object) -> str:
    return "\n".join(
        item.text_content or ""
        for item in rt_session.chat_ctx.items  # type: ignore[attr-defined]
        if getattr(item, "type", None) == "message"
    )


async def test_realtime_integration_redacts_through_agent_session() -> None:
    """End-to-end: a realtime model wired via AgentSession.start() has its server-side
    user transcription redacted before it lands in the framework's chat context. Drives
    the real handler registration + seam, not a direct method call."""
    from .fake_realtime import FakeRealtimeModel, FakeRealtimeSession

    session = AgentSession(llm=FakeRealtimeModel(), transcript_transform=_redact)
    agent = Agent(instructions="you are a test agent")
    committed: list[str] = []
    session.on("conversation_item_added", lambda ev: committed.append(ev.item.text_content or ""))

    await session.start(agent)
    try:
        activity = agent._activity
        assert activity is not None
        rt = activity._rt_session
        assert isinstance(rt, FakeRealtimeSession)

        rt.feed_user_transcription(item_id="item-1", transcript=RAW)
        await _drain_input_transcription(activity)

        assert REDACTED in _history_text(session), f"redaction missing from history: {committed!r}"
        assert "123-45-6789" not in _history_text(session), "RAW SSN reached the chat context"
    finally:
        await session.aclose()


async def test_realtime_seam_does_not_scrub_provider_mirror() -> None:
    """Documented limitation (cypher round 4): the seam redacts the framework's own chat
    context, but does NOT scrub the realtime provider's session mirror — the provider
    transcribed server-side and already holds the raw text. Pin it so the limitation
    can't silently change without a failing test."""
    from .fake_realtime import FakeRealtimeModel

    session = AgentSession(llm=FakeRealtimeModel(), transcript_transform=_redact)
    agent = Agent(instructions="you are a test agent")

    await session.start(agent)
    try:
        activity = agent._activity
        assert activity is not None
        rt = activity._rt_session
        rt.feed_user_transcription(item_id="item-1", transcript=RAW)
        await _drain_input_transcription(activity)

        # framework copy is redacted...
        assert "123-45-6789" not in _history_text(session), "RAW reached the framework chat ctx"
        # ...but the provider mirror still holds the raw text (the documented limit)
        assert "123-45-6789" in _mirror_text(rt), (
            "provider mirror was scrubbed — the documented limitation changed; "
            "update the comment/docs and this test together"
        )
    finally:
        await session.aclose()


async def test_realtime_unset_transform_commits_inline_and_raw() -> None:
    """Behavior 10 (realtime): with no transform configured, the realtime seam commits
    the raw transcript synchronously and unchanged — the no-op path stays inline (no
    scheduled task, no behavior change for the overwhelming common case)."""
    session = create_session(FakeActions())  # no transcript_transform
    agent = Agent(instructions="you are a test agent")
    activity = AgentActivity(agent, session)

    committed: list[str] = []
    session.on("conversation_item_added", lambda ev: committed.append(ev.item.text_content or ""))

    try:
        activity._on_input_audio_transcription_completed(_realtime_event(RAW, item_id="item-1"))
        # no drain: the unset path must have committed inline, before this line
        assert committed == [RAW], (
            f"raw transcript altered or deferred with no transform: {committed!r}"
        )
        assert getattr(activity, "_input_transcription_atask", None) is None, (
            "no-op path scheduled a task; it must stay inline"
        )
    finally:
        await _close_test_session(session)
