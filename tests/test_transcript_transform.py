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

import re

import pytest

from livekit.agents import Agent, AgentSession
from livekit.agents.stt import SpeechData, SpeechEvent, SpeechEventType
from livekit.agents.types import TimedString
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
