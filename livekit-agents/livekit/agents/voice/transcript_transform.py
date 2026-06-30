from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

from ..log import logger
from ..stt import SpeechEvent, SpeechEventType

__all__ = [
    "REDACTION_PLACEHOLDER",
    "TranscriptTransform",
    "TranscriptTransformContext",
    "apply_to_speech_event",
    "resolve_transformed_text",
]

# Substituted for the transcript when a fail-closed transform raises, so a broken
# redactor never leaks the raw text it was meant to scrub.
REDACTION_PLACEHOLDER = "[redacted]"

_TRANSCRIPT_EVENT_TYPES = (
    SpeechEventType.FINAL_TRANSCRIPT,
    SpeechEventType.PREFLIGHT_TRANSCRIPT,
    SpeechEventType.INTERIM_TRANSCRIPT,
)


@dataclass(frozen=True)
class TranscriptTransformContext:
    """Context passed to a ``transcript_transform`` callback alongside the text.

    The same callback runs at two internal seams — the STT pipeline and the
    realtime model's server-side transcription — so it receives a plain string
    plus this context rather than an STT-specific event (the two seams carry
    different event types). Branch on ``source`` when a transform needs to.
    """

    is_final: bool
    language: str | None
    source: Literal["stt", "realtime"]


# A user transcript redaction/transformation hook. Receives the transcript text
# and its context, returns the text to use in its place. May be sync or async
# (async suits an external DLP/redaction service). See #6050.
TranscriptTransform = Callable[[str, TranscriptTransformContext], str | Awaitable[str]]


async def resolve_transformed_text(
    transform: TranscriptTransform,
    text: str,
    ctx: TranscriptTransformContext,
    *,
    fail_open: bool,
) -> str:
    """Run ``transform`` on a single string, honoring the fail policy. Never raises.

    On error: fail-closed (default) returns the placeholder so raw text can't leak;
    fail-open returns the original text (availability over safety — opt-in).
    """
    try:
        result = transform(text, ctx)
        if inspect.isawaitable(result):
            result = await result
    except Exception:
        logger.exception(
            "transcript_transform raised; %s",
            "passing the raw transcript through (fail_open=True)"
            if fail_open
            else f"substituting {REDACTION_PLACEHOLDER!r} (fail-closed)",
        )
        return text if fail_open else REDACTION_PLACEHOLDER

    if not isinstance(result, str):
        # a buggy transform returning a non-str would set the transcript to that value
        # (e.g. None), crashing downstream consumers far from the cause. Treat it as a
        # fault and apply the same fail policy as a raise.
        logger.error(
            "transcript_transform returned %s, expected str; %s",
            type(result).__name__,
            "passing the raw transcript through (fail_open=True)"
            if fail_open
            else f"substituting {REDACTION_PLACEHOLDER!r} (fail-closed)",
        )
        return text if fail_open else REDACTION_PLACEHOLDER

    return result


async def apply_to_speech_event(
    ev: SpeechEvent,
    transform: TranscriptTransform,
    *,
    fail_open: bool,
) -> None:
    """Apply ``transform`` in place to a transcript-bearing ``SpeechEvent``.

    When an alternative's text changes, the latent second copies of the text
    (``words`` — timed tokens; ``source_texts``/``target_texts`` — translation
    segments) are cleared, so a redacted span can't survive in them. A no-op
    transform leaves the alternative (and its word timing) untouched.
    """
    if ev.type not in _TRANSCRIPT_EVENT_TYPES:
        return

    is_final = ev.type == SpeechEventType.FINAL_TRANSCRIPT
    for alt in ev.alternatives:
        ctx = TranscriptTransformContext(
            is_final=is_final, language=alt.language or None, source="stt"
        )
        new_text = await resolve_transformed_text(transform, alt.text, ctx, fail_open=fail_open)
        if new_text != alt.text:
            alt.text = new_text
            alt.words = None
            alt.source_texts = None
            alt.target_texts = None
