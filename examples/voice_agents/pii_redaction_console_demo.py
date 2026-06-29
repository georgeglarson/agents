"""Console demo for livekit/agents #6204: scrub PII out of the user transcript
before it reaches the LLM, using only hooks that ship today.

This is `basic_agent.py` trimmed to the essentials, plus a `stt_node` override
that redacts the transcript UPSTREAM of preemptive generation. Preemptive
generation is left ON (the default — and explicit here) precisely to show the
redaction holds even though the LLM is called the instant you stop speaking,
before `on_user_turn_completed` would ever run.

Setup — the LiveKit Cloud inference gateway routes STT/LLM/TTS, so the only creds
needed are LiveKit's (no per-provider keys). Put these in a `.env` beside this file:

    LIVEKIT_URL=wss://<your-project>.livekit.cloud
    LIVEKIT_API_KEY=...
    LIVEKIT_API_SECRET=...

Run it:

    python examples/voice_agents/pii_redaction_console_demo.py console

Then speak a sentence with a fake SSN, e.g. "my social security number is
123-45-6789". The console logs each raw -> redacted swap, and the agent reads
back only the redacted form ("[US_SSN]") — it never received the digits.

redact_transcript_events() and the stt_node override below match
tests/test_pii_redaction_demo.py (which proves the hook hermetically), plus one
log line so the swap is visible. The redact() here is voice-aware: real STT emits
numbers as spoken words and endpointing splits them across turns, which a digit-
only regex misses (see the redactor note below).
"""

import logging
import re
from collections.abc import AsyncGenerator, AsyncIterable

from dotenv import load_dotenv

from livekit import rtc
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    ModelSettings,
    TurnHandlingOptions,
    cli,
    inference,
)
from livekit.agents.stt import SpeechEvent, SpeechEventType

logger = logging.getLogger("pii-redaction-demo")

load_dotenv()


# --- redactor ---
# Voice PII is harder than text PII. The STT emits numbers as spoken WORDS
# ("one two three"), not "123-45-6789", and endpointing can split a number across
# turns. So we redact runs of >=3 spoken digit-words (per run, not assuming the
# whole number lands in one string), plus any digit-formatted value in case the
# STT does format numerals. (The hermetic test uses a digit-only redactor to prove
# the hook placement; this one handles what real STT actually produces.)
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_SSN = re.compile(r"\b\d{3}[-.\s]?\d{2}[-.\s]?\d{4}\b")
_DIGIT_WORD = r"(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)"
_SPOKEN_DIGITS = re.compile(rf"\b(?:{_DIGIT_WORD}[\s,]+){{2,}}{_DIGIT_WORD}\b", re.IGNORECASE)

# transcript-bearing events whose text feeds the LLM (and any preemptive call).
# PREFLIGHT is included: on STTs that support it, that is the event that triggers
# preemptive generation.
_TRANSCRIPT_EVENTS = (
    SpeechEventType.INTERIM_TRANSCRIPT,
    SpeechEventType.PREFLIGHT_TRANSCRIPT,
    SpeechEventType.FINAL_TRANSCRIPT,
)


def redact(text: str) -> str:
    text = _EMAIL.sub("[EMAIL]", text)
    text = _SPOKEN_DIGITS.sub("[US_SSN]", text)
    text = _SSN.sub("[US_SSN]", text)
    return text


async def redact_transcript_events(
    source: AsyncIterable[SpeechEvent],
) -> AsyncGenerator[SpeechEvent, None]:
    async for event in source:
        if event.type in _TRANSCRIPT_EVENTS:
            for alt in event.alternatives:
                original = alt.text
                alt.text = redact(original)
                if alt.text != original:
                    logger.info("redacted PII before the LLM: %r -> %r", original, alt.text)
        yield event


class RedactingAgent(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "You are a privacy demo. When the user says something, briefly repeat "
                "back what you understood, then stop. You only ever receive already "
                "redacted text, with PII replaced by tags like [US_SSN] or [EMAIL]; "
                "read those tags aloud as written. Keep replies to one sentence. Do not "
                "use markdown, asterisks, or special characters."
            )
        )

    async def on_enter(self) -> None:
        self.session.generate_reply(
            instructions=(
                "Greet the user in one sentence and invite them to say a sentence that "
                "contains a fake US social security number like 123-45-6789."
            )
        )

    async def stt_node(
        self, audio: AsyncIterable[rtc.AudioFrame], model_settings: ModelSettings
    ) -> AsyncGenerator[SpeechEvent, None]:
        # redact upstream of preemptive generation — the whole point of the demo
        async for event in redact_transcript_events(
            Agent.default.stt_node(self, audio, model_settings)
        ):
            yield event


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    session: AgentSession = AgentSession(
        # LiveKit Cloud inference gateway: routes to these providers, no per-provider
        # keys needed. Swap models freely — the redaction is provider-independent.
        stt=inference.STT("deepgram/nova-3", language="multi"),
        llm=inference.LLM("openai/gpt-4.1-mini"),
        tts=inference.TTS("cartesia/sonic-3", voice="9626c31c-bec5-4cca-baa8-f8ba9e84c8bc"),
        # Left ON deliberately: the LLM is called the instant you stop speaking,
        # before on_user_turn_completed runs — which is exactly why redaction belongs
        # in stt_node (upstream of this fork), not in the turn-completed hook.
        turn_handling=TurnHandlingOptions(preemptive_generation={"enabled": True}),
    )

    await session.start(agent=RedactingAgent(), room=ctx.room)


if __name__ == "__main__":
    cli.run_app(server)
