"""Console demo for livekit/agents #6050: scrub PII out of the user transcript
before it reaches the LLM, using the `AgentSession(transcript_transform=...)`
primitive this issue adds.

Compare to `pii_redaction_console_demo.py`, which does the same thing the hard way:
a per-agent `stt_node` override plus an event-rewriting generator, redoing the work
in every agent and missing the realtime door entirely. Here it is one callback set
once on the session. The framework applies it at both internal seams (the STT
pipeline and the realtime `_on_input_audio_transcription_completed` handler) and
clears the latent token copies for you, so captions, recording, logs, the chat
context, and the LLM input all read the redacted text.

Setup — the LiveKit Cloud inference gateway routes STT/LLM/TTS, so the only creds
needed are LiveKit's (no per-provider keys). Put these in a `.env` beside this file:

    LIVEKIT_URL=wss://<your-project>.livekit.cloud
    LIVEKIT_API_KEY=...
    LIVEKIT_API_SECRET=...

Run it:

    python examples/voice_agents/transcript_transform_console_demo.py console

Then speak a sentence with a fake SSN, e.g. "my social security number is
123-45-6789". The console logs each raw -> redacted swap, and the agent reads back
only the redacted form ("[US_SSN]") — it never received the digits. Preemptive
generation is left ON (the default) to show the redaction holds even though the LLM
is called the instant you stop speaking, before `on_user_turn_completed` would run.

Fail-closed is the default: if `redact` raised, the framework would substitute a
placeholder rather than pass the raw text through. Pass
`transcript_transform_fail_open=True` to opt out (availability over safety).
"""

import logging
import re

from dotenv import load_dotenv

from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    TurnHandlingOptions,
    cli,
    inference,
)
from livekit.agents.voice.transcript_transform import TranscriptTransformContext

logger = logging.getLogger("transcript-transform-demo")

load_dotenv()


# --- redactor ---
# Voice PII is harder than text PII. The STT emits numbers as spoken WORDS
# ("one two three"), not "123-45-6789", and endpointing can split a number across
# turns. So we redact runs of >=3 spoken digit-words (per run), plus any
# digit-formatted value in case the STT formats numerals.
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_SSN = re.compile(r"\b\d{3}[-.\s]?\d{2}[-.\s]?\d{4}\b")
_DIGIT_WORD = r"(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)"
_SPOKEN_DIGITS = re.compile(rf"\b(?:{_DIGIT_WORD}[\s,]+){{2,}}{_DIGIT_WORD}\b", re.IGNORECASE)


def redact(text: str, ctx: TranscriptTransformContext) -> str:
    """The #6050 callback: `(text, ctx) -> str`. ``ctx`` carries ``is_final``,
    ``language``, and ``source`` ("stt" | "realtime") to branch on if needed."""
    out = _EMAIL.sub("[EMAIL]", text)
    out = _SPOKEN_DIGITS.sub("[US_SSN]", out)
    out = _SSN.sub("[US_SSN]", out)
    if out != text:
        logger.info("redacted PII before the LLM (%s): %r -> %r", ctx.source, text, out)
    return out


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


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    session: AgentSession = AgentSession(
        # LiveKit Cloud inference gateway: routes to these providers, no per-provider
        # keys needed. Swap models freely — the redaction is provider-independent.
        stt=inference.STT("deepgram/nova-3", language="multi"),
        llm=inference.LLM("openai/gpt-4.1-mini"),
        tts=inference.TTS("cartesia/sonic-3", voice="9626c31c-bec5-4cca-baa8-f8ba9e84c8bc"),
        # one line — no stt_node override, no per-agent boilerplate, both seams covered
        transcript_transform=redact,
        # Left ON deliberately: the LLM is called the instant you stop speaking, before
        # on_user_turn_completed runs — the redaction holds because it sits upstream.
        turn_handling=TurnHandlingOptions(preemptive_generation={"enabled": True}),
    )

    await session.start(agent=RedactingAgent(), room=ctx.room)


if __name__ == "__main__":
    cli.run_app(server)
