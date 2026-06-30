"""Live realtime gate for the #6050 transcript_transform primitive.

Runs the redaction end-to-end against a real OpenAI Realtime session: a spoken fake
SSN is transcribed server-side, and the test asserts the framework's chat context
holds the redacted form, never the raw digits. This is the live counterpart to the
hermetic coverage in tests/test_transcript_transform.py.

Asserts the positive (redaction lands) only — deliberately NOT that the provider's
session mirror retains the raw text. That mirror behavior is the documented limitation
and is pinned hermetically; asserting it against a live provider would be brittle if
the provider changes. Observed manually: `_rt_session.chat_ctx` does retain the raw SSN.

Run: `uv run pytest --realtime tests/test_realtime/test_transcript_transform_realtime.py`
(needs OPENAI_API_KEY; costs a short realtime session).
"""

from __future__ import annotations

import asyncio
import os
import re
import wave
from pathlib import Path

import pytest
from dotenv import load_dotenv
from openai.types import realtime

from livekit import rtc
from livekit.agents import Agent, AgentSession
from livekit.plugins import openai

pytestmark = pytest.mark.realtime

TESTS_DIR = Path(__file__).parent
SAMPLE_RATE = 24000

# A live transcript won't carry hyphens; match a run of digits with spaces/hyphens.
_SSN = re.compile(r"\d[\d\s-]{5,}\d")


@pytest.fixture(scope="session", autouse=True)
def load_env() -> None:
    load_dotenv(override=True)


def _redact(text: str, ctx: object) -> str:
    return _SSN.sub("[US_SSN]", text)


def _load_wav(name: str) -> list[rtc.AudioFrame]:
    with wave.open(str(TESTS_DIR / f"{name}.wav"), "rb") as wf:
        sr, ch = wf.getframerate(), wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    chunk = sr // 50  # 20ms
    frames, off = [], 0
    while off + chunk <= len(raw) // (ch * 2):
        frames.append(
            rtc.AudioFrame(
                data=raw[off * 2 * ch : (off + chunk) * 2 * ch],
                sample_rate=sr,
                num_channels=ch,
                samples_per_channel=chunk,
            )
        )
        off += chunk
    return frames


def _silence(duration_s: float = 2.0) -> rtc.AudioFrame:
    n = int(SAMPLE_RATE * duration_s)
    return rtc.AudioFrame(
        data=bytes(n * 2), sample_rate=SAMPLE_RATE, num_channels=1, samples_per_channel=n
    )


def _history_text(session: AgentSession) -> str:
    return " ".join(
        item.text_content or ""
        for item in session.history.items
        if getattr(item, "type", None) == "message"
    )


@pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set")
async def test_transcript_transform_redacts_live_openai_realtime() -> None:
    model = openai.realtime.RealtimeModel(
        modalities=["text"],
        input_audio_transcription=realtime.AudioTranscription(model="gpt-4o-mini-transcribe"),
    )
    session = AgentSession(llm=model, transcript_transform=_redact)
    agent = Agent(instructions="you are a privacy test agent")

    got = asyncio.Event()
    transcripts: list[str] = []

    await session.start(agent)
    try:
        activity = agent._activity
        assert activity is not None
        rt = activity._rt_session
        assert rt is not None

        def _on_tx(ev: object) -> None:
            transcripts.append(ev.transcript)  # type: ignore[attr-defined]
            if "6789" in ev.transcript.replace(" ", "").replace("-", ""):  # type: ignore[attr-defined]
                got.set()

        rt.on("input_audio_transcription_completed", _on_tx)

        await asyncio.sleep(2.0)  # let the websocket connect
        for frame in _load_wav("ssn_redaction"):
            rt.push_audio(frame)
            await asyncio.sleep(0.02)
        rt.push_audio(_silence())

        await asyncio.wait_for(got.wait(), timeout=40)  # failure-mode guard on a live hang

        # the seam commits on a scheduled task; poll history rather than rely on
        # event-listener ordering (our listener may fire before the framework's)
        async def _committed() -> bool:
            for _ in range(120):
                if "[US_SSN]" in _history_text(session):
                    return True
                await asyncio.sleep(0.05)
            return False

        assert await _committed(), (
            f"redaction never committed to history: {_history_text(session)!r}"
        )

        raw = next((t for t in transcripts if "6789" in t.replace(" ", "").replace("-", "")), "")
        assert "6789" in raw.replace(" ", "").replace("-", ""), (
            f"provider did not return the SSN transcript: {transcripts!r}"
        )
        history = _history_text(session)
        assert "6789" not in history.replace(" ", "").replace("-", ""), (
            f"raw SSN reached the framework chat context: {history!r}"
        )
    finally:
        await session.aclose()
