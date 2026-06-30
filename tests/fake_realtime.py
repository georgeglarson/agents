"""A minimal hermetic RealtimeModel for unit tests.

The realtime test suite (`--realtime`) runs against live providers (OpenAI, Gemini),
so there is no in-tree fake for the realtime path the way `fake_stt`/`fake_llm` cover
the STT pipeline. This fake fills that gap for the #6050 transcript-redaction work: it
is just complete enough for `AgentSession.start()` to enter realtime mode, register the
`input_audio_transcription_completed` handler, and let a test drive a server-side user
transcription through the real `AgentActivity` wiring.

`feed_user_transcription` deliberately mirrors how a real provider plugin behaves: it
appends the RAW transcript to the session's own chat context BEFORE emitting the event
(see OpenAI `realtime_model.py:1886-1891`). That lets a test pin the documented
limitation — the framework seam redacts the agent/session copy but does NOT scrub the
provider session's mirror.
"""

from __future__ import annotations

import asyncio

from livekit import rtc
from livekit.agents import llm
from livekit.agents.llm.realtime import RealtimeCapabilities
from livekit.agents.types import NOT_GIVEN, NotGivenOr


class FakeRealtimeSession(llm.RealtimeSession):
    def __init__(self, realtime_model: llm.RealtimeModel) -> None:
        super().__init__(realtime_model)
        self._chat_ctx = llm.ChatContext.empty()
        self._tools = llm.ToolContext.empty()
        self._closed = False

    @property
    def chat_ctx(self) -> llm.ChatContext:
        return self._chat_ctx

    @property
    def tools(self) -> llm.ToolContext:
        return self._tools

    async def update_instructions(self, instructions: str) -> None:
        pass

    async def update_chat_ctx(self, chat_ctx: llm.ChatContext) -> None:
        self._chat_ctx = chat_ctx.copy()

    async def update_tools(self, tools: list[llm.FunctionTool | llm.RawFunctionTool]) -> None:
        self._tools = llm.ToolContext(tools)

    def update_options(self, *, tool_choice: NotGivenOr[llm.ToolChoice | None] = NOT_GIVEN) -> None:
        pass

    def push_audio(self, frame: rtc.AudioFrame) -> None:
        pass

    def push_video(self, frame: rtc.VideoFrame) -> None:
        pass

    def generate_reply(
        self,
        *,
        instructions: NotGivenOr[str] = NOT_GIVEN,
        tool_choice: NotGivenOr[llm.ToolChoice] = NOT_GIVEN,
        tools: NotGivenOr[list[llm.FunctionTool | llm.RawFunctionTool]] = NOT_GIVEN,
    ) -> asyncio.Future[llm.GenerationCreatedEvent]:
        # not exercised by the transcription tests; return an unresolved future
        return asyncio.get_event_loop().create_future()

    def commit_audio(self) -> None:
        pass

    def clear_audio(self) -> None:
        pass

    def interrupt(self) -> None:
        pass

    def truncate(
        self,
        *,
        message_id: str,
        modalities: list,
        audio_end_ms: int,
        audio_transcript: NotGivenOr[str] = NOT_GIVEN,
    ) -> None:
        pass

    async def aclose(self) -> None:
        self._closed = True

    # --- test driver ---

    def feed_user_transcription(
        self, *, item_id: str, transcript: str, is_final: bool = True
    ) -> None:
        """Emit a server-side user transcription the way a real provider does: the raw
        text lands in this session's own chat context first (the provider mirror), then
        the event fires. Mirrors OpenAI `realtime_model.py:1886-1891`."""
        msg = llm.ChatMessage(role="user", content=[transcript], id=item_id)
        self._chat_ctx.insert(msg)  # provider mirror keeps the RAW text
        self.emit(
            "input_audio_transcription_completed",
            llm.InputTranscriptionCompleted(
                item_id=item_id, transcript=transcript, is_final=is_final
            ),
        )


class FakeRealtimeModel(llm.RealtimeModel):
    def __init__(self) -> None:
        super().__init__(
            capabilities=RealtimeCapabilities(
                message_truncation=False,
                turn_detection=False,
                user_transcription=True,
                auto_tool_reply_generation=False,
                audio_output=False,
                manual_function_calls=False,
            )
        )
        self._sessions: list[FakeRealtimeSession] = []

    def session(self) -> FakeRealtimeSession:
        sess = FakeRealtimeSession(self)
        self._sessions.append(sess)
        return sess

    async def aclose(self) -> None:
        for sess in self._sessions:
            await sess.aclose()
