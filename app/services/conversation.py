"""End-to-end orchestration for the avatar conversation pipeline."""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

from app.config import Settings
# from app.schemas import ConverseRequest, ConverseResponse

from .audio_recorder import AudioRecorder, AudioRecorderError
from .lmstudio_client import LMStudioClient, LMStudioError
from .whisper_asr import WhisperASR, WhisperASRError
from .xtts_service import XTTSService, XTTSServiceError

logger = logging.getLogger(__name__)


class ConversationServiceError(RuntimeError):
    """Raised whenever one of the pipeline stages fails."""


class ConversationService:
    """Glue layer that ties together audio capture, ASR, LLM, and TTS."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.recorder = AudioRecorder(settings.audio)
        self.asr = WhisperASR(settings.whisper)
        self.lmstudio = LMStudioClient(settings.lmstudio)
        self.tts = XTTSService(settings.xtts)

    async def handle_conversation(self) -> str:
        """Async wrapper that runs the blocking pipeline in a thread."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._process_request)

    def _process_request(self) -> str:
        start = time.perf_counter()
        # Use fixed filenames so files are overwritten instead of accumulating
        input_path = self.settings.input_audio_dir / "user.wav"
        output_path = self.settings.output_audio_dir / "reply.wav"

        language = self.settings.whisper.language
        whisper_payload = {}
        
        # 1. Record Audio
        try:
            record_start = time.perf_counter()
            recorded_path = self._record_audio(input_path)
            logger.info("Recording finished in %.2fs", time.perf_counter() - record_start)
        except AudioRecorderError as exc:
            raise ConversationServiceError(f"Audio recording error: {exc}") from exc
        
        # 2. Transcribe
        try:
            transcribe_start = time.perf_counter()
            whisper_payload = self.asr.transcribe(recorded_path, language=language)
            user_text = whisper_payload.get("text", "").strip()
            logger.info("ASR finished in %.2fs (Text: '%s')", time.perf_counter() - transcribe_start, user_text)
        except WhisperASRError as exc:
            raise ConversationServiceError(f"Whisper ASR error: {exc}") from exc

        if not user_text:
            raise ConversationServiceError("Transcript is empty – unable to craft a response.")

        # 3. LLM
        try:
            llm_start = time.perf_counter()
            bot_text = self.lmstudio.generate_response(
                user_text=user_text,
                prompt=None,  # Use default system prompt from settings
            )
            logger.info("LLM finished in %.2fs (Response: '%s')", time.perf_counter() - llm_start, bot_text)
        except LMStudioError as exc:
            raise ConversationServiceError(f"LM Studio error: {exc}") from exc

        # 4. TTS
        try:
            # If we have valid text, synthesize it
            if bot_text:
                tts_start = time.perf_counter()
                synthesized_path = self.tts.synthesize_to_file(
                    bot_text,
                    output_path,
                    language=language,
                )
                # Timing is logged inside synthesize_to_file
        except XTTSServiceError as exc:
            raise ConversationServiceError(f"XTTS synthesis error: {exc}") from exc

        latency_ms = int((time.perf_counter() - start) * 1000)
        logger.info("Conversation pipeline completed in %sms", latency_ms)
        
        # Return only the wav path as a string
        return str(synthesized_path.resolve())
    def _record_audio(self, output_path: Path) -> Path:
        duration = self.settings.audio.duration_seconds
        return self.recorder.record_to_file(output_path, duration_seconds=duration)

