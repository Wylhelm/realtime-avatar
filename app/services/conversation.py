"""End-to-end orchestration for the avatar conversation pipeline."""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from app.config import Settings
# from app.schemas import ConverseRequest, ConverseResponse

from .audio_recorder import AudioRecorder, AudioRecorderError
from .openai_whisper import OpenAIWhisperASR, OpenAIWhisperError
from .openai_llm import OpenAIClient, OpenAIError
from .elevenlabs_tts import ElevenLabsTTS, ElevenLabsError

logger = logging.getLogger(__name__)


class ConversationServiceError(RuntimeError):
    """Raised whenever one of the pipeline stages fails."""


class SentenceChunker:
    """Aggregate streaming text into sentence-sized chunks."""

    TERMINATORS = ".!?？！。"

    def __init__(self) -> None:
        self._buffer = ""

    def push(self, chunk: str) -> list[str]:
        self._buffer += chunk
        sentences: list[str] = []
        while True:
            idx = self._next_terminator(self._buffer)
            if idx == -1:
                break
            sentence = self._buffer[: idx + 1].strip()
            if sentence:
                sentences.append(sentence)
            self._buffer = self._buffer[idx + 1 :].lstrip()
        return sentences

    def flush(self) -> str:
        remaining = self._buffer.strip()
        self._buffer = ""
        return remaining

    def _next_terminator(self, text: str) -> int:
        positions = [text.find(sep) for sep in self.TERMINATORS if sep in text]
        valid_positions = [pos for pos in positions if pos >= 0]
        return min(valid_positions) if valid_positions else -1


class StreamingWavWriter:
    """Incrementally writes audio chunks into a WAV file."""

    def __init__(self, path: Path, sample_rate: int = 24000):
        self.path = path
        self.sample_rate = sample_rate
        self._chunks = []
        self._file = None

    def write_chunk(self, chunk: bytes) -> None:
        """Write audio chunk (can be raw bytes from API)."""
        if not chunk:
            return
        self._chunks.append(chunk)

    def close(self) -> None:
        """Write all collected chunks to file."""
        if self._chunks:
            # Concatenate all chunks and write to file
            audio_data = b"".join(self._chunks)
            # ElevenLabs returns audio in a format that soundfile can read
            try:
                import io
                audio_io = io.BytesIO(audio_data)
                data, sr = sf.read(audio_io)
                # Write with original sample rate (ElevenLabs uses 22050 or 44100)
                sf.write(str(self.path), data, sr)
            except Exception as exc:
                logger.warning("Could not parse audio chunks, writing raw: %s", exc)
                # Fallback: write raw bytes
                with open(self.path, "wb") as f:
                    f.write(audio_data)
        self._chunks = []


class ConversationService:
    """Glue layer that ties together audio capture, ASR, LLM, and TTS."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.recorder = AudioRecorder(settings.audio)
        self.asr = OpenAIWhisperASR(settings.openai_whisper)
        self.llm = OpenAIClient(settings.openai)
        self.tts = ElevenLabsTTS(settings.elevenlabs)

    async def handle_conversation(self) -> str:
        """Async wrapper that runs the blocking pipeline in a thread."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._process_request)

    def _process_request(self) -> str:
        start = time.perf_counter()
        timings = {"record": 0.0, "asr": 0.0, "llm": 0.0, "tts": 0.0}

        input_path = self.settings.input_audio_dir / "user.wav"
        output_path = self.settings.output_audio_dir / "reply.wav"
        language = self.settings.openai_whisper.language

        # 1. Record Audio
        try:
            record_start = time.perf_counter()
            recorded_path = self._record_audio(input_path)
            timings["record"] = time.perf_counter() - record_start
            logger.info("Recording finished in %.2fs", timings["record"])
        except AudioRecorderError as exc:
            raise ConversationServiceError(f"Audio recording error: {exc}") from exc

        # 2. Transcribe
        try:
            transcribe_start = time.perf_counter()
            whisper_payload = self.asr.transcribe(recorded_path, language=language)
            user_text = whisper_payload.get("text", "").strip()
            timings["asr"] = time.perf_counter() - transcribe_start
            logger.info("ASR finished in %.2fs (Text: '%s')", timings["asr"], user_text)
        except OpenAIWhisperError as exc:
            raise ConversationServiceError(f"OpenAI Whisper ASR error: {exc}") from exc

        if not user_text:
            logger.warning("Transcript is empty – sending fallback response")
            self._respond_with_message(
                self.settings.silence_response_text,
                language,
                output_path,
                timings,
            )
            latency_ms = int((time.perf_counter() - start) * 1000)
            pretty_timings = {k: round(v * 1000, 1) for k, v in timings.items()}
            logger.info(
                "Conversation pipeline completed in %sms (fallback, timings=%s)",
                latency_ms,
                pretty_timings,
            )
            return str(output_path.resolve())

        # 3 + 4. Stream LLM output directly to TTS/file
        try:
            llm_start = time.perf_counter()
            bot_text = self._stream_llm_to_tts(user_text, language, output_path, timings)
            timings["llm"] = time.perf_counter() - llm_start
            logger.info("LLM streaming finished in %.2fs", timings["llm"])
        except OpenAIError as exc:
            raise ConversationServiceError(f"OpenAI LLM error: {exc}") from exc
        except ElevenLabsError as exc:
            raise ConversationServiceError(f"ElevenLabs TTS error: {exc}") from exc

        latency_ms = int((time.perf_counter() - start) * 1000)
        pretty_timings = {k: round(v * 1000, 1) for k, v in timings.items()}
        logger.info("Conversation pipeline completed in %sms (timings=%s)", latency_ms, pretty_timings)

        return str(output_path.resolve())

    def _record_audio(self, output_path: Path) -> Path:
        return self.recorder.record_to_file(output_path)

    def _stream_llm_to_tts(
        self,
        user_text: str,
        language: str,
        output_path: Path,
        timings: dict[str, float],
    ) -> str:
        chunker = SentenceChunker()
        writer = StreamingWavWriter(output_path)
        collected_chunks: list[str] = []

        try:
            for chunk in self.llm.generate_response_stream(user_text=user_text):
                if not chunk:
                    continue
                collected_chunks.append(chunk)
                for sentence in chunker.push(chunk):
                    self._speak_sentence(sentence, language, writer, timings)

            remaining = chunker.flush()
            if remaining:
                self._speak_sentence(remaining, language, writer, timings)
        finally:
            writer.close()

        return "".join(collected_chunks).strip()

    def _speak_sentence(
        self,
        sentence: str,
        language: str,
        writer: StreamingWavWriter,
        timings: dict[str, float],
    ) -> None:
        if not sentence.strip():
            return

        logger.info("Synthesizing chunk (len=%s chars)", len(sentence))
        tts_start = time.perf_counter()
        for chunk in self.tts.synthesize_stream(sentence, language=language):
            writer.write_chunk(chunk)
        timings["tts"] += time.perf_counter() - tts_start

    def _respond_with_message(
        self,
        text: str,
        language: str,
        output_path: Path,
        timings: dict[str, float],
    ) -> None:
        writer = StreamingWavWriter(output_path)
        try:
            self._speak_sentence(text, language, writer, timings)
        finally:
            writer.close()

