"""OpenAI Whisper API client for ASR."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

from openai import OpenAI

from app.config import OpenAIWhisperSettings

logger = logging.getLogger(__name__)


class OpenAIWhisperError(RuntimeError):
    """Raised when OpenAI Whisper API fails to transcribe audio."""


class OpenAIWhisperASR:
    """Client for OpenAI Whisper API."""

    def __init__(self, settings: OpenAIWhisperSettings):
        self.settings = settings
        self.client = OpenAI(api_key=settings.api_key)

    def preload(self) -> None:
        """No-op for API-based service (no model to preload)."""
        logger.info("OpenAI Whisper API client ready (no preloading needed)")

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run OpenAI Whisper API on ``audio_path`` and return the result dict."""
        try:
            logger.info("Transcribing audio with OpenAI Whisper API: %s", audio_path)
            
            with open(audio_path, "rb") as audio_file:
                transcript = self.client.audio.transcriptions.create(
                    model="whisper-1",
                    file=audio_file,
                    language=language or self.settings.language,
                    prompt=self.settings.initial_prompt,
                    response_format="verbose_json",
                )
            
            # Format response to match the expected structure
            # OpenAI Whisper API with verbose_json returns text, language, and segments
            result = {
                "text": transcript.text,
                "segments": getattr(transcript, "segments", []) if hasattr(transcript, "segments") else [],
                "language": getattr(transcript, "language", language or self.settings.language),
            }
            
        except Exception as exc:  # noqa: BLE001
            raise OpenAIWhisperError(f"OpenAI Whisper API transcription failed: {exc}") from exc

        logger.debug("OpenAI Whisper transcript: %s", result.get("text", "").strip())
        return result

