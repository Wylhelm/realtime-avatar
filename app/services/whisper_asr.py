"""Wrapper around Faster Whisper for ASR."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

from faster_whisper import WhisperModel
import torch

from app.config import WhisperSettings

logger = logging.getLogger(__name__)


class WhisperASRError(RuntimeError):
    """Raised when Whisper fails to transcribe audio."""


class WhisperASR:
    """Small helper that lazily loads a Faster Whisper model and performs transcription."""

    def __init__(self, settings: WhisperSettings):
        self.settings = settings
        self._model = None
        self._device = None
        self._compute_type = None

    @property
    def model(self) -> WhisperModel:
        """Lazy-load the Whisper model on first access."""
        if self._model is None:
            model_size = self.settings.model_name
            device, compute_type = self._select_runtime()
            self._device = device
            self._compute_type = compute_type

            logger.info(
                "Loading Faster Whisper model '%s' (device=%s, compute_type=%s)…",
                model_size,
                device,
                compute_type,
            )

            try:
                self._model = WhisperModel(
                    model_size, 
                    device=device, 
                    compute_type=compute_type
                )
            except Exception as exc:
                logger.warning("Failed to load model with %s/%s: %s. Fallback to int8/cpu.", 
                               device, compute_type, exc)
                self._model = WhisperModel(
                    model_size, 
                    device="cpu", 
                    compute_type="int8"
                )
                
        return self._model

    def _select_runtime(self) -> tuple[str, str]:
        device_pref = (self.settings.device_preference or "auto").lower()
        compute_pref = (self.settings.compute_type or "auto").lower()

        if device_pref == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = device_pref

        if compute_pref == "auto":
            compute_type = "float16" if device == "cuda" else "int8"
        else:
            compute_type = compute_pref

        return device, compute_type

    def preload(self) -> None:
        """Preload the Whisper model to avoid loading delay on first request."""
        _ = self.model  # Trigger model loading
        logger.info("Whisper model '%s' preloaded successfully", self.settings.model_name)

    def transcribe(
        self,
        audio_path: Path,
        *,
        language: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run Whisper on ``audio_path`` and return the raw result dict."""
        try:
            segments, info = self.model.transcribe(
                str(audio_path),
                language=language or self.settings.language,
                initial_prompt=self.settings.initial_prompt,
                beam_size=5
            )
            
            # faster-whisper returns a generator, we need to consume it
            # Also, we need to format it like the original openai-whisper output to keep compatibility
            text_segments = []
            full_text = ""
            
            for segment in segments:
                text_segments.append({
                    "id": segment.id,
                    "seek": segment.seek,
                    "start": segment.start,
                    "end": segment.end,
                    "text": segment.text,
                    "tokens": segment.tokens,
                    "temperature": segment.temperature,
                    "avg_logprob": segment.avg_logprob,
                    "compression_ratio": segment.compression_ratio,
                    "no_speech_prob": segment.no_speech_prob,
                })
                full_text += segment.text
            
            result = {
                "text": full_text,
                "segments": text_segments,
                "language": info.language,
            }
            
        except Exception as exc:  # noqa: BLE001
            raise WhisperASRError("Whisper transcription failed") from exc

        logger.debug("Whisper transcript: %s", result.get("text", "").strip())
        return result
