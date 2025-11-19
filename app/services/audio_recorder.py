"""Microphone capture utilities."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd
import soundfile as sf

from app.config import AudioSettings

logger = logging.getLogger(__name__)


class AudioRecorderError(RuntimeError):
    """Raised when microphone capture fails."""


class AudioRecorder:
    """Simple blocking audio recorder based on sounddevice."""

    def __init__(self, settings: AudioSettings):
        self.settings = settings

    def record_to_file(
        self,
        output_path: Path,
        *,
        duration_seconds: Optional[float] = None,
    ) -> Path:
        """Capture microphone input and write it to ``output_path``."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        duration = duration_seconds or self.settings.duration_seconds
        frames = int(duration * self.settings.sample_rate)

        logger.info(
            "Recording audio → %s (duration=%ss, sr=%s, channels=%s)",
            output_path,
            duration,
            self.settings.sample_rate,
            self.settings.channels,
        )
        try:
            start = time.perf_counter()
            recording = sd.rec(
                frames,
                samplerate=self.settings.sample_rate,
                channels=self.settings.channels,
                dtype="float32",
                device=self.settings.device,
            )
            sd.wait()
            elapsed = time.perf_counter() - start
            logger.debug("Recording finished in %.2fs", elapsed)
        except Exception as exc:  # noqa: BLE001
            raise AudioRecorderError("Failed to capture microphone audio") from exc

        sf.write(str(output_path), np.squeeze(recording), self.settings.sample_rate)
        return output_path

