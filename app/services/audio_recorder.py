"""Microphone capture utilities."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd
import soundfile as sf
import webrtcvad

from app.config import AudioSettings

logger = logging.getLogger(__name__)


class AudioRecorderError(RuntimeError):
    """Raised when microphone capture fails."""


class AudioRecorder:
    """Blocking audio recorder with optional VAD-based early stopping."""

    def __init__(self, settings: AudioSettings):
        self.settings = settings
        self._vad = None
        if self.settings.enable_vad:
            self._validate_vad_support()
            self._vad = webrtcvad.Vad(self.settings.vad_aggressiveness)

    def record_to_file(
        self,
        output_path: Path,
        *,
        duration_seconds: Optional[float] = None,
    ) -> Path:
        """Capture microphone input and write it to ``output_path``."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        target_duration = duration_seconds or self.settings.duration_seconds

        logger.info(
            "Recording audio → %s (target=%ss, sr=%s, channels=%s, vad=%s)",
            output_path,
            target_duration,
            self.settings.sample_rate,
            self.settings.channels,
            bool(self._vad),
        )

        if self._vad:
            audio = self._record_with_vad(max_duration=target_duration)
        else:
            audio = self._record_fixed_duration(target_duration)

        sf.write(str(output_path), np.squeeze(audio), self.settings.sample_rate)
        logger.info("Saved recorded audio (%.2fs)", len(audio) / self.settings.sample_rate)
        return output_path

    def _record_fixed_duration(self, duration: float) -> np.ndarray:
        frames = int(duration * self.settings.sample_rate)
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
            logger.debug("Fixed-duration recording finished in %.2fs", elapsed)
        except Exception as exc:  # noqa: BLE001
            raise AudioRecorderError("Failed to capture microphone audio") from exc

        return recording

    def _record_with_vad(self, max_duration: float) -> np.ndarray:
        sample_rate = self.settings.sample_rate
        frame_ms = self.settings.vad_frame_ms if self.settings.vad_frame_ms in (10, 20, 30) else 30
        frame_samples = int(sample_rate * frame_ms / 1000)
        blocksize = frame_samples

        min_samples = int(self.settings.min_duration_seconds * sample_rate)
        max_samples = int(min(max_duration, self.settings.max_duration_seconds) * sample_rate)
        required_silence = int(self.settings.silence_duration_seconds * sample_rate)

        raw_buffer = bytearray()
        total_samples = 0
        silence_samples = 0
        speech_detected = False

        try:
            start = time.perf_counter()
            with sd.RawInputStream(
                samplerate=sample_rate,
                blocksize=blocksize,
                channels=1,
                dtype="int16",
                device=self.settings.device,
            ) as stream:
                while total_samples < max_samples:
                    data, overflowed = stream.read(blocksize)
                    if overflowed:
                        logger.warning("Input overflow detected during recording")
                    if not data:
                        continue

                    raw_buffer.extend(data)
                    total_samples += frame_samples

                    is_speech = self._vad.is_speech(bytes(data), sample_rate)
                    if is_speech:
                        speech_detected = True
                        silence_samples = 0
                    else:
                        if speech_detected:
                            silence_samples += frame_samples

                    if (
                        speech_detected
                        and total_samples >= min_samples
                        and silence_samples >= required_silence
                    ):
                        logger.debug("Silence detected – stopping recording")
                        break

            elapsed = time.perf_counter() - start
            logger.debug("VAD recording finished in %.2fs", elapsed)
        except Exception as exc:  # noqa: BLE001
            raise AudioRecorderError("VAD recording failed") from exc

        if not raw_buffer:
            raise AudioRecorderError("No audio captured from microphone")

        audio = np.frombuffer(bytes(raw_buffer), dtype=np.int16).astype(np.float32) / 32768.0

        if silence_samples and silence_samples < len(audio):
            audio = audio[: len(audio) - silence_samples]

        if len(audio) < min_samples:
            logger.warning("Captured audio shorter than min duration; padding with zeros")
            pad = min_samples - len(audio)
            audio = np.pad(audio, (0, pad))

        return audio.reshape(-1, 1)

    def _validate_vad_support(self) -> None:
        if self.settings.channels != 1:
            raise AudioRecorderError("VAD recording requires mono input (channels=1)")
        if self.settings.sample_rate not in (8000, 16000, 32000, 48000):
            raise AudioRecorderError(
                "VAD recording requires sample_rate in {8000, 16000, 32000, 48000}"
            )

