"""ElevenLabs TTS API client."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional, Iterator

import requests
import soundfile as sf
import numpy as np

from app.config import ElevenLabsSettings

logger = logging.getLogger(__name__)


class ElevenLabsError(RuntimeError):
    """Raised when ElevenLabs TTS synthesis fails."""


class ElevenLabsTTS:
    """Client for ElevenLabs TTS API."""

    def __init__(self, settings: ElevenLabsSettings):
        self.settings = settings
        self.api_key = settings.api_key
        self.voice_id = settings.voice_id
        self.base_url = "https://api.elevenlabs.io/v1"
        self.session = requests.Session()
        self.session.headers.update({
            "xi-api-key": self.api_key
        })

    def preload(self) -> None:
        """Verify API connection by testing API key validity."""
        try:
            # Test API connection by listing voices (this verifies API key works)
            # Note: This only returns custom/cloned voices, not premade library voices
            # Premade voices can still be used via API if you have the correct voice ID
            response = self.session.get(
                f"{self.base_url}/voices",
                timeout=10.0
            )
            response.raise_for_status()
            voices_data = response.json()
            custom_voice_count = len(voices_data.get("voices", []))
            
            logger.info(
                "ElevenLabs TTS API client ready (API key verified, %d custom voices found, "
                "voice_id: %s - note: premade library voices are accessible but not listed here)",
                custom_voice_count,
                self.voice_id
            )
        except requests.exceptions.HTTPError as exc:
            if exc.response.status_code == 401:
                logger.error("ElevenLabs API authentication failed. Please check your API key.")
            else:
                logger.warning("Could not verify ElevenLabs API connection (HTTP %s): %s", exc.response.status_code, exc)
            logger.info("ElevenLabs TTS API client initialized (verification skipped - will test on first use)")
        except Exception as exc:
            logger.warning("Could not verify ElevenLabs API connection: %s", exc)
            logger.info("ElevenLabs TTS API client initialized (verification skipped - will test on first use)")

    def synthesize_to_file(
        self,
        text: str,
        output_path: Path,
        *,
        language: Optional[str] = None,
    ) -> Path:
        """Generate a wav file from ``text`` using ElevenLabs API."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Synthesizing speech with ElevenLabs → %s", output_path)
        
        start_time = time.perf_counter()

        try:
            url = f"{self.base_url}/text-to-speech/{self.voice_id}"
            
            payload = {
                "text": text,
                "model_id": self.settings.model_id,
                "voice_settings": {
                    "stability": self.settings.stability,
                    "similarity_boost": self.settings.similarity_boost,
                    "style": self.settings.style,
                    "use_speaker_boost": self.settings.use_speaker_boost,
                }
            }
            
            response = self.session.post(
                url,
                json=payload,
                timeout=self.settings.request_timeout,
            )
            response.raise_for_status()
            
            # Save audio to file
            with open(output_path, "wb") as f:
                f.write(response.content)
            
            # Read back to get duration for logging
            audio_data, sample_rate = sf.read(str(output_path))
            total_time = time.perf_counter() - start_time
            audio_duration = len(audio_data) / sample_rate
            
            logger.info(
                "Synthesis finished in %.4fs (Audio: %.2fs, RTF: %.2f)",
                total_time,
                audio_duration,
                total_time / audio_duration if audio_duration > 0 else 0,
            )
                
        except Exception as exc:
            error_msg = f"ElevenLabs synthesis failed: {exc}"
            logger.error(error_msg, exc_info=True)
            raise ElevenLabsError(error_msg) from exc

        return output_path

    def synthesize_stream(
        self,
        text: str,
        language: Optional[str] = None,
    ) -> Iterator[bytes]:
        """
        Yield audio chunks (PCM bytes) from ElevenLabs streaming API.
        """
        logger.info("Streaming synthesis for text: '%s'...", text[:50])
        
        try:
            url = f"{self.base_url}/text-to-speech/{self.voice_id}/stream"
            
            payload = {
                "text": text,
                "model_id": self.settings.model_id,
                "voice_settings": {
                    "stability": self.settings.stability,
                    "similarity_boost": self.settings.similarity_boost,
                    "style": self.settings.style,
                    "use_speaker_boost": self.settings.use_speaker_boost,
                }
            }
            
            response = self.session.post(
                url,
                json=payload,
                stream=True,
                timeout=self.settings.request_timeout,
            )
            response.raise_for_status()
            
            # Stream audio chunks
            for chunk in response.iter_content(chunk_size=4096):
                if chunk:
                    yield chunk
                    
        except Exception as exc:
            logger.error("ElevenLabs streaming synthesis failed: %s", exc, exc_info=True)
            raise ElevenLabsError(f"Stream failed: {exc}") from exc

