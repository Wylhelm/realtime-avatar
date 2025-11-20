"""XTTSv2 text-to-speech helper."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional, Iterator

from TTS.api import TTS
import numpy as np
import torch

from app.config import XTTSSettings
from app.utils import get_best_device, is_gpu_available

logger = logging.getLogger(__name__)


class XTTSServiceError(RuntimeError):
    """Raised when XTTS synthesis fails."""


class XTTSService:
    """Thin wrapper over the Coqui TTS XTTSv2 model."""

    def __init__(self, settings: XTTSSettings):
        self.settings = settings
        self._model = None
        self._speaker_embedding = None
        self._gpt_cond_latent = None
        self._speaker_wav_path = None

    @property
    def model(self) -> TTS:
        """Lazy-load the XTTS model on first access."""
        if self._model is None:
            # Determine device: prefer GPU if enabled in settings
            use_gpu = getattr(self.settings, 'use_gpu', self.settings.use_cuda)
            if use_gpu:
                device = get_best_device()
            else:
                device = "cpu"
            
            # TTS API uses gpu=True for CUDA, but we need to handle MPS separately
            use_gpu_for_tts = (device == "cuda")
            logger.info("Loading XTTS model '%s' (device=%s)", self.settings.model_name, device)
            self._model = TTS(self.settings.model_name, gpu=use_gpu_for_tts)
            
            # Move model to correct device (MPS or CUDA)
            if device in ("cuda", "mps"):
                try:
                    self._model.to(device)
                    logger.info("XTTS model moved to %s", device)
                except Exception as exc:
                    logger.warning("Could not move model to %s: %s", device, exc)
        return self._model

    def _get_speaker_wav_path(self) -> Optional[str]:
        """Get the speaker WAV file path from settings."""
        speaker_wav = self.settings.speaker_wav
        if speaker_wav and speaker_wav.exists():
            return str(speaker_wav.resolve())
        return None

    def _precompute_speaker_embedding(self) -> None:
        """Precompute and cache the speaker embedding and GPT conditioning latents."""
        speaker_wav_path = self._get_speaker_wav_path()
        if not speaker_wav_path:
            raise XTTSServiceError("No speaker WAV file configured. Please set speaker_wav in settings.")

        try:
            tts_model = self.model
            
            # Try to get embeddings through the synthesizer
            if hasattr(tts_model, 'synthesizer'):
                synthesizer = tts_model.synthesizer
                if hasattr(synthesizer, 'tts_model'):
                    xtts_model = synthesizer.tts_model
                    
                    # Try get_conditioning_latents method
                    if hasattr(xtts_model, 'get_conditioning_latents'):
                        logger.info("Precomputing speaker embedding and GPT conditioning latents from '%s'...", speaker_wav_path)
                        result = xtts_model.get_conditioning_latents(audio_path=speaker_wav_path)
                        if result is None or len(result) != 2:
                            raise XTTSServiceError("get_conditioning_latents returned invalid result")
                        self._gpt_cond_latent, self._speaker_embedding = result
                        self._speaker_wav_path = speaker_wav_path
                        
                        # Ensure embeddings are on GPU if available
                        use_gpu = getattr(self.settings, 'use_gpu', self.settings.use_cuda)
                        if use_gpu:
                            device = get_best_device()
                            if device in ("cuda", "mps"):
                                if isinstance(self._gpt_cond_latent, torch.Tensor):
                                    self._gpt_cond_latent = self._gpt_cond_latent.to(device)
                                if isinstance(self._speaker_embedding, torch.Tensor):
                                    self._speaker_embedding = self._speaker_embedding.to(device)
                                logger.info("Speaker embeddings moved to %s", device)
                        
                        logger.info("Speaker embeddings computed successfully")
                        return
            
            # Try the unified method on the TTS model itself
            if hasattr(tts_model, 'get_conditioning_latents'):
                logger.info("Precomputing speaker embedding using TTS model method from '%s'...", speaker_wav_path)
                result = tts_model.get_conditioning_latents(audio_path=speaker_wav_path)
                if result is None or len(result) != 2:
                    raise XTTSServiceError("get_conditioning_latents returned invalid result")
                self._gpt_cond_latent, self._speaker_embedding = result
                self._speaker_wav_path = speaker_wav_path
                
                # Ensure embeddings are on GPU if available
                use_gpu = getattr(self.settings, 'use_gpu', self.settings.use_cuda)
                if use_gpu:
                    device = get_best_device()
                    if device in ("cuda", "mps"):
                        if isinstance(self._gpt_cond_latent, torch.Tensor):
                            self._gpt_cond_latent = self._gpt_cond_latent.to(device)
                        if isinstance(self._speaker_embedding, torch.Tensor):
                            self._speaker_embedding = self._speaker_embedding.to(device)
                        logger.info("Speaker embeddings moved to %s", device)
                
                logger.info("Speaker embeddings computed successfully")
                return
            
            raise XTTSServiceError("Could not find method to compute speaker embeddings. XTTS model may not support this operation.")
            
        except XTTSServiceError:
            raise
        except Exception as exc:
            raise XTTSServiceError(f"Failed to precompute speaker embedding: {exc}") from exc

    def preload(self) -> None:
        """Preload the XTTS model and precompute speaker embedding."""
        _ = self.model  # Trigger model loading
        logger.info("XTTS model '%s' preloaded successfully", self.settings.model_name)
        
        # Verify GPU usage
        use_gpu = getattr(self.settings, 'use_gpu', self.settings.use_cuda)
        if use_gpu:
            try:
                synthesizer = self.model.synthesizer
                if hasattr(synthesizer, 'tts_model'):
                    device = next(synthesizer.tts_model.parameters()).device
                    logger.info("XTTS model device: %s", device)
            except Exception as exc:
                logger.debug("Could not verify GPU usage: %s", exc)
        
        self._precompute_speaker_embedding()
    
    def synthesize_to_file(
        self,
        text: str,
        output_path: Path,
        *,
        speaker_wav: Optional[Path] = None,
        language: Optional[str] = None,
    ) -> Path:
        """Generate a wav file from ``text`` using XTTSv2 streaming to file for faster feedback."""
        output_path.parent.mkdir(parents=True, exist_ok=True)
        lang = language or self.settings.language
        logger.info("Synthesizing speech → %s (lang=%s)", output_path, lang)
        
        start_time = time.perf_counter()

        # Ensure embeddings are ready
        if self._gpt_cond_latent is None or self._speaker_embedding is None:
            logger.warning("Speaker embeddings not precomputed, computing now...")
            self._precompute_speaker_embedding()
            if self._gpt_cond_latent is None or self._speaker_embedding is None:
                raise XTTSServiceError("Failed to compute speaker embeddings. Cannot synthesize audio.")
        
        try:
            synthesizer = self.model.synthesizer
            xtts_model = synthesizer.tts_model
            
            # Use inference_stream which generates chunks
            # We collect them and write them to file at the end (or incrementally if needed)
            # For file-based API, we must write the whole file before returning.
            # But using inference_stream is often faster than full inference() because it starts processing immediately
            # and might pipeline better on GPU.
            
            # NOTE: OpenAvatarChat suggests streaming is key.
            # Even if we save to file, generating via stream might avoid full-text pre-processing overhead?
            # Actually, for very short responses, full inference is fine.
            # But for longer ones, streaming is better.
            # The main latency in your logs (26s) suggests something is VERY slow or blocking.
            # It could be VRAM contention between Whisper and XTTS if both are large.
            
            logger.info("Starting streaming inference...")
            chunks = xtts_model.inference_stream(
                text,
                lang,
                self._gpt_cond_latent,
                self._speaker_embedding,
                enable_text_splitting=True
            )
            
            full_audio = []
            for i, chunk in enumerate(chunks):
                if i == 0:
                    logger.info("First audio chunk generated in %.4fs", time.perf_counter() - start_time)
                
                if isinstance(chunk, torch.Tensor):
                    # Move to CPU before converting to numpy
                    chunk = chunk.cpu().numpy()
                full_audio.append(chunk)
                
            if not full_audio:
                raise XTTSServiceError("No audio generated")
                
            wav = np.concatenate(full_audio)
            
            import soundfile as sf
            sf.write(str(output_path), wav, 24000)
            
            total_time = time.perf_counter() - start_time
            audio_duration = len(wav) / 24000
            logger.info("Synthesis finished in %.4fs (Audio: %.2fs, RTF: %.2f)", 
                        total_time, audio_duration, total_time / audio_duration if audio_duration > 0 else 0)
                
        except Exception as exc:
            error_msg = f"XTTS synthesis failed: {exc}"
            logger.error(error_msg, exc_info=True)
            raise XTTSServiceError(error_msg) from exc

        return output_path
    def synthesize_stream(
        self,
        text: str,
        language: Optional[str] = None,
    ) -> Iterator[bytes]:
        """
        Yield audio chunks (PCM 24000Hz float32 bytes) from streaming inference.
        """
        # (Code remains same as before for streaming support)
        lang = language or self.settings.language
        
        if self._gpt_cond_latent is None or self._speaker_embedding is None:
            self._precompute_speaker_embedding()
            if self._gpt_cond_latent is None:
                 raise XTTSServiceError("Cannot stream: speaker embeddings not available.")
        
        logger.info("Streaming synthesis for text: '%s'...", text[:50])
        
        try:
            synthesizer = self.model.synthesizer
            xtts_model = synthesizer.tts_model
            
            chunks = xtts_model.inference_stream(
                text,
                lang,
                self._gpt_cond_latent,
                self._speaker_embedding,
                enable_text_splitting=True
            )
            
            for i, chunk in enumerate(chunks):
                if isinstance(chunk, torch.Tensor):
                    # Move to CPU before converting to numpy
                    chunk = chunk.cpu().numpy()
                
                chunk = np.ascontiguousarray(chunk)
                yield chunk.tobytes()
                
        except Exception as exc:
            logger.error("Streaming synthesis failed: %s", exc, exc_info=True)
            raise XTTSServiceError(f"Stream failed: {exc}") from exc

