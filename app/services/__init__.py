"""Service layer components for the realtime avatar pipeline."""

from .audio_recorder import AudioRecorder
from .conversation import ConversationService, ConversationServiceError
from .openai_whisper import OpenAIWhisperASR, OpenAIWhisperError
from .openai_llm import OpenAIClient, OpenAIError
from .elevenlabs_tts import ElevenLabsTTS, ElevenLabsError

# Legacy services (kept for backward compatibility)
from .lmstudio_client import LMStudioClient
from .whisper_asr import WhisperASR
from .xtts_service import XTTSService

__all__ = [
    "AudioRecorder",
    "ConversationService",
    "ConversationServiceError",
    "OpenAIWhisperASR",
    "OpenAIWhisperError",
    "OpenAIClient",
    "OpenAIError",
    "ElevenLabsTTS",
    "ElevenLabsError",
    # Legacy
    "LMStudioClient",
    "WhisperASR",
    "XTTSService",
]

