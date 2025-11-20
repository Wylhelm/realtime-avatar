# Configuration
import os
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings
from pathlib import Path

# Base directory
BASE_DIR = Path(__file__).resolve().parent.parent

class AudioSettings(BaseSettings):
    duration_seconds: float = Field(default=6.0, ge=1.0, le=30.0)
    sample_rate: int = Field(default=16000)
    channels: int = Field(default=1)
    device: Optional[int] = Field(default=None, description="Audio device index (None = default device)")
    enable_vad: bool = Field(default=True, description="Early stop recording when VAD detects silence")
    min_duration_seconds: float = Field(default=0.5, ge=0.1, le=5.0)
    max_duration_seconds: float = Field(default=10.0, ge=1.0, le=60.0)
    silence_duration_seconds: float = Field(default=0.8, ge=0.2, le=5.0)
    vad_aggressiveness: int = Field(default=2, ge=0, le=3)
    vad_frame_ms: int = Field(default=30, description="VAD frame size (10/20/30 ms)")

class WhisperSettings(BaseSettings):
    # Use faster-whisper model names (e.g., "medium", "large-v2")
    model_name: str = Field(default="medium")
    language: str = Field(default="fr")
    initial_prompt: str = Field(default="Conversation en français.")
    device_preference: str = Field(default="auto", description="cuda/cpu/auto")
    compute_type: str = Field(default="auto", description="float16/int8/auto")

class LMStudioSettings(BaseSettings):
    endpoint: str = Field(default="http://10.0.0.173:1234/v1/chat/completions")
    model: str = Field(default="mistralai/Mistral-7B-Instruct-v0.3")
    system_prompt: str = Field(
        default=(
            "Tu es une assistante virtuelle intelligente et amicale nommée Inès. "
            "Réponds de manière concise et naturelle, comme dans une conversation orale. "
            "Évite les listes à puces et le markdown complexe. "
            "Tes réponses doivent être courtes (1-2 phrases maximum)."
        )
    )
    temperature: float = Field(default=0.7)
    max_tokens: int = Field(default=150) # Reduced max tokens to encourage speed
    top_p: float = Field(default=0.9)
    request_timeout: float = Field(default=45.0)

class XTTSSettings(BaseSettings):
    model_name: str = Field(default="tts_models/multilingual/multi-dataset/xtts_v2")
    language: str = Field(default="fr")
    use_cuda: bool = Field(default=True)
    speaker_wav: Path = Field(default=BASE_DIR / "data/refvoice/Prompt_Recording.wav")

# Cloud API Settings
class OpenAIWhisperSettings(BaseSettings):
    api_key: str = Field(..., description="OpenAI API key for Whisper")
    language: str = Field(default="fr")
    initial_prompt: str = Field(default="Conversation en français.")

class ElevenLabsSettings(BaseSettings):
    api_key: str = Field(..., description="ElevenLabs API key")
    voice_id: str = Field(..., description="ElevenLabs voice ID")
    model_id: str = Field(default="eleven_turbo_v2_5", description="ElevenLabs model ID")
    stability: float = Field(default=0.5, ge=0.0, le=1.0)
    similarity_boost: float = Field(default=0.75, ge=0.0, le=1.0)
    style: float = Field(default=0.0, ge=0.0, le=1.0)
    use_speaker_boost: bool = Field(default=True)
    request_timeout: float = Field(default=60.0)

class OpenAISettings(BaseSettings):
    api_key: str = Field(..., description="OpenAI API key for LLM")
    model: str = Field(default="gpt-4o-mini", description="OpenAI model (fastest: gpt-4o-mini or gpt-3.5-turbo)")
    system_prompt: str = Field(
        default=(
            "Tu es une assistante virtuelle intelligente et amicale nommée Inès. "
            "Réponds de manière concise et naturelle, comme dans une conversation orale. "
            "Évite les listes à puces et le markdown complexe. "
            "Tes réponses doivent être courtes (1-2 phrases maximum)."
        )
    )
    temperature: float = Field(default=0.7)
    max_tokens: int = Field(default=150)
    top_p: float = Field(default=0.9)

class Settings(BaseSettings):
    app_name: str = "Realtime Avatar API"
    silence_response_text: str = Field(
        default="Je n'ai rien entendu. Peux-tu répéter ta question ?"
    )
    
    # Paths
    input_audio_dir: Path = Field(default=BASE_DIR / "data/input")
    output_audio_dir: Path = Field(default=BASE_DIR / "data/output")
    
    # Components - Cloud APIs
    audio: AudioSettings = Field(default_factory=AudioSettings)
    openai_whisper: OpenAIWhisperSettings = Field(default_factory=OpenAIWhisperSettings)
    elevenlabs: ElevenLabsSettings = Field(default_factory=ElevenLabsSettings)
    openai: OpenAISettings = Field(default_factory=OpenAISettings)
    
    # Legacy local components (kept for backward compatibility, not used in cloud mode)
    whisper: WhisperSettings = Field(default_factory=WhisperSettings)
    lmstudio: LMStudioSettings = Field(default_factory=LMStudioSettings)
    xtts: XTTSSettings = Field(default_factory=XTTSSettings)

    class Config:
        env_prefix = "AVATAR_"
        env_nested_delimiter = "__"
        env_file = ".env"

settings = Settings()

# Ensure directories exist
settings.input_audio_dir.mkdir(parents=True, exist_ok=True)
settings.output_audio_dir.mkdir(parents=True, exist_ok=True)
