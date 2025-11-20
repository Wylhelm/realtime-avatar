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

class WhisperSettings(BaseSettings):
    # Use faster-whisper model names (e.g., "medium", "large-v2")
    model_name: str = Field(default="medium")
    language: str = Field(default="fr")
    initial_prompt: str = Field(default="Conversation en français.")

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
    use_cuda: bool = Field(default=True, description="Use GPU acceleration (CUDA on Linux/Windows, MPS on Mac Silicon)")
    use_gpu: bool = Field(default=True, description="Use GPU acceleration (auto-detects CUDA or MPS)")
    speaker_wav: Path = Field(default=BASE_DIR / "data/refvoice/Prompt_Recording.wav")

class Settings(BaseSettings):
    app_name: str = "Realtime Avatar API"
    
    # Paths
    input_audio_dir: Path = Field(default=BASE_DIR / "data/input")
    output_audio_dir: Path = Field(default=BASE_DIR / "data/output")
    
    # Components
    audio: AudioSettings = Field(default_factory=AudioSettings)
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
