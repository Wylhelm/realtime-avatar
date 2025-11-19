"""Pydantic models shared across routes."""

from __future__ import annotations

from typing import Any, Dict, Optional

from pydantic import BaseModel, Field


class ConverseRequest(BaseModel):
    """Payload received from Unreal or other clients."""

    prompt: Optional[str] = Field(
        default=None,
        description="Optional high-level instruction or context prepended to the user transcript.",
    )
    recording_seconds: Optional[float] = Field(
        default=None,
        description="Override for microphone capture duration.",
    )
    language: Optional[str] = Field(
        default=None,
        description="Language hint passed to Whisper and XTTS.",
    )
    user_text_override: Optional[str] = Field(
        default=None,
        description="Bypass ASR entirely and use this text as the user utterance.",
    )
    skip_recording: bool = Field(
        default=False,
        description="Skip microphone capture (useful if Unreal recorded the audio elsewhere).",
    )
    metadata: Dict[str, Any] = Field(default_factory=dict)


class ConverseResponse(BaseModel):
    """Response returned to Unreal."""

    status: str = Field(default="ok")
    wav_path: str = Field(description="Absolute path to the synthesized wav file ready to play.")
    text_response: str = Field(description="LLM answer used for TTS.")
    user_text: str = Field(description="Transcript detected by Whisper (or override).")
    latency_ms: int = Field(description="Total roundtrip latency for the request.")
    metadata: Dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    """Simple model for /health route."""

    status: str = "ok"
    whisper_model: str
    lm_model: str

