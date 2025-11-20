"""FastAPI application exposing the realtime avatar endpoints."""

from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException, Response

from app.config import settings
# from app.schemas import ConverseRequest, ConverseResponse, HealthResponse
from app.schemas import HealthResponse
from app.services import ConversationService, ConversationServiceError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)

logger = logging.getLogger(__name__)

app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    description="Pipeline microphone → Whisper → LM Studio → XTTSv2.",
)

conversation_service = ConversationService(settings)


@app.on_event("startup")
async def startup_event() -> None:
    """Verify cloud API connections at server startup."""
    logger.info("Verifying cloud API connections at startup...")
    logger.info("OpenAI model: %s", settings.openai.model)
    logger.info("ElevenLabs voice: %s", settings.elevenlabs.voice_id)
    try:
        # Verify API connections (no model preloading needed for cloud APIs)
        conversation_service.asr.preload()
        conversation_service.tts.preload()
        logger.info("All cloud API connections verified. Server is ready.")
    except Exception as exc:
        logger.error("Failed to verify API connections: %s", exc, exc_info=True)
        # Don't raise - allow server to start but first request may fail
        logger.warning("Server started but API connections not verified. First request may fail.")


@app.on_event("shutdown")
async def shutdown_event() -> None:
    """Clean up resources on server shutdown."""
    logger.info("Shutting down server...")
    # Close the HTTP session for ElevenLabs
    conversation_service.tts.session.close()
    logger.info("Server shutdown complete.")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Simple readiness probe for Unreal."""
    return HealthResponse(
        status="ok",
        whisper_model="openai-whisper-1",
        lm_model=settings.openai.model,
    )


@app.post("/converse")
async def converse() -> Response:
    """Record audio, transcribe it, query the LLM, and synthesize the result."""
    try:
        wav_path = await conversation_service.handle_conversation()
        return Response(content=wav_path, media_type="text/plain")
    except ConversationServiceError as exc:
        logger.exception("Conversation service error")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error in conversation endpoint")
        raise HTTPException(status_code=500, detail=f"Internal server error: {exc}") from exc


@app.get("/")
def root() -> dict:
    """Simple helper endpoint."""
    return {"status": "ok", "app": settings.app_name}
