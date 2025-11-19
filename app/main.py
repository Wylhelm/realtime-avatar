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
    """Preload models at server startup to avoid loading delay on first request."""
    logger.info("Preloading models at startup...")
    logger.info("LM Studio endpoint: %s", settings.lmstudio.endpoint)
    try:
        # Preload Whisper model
        conversation_service.asr.preload()
        # Preload XTTS model
        conversation_service.tts.preload()
        logger.info("All models preloaded successfully. Server is ready.")
    except Exception as exc:
        logger.error("Failed to preload models: %s", exc, exc_info=True)
        # Don't raise - allow server to start but first request will be slow
        logger.warning("Server started but models not preloaded. First request will be slower.")


@app.on_event("shutdown")
async def shutdown_event() -> None:
    """Clean up resources on server shutdown."""
    logger.info("Shutting down server...")
    # Close the HTTP session for LM Studio
    conversation_service.lmstudio.session.close()
    logger.info("Server shutdown complete.")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Simple readiness probe for Unreal."""
    return HealthResponse(
        status="ok",
        whisper_model=settings.whisper.model_name,
        lm_model=settings.lmstudio.model,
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
