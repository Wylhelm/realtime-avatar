"""OpenAI LLM API client."""

from __future__ import annotations

import logging
import json
from typing import List, Optional, Iterator

from openai import OpenAI

from app.config import OpenAISettings

logger = logging.getLogger(__name__)


class OpenAIError(RuntimeError):
    """Raised when OpenAI API cannot fulfill a request."""


class OpenAIClient:
    """Client for OpenAI Chat Completions API."""

    def __init__(self, settings: OpenAISettings):
        self.settings = settings
        self.client = OpenAI(api_key=settings.api_key)

    def _prepare_messages(
        self, 
        user_text: str, 
        prompt: Optional[str] = None, 
        conversation_history: Optional[List[dict]] = None
    ) -> List[dict]:
        system_prompt = prompt or self.settings.system_prompt
        messages: List[dict] = []
        
        # Add system message if provided
        if system_prompt and (not conversation_history or 
                             not any(msg.get("role") == "system" for msg in conversation_history)):
            messages.append({"role": "system", "content": system_prompt})
        
        # Add conversation history
        if conversation_history:
            messages.extend(conversation_history)
        
        # Add user message
        messages.append({"role": "user", "content": user_text})
        
        return messages

    def generate_response(
        self,
        *,
        user_text: str,
        prompt: Optional[str] = None,
        conversation_history: Optional[List[dict]] = None,
    ) -> str:
        """Send the transcript to OpenAI and return the assistant message string."""
        messages = self._prepare_messages(user_text, prompt, conversation_history)

        logger.info("Querying OpenAI model '%s'…", self.settings.model)
        try:
            response = self.client.chat.completions.create(
                model=self.settings.model,
                messages=messages,
                temperature=self.settings.temperature,
                max_tokens=self.settings.max_tokens,
                top_p=self.settings.top_p,
            )
            
            content = response.choices[0].message.content
            if not content:
                raise OpenAIError("OpenAI returned empty response")
                
        except Exception as exc:
            raise OpenAIError(f"OpenAI request failed: {exc}") from exc

        logger.debug("OpenAI response: %s", content)
        return content.strip()

    def generate_response_stream(
        self,
        *,
        user_text: str,
        prompt: Optional[str] = None,
        conversation_history: Optional[List[dict]] = None,
    ) -> Iterator[str]:
        """Send request to OpenAI and yield chunks of text."""
        messages = self._prepare_messages(user_text, prompt, conversation_history)
        
        logger.info("Querying OpenAI model '%s' (streaming)…", self.settings.model)
        
        try:
            stream = self.client.chat.completions.create(
                model=self.settings.model,
                messages=messages,
                temperature=self.settings.temperature,
                max_tokens=self.settings.max_tokens,
                top_p=self.settings.top_p,
                stream=True,
            )
            
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
                    
        except Exception as exc:
            logger.error("OpenAI stream failed: %s", exc)
            raise OpenAIError(f"Stream error: {exc}") from exc

