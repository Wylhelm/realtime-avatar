"""Client for the LM Studio OpenAI-compatible chat endpoint."""

from __future__ import annotations

import logging
import json
from typing import List, Optional, Generator, Iterator

import requests

from app.config import LMStudioSettings

logger = logging.getLogger(__name__)


class LMStudioError(RuntimeError):
    """Raised when LM Studio cannot fulfill a request."""


class LMStudioClient:
    """Minimal wrapper around the LM Studio HTTP API."""

    def __init__(self, settings: LMStudioSettings):
        self.settings = settings
        # Use a persistent session for connection pooling and reuse
        self.session = requests.Session()
        # Set default timeout for all requests in this session
        self.session.timeout = settings.request_timeout

    def _prepare_messages(
        self, 
        user_text: str, 
        prompt: Optional[str] = None, 
        conversation_history: Optional[List[dict]] = None
    ) -> List[dict]:
        system_prompt = prompt or self.settings.system_prompt
        messages: List[dict] = []
        
        if conversation_history:
            messages.extend(conversation_history)
        
        # Handle system prompt
        if not conversation_history:
            # First interaction
            if system_prompt:
                combined_content = f"{system_prompt}\n\n{user_text}"
            else:
                combined_content = user_text
            messages.append({"role": "user", "content": combined_content})
        else:
            # Existing history
            has_system = any(msg.get("role") == "system" for msg in messages)
            if has_system:
                messages.append({"role": "user", "content": user_text})
            else:
                if system_prompt:
                    combined_content = f"{system_prompt}\n\n{user_text}"
                else:
                    combined_content = user_text
                messages.append({"role": "user", "content": combined_content})
        return messages

    def generate_response(
        self,
        *,
        user_text: str,
        prompt: Optional[str] = None,
        conversation_history: Optional[List[dict]] = None,
    ) -> str:
        """Send the transcript to LM Studio and return the assistant message string."""
        messages = self._prepare_messages(user_text, prompt, conversation_history)

        payload = {
            "model": self.settings.model,
            "messages": messages,
            "temperature": self.settings.temperature,
            "max_tokens": self.settings.max_tokens,
            "top_p": self.settings.top_p,
            "stream": False
        }

        logger.info("Querying LM Studio model '%s'…", self.settings.model)
        try:
            response = self.session.post(
                str(self.settings.endpoint),
                json=payload,
                timeout=self.settings.request_timeout,
            )
            response.raise_for_status()
            data = response.json()
        except Exception as exc:
             # (Keep existing error handling for brevity in this edit, 
             # but ideally reuse the robust error handling from before)
            raise LMStudioError(f"LM Studio request failed: {exc}") from exc

        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise LMStudioError(f"Unexpected LM Studio payload: {data}") from exc

        logger.debug("LM Studio response: %s", content)
        return content.strip()

    def generate_response_stream(
        self,
        *,
        user_text: str,
        prompt: Optional[str] = None,
        conversation_history: Optional[List[dict]] = None,
    ) -> Iterator[str]:
        """Send request to LM Studio and yield chunks of text."""
        messages = self._prepare_messages(user_text, prompt, conversation_history)
        
        payload = {
            "model": self.settings.model,
            "messages": messages,
            "temperature": self.settings.temperature,
            "max_tokens": self.settings.max_tokens,
            "top_p": self.settings.top_p,
            "stream": True
        }
        
        logger.info("Querying LM Studio model '%s' (streaming)…", self.settings.model)
        
        try:
            response = self.session.post(
                str(self.settings.endpoint),
                json=payload,
                stream=True,
                timeout=self.settings.request_timeout
            )
            response.raise_for_status()
            
            for line in response.iter_lines():
                if line:
                    line_utf8 = line.decode('utf-8')
                    if line_utf8.startswith('data: '):
                        json_str = line_utf8[6:]
                        if json_str == '[DONE]':
                            break
                        try:
                            data = json.loads(json_str)
                            choice = data.get("choices", [])[0]
                            delta = choice.get("delta", {})
                            content = delta.get("content")
                            if content:
                                yield content
                        except json.JSONDecodeError:
                            pass
        except Exception as exc:
            logger.error("LM Studio stream failed: %s", exc)
            raise LMStudioError(f"Stream error: {exc}") from exc
