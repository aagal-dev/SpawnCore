
"""
Cloudflare Workers AI client using requests.

Supports:
- Plain-text generation
- Pydantic structured output
- Cloudflare Workers AI response formats
- OpenAI-compatible chat completion responses
- Bounded retries and request timeouts

Configuration:
    CLOUDFLARE_ACCOUNT_ID
    CLOUDFLARE_API_KEY
    CLOUDFLARE_MODEL
    CLOUDFLARE_MAX_TOKEN_OUTPUT
    CLOUDFLARE_TEMPERATURE
"""

from __future__ import annotations

import json
import os
import time

from typing import Any, Generic, Optional, Type, TypeVar
from urllib.parse import quote

import requests

from pydantic import BaseModel, ValidationError


try:
    from configs.settings import settings
except ImportError:
    settings = None


T = TypeVar("T", bound=BaseModel)

MAX_STRUCTURED_OUTPUT_ATTEMPTS = 3


def _setting(name: str, env_name: str, default: Any = None) -> Any:
    """Read settings object first, then environment variables."""

    if settings is not None:
        value = getattr(settings, name, None)

        if value not in (None, ""):
            return value

    value = os.getenv(env_name)

    return value if value not in (None, "") else default


def _state_to_text(state: Any) -> str:
    """Serialize state predictably."""

    try:
        return json.dumps(
            state,
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )

    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError(
            "Agent state could not be serialized as JSON."
        ) from exc


def _escape_json_string_control_characters(content: str) -> str:
    """Escape literal control characters inside JSON strings."""

    escaped = []
    in_string = False
    after_backslash = False

    for char in content:

        if in_string:

            if after_backslash:
                escaped.append(char)
                after_backslash = False

            elif char == "\\":
                escaped.append(char)
                after_backslash = True

            elif char == '"':
                escaped.append(char)
                in_string = False

            elif ord(char) < 0x20:
                escaped.append(f"\\u{ord(char):04x}")

            else:
                escaped.append(char)

        else:
            escaped.append(char)

            if char == '"':
                in_string = True

    return "".join(escaped)


class LLMResponse(BaseModel, Generic[T]):
    success: bool
    output: Optional[str] = None
    data: Optional[T] = None
    error: Optional[str] = None


class CloudflareClient:
    """Synchronous Cloudflare Workers AI client."""

    API_BASE_URL = (
        "https://api.cloudflare.com/client/v4"
    )

    DEFAULT_TIMEOUT = (10, 90)

    MAX_ERROR_CHARS = 1200

    def __init__(
        self,
        model: Optional[str] = None,
        max_token_output: Optional[int] = None,
        temperature: Optional[float] = None,
        timeout: Optional[tuple[float, float]] = None,
        max_retries: int = 2,
        session: Optional[requests.Session] = None,
    ) -> None:

        self.account_id = str(
            _setting(
                "cloudflare_account_id",
                "CLOUDFLARE_ACCOUNT_ID",
                "",
            )
        ).strip()

        self.api_key = str(
            _setting(
                "cloudflare_api_key",
                "CLOUDFLARE_API_KEY",
                os.getenv("CLOUDFLARE_API_TOKEN", ""),
            )
        ).strip()

        self.model = model or _setting(
            "cloudflare_model",
            "CLOUDFLARE_MODEL",
            "",
        )

        self.max_token_output = (
            max_token_output
            if max_token_output is not None
            else int(
                _setting(
                    "cloudflare_max_token_output",
                    "CLOUDFLARE_MAX_TOKEN_OUTPUT",
                    2048,
                )
            )
        )

        self.temperature = (
            temperature
            if temperature is not None
            else float(
                _setting(
                    "cloudflare_temperature",
                    "CLOUDFLARE_TEMPERATURE",
                    0.2,
                )
            )
        )

        self.timeout = timeout or self.DEFAULT_TIMEOUT

        self.max_retries = max(
            0,
            min(int(max_retries), 4),
        )

        if not self.account_id:
            raise ValueError("Cloudflare account ID is missing.")

        if not self.api_key:
            raise ValueError("Cloudflare API token is missing.")

        if not isinstance(self.model, str) or not self.model:
            raise ValueError("Cloudflare model ID is missing.")

        if self.max_token_output <= 0:
            raise ValueError(
                "max_token_output must be greater than zero."
            )

        # GLM-4.7-Flash documents temperature in the 0–2 range.
        if not 0 <= self.temperature <= 2:
            raise ValueError(
                "temperature must be between 0 and 2."
            )

        self.session = session or requests.Session()

        self._owns_session = session is None

        self.session.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        })

        account = quote(self.account_id, safe="")
        model_path = quote(self.model, safe="/@._-")

        self.endpoint = (
            f"{self.API_BASE_URL}/accounts/"
            f"{account}/ai/run/{model_path}"
        )

    def close(self) -> None:
        """Close an internally-created session."""

        if self._owns_session:
            self.session.close()

    def generate(
        self,
        state: Any,
        response_model: Optional[Type[T]] = None,
        system_prompt: Optional[str] = None,
    ) -> LLMResponse[T]:
        """Generate text or validate structured output."""

        try:

            user_content = _state_to_text(state)

            messages = []

            if system_prompt:
                messages.append({
                    "role": "system",
                    "content": system_prompt,
                })

            messages.append({
                "role": "user",
                "content": user_content,
            })

            attempts = (
                MAX_STRUCTURED_OUTPUT_ATTEMPTS
                if response_model is not None
                else 1
            )

            last_output = None

            for attempt in range(attempts):

                payload = {
                    "messages": messages,
                    "max_tokens": self.max_token_output,
                    "temperature": self.temperature,
                    "stream": False,
                }

                if response_model is not None:

                    payload["response_format"] = {
                        "type": "json_schema",
                        "json_schema": {
                            "name": response_model.__name__,
                            "schema": response_model.model_json_schema(),
                            "strict": True,
                        },
                    }

                result = self._post(payload)

                if not result.success:
                    return LLMResponse[T](
                        success=False,
                        error=result.error,
                    )

                content = self._extract_content(result.data)

                if content is None:

                    return LLMResponse[T](
                        success=False,
                        error=(
                            "Cloudflare returned an unrecognized "
                            "response format."
                        ),
                    )

                if isinstance(content, (dict, list)):
                    last_output = json.dumps(
                        content,
                        ensure_ascii=False,
                    )
                else:
                    last_output = str(content)

                # Plain text response.
                if response_model is None:

                    return LLMResponse[T](
                        success=True,
                        output=last_output,
                    )

                # Structured response.
                try:

                    if isinstance(content, (dict, list)):

                        data = response_model.model_validate(content)

                    else:

                        data = response_model.model_validate_json(
                            last_output
                        )

                    return LLMResponse[T](
                        success=True,
                        output=last_output,
                        data=data,
                    )

                except ValidationError:

                    repaired = (
                        _escape_json_string_control_characters(
                            last_output
                        )
                    )

                    try:

                        data = response_model.model_validate_json(
                            repaired
                        )

                        return LLMResponse[T](
                            success=True,
                            output=repaired,
                            data=data,
                        )

                    except ValidationError:
                        pass

                # Ask the model to correct invalid structured output.
                if attempt + 1 < attempts:

                    messages.extend([
                        {
                            "role": "assistant",
                            "content": last_output,
                        },
                        {
                            "role": "user",
                            "content": (
                                "Your previous response did not "
                                "match the required JSON schema. "
                                "Return only one valid JSON object "
                                "matching the schema. Do not include "
                                "Markdown fences or extra text."
                            ),
                        },
                    ])

            return LLMResponse[T](
                success=False,
                output=last_output,
                error=(
                    "Model output did not match the required "
                    f"response schema after {attempts} attempts."
                ),
            )

        except requests.RequestException as exc:

            return LLMResponse[T](
                success=False,
                error=(
                    "Cloudflare network request failed: "
                    f"{type(exc).__name__}."
                ),
            )

        except Exception as exc:

            return LLMResponse[T](
                success=False,
                error=(
                    f"Cloudflare client error: "
                    f"{str(exc)[:self.MAX_ERROR_CHARS]}"
                ),
            )

    def _post(
        self,
        payload: dict[str, Any],
    ) -> LLMResponse[Any]:
        """Send request with bounded retries."""

        for attempt in range(self.max_retries + 1):

            try:

                response = self.session.post(
                    self.endpoint,
                    json=payload,
                    timeout=self.timeout,
                )

                if (
                    response.status_code == 429
                    or response.status_code >= 500
                ):

                    if attempt < self.max_retries:

                        retry_after = response.headers.get(
                            "Retry-After",
                            "",
                        )

                        try:
                            delay = min(
                                max(float(retry_after), 0.0),
                                4.0,
                            )

                        except (TypeError, ValueError):
                            delay = min(
                                0.5 * (2 ** attempt),
                                3.0,
                            )

                        response.close()
                        time.sleep(delay)
                        continue

                try:
                    body = response.json()

                except ValueError:
                    body = None

                if not response.ok:

                    return LLMResponse[Any](
                        success=False,
                        error=self._api_error(
                            body,
                            response.status_code,
                        )[:self.MAX_ERROR_CHARS],
                    )

                if not isinstance(body, dict):

                    return LLMResponse[Any](
                        success=False,
                        error=(
                            "Cloudflare returned an invalid "
                            "JSON response."
                        ),
                    )

                if body.get("success") is False:

                    return LLMResponse[Any](
                        success=False,
                        error=self._api_error(
                            body,
                            response.status_code,
                        )[:self.MAX_ERROR_CHARS],
                    )

                if "result" not in body:

                    return LLMResponse[Any](
                        success=False,
                        error=(
                            "Cloudflare response did not "
                            "contain a result field."
                        ),
                    )

                return LLMResponse[Any](
                    success=True,
                    data=body["result"],
                )

            except requests.RequestException:

                if attempt >= self.max_retries:
                    raise

                time.sleep(
                    min(0.5 * (2 ** attempt), 3.0)
                )

        return LLMResponse[Any](
            success=False,
            error="Cloudflare request failed after retries.",
        )

    @staticmethod
    def _api_error(
        body: Any,
        status_code: int,
    ) -> str:
        """Extract API error messages safely."""

        if isinstance(body, dict):

            errors = body.get("errors")

            if isinstance(errors, list) and errors:

                messages = [
                    str(item.get("message", ""))
                    for item in errors
                    if isinstance(item, dict)
                    and item.get("message")
                ]

                if messages:
                    return (
                        f"Cloudflare API error ({status_code}): "
                        + "; ".join(messages)
                    )

        return (
            f"Cloudflare API request failed "
            f"with HTTP {status_code}."
        )

    @staticmethod
    def _extract_content(result: Any) -> Any:
        """Extract generated content from Workers AI responses."""

        if isinstance(result, str):
            return result

        if not isinstance(result, dict):
            return None

        # Native Workers AI response formats.
        for key in ("response", "output", "generated_text"):
            value = result.get(key)

            if value is not None:
                return value

        # OpenAI-compatible chat completion format.
        choices = result.get("choices")

        if isinstance(choices, list) and choices:

            first_choice = choices[0]

            if isinstance(first_choice, dict):

                message = first_choice.get("message")

                if isinstance(message, dict):

                    content = message.get("content")

                    if isinstance(content, (str, dict, list)):
                        return content

                    # Some models may return text as content blocks.
                    if isinstance(content, list):

                        parts = [
                            item.get("text", "")
                            for item in content
                            if isinstance(item, dict)
                        ]

                        if parts:
                            return "".join(parts)

                # Alternative completion format.
                text = first_choice.get("text")

                if isinstance(text, str):
                    return text

        # Additional common response wrappers.
        message = result.get("message")

        if isinstance(message, dict):

            content = message.get("content")

            if isinstance(content, (str, dict, list)):
                return content

        if isinstance(message, str):
            return message

        return None
