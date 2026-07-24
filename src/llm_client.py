from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any

import requests


@dataclass
class LLMResponse:
    raw_text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    response_id: str | None = None
    finish_reason: str | None = None
    raw_response: dict[str, Any] | None = None


class OpenRouterClient:
    def __init__(
        self,
        api_key: str,
        *,
        temperature: float = 0,
        max_tokens: int = 512,
        timeout_seconds: int = 120,
        max_retries: int = 3,
        retry_sleep_seconds: float = 2,
        response_format_json: bool = True,
        disable_reasoning: bool = True,
        qwen_no_think: bool = True,
    ) -> None:
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_sleep_seconds = retry_sleep_seconds
        self.response_format_json = response_format_json
        self.disable_reasoning = disable_reasoning
        self.qwen_no_think = qwen_no_think
        self.url = "https://openrouter.ai/api/v1/chat/completions"

    def _base_payload(self, *, model_id: str, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        # Qwen3 thinking models can return empty content unless /no_think is explicit.
        if self.qwen_no_think and "qwen3" in model_id.lower() and "/no_think" not in user_prompt:
            user_prompt = user_prompt.rstrip() + "\n\n/no_think"

        payload: dict[str, Any] = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": False,
        }

        if self.response_format_json:
            payload["response_format"] = {"type": "json_object"}

        if self.disable_reasoning:
            payload["reasoning"] = {"effort": "none", "exclude": True}
            payload["include_reasoning"] = False

        return payload

    @staticmethod
    def _message_content_to_text(content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        # Some providers return a list of content parts.
        if isinstance(content, list):
            parts: list[str] = []
            for part in content:
                if isinstance(part, str):
                    parts.append(part)
                elif isinstance(part, dict):
                    txt = part.get("text") or part.get("content") or part.get("value")
                    if txt is not None:
                        parts.append(str(txt))
            return "".join(parts)
        return str(content)

    def _parse_response(self, data: dict[str, Any]) -> LLMResponse:
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"No choices in OpenRouter response: {json.dumps(data, ensure_ascii=False)[:1000]}")

        choice0 = choices[0] or {}
        msg = choice0.get("message") or {}
        raw_text = self._message_content_to_text(msg.get("content"))

        usage = data.get("usage") or {}
        return LLMResponse(
            raw_text=raw_text,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"),
            response_id=data.get("id"),
            finish_reason=choice0.get("finish_reason") or choice0.get("native_finish_reason"),
            raw_response=data,
        )

    def chat(self, *, model_id: str, system_prompt: str, user_prompt: str) -> LLMResponse:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://local.multiagent-bias-experiment",
            "X-Title": "multiagent-bias-experiment",
        }

        base_payload = self._base_payload(model_id=model_id, system_prompt=system_prompt, user_prompt=user_prompt)

        # Fallback variants: if JSON mode or reasoning params are rejected by a provider,
        # retry with fewer optional params. This keeps the same code usable across all six models.
        payloads: list[dict[str, Any]] = [base_payload]
        if "response_format" in base_payload or "reasoning" in base_payload or "include_reasoning" in base_payload:
            p2 = dict(base_payload)
            p2.pop("reasoning", None)
            p2.pop("include_reasoning", None)
            payloads.append(p2)

            p3 = dict(base_payload)
            p3.pop("response_format", None)
            p3.pop("reasoning", None)
            p3.pop("include_reasoning", None)
            payloads.append(p3)

        last_error: Exception | None = None
        for payload_i, payload in enumerate(payloads, start=1):
            for attempt in range(1, self.max_retries + 1):
                try:
                    r = requests.post(self.url, headers=headers, json=payload, timeout=self.timeout_seconds)
                    text_preview = r.text[:1200]

                    if r.status_code in {429, 500, 502, 503, 504}:
                        raise RuntimeError(f"OpenRouter transient HTTP {r.status_code}: {text_preview}")

                    # Parameter incompatibility: try fallback payloads.
                    if r.status_code in {400, 422} and payload_i < len(payloads):
                        last_error = RuntimeError(f"OpenRouter HTTP {r.status_code}: {text_preview}")
                        break

                    if r.status_code >= 400:
                        raise RuntimeError(f"OpenRouter HTTP {r.status_code}: {text_preview}")

                    data = r.json()
                    return self._parse_response(data)

                except Exception as e:  # noqa: BLE001
                    last_error = e
                    if attempt < self.max_retries:
                        time.sleep(self.retry_sleep_seconds * attempt)
                    else:
                        break

        raise RuntimeError(f"OpenRouter request failed after fallbacks/retries: {last_error}")
