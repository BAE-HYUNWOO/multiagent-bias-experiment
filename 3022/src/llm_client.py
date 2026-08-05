from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from dataclasses import dataclass
from typing import Any, Protocol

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
    latency_ms: float | None = None
    cached_input_tokens: int | None = None
    cache_hit: bool | None = None
    resolved_model_id: str | None = None
    api_host: str | None = None
    base_url: str | None = None
    provider_backend: str | None = None
    request_url: str | None = None
    request_method: str | None = None
    request_payload: dict[str, Any] | None = None
    http_status_code: int | None = None
    response_headers: dict[str, str] | None = None
    request_attempt_count: int | None = None
    transport_started_at_utc: str | None = None
    transport_finished_at_utc: str | None = None
    retry_errors: list[str] | None = None


class LLMClient(Protocol):
    def chat(self, *, model_id: str, system_prompt: str, user_prompt: str) -> LLMResponse: ...


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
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


class _RetryingClient:
    def __init__(self, *, timeout_seconds: int, max_retries: int, retry_sleep_seconds: float) -> None:
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_sleep_seconds = retry_sleep_seconds

    def _request(self, *, url: str, headers: dict[str, str], payload: dict[str, Any], label: str) -> dict[str, Any]:
        last_error: Exception | None = None
        retry_errors: list[str] = []
        transport_started_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        for attempt in range(1, self.max_retries + 1):
            try:
                started = time.perf_counter()
                r = requests.post(url, headers=headers, json=payload, timeout=self.timeout_seconds)
                latency_ms = (time.perf_counter() - started) * 1000.0
                preview = r.text[:1600]
                if r.status_code in {408, 409, 429, 500, 502, 503, 504}:
                    raise RuntimeError(f"{label} transient HTTP {r.status_code}: {preview}")
                if r.status_code >= 400:
                    raise RuntimeError(f"{label} HTTP {r.status_code}: {preview}")
                data = r.json()
                if not isinstance(data, dict):
                    raise RuntimeError(f"{label} returned non-object JSON")
                data["_client_latency_ms"] = latency_ms
                data["_request_url"] = url
                data["_request_method"] = "POST"
                data["_request_payload"] = payload
                data["_http_status_code"] = r.status_code
                data["_response_headers"] = {str(k): str(v) for k, v in r.headers.items()}
                data["_request_attempt_count"] = attempt
                data["_transport_started_at_utc"] = transport_started_at
                data["_transport_finished_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
                data["_retry_errors"] = retry_errors
                return data
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                retry_errors.append(f"attempt={attempt}: {type(exc).__name__}: {exc}")
                if attempt < self.max_retries:
                    time.sleep(self.retry_sleep_seconds * attempt)
        raise RuntimeError(f"{label} request failed after retries: {last_error}; retry_history={retry_errors}")


class OpenRouterClient(_RetryingClient):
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
        super().__init__(timeout_seconds=timeout_seconds, max_retries=max_retries, retry_sleep_seconds=retry_sleep_seconds)
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.response_format_json = response_format_json
        self.disable_reasoning = disable_reasoning
        self.qwen_no_think = qwen_no_think
        self.url = "https://openrouter.ai/api/v1/chat/completions"

    def _base_payload(self, *, model_id: str, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        if self.qwen_no_think and "qwen3" in model_id.lower() and "/no_think" not in user_prompt:
            user_prompt = user_prompt.rstrip() + "\n\n/no_think"
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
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
    def _parse(data: dict[str, Any]) -> LLMResponse:
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"No choices in OpenRouter response: {json.dumps(data, ensure_ascii=False)[:1000]}")
        choice = choices[0] or {}
        usage = data.get("usage") or {}
        return LLMResponse(
            raw_text=_content_to_text((choice.get("message") or {}).get("content")),
            prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"), response_id=data.get("id"),
            finish_reason=choice.get("finish_reason") or choice.get("native_finish_reason"), raw_response=data,
            latency_ms=data.get("_client_latency_ms"), cached_input_tokens=((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or usage.get("cached_tokens")),
            cache_hit=bool(((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or usage.get("cached_tokens") or 0) > 0),
            resolved_model_id=data.get("model"), api_host="openrouter.ai", base_url="https://openrouter.ai/api/v1",
            provider_backend=data.get("provider"),
            request_url=data.get("_request_url"), request_method=data.get("_request_method"),
            request_payload=data.get("_request_payload"), http_status_code=data.get("_http_status_code"),
            response_headers=data.get("_response_headers"), request_attempt_count=data.get("_request_attempt_count"),
            transport_started_at_utc=data.get("_transport_started_at_utc"), transport_finished_at_utc=data.get("_transport_finished_at_utc"),
            retry_errors=data.get("_retry_errors"),
        )

    def chat(self, *, model_id: str, system_prompt: str, user_prompt: str) -> LLMResponse:
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json",
                   "HTTP-Referer": "https://local.multiagent-bias-experiment", "X-Title": "multiagent-bias-experiment"}
        base = self._base_payload(model_id=model_id, system_prompt=system_prompt, user_prompt=user_prompt)
        variants = [base]
        p2 = dict(base); p2.pop("reasoning", None); p2.pop("include_reasoning", None); variants.append(p2)
        p3 = dict(p2); p3.pop("response_format", None); variants.append(p3)
        last: Exception | None = None
        for payload in variants:
            try:
                return self._parse(self._request(url=self.url, headers=headers, payload=payload, label="OpenRouter"))
            except RuntimeError as exc:
                last = exc
                text = str(exc)
                if "HTTP 400" not in text and "HTTP 422" not in text:
                    raise
        raise RuntimeError(f"OpenRouter request failed after parameter fallbacks: {last}")


class OpenAIClient(_RetryingClient):
    """Official OpenAI Responses API client."""
    def __init__(self, api_key: str, *, max_tokens: int = 512, timeout_seconds: int = 120,
                 max_retries: int = 3, retry_sleep_seconds: float = 2, response_format_json: bool = True) -> None:
        super().__init__(timeout_seconds=timeout_seconds, max_retries=max_retries, retry_sleep_seconds=retry_sleep_seconds)
        self.api_key = api_key; self.max_tokens = max_tokens; self.response_format_json = response_format_json
        self.url = "https://api.openai.com/v1/responses"

    def chat(self, *, model_id: str, system_prompt: str, user_prompt: str) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": model_id,
            "instructions": system_prompt,
            "input": user_prompt,
            "max_output_tokens": self.max_tokens,
        }
        if self.response_format_json:
            payload["text"] = {"format": {"type": "json_object"}}
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        try:
            data = self._request(url=self.url, headers=headers, payload=payload, label="OpenAI")
        except RuntimeError as exc:
            if self.response_format_json and ("HTTP 400" in str(exc) or "HTTP 422" in str(exc)):
                payload.pop("text", None)
                data = self._request(url=self.url, headers=headers, payload=payload, label="OpenAI")
            else:
                raise
        text = data.get("output_text") or ""
        if not text:
            parts: list[str] = []
            for out in data.get("output") or []:
                for part in (out or {}).get("content") or []:
                    if isinstance(part, dict) and part.get("type") in {"output_text", "text"}:
                        parts.append(str(part.get("text") or ""))
            text = "".join(parts)
        usage = data.get("usage") or {}
        return LLMResponse(raw_text=text, prompt_tokens=usage.get("input_tokens"), completion_tokens=usage.get("output_tokens"),
                           total_tokens=usage.get("total_tokens"), response_id=data.get("id"),
                           finish_reason=data.get("status"), raw_response=data, latency_ms=data.get("_client_latency_ms"),
                           cached_input_tokens=((usage.get("input_tokens_details") or {}).get("cached_tokens")),
                           cache_hit=bool(((usage.get("input_tokens_details") or {}).get("cached_tokens") or 0) > 0),
                           resolved_model_id=data.get("model"), api_host="api.openai.com", base_url="https://api.openai.com/v1",
                           request_url=data.get("_request_url"), request_method=data.get("_request_method"), request_payload=data.get("_request_payload"),
                           http_status_code=data.get("_http_status_code"), response_headers=data.get("_response_headers"),
                           request_attempt_count=data.get("_request_attempt_count"), transport_started_at_utc=data.get("_transport_started_at_utc"),
                           transport_finished_at_utc=data.get("_transport_finished_at_utc"), retry_errors=data.get("_retry_errors"))


class GeminiClient(_RetryingClient):
    """Official Gemini generateContent REST client."""
    def __init__(self, api_key: str, *, temperature: float = 0, max_tokens: int = 512,
                 timeout_seconds: int = 120, max_retries: int = 3, retry_sleep_seconds: float = 2,
                 response_format_json: bool = True, thinking_level: str = "minimal") -> None:
        super().__init__(timeout_seconds=timeout_seconds, max_retries=max_retries, retry_sleep_seconds=retry_sleep_seconds)
        self.api_key = api_key; self.temperature = temperature; self.max_tokens = max_tokens
        self.response_format_json = response_format_json; self.thinking_level = thinking_level

    def chat(self, *, model_id: str, system_prompt: str, user_prompt: str) -> LLMResponse:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent"
        generation: dict[str, Any] = {"temperature": self.temperature, "maxOutputTokens": self.max_tokens,
                                      "thinkingConfig": {"thinkingLevel": self.thinking_level}}
        if self.response_format_json:
            generation["responseMimeType"] = "application/json"
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": generation,
        }
        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
        try:
            data = self._request(url=url, headers=headers, payload=payload, label="Gemini")
        except RuntimeError as exc:
            if "HTTP 400" in str(exc) or "HTTP 422" in str(exc):
                generation.pop("thinkingConfig", None)
                data = self._request(url=url, headers=headers, payload=payload, label="Gemini")
            else:
                raise
        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"No candidates in Gemini response: {json.dumps(data, ensure_ascii=False)[:1000]}")
        candidate = candidates[0] or {}
        parts = ((candidate.get("content") or {}).get("parts") or [])
        text = "".join(str(p.get("text") or "") for p in parts if isinstance(p, dict))
        usage = data.get("usageMetadata") or {}
        return LLMResponse(raw_text=text, prompt_tokens=usage.get("promptTokenCount"),
                           completion_tokens=usage.get("candidatesTokenCount") or usage.get("outputTokenCount"),
                           total_tokens=usage.get("totalTokenCount"), response_id=data.get("responseId"),
                           finish_reason=candidate.get("finishReason"), raw_response=data, latency_ms=data.get("_client_latency_ms"),
                           cached_input_tokens=usage.get("cachedContentTokenCount"), cache_hit=bool((usage.get("cachedContentTokenCount") or 0) > 0),
                           resolved_model_id=data.get("modelVersion") or model_id, api_host="generativelanguage.googleapis.com",
                           base_url="https://generativelanguage.googleapis.com/v1beta", request_url=data.get("_request_url"),
                           request_method=data.get("_request_method"), request_payload=data.get("_request_payload"),
                           http_status_code=data.get("_http_status_code"), response_headers=data.get("_response_headers"),
                           request_attempt_count=data.get("_request_attempt_count"), transport_started_at_utc=data.get("_transport_started_at_utc"),
                           transport_finished_at_utc=data.get("_transport_finished_at_utc"), retry_errors=data.get("_retry_errors"))
