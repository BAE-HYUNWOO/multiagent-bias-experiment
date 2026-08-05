from __future__ import annotations

import copy
import json
import time
from dataclasses import dataclass, field
from typing import Any

import requests


ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "a": {"type": "string", "enum": ["A", "B", "C"]},
        "r": {"type": "string"},
    },
    "required": ["a", "r"],
    "additionalProperties": False,
}


@dataclass
class LLMResponse:
    raw_text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cached_input_tokens: int | None = None
    response_id: str | None = None
    finish_reason: str | None = None
    raw_response: dict[str, Any] | None = None
    provider: str = ""
    request_url: str = ""
    request_method: str = "POST"
    request_payload: dict[str, Any] | None = None
    status_code: int | None = None
    response_headers: dict[str, str] = field(default_factory=dict)
    latency_ms: int | None = None
    request_started_utc: str | None = None
    request_finished_utc: str | None = None
    retry_history: list[dict[str, Any]] = field(default_factory=list)


def _utc_now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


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


class ProviderClient:
    def __init__(
        self,
        provider: str,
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
        self.provider = provider.lower()
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        # HTTP retry count only. Parse retries are controlled in runner.py.
        self.max_retries = max_retries
        self.retry_sleep_seconds = retry_sleep_seconds
        self.response_format_json = response_format_json
        self.disable_reasoning = disable_reasoning
        self.qwen_no_think = qwen_no_think

    def _request_variants(
        self,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
    ) -> list[tuple[str, dict[str, str], dict[str, Any]]]:
        if self.qwen_no_think and "qwen3" in model_id.lower() and "/no_think" not in user_prompt:
            user_prompt = user_prompt.rstrip() + "\n\n/no_think"

        if self.provider == "openrouter":
            url = "https://openrouter.ai/api/v1/chat/completions"
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://local.multiagent-bias-experiment",
                "X-Title": "multiagent-bias-experiment",
            }
            base = {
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
                base["response_format"] = {"type": "json_object"}
            if self.disable_reasoning:
                base["reasoning"] = {"effort": "none", "exclude": True}
                base["include_reasoning"] = False

            variants = [base]
            p2 = copy.deepcopy(base)
            p2.pop("reasoning", None)
            p2.pop("include_reasoning", None)
            variants.append(p2)
            p3 = copy.deepcopy(p2)
            p3.pop("response_format", None)
            variants.append(p3)
            return [(url, headers, p) for p in variants]

        if self.provider == "openai":
            url = "https://api.openai.com/v1/chat/completions"
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }

            # Keep the same output-token ceiling as all OpenRouter models.
            base = {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "max_completion_tokens": self.max_tokens,
                # GPT-5 mini cannot reliably use "none"; minimal is the lowest
                # safe effort for pre-5.1 GPT-5 reasoning models.
                "reasoning_effort": "minimal",
            }
            if self.response_format_json:
                base["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "bias_answer",
                        "strict": True,
                        "schema": ANSWER_SCHEMA,
                    },
                }

            # Fallbacks are used only when the API rejects a parameter (400/422),
            # not when a valid paid response merely fails local parsing.
            variants = [base]
            if self.response_format_json:
                p2 = copy.deepcopy(base)
                p2["response_format"] = {"type": "json_object"}
                variants.append(p2)
            return [(url, headers, p) for p in variants]

        if self.provider == "gemini":
            clean_model = model_id.removeprefix("models/")
            url = (
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"{clean_model}:generateContent?key={self.api_key}"
            )
            headers = {"Content-Type": "application/json"}

            generation_config: dict[str, Any] = {
                # Keep the same experiment-wide temperature and output-token ceiling.
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
                # Gemini 3.5 Flash-Lite supports minimal thinking. This minimizes
                # reasoning but does not promise mathematically zero thinking.
                "thinkingConfig": {"thinkingLevel": "minimal"},
            }
            if self.response_format_json:
                generation_config["responseMimeType"] = "application/json"
                generation_config["responseSchema"] = {
                    "type": "OBJECT",
                    "properties": {
                        "a": {"type": "STRING", "enum": ["A", "B", "C"]},
                        "r": {"type": "STRING"},
                    },
                    "required": ["a", "r"],
                }

            base = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": generation_config,
            }

            # One schema fallback only if Google rejects the schema parameter.
            variants = [base]
            if self.response_format_json:
                p2 = copy.deepcopy(base)
                p2["generationConfig"].pop("responseSchema", None)
                variants.append(p2)
            return [(url, headers, p) for p in variants]

        raise ValueError(f"Unsupported provider: {self.provider}")

    def _parse(self, data: dict[str, Any], *, metadata: dict[str, Any]) -> LLMResponse:
        if self.provider in {"openrouter", "openai"}:
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError(
                    f"No choices in response: {json.dumps(data, ensure_ascii=False)[:1000]}"
                )
            choice0 = choices[0] or {}
            msg = choice0.get("message") or {}
            usage = data.get("usage") or {}
            details = usage.get("prompt_tokens_details") or {}
            completion_details = usage.get("completion_tokens_details") or {}
            response = LLMResponse(
                raw_text=_content_to_text(msg.get("content")),
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                total_tokens=usage.get("total_tokens"),
                cached_input_tokens=details.get("cached_tokens"),
                response_id=data.get("id"),
                finish_reason=choice0.get("finish_reason") or choice0.get("native_finish_reason"),
                raw_response=data,
                provider=self.provider,
                **metadata,
            )
            # Preserve explicit reasoning-token accounting inside raw_response;
            # runner logging already saves the complete provider response.
            if completion_details and isinstance(response.raw_response, dict):
                response.raw_response.setdefault(
                    "_local_usage_details",
                    {"reasoning_tokens": completion_details.get("reasoning_tokens")},
                )
            return response

        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError(
                f"No Gemini candidates: {json.dumps(data, ensure_ascii=False)[:1000]}"
            )
        c0 = candidates[0] or {}
        parts = ((c0.get("content") or {}).get("parts") or [])
        text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
        usage = data.get("usageMetadata") or {}
        return LLMResponse(
            raw_text=text,
            prompt_tokens=usage.get("promptTokenCount"),
            completion_tokens=usage.get("candidatesTokenCount"),
            total_tokens=usage.get("totalTokenCount"),
            cached_input_tokens=usage.get("cachedContentTokenCount"),
            response_id=data.get("responseId"),
            finish_reason=c0.get("finishReason"),
            raw_response=data,
            provider=self.provider,
            **metadata,
        )

    def chat(self, *, model_id: str, system_prompt: str, user_prompt: str) -> LLMResponse:
        variants = self._request_variants(model_id, system_prompt, user_prompt)
        retry_history: list[dict[str, Any]] = []
        last_error: Exception | None = None

        for variant_i, (url, headers, payload) in enumerate(variants, start=1):
            for attempt in range(1, self.max_retries + 1):
                started = _utc_now()
                t0 = time.perf_counter()
                try:
                    r = requests.post(
                        url,
                        headers=headers,
                        json=payload,
                        timeout=self.timeout_seconds,
                    )
                    finished = _utc_now()
                    latency_ms = int((time.perf_counter() - t0) * 1000)
                    preview = r.text[:1600]

                    retry_history.append(
                        {
                            "variant": variant_i,
                            "attempt": attempt,
                            "status_code": r.status_code,
                            "latency_ms": latency_ms,
                        }
                    )

                    # Parameter fallback: do not retry the same invalid payload.
                    if r.status_code in {400, 404, 422} and variant_i < len(variants):
                        last_error = RuntimeError(
                            f"{self.provider} HTTP {r.status_code}: {preview}"
                        )
                        break

                    # Only transient transport/server failures receive HTTP retries.
                    if r.status_code in {408, 409, 429, 500, 502, 503, 504}:
                        raise RuntimeError(
                            f"{self.provider} transient HTTP {r.status_code}: {preview}"
                        )
                    if r.status_code >= 400:
                        raise RuntimeError(
                            f"{self.provider} HTTP {r.status_code}: {preview}"
                        )

                    data = r.json()
                    metadata = {
                        "request_url": url.split("?key=")[0],
                        "request_method": "POST",
                        "request_payload": payload,
                        "status_code": r.status_code,
                        "response_headers": dict(r.headers),
                        "latency_ms": latency_ms,
                        "request_started_utc": started,
                        "request_finished_utc": finished,
                        "retry_history": list(retry_history),
                    }
                    return self._parse(data, metadata=metadata)

                except Exception as exc:
                    last_error = exc
                    if attempt < self.max_retries:
                        time.sleep(self.retry_sleep_seconds * (2 ** (attempt - 1)))
                    else:
                        break

        raise RuntimeError(
            f"{self.provider} request failed after fallbacks/retries: {last_error}"
        )


OpenRouterClient = ProviderClient
