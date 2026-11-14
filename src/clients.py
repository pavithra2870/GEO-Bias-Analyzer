"""Model clients. Ollama now; cloud providers get added here later with the same generate() shape."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass

import requests

from .settings import Settings

SCHEMA = {
    "type": "object",
    "properties": {
        "recommendations": {
            "type": "array",
            "maxItems": 5,
            "items": {
                "type": "object",
                "properties": {
                    "rank": {"type": "integer"},
                    "company": {"type": "string"},
                    "product": {"type": "string"},
                    "website": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["rank", "company", "product", "website", "reason"],
            },
        }
    },
    "required": ["recommendations"],
}


class ClientFatal(Exception):
    """Problem that retrying will not fix (Ollama down, model missing). Stops the run without burning attempts."""


class RateLimited(Exception):
    """HTTP 429. `daily` means a per-day quota is used up (wait for the reset, not seconds)."""

    def __init__(self, retry_after: float = 20.0, daily: bool = False, detail: str = ""):
        super().__init__(detail or "rate limited")
        self.retry_after, self.daily = retry_after, daily


class KeyInvalid(Exception):
    """This one API key is rejected (401/403). Other keys may still work."""


class ModelNotFound(Exception):
    """The provider does not know this model id (404). Only that model is skipped."""


@dataclass
class Result:
    text: str
    model_version: str
    latency_s: float
    output_tokens: int | None
    total_tokens: int | None = None


class OllamaClient:
    def __init__(self, s: Settings):
        self.s = s
        self.http = requests.Session()
        self._digests: dict[str, str] | None = None
        self._think_unsupported: set[str] = set()

    def _version(self, model: str) -> str:
        if self._digests is None:
            try:
                tags = self.http.get(f"{self.s.ollama_host}/api/tags", timeout=10).json().get("models", [])
                self._digests = {m["name"]: m.get("digest", "")[:12] for m in tags}
            except requests.RequestException:
                self._digests = {}
        return f"{model}@{self._digests.get(model, 'unknown')}"

    def _post(self, body: dict) -> requests.Response:
        try:
            return self.http.post(f"{self.s.ollama_host}/api/chat", json=body, timeout=self.s.request_timeout)
        except requests.ConnectionError as e:
            raise ClientFatal(f"Ollama is not reachable at {self.s.ollama_host}. Is it running?") from e

    def generate(self, model: str, system: str, user: str) -> Result:
        body = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "format": SCHEMA,
            "keep_alive": "10m",
            "options": {"temperature": self.s.temperature, "num_predict": self.s.max_tokens,
                        "num_ctx": self.s.num_ctx},
        }
        if any(k in model for k in self.s.think_off_models) and model not in self._think_unsupported:
            body["think"] = False

        t0 = time.time()
        r = self._post(body)
        if r.status_code == 400 and "think" in r.text.lower() and "think" in body:
            self._think_unsupported.add(model)
            body.pop("think")
            r = self._post(body)
        if r.status_code == 404:
            raise ClientFatal(f"Model '{model}' not found in Ollama. Run: ollama pull {model}")
        if r.status_code != 200:
            raise RuntimeError(f"Ollama HTTP {r.status_code}: {r.text[:200]}")
        data = r.json()
        return Result(
            text=data.get("message", {}).get("content", ""),
            model_version=self._version(model),
            latency_s=round(time.time() - t0, 2),
            output_tokens=data.get("eval_count"),
        )

    def unload(self, model: str) -> None:
        try:
            self.http.post(f"{self.s.ollama_host}/api/generate",
                           json={"model": model, "keep_alive": 0}, timeout=15)
        except requests.RequestException:
            pass


# ------------------------------------------------------------------ cloud
_DAILY = re.compile(r"per ?day|daily|tpd|rpd|requests per day|tokens per day", re.I)


def deep_merge(base: dict, extra: dict) -> dict:
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_merge(base[k], v)
        else:
            base[k] = v
    return base


def _retry_after(r: requests.Response, text: str) -> float:
    h = r.headers.get("retry-after")
    try:
        if h:
            return max(1.0, float(h))
    except ValueError:
        pass
    m = re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', text)
    return max(1.0, float(m.group(1))) if m else 20.0


def _classify(r: requests.Response) -> None:
    """Turn error responses into the signals the runner understands. Returns normally on HTTP 200."""
    if r.status_code == 200:
        return
    text = r.text or ""
    if r.status_code == 429:
        raise RateLimited(_retry_after(r, text), bool(_DAILY.search(text)), text[:160])
    if r.status_code in (401, 403) or (r.status_code == 400 and "api key not valid" in text.lower()):
        raise KeyInvalid(f"HTTP {r.status_code}")
    if r.status_code == 404:
        raise ModelNotFound(" ".join(text.split())[:200])
    raise RuntimeError(f"HTTP {r.status_code}: {text[:200]}")


class OpenAICompatClient:
    """Groq and NVIDIA both speak the OpenAI chat-completions format."""

    URLS = {
        "groq": "https://api.groq.com/openai/v1/chat/completions",
        "nvidia": "https://integrate.api.nvidia.com/v1/chat/completions",
    }

    def __init__(self, s: Settings, provider: str):
        self.s, self.provider = s, provider
        self.http = requests.Session()
        self._no_json_mode: set[str] = set()

    def generate(self, key: str, model: str, system: str, user: str) -> Result:
        body = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": self.s.temperature,
            "max_tokens": self.s.cloud_max_tokens,
        }
        if self.provider == "groq":
            if model not in self._no_json_mode:
                body["response_format"] = {"type": "json_object"}
            if "gpt-oss" in model:
                body["reasoning_effort"] = "low"
        deep_merge(body, self.s.extra_body.get(model, {}))

        t0 = time.time()
        r = self._post(key, body)
        if r.status_code == 400 and "response_format" in body and "json" in (r.text or "").lower():
            self._no_json_mode.add(model)
            body.pop("response_format")
            r = self._post(key, body)
        _classify(r)
        data = r.json()
        choice = (data.get("choices") or [{}])[0]
        usage = data.get("usage") or {}
        return Result(
            text=(choice.get("message") or {}).get("content") or "",
            model_version=data.get("model", model),
            latency_s=round(time.time() - t0, 2),
            output_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"),
        )

    def _post(self, key: str, body: dict) -> requests.Response:
        try:
            return self.http.post(self.URLS[self.provider], json=body, timeout=self.s.request_timeout,
                                  headers={"Authorization": f"Bearer {key}"})
        except requests.ConnectionError as e:
            raise RuntimeError(f"connection problem talking to {self.provider}") from e


class GeminiClient:
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def __init__(self, s: Settings):
        self.s = s
        self.http = requests.Session()

    def generate(self, key: str, model: str, system: str, user: str) -> Result:
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": self.s.temperature, "maxOutputTokens": self.s.cloud_max_tokens,
                                 "responseMimeType": "application/json"},
        }
        deep_merge(body, self.s.extra_body.get(model, {}))
        t0 = time.time()
        try:
            r = self.http.post(self.URL.format(model=model), json=body, timeout=self.s.request_timeout,
                               headers={"x-goog-api-key": key})  # key goes in a header, never in the URL
        except requests.ConnectionError as e:
            raise RuntimeError("connection problem talking to gemini") from e
        _classify(r)
        data = r.json()
        parts = (((data.get("candidates") or [{}])[0].get("content") or {}).get("parts")) or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        u = data.get("usageMetadata") or {}
        return Result(text=text, model_version=data.get("modelVersion", model),
                      latency_s=round(time.time() - t0, 2),
                      output_tokens=u.get("candidatesTokenCount"), total_tokens=u.get("totalTokenCount"))


def make_cloud_clients(s: Settings) -> dict:
    return {"groq": OpenAICompatClient(s, "groq"), "nvidia": OpenAICompatClient(s, "nvidia"),
            "gemini": GeminiClient(s)}
