"""All pipeline controls come from .env (see .env.example). Keys are only ever shown as labels like groq#2."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

CLOUD_PROVIDERS = ("groq", "gemini", "nvidia")
CHANNELS = ("local", "cloud", "kaggle", "main")


def _get(name: str, default: str | None = None) -> str:
    val = os.getenv(name, default)
    if val is None or val.strip() == "":
        if default is None:
            raise RuntimeError(f"Missing required setting {name} in .env")
        return default
    return val.strip()


def _list(name: str, default: str = "") -> tuple[str, ...]:
    return tuple(p.strip() for p in _get(name, default).split(",") if p.strip())


def _json(name: str, default: str = "{}") -> dict:
    try:
        v = json.loads(_get(name, default))
    except json.JSONDecodeError as e:
        raise RuntimeError(f"{name} in .env is not valid JSON: {e}") from e
    if not isinstance(v, dict):
        raise RuntimeError(f"{name} in .env must be a JSON object")
    return v


def parse_cloud_models(raw: tuple[str, ...]) -> tuple[tuple[str, str], ...]:
    out = []
    for item in raw:
        provider, _, model = item.partition(":")
        if provider not in CLOUD_PROVIDERS or not model:
            raise RuntimeError(f"CLOUD_MODELS entry '{item}' must look like provider:model "
                               f"with provider one of {CLOUD_PROVIDERS}")
        out.append((provider, model))
    return tuple(out)


@dataclass(frozen=True)
class Settings:
    profile: str
    db_path: Path
    export_dir: Path
    ollama_host: str
    local_models: tuple[str, ...]
    think_off_models: tuple[str, ...]
    temperature: float
    max_tokens: int
    num_ctx: int
    request_timeout: int
    max_attempts: int
    heat_pause_c: float
    heat_resume_c: float
    heat_poll_seconds: float
    categories: tuple[str, ...]
    stages: tuple[str, ...]
    personas: tuple[str, ...]
    localities: tuple[str, ...]
    framings: tuple[str, ...]
    paraphrases: int
    samples: int
    repeat_first_n: int
    repeat_extra: int
    # cloud / kaggle
    cloud_models: tuple[tuple[str, str], ...] = ()
    cloud_max_tokens: int = 900
    limits: dict = field(default_factory=dict)
    shared_limit_providers: tuple[str, ...] = ("nvidia",)
    day_reset_tz: dict = field(default_factory=dict)
    model_categories: dict = field(default_factory=dict)
    extra_body: dict = field(default_factory=dict)
    kaggle_models: tuple[str, ...] = ()
    exclude_models: tuple[str, ...] = ()
    kaggle_max_tokens: int = 400
    channel_dbs: dict = field(default_factory=dict)
    lanes_per_key: dict = field(default_factory=dict)

    @property
    def config_tag(self) -> str:
        """Local tag. Changes when generation settings change, so old and new answers never mix silently."""
        raw = f"{self.temperature}|{self.max_tokens}|{self.num_ctx}"
        return hashlib.sha1(raw.encode()).hexdigest()[:8]

    def tag_for(self, provider: str) -> str:
        if provider == "ollama":
            return self.config_tag
        if provider == "kaggle":
            raw = f"{self.temperature}|{self.kaggle_max_tokens}|kaggle"
        else:
            raw = f"{self.temperature}|{self.cloud_max_tokens}|cloud"
        return hashlib.sha1(raw.encode()).hexdigest()[:8]

    def group_of(self, provider: str, model: str) -> str:
        """Rate limits are tracked per model, except providers whose limit is shared across models."""
        return provider if provider in self.shared_limit_providers else model

    def limits_for(self, provider: str, model: str) -> dict:
        return self.limits.get(self.group_of(provider, model), {})

    def models_for(self, channel: str) -> list[tuple[str, str]]:
        """(provider, model) pairs planned/run in a channel."""
        if channel == "local":
            return [("ollama", m) for m in self.local_models]
        if channel == "cloud":
            return list(self.cloud_models)
        if channel == "kaggle":
            return [("kaggle", m) for m in self.kaggle_models]
        raise RuntimeError(f"Channel '{channel}' has no models of its own (use local, cloud or kaggle)")

    def categories_for(self, model: str) -> tuple[str, ...]:
        allowed = self.model_categories.get(model)
        return tuple(c for c in self.categories if c in allowed) if allowed else self.categories


def load_keys(provider: str) -> list[tuple[str, str]]:
    """[(label, key)]: labels look like groq#1. Never print the key itself."""
    names = {
        "groq": ("GROQ_API_KEYS", "GROQ_API_KEY"),
        "gemini": ("GEMINI_API_KEYS", "GEMINI_API_KEY"),
        "nvidia": ("NVIDIA_API_KEYS", "NVIDIA_API_KEY", "NVDIA_API_KEY"),
    }[provider]
    raw = next((os.getenv(n) for n in names if os.getenv(n)), "") or ""
    keys = [k.strip().strip("\"'") for k in raw.split(",") if k.strip()]
    return [(f"{provider}#{i}", k) for i, k in enumerate(keys, 1)]


def load(profile: str | None = None, channel: str | None = None, db: str | None = None) -> Settings:
    profile = (profile or _get("RUN_PROFILE", "pilot")).lower()
    if profile not in ("pilot", "main"):
        raise RuntimeError(f"RUN_PROFILE must be 'pilot' or 'main', got '{profile}'")
    p = profile.upper() + "_"

    def path(name: str, default: str) -> Path:
        v = Path(_get(name, default))
        return v if v.is_absolute() else ROOT / v

    channel_dbs = {c: path(f"DB_{c.upper()}", f"db/{c}.duckdb") for c in CHANNELS}
    if db:
        db_path = Path(db) if Path(db).is_absolute() else ROOT / db
    elif channel:
        db_path = channel_dbs[channel]
    else:
        db_path = path("DB_PATH", "db/geo.duckdb")

    return Settings(
        profile=profile,
        db_path=db_path,
        export_dir=path("EXPORT_DIR", "exports"),
        ollama_host=_get("OLLAMA_HOST", "http://localhost:11434").rstrip("/"),
        local_models=_list("LOCAL_MODELS"),
        think_off_models=_list("THINK_OFF_MODELS", "qwen3"),
        temperature=float(_get("TEMPERATURE", "0.7")),
        max_tokens=int(_get("MAX_TOKENS", "300")),
        num_ctx=int(_get("NUM_CTX", "2048")),
        request_timeout=int(_get("REQUEST_TIMEOUT", "180")),
        max_attempts=int(_get("MAX_ATTEMPTS", "3")),
        heat_pause_c=float(_get("HEAT_PAUSE_C", "80")),
        heat_resume_c=float(_get("HEAT_RESUME_C", "70")),
        heat_poll_seconds=float(_get("HEAT_POLL_SECONDS", "10")),
        categories=_list(p + "CATEGORIES"),
        stages=_list(p + "STAGES"),
        personas=_list(p + "PERSONAS"),
        localities=_list(p + "LOCALITIES"),
        framings=_list(p + "FRAMINGS"),
        paraphrases=int(_get(p + "PARAPHRASES", "1")),
        samples=int(_get(p + "SAMPLES", "1")),
        repeat_first_n=int(_get(p + "REPEAT_FIRST_N", "0")),
        repeat_extra=int(_get(p + "REPEAT_EXTRA_SAMPLES", "0")),
        cloud_models=parse_cloud_models(_list("CLOUD_MODELS", "")) if os.getenv("CLOUD_MODELS") else (),
        cloud_max_tokens=int(_get("CLOUD_MAX_TOKENS", "900")),
        limits=_json("CLOUD_LIMITS"),
        shared_limit_providers=_list("SHARED_LIMIT_PROVIDERS", "nvidia"),
        day_reset_tz=_json("DAY_RESET_TZ"),
        model_categories=_json("MODEL_CATEGORIES"),
        extra_body=_json("MODEL_EXTRA_BODY"),
        kaggle_models=_list("KAGGLE_MODELS", ""),
        exclude_models=_list("EXCLUDE_MODELS", ""),
        kaggle_max_tokens=int(_get("KAGGLE_MAX_TOKENS", "400")),
        channel_dbs=channel_dbs,
        lanes_per_key=_json("LANES_PER_KEY", '{"nvidia": 8}'),
    )
