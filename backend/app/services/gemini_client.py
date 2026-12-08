import os
import hashlib
import json
import random
import re
import time
from collections import OrderedDict
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from threading import BoundedSemaphore, Lock
from types import SimpleNamespace
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import APIError

_client: genai.Client | None = None
_ROOT_ENV = Path(__file__).resolve().parents[3] / ".env"
_BACKEND_ENV = Path(__file__).resolve().parents[2] / ".env"
GEMINI_REQUEST_TIMEOUT_MS = 120_000
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
MAX_CACHED_RESPONSES = 128
_CACHE_LOCK = Lock()
_RESPONSE_CACHE: OrderedDict[str, tuple[float, str]] = OrderedDict()
_SEMAPHORE_LOCK = Lock()
_REQUEST_SEMAPHORE: BoundedSemaphore | None = None


def _positive_int_env(name: str, default: int, minimum: int = 1) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return max(minimum, int(value))
    except ValueError:
        return default


def _nonnegative_float_env(name: str, default: float) -> float:
    try:
        return max(0.0, float(os.getenv(name, str(default))))
    except ValueError:
        return default


def _retry_after_seconds(error: APIError) -> float | None:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None:
        retry_after = headers.get("Retry-After") or headers.get("retry-after")
        if retry_after:
            try:
                return max(0.0, min(30.0, float(retry_after)))
            except (TypeError, ValueError):
                try:
                    retry_date = parsedate_to_datetime(str(retry_after))
                    if retry_date.tzinfo is None:
                        retry_date = retry_date.replace(tzinfo=timezone.utc)
                    return max(
                        0.0,
                        min(30.0, (retry_date - datetime.now(timezone.utc)).total_seconds()),
                    )
                except (TypeError, ValueError, OverflowError):
                    pass
    match = re.search(r"retry(?:Delay|[- ]after)[^0-9]{0,20}([0-9]+(?:\.[0-9]+)?)\s*s?", str(error), re.I)
    if match:
        return max(0.0, min(30.0, float(match.group(1))))
    return None


def _is_exhausted_quota(error: APIError) -> bool:
    message = str(error).casefold()
    return "quota" in message and any(
        marker in message
        for marker in ("exhausted", "daily", "per day", "limit: 0", "limit is 0")
    )


def _cache_key(request: dict[str, Any]) -> str:
    def normalize(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: normalize(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [normalize(item) for item in value]
        model_dump = getattr(value, "model_dump", None)
        if callable(model_dump):
            return normalize(model_dump(mode="json", exclude_none=True))
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return str(value)

    serialized = json.dumps(normalize(request), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _cached_response(key: str) -> str | None:
    now = time.monotonic()
    with _CACHE_LOCK:
        entry = _RESPONSE_CACHE.get(key)
        if entry is None:
            return None
        expires_at, text = entry
        if expires_at <= now:
            del _RESPONSE_CACHE[key]
            return None
        _RESPONSE_CACHE.move_to_end(key)
        return text


def _cache_response(key: str, text: str, ttl_seconds: int) -> None:
    if ttl_seconds <= 0:
        return
    with _CACHE_LOCK:
        _RESPONSE_CACHE[key] = (time.monotonic() + ttl_seconds, text)
        _RESPONSE_CACHE.move_to_end(key)
        while len(_RESPONSE_CACHE) > MAX_CACHED_RESPONSES:
            _RESPONSE_CACHE.popitem(last=False)


def _load_environment() -> None:
    load_dotenv(_ROOT_ENV, override=False)
    load_dotenv(_BACKEND_ENV, override=False)


def _get_request_semaphore() -> BoundedSemaphore:
    global _REQUEST_SEMAPHORE
    if _REQUEST_SEMAPHORE is None:
        _load_environment()
        with _SEMAPHORE_LOCK:
            if _REQUEST_SEMAPHORE is None:
                _REQUEST_SEMAPHORE = BoundedSemaphore(
                    _positive_int_env("GEMINI_MAX_CONCURRENT_REQUESTS", 1)
                )
    return _REQUEST_SEMAPHORE


def get_gemini_model() -> str:
    _load_environment()
    return os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL


def get_gemini_client() -> genai.Client:
    global _client

    if _client is None:
        _load_environment()
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("Set GOOGLE_API_KEY or GEMINI_API_KEY to enable Gemini.")
        _client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(
                timeout=_positive_int_env(
                    "GEMINI_REQUEST_TIMEOUT_MS",
                    GEMINI_REQUEST_TIMEOUT_MS,
                    minimum=1000,
                ),
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

    return _client


def generate_content_with_retries(**request: Any) -> Any:
    client = get_gemini_client()
    request.setdefault(
        "config",
        types.GenerateContentConfig(
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True)
        ),
    )
    ttl_seconds = _positive_int_env("GEMINI_CACHE_TTL_SECONDS", 600, minimum=0)
    cache_key = _cache_key(request)
    cached = _cached_response(cache_key) if ttl_seconds > 0 else None
    if cached is not None:
        return SimpleNamespace(text=cached)

    configured_model = request.get("model")
    models = [configured_model]
    if isinstance(configured_model, str) and configured_model != DEFAULT_GEMINI_MODEL:
        models.append(DEFAULT_GEMINI_MODEL)

    with _get_request_semaphore():
        cached = _cached_response(cache_key) if ttl_seconds > 0 else None
        if cached is not None:
            return SimpleNamespace(text=cached)
        for model_index, model in enumerate(models):
            if model is not None:
                request["model"] = model
            for attempt in range(_positive_int_env("GEMINI_MAX_RETRIES", 2, minimum=0) + 1):
                try:
                    response = client.models.generate_content(**request)
                    response_text = getattr(response, "text", None)
                    if isinstance(response_text, str) and response_text:
                        _cache_response(cache_key, response_text, ttl_seconds)
                    return response
                except APIError as error:
                    status_code = getattr(error, "code", None)
                    if status_code == 404 and model_index == 0 and len(models) > 1:
                        break
                    retryable_statuses = {429, 500, 502, 503, 504}
                    if (
                        status_code not in retryable_statuses
                        or attempt >= _positive_int_env("GEMINI_MAX_RETRIES", 2, minimum=0)
                        or (status_code == 429 and _is_exhausted_quota(error))
                    ):
                        raise
                    server_delay = _retry_after_seconds(error)
                    base_delay = max(
                        0.1,
                        _nonnegative_float_env("GEMINI_RETRY_BASE_SECONDS", 0.75),
                    )
                    delay = server_delay if server_delay is not None else min(
                        8.0,
                        base_delay * (2 ** attempt) + random.uniform(0, 0.25),
                    )
                    time.sleep(delay)

    raise RuntimeError("Gemini request exhausted its retry attempts.")
