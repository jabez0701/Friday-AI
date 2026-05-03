import os
import socket

import requests


LOCAL_MODE = "local"
API_MODE = "api"
AUTO_MODE = "auto"

DEFAULT_LOCAL_URL = "http://localhost:1234/v1/chat/completions"
DEFAULT_LOCAL_MODEL = "local-model"

PROVIDER_DEFAULTS = {
    "openai": {
        "url": "https://api.openai.com/v1/chat/completions",
        "model": "gpt-4o-mini",
        "env_key": "OPENAI_API_KEY",
    },
    "groq": {
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "model": "llama-3.1-8b-instant",
        "env_key": "GROQ_API_KEY",
    },
    "hf": {
        "url": "https://router.huggingface.co/v1/chat/completions",
        "model": "openai/gpt-oss-120b",
        "env_key": "HF_TOKEN",
    },
}


def _has_internet(timeout_s=1.0):
    try:
        sock = socket.create_connection(("1.1.1.1", 53), timeout=timeout_s)
        sock.close()
        return True
    except OSError:
        return False


def _post_json(url, payload, headers=None, timeout_s=30):
    resp = requests.post(url, json=payload, headers=headers or {}, timeout=timeout_s)
    return resp


def default_llm_config():
    return {
        "mode": LOCAL_MODE,
        "provider": "",
        "api_key": "",
        "model": os.getenv("SECOND_BRAIN_LOCAL_MODEL", DEFAULT_LOCAL_MODEL).strip() or DEFAULT_LOCAL_MODEL,
    }


def _legacy_env_config():
    mode = os.getenv("SECOND_BRAIN_LLM_MODE", "local").strip().lower()
    if mode == "remote":
        mode = API_MODE

    provider = os.getenv("SECOND_BRAIN_REMOTE_PROVIDER", "openai").strip().lower()
    provider_defaults = PROVIDER_DEFAULTS.get(provider, PROVIDER_DEFAULTS["openai"])

    return {
        "mode": mode if mode in (LOCAL_MODE, API_MODE, AUTO_MODE) else LOCAL_MODE,
        "provider": provider if provider in PROVIDER_DEFAULTS else "openai",
        "api_key": os.getenv(provider_defaults["env_key"], "").strip(),
        "model": (
            os.getenv("SECOND_BRAIN_REMOTE_MODEL", "").strip()
            or os.getenv("SECOND_BRAIN_LOCAL_MODEL", "").strip()
            or provider_defaults["model"]
        ),
    }


def sanitize_llm_config(config=None):
    raw = dict(_legacy_env_config())
    if config:
        raw.update({k: v for k, v in config.items() if v is not None})

    mode = str(raw.get("mode") or LOCAL_MODE).strip().lower()
    if mode == "remote":
        mode = API_MODE
    if mode not in (LOCAL_MODE, API_MODE, AUTO_MODE):
        mode = LOCAL_MODE

    provider = str(raw.get("provider") or "").strip().lower()
    if provider not in PROVIDER_DEFAULTS:
        provider = "openai"

    provider_defaults = PROVIDER_DEFAULTS[provider]

    api_key = str(raw.get("api_key") or "").strip()
    if not api_key:
        api_key = os.getenv(provider_defaults["env_key"], "").strip()

    local_model = os.getenv("SECOND_BRAIN_LOCAL_MODEL", DEFAULT_LOCAL_MODEL).strip() or DEFAULT_LOCAL_MODEL
    local_model_override = str(raw.get("local_model") or "").strip()

    local_url = str(raw.get("local_url") or "").strip() or os.getenv("SECOND_BRAIN_LOCAL_LLM_URL", DEFAULT_LOCAL_URL).strip()
    api_url = (
        str(raw.get("api_url") or "").strip()
        or os.getenv("SECOND_BRAIN_REMOTE_LLM_URL", "").strip()
        or os.getenv(f"SECOND_BRAIN_{provider.upper()}_URL", "").strip()
        or provider_defaults["url"]
    )

    model = str(raw.get("model") or "").strip()
    if mode == LOCAL_MODE:
        model = local_model_override or local_model
    elif not model:
        model = provider_defaults["model"]

    return {
        "mode": mode,
        "provider": provider if mode in (API_MODE, AUTO_MODE) else "",
        "api_key": api_key if mode in (API_MODE, AUTO_MODE) else "",
        "model": model,
        "local_model": local_model_override or local_model,
        "local_url": local_url,
        "api_url": api_url,
    }


def public_llm_config(config=None):
    sanitized = sanitize_llm_config(config)
    return {
        "mode": sanitized["mode"],
        "provider": sanitized["provider"],
        "model": sanitized["model"],
        "has_api_key": bool(sanitized["api_key"]),
    }


def _extract_message(resp):
    data = resp.json()
    return data["choices"][0]["message"]


async def chat_completion_stream(messages, temperature=0.3, config=None):
    """
    Async generator that yields (token_str, provider_str) tuples.
    Falls back to yielding the full response as a single token if the
    provider doesn't support streaming.
    """
    import httpx
    import json as _json

    runtime = sanitize_llm_config(config)

    def _choose_url_and_headers():
        if runtime["mode"] == LOCAL_MODE:
            return runtime["local_url"], {}
        key = runtime["api_key"]
        if not key:
            raise RuntimeError("API key not set")
        return runtime["api_url"], {"Authorization": f"Bearer {key}"}

    def _choose_model():
        return runtime["local_model"] if runtime["mode"] == LOCAL_MODE else runtime["model"]

    def _provider():
        return "local" if runtime["mode"] == LOCAL_MODE else runtime["provider"]

    # AUTO mode: try API first, fall back to local
    if runtime["mode"] == AUTO_MODE:
        if runtime["api_key"] and _has_internet():
            try:
                async for tok, prov in _stream_request(
                    runtime["api_url"],
                    {"Authorization": f"Bearer {runtime['api_key']}"},
                    runtime["model"],
                    messages, temperature, runtime["provider"]
                ):
                    yield tok, prov
                return
            except Exception:
                pass
        async for tok, prov in _stream_request(
            runtime["local_url"], {}, runtime["local_model"],
            messages, temperature, "local"
        ):
            yield tok, prov
        return

    url, headers = _choose_url_and_headers()
    async for tok, prov in _stream_request(
        url, headers, _choose_model(), messages, temperature, _provider()
    ):
        yield tok, prov


async def _stream_request(url, headers, model, messages, temperature, provider):
    """Low-level SSE streamer. Yields (token, provider) tuples."""
    import httpx
    import json as _json

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "stream": True,
    }

    async with httpx.AsyncClient(timeout=90) as client:
        async with client.stream("POST", url, json=payload, headers=headers) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if raw == "[DONE]":
                    break
                try:
                    chunk = _json.loads(raw)
                    delta = chunk["choices"][0]["delta"]
                    token = delta.get("content") or ""
                    if token:
                        yield token, provider
                except Exception:
                    continue


def chat_completion(messages, temperature=0.3, config=None):
    """
    Returns: (assistant_message_dict, provider_str)
    Provider: "local", "openai", "groq", or "hf"
    """
    runtime = sanitize_llm_config(config)

    def call_local():
        payload = {
            "model": runtime["local_model"],
            "messages": messages,
            "temperature": temperature,
        }
        resp = _post_json(runtime["local_url"], payload, timeout_s=90)
        resp.raise_for_status()
        return _extract_message(resp), "local"

    def call_api():
        if not runtime["api_key"]:
            raise RuntimeError("API key not set")

        payload = {
            "model": runtime["model"],
            "messages": messages,
            "temperature": temperature,
        }
        headers = {"Authorization": f"Bearer {runtime['api_key']}"}
        resp = _post_json(runtime["api_url"], payload, headers=headers, timeout_s=45)
        if resp.status_code in (401, 402, 403, 429):
            raise RuntimeError(f"api_unavailable:{resp.status_code}")
        resp.raise_for_status()
        return _extract_message(resp), runtime["provider"]

    if runtime["mode"] == API_MODE:
        return call_api()

    if runtime["mode"] == AUTO_MODE:
        if runtime["api_key"] and _has_internet():
            try:
                return call_api()
            except Exception:
                pass
        return call_local()

    return call_local()
