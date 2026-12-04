"""
LLM access for every node (planner, codegen, narration, visualization).

Nodes only ever call call_llm()/call_llm_json(); which model answers is
decided here, from config, so swapping providers never touches node code.

Provider chain with automatic failover
--------------------------------------
LLM_PROVIDER is the primary. LLM_FALLBACKS is an optional comma-separated
list tried, in order, when the primary fails (rate limit, outage, bad
key, empty output...). Free tiers are small, so stacking a few is the
practical way to keep a long test session going:

    LLM_PROVIDER=groq
    LLM_FALLBACKS=openrouter,gemini

A provider that answers 429 (rate limited) is skipped for
RATE_LIMIT_COOLDOWN_SECONDS so the chain doesn't waste a request on it
for every single call. If every provider is cooling down they are all
tried anyway, rather than failing without trying.

Supported providers: groq, gemini, anthropic, openrouter, and
"openai_compat" — a generic slot for any OpenAI-style
/chat/completions endpoint (NVIDIA NIM, Mistral, Cerebras, GitHub
Models, a local Ollama/LM Studio server, ...): set
OPENAI_COMPAT_BASE_URL / _API_KEY / _MODEL.

Startup rules: the primary provider must be fully configured (a missing
key raises immediately, with a clear message). A fallback that isn't
configured yet is skipped with a warning, so you can list fallbacks
before you've signed up for all of them.

Error handling: individual provider failures are logged server-side
(print, placeholder for real logging) and never include API keys. When
every provider fails, LLMProviderError lists each failure; the job layer
(jobs.py) turns that into a generic message for the client.
"""

import json
import time
from dataclasses import dataclass
from typing import Callable

import requests

from app.config import Settings

REQUEST_TIMEOUT_SECONDS = 90
RATE_LIMIT_COOLDOWN_SECONDS = 60


class LLMProviderError(RuntimeError):
    """A provider call failed (HTTP error, empty output, every provider down...)."""


@dataclass
class _Provider:
    name: str
    call: Callable[[str, str, int], str]  # (system, user, max_tokens) -> text


_chain: list[_Provider] = []
_cooldown_until: dict[str, float] = {}
_default_max_tokens = 2048


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _require(provider: str, **values: str) -> None:
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise ValueError(
            f"LLM provider '{provider}' is selected but these settings are empty: {', '.join(missing)}"
        )


def _non_empty(provider: str, text: str | None, finish_reason) -> str:
    if text is None or not text.strip():
        raise LLMProviderError(
            f"{provider}: empty response (finish_reason={finish_reason}). A reasoning model can spend "
            "its whole token budget thinking — try raising LLM_MAX_TOKENS."
        )
    return text


def _is_rate_limit(error: Exception) -> bool:
    """Heuristic across SDKs (groq, anthropic, google-genai, our HTTP adapter)."""
    if getattr(error, "status_code", None) == 429 or getattr(error, "code", None) == 429:
        return True
    text = str(error).lower()
    return "429" in text or "rate limit" in text or "resource_exhausted" in text


# --------------------------------------------------------------------------
# provider builders — each returns a _Provider or raises ValueError if the
# settings it needs are empty
# --------------------------------------------------------------------------
def _build_groq(s: Settings) -> _Provider:
    _require("groq", GROQ_API_KEY=s.groq_api_key, GROQ_MODEL=s.groq_model)
    from groq import Groq

    client = Groq(api_key=s.groq_api_key)
    model = s.groq_model

    def call(system: str, user: str, max_tokens: int) -> str:
        response = client.chat.completions.create(
            model=model,
            max_tokens=max_tokens,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        choice = response.choices[0]
        return _non_empty("groq", choice.message.content, choice.finish_reason)

    return _Provider("groq", call)


def _build_gemini(s: Settings) -> _Provider:
    _require("gemini", GEMINI_API_KEY=s.gemini_api_key, GEMINI_MODEL=s.gemini_model)
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=s.gemini_api_key)
    model = s.gemini_model

    def call(system: str, user: str, max_tokens: int) -> str:
        response = client.models.generate_content(
            model=model,
            contents=f"{system}\n\n{user}",
            config=types.GenerateContentConfig(max_output_tokens=max_tokens),
        )
        return _non_empty("gemini", response.text, None)

    return _Provider("gemini", call)


def _build_anthropic(s: Settings) -> _Provider:
    _require("anthropic", ANTHROPIC_API_KEY=s.anthropic_api_key, ANTHROPIC_MODEL=s.anthropic_model)
    import anthropic

    client = anthropic.Anthropic(api_key=s.anthropic_api_key)
    model = s.anthropic_model

    def call(system: str, user: str, max_tokens: int) -> str:
        response = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(block.text for block in response.content if block.type == "text")
        return _non_empty("anthropic", text, response.stop_reason)

    return _Provider("anthropic", call)


def _build_openai_compatible(name: str, base_url: str, api_key: str, model: str) -> _Provider:
    """Plain HTTP adapter for any OpenAI-style /chat/completions endpoint."""
    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    def call(system: str, user: str, max_tokens: int) -> str:
        payload = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=REQUEST_TIMEOUT_SECONDS)
        except requests.RequestException as e:
            raise LLMProviderError(f"{name}: request failed ({type(e).__name__})") from e

        if response.status_code != 200:
            raise LLMProviderError(f"{name}: HTTP {response.status_code}: {response.text[:200]}")
        try:
            data = response.json()
        except ValueError as e:
            raise LLMProviderError(f"{name}: response was not valid JSON") from e

        # Some gateways (OpenRouter included) can return HTTP 200 with an
        # error object in the body when the upstream provider fails.
        if data.get("error"):
            raise LLMProviderError(f"{name}: provider error: {str(data['error'])[:200]}")
        choices = data.get("choices") or []
        if not choices:
            raise LLMProviderError(f"{name}: response contained no choices")
        choice = choices[0]
        return _non_empty(name, (choice.get("message") or {}).get("content"), choice.get("finish_reason"))

    return _Provider(name, call)


def _build_openrouter(s: Settings) -> _Provider:
    _require("openrouter", OPENROUTER_API_KEY=s.openrouter_api_key, OPENROUTER_MODEL=s.openrouter_model)
    return _build_openai_compatible("openrouter", s.openrouter_base_url, s.openrouter_api_key, s.openrouter_model)


def _build_openai_compat(s: Settings) -> _Provider:
    _require(
        "openai_compat",
        OPENAI_COMPAT_BASE_URL=s.openai_compat_base_url,
        OPENAI_COMPAT_API_KEY=s.openai_compat_api_key,
        OPENAI_COMPAT_MODEL=s.openai_compat_model,
    )
    return _build_openai_compatible("openai_compat", s.openai_compat_base_url, s.openai_compat_api_key, s.openai_compat_model)


_BUILDERS: dict[str, Callable[[Settings], _Provider]] = {
    "groq": _build_groq,
    "gemini": _build_gemini,
    "anthropic": _build_anthropic,
    "openrouter": _build_openrouter,
    "openai_compat": _build_openai_compat,
}


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def init_llm(settings: Settings) -> None:
    """Build the provider chain from LLM_PROVIDER + LLM_FALLBACKS. Call once at startup."""
    global _chain, _default_max_tokens
    _default_max_tokens = settings.llm_max_tokens
    _cooldown_until.clear()

    primary = settings.llm_provider.strip().lower()
    names = [primary]
    for name in (p.strip().lower() for p in settings.llm_fallbacks.split(",")):
        if name and name not in names:
            names.append(name)

    unknown = [n for n in names if n not in _BUILDERS]
    if unknown:
        raise ValueError(f"Unknown LLM_PROVIDER/LLM_FALLBACKS entry {unknown!r} — expected one of {sorted(_BUILDERS)}")

    chain: list[_Provider] = []
    for index, name in enumerate(names):
        try:
            chain.append(_BUILDERS[name](settings))
        except ValueError as e:
            if index == 0:
                raise  # the primary must be usable; fail fast with the clear message
            print(f"[llm] fallback provider '{name}' skipped: {e}")
    _chain = chain
    print(f"[llm] provider chain: {' -> '.join(p.name for p in _chain)}")


def get_provider_chain() -> list[str]:
    """Names of the providers in failover order (for /health and debugging)."""
    return [p.name for p in _chain]


def call_llm(system: str, user: str, max_tokens: int | None = None) -> str:
    """
    Send one system+user turn and return the text. Tries each provider in
    the chain until one succeeds; raises LLMProviderError if all fail.
    """
    if not _chain:
        raise RuntimeError("LLM client not initialized — call init_llm() at startup")

    limit = max_tokens or _default_max_tokens
    now = time.time()
    candidates = [p for p in _chain if _cooldown_until.get(p.name, 0) <= now] or list(_chain)

    failures: list[str] = []
    for provider in candidates:
        try:
            return provider.call(system, user, limit)
        except Exception as e:  # any provider failure moves on to the next
            if _is_rate_limit(e):
                _cooldown_until[provider.name] = time.time() + RATE_LIMIT_COOLDOWN_SECONDS
            detail = f"{type(e).__name__}: {str(e)[:200]}"
            failures.append(f"{provider.name} -> {detail}")
            print(f"[llm] provider '{provider.name}' failed: {detail}")

    raise LLMProviderError("All LLM providers failed — " + " | ".join(failures))


def call_llm_json(system: str, user: str, max_tokens: int | None = None) -> dict:
    """
    Same as call_llm, but strips stray code fences and parses JSON.
    Raises ValueError on unparsable output so the caller (planner,
    visualization) can treat it as retry-worthy rather than proceeding
    on garbage — more important with free-tier models, which are less
    consistent about "return ONLY JSON" than the prod model will be.
    """
    raw = call_llm(system, user, max_tokens=max_tokens)
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if "\n" in cleaned:
            cleaned = cleaned.split("\n", 1)[1]
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        raise ValueError(f"LLM did not return valid JSON: {raw!r}") from e