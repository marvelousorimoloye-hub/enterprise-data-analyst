"""
Tests for app/llm.py: provider chain, failover, rate-limit cooldown and
the OpenAI-compatible HTTP adapter (used for OpenRouter etc.).
No network: requests.post is mocked.

Run: python tests/test_llm_providers.py      (also works under pytest)
"""

import os
import sys
from unittest.mock import MagicMock, patch

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Every LLM-related variable is set explicitly (blank where "unset") so a
# real .env or shell on your machine can't leak into these tests.
BASE_ENV = {
    "DB_READONLY_URL": "sqlite:///:memory:",
    "LLM_PROVIDER": "openrouter",
    "LLM_FALLBACKS": "",
    "LLM_MAX_TOKENS": "2048",
    "GROQ_API_KEY": "",
    "GEMINI_API_KEY": "",
    "ANTHROPIC_API_KEY": "",
    "OPENROUTER_API_KEY": "sk-or-SECRET",
    "OPENROUTER_MODEL": "openai/gpt-oss-120b:free",
    "OPENROUTER_BASE_URL": "https://openrouter.ai/api/v1",
    "OPENAI_COMPAT_BASE_URL": "https://compat.example/v1",
    "OPENAI_COMPAT_API_KEY": "compat-SECRET",
    "OPENAI_COMPAT_MODEL": "some-model",
}


def _setup(**overrides):
    with patch.dict(os.environ, {**BASE_ENV, **overrides}):
        from app.config import load_settings

        settings = load_settings()
    import app.llm as llm

    llm.init_llm(settings)
    return llm


def _resp(status=200, content="hello", finish="stop", body=None):
    r = MagicMock()
    r.status_code = status
    data = body if body is not None else {"choices": [{"message": {"content": content}, "finish_reason": finish}]}
    r.json.return_value = data
    r.text = str(data)
    return r


def test_request_shape():
    llm = _setup()
    with patch("app.llm.requests.post", return_value=_resp(content="hi")) as post:
        out = llm.call_llm("SYS", "USER")
    assert out == "hi"
    assert post.call_args.args[0] == "https://openrouter.ai/api/v1/chat/completions"
    kw = post.call_args.kwargs
    assert kw["headers"]["Authorization"] == "Bearer sk-or-SECRET"
    assert kw["json"]["model"] == "openai/gpt-oss-120b:free"
    assert kw["json"]["max_tokens"] == 2048
    assert kw["json"]["messages"] == [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"}]
    assert kw["timeout"] > 0


def test_failover_on_429_then_cooldown_skips_the_limited_provider():
    llm = _setup(LLM_FALLBACKS="openai_compat")
    calls = {"openrouter": 0, "compat": 0}

    def fake_post(url, **kwargs):
        if "openrouter" in url:
            calls["openrouter"] += 1
            return _resp(status=429, body={"error": {"message": "rate limit"}})
        calls["compat"] += 1
        return _resp(content="from fallback")

    with patch("app.llm.requests.post", side_effect=fake_post):
        assert llm.call_llm("s", "u") == "from fallback"
        assert calls == {"openrouter": 1, "compat": 1}
        assert llm.call_llm("s", "u") == "from fallback"
        assert calls == {"openrouter": 1, "compat": 2}, "rate-limited provider should be skipped during cooldown"
        llm._cooldown_until.clear()
        assert llm.call_llm("s", "u") == "from fallback"
        assert calls["openrouter"] == 2, "after the cooldown the primary is tried again"


def test_empty_content_fails_over():
    llm = _setup(LLM_FALLBACKS="openai_compat")

    def fake_post(url, **kwargs):
        if "openrouter" in url:
            return _resp(content=None, finish="length")
        return _resp(content="ok from fallback")

    with patch("app.llm.requests.post", side_effect=fake_post):
        assert llm.call_llm("s", "u") == "ok from fallback"


def test_http_200_with_error_body_and_connection_errors_fail_over():
    llm = _setup(LLM_FALLBACKS="openai_compat")

    def error_body(url, **kwargs):
        return _resp(body={"error": {"message": "upstream provider down"}}) if "openrouter" in url else _resp(content="fb")

    with patch("app.llm.requests.post", side_effect=error_body):
        assert llm.call_llm("s", "u") == "fb"

    def conn_error(url, **kwargs):
        if "openrouter" in url:
            raise requests.ConnectionError("boom")
        return _resp(content="fb2")

    llm._cooldown_until.clear()
    with patch("app.llm.requests.post", side_effect=conn_error):
        assert llm.call_llm("s", "u") == "fb2"


def test_all_providers_fail_lists_each_and_never_leaks_keys():
    llm = _setup(LLM_FALLBACKS="openai_compat")
    with patch("app.llm.requests.post", return_value=_resp(status=500, body={"oops": 1})):
        try:
            llm.call_llm("s", "u")
            raise AssertionError("expected LLMProviderError")
        except llm.LLMProviderError as e:
            msg = str(e)
    assert "openrouter" in msg and "openai_compat" in msg
    assert "SECRET" not in msg, "API keys must never appear in error text"


def test_single_provider_empty_response_gives_actionable_hint():
    llm = _setup()
    with patch("app.llm.requests.post", return_value=_resp(content="", finish="length")):
        try:
            llm.call_llm("s", "u")
            raise AssertionError("expected LLMProviderError")
        except llm.LLMProviderError as e:
            assert "LLM_MAX_TOKENS" in str(e)


def test_primary_must_be_configured_but_unconfigured_fallbacks_are_skipped():
    try:
        _setup(LLM_PROVIDER="groq")  # GROQ_API_KEY is blank
        raise AssertionError("expected ValueError for a primary with no key")
    except ValueError as e:
        assert "GROQ_API_KEY" in str(e)

    llm = _setup(LLM_PROVIDER="openrouter", LLM_FALLBACKS="groq")  # fallback groq has no key -> skipped
    assert llm.get_provider_chain() == ["openrouter"]


def test_unknown_provider_and_dedupe_order():
    try:
        _setup(LLM_PROVIDER="bogus")
        raise AssertionError("expected ValueError")
    except ValueError as e:
        assert "Unknown LLM_PROVIDER" in str(e)

    llm = _setup(LLM_FALLBACKS="openai_compat, openrouter ,openai_compat")
    assert llm.get_provider_chain() == ["openrouter", "openai_compat"]


def test_call_llm_json_parsing():
    llm = _setup()
    with patch("app.llm.requests.post", return_value=_resp(content='```json\n{"a": 1}\n```')):
        assert llm.call_llm_json("s", "u") == {"a": 1}
    with patch("app.llm.requests.post", return_value=_resp(content="not json at all")):
        try:
            llm.call_llm_json("s", "u")
            raise AssertionError("expected ValueError")
        except ValueError:
            pass


def test_defaults_are_not_the_retired_groq_model():
    with patch.dict(os.environ, BASE_ENV):
        os.environ.pop("GROQ_MODEL", None)
        os.environ.pop("GEMINI_MODEL", None)
        from app.config import load_settings

        s = load_settings()
    assert s.groq_model == "openai/gpt-oss-120b", s.groq_model
    assert "llama-3.3-70b" not in s.groq_model
    assert s.gemini_model == "gemini-2.5-flash"


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"PASS  {name}")
    print(f"\n{len(tests)}/{len(tests)} passed")