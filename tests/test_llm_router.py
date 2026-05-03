import os
import unittest
from unittest.mock import patch

from brain import llm_router


class FakeResponse:
    def __init__(self, status_code=200, content="ok"):
        self.status_code = status_code
        self._content = content

    def json(self):
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": self._content,
                    }
                }
            ]
        }

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"http_error:{self.status_code}")


class LlmRouterTests(unittest.TestCase):
    def test_auto_mode_survives_legacy_env_config(self):
        env = {
            "SECOND_BRAIN_LLM_MODE": "auto",
            "OPENAI_API_KEY": "env-key",
        }
        with patch.dict(os.environ, env, clear=True):
            config = llm_router.sanitize_llm_config()

        self.assertEqual(config["mode"], "auto")
        self.assertEqual(config["provider"], "openai")
        self.assertEqual(config["api_key"], "env-key")

    def test_remote_alias_uses_api_mode_and_legacy_remote_url(self):
        env = {
            "SECOND_BRAIN_LLM_MODE": "remote",
            "OPENAI_API_KEY": "env-key",
            "SECOND_BRAIN_REMOTE_LLM_URL": "https://example.test/chat",
        }
        with patch.dict(os.environ, env, clear=True):
            config = llm_router.sanitize_llm_config()

        self.assertEqual(config["mode"], "api")
        self.assertEqual(config["api_url"], "https://example.test/chat")

    def test_api_mode_failure_does_not_fallback_to_local(self):
        def fail_api(url, payload, headers=None, timeout_s=30):
            return FakeResponse(status_code=429)

        config = {
            "mode": "api",
            "provider": "openai",
            "api_key": "key",
            "api_url": "https://api.example.test/chat",
        }

        with patch.object(llm_router, "_post_json", side_effect=fail_api):
            with self.assertRaises(RuntimeError):
                llm_router.chat_completion([{"role": "user", "content": "hi"}], config=config)

    def test_auto_mode_falls_back_to_local_after_api_failure(self):
        calls = []

        def route_by_url(url, payload, headers=None, timeout_s=30):
            calls.append(url)
            if url == "https://api.example.test/chat":
                return FakeResponse(status_code=429)
            return FakeResponse(content="local answer")

        config = {
            "mode": "auto",
            "provider": "openai",
            "api_key": "key",
            "api_url": "https://api.example.test/chat",
            "local_url": "http://localhost.test/chat",
            "local_model": "local-test",
        }

        with patch.object(llm_router, "_has_internet", return_value=True):
            with patch.object(llm_router, "_post_json", side_effect=route_by_url):
                message, provider = llm_router.chat_completion(
                    [{"role": "user", "content": "hi"}],
                    config=config,
                )

        self.assertEqual(provider, "local")
        self.assertEqual(message["content"], "local answer")
        self.assertEqual(calls, ["https://api.example.test/chat", "http://localhost.test/chat"])

    def test_auto_mode_uses_local_when_offline(self):
        calls = []

        def record_call(url, payload, headers=None, timeout_s=30):
            calls.append(url)
            return FakeResponse(content="offline local")

        config = {
            "mode": "auto",
            "provider": "openai",
            "api_key": "key",
            "api_url": "https://api.example.test/chat",
            "local_url": "http://localhost.test/chat",
            "local_model": "local-test",
        }

        with patch.object(llm_router, "_has_internet", return_value=False):
            with patch.object(llm_router, "_post_json", side_effect=record_call):
                message, provider = llm_router.chat_completion(
                    [{"role": "user", "content": "hi"}],
                    config=config,
                )

        self.assertEqual(provider, "local")
        self.assertEqual(message["content"], "offline local")
        self.assertEqual(calls, ["http://localhost.test/chat"])


if __name__ == "__main__":
    unittest.main()
