"""Exercise both real SDK adapters through fake HTTP; never contact a live model."""

import base64
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx2 as httpx

from llm_provider import ConfigurationError, LLMError, call_llm
from llm_provider import cisco
from llm_provider.config import load_config

MESSAGES = [
    {"role": "system", "content": "Answer briefly."},
    {"role": "user", "content": "Say hello."},
    {"role": "assistant", "content": "Hello."},
    {"role": "user", "content": "Again?"},
]


def model_reply(provider: str) -> dict:
    """Small wire responses with distinct requested and reported model names."""
    if provider == "cisco":
        return {"id": "chat-123", "model": "reported-snapshot",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "Hello!"}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3}}
    return {"id": "resp-123", "model": "reported-snapshot", "status": "completed",
            "output": [{"type": "reasoning", "summary": []},
                       {"type": "message", "role": "assistant", "status": "completed",
                        "content": [{"type": "output_text", "text": "Hello!", "annotations": []}]}],
            "usage": {"input_tokens": 12, "output_tokens": 3}}


class ProviderTests(unittest.TestCase):
    """Verify the public function, including .env loading and actual wire requests."""

    def setUp(self):
        """Replace HTTP transport and configuration, leaving SDK serialization real."""
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.env_path = Path(self.temp.name) / ".env"
        self.requests = []
        self.handler = None
        self.payload = None
        cisco._token_cache.clear()
        self.addCleanup(cisco._token_cache.clear)
        env_patch = patch.dict(os.environ, {}, clear=True)
        env_patch.start()
        self.addCleanup(env_patch.stop)
        path_patch = patch("llm_provider.config.ENV_FILE", self.env_path)
        path_patch.start()
        self.addCleanup(path_patch.stop)

        original_init = httpx.Client.__init__
        transport = httpx.MockTransport(self._handle_request)

        def fake_http_init(client, *args, **kwargs):
            """Preserve the HTTP client class while replacing every network operation."""
            kwargs.update(transport=transport, trust_env=False)
            original_init(client, *args, **kwargs)

        http_patch = patch.object(httpx.Client, "__init__", fake_http_init)
        http_patch.start()
        self.addCleanup(http_patch.stop)

    def configure(self, provider: str, **overrides):
        """Create an isolated .env with fake credentials for the chosen route."""
        self.provider = provider
        values = {"MODEL_PROVIDER": provider, "MODEL_NAME": "requested-model",
                  "MODEL_MAX_OUTPUT_TOKENS": "128", "MODEL_TIMEOUT_SECONDS": "15",
                  "MODEL_REASONING_EFFORT": "", "AZURE_CLIENT_ID": "fake-client",
                  "AZURE_CLIENT_SECRET": "fake-secret", "AZURE_OPENAI_API_APP_KEY": "fake-app-key",
                  "OPENAI_API_KEY": "fake-openai-key"}
        values.update(overrides)
        self.env_path.write_text("\n".join(f"{key}={value}" for key, value in values.items()))
        self.payload = model_reply(provider)

    def _handle_request(self, request):
        """Record outgoing requests and return fixture data without any network I/O."""
        self.requests.append(request)
        if self.handler is not None:
            return self.handler(request)
        if str(request.url) == cisco.TOKEN_URL:
            return httpx.Response(200, json={"access_token": "fake-access-token", "expires_in": 100})
        return httpx.Response(200, json=self.payload)

    def test_openai_wire_contract_and_normalized_response(self):
        """Messages, limits, credentials, and returned statistics survive the adapter."""
        self.configure("openai", MODEL_REASONING_EFFORT="low", AZURE_CLIENT_ID="", AZURE_CLIENT_SECRET="")
        reply = call_llm(MESSAGES, max_output_tokens=256)
        self.assertEqual(len(self.requests), 1)
        request = self.requests[0]
        self.assertEqual(str(request.url), "https://api.openai.com/v1/responses")
        self.assertEqual(request.headers["authorization"], "Bearer fake-openai-key")
        self.assertNotIn("api-key", request.headers)
        body = json.loads(request.content)
        self.assertEqual(body, {"model": "requested-model", "input": MESSAGES, "max_output_tokens": 256,
                                "store": False, "reasoning": {"effort": "low"}})
        self.assertEqual(request.extensions["timeout"]["read"], 15)
        self.assertEqual((reply.text, reply.provider, reply.requested_model, reply.model),
                         ("Hello!", "openai", "requested-model", "reported-snapshot"))
        self.assertEqual((reply.input_tokens, reply.output_tokens, reply.status), (12, 3, "completed"))
        self.assertGreaterEqual(reply.elapsed_seconds, 0)

    def test_cisco_authentication_and_wire_contract(self):
        """The gateway receives the OAuth token and app key in their expected places."""
        self.configure("cisco", MODEL_REASONING_EFFORT="low", OPENAI_API_KEY="")
        os.environ["AZURE_OPENAI_AD_TOKEN"] = "unrelated-shell-token"
        reply = call_llm(MESSAGES)
        self.assertEqual(len(self.requests), 2)
        auth, inference = self.requests
        encoded = base64.b64encode(b"fake-client:fake-secret").decode()
        self.assertEqual(auth.headers["authorization"], f"Basic {encoded}")
        self.assertEqual(auth.content, b"grant_type=client_credentials")
        self.assertEqual(str(inference.url),
                         "https://chat-ai.cisco.com/openai/deployments/requested-model/chat/completions?api-version=2025-01-01-preview")
        self.assertEqual(inference.headers["api-key"], "fake-access-token")
        self.assertNotIn("authorization", inference.headers)
        body = json.loads(inference.content)
        self.assertEqual(body["messages"], MESSAGES)
        self.assertEqual(body["max_completion_tokens"], 128)
        self.assertNotIn("max_output_tokens", body)
        self.assertEqual(body["reasoning_effort"], "low")
        self.assertEqual(json.loads(body["user"]), {"appkey": "fake-app-key", "prompt_truncate": "no"})
        self.assertEqual((reply.text, reply.provider, reply.input_tokens, reply.output_tokens), ("Hello!", "cisco", 12, 3))

    def test_cisco_reuses_and_refreshes_tokens(self):
        """Repeated calls share a live token, refresh before expiry, and notice new credentials."""
        self.configure("cisco")
        with patch("llm_provider.cisco.time.monotonic", return_value=0) as clock:
            call_llm(MESSAGES)
            clock.return_value = 50
            call_llm(MESSAGES)
            self.assertEqual(sum(str(r.url) == cisco.TOKEN_URL for r in self.requests), 1)
            clock.return_value = 95
            call_llm(MESSAGES)
            self.assertEqual(sum(str(r.url) == cisco.TOKEN_URL for r in self.requests), 2)
            self.configure("cisco", AZURE_CLIENT_SECRET="new-fake-secret")
            call_llm(MESSAGES)
            self.assertEqual(sum(str(r.url) == cisco.TOKEN_URL for r in self.requests), 3)

    def test_file_settings_switch_provider_without_mutating_shell(self):
        """Each call reads the chosen file, regardless of cwd or conflicting shell settings."""
        self.configure("cisco")
        os.environ.update(MODEL_PROVIDER="openai", MODEL_NAME="shell-model")
        cwd_before = Path.cwd()
        try:
            os.chdir(self.temp.name)
            self.assertEqual(call_llm(MESSAGES).provider, "cisco")
            self.configure("openai")
            self.assertEqual(call_llm(MESSAGES).provider, "openai")
        finally:
            os.chdir(cwd_before)
        self.assertEqual(os.environ["MODEL_NAME"], "shell-model")

    def test_blank_file_secret_does_not_inherit_shell_secret(self):
        """A blank key requires filling it rather than silently spending another key's credits."""
        self.configure("openai", OPENAI_API_KEY="")
        os.environ["OPENAI_API_KEY"] = "unintended-shell-secret"
        with self.assertRaisesRegex(ConfigurationError, "OPENAI_API_KEY"):
            call_llm(MESSAGES)
        self.assertEqual(self.requests, [])

    def test_configuration_repr_hides_credentials(self):
        """Debugging a config object must not reveal authentication material."""
        for provider in ("cisco", "openai"):
            with self.subTest(provider=provider):
                self.configure(provider)
                representation = repr(load_config())
                for secret in ("fake-secret", "fake-client", "fake-app-key", "fake-openai-key"):
                    self.assertNotIn(secret, representation)

    def test_environment_only_configuration(self):
        """Deployments may supply environment settings when there is no .env file."""
        self.env_path.unlink(missing_ok=True)
        os.environ.update(MODEL_PROVIDER="openai", MODEL_NAME="env-model", OPENAI_API_KEY="fake-key")
        self.payload = model_reply("openai")
        self.assertEqual(call_llm(MESSAGES).requested_model, "env-model")

    def test_input_validation_precedes_network(self):
        """Reject unsupported message shapes and invalid call budgets before requesting anything."""
        self.configure("openai")
        for messages in ([], "hello", [{"role": "tool", "content": "x"}], [{"role": "user", "content": ""}]):
            with self.subTest(messages=messages), self.assertRaises(ValueError):
                call_llm(messages)
        for limit in (0, -1, True, 1.5):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                call_llm(MESSAGES, max_output_tokens=limit)
        self.assertEqual(self.requests, [])

    def test_bad_settings_precede_network(self):
        """Invalid provider names and non-finite allowances fail without any API call."""
        for overrides in ({"MODEL_PROVIDER": "other"}, {"MODEL_TIMEOUT_SECONDS": "nan"},
                          {"MODEL_MAX_OUTPUT_TOKENS": "0"}):
            with self.subTest(overrides=overrides):
                self.configure("openai", **overrides)
                with self.assertRaises(ConfigurationError):
                    call_llm(MESSAGES)
        self.assertEqual(self.requests, [])

    def test_truncation_is_explicit_even_when_reasoning_uses_all_tokens(self):
        """Partial and empty token-limited replies cannot be mistaken for complete answers."""
        for provider in ("cisco", "openai"):
            for text in ("Partial", ""):
                with self.subTest(provider=provider, text=text):
                    self.configure(provider)
                    if provider == "cisco":
                        self.payload["choices"][0].update(finish_reason="length")
                        self.payload["choices"][0]["message"]["content"] = text or None
                    else:
                        self.payload.update(status="incomplete", incomplete_details={"reason": "max_output_tokens"})
                        self.payload["output"][1]["content"][0]["text"] = text
                    reply = call_llm(MESSAGES)
                    self.assertEqual((reply.status, reply.text), ("truncated", text))

    def test_unknown_usage_is_not_zero(self):
        """Both providers preserve the distinction between unreported and zero token usage."""
        for provider in ("cisco", "openai"):
            with self.subTest(provider=provider):
                self.configure(provider)
                del self.payload["usage"]
                reply = call_llm(MESSAGES)
                self.assertIsNone(reply.input_tokens)
                self.assertIsNone(reply.output_tokens)

    def test_refused_empty_and_unconfirmed_outputs_are_errors(self):
        """Malformed, refused, or unfinished results never count as successful text replies."""
        for provider in ("cisco", "openai"):
            for case in ("refused", "empty", "unconfirmed", "bad_usage", "bad_json"):
                with self.subTest(provider=provider, case=case):
                    self.configure(provider)
                    if case == "bad_usage":
                        key = "prompt_tokens" if provider == "cisco" else "input_tokens"
                        self.payload["usage"][key] = -2
                    elif case == "bad_json":
                        self.handler = lambda request: httpx.Response(200, content=b"not-json")
                    elif provider == "cisco":
                        choice = self.payload["choices"][0]
                        if case == "refused":
                            choice["message"]["refusal"] = "refused"
                        elif case == "empty":
                            choice["message"]["content"] = ""
                        else:
                            choice["finish_reason"] = "tool_calls"
                    else:
                        if case == "refused":
                            self.payload["output"][1]["content"] = [{"type": "refusal", "refusal": "refused"}]
                        elif case == "empty":
                            self.payload["output"] = []
                        else:
                            self.payload["status"] = "in_progress"
                    with self.assertRaises(LLMError):
                        call_llm(MESSAGES)
                    self.handler = None

    def test_failures_are_sanitized_and_never_retried(self):
        """Upstream failures cannot leak bodies, repeat requests, or switch providers."""
        for provider in ("cisco", "openai"):
            for status in (401, 429, 500, 307):
                with self.subTest(provider=provider, status=status):
                    self.configure(provider)
                    cisco._token_cache.clear()
                    self.requests.clear()

                    def error_response(request):
                        """Allow token acquisition; fail the generation request with a sensitive body."""
                        if str(request.url) == cisco.TOKEN_URL:
                            return httpx.Response(200, json={"access_token": "fake-access-token", "expires_in": 100})
                        return httpx.Response(status, json={"error": {"message": "fake-secret private-prompt"}},
                                              headers={"location": "https://unintended.invalid"})

                    self.handler = error_response
                    with self.assertRaises(LLMError) as caught:
                        call_llm(MESSAGES)
                    self.assertEqual(caught.exception.http_status, status)
                    self.assertEqual(len(self.requests), 2 if provider == "cisco" else 1)
                    self.assertNotIn("fake-secret", str(caught.exception))
                    self.assertNotIn("private-prompt", str(caught.exception))

    def test_authentication_failure_stops_before_generation(self):
        """Failed token acquisition cannot send a model request or expose the OAuth response."""
        self.configure("cisco")
        self.handler = lambda request: httpx.Response(401, json={"error": "fake-secret"})
        with self.assertRaises(LLMError) as caught:
            call_llm(MESSAGES)
        self.assertEqual((caught.exception.stage, caught.exception.http_status), ("authentication", 401))
        self.assertEqual(len(self.requests), 1)
        self.assertNotIn("fake-secret", str(caught.exception))

    def test_timeouts_are_not_retried(self):
        """Transport timeouts have a recognizable safe error and make one attempt."""
        self.configure("openai")

        def timeout(request):
            """Simulate a stalled response without waiting."""
            raise httpx.ReadTimeout("private prompt", request=request)

        self.handler = timeout
        with self.assertRaises(LLMError) as caught:
            call_llm(MESSAGES)
        self.assertEqual(caught.exception.code, "timeout")
        self.assertEqual(len(self.requests), 1)
        self.assertNotIn("private", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
