# Shared LLM provider

One text-generation function for the knowledge agent and, later, the benchmark judge.

```text
Caller → call_llm(messages) → .env selects provider
                              ├─ cisco.py  → Cisco token → gateway
                              └─ openai.py → OpenAI API key → Responses API
                           ← same response structure
```

## 1. Configure

Edit **`llm_provider/.env`**. It already exists with blank credentials and is ignored by Git. `.env.example` is the shareable template.

- **Cisco:** keep `MODEL_PROVIDER=cisco`, set the deployment in `MODEL_NAME`, and fill the three `AZURE_…` credential fields.
- **OpenAI:** set `MODEL_PROVIDER=openai`, set `MODEL_NAME` to a model available to your API account, and fill `OPENAI_API_KEY`.
- Only the selected provider's credentials are required. The example Cisco deployment comes from our previous working setup; it is not a model recommendation.

The file is located relative to this package, independent of the terminal's current directory. It is read on every call, without changing the process environment. **File values take precedence over shell variables, including blank values.** If the file is absent, the same settings can be supplied through environment variables.

## 2. Call

From the project root, using the project's virtual environment:

```python
from llm_provider import call_llm

reply = call_llm([
    {"role": "system", "content": "Answer clearly and briefly."},
    {"role": "user", "content": "What is a knowledge base?"},
])

print(reply.text)
print(reply.input_tokens, reply.output_tokens, reply.elapsed_seconds)
print(reply.status)  # completed or truncated
```

**API:** `call_llm(messages, *, max_output_tokens=None) → LLMResponse`

- `messages`: a non-empty sequence of `{"role": ..., "content": ...}` dictionaries. Roles: `system`, `user`, `assistant`. Content: plain text.
- `max_output_tokens`: optional per-call override; otherwise the `.env` default is used.
- Return: `text`, `provider`, `requested_model`, `model` (reported by the provider), `input_tokens`, `output_tokens`, `elapsed_seconds`, `status`, `finish_reason`, `response_id`.
- Missing token counts or model/response identifiers remain `None`. `elapsed_seconds` includes Cisco authentication when needed and local request/response handling.
- A token-limited reply has `status="truncated"` and may contain partial or empty text. Callers must inspect this field before treating the reply as complete.
- Configuration problems raise `ConfigurationError`; API/authentication/response problems raise `LLMError` with `code`, `stage`, and optional `http_status`. Error messages omit upstream bodies and credentials.

Each call is independent. For a conversation, supply the relevant history in `messages`; this module does not remember previous messages. It returns plain text, without imposing an answer or judge JSON format.

## 3. What each file does

| File | Responsibility |
| --- | --- |
| `__init__.py` | Public imports: `call_llm`, response/message types, errors |
| `api.py` | Validate input, select provider, measure elapsed time, normalize errors |
| `config.py` | Read and validate this folder's `.env` |
| `types.py` | Common message/response/error definitions and token-count normalization |
| `cisco.py` | Cisco OAuth, in-memory token reuse, gateway request and response mapping |
| `openai.py` | Standard OpenAI request and response mapping |
| `tests/test_provider.py` | Offline checks of requests, authentication, responses, and failures |

## 4. Design choices and limits

- Use the official OpenAI Python SDK for both routes, matching the previous working integration. Cisco uses Azure-shaped Chat Completions; OpenAI uses the [Responses API](https://developers.openai.com/api/reference/python/resources/responses/methods/create).
- Defaults are **1,024 output tokens** and a **120-second HTTP timeout**: initial allowances for small calls, not experimentally established optimal settings. Output tokens may include internal reasoning. The timeout applies to HTTP operations, not a strict total wall-clock deadline; first-time Cisco authentication is an additional request.
- Optional reasoning effort is passed only when configured. Model compatibility is checked by the provider; unsupported settings fail visibly.
- One generation request per call. No automatic retry or provider fallback. Cisco requests a fresh token only when its cached token is near expiry or credentials change. Tokens are kept only in memory.
- No prompt logging or persisted conversation state here. OpenAI requests explicitly use `store=False`; this is not a promise about every provider's retention policy.
- Text only for now. No streaming, tools, embeddings, or agent-specific behavior.

## 5. Install and verify

The project `.venv` is already prepared. To recreate it from the project root:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r llm_provider/requirements.txt
```

Run offline tests, without credentials or model requests:

```sh
.venv/bin/python -m unittest discover -s llm_provider/tests -v
```

After credentials are filled, a small live test is:

```sh
.venv/bin/python -c 'from llm_provider import call_llm; r = call_llm([{"role": "user", "content": "Reply with exactly OK."}]); print(r)'
```

That last command contacts the selected provider and can incur API charges. Offline tests confirm adapter behavior; a live call is still needed to establish credential validity and model access.
