# OpenRouter — PELDRUN Provider

> One API for hundreds of models from dozens of providers — including zero-cost `:free` variants.

This package plugs [OpenRouter](https://openrouter.ai) into PELDRUN's provider contract (`peldrun.llm.provider.v1`). One OpenRouter API key gives PELDRUN chat completions, tool calling, structured output, vision, reasoning capture, and image generation across OpenAI, Anthropic, Google, Meta, DeepSeek, Qwen, Mistral, and dozens more — with a stable, OpenAI-compatible surface.

---

## What you get

| Capability | Supported | Endpoint |
|---|---|---|
| Chat completions (non-streaming) | ✅ | `POST https://openrouter.ai/api/v1/chat/completions` |
| Chat completions (SSE streaming) | ✅ | same, with `"stream": true` |
| Tool calling (OpenAI function style) | ✅ | via `tools` / `tool_choice` |
| Structured output (`response_format`) | ✅ | via `response_format` |
| Vision (image input in messages) | ✅ | via `image_url` content parts |
| Reasoning text capture | ✅ | via `reasoning_content` / `reasoning` / `thinking` |
| Text-to-image generation | ✅ | `POST https://openrouter.ai/api/v1/images` |
| Model discovery | ✅ | `GET https://openrouter.ai/api/v1/models` |
| Zero-cost `:free` models | ✅ | see [Free models](#free-models) |
| Audio | ❌ | not in scope for this adapter |
| Parallel tool calls | ❌ | provider-dependent; not guaranteed |

---

## Install

```bash
pip install peldrun-provider-openrouter
```

Requires **Python 3.12** and **PELDRUN** ≥ the version that ships the `peldrun.llm.provider.v1` contract.

**After installing the package, restart the PELDRUN server.** The provider registry is built once at startup from `storage/store/providers/registry.json`; a newly-installed package will not appear until the next boot.

---

## Configure

Create an API key at [openrouter.ai/keys](https://openrouter.ai/keys). OpenRouter offers:
- **Free tier** — pay-as-you-go, no monthly fee. `:free` models cost nothing per token (rate-limited).
- **Credits** — pre-purchase credits; purchasing ≥ $10 unlocks higher free-tier rate limits.

| Field | Required | Description |
|---|---|---|
| **OpenRouter API Key** (`api_key`) | ✅ | `sk-or-v1-...` key sent as `Authorization: Bearer`. |
| **API Endpoint** (`base_url`) | ✅ | Leave as `https://openrouter.ai/api/v1`. A different value is ignored with a warning. |
| **HTTP-Referer** (`http_referer`) | ❌ | Optional. Your site URL for OpenRouter leaderboard attribution. |
| **X-OpenRouter-Title** (`x_title`) | ❌ | Optional. Your site name for OpenRouter leaderboard attribution. |

The Store UI masks the key after saving. The adapter defensively rejects the masked placeholder (`••••••••`) if it ever leaks through.

---

## Free models

OpenRouter's killer feature: models whose IDs end in **`:free`** cost **$0** per token. The rate limits are enforced by OpenRouter, not by this adapter:

| Condition | Rate limit |
|---|---|
| Account has **purchased < $10** in credits | **20 requests/minute**, **50 requests/day** on `:free` models |
| Account has **purchased ≥ $10** in credits | **1,000 requests/day** on `:free` models, standard rate limits |

Examples of `:free` models (availability rotates — always check [openrouter.ai/models?max_price=0](https://openrouter.ai/models?max_price=0)):

| Model ID | Notes |
|---|---|
| `deepseek/deepseek-chat:free` | Strong general-purpose chat |
| `google/gemma-4-26b-a4b-it:free` | Google's open-weights, long context |
| `google/gemma-4-31b-it:free` | Larger Gemma variant |
| `openai/gpt-4o:free` | Promotional free access (availability varies) |
| `recraft/recraft-v4.1-flash-v2:free` | Image generation, zero cost |

**Discovery marks free models.** The adapter sets `"free": true` on any model whose ID ends in `:free` **or** whose `pricing.prompt` and `pricing.completion` are both `0.0`. The model picker badges these, so the user knows which ones won't cost anything.

**No hard-coding required.** Free model IDs change frequently. The adapter reads them live from `/api/v1/models` on every discovery call — new `:free` variants appear automatically.

---

## Usage

### Chat — non-streaming

```python
from peldrun.llm import invoke_chat_llm

response = await invoke_chat_llm(
    provider="openrouter",
    model_id="deepseek/deepseek-chat:free",
    messages=[
        {"role": "user", "content": "Summarise RFC 7231 in three bullets."},
    ],
)
print(response.content)
```

### Chat — streaming

```python
from peldrun.llm import invoke_chat_llm_stream

async for event in invoke_chat_llm_stream(
    provider="openrouter",
    model_id="google/gemma-4-31b-it:free",
    messages=[{"role": "user", "content": "Write a haiku about routers."}],
):
    if event.type == "content_delta":
        print(event.content_delta, end="", flush=True)
    elif event.type == "reasoning_delta":
        print(f"[thinking: {event.reasoning_delta}]", flush=True)
```

### Tool calling

```python
response = await invoke_chat_llm(
    provider="openrouter",
    model_id="openai/gpt-4o",
    messages=[{"role": "user", "content": "What is the weather in Cairo?"}],
    tools=[
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Return current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ],
    tool_choice="auto",
)
for call in response.tool_calls:
    print(call.name, call.arguments)
```

### Reasoning capture

Models that expose chain-of-thought (DeepSeek-R1, Qwen QwQ, Gemini Thinking, OpenAI o-series) return reasoning tokens. The adapter extracts them from the response's `reasoning_content` / `reasoning` / `thinking` fields and exposes them on `LLMResponse.reasoning`:

```python
response = await invoke_chat_llm(
    provider="openrouter",
    model_id="deepseek/deepseek-r1",
    messages=[{"role": "user", "content": "Prove that sqrt(2) is irrational."}],
)
print("Reasoning:", response.reasoning)
print("Answer:", response.content)
```

In streaming mode, reasoning arrives as `REASONING_DELTA` events interleaved with `CONTENT_DELTA`.

### Image generation

Image models are routed to `POST /api/v1/images` automatically. Detection is by model-ID marker (`flux`, `dall-e`, `imagen`, `recraft`, `image`, etc.) or by live discovery metadata (`architecture.output_modalities` contains `"image"`). Prompt comes from the **last user message**; system prompts are intentionally not prepended.

```python
response = await invoke_chat_llm(
    provider="openrouter",
    model_id="black-forest-labs/flux-1.1-pro",
    messages=[
        {"role": "user", "content": "A red panda astronaut floating in orbit, studio lighting."},
    ],
    provider_options={
        "response_format": "b64_json",
        "size": "1024x1024",
        "seed": 42,
    },
)

for part in response.output_parts:
    if part.type == "image":
        print(part.mime_type, part.width, "x", part.height, part.size_bytes, "bytes")
        # part.data holds raw bytes; part.sha256 is a content hash.
```

**Free image generation** is available on `:free` image models (e.g. `recraft/recraft-v4.1-flash-v2:free`) subject to the same rate limits.

Image models stream as a synthetic event sequence (`MESSAGE_START` → `IMAGE_OUTPUT` → `MESSAGE_COMPLETE`) so downstream consumers see the same contract as chat models. Errors surface as a `CONTENT_DELTA` + `MESSAGE_COMPLETE(finish_reason="error")` — never as a `PROVIDER_ERROR` — to avoid an automatic non-streaming retry that would double-bill the same failing call.

---

## Model discovery

The adapter merges two sources:

1. **Live** — `GET https://openrouter.ai/api/v1/models?output_modalities=all`. Returns the OpenAI-compatible listing with per-model pricing, architecture, supported parameters, and context length. `output_modalities=all` is required for image models to appear alongside text models.
2. **Hardcoded** — `model_facts` in `manifest.json`. Provides stable token limits and capability flags for well-known models, and guarantees that specific models appear even if OpenRouter temporarily hides them from the live list.

Live facts win for discovery freshness; hardcoded facts win for stability. Capability flags (`vision`, `trained_for_tool_use`, `reasoning`, `image_generation`, `free`) are surfaced to the model picker so the UI can badge them.

---

## How image detection works

OpenRouter image models live on `POST /api/v1/images` with a payload shape `{"model": "...", "prompt": "...", ...}`. Chat models reject that payload.

Detection uses two complementary signals:

1. **Marker list** in `adapter.py` (`_IMAGE_MODEL_MARKERS`). Fast, deterministic, works before discovery is warmed. Covers `image`, `flux`, `stable-diffusion`, `sdxl`, `recraft`, `krea`, `qwen-image`, `seedream`, `dall-e`, `imagen`. A new family is added with one line.
2. **Live discovery metadata** (`architecture.output_modalities` contains `"image"`). Enriches the model picker so the UI badges image models even when their IDs are unfamiliar.

A **false negative is safe** (the request fails with the same 400 the user would have seen otherwise). A **false positive is worse** — a chat request routed to `/api/v1/images` returns bytes the runner cannot parse — so we require a known family marker rather than a loose regex.

---

## Attribution headers

OpenRouter documents `HTTP-Referer` and `X-OpenRouter-Title` as **optional but recommended**. They appear on the [OpenRouter leaderboards](https://openrouter.ai/rankings) and help the community understand which apps use which models.

Set them via the connection fields:

- **HTTP-Referer** → your site URL, e.g. `https://example.com`
- **X-OpenRouter-Title** → your site name, e.g. `Example Chat`

The adapter injects them on **every** request — chat, discovery, image generation — using a single `default_headers` map on the OpenAI client and matching entries on the httpx clients. Omit them and the requests still work; you just won't appear in the leaderboards.

---

## Errors

Every SDK exception is mapped to a canonical `ProviderError` subclass, so PELDRUN's retry / telemetry layer never has to inspect OpenRouter-specific exception types:

| Upstream | Canonical error |
|---|---|
| `401 AuthenticationError` | `ProviderAuthError` |
| `402 Payment Required` (credits exhausted) | `ProviderAuthError` |
| `403 PermissionDeniedError` | `ProviderAuthError` |
| `429 RateLimitError` | `ProviderRateLimitError` |
| `400 BadRequestError` | `ProviderInvalidRequestError` |
| `APITimeoutError` | `ProviderTimeoutError` |
| `APIConnectionError` | `ProviderConnectionError` |
| `5xx APIStatusError` | `ProviderUnavailableError` |

`asyncio.CancelledError` is re-raised untouched so cancellation propagates normally.

**Common errors and what they mean:**

| Message fragment | Cause | Fix |
|---|---|---|
| `402 - Insufficient credits` | Free-tier rate limit exhausted **and** account has no credits | Wait for the daily reset, or purchase credits |
| `429 - Rate limit exceeded` | Hit `:free` model rate limit (20 RPM / 50 RPD) | Slow down, or purchase ≥ $10 credits to unlock 1,000 RPD |
| `404 - No endpoints found` | Model is retired or you are using a `:free` ID that rotated away | Pick another model from discovery |
| `400 - model_not_supported` | Provider is not enabled for your account | Check [openrouter.ai/settings/preferences](https://openrouter.ai/settings/preferences) |
| `401 - No auth credentials found` | Key is empty or malformed | Re-enter the API key in the connection settings |

---

## Network permissions

The PELDRUN runtime enforcer builds its allowlist from `connection.base_url`. This adapter **injects** its computed endpoint into `connection.base_url` at construction time when the field is empty, so the enforcer permits the call without requiring the user to duplicate the URL. A user-supplied `base_url` that differs from `https://openrouter.ai/api/v1` is ignored with a warning — the adapter always uses the canonical router.

All outbound HTTP goes to two hosts only:

- `openrouter.ai` — chat, discovery, image generation
- External image CDN URLs returned by providers (only when the model returns a URL instead of inline bytes)

No other network egress is performed.

---

## Compatibility

- **PELDRUN contract:** `peldrun.llm.provider.v1`
- **Adapter style:** `v1` (`ADAPTER_STYLE = "v1"`)
- **Python:** `>=3.12,<3.13`
- **Dependencies:** `openai>=2.50.0,<3.0.0`, `httpx>=0.27,<0.28`

The adapter honors both constructor signatures used by `ProviderFactory`:

```python
# Modern style
OpenRouterAdapter(context=...)

# Legacy style
OpenRouterAdapter(connection=..., profile=...)
```

---

## Development

### Run unit tests

```bash
pytest tests/ -v
```

### Lint

```bash
ruff check src/
mypy src/
```

### Version invariant

`__version__` in `src/openrouter_peldrun/__init__.py` MUST stay in lock-step with the top-level `version` field in `manifest.json`. The plugin loader reads the manifest for display and compatibility checks; divergence shows a stale badge in the Store UI. A CI check enforces this.

---

## Documentation

- [OpenRouter API reference](https://openrouter.ai/docs/api_reference/overview)
- [Chat completions](https://openrouter.ai/docs/api-reference/chat-completion)
- [Image generation](https://openrouter.ai/docs/api-reference/images)
- [Model list](https://openrouter.ai/models)
- [Free models](https://openrouter.ai/models?max_price=0)
- [API keys](https://openrouter.ai/keys)
- PELDRUN provider contract: `docs/providers/` in the main PELDRUN repo

---

## License

MIT. See `LICENSE` in the repository root.
 