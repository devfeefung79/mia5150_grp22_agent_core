# Provider Model and Configuration Reference

This document records the provider configuration used by the baseline and LangChain agent
implementations. It is intended for experiment reproducibility and verifies settings against
official provider and LangChain documentation.

The repository defaults are in [app/core/config.py](../app/core/config.py). API credentials are
read from environment variables and are not part of this document.

## Shared defaults

| Setting | Default | Environment variable | Repository use |
|---|---:|---|---|
| Max output tokens | `24000` | `MAX_TOKENS` | Shared output cap |
| Top-k | `10` | `TOP_K` | Provider-dependent |
| Top-p | `0.9` | `TOP_P` | Provider-dependent |
| Temperature | `0.2` | `TEMPERATURE` | Provider-dependent |
| Agent step budget | `20` | `AGENT_MAX_STEPS` | LangGraph recursion limit |
| Agent tools | Unset | `AGENT_TOOLS` | Unset means every registered MCP tool |

OpenAI baseline calls use the lower effective cap of `MAX_TOKENS` and `16,384`, because the
direct Responses implementation explicitly applies that SDK/API limit.

Google and OpenAI receive the configured sampling values. Anthropic Haiku 5.5 uses its provider
defaults; Anthropic sampling values are not sent.

## Configuration matrix

| Provider | Repository model | Baseline integration | Agent integration | max tokens | temperature | top-p | top-k | thinking/reasoning |
|---|---|---|---|---|---|---|---|---|
| OpenAI | `gpt-4.1-mini` | `responses.parse()` | `ChatOpenAI`, Chat Completions | Yes; effective cap 16,384 | Yes | Yes | Not sent | None configured |
| Anthropic | `claude-haiku-5-5` | `messages.stream()` | `ChatAnthropic` | Yes | Provider default | Provider default | Provider default | Adaptive default (medium effort) |
| Google | `gemini-3.5-flash-lite` | `interactions.create()` | `ChatGoogleGenerativeAI` | Yes | Yes in this implementation | Yes in this implementation | Yes in this implementation | `GEMINI_THINKING_LEVEL`, default `medium` |
| OpenCode | `qwen3.8-flash`; experiments also use `glm-5.3-flash` | OpenAI SDK against OpenCode gateway | `ChatOpenAI` against OpenCode gateway | Yes | Yes | Yes | Yes via gateway-specific/extra request forwarding | Not configured |

`null` in run configuration means the setting is not explicitly sent for that provider. This is
different from a provider using its own default value.

## OpenAI

### Official usage

- Responses API: <https://developers.openai.com/api/docs/api-reference/responses/create>
- Structured Outputs: <https://developers.openai.com/api/docs/guides/structured-outputs>
- Chat Completions: <https://platform.openai.com/docs/api-reference/chat/create>
- LangChain `ChatOpenAI`: <https://docs.langchain.com/oss/python/integrations/chat/openai>
- LangChain API reference: <https://reference.langchain.com/python/langchain-openai/chat_models/base/ChatOpenAI>

### Baseline

The baseline [app/services/open_ai_service.py](../app/services/open_ai_service.py) calls:

```python
client.responses.parse(
    model=settings.openai_model,
    max_output_tokens=min(settings.max_tokens, 16_384),
    top_p=settings.top_p,
    temperature=settings.temperature,
    text_format=BookClassifierResult,
)
```

This is a native structured-output request. `top_k` is not an official OpenAI Responses sampling
parameter and is not sent.

### LangChain agent

The agent [app/services/agent_service.py](../app/services/agent_service.py) constructs:

```python
ChatOpenAI(
    model="gpt-4.1-mini",
    max_tokens=min(settings.max_tokens, 16_384),
    temperature=settings.temperature,
    top_p=settings.top_p,
)
```

It does not set `use_responses_api`, so LangChain uses the Chat Completions-compatible route for
this implementation. LangChain documents `temperature`, `top_p`, and `max_tokens` as supported
initialization parameters. LangChain/OpenAI deprecate `max_tokens` in favor of
`max_completion_tokens`; LangChain converts `max_tokens` for supported API paths.

### Usage output

The direct SDK exposes `usage.input_tokens`, `usage.output_tokens`, and `usage.total_tokens`.
The repository converts these to `prompt_tokens`, `completion_tokens`, and `total_tokens`.

LangChain exposes standard usage as both `response_metadata["token_usage"]` and
`usage_metadata` containing `input_tokens`, `output_tokens`, and `total_tokens`.

## Anthropic

### Official usage

- Messages API: <https://platform.claude.com/docs/en/api/messages>
- Structured outputs: <https://platform.claude.com/docs/en/build-with-claude/structured-outputs>
- Model overview: <https://platform.claude.com/docs/en/about-claude/models/overview>
- LangChain `ChatAnthropic`: <https://docs.langchain.com/oss/python/integrations/chat/anthropic>
- LangChain API reference: <https://reference.langchain.com/python/langchain-anthropic/chat_models/ChatAnthropic>

### Baseline

The baseline [app/services/anthropic_ai_service.py](../app/services/anthropic_ai_service.py)
uses the Messages streaming API because the configured 24,000-token cap exceeds the SDK's
non-streaming time limit:

```python
from anthropic import transform_schema

with client.messages.stream(
    model=settings.claude_model,
    max_tokens=settings.max_tokens,
    tool_choice={"type": "none"},
    output_config={
        "format": {
            "type": "json_schema",
            "schema": transform_schema(BookClassifierResult),
        }
    },
) as stream:
    message = stream.get_final_message()
```

The SDK transforms the Pydantic schema for Anthropic's supported JSON Schema subset: object
schemas disallow additional properties, and unsupported numeric bounds are included in field
descriptions instead. `BookClassifierResult` validation still enforces the label and confidence
ranges after parsing. The shared schema used by other providers is unchanged. Claude Haiku 5.5
supports structured outputs according to Anthropic's
[model overview](https://platform.claude.com/docs/en/models/overview) and
[structured outputs documentation](https://platform.claude.com/docs/en/build-with-claude/structured-outputs).

### LangChain agent

The agent constructs `ChatAnthropic` with the same effective values:

```python
ChatAnthropic(
    model=settings.claude_model,
    max_tokens=settings.max_tokens,
)
```

Claude Haiku 5.5 deprecates `temperature` and directs clients to omit `temperature`, `top_p`, and
`top_k`. Both paths therefore use provider defaults, and their `run_config` values are `null`.
Both paths also omit `thinking` to use Haiku 5.5's default adaptive thinking at medium effort.

### Usage output

The Messages response reports `usage.input_tokens` and `usage.output_tokens`. The repository maps
these to `AnthropicUsage(input_tokens, output_tokens)`.

LangChain exposes usage metadata from the returned `AIMessage`.

## Google Gemini

### Official usage

- Gemini API text generation: <https://ai.google.dev/gemini-api/docs/text-generation>
- Generate content API: <https://aistudio.google.com/api-reference/generate-content>
- Structured output: <https://ai.google.dev/gemini-api/docs/structured-output>
- Thinking configuration: <https://ai.google.dev/gemini-api/docs/thinking>
- LangChain `ChatGoogleGenerativeAI`: <https://docs.langchain.com/oss/python/integrations/chat/google_generative_ai>
- LangChain API reference: <https://reference.langchain.com/python/langchain-google-genai/chat_models/ChatGoogleGenerativeAI>

### Baseline

The baseline [app/services/google_ai_service.py](../app/services/google_ai_service.py) calls the
Interactions API with:

```python
generation_config = {
    "max_output_tokens": settings.max_tokens,
    "temperature": settings.temperature,
    "top_p": settings.top_p,
    "top_k": settings.top_k,
    "thinking_summaries": "none",
    "tool_choice": "none",
}
```

It adds `thinking_level = GEMINI_THINKING_LEVEL` when configured. The default is `medium`.
The baseline sends a Pydantic JSON schema as `response_format` and reads `interaction.output_text`.

Official Gemini text-generation documentation warns that Gemini 4 and newer Gemini 3.6+ models
ignore custom `temperature`, `top_p`, and `top_k` values and return deprecation warning headers.
These settings are therefore model-sensitive. `gemini-3.5-flash-lite` should be live-verified
because it is older than the explicit 3.6+ restriction.

### LangChain agent

The agent constructs:

```python
ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    max_output_tokens=settings.max_tokens,
    temperature=settings.temperature,
    top_p=settings.top_p,
    top_k=settings.top_k,
    thinking_level=settings.gemini_thinking_level or None,
)
```

LangChain's integration exposes structured output and native tool calling, and translates usage
metadata to LangChain `AIMessage.usage_metadata`.

### Usage output

The Gemini usage object provides prompt, candidate, thought, tool-use, cached-content, and total
token counts where supported. The repository currently consumes:

- `total_input_tokens`
- `total_output_tokens`
- `total_tokens`
- `total_thought_tokens`
- input/output modality details

It maps them to `GoogleUsageMetadata(prompt_tokens, completion_tokens, total_tokens,
thoughts_tokens, prompt_tokens_details, completion_tokens_details)`.

## OpenCode

### Official usage

- OpenCode provider and gateway overview: <https://opencode.ai/docs/providers>
- OpenCode models and variants: <https://opencode.ai/docs/models>
- OpenCode Go: <https://opencode.ai/docs/console/go>
- Harness/gateway base URLs and session headers:
  <https://opencode.ai/docs/console/harnesses>
- OpenAI-compatible custom providers:
  <https://opencode.ai/docs/providers>

### Integration

The repository sends both baseline and agent traffic to:

```text
https://opencode.ai/inference/go/openai/v1
```

Official OpenCode documentation identifies this as the Go OpenAI Chat Completions gateway route.
For OpenAI-compatible chat traffic, it is reached with an OpenAI SDK or compatible client and
an `x-opencode-session` header.

The baseline [app/services/opencode_service.py](../app/services/opencode_service.py) uses:

```python
client.chat.completions.parse(
    model=model,
    max_tokens=settings.max_tokens,
    top_p=settings.top_p,
    extra_body={"top_k": settings.top_k},
    temperature=settings.temperature,
    response_format=BookClassifierResult,
)
```

The agent [app/services/agent_service.py](../app/services/agent_service.py) uses `ChatOpenAI`
with:

- `base_url=https://opencode.ai/inference/go/openai/v1`
- `max_tokens=settings.max_tokens`
- `temperature=settings.temperature`
- `top_p=settings.top_p`
- `extra_body={"top_k": settings.top_k}`

`top_k` is sent in the SDK-supported `extra_body` field because the OpenAI SDK's `create()` method
does not accept it as a direct keyword. LangChain also explicitly warns that it does not extract or
preserve provider-specific non-standard response fields. OpenCode's gateway should therefore be
tested for:

1. Whether `top_k` is accepted and forwarded to the selected model.
2. Whether unsupported sampling fields produce an API error or are ignored.
3. Whether usage fields use standard OpenAI `prompt_tokens`, `completion_tokens`, and
   `total_tokens`.

Official OpenCode documentation also confirms that provider/model `body`, `settings`, and
`headers` can merge custom fields, but these controls are package- and model-specific and may
be ignored or rejected.

### Usage output

The baseline reads standard OpenAI-compatible `completion.usage.prompt_tokens`,
`completion.usage.completion_tokens`, and `completion.usage.total_tokens`.

The repository maps these to `ChatCompletionUsage`, the same shape used for OpenAI.

## Run reproducibility

Every provider response records `RunConfig`, including:

- provider
- model
- effective max tokens
- top-k
- top-p
- temperature
- Gemini thinking level
- git commit and dirty state
- agent step budget and enabled tools

Run configuration is attached to the API response and Langfuse trace metadata. The notebook
prints the effective environment configuration before an experiment.

To confirm provider behavior:

1. Run one small baseline and agent request per provider.
2. Check the returned `run_config` against the request constructor arguments.
3. Check Langfuse generation metadata and usage fields.
4. Confirm the provider call does not return an unsupported-sampling warning or 400 response.
5. For OpenCode, inspect the live response and add a dedicated gateway test for `top_k`.
