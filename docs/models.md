# LLM Model Configuration and Provider Abstraction

Vatuta features a provider-independent language model abstraction built on [LiteLLM](https://litellm.ai/)
and [DSPy](https://github.com/stanfordnlp/dspy). This architecture decouples the assistant's reasoning
and generation capabilities from specific model vendors, allowing seamless switching across LLM providers
via configuration without code modifications.

---

## Architecture Overview

Vatuta's LLM subsystem consists of three core components:

1. **Centralized Provider Manager (`LLMProviderManager`)**:
   Responsible for backend instantiation, validation, caching, and mapping calls to `dspy.LM` from the shared top-level
   `llm_backends` registry.
2. **Role-Based Pipeline Routing**:
   Decouples Policy Checker authoring (`policy.creation_backend`) and evaluation (`policy.evaluation_backend`), as well
   as optional RAG query routing (`rag.router_backend`) and answer synthesis (`rag.generator_backend`), enabling
   independent cost, latency, and reasoning tuning per stage.
3. **Telemetry & Observability Callback (`VatutaMetricsLogger`)**:
   Standardized Prometheus metrics for invocation latency, prompt/completion token consumption, and call
   status across all providers.

```mermaid
graph TD
    YAML["config/vatuta.yaml / ~/.config/vatuta/config.yaml<br>(top-level llm_backends)"] --> PM["LLMProviderManager"]
    PM -->|validate_backends| PF["Selective Pre-Flight Validation"]
    PM -->|get_dspy_lm role=creation/evaluation| PLM["dspy.LM (Policy Checker)"]
    PM -->|get_dspy_lm role=router/generator| RLM["dspy.LM (Optional RAG)"]
    PLM --> PC["PolicyService"]
    RLM --> AG["RAG Agent"]
    PM -.->|VatutaMetricsLogger| PROM["Prometheus Metrics"]
```

---

## Configuration Schema

Backends are defined once in the shared top-level `llm_backends` section of `~/.config/vatuta/config.yaml` (or
repo-local `config/vatuta.yaml`), and referenced by role under `policy` and (optionally) `rag`. Legacy
`rag.llm_backends` configurations remain supported for backwards compatibility:

```yaml
# Shared LLM backend registry
llm_backends:
  gemini_flash:
    model: "gemini/gemini-3.8-flash"
    max_tokens: 1024
  gemini_pro:
    model: "gemini/gemini-3.1-pro-preview"
    max_tokens: 4096

# Policy Checker role bindings
policy:
  creation_backend: "gemini_pro"
  evaluation_backend: "gemini_flash"

# Optional RAG role bindings (vatuta[rag] only)
rag:
  router_backend: "gemini_flash"
  generator_backend: "gemini_pro"
```

### Backend Configuration Parameters

| Parameter | Type | Required | Default | Description |
| :--- | :--- | :--- | :--- | :--- |
| `model` | `str` | Yes | - | Provider/model string in `provider/model_name` format |
| `temperature` | `float` | No | unset | Optional sampling temperature between `0.0` and `2.0`; omit it for Gemini 3.6+ (deprecated, ignored) |
| `max_tokens` | `int` | No | `2048` | Maximum output tokens (must be > 0) |
| `api_base` | `str` | No | `None` | Custom API base URL (useful for local or self-hosted models) |
| `top_p` | `float` | No | `None` | Nucleus sampling parameter between `0.0` and `1.0` |
| `extra_kwargs` | `dict` | No | `{}` | Additional provider-specific parameters passed directly to LiteLLM |

### Model Naming Convention

Model identifiers MUST strictly follow the standard LiteLLM format: `<provider>/<model_name>`.

Examples:

- **Google Gemini**: `google/gemini-2.5-flash`, `google/gemini-2.5-pro`
- **OpenAI**: `openai/gpt-4o-mini`, `openai/gpt-4o`
- **Anthropic**: `anthropic/claude-3-5-sonnet-20241022`, `anthropic/claude-3-5-haiku-20241022`
- **Ollama / Local**: `ollama/llama3.2`, `ollama/mistral`

---

## Role-Based Assignment

### Policy Checker Roles (`policy`)

- **Creation Backend (`policy.creation_backend`)**: Executes the 11-stage DSPy authoring and self-repair pipeline
  (`vatuta policy create`). Recommended: reasoning-focused models (e.g., `gemini/gemini-3.1-pro-preview`).
- **Evaluation Backend (`policy.evaluation_backend`)**: Executes guided 2-step `vatuta policy check` selection/parameter
  extraction and correlated semantic criteria (`mode: llm`). Recommended: fast, low-latency models (e.g.,
  `gemini/gemini-3.8-flash`).

### Optional RAG Roles (`rag`)

- **Router Backend (`rag.router_backend`)**: Interprets user intent, applies metadata filters (dates, sources), and
  drives ReAct tool routing.
- **Generator Backend (`rag.generator_backend`)**: Synthesizes retrieved chunks into the final response.

All roles can reference the same backend key in `llm_backends` when a single model is preferred.

---

## Startup Pre-Flight Checks

During startup, Vatuta automatically executes broad, non-intrusive pre-flight checks:

1. **Syntax Validation**: Verifies that all configured backend models follow the `provider/model` pattern.
2. **Dynamic Credential Verification**: Inspects environment variables dynamically using LiteLLM's
   built-in validation (`litellm.validate_environment(model)`) without sending remote network pings.

If credentials are missing or model configurations are invalid:

- Vatuta halts immediately without executing queries.
- A user-friendly Rich error panel displays actionable instructions.
- The process terminates cleanly with exit code `1`.

### Required Environment Variables by Provider

- **Google Gemini**: `GEMINI_API_KEY`
- **OpenAI**: `OPENAI_API_KEY`
- **Anthropic**: `ANTHROPIC_API_KEY`

---

## Telemetry and Metrics

Vatuta automatically instruments all LLM invocations using Prometheus:

| Metric Name | Type | Labels | Description |
| :--- | :--- | :--- | :--- |
| `vatuta_llm_call_latency_seconds` | Histogram | `provider`, `role`, `model`, `status` | Call duration in seconds |
| `vatuta_llm_tokens_total` | Counter | `provider`, `role`, `model`, `token_type` | Tokens (`prompt`, `completion`) |
| `vatuta_llm_calls_total` | Counter | `provider`, `role`, `model`, `status` | Total call count (`success`, `failure`) |

Metrics are recorded asynchronously with minimal overhead (< 5ms per call). For Policy Checker per-signature DSPy
metrics (`policy_llm_calls_total`, `policy_llm_duration_seconds`, `policy_llm_tokens_total`), see
[docs/observability.md](observability.md#policy-engine--dspy-signature-metrics). For offline GEPA optimization,
`LLMProviderManager` supplies `task_lm` and `reflection_lm` without forcing `temperature` on Gemini 3.6+ models.
