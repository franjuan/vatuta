"""Policy configuration section (`policy:` in `config/vatuta.yaml`)."""

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class PolicyConfig(BaseModel):
    """Defaults and limits for the policy validation engine."""

    model_config = ConfigDict(extra="forbid")

    controls_directory: Optional[str] = Field(
        default=None,
        description="Root of the nested `<id>.yaml` tree (defaults to workspace `.vatuta/controls` or XDG data).",
    )
    trace_directory: Optional[str] = Field(
        default=None,
        description="Root of sanitized invocation traces (defaults to workspace `.vatuta/traces` or XDG state).",
    )
    creation_backend: Optional[str] = Field(default=None, description="LLM backend for creation (default: generator).")
    evaluation_backend: Optional[str] = Field(
        default=None, description="LLM backend for evaluation and guided checks (default: generator)."
    )
    trial_attempts: int = Field(default=1, ge=0, description="Default live trial attempts at creation.")
    authoring_max_retries: int = Field(
        default=2,
        ge=0,
        description="Max stage-local compiler and test self-repair retries per authoring signature.",
    )
    discovery_max_queries: int = Field(default=5, ge=0, description="Max JSONata discovery queries per rule.")
    discovery_max_output_bytes: int = Field(default=4096, gt=0, description="Max bytes per discovery output.")
    check_max_filter_queries: int = Field(default=3, gt=0, description="Max guided-check filter queries.")
    check_max_output_bytes: int = Field(default=4096, gt=0, description="Max bytes per guided-check query output.")
    evidence_tools: dict[str, list[str]] = Field(
        default_factory=dict, description="Exact names of read-only evidence commands, grouped by MCP server."
    )
    redact_prompt_samples: bool = Field(
        default=True,
        description="Redact sensitive prompt and response samples in invocation traces.",
    )
    compiled_prompts_dir: Optional[str] = Field(
        default=None,
        description="Optional override directory for compiled DSPy prompt artifacts (defaults to built-in).",
    )
    capture_eval_dir: Optional[str] = Field(
        default=None,
        description="Optional directory for sanitized offline evaluation snapshots (disabled by default).",
    )
