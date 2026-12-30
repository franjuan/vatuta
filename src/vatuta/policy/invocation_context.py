"""Per-call invocation context: unique ID and stage records (kept outside public requests)."""

import logging
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from typing import Any, Callable, Iterator, Literal, Optional

from vatuta.policy.models.error_detail import ErrorDetail
from vatuta.policy.models.trace_stage import TraceStage

logger = logging.getLogger(__name__)

PROMPT_REDACTION: ContextVar[bool] = ContextVar("policy_prompt_redaction", default=True)
COMPILED_PROMPTS_DIR: ContextVar[Optional[str]] = ContextVar("policy_compiled_prompts_dir", default=None)

StageListener = Callable[["InvocationContext", TraceStage, Literal["start", "finish"]], None]


class InvocationContext:
    """Carries the invocation ID and ordered stage records for one operation."""

    def __init__(
        self,
        invocation_id: Optional[str] = None,
        operation: Literal["construction", "execution"] = "execution",
        on_stage_change: Optional[StageListener] = None,
    ):
        """Create a context, allocating a unique ID when none is supplied.

        Args:
            invocation_id (Optional[str]): Existing ID to reuse (delegating callers).
            operation (Literal["construction", "execution"]): Trace kind written for this invocation.
            on_stage_change (Optional[StageListener]): Optional listener notified on stage start and finish.
        """
        self.invocation_id = invocation_id or uuid.uuid4().hex
        self.operation: Literal["construction", "execution"] = operation
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.stages: list[TraceStage] = []
        self.global_errors: list[ErrorDetail] = []
        self.redact_prompt_samples: bool = True
        self.compiled_prompts_dir: Optional[str] = None
        self.capture_eval_dir: Optional[str] = None
        self._listeners: list[StageListener] = [on_stage_change] if on_stage_change is not None else []

    def add_stage_listener(self, listener: StageListener) -> None:
        """Register a listener notified on each stage start and finish if not already registered."""
        if listener not in self._listeners:
            self._listeners.append(listener)

    def _notify(self, record: TraceStage, event: Literal["start", "finish"]) -> None:
        for listener in list(self._listeners):
            listener(self, record, event)

    @contextmanager
    def stage(self, name: str, stage_input: Any = None) -> Iterator[TraceStage]:
        """Record a stage; its `output`, `errors`, and `llm_calls` can be filled inside the block.

        Args:
            name (str): Stage name.
            stage_input (Any): Sanitizable stage input.

        Yields:
            TraceStage: The mutable stage record (appended even when the block raises).
        """
        record = TraceStage(
            name=name,
            status="running",
            started_at=datetime.now(timezone.utc).isoformat(),
            duration_ms=0.0,
            input=stage_input,
        )
        started = time.perf_counter()
        self.stages.append(record)
        logger.info("Stage %s started (invocation=%s)", name, self.invocation_id)
        self._notify(record, "start")
        token = PROMPT_REDACTION.set(self.redact_prompt_samples)
        prompts_token = COMPILED_PROMPTS_DIR.set(self.compiled_prompts_dir)
        try:
            yield record
        except Exception as exc:
            record.status = "error"
            record.errors.append({"code": type(exc).__name__, "message": "Stage failed."})
            raise
        finally:
            COMPILED_PROMPTS_DIR.reset(prompts_token)
            PROMPT_REDACTION.reset(token)
            record.duration_ms = round((time.perf_counter() - started) * 1000, 3)
            record.status = "error" if record.errors else "ok"
            logger.info(
                "Stage %s finished: %s (%.1fms, invocation=%s)",
                name,
                record.status,
                record.duration_ms,
                self.invocation_id,
            )
            self._notify(record, "finish")

    def attach_call_validation(
        self,
        call_id: Optional[str],
        passed: bool,
        error_code: Optional[str] = None,
        detail: Optional[str] = None,
    ) -> None:
        """Attach downstream validation outcome to the matching `llm_calls` record."""
        if not call_id:
            return
        outcome: dict[str, Any] = {"passed": passed}
        if error_code is not None:
            outcome["error_code"] = error_code
        if detail is not None:
            outcome["detail"] = detail
        for stage in reversed(self.stages):
            for entry in reversed(stage.llm_calls):
                if entry.get("call_id") == call_id:
                    entry["validation"] = outcome
                    return
