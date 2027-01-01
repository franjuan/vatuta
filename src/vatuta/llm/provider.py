"""Centralized provider-independent LLM manager for Vatuta."""

import logging
import os
from collections.abc import Mapping
from typing import Any, Dict, Optional, Tuple, Union

import dspy
import litellm

from vatuta.llm.errors import LLMConfigurationError
from vatuta.metrics.llm_metrics import VatutaMetricsLogger
from vatuta.models.config import LLMBackendConfig, RagConfig

logger = logging.getLogger(__name__)


class LLMProviderManager:
    """Manages lifecycle, validation, and instantiation of LLM backends."""

    def __init__(self, config: Union[RagConfig, Mapping[str, LLMBackendConfig]]) -> None:
        """Initialize provider manager with LLM backend definitions.

        Args:
            config: Validated `llm_backends` mapping or `RagConfig` containing `llm_backends`.
        """
        self.llm_backends: dict[str, LLMBackendConfig] = (
            dict(config.llm_backends) if isinstance(config, RagConfig) else dict(config)
        )
        self._cached_lms: Dict[Tuple[str, str], dspy.LM] = {}
        self._setup_metrics_callback()

    def _setup_metrics_callback(self) -> None:
        """Register VatutaMetricsLogger callback with LiteLLM if not present."""
        try:
            callbacks = getattr(litellm, "callbacks", None)
            if callbacks is not None:
                if not any(isinstance(cb, VatutaMetricsLogger) for cb in callbacks):
                    callbacks.append(VatutaMetricsLogger())
        except Exception as e:
            logger.debug("Could not attach VatutaMetricsLogger to litellm: %s", e)

    def validate_backends(
        self, backend_name: Optional[str] = None, diagnostics_logger: Optional[logging.Logger] = None
    ) -> None:
        """Execute broad, non-intrusive pre-flight validation on configured backends.

        Validates:
        1. Model format conforms to 'provider/model_name' without making network calls.
        2. Required provider environment variables are present via dynamic LiteLLM inspection
           (`litellm.validate_environment(model)`) without hardcoding provider or variable names.

        Does NOT make active network probes, ping calls, or test completion prompts.

        Args:
            backend_name: Validate only this backend, or all configured backends when omitted.
            diagnostics_logger: Optional logger for backend validation status messages.

        Raises:
            LLMConfigurationError: If any backend has invalid configuration or missing credentials.
        """
        if backend_name is not None and backend_name not in self.llm_backends:
            raise LLMConfigurationError(f"Backend '{backend_name}' not found in llm_backends.")
        selected_backend = backend_name
        backends = self.llm_backends.items()
        for backend_name, backend_conf in backends:
            if backend_name != selected_backend and selected_backend is not None:
                continue
            model = backend_conf.model
            if "/" not in model:
                raise LLMConfigurationError(
                    f"Model identifier '{model}' in backend '{backend_name}' must follow 'provider/model' format."
                )

            empty_env_keys = [k for k, v in os.environ.items() if not v.strip()]
            for k in empty_env_keys:
                del os.environ[k]
            try:
                validation = litellm.validate_environment(model=model)
            except Exception as e:
                raise LLMConfigurationError(
                    f"LiteLLM environment validation failed for model '{model}': {e}",
                    original_exception=e,
                ) from e
            finally:
                for k in empty_env_keys:
                    os.environ[k] = ""

            if not validation.get("keys_in_environment", False):
                missing = ", ".join(validation.get("missing_keys", []))
                raise LLMConfigurationError(
                    f"Missing required environment credentials for model '{model}' "
                    f"in backend '{backend_name}'. Missing keys: {missing}"
                )

            (diagnostics_logger or logger).info("Validated LLM backend '%s' with model '%s'", backend_name, model)

    def get_dspy_lm(
        self, backend_name: str, role: str = "general", diagnostics_logger: Optional[logging.Logger] = None
    ) -> dspy.LM:
        """Instantiate or return cached DSPy language model instance.

        Args:
            backend_name: Key of backend in config.llm_backends.
            role: Pipeline role label ('router', 'generator', etc.) for telemetry.
            diagnostics_logger: Optional logger for model initialization diagnostics.

        Returns:
            Configured dspy.LM instance.

        Raises:
            LLMConfigurationError: If backend_name is not configured.
        """
        if backend_name not in self.llm_backends:
            available = ", ".join(self.llm_backends.keys())
            raise LLMConfigurationError(
                f"Backend '{backend_name}' not found in llm_backends. Configured backends: {available}"
            )

        cache_key = (backend_name, role)
        if cache_key in self._cached_lms:
            return self._cached_lms[cache_key]

        backend_conf = self.llm_backends[backend_name]
        kwargs: Dict[str, Any] = dict(backend_conf.extra_kwargs)

        # The role is not forwarded as request `metadata`: the Gemini API rejects that field as unknown.
        if backend_conf.api_base:
            kwargs["api_base"] = backend_conf.api_base
        if backend_conf.top_p is not None:
            kwargs["top_p"] = backend_conf.top_p
        if backend_conf.temperature is not None:
            kwargs["temperature"] = backend_conf.temperature

        (diagnostics_logger or logger).info(
            "Instantiating dspy.LM for backend '%s' (role='%s', model='%s')",
            backend_name,
            role,
            backend_conf.model,
        )

        lm = dspy.LM(
            model=backend_conf.model,
            max_tokens=backend_conf.max_tokens,
            **kwargs,
        )
        self._cached_lms[cache_key] = lm
        return lm
