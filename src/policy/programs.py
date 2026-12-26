"""Registry for compiled DSPy policy predictors with deterministic baseline fallback."""

import hashlib
import logging
from pathlib import Path
from typing import Any, Optional

import dspy

logger = logging.getLogger(__name__)

DEFAULT_COMPILED_DIR = Path(__file__).resolve().parent / "compiled"


class PolicyProgramRegistry:
    """Loads and caches compiled DSPy predictors by directory and signature name."""

    def __init__(self, default_dir: Path = DEFAULT_COMPILED_DIR) -> None:
        """Initialize the registry with a default compiled-prompts directory."""
        self._default_dir = default_dir
        self._cache: dict[tuple[str, str], tuple[Any, str, int]] = {}

    def resolve(self, signature: type[dspy.Signature], prompts_dir: Optional[str] = None) -> tuple[Any, str, int]:
        """Return `(predictor, prompt_version, demo_count)` for `signature`.

        Falls back to a fresh `dspy.Predict(signature)` with version `"baseline"` when no
        compiled artifact exists in the active directory.
        """
        root = Path(prompts_dir) if prompts_dir is not None else self._default_dir
        cache_key = (str(root), signature.__name__)
        if cache_key in self._cache:
            return self._cache[cache_key]

        artifact = root / f"{signature.__name__}.json"
        if not artifact.is_file():
            entry = (dspy.Predict(signature), "baseline", 0)
            self._cache[cache_key] = entry
            return entry

        predictor = dspy.Predict(signature)
        predictor.load(str(artifact))
        digest = hashlib.sha256(artifact.read_bytes()).hexdigest()[:12]
        demo_count = len(getattr(predictor, "demos", None) or [])
        version = f"compiled:{digest}"
        logger.info("Loaded compiled DSPy program for %s (%s, demos=%d)", signature.__name__, version, demo_count)
        entry = (predictor, version, demo_count)
        self._cache[cache_key] = entry
        return entry

    def clear(self) -> None:
        """Clear cached predictors (primarily for tests)."""
        self._cache.clear()
