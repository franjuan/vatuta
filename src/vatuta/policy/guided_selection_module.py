"""Composable DSPy module for bounded guided rule selection."""

from typing import Any, Callable

import dspy

from vatuta.policy.signatures.policy_check_rule_selection import PolicyCheckRuleSelectionSignature


class GuidedRuleSelectionModule(dspy.Module):
    """Runs bounded control-query iterations against an injectable catalog executor."""

    def __init__(self, query_executor: Callable[[dict[str, Any]], dict[str, Any]], max_queries: int = 3) -> None:
        """Initialize the selection predictor and bounded query executor."""
        super().__init__()
        self.decide = dspy.Predict(PolicyCheckRuleSelectionSignature)
        self._execute = query_executor
        self._max_queries = max_queries

    def forward(self, prompt: str) -> dspy.Prediction:
        """Iterate up to `max_queries` + confirmation and return selected controls."""
        observations: list[dict[str, Any]] = []
        queries: list[dict[str, Any]] = []
        for step in range(self._max_queries + 1):
            pred = self.decide(prompt=prompt, observations=observations)
            if getattr(pred, "done", False) is True:
                return dspy.Prediction(
                    done=True,
                    selected_controls=getattr(pred, "selected_controls", []),
                    queries=queries,
                    observations=observations,
                )
            if step == self._max_queries:
                break
            raw_query = getattr(pred, "query", {})
            query = raw_query if isinstance(raw_query, dict) else {}
            queries.append(query)
            observations.append(self._execute(query))
        return dspy.Prediction(done=False, selected_controls=[], queries=queries, observations=observations)
