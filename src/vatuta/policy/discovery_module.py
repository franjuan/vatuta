"""Composable DSPy module for bounded JSONata evidence discovery."""

from typing import Any, Callable

import dspy

from vatuta.policy.signatures.evidence_discovery import EvidenceDiscoverySignature


class EvidenceDiscoveryModule(dspy.Module):
    """Runs bounded JSONata discovery queries against an injectable observation executor."""

    def __init__(self, query_executor: Callable[[str], str], max_queries: int = 5) -> None:
        """Initialize the discovery predictor and bounded query executor."""
        super().__init__()
        self.step = dspy.Predict(EvidenceDiscoverySignature)
        self._execute = query_executor
        self._max_queries = max_queries

    def forward(
        self,
        rule: dict[str, Any],
        available_evidence: list[dict[str, str]],
        available_parameters: list[str],
    ) -> dspy.Prediction:
        """Execute up to `max_queries` discovery steps and return accumulated observations."""
        observations: list[dict[str, Any]] = []
        queries: list[str] = []
        done = False
        for _ in range(self._max_queries):
            pred = self.step(
                rule=rule,
                available_evidence=available_evidence,
                available_parameters=available_parameters,
                observations=observations,
            )
            if getattr(pred, "done", False) is True:
                done = True
                break
            query = getattr(pred, "query", "")
            if not isinstance(query, str) or not query.strip():
                observations.append({"query": str(query), "result": "error: empty discovery query"})
                break
            queries.append(query)
            observations.append({"query": query, "result": self._execute(query)})
        return dspy.Prediction(done=done, queries=queries, observations=observations)
