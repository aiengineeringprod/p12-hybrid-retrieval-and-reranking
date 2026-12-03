"""Reranker contract and the validation gate every reranker output must pass.

A reranker proposes scores. It is never trusted to choose which candidates exist,
their order, or their count: validate_proposal rejects anything that is not exactly
one finite score in [0, 1] per candidate key we sent. A rejected proposal falls back
to fusion order and is reported as degraded, never as success.
"""

import math
from typing import Protocol


class RerankRejected(Exception):
    """The reranker answered, but the answer failed validation."""


class RerankUnavailable(Exception):
    """The reranker could not be reached or returned a transport-level error."""


class Reranker(Protocol):
    name: str

    async def score(self, query: str, passages: list[tuple[str, str]]) -> dict[str, float]:
        """Return a proposal mapping each passage key to a score. Not yet validated."""
        ...


def validate_proposal(keys: list[str], proposal: object) -> dict[str, float]:
    if not isinstance(proposal, dict):
        raise RerankRejected("proposal is not an object")
    if len(keys) != len(set(keys)):
        raise RerankRejected("candidate keys are not unique")
    if set(proposal) != set(keys):
        raise RerankRejected("proposal must score exactly the candidates sent")
    cleaned: dict[str, float] = {}
    for key in keys:
        value = proposal[key]
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise RerankRejected("score is not a number")
        number = float(value)
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise RerankRejected("score is outside [0, 1]")
        cleaned[key] = number
    return cleaned
