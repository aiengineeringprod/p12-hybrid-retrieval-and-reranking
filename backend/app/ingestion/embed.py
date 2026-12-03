"""Embedding adapters: Azure OpenAI REST, or a deterministic offline fixture.

The fixture is a signed feature-hashing model over concept-mapped unigrams and
bigrams (see app/lexicon.py). It is reproducible across processes (SHA-256, not
Python's randomized hash()), so tests and offline demos are stable. It is not a
learned semantic model.

Azure retries are bounded and only for transient statuses. Embedding is a pure
function of its input, so repeating a timed-out call is safe; storage happens later,
in one transaction.
"""

import asyncio
import hashlib
import math
from typing import Protocol

import httpx

from ..contracts import DomainError
from ..lexicon import tokens

EMBEDDING_DIMENSION = 384
RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})


class Embedder(Protocol):
    name: str
    dimension: int

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


def hash_embed(text: str, dimension: int = EMBEDDING_DIMENSION) -> list[float]:
    toks = tokens(text)
    features = toks + [f"{a} {b}" for a, b in zip(toks, toks[1:], strict=False)]
    vector = [0.0] * dimension
    for feature in features:
        digest = hashlib.sha256(feature.encode()).digest()
        index = int.from_bytes(digest[:4], "big") % dimension
        vector[index] += 1.0 if digest[4] & 1 else -1.0
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        vector[0] = 1.0  # deterministic non-zero vector; cosine distance is undefined for zero
        return vector
    return [value / norm for value in vector]


class FixtureEmbedder:
    name = "fixture-concept-hash-384"
    dimension = EMBEDDING_DIMENSION

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [hash_embed(text, self.dimension) for text in texts]


class AzureEmbedder:
    """Calls the Azure OpenAI embeddings REST API. Uses api-key, or managed identity."""

    dimension = EMBEDDING_DIMENSION

    def __init__(
        self,
        endpoint: str,
        deployment: str,
        api_version: str,
        api_key: str = "",
        *,
        max_retries: int = 2,
        timeout_seconds: float = 10.0,
        backoff_seconds: float = 0.5,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.name = f"azure-openai:{deployment}"
        self.url = f"{endpoint.rstrip('/')}/openai/deployments/{deployment}/embeddings"
        self.api_version = api_version
        self.api_key = api_key or ""
        self.max_retries = max_retries
        self.backoff_seconds = backoff_seconds
        self._client = httpx.AsyncClient(timeout=timeout_seconds, transport=transport)
        self._credential = None

    async def _headers(self) -> dict[str, str]:
        if self.api_key:
            return {"api-key": self.api_key}
        if self._credential is None:
            from azure.identity import DefaultAzureCredential

            self._credential = DefaultAzureCredential()
        token = await asyncio.to_thread(self._credential.get_token, "https://cognitiveservices.azure.com/.default")
        return {"Authorization": f"Bearer {token.token}"}

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        body = {"input": texts, "dimensions": self.dimension}
        failure: DomainError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = await self._client.post(
                    self.url,
                    params={"api-version": self.api_version},
                    json=body,
                    headers=await self._headers(),
                )
            except httpx.TimeoutException as exc:
                failure = DomainError(504, "DEPENDENCY_TIMEOUT", "Embedding request timed out")
                failure.__cause__ = exc
            except httpx.TransportError as exc:
                failure = DomainError(503, "DEPENDENCY_UNAVAILABLE", "Embedding endpoint unreachable")
                failure.__cause__ = exc
            else:
                if response.status_code == 200:
                    return self._vectors(response.json(), len(texts))
                if response.status_code not in RETRYABLE_STATUS:
                    raise DomainError(
                        502,
                        "EMBEDDING_REJECTED",
                        f"Embedding service rejected the request with HTTP {response.status_code}",
                    )
                failure = DomainError(
                    503, "DEPENDENCY_UNAVAILABLE", f"Embedding service returned HTTP {response.status_code}"
                )
            if attempt == self.max_retries:
                raise failure
            await asyncio.sleep(min(self.backoff_seconds * (2**attempt), 4.0))
        raise AssertionError("unreachable")  # pragma: no cover

    def _vectors(self, payload: dict, expected: int) -> list[list[float]]:
        rows = sorted(payload.get("data", []), key=lambda row: row.get("index", 0))
        vectors = [row.get("embedding") for row in rows]
        if len(vectors) != expected or any(not isinstance(v, list) or len(v) != self.dimension for v in vectors):
            raise DomainError(
                502, "EMBEDDING_CONTRACT_VIOLATION", f"Expected {expected} vectors of dimension {self.dimension}"
            )
        return [[float(x) for x in v] for v in vectors]

    async def aclose(self) -> None:
        await self._client.aclose()
