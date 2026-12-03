import json
import os
from dataclasses import dataclass, field
from urllib.parse import urlparse

from .contracts import POLICY_VERSION, Principal

RERANKER_PROVIDERS = frozenset({"fixture", "azure-llm", "none"})
MODEL_PROVIDERS = frozenset({"fixture", "azure"})


def assert_egress_allowed(endpoint: str) -> None:
    """Egress is restricted to HTTPS Azure endpoints, plus loopback for local tests."""
    parsed = urlparse(endpoint)
    if parsed.scheme == "https" and parsed.hostname:
        return
    if parsed.scheme == "http" and parsed.hostname in {"127.0.0.1", "localhost"}:
        return
    raise ValueError("Azure endpoint must be an https URL (or loopback http for tests)")


@dataclass(frozen=True)
class Settings:
    """Process configuration. Secrets come from the environment, never from source."""

    database_url: str
    auth_keys: dict[str, Principal]
    provider: str = "fixture"
    reranker_provider: str = "fixture"
    azure_endpoint: str = ""
    azure_embedding_deployment: str = ""
    azure_chat_deployment: str = ""
    azure_api_version: str = "2024-10-21"
    azure_api_key: str = field(default="", repr=False)
    policy_version: str = POLICY_VERSION
    max_document_bytes: int = 256 * 1024
    chunk_max_chars: int = 800
    chunk_overlap_chars: int = 120
    embedding_max_retries: int = 2
    reranker_max_retries: int = 1
    # Deadlines and budgets. A request may ask for less than the policy maximum, never more.
    search_deadline_seconds: float = 2.0
    ingest_deadline_seconds: float = 5.0
    rerank_timeout_seconds: float = 1.5
    max_concurrent_searches: int = 8
    rrf_k: int = 60

    @classmethod
    def from_env(cls) -> "Settings":
        keys = json.loads(os.environ["AUTH_KEYS"])
        if not isinstance(keys, dict) or not keys:
            raise ValueError("AUTH_KEYS must be a non-empty object")
        if any(len(key) < 32 or key.startswith("replace-") for key in keys):
            raise ValueError("Every API key must be random and at least 32 characters")
        provider = os.getenv("MODEL_PROVIDER", "fixture")
        if provider not in MODEL_PROVIDERS:
            raise ValueError("MODEL_PROVIDER must be fixture or azure")
        reranker = os.getenv("RERANKER_PROVIDER", "fixture")
        if reranker not in RERANKER_PROVIDERS:
            raise ValueError("RERANKER_PROVIDER must be fixture, azure-llm or none")
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "")
        if provider == "azure" and not (endpoint and os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")):
            raise ValueError("Azure provider requires endpoint and embedding deployment")
        if reranker == "azure-llm" and not (endpoint and os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT")):
            raise ValueError("RERANKER_PROVIDER=azure-llm requires endpoint and chat deployment")
        if endpoint:
            assert_egress_allowed(endpoint)
        return cls(
            database_url=os.environ["DATABASE_URL"],
            auth_keys={key: Principal.model_validate(value) for key, value in keys.items()},
            provider=provider,
            reranker_provider=reranker,
            azure_endpoint=endpoint,
            azure_embedding_deployment=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", ""),
            azure_chat_deployment=os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", ""),
            azure_api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
            azure_api_key=os.getenv("AZURE_OPENAI_API_KEY", ""),
            search_deadline_seconds=float(os.getenv("SEARCH_DEADLINE_SECONDS", "2.0")),
            rerank_timeout_seconds=float(os.getenv("RERANK_TIMEOUT_SECONDS", "1.5")),
        )
