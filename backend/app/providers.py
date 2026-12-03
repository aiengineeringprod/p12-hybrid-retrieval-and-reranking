from .config import Settings
from .ingestion.embed import AzureEmbedder, Embedder, FixtureEmbedder
from .rerankers.azure_llm import AzureChatReranker
from .rerankers.base import Reranker
from .rerankers.fixture import FixtureReranker


def build_embedder(settings: Settings) -> Embedder:
    if settings.provider == "azure":
        return AzureEmbedder(
            settings.azure_endpoint,
            settings.azure_embedding_deployment,
            settings.azure_api_version,
            settings.azure_api_key,
            max_retries=settings.embedding_max_retries,
        )
    return FixtureEmbedder()


def build_reranker(settings: Settings) -> Reranker | None:
    if settings.reranker_provider == "none":
        return None
    if settings.reranker_provider == "azure-llm":
        return AzureChatReranker(
            settings.azure_endpoint,
            settings.azure_chat_deployment,
            settings.azure_api_version,
            settings.azure_api_key,
            max_retries=settings.reranker_max_retries,
            timeout_seconds=settings.rerank_timeout_seconds,
        )
    return FixtureReranker()
