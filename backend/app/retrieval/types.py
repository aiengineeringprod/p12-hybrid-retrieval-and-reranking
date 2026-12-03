"""Candidate type shared by the retrievers, fusion and reranking."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Candidate:
    document_id: str
    filename: str
    chunk_index: int
    classification: str
    content: str
    score: float  # retriever-native score: cosine similarity or ts_rank_cd

    @property
    def key(self) -> str:
        return f"{self.document_id}:{self.chunk_index}"
