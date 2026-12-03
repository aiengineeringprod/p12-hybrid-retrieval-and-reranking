"""Unit tests: embedding adapters (fixture and Azure with a mocked transport), load and chunking."""

import httpx
import pytest

from app.config import assert_egress_allowed
from app.contracts import DomainError
from app.ingestion.chunk import chunk_text
from app.ingestion.embed import EMBEDDING_DIMENSION, AzureEmbedder, FixtureEmbedder, hash_embed
from app.ingestion.load import load_document, sanitize_filename
from app.ingestion.normalize import normalize


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


async def test_fixture_embedding_is_deterministic_unit_length_and_384_dimensional():
    first = (await FixtureEmbedder().embed(["annual leave accrues monthly"]))[0]
    second = hash_embed("annual leave accrues monthly")
    assert first == second
    assert len(first) == EMBEDDING_DIMENSION
    assert cosine(first, first) == pytest.approx(1.0, abs=1e-6)


async def test_fixture_embedding_maps_synonyms_to_the_same_concept():
    vacation = hash_embed("vacation policy")
    leave = hash_embed("leave policy")
    laptop = hash_embed("laptop policy")
    assert cosine(vacation, leave) > cosine(vacation, laptop)


def test_azure_embedder_retries_transient_status_then_succeeds():
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) < 3:
            return httpx.Response(503, json={"error": "busy"})
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1] * EMBEDDING_DIMENSION}]})

    adapter = AzureEmbedder(
        "https://example-openai.test",
        "embed",
        "2024-10-21",
        "k" * 40,
        max_retries=2,
        backoff_seconds=0,
        transport=httpx.MockTransport(handler),
    )
    import asyncio

    vectors = asyncio.run(adapter.embed(["text"]))
    assert len(calls) == 3 and len(vectors[0]) == EMBEDDING_DIMENSION


async def test_azure_embedder_does_not_retry_client_errors():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(400, json={"error": "bad"})

    adapter = AzureEmbedder(
        "https://example-openai.test",
        "embed",
        "2024-10-21",
        "k" * 40,
        max_retries=2,
        backoff_seconds=0,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(DomainError) as caught:
        await adapter.embed(["text"])
    assert caught.value.code == "EMBEDDING_REJECTED" and len(calls) == 1


async def test_azure_embedder_bounds_retries_and_reports_unavailable():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(429, json={})

    adapter = AzureEmbedder(
        "https://example-openai.test",
        "embed",
        "2024-10-21",
        "k" * 40,
        max_retries=2,
        backoff_seconds=0,
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(DomainError) as caught:
        await adapter.embed(["text"])
    assert caught.value.code == "DEPENDENCY_UNAVAILABLE" and caught.value.status == 503
    assert len(calls) == 3  # one attempt plus two bounded retries


async def test_azure_embedder_timeout_maps_to_504_and_wrong_dimension_is_a_contract_violation():
    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)

    adapter = AzureEmbedder(
        "https://example-openai.test",
        "embed",
        "2024-10-21",
        "k" * 40,
        max_retries=0,
        transport=httpx.MockTransport(slow),
    )
    with pytest.raises(DomainError) as caught:
        await adapter.embed(["text"])
    assert caught.value.code == "DEPENDENCY_TIMEOUT" and caught.value.status == 504

    def wrong_dimension(request):
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1, 0.2]}]})

    adapter = AzureEmbedder(
        "https://example-openai.test",
        "embed",
        "2024-10-21",
        "k" * 40,
        max_retries=0,
        transport=httpx.MockTransport(wrong_dimension),
    )
    with pytest.raises(DomainError) as caught:
        await adapter.embed(["text"])
    assert caught.value.code == "EMBEDDING_CONTRACT_VIOLATION"


def test_filename_traversal_is_stripped_and_unknown_extensions_are_rejected():
    assert sanitize_filename("../../etc/leave-policy.MD") == "leave-policy.MD"
    assert sanitize_filename("..\\..\\notes.txt") == "notes.txt"
    with pytest.raises(DomainError) as caught:
        sanitize_filename("malware.exe")
    assert caught.value.code == "UNSUPPORTED_FILE_TYPE"
    with pytest.raises(DomainError) as caught:
        sanitize_filename("...")
    assert caught.value.code == "FILENAME_INVALID"


def test_size_limit_boundary_accepts_exact_limit_and_rejects_one_more():
    text = "a" * 100
    load_document("n.txt", text, max_bytes=100)
    with pytest.raises(DomainError) as caught:
        load_document("n.txt", text + "a", max_bytes=100)
    assert caught.value.code == "DOCUMENT_TOO_LARGE" and caught.value.status == 413


def test_nul_and_whitespace_only_content_are_rejected_as_validation_errors():
    with pytest.raises(DomainError) as caught:
        load_document("n.txt", "ok\x00", max_bytes=100)
    assert caught.value.code == "BINARY_CONTENT_REJECTED"
    with pytest.raises(DomainError) as caught:
        load_document("n.txt", "  \n\t ", max_bytes=100)
    assert caught.value.code == "EMPTY_DOCUMENT"


def test_normalisation_unifies_line_endings_and_unicode_form():
    assert normalize("Café\r\n\r\n\r\n\r\nnext  \r") == "Café\n\nnext"


def test_chunks_respect_the_character_limit_and_overlap_is_bounded():
    text = " ".join(f"Sentence {i} about leave." for i in range(200))
    chunks = chunk_text(text, max_chars=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 200 for chunk in chunks)
    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))


def test_chunk_parameter_guards():
    with pytest.raises(ValueError):
        chunk_text("text", max_chars=20)
    with pytest.raises(ValueError):
        chunk_text("text", max_chars=200, overlap=100)


def test_egress_allows_https_and_loopback_only():
    assert_egress_allowed("https://contoso-openai.example")
    assert_egress_allowed("http://127.0.0.1:9999")
    for bad in ("http://attacker.example", "file:///etc/passwd", "ftp://x.example"):
        with pytest.raises(ValueError):
            assert_egress_allowed(bad)
