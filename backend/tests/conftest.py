"""Shared fixtures. Integration tests need TEST_DATABASE_URL pointing at an isolated database named p12_test*."""

import os

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

# One in-process exporter for the whole session, so tests can query emitted spans.
SPAN_EXPORTER = InMemorySpanExporter()
_provider = TracerProvider()
_provider.add_span_processor(SimpleSpanProcessor(SPAN_EXPORTER))
trace.set_tracer_provider(_provider)


@pytest.fixture
def spans():
    SPAN_EXPORTER.clear()
    return SPAN_EXPORTER


@pytest.fixture
def database_url() -> str:
    url = os.environ.get("TEST_DATABASE_URL", "")
    if not url or not url.rsplit("/", 1)[-1].startswith("p12_test"):
        pytest.fail("Set TEST_DATABASE_URL to an isolated PostgreSQL database named p12_test*")
    return url
