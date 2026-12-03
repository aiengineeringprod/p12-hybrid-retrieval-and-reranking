"""Tracing and Prometheus metrics. Spans carry stage names and counts, never query or document text."""

import os

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from prometheus_client import Counter, Histogram

SERVICE = "p12-hybrid-retrieval"
tracer = trace.get_tracer(SERVICE, "1.0.0")

searches_total = Counter("p12_search_total", "Finished search runs", ["status", "mode"])
ingestions_total = Counter("p12_ingest_total", "Finished ingestion requests", ["outcome"])
rerank_total = Counter("p12_rerank_total", "Rerank outcomes", ["outcome"])
idempotent_replays_total = Counter(
    "p12_idempotent_replays_total", "Responses replayed from an Idempotency-Key", ["operation"]
)
stage_seconds = Histogram(
    "p12_stage_seconds",
    "Duration of each retrieval or ingestion stage",
    ["stage"],
    buckets=(0.001, 0.005, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5),
)


def configure_tracing() -> TracerProvider | None:
    """Export spans over OTLP/HTTP when OTEL_EXPORTER_OTLP_ENDPOINT is set; otherwise keep them in-process."""
    existing = trace.get_tracer_provider()
    if isinstance(existing, TracerProvider):
        return None
    provider = TracerProvider(resource=Resource.create({"service.name": SERVICE}))
    trace.set_tracer_provider(provider)
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    if endpoint:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=f"{endpoint.rstrip('/')}/v1/traces")))
    return provider
