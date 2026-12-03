import type { Classification, IngestResponse, SearchResponse, Stage } from "./types";

export const SEARCH_STAGES = ["dense", "sparse", "fusion", "rerank"] as const;
export const INGEST_STAGES = ["load", "normalize", "chunk", "embed", "store"] as const;
export const CLASSIFICATIONS: Classification[] = ["public", "internal", "confidential", "restricted"];
export const ALLOWED_EXTENSIONS = [".txt", ".md"];
export const MAX_TEXT_CHARS = 262144;
export const MAX_QUERY_CHARS = 500;

export const formatStatus = (status: string) => status.replaceAll("_", " ");

export function stageFor(stages: Stage[] | undefined, name: string): Stage {
  return stages?.find((stage) => stage.name === name) ?? { name, status: "pending", duration_ms: null, count: null, detail: "" };
}

/** Share of stages that reached a terminal state (completed, skipped or degraded). */
export function progressFraction(stages: Stage[]): number {
  if (stages.length === 0) return 0;
  const done = stages.filter((stage) => ["completed", "skipped", "degraded", "failed"].includes(stage.status)).length;
  return done / stages.length;
}

export function runningStage(stages: Stage[]): string | null {
  return stages.find((stage) => stage.status === "running")?.name ?? null;
}

export function allowedClassifications(clearance: Classification): Classification[] {
  return CLASSIFICATIONS.slice(0, CLASSIFICATIONS.indexOf(clearance) + 1);
}

/** Scores are shown to four places; RRF values are small, so they need more precision. */
export function formatScore(value: number | null | undefined, places = 3): string {
  return value === null || value === undefined ? "-" : value.toFixed(places);
}

/** Width of a score bar as a percentage, clamped to [4, 100] so a non-zero score is always visible. */
export function barPercent(value: number | null | undefined, max: number): number {
  if (value === null || value === undefined || max <= 0) return 0;
  return Math.min(100, Math.max(4, (value / max) * 100));
}

const DEGRADED_TEXT: Record<string, string> = {
  RERANK_TIMEOUT: "The reranker exceeded its budget. Results are in fusion order.",
  RERANK_REJECTED: "The reranker's output failed validation and was discarded. Results are in fusion order.",
  RERANK_UNAVAILABLE: "The reranker could not be reached. Results are in fusion order.",
};

export function describeSearch(response: SearchResponse): string {
  if (response.status === "degraded") return DEGRADED_TEXT[response.error_code ?? ""] ?? "Degraded: results are in fusion order.";
  const hits = response.hits.length;
  if (response.reranker === "none") return `${hits} results from reciprocal rank fusion. Reranking was off.`;
  return `${hits} results reranked by ${response.reranker}. Final score is the reranker score.`;
}

export function describeIngest(response: IngestResponse): string {
  if (response.status === "created") return `Created: ${response.chunk_count} chunks committed in one transaction.`;
  if (response.status === "unchanged") return "Unchanged: identical content already stored. No embeddings were computed.";
  return "Unknown outcome: the commit result was not received. Re-submit the same content with the same key to reconcile.";
}

export function validateQuery(query: string): string | null {
  if (query.trim().length < 3) return "Enter at least 3 characters.";
  if (query.length > MAX_QUERY_CHARS) return `Queries must be ${MAX_QUERY_CHARS} characters or fewer.`;
  return null;
}

export function validateDocument(text: string, filename: string): string | null {
  if (!text.trim()) return "Paste some text before ingesting.";
  if (text.length > MAX_TEXT_CHARS) return `Text must be ${MAX_TEXT_CHARS} characters or fewer.`;
  if (!extensionAllowed(filename)) return `Filename must end in ${ALLOWED_EXTENSIONS.join(" or ")}.`;
  return null;
}

export function extensionAllowed(name: string): boolean {
  const dot = name.lastIndexOf(".");
  return dot >= 0 && ALLOWED_EXTENSIONS.includes(name.slice(dot).toLowerCase());
}
