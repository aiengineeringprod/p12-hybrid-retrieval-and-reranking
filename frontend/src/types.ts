export type Classification = "public" | "internal" | "confidential" | "restricted";
export type Role = "reader" | "contributor" | "steward";
export type StageStatus = "pending" | "running" | "completed" | "skipped" | "failed" | "degraded";
export type SearchMode = "hybrid" | "dense_only" | "sparse_only";

export interface Session {
  tenant_id: string;
  caller_id: string;
  role: Role;
  clearance: Classification;
  contract_version: string;
  policy_version: string;
  provider: "fixture" | "azure";
  embedding_model: string;
  embedding_dimension: number;
  reranker: string;
}

export interface Stage {
  name: string;
  status: StageStatus;
  duration_ms: number | null;
  count: number | null;
  detail: string;
}

export interface IngestResponse {
  contract_version: string;
  status: "created" | "unchanged" | "unknown_outcome";
  error_code: string | null;
  document_id: string | null;
  filename: string;
  classification: Classification;
  content_hash: string | null;
  chunk_count: number;
  stages: Stage[];
  policy_version: string;
  request_id: string;
}

export interface DocumentSummary {
  id: string;
  filename: string;
  classification: Classification;
  content_hash: string;
  chunk_count: number;
  embedding_model: string;
  created_at: string;
}

export interface ChunkPreview {
  chunk_index: number;
  char_count: number;
  preview: string;
}

export interface DocumentDetail extends DocumentSummary {
  chunks: ChunkPreview[];
}

export interface SearchHit {
  chunk_ref: string;
  document_id: string;
  filename: string;
  chunk_index: number;
  classification: Classification;
  preview: string;
  dense_rank: number | null;
  dense_score: number | null;
  sparse_rank: number | null;
  sparse_score: number | null;
  rrf_score: number;
  rerank_score: number | null;
  final_score: number;
}

export interface SearchResponse {
  contract_version: string;
  run_id: string;
  request_id: string;
  status: "ok" | "degraded";
  error_code: string | null;
  mode: SearchMode;
  reranker: string;
  clearance: Classification;
  policy_version: string;
  stages: Stage[];
  hits: SearchHit[];
  evidence_reference: string;
}

export interface EvaluationMode {
  recall_at_3: number;
  mrr_at_10: number;
  by_kind: Record<string, { recall_at_3: number; mrr_at_10: number }>;
}

export interface Evaluation {
  dataset: { corpus: string; queries: string; documents: number; queries_count: number };
  environment: { embedder: string; reranker: string; candidate_k: number; top_k: number; rrf_k: number };
  modes: Record<string, EvaluationMode>;
  limitations: string;
}

export interface ApiOperation {
  path: string;
  method: string;
  summary: string;
}
