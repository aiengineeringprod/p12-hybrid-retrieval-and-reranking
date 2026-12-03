import { describe, expect, test } from "vitest";
import {
  allowedClassifications, barPercent, describeIngest, describeSearch, extensionAllowed, formatScore, progressFraction,
  runningStage, stageFor, validateDocument, validateQuery,
} from "./logic";
import type { IngestResponse, SearchResponse, Stage } from "./types";

const stage = (name: string, status: Stage["status"], count: number | null = null): Stage => ({
  name, status, duration_ms: null, count, detail: "",
});

describe("retrieval progress", () => {
  test("counts completed, skipped and degraded stages as reached", () => {
    const stages = [stage("dense", "completed"), stage("sparse", "skipped"), stage("fusion", "completed"), stage("rerank", "degraded")];
    expect(progressFraction(stages)).toBe(1);
    expect(progressFraction([])).toBe(0);
  });

  test("reports the running stage and falls back to a pending placeholder for unknown stages", () => {
    const stages = [stage("dense", "running"), stage("sparse", "running")];
    expect(runningStage(stages)).toBe("dense");
    expect(runningStage([stage("dense", "pending")])).toBeNull();
    expect(stageFor(undefined, "rerank")).toMatchObject({ name: "rerank", status: "pending", count: null });
  });
});

describe("score presentation", () => {
  test("formats scores to the requested places and shows a dash when a retriever did not return the hit", () => {
    expect(formatScore(0.123456)).toBe("0.123");
    expect(formatScore(0.0325, 4)).toBe("0.0325");
    expect(formatScore(null)).toBe("-");
    expect(formatScore(undefined)).toBe("-");
  });

  test("bars stay visible for non-zero scores and are clamped to 100 percent", () => {
    expect(barPercent(0.001, 1)).toBe(4);
    expect(barPercent(2, 1)).toBe(100);
    expect(barPercent(null, 1)).toBe(0);
    expect(barPercent(0.5, 0)).toBe(0);
  });
});

describe("outcome wording", () => {
  const search: SearchResponse = {
    contract_version: "1.0.0", run_id: "r1", request_id: "q", status: "ok", error_code: null, mode: "hybrid",
    reranker: "fixture-coverage-v1", clearance: "internal", policy_version: "p", stages: [], hits: [
      { chunk_ref: "a:0", document_id: "a", filename: "a.md", chunk_index: 0, classification: "internal", preview: "x",
        dense_rank: 1, dense_score: 0.8, sparse_rank: null, sparse_score: null, rrf_score: 0.016, rerank_score: 0.9, final_score: 0.9 },
    ], evidence_reference: "/api/v1/search-runs/r1",
  };

  test("says when reranking was applied and when it was off", () => {
    expect(describeSearch(search)).toContain("reranked by fixture-coverage-v1");
    expect(describeSearch({ ...search, reranker: "none", hits: [] })).toContain("Reranking was off");
  });

  test("explains each degraded reason in plain words", () => {
    expect(describeSearch({ ...search, status: "degraded", error_code: "RERANK_TIMEOUT" })).toContain("exceeded its budget");
    expect(describeSearch({ ...search, status: "degraded", error_code: "RERANK_REJECTED" })).toContain("failed validation");
    expect(describeSearch({ ...search, status: "degraded", error_code: "RERANK_UNAVAILABLE" })).toContain("could not be reached");
  });

  test("distinguishes created, unchanged and unknown ingestion outcomes", () => {
    const base: IngestResponse = {
      contract_version: "1.0.0", status: "created", error_code: null, document_id: "d", filename: "a.md",
      classification: "internal", content_hash: null, chunk_count: 3, stages: [], policy_version: "p", request_id: "r",
    };
    expect(describeIngest(base)).toContain("3 chunks");
    expect(describeIngest({ ...base, status: "unchanged" })).toContain("No embeddings were computed");
    expect(describeIngest({ ...base, status: "unknown_outcome" })).toContain("Re-submit");
  });
});

describe("input validation", () => {
  test("requires at least three characters and stays under the query limit", () => {
    expect(validateQuery("ab")).toMatch(/at least 3/);
    expect(validateQuery("abc")).toBeNull();
    expect(validateQuery("x".repeat(501))).toMatch(/500/);
  });

  test("rejects empty text, unsupported filenames and text above the limit", () => {
    expect(validateDocument("   ", "a.md")).toMatch(/Paste some text/);
    expect(validateDocument("ok", "malware.exe")).toMatch(/Filename must end in/);
    expect(validateDocument("x".repeat(262145), "a.txt")).toMatch(/262144/);
    expect(validateDocument("ok", "a.md")).toBeNull();
  });

  test("accepts only .txt and .md, case-insensitively", () => {
    expect(extensionAllowed("Notes.MD")).toBe(true);
    expect(extensionAllowed("script.html")).toBe(false);
    expect(extensionAllowed("noextension")).toBe(false);
  });

  test("limits classification choices to the caller's clearance", () => {
    expect(allowedClassifications("internal")).toEqual(["public", "internal"]);
    expect(allowedClassifications("restricted")).toHaveLength(4);
  });
});
