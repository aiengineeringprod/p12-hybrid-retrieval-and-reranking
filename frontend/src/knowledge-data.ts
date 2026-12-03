export interface Question {
  prompt: string;
  options: string[];
  correct: number;
  explanation: string;
}

export const glossary: [string, string][] = [
  ["Dense retrieval", "Ranks chunks by the cosine similarity between a query embedding and each stored chunk vector."],
  ["Sparse retrieval", "Ranks chunks by PostgreSQL full-text matching on a tsvector. It matches words, not meanings."],
  ["tsvector and GIN", "A normalised, stemmed word index stored with each chunk. A GIN index makes @@ matches fast."],
  ["ts_rank_cd", "Full-text relevance that rises when more query terms match, and when they sit closer together."],
  ["HNSW index", "A graph index that finds approximate nearest neighbours without scanning every vector."],
  ["Reciprocal rank fusion", "Combines ranked lists with the sum of 1 / (k + rank). It uses ranks, so scales never need aligning."],
  ["Candidate pool", "The fused candidates sent to the reranker, bounded by candidate_k. It is the reranker's cost ceiling."],
  ["Reranker", "A scorer that orders the candidate pool more carefully. Its output must pass validation before use."],
  ["Degraded response", "A 200 answer whose rerank stage failed. Hits keep fusion order and error_code explains why."],
  ["Recall at 3", "The share of queries whose expected document appears in the top three hits."],
  ["MRR at 10", "Mean reciprocal rank: the average of 1 / position of the first expected hit, within the top ten."],
  ["Idempotency-Key", "A client key that makes a retried POST return the stored result instead of repeating the work."],
  ["Unknown outcome", "A commit may or may not have happened. The response says so, and a retry reconciles."],
  ["Clearance", "The most sensitive classification a role may read. Reader sees internal, contributor confidential, steward restricted."],
  ["Evidence reference", "A search run ID. Its stage timings, ranks and scores are retrievable by the caller that ran it."],
  ["Fixture mode", "Deterministic offline embeddings and reranking with no paid calls. It is a teaching stand-in, not a model."],
];

export const tools: [string, string, string][] = [
  ["FastAPI", "Typed routes, dependency-based authentication and OpenAPI generated with summaries and examples.", "API"],
  ["Pydantic v2", "Contracts that reject unknown fields and enforce the budget boundaries before any work starts.", "Contracts"],
  ["SQLAlchemy 2 + asyncpg", "Async connections and explicit SQL, so each retrieval query is visible and reviewable.", "Data"],
  ["PostgreSQL full-text search", "A generated tsvector with a GIN index and the english configuration for the sparse retriever.", "Sparse"],
  ["pgvector (HNSW, cosine)", "A vector(384) column and an HNSW index for the dense retriever, in the same transaction as the text.", "Dense"],
  ["Reciprocal rank fusion", "A short pure function over ranks. It is unit-tested against hand-computed values.", "Fusion"],
  ["Azure OpenAI (embeddings and chat)", "Embeddings through an adapter, and an optional JSON-mode LLM reranker. Off by default; not called here.", "Model"],
  ["httpx", "Explicit timeouts and bounded retries for Azure calls, tested with a mocked transport.", "Resilience"],
  ["OpenTelemetry + Prometheus", "Spans for each retrieval and fusion stage, and per-stage duration histograms for stewards.", "Observability"],
  ["React 19 + Vite + TypeScript", "The animated retrieval pipeline, Corpus and Evaluation views, and the learning UI.", "UI"],
  ["Vitest + Playwright", "Unit tests for logic and quiz state, plus browser screenshots and an end-to-end check.", "Testing"],
  ["nginx", "Serves the static UI and proxies /api to the backend inside Compose.", "Edge"],
  ["LangGraph / LangChain", "Deliberately not used. The flow is a fixed graph of three stages, so a runtime adds state without evidence.", "Not used"],
  ["MCP SDK", "Not used here. This slice exposes retrieval over HTTP, not as agent tools.", "Not used"],
];

const track = (items: Question[]) => items;

export const quizzes: Record<string, Question[]> = {
  "About this Project": track([
    { prompt: "Which two retrievers run in parallel?", options: ["Dense and sparse", "Cache and disk", "Graph and tree", "Primary and replica"], correct: 0, explanation: "Dense uses pgvector cosine search; sparse uses PostgreSQL full-text search. Both share one deadline." },
    { prompt: "What dimension does the stored embedding column use?", options: ["256", "384", "768", "1536"], correct: 1, explanation: "chunks_v1.embedding is vector(384). The embedder requests 384 dimensions in both modes." },
    { prompt: "Which PostgreSQL feature backs the sparse retriever?", options: ["A GIN index on a tsvector column", "A B-tree on the text column", "The trigram extension only", "A full table scan in Python"], correct: 0, explanation: "tsv is a generated tsvector kept in step with content, indexed with GIN." },
    { prompt: "Where does the tenant for a search come from?", options: ["The query text", "The API key; a body tenant must match it", "The reranker output", "A request header only"], correct: 1, explanation: "Tenant identity comes from the credential. A body claim that differs is refused with IDENTITY_MISMATCH." },
    { prompt: "What does fixture mode guarantee?", options: ["Live Azure answers", "Deterministic offline embeddings and reranking with no paid calls", "Random ranking", "Retrieval disabled"], correct: 1, explanation: "MODEL_PROVIDER=fixture and RERANKER_PROVIDER=fixture need no network and produce repeatable results." },
    { prompt: "Which endpoint returns the evidence for one search?", options: ["/api/v1/search-runs/{run_id}", "/metrics", "/api/v1/code/{module}", "/health/live"], correct: 0, explanation: "Each search stores stage timings, per-retriever ranks and scores under a run ID." },
    { prompt: "Does the search store the query text?", options: ["Yes, in full", "Only a SHA-256 hash of the query", "Only the first ten characters", "Encrypted in the run row"], correct: 1, explanation: "Data minimisation: the run keeps query_hash. The query text itself is not retained." },
  ]),
  "Hybrid Retrieval": track([
    { prompt: "What does the dense retriever compare?", options: ["Token counts", "Cosine distance between the query vector and chunk vectors, via HNSW", "Filenames", "Edit distance"], correct: 1, explanation: "ORDER BY embedding <=> query uses the HNSW cosine index, filtered by tenant and clearance first." },
    { prompt: "Why does the sparse query combine terms with OR?", options: ["So chunks matching more terms rank higher under ts_rank_cd", "To disable stemming", "To remove stopwords", "Because AND is unsupported"], correct: 0, explanation: "OR admits partial matches; ts_rank_cd then rewards chunks that contain more of the query's terms." },
    { prompt: "Why are stopwords removed from the sparse query?", options: ["They match almost everything, so they add noise without evidence", "PostgreSQL cannot store them", "They break the HNSW index", "They are encrypted"], correct: 0, explanation: "Words like 'the' or 'how' appear in most chunks. Removing them keeps the match about content." },
    { prompt: "Why can full-text search miss 'vacation' when the text says 'leave'?", options: ["It has no synonym expansion, so the word itself must appear", "The index is corrupt", "Stemming deletes the word", "PostgreSQL forbids synonyms"], correct: 0, explanation: "Lexical retrieval matches tokens. Meaning-level matches are the dense retriever's job." },
    { prompt: "Why must query and chunk vectors come from the same embedder?", options: ["Vectors from different models are not comparable, so distances mean nothing", "It is faster", "pgvector only supports one model", "It saves storage"], correct: 0, explanation: "Cosine distance is only meaningful inside one embedding space. The model name is stored with each chunk." },
    { prompt: "Which rule applies to both retrievers?", options: ["Tenant and clearance inside the SQL WHERE clause", "Only the UI hides rows", "Only the reranker filters", "No filter applies"], correct: 0, explanation: "Filtering happens in the database for both retrievers, so no row the caller cannot read is ever ranked." },
    { prompt: "What does the tsv column make possible?", options: ["Full-text matching with ts_rank_cd, kept consistent with the chunk text", "Vector search", "Document hashing", "Audit logging"], correct: 0, explanation: "It is a generated column, so it cannot drift from content. The GIN index serves the @@ match." },
  ]),
  "Fusion & Reranking": track([
    { prompt: "What does each list contribute to a document's RRF score?", options: ["1 / (k + rank)", "cosine times rank", "rank squared", "the raw score"], correct: 0, explanation: "Ranks are 1-based. With k = 60, rank 1 contributes 1/61 and rank 2 contributes 1/62." },
    { prompt: "Why does RRF use ranks instead of scores?", options: ["Cosine and ts_rank_cd are on incompatible scales, so ranks combine safely", "Scores are unavailable", "Ranks sort faster", "Scores must be integers"], correct: 0, explanation: "Rank fusion needs no normalisation, which avoids tuning weights between the two scales." },
    { prompt: "What is the default RRF constant k?", options: ["60", "1", "1000", "0.5"], correct: 0, explanation: "k = 60 is the value from the original RRF paper. It damps the advantage of rank one." },
    { prompt: "What must a reranker return?", options: ["Exactly one finite score in [0, 1] for each candidate that was sent", "Any JSON object", "A new list of documents", "A prompt for the next step"], correct: 0, explanation: "validate_proposal rejects missing, extra, out-of-range, boolean and non-finite scores." },
    { prompt: "Why does the validator reject scores for candidates that were never sent?", options: ["A model could otherwise inject passages or IDs that were not retrieved for this tenant", "It is slow", "Scores would go negative", "HNSW would break"], correct: 0, explanation: "Model output is untrusted. Only the candidate set we built may appear in the ranking." },
    { prompt: "Which value is the final score for a hit in the animated pipeline?", options: ["The rerank score when reranked, otherwise the RRF score", "Always the dense cosine", "Always the sparse rank", "An average of all scores"], correct: 0, explanation: "final_score is the value used for ordering. The response shows every component beside it." },
    { prompt: "Why is the rerank pool capped at candidate_k?", options: ["It bounds the reranker's cost and latency", "To hide results", "HNSW requires it", "Tokens are capped"], correct: 0, explanation: "Candidate budgets are a policy control: the reranker never receives more passages than the request allows." },
  ]),
  "Degradation & Evidence": track([
    { prompt: "What happens when the reranker times out?", options: ["200 with status degraded, RERANK_TIMEOUT and fusion-order hits", "500 with no body", "The hits are dropped", "The reranker is retried until it answers"], correct: 0, explanation: "A reranker is an enhancement. Its failure degrades quality visibly instead of failing the whole search." },
    { prompt: "When does a search return 504?", options: ["When the deadline expires during retrieval, because there is no evidence to return", "When the reranker fails", "Always", "Never"], correct: 0, explanation: "Without retrieval there are no candidates, so the honest answer is a timeout with DEPENDENCY_TIMEOUT." },
    { prompt: "What does an unknown outcome mean for ingestion?", options: ["The commit may have happened; retrying with the same key reconciles without duplicates", "The document failed validation", "The database is down", "The document was deleted"], correct: 0, explanation: "Content-hash uniqueness makes the re-run a no-op if the first commit landed." },
    { prompt: "Why is evidence recording fail-closed?", options: ["A result must not be returned unless its evidence was recorded", "It is faster", "Audit is optional", "It saves storage"], correct: 0, explanation: "If the run cannot be stored, the caller gets AUDIT_UNAVAILABLE instead of an unaudited answer." },
    { prompt: "What does 429 CAPACITY_EXHAUSTED mean?", options: ["Too many searches are in flight; retry later", "Bad credentials", "The query is too long", "The index is missing"], correct: 0, explanation: "The concurrency limit is a budget. It protects the database and the reranker from overload." },
    { prompt: "What happens to an Idempotency-Key whose request failed before any side effect?", options: ["It is released, so the client may retry", "It is locked forever", "It replays the failure", "It is shared across tenants"], correct: 0, explanation: "Releasing keys on failure avoids turning one transient error into a permanent conflict." },
    { prompt: "Who may read a search run?", options: ["Only the caller that created it, within the same tenant", "Anyone with any valid key", "Anyone in any tenant", "Stewards in other tenants"], correct: 0, explanation: "Evidence follows the least-privilege rule: tenant and caller must both match." },
  ]),
};
