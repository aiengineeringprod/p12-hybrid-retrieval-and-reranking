import { useCallback, useEffect, useState } from "react";
import type { FormEvent } from "react";
import {
  Activity, BookOpen, Braces, ChevronRight, CircleHelp, Code2, Database, ExternalLink, FileText, Gauge, GitMerge,
  Layers, LogOut, Search, ShieldCheck, Trash2, Upload, X,
} from "lucide-react";
import type { LucideIcon } from "lucide-react";
import Evaluation from "./Evaluation";
import Knowledge from "./Knowledge";
import Quiz from "./Quiz";
import BookLink from "./BookLink";
import { HitScores, IngestPipeline, RetrievalPipeline } from "./Pipeline";
import {
  allowedClassifications, describeIngest, describeSearch, validateDocument, validateQuery,
} from "./logic";
import type {
  ApiOperation, Classification, DocumentDetail, DocumentSummary, Evaluation as EvaluationData, IngestResponse,
  SearchMode, SearchResponse, Session,
} from "./types";

const KNOWLEDGE_PAGES: { label: string; icon: LucideIcon }[] = [
  { label: "About this Project", icon: FileText },
  { label: "From the Book", icon: BookOpen },
  { label: "Code Explained", icon: Code2 },
  { label: "Tools & Frameworks", icon: Layers },
  { label: "Term Glossary", icon: BookOpen },
  { label: "API Explorer", icon: Braces },
];
const WRITER_ROLES = ["contributor", "steward"];
const FIXTURE_CORPUS_PURPOSE = "Load the fixture policy corpus for hybrid retrieval";

const message = (failure: unknown, fallback: string) => (failure instanceof Error ? failure.message : fallback);
const newKey = () => (crypto.randomUUID ? crypto.randomUUID() : `k-${Date.now()}-${Math.random().toString(16).slice(2)}`);

function Badge({ status }: { status: string }) {
  return <span className={`status status-${status}`}><span />{status.replaceAll("_", " ")}</span>;
}

function ClassBadge({ value }: { value: Classification }) {
  return <span className={`classification cls-${value}`}>{value}</span>;
}

export default function App() {
  const [page, setPage] = useState("Hybrid Search");
  const [key, setKey] = useState("");
  const [keyDraft, setKeyDraft] = useState("");
  const [session, setSession] = useState<Session | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [documents, setDocuments] = useState<DocumentSummary[]>([]);
  const [selectedDocId, setSelectedDocId] = useState("");
  const [docDetail, setDocDetail] = useState<DocumentDetail | null>(null);
  const [filename, setFilename] = useState("leave-policy.md");
  const [text, setText] = useState("");
  const [classification, setClassification] = useState<Classification>("internal");
  const [purpose, setPurpose] = useState("Load reference material for retrieval");
  const [ingest, setIngest] = useState<IngestResponse | null>(null);
  const [query, setQuery] = useState("How many vacation days do I earn each month?");
  const [mode, setMode] = useState<SearchMode>("hybrid");
  const [topK, setTopK] = useState(3);
  const [candidateK, setCandidateK] = useState(20);
  const [rerank, setRerank] = useState(true);
  const [searching, setSearching] = useState(false);
  const [search, setSearch] = useState<SearchResponse | null>(null);
  const [evidence, setEvidence] = useState("");
  const [module, setModule] = useState("search");
  const [source, setSource] = useState("");
  const [operations, setOperations] = useState<ApiOperation[]>([]);
  const [swagger, setSwagger] = useState(false);
  const [evaluation, setEvaluation] = useState<EvaluationData | null>(null);
  const [evaluationMissing, setEvaluationMissing] = useState(false);

  const api = useCallback(async <T,>(path: string, init?: RequestInit): Promise<T> => {
    const isJson = typeof init?.body === "string";
    const response = await fetch(path, {
      ...init,
      headers: { ...(isJson ? { "Content-Type": "application/json" } : {}), "X-API-Key": key, ...init?.headers },
    });
    const data = response.status === 204 ? null : await response.json();
    if (!response.ok) throw new Error(`${data?.error?.code || response.status}: ${data?.error?.message || "Request failed"}`);
    return data as T;
  }, [key]);

  const refreshDocuments = useCallback(async () => {
    try {
      setDocuments(await api<DocumentSummary[]>("/api/v1/documents"));
    } catch (failure) {
      setError(message(failure, "Document refresh failed"));
    }
  }, [api]);

  useEffect(() => {
    if (session && (page === "Corpus" || page === "Hybrid Search")) void refreshDocuments();
  }, [session, page, refreshDocuments]);

  useEffect(() => {
    if (!selectedDocId || !session) { setDocDetail(null); return; }
    let disposed = false;
    api<DocumentDetail>(`/api/v1/documents/${selectedDocId}`).then((detail) => {
      if (!disposed) setDocDetail(detail);
    }).catch((failure: unknown) => { if (!disposed) setError(message(failure, "Document detail failed")); });
    return () => { disposed = true; };
  }, [api, selectedDocId, session]);

  useEffect(() => {
    if (page !== "Code Explained" || !session) return;
    let disposed = false;
    setSource("");
    api<{ source: string }>(`/api/v1/code/${module}`).then((result) => {
      if (!disposed) setSource(result.source);
    }).catch((failure: unknown) => { if (!disposed) setError(message(failure, "Source loading failed")); });
    return () => { disposed = true; };
  }, [api, module, page, session]);

  useEffect(() => {
    if (page === "Evaluation" && session) {
      let disposed = false;
      api<EvaluationData>("/api/v1/evaluation").then((data) => {
        if (!disposed) { setEvaluation(data); setEvaluationMissing(false); }
      }).catch(() => { if (!disposed) setEvaluationMissing(true); });
      return () => { disposed = true; };
    }
    return undefined;
  }, [api, page, session]);

  useEffect(() => {
    if (page !== "API Explorer") return;
    let disposed = false;
    api<{ paths: Record<string, Record<string, { summary?: string }>> }>("/openapi.json").then((schema) => {
      if (!disposed) setOperations(Object.entries(schema.paths).flatMap(([path, methods]) =>
        Object.entries(methods).filter(([method]) => ["get", "post", "delete"].includes(method))
          .map(([method, operation]) => ({ path, method, summary: operation.summary || path }))));
    }).catch((failure: unknown) => { if (!disposed) setError(message(failure, "OpenAPI loading failed")); });
    return () => { disposed = true; };
  }, [api, page]);

  const connect = async (event: FormEvent) => {
    event.preventDefault(); setBusy(true); setError("");
    try {
      const response = await fetch("/api/v1/session", { headers: { "X-API-Key": keyDraft } });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error?.message || "Connection failed");
      setKey(keyDraft); setKeyDraft(""); setSession(result); setClassification("internal");
    } catch (failure) { setError(message(failure, "Connection failed")); }
    finally { setBusy(false); }
  };

  const submitDocument = async (event: FormEvent) => {
    event.preventDefault();
    if (!session) return;
    const problem = validateDocument(text, filename);
    if (problem) { setError(problem); return; }
    setBusy(true); setError(""); setIngest(null);
    try {
      const result = await api<IngestResponse>("/api/v1/documents", {
        method: "POST", headers: { "Idempotency-Key": newKey() },
        body: JSON.stringify({ tenant_id: session.tenant_id, caller_id: session.caller_id, purpose, classification, filename, text }),
      });
      setIngest(result);
      await refreshDocuments();
    } catch (failure) { setError(message(failure, "Ingestion failed")); }
    finally { setBusy(false); }
  };

  const loadFixtureCorpus = async () => {
    if (!session) return;
    setBusy(true); setError("");
    try {
      const corpus = await api<{ documents: { filename: string; classification: Classification; text: string }[] }>("/api/v1/fixtures/corpus");
      for (const document of corpus.documents) {
        // Deterministic keys: loading the same corpus again replays the stored results instead of re-embedding.
        const result = await api<IngestResponse>("/api/v1/documents", {
          method: "POST", headers: { "Idempotency-Key": `fixture-${document.filename}` },
          body: JSON.stringify({ tenant_id: session.tenant_id, caller_id: session.caller_id, purpose: FIXTURE_CORPUS_PURPOSE,
            classification: document.classification, filename: document.filename, text: document.text }),
        });
        setIngest(result);
      }
      await refreshDocuments();
    } catch (failure) { setError(message(failure, "Fixture corpus loading failed")); }
    finally { setBusy(false); }
  };

  const removeDocument = async (id: string) => {
    try {
      await api<null>(`/api/v1/documents/${id}`, { method: "DELETE" });
      setSelectedDocId(""); await refreshDocuments();
    } catch (failure) { setError(message(failure, "Deletion failed")); }
  };

  const runSearch = async (event: FormEvent) => {
    event.preventDefault();
    if (!session) return;
    const problem = validateQuery(query);
    if (problem) { setError(problem); return; }
    setBusy(true); setSearching(true); setError(""); setEvidence(""); setSearch(null);
    try {
      const result = await api<SearchResponse>("/api/v1/search", {
        method: "POST", headers: { "Idempotency-Key": newKey() },
        body: JSON.stringify({
          tenant_id: session.tenant_id, caller_id: session.caller_id, purpose: "Answer a policy question for review",
          query, mode, top_k: topK, candidate_k: candidateK, rerank,
        }),
      });
      setSearch(result);
    } catch (failure) { setError(message(failure, "Search failed")); }
    finally { setBusy(false); setSearching(false); }
  };

  const showEvidence = async (runId: string) => {
    try {
      const run = await api<{ status: string; query_hash: string; stages: { name: string; status: string }[]; hits: unknown[] }>(
        `/api/v1/search-runs/${runId}`);
      setEvidence(`status ${run.status}; ${run.hits.length} hits stored; stages ${run.stages.map((s) => `${s.name}=${s.status}`).join(", ")}; query stored as hash ${run.query_hash.slice(0, 12)}`);
    } catch (failure) { setError(message(failure, "Evidence unavailable")); }
  };

  const selectedDocs = documents.length;
  const storedChunks = documents.reduce((total, doc) => total + doc.chunk_count, 0);
  const writer = session ? WRITER_ROLES.includes(session.role) : false;
  const allowed = session ? allowedClassifications(session.clearance) : ["public"];
  const maxScore = Math.max(0, ...(search?.hits.map((hit) => hit.final_score) ?? []));
  const nav = (label: string, Icon: LucideIcon, sub = false) => <button key={label}
    className={`nav-item ${page === label ? "active" : ""} ${sub ? "sub" : ""}`}
    aria-current={page === label ? "page" : undefined} onClick={() => setPage(label)}>
    <Icon size={17} /><span>{label}</span>{page === label && <span className="nav-indicator" />}</button>;

  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-icon"><GitMerge size={23} /></div><div>AGENT<span>ENGINEERING LABS</span></div></div>
      <div className="project-switch"><span className="project-icon">12</span><div>Hybrid Retrieval<small>Volume 05 / Project 12</small></div><ChevronRight size={15} /></div>
      <nav aria-label="Main navigation">
        <span className="nav-label">WORKSPACE</span>
        {nav("Corpus", Upload)}{nav("Hybrid Search", Search)}{nav("Evaluation", Gauge)}
        <span className="nav-label knowledge-label"><BookOpen size={13} /> KNOWLEDGE BASE</span>
        {KNOWLEDGE_PAGES.map(({ label, icon }) => nav(label, icon, true))}
      </nav>
      <div className="sidebar-bottom">
        {nav("Check My Understanding", CircleHelp)}
        <div className="environment"><span className={`connection-dot ${session ? "online" : ""}`} />
          <div>{session ? "Connected workspace" : "Workspace disconnected"}<small>{session ? `${session.tenant_id} / ${session.role}` : "Connect with your API key"}</small></div>
          {session && <button className="icon-button" aria-label="Disconnect" onClick={() => {
            setKey(""); setSession(null); setDocuments([]); setSelectedDocId(""); setDocDetail(null); setSearch(null); setIngest(null);
          }}><LogOut size={15} /></button>}</div>
      </div>
    </aside>
    <div className="main-shell">
      <header className="topbar"><div>Projects <ChevronRight size={13} /> <span>P12</span><ChevronRight size={13} /><strong>{page}</strong></div>
        <span className="top-label"><ShieldCheck size={14} /> Tenant-scoped by design</span></header>
      <main>
        {error && <div className="error-banner" role="alert">{error}<button aria-label="Dismiss error" onClick={() => setError("")}><X size={16} /></button></div>}
        {!session && <form className="connection-card card" onSubmit={(event) => { void connect(event); }}>
          <div><strong>Connect to your learning workspace</strong><p>Use P12_API_KEY from your local .env. The key stays in memory and is cleared on refresh.</p></div>
          <label className="sr-only" htmlFor="api-key">API key</label>
          <input id="api-key" type="password" autoComplete="off" placeholder="Enter your API key" value={keyDraft} onChange={(event) => setKeyDraft(event.target.value)} required />
          <button className="primary" disabled={busy}>{busy ? "Connecting..." : "Connect"}</button>
        </form>}

        {page === "Corpus" && <section className="fade-in">
          <div className="page-title"><div><span className="eyebrow">PROJECT 12 / CORPUS</span><h1>Ingest once. Retrieve two ways.</h1>
            <p>Each chunk gets an embedding for dense search and a tsvector for full-text search, written in one transaction.</p></div>
            <span className="chapter-tag"><Database size={14} /> pgvector + tsvector</span></div>
          <div className="stat-grid">
            {[["DOCUMENTS", String(selectedDocs).padStart(2, "0"), "Visible at your clearance", FileText],
              ["CHUNKS", String(storedChunks), "Dense and sparse indexed", Layers],
              ["CLEARANCE", session?.clearance ?? "-", `Role ${session?.role ?? "-"}`, ShieldCheck],
              ["EMBEDDINGS", session ? `${session.embedding_dimension}-d` : "-", session?.provider === "azure" ? "Azure OpenAI" : "Fixture, offline", Activity]].map(([label, value, caption, Icon]) => {
              const MetricIcon = Icon as LucideIcon;
              return <article className="stat-card" key={String(label)}><span>{String(label)}<MetricIcon size={16} /></span><strong>{String(value)}</strong><small>{String(caption)}</small></article>;
            })}
          </div>
          <div className="lab-grid">
            <article className="card configuration">
              <div className="card-heading"><div><span className="eyebrow">01 / ADD CONTENT</span><h2>Paste a document</h2></div><Upload size={20} className="teal" /></div>
              {!writer && session && <div className="notice">Your role ({session.role}) can search but not ingest. Use a contributor or steward key.</div>}
              <form onSubmit={(event) => { void submitDocument(event); }} className="ingest-form">
                <label>Filename<input aria-label="Filename" value={filename} maxLength={255} onChange={(event) => setFilename(event.target.value)} /></label>
                <label>Content<textarea aria-label="Document text" rows={7} value={text} onChange={(event) => setText(event.target.value)}
                  placeholder="Paste policy text. Plain prose works best." /></label>
                <div className="form-grid">
                  <label>Classification<select aria-label="Classification" value={classification}
                    onChange={(event) => setClassification(event.target.value as Classification)}>
                    {(["public", "internal", "confidential", "restricted"] as Classification[]).map((value) =>
                      <option key={value} value={value} disabled={!allowed.includes(value)}>{value}{allowed.includes(value) ? "" : " (above clearance)"}</option>)}
                  </select></label>
                  <label>Purpose<input aria-label="Purpose" value={purpose} minLength={5} maxLength={200} onChange={(event) => setPurpose(event.target.value)} /></label>
                </div>
                <div className="button-row">
                  <button className="primary" disabled={!session || busy || !writer}><Upload size={14} /> {busy ? "Working..." : "Start ingestion"}</button>
                  <button type="button" className="secondary" disabled={!session || busy || !writer} onClick={() => { void loadFixtureCorpus(); }}>Load fixture corpus (8 documents)</button>
                </div>
              </form>
              <div className="boundary-note"><ShieldCheck size={15} /><p>Identical content is recognised by hash and not embedded twice. Re-loading the fixture corpus replays stored results.</p></div>
            </article>
            <article className="card evidence-panel">
              <div className="card-heading"><div><span className="eyebrow">INGESTION</span><h2>{ingest ? ingest.filename : "No ingestion yet"}</h2></div>
                {ingest ? <Badge status={ingest.status} /> : <span className="tag">Idle</span>}</div>
              <IngestPipeline response={ingest ?? undefined} running={busy} />
              {ingest && <p className="outcome-line" role="status">{describeIngest(ingest)}</p>}
            </article>
          </div>
          <div className="section-subheading"><div><span className="eyebrow">STORED</span><h2>Documents</h2></div></div>
          <div className="history-layout">
            <div className="card history-table">{documents.length === 0 ? <div className="empty"><FileText /><h3>No documents</h3><p>Paste one above or load the fixture corpus.</p></div> :
              <table><thead><tr><th>Document</th><th>Class</th><th>Chunks</th></tr></thead><tbody>
                {documents.map((doc) => <tr key={doc.id} className={doc.id === selectedDocId ? "selected-row" : ""}>
                  <td><button className="text-button" onClick={() => setSelectedDocId(doc.id)}>{doc.filename}</button><small>{doc.content_hash.slice(0, 12)}</small></td>
                  <td><ClassBadge value={doc.classification} /></td><td><strong>{doc.chunk_count}</strong></td>
                </tr>)}</tbody></table>}</div>
            <article className="card evidence-panel">
              {!docDetail ? <div className="empty"><Layers size={36} strokeWidth={1.2} /><h3>Select a document</h3><p>Chunk previews show the text that both retrievers index.</p></div> : <>
                <div className="card-heading"><div><span className="eyebrow">{docDetail.embedding_model}</span><h2>{docDetail.filename}</h2></div><ClassBadge value={docDetail.classification} /></div>
                <ol className="chunk-list">{docDetail.chunks.map((chunk) => <li key={chunk.chunk_index}>
                  <span className="chunk-index">#{chunk.chunk_index}</span><div><small>{chunk.char_count} chars</small><p>{chunk.preview}</p></div>
                </li>)}</ol>
                {writer && <button className="danger small" onClick={() => { void removeDocument(docDetail.id); }}><Trash2 size={12} /> Delete document and chunks</button>}
              </>}
            </article>
          </div>
        </section>}

        {page === "Hybrid Search" && <section className="fade-in">
          <div className="section-heading"><span className="eyebrow">DENSE + SPARSE / RRF / RERANK</span><h1>Hybrid Search</h1>
            <p>Watch both candidate lists form, fuse by rank, then get reranked. Every hit shows each score that contributed to its position.</p></div>
          <form className="card search-form search-controls" onSubmit={(event) => { void runSearch(event); }}>
            <label>Question<input aria-label="Search query" value={query} minLength={3} maxLength={500} onChange={(event) => setQuery(event.target.value)} /></label>
            <label>Mode<select aria-label="Retrieval mode" value={mode} onChange={(event) => setMode(event.target.value as SearchMode)}>
              <option value="hybrid">Hybrid</option><option value="dense_only">Dense only</option><option value="sparse_only">Sparse only</option></select></label>
            <label>Results<select aria-label="Top results" value={topK} onChange={(event) => setTopK(Number(event.target.value))}>
              {[1, 3, 5, 10].map((value) => <option key={value} value={value}>{value}</option>)}</select></label>
            <label>Candidates each<select aria-label="Candidates per retriever" value={candidateK} onChange={(event) => setCandidateK(Number(event.target.value))}>
              {[10, 20, 50].map((value) => <option key={value} value={value}>{value}</option>)}</select></label>
            <label className="check-label"><input type="checkbox" aria-label="Apply reranker" checked={rerank} onChange={(event) => setRerank(event.target.checked)} /> Apply reranker</label>
            <button className="primary" disabled={!session || busy || query.trim().length < 3}><Search size={14} /> Search</button>
          </form>
          <div className="card pipeline-card">
            <div className="card-heading"><div><span className="eyebrow">PIPELINE</span><h2>{searching ? "Retrieving..." : search ? `Run ${search.run_id.slice(0, 8)}` : "Ready"}</h2></div>
              {search && <Badge status={search.status} />}</div>
            <RetrievalPipeline response={search ?? undefined} running={searching} />
            {search && <>
              <p className="outcome-line" role="status" data-testid="search-outcome">{describeSearch(search)}</p>
              {search.status === "degraded" && <div className="notice">Degraded: {search.error_code}. The rerank stage was skipped and no reranked scores are shown.</div>}
              <div className="receipt-footer"><span>Clearance {search.clearance} / policy {search.policy_version} / {search.reranker}</span>
                <button className="secondary small" onClick={() => { void showEvidence(search.run_id); }}>Show stored evidence</button></div>
              {evidence && <p className="muted" data-testid="evidence">{evidence}</p>}
            </>}
          </div>
          {search && (search.hits.length === 0 ? <div className="empty card"><Search /><h3>No readable matches</h3><p>Nothing at or below your clearance matched in this tenant.</p></div> :
            <div className="hit-list">{search.hits.map((hit, index) => <article className="card hit-card" key={hit.chunk_ref} data-testid="hit">
              <div className="card-heading"><div><span className="eyebrow">RANK {index + 1} / CHUNK {hit.chunk_index}</span><h2>{hit.filename}</h2></div><ClassBadge value={hit.classification} /></div>
              <HitScores hit={hit} max={maxScore} />
              <p>{hit.preview}</p>
            </article>)}</div>)}
        </section>}

        {page === "Evaluation" && <section className="fade-in">
          <div className="section-heading"><span className="eyebrow">OFFLINE / REPEATABLE / FIXTURE DATA</span><h1>Evaluation</h1>
            <p>Recall@3 and MRR@10 for each retrieval mode on the versioned fixture corpus. Recorded by app/eval_harness.py.</p></div>
          {evaluation ? <Evaluation evaluation={evaluation} /> : <div className="empty card"><Gauge /><h3>{evaluationMissing ? "No recorded evaluation" : "Loading"}</h3>
            <p>Run <code>python -m app.eval_harness --write</code> in the backend to record results.</p></div>}
        </section>}

        {page === "API Explorer" && <section className="fade-in">
          <div className="page-title"><div><span className="eyebrow">VERSIONED CONTRACTS / OPENAPI 3.1</span><h1>API Explorer</h1><p>Every operation below is loaded from the running backend's OpenAPI schema.</p></div>
            <a className="secondary" href="/docs" target="_blank" rel="noreferrer">Open Swagger <ExternalLink size={14} /></a></div>
          <div className="notice">Send X-API-Key on protected routes. Swagger authorization is separate and is not persisted.</div>
          <div className="api-list">{operations.map((operation) => <article className="card api-row" key={`${operation.method}${operation.path}`}>
            <span className={`http-method ${operation.method}`}>{operation.method.toUpperCase()}</span><div><code>{operation.path}</code><p>{operation.summary}</p></div><Braces size={18} className="muted" />
          </article>)}</div>
          <button className="primary" onClick={() => setSwagger(!swagger)}>{swagger ? "Hide" : "Show"} interactive Swagger</button>
          {swagger && <iframe className="swagger-frame" title="Interactive Swagger API documentation" src="/docs" />}
          <div className="knowledge-grid api-examples"><article className="card"><h2>Hybrid search request</h2><pre>{JSON.stringify({
            tenant_id: session?.tenant_id || "learning-lab", caller_id: session?.caller_id || "local-engineer",
            purpose: "Answer a policy question", query: "How many vacation days do I earn?", top_k: 3,
            candidate_k: 20, mode: "hybrid", rerank: true, deadline_ms: 2000,
          }, null, 2)}</pre></article><article className="card"><h2>Actionable failure codes</h2>
            <p><b>401</b> AUTHENTICATION_REQUIRED</p><p><b>403</b> ROLE_REQUIRED / CLASSIFICATION_NOT_PERMITTED / IDENTITY_MISMATCH / STEWARD_REQUIRED</p>
            <p><b>404</b> DOCUMENT_NOT_FOUND / SEARCH_RUN_NOT_FOUND / MODULE_NOT_ALLOWED</p>
            <p><b>409</b> IDEMPOTENCY_CONFLICT / IDEMPOTENCY_IN_PROGRESS / CLASSIFICATION_CONFLICT</p>
            <p><b>413</b> DOCUMENT_TOO_LARGE &nbsp; <b>422</b> VALIDATION_FAILED / UNSUPPORTED_FILE_TYPE</p>
            <p><b>429</b> CAPACITY_EXHAUSTED &nbsp; <b>504</b> DEPENDENCY_TIMEOUT</p>
            <p><b>202</b> UNKNOWN_REMOTE_OUTCOME (retry with the same key)</p>
            <p><b>200 degraded</b> RERANK_TIMEOUT / RERANK_REJECTED / RERANK_UNAVAILABLE</p></article></div>
        </section>}

        {KNOWLEDGE_PAGES.some(({ label }) => label === page) && page !== "API Explorer" && <Knowledge page={page} module={module} setModule={setModule} source={source} />}
        {page === "From the Book" && <BookLink />}
        {page === "Check My Understanding" && <Quiz />}
        <footer><span>P12 / Hybrid Retrieval and Reranking</span><span>Learning project. Fixture models by default. No production certification.</span></footer>
      </main>
    </div>
  </div>;
}
