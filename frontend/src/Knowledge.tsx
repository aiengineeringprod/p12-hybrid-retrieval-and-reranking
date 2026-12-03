import { useState } from "react";
import { ArrowRight, BookOpen, CheckCircle2, Code2, GitMerge, Layers, ShieldCheck } from "lucide-react";
import { glossary, tools } from "./knowledge-data";

export const CODE_TABS: [string, string][] = [
  ["search", "Hybrid orchestrator: budgets, timeouts, degradation"],
  ["fusion", "Reciprocal rank fusion (pure function)"],
  ["dense", "Dense retriever: pgvector HNSW cosine"],
  ["sparse", "Sparse retriever: tsvector full-text search"],
  ["reranker-contract", "Reranker contract and proposal validation"],
  ["reranker-fixture", "Offline fixture reranker"],
  ["reranker-azure", "Azure LLM reranker: JSON-mode output, parsing"],
  ["ingest", "Ingestion orchestration and stage evidence"],
  ["store", "Transactional document store"],
  ["idempotency", "Idempotency-Key states and release rules"],
  ["api", "HTTP routes, roles, evidence and error codes"],
];

function usePrefersReducedMotion(): boolean {
  const [reduced] = useState(() => typeof window !== "undefined" && typeof window.matchMedia === "function"
    && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  return reduced;
}

/** Inline SVG: two candidate lists meet in fusion, then the reranker. The dot travels the path (static when reduced). */
export function RetrievalInfographic() {
  const reduced = usePrefersReducedMotion();
  return <figure className="infographic" aria-label="Dense and sparse candidates merge by fusion, then rerank">
    <svg viewBox="0 0 900 240" role="img" aria-labelledby="retrieval-title">
      <title id="retrieval-title">Dense and sparse retrieval fused, then reranked</title>
      <rect x={20} y={20} width={210} height={70} rx={12} className="infographic-node-box" />
      <text x={125} y={50} textAnchor="middle">Dense (pgvector)</text>
      <text x={125} y={72} textAnchor="middle" className="infographic-caption">top N by cosine</text>
      <rect x={20} y={150} width={210} height={70} rx={12} className="infographic-node-box" />
      <text x={125} y={180} textAnchor="middle">Sparse (tsvector)</text>
      <text x={125} y={202} textAnchor="middle" className="infographic-caption">top N by ts_rank_cd</text>
      <path d="M 230 55 C 300 55, 300 120, 360 120" className="infographic-link" />
      <path d="M 230 185 C 300 185, 300 120, 360 120" className="infographic-link" />
      <rect x={360} y={88} width={170} height={64} rx={12} className="infographic-node-box accent" />
      <text x={445} y={116} textAnchor="middle">Fusion (RRF)</text>
      <text x={445} y={136} textAnchor="middle" className="infographic-caption">sum of 1 / (60 + rank)</text>
      <path d="M 530 120 L 600 120" className="infographic-link" />
      <rect x={600} y={88} width={130} height={64} rx={12} className="infographic-node-box" />
      <text x={665} y={116} textAnchor="middle">Rerank</text>
      <text x={665} y={136} textAnchor="middle" className="infographic-caption">validated [0, 1]</text>
      <path d="M 730 120 L 790 120" className="infographic-link" />
      <text x={800} y={116} className="infographic-caption">top k</text>
      <text x={800} y={136} className="infographic-caption">with scores</text>
      {!reduced && <circle r={6} className="infographic-dot"><animateMotion dur="4s" repeatCount="indefinite"
        path="M 125 55 C 300 55, 300 120, 360 120 L 600 120 L 790 120" /></circle>}
      <text x={450} y={230} textAnchor="middle" className="infographic-caption">
        If the reranker fails, the same fused order is returned and marked degraded.</text>
    </svg>
  </figure>;
}

/** Worked example: rank-based fusion lets a document strong in one list still rise when both lists agree. */
export function FusionExample() {
  const k = 60;
  const rows = [
    { name: "leave-policy.md", dense: 1, sparse: 2 },
    { name: "parental-leave.md", dense: 2, sparse: 5 },
    { name: "remote-work.md", dense: 4, sparse: null },
  ];
  const scored = rows.map((row) => ({
    ...row, rrf: (row.dense ? 1 / (k + row.dense) : 0) + (row.sparse ? 1 / (k + row.sparse) : 0),
  })).sort((a, b) => b.rrf - a.rrf);
  const max = scored[0].rrf;
  return <article className="card fusion-example">
    <GitMerge className="teal" /><h2>Worked example, k = 60</h2>
    <table aria-label="Reciprocal rank fusion example"><thead><tr><th>Document</th><th>Dense rank</th><th>Sparse rank</th><th>RRF score</th></tr></thead>
      <tbody>{scored.map((row) => <tr key={row.name}><td>{row.name}</td><td>{row.dense ?? "-"}</td><td>{row.sparse ?? "-"}</td>
        <td><strong>{row.rrf.toFixed(4)}</strong><span className="mini-bar"><span style={{ width: `${(row.rrf / max) * 100}%` }} /></span></td></tr>)}</tbody></table>
    <p className="muted">A document found by both retrievers accumulates two terms. The scales of cosine and ts_rank_cd never meet.</p>
  </article>;
}

/** The reranker output is a proposal. Each branch ends in a visible state, never a silent one. */
export function DegradationInfographic() {
  return <figure className="infographic" aria-label="Reranker output is validated; failure falls back to fusion order">
    <svg viewBox="0 0 900 200" role="img" aria-labelledby="degrade-title">
      <title id="degrade-title">Rerank validation and fallback</title>
      <rect x={20} y={70} width={160} height={60} rx={12} className="infographic-node-box" />
      <text x={100} y={97} textAnchor="middle">Send pool</text>
      <text x={100} y={117} textAnchor="middle" className="infographic-caption">candidate_k only</text>
      <path d="M 180 100 L 240 100" className="infographic-link" />
      <rect x={240} y={70} width={160} height={60} rx={12} className="infographic-node-box" />
      <text x={320} y={97} textAnchor="middle">Reranker</text>
      <text x={320} y={117} textAnchor="middle" className="infographic-caption">budget: min(1.5 s, left)</text>
      <path d="M 400 100 L 470 60 L 560 60" className="infographic-link" />
      <path d="M 400 100 L 470 140 L 560 140" className="infographic-link" />
      <rect x={470} y={28} width={180} height={50} rx={12} className="infographic-node-box accent" />
      <text x={560} y={58} textAnchor="middle">Validated: rerank order</text>
      <rect x={470} y={118} width={180} height={50} rx={12} className="infographic-node-box warn" />
      <text x={560} y={142} textAnchor="middle">Timeout, reject or error:</text>
      <text x={560} y={160} textAnchor="middle" className="infographic-caption">fusion order, status degraded</text>
      <text x={690} y={60} className="infographic-caption">Output must score exactly the</text>
      <text x={690} y={78} className="infographic-caption">candidates sent, once each,</text>
      <text x={690} y={96} className="infographic-caption">as finite numbers in [0, 1].</text>
    </svg>
  </figure>;
}

export function Architecture() {
  return <div className="architecture" aria-label="Authenticate, budget, retrieve and fuse, rerank, record evidence">
    {[["01", "Authenticate", "Tenant and role from the key"], ["02", "Budget", "Deadline, candidate_k, capacity"],
      ["03", "Retrieve & fuse", "Dense + sparse, then RRF"], ["04", "Rerank & record", "Validate, then store evidence"]].map(
      ([number, title, caption], index) => <div className="arch-pair" key={number}>
        <div className={`arch-node node-${index}`}><span>{number}</span><strong>{title}</strong><small>{caption}</small></div>
        {index < 3 && <ArrowRight className="flow-arrow" size={18} />}
      </div>)}
  </div>;
}

export default function Knowledge({ page, module, setModule, source }: {
  page: string; module: string; setModule: (module: string) => void; source: string;
}) {
  return <section className="fade-in">
    <div className="section-heading"><span className="eyebrow">KNOWLEDGE BASE / P12</span>
      <h1>{page}</h1><p>Hybrid retrieval, the reasoning behind fusion and reranking, and what this slice deliberately leaves out.</p></div>
    {page === "About this Project" && <>
      <article className="hero knowledge-hero"><div><span className="pill">THEME / RAG</span>
        <h2>Two retrievers disagree.<br />Fusion and reranking decide, visibly.</h2>
        <p>Dense search finds meaning-shaped matches; full-text search finds exact words and codes. Reciprocal rank fusion combines their ranks, a validated reranker orders the pool, and every stage is recorded as evidence.</p></div>
        <GitMerge size={100} strokeWidth={1} /></article>
      <RetrievalInfographic />
      <div className="knowledge-grid">
        <article className="card"><Layers className="teal" /><h2>Why both retrievers</h2>
          <p>Dense retrieval handles paraphrase; sparse retrieval handles exact identifiers such as reference codes. Each misses what the other catches.</p></article>
        <article className="card"><BookOpen className="teal" /><h2>Why ranks, not scores</h2>
          <p>Cosine similarity and ts_rank_cd are on different scales. Reciprocal rank fusion uses only positions, so it needs no weight tuning.</p></article>
        <article className="card"><ShieldCheck className="teal" /><h2>Reranker output is untrusted</h2>
          <p>A reranker may only score the candidates it was sent. Anything else is rejected, and the answer falls back to fusion order, marked degraded.</p></article>
        <article className="card"><CheckCircle2 className="teal" /><h2>Honest limits</h2>
          <p>Fixture mode is a teaching stand-in, not a semantic model. The offline evaluation has 12 queries, so one query changes a score noticeably. Azure was not called.</p></article>
      </div>
      <FusionExample />
      <DegradationInfographic />
      <Architecture />
    </>}
    {page === "Term Glossary" && <div className="glossary-grid">{glossary.map(([term, definition], index) =>
      <article className="card" key={term}><span className="term-number">{String(index + 1).padStart(2, "0")}</span>
        <h2>{term}</h2><p>{definition}</p></article>)}</div>}
    {page === "Tools & Frameworks" && <div className="tools-grid">{tools.map(([name, description, tag]) =>
      <article className="card tool-card" key={name}><span className="tag">{tag}</span><Layers size={24} className="teal" />
        <h2>{name}</h2><p>{description}</p></article>)}</div>}
    {page === "Code Explained" && <>
      <div className="card code-intro"><Code2 className="teal" /><div><h2>Read the code that is actually running</h2>
        <p>These are allowlisted backend source files, read from the API container. Configuration and secrets are never exposed.</p></div></div>
      <div className="tabs" role="tablist">{CODE_TABS.map(([name]) =>
        <button key={name} className={module === name ? "selected" : ""} onClick={() => setModule(name)}>{name}</button>)}</div>
      <div className="code-caption">{CODE_TABS.find(([name]) => name === module)?.[1]}</div>
      <pre className="source-code"><code>{source || "Connect to the API to load source."}</code></pre>
    </>}
  </section>;
}
