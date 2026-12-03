import { Check, Circle, Cpu, Database, FileText, GitMerge, Loader2, Scissors, ScanSearch, SkipForward, Target, Upload, X, AlertTriangle, Layers } from "lucide-react";
import type { LucideIcon } from "lucide-react";
import { INGEST_STAGES, SEARCH_STAGES, barPercent, formatScore, formatStatus, progressFraction, stageFor } from "./logic";
import type { IngestResponse, SearchHit, SearchResponse, Stage } from "./types";

const INGEST_ICON: Record<string, LucideIcon> = { load: Upload, normalize: FileText, chunk: Scissors, embed: Cpu, store: Database };
const SEARCH_ICON: Record<string, LucideIcon> = { dense: Layers, sparse: ScanSearch, fusion: GitMerge, rerank: Target };
const STATUS_ICON: Record<string, LucideIcon> = {
  pending: Circle, running: Loader2, completed: Check, skipped: SkipForward, failed: X, degraded: AlertTriangle,
};

const LANE_TITLE: Record<string, string> = {
  dense: "Dense candidates", sparse: "Sparse candidates", fusion: "Fusion (RRF)", rerank: "Rerank",
};
const LANE_CAPTION: Record<string, string> = {
  dense: "pgvector, HNSW cosine", sparse: "tsvector, GIN, ts_rank_cd", fusion: "1 / (k + rank), k = 60", rerank: "validated scores in [0, 1]",
};

/** Stage track for ingestion. Stage data comes from the persisted response, never from the client. */
export function IngestPipeline({ response, running }: { response?: IngestResponse; running?: boolean }) {
  const stages = INGEST_STAGES.map((name) => stageFor(response?.stages, name));
  const fraction = progressFraction(stages);
  return <div className="pipeline" aria-label="Ingestion pipeline progress" data-running={running ? "true" : "false"}>
    <div className="pipeline-bar" role="progressbar" aria-label="Pipeline progress" aria-valuemin={0} aria-valuemax={100}
      aria-valuenow={Math.round(fraction * 100)}><span style={{ width: `${fraction * 100}%` }} /></div>
    <ol className="pipeline-track">{stages.map((stage, index) => {
      const Icon = INGEST_ICON[stage.name];
      const StatusIcon = STATUS_ICON[stage.status] ?? Circle;
      const timing = stage.duration_ms === null ? "" : ` / ${stage.duration_ms} ms`;
      const linkDone = stage.status === "completed" || stage.status === "skipped";
      return <li key={stage.name} data-stage={stage.name} data-status={stage.status}
        className={`stage-node ${stage.status}`} aria-label={`${stage.name} ${formatStatus(stage.status)}`}>
        <span className="stage-orb"><Icon size={18} /></span>
        <div className="stage-copy">
          <strong>{stage.name}</strong>
          <span className="stage-state"><StatusIcon size={12} className={stage.status === "running" ? "spin" : undefined} />
            {formatStatus(stage.status)}{timing}</span>
          <small>{stage.detail || "Waiting"}</small>
        </div>
        {index < stages.length - 1 && <span aria-hidden="true"
          className={`stage-link ${linkDone ? "done" : ""} ${stage.status === "running" ? "flowing" : ""}`} />}
      </li>;
    })}</ol>
  </div>;
}

function Lane({ stage, running }: { stage: Stage; running: boolean }) {
  const Icon = SEARCH_ICON[stage.name];
  const StatusIcon = STATUS_ICON[stage.status] ?? Circle;
  const active = running && stage.status === "pending" ? "waiting" : stage.status;
  return <li className={`lane ${active}`} data-stage={stage.name} data-status={stage.status} aria-label={`${LANE_TITLE[stage.name]} ${formatStatus(stage.status)}`}>
    <span className="lane-orb"><Icon size={18} /></span>
    <div className="lane-copy">
      <strong>{LANE_TITLE[stage.name]}</strong>
      <small>{LANE_CAPTION[stage.name]}</small>
      <span className="stage-state"><StatusIcon size={12} className={stage.status === "running" ? "spin" : undefined} />
        {formatStatus(stage.status)}{stage.count !== null ? ` / ${stage.count} candidates` : ""}{stage.duration_ms !== null ? ` / ${stage.duration_ms} ms` : ""}</span>
      <small className="lane-detail">{stage.detail || (running ? "Working" : "Waiting")}</small>
    </div>
  </li>;
}

/** Four stages: dense and sparse candidates flow into fusion, then rerank. Shows the state of each. */
export function RetrievalPipeline({ response, running }: { response?: SearchResponse; running: boolean }) {
  const stages = SEARCH_STAGES.map((name) => stageFor(response?.stages, name));
  const fraction = progressFraction(stages);
  return <div className={`retrieval-pipeline ${running ? "is-running" : ""}`} aria-label="Hybrid retrieval pipeline">
    <div className="pipeline-bar" role="progressbar" aria-label="Retrieval progress" aria-valuemin={0} aria-valuemax={100}
      aria-valuenow={Math.round(fraction * 100)}><span style={{ width: `${fraction * 100}%` }} /></div>
    <ol className="lanes" data-testid="lanes">{stages.map((stage) => <Lane key={stage.name} stage={stage} running={running} />)}</ol>
    <svg className="lane-flow" viewBox="0 0 800 28" aria-hidden="true" focusable="false">
      <path d="M 100 14 L 700 14" className="lane-flow-line" />
      <circle r="5" className="lane-flow-dot"><animateMotion dur="2.4s" repeatCount="indefinite" path="M 100 14 L 700 14" /></circle>
    </svg>
  </div>;
}

/** One hit with every score the pipeline produced for it, so the ranking can be explained. */
export function HitScores({ hit, max }: { hit: SearchHit; max: number }) {
  const chips: [string, string][] = [
    ["Dense", hit.dense_rank === null ? "not retrieved" : `#${hit.dense_rank} / cos ${formatScore(hit.dense_score, 3)}`],
    ["Sparse", hit.sparse_rank === null ? "not retrieved" : `#${hit.sparse_rank} / ts ${formatScore(hit.sparse_score, 3)}`],
    ["RRF", formatScore(hit.rrf_score, 4)],
    ["Rerank", hit.rerank_score === null ? "not applied" : formatScore(hit.rerank_score, 3)],
  ];
  return <div className="hit-scores">
    <div className="score-row"><span className="score-bar"><span style={{ width: `${barPercent(hit.final_score, max)}%` }} /></span>
      <strong data-testid="final-score">{formatScore(hit.final_score)}</strong><small>final</small></div>
    <dl className="chips">{chips.map(([label, value]) => <div className="chip" key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
  </div>;
}

