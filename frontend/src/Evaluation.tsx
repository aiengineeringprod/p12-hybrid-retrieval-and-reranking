import type { Evaluation } from "./types";
import { barPercent, formatScore } from "./logic";

const MODE_LABEL: Record<string, string> = {
  dense_only: "Dense only", sparse_only: "Sparse only", hybrid: "Hybrid (RRF)", hybrid_rerank: "Hybrid + rerank",
};

/** Recorded offline results. Numbers come from app/eval_harness.py; nothing here is computed in the browser. */
export default function EvaluationView({ evaluation }: { evaluation: Evaluation }) {
  const modes = Object.entries(evaluation.modes);
  return <div className="evaluation">
    <table aria-label="Recall and MRR per retrieval mode">
      <thead><tr><th>Mode</th><th>Recall@3</th><th>MRR@10</th><th>Synonym MRR</th><th>Code MRR</th></tr></thead>
      <tbody>{modes.map(([mode, result]) => <tr key={mode} data-mode={mode}>
        <td>{MODE_LABEL[mode] ?? mode}</td>
        <td><strong>{formatScore(result.recall_at_3, 3)}</strong><span className="mini-bar"><span style={{ width: `${barPercent(result.recall_at_3, 1)}%` }} /></span></td>
        <td><strong>{formatScore(result.mrr_at_10, 3)}</strong><span className="mini-bar"><span style={{ width: `${barPercent(result.mrr_at_10, 1)}%` }} /></span></td>
        <td>{formatScore(result.by_kind.synonym?.mrr_at_10, 3)}</td>
        <td>{formatScore(result.by_kind.code?.mrr_at_10, 3)}</td>
      </tr>)}</tbody>
    </table>
    <p className="muted">Dataset {evaluation.dataset.corpus} with {evaluation.dataset.documents} documents and {evaluation.dataset.queries_count} queries. Embedder {evaluation.environment.embedder}; reranker {evaluation.environment.reranker}; candidate_k {evaluation.environment.candidate_k}.</p>
    <div className="notice"><strong>Read this before quoting a number.</strong> {evaluation.limitations}</div>
  </div>;
}
