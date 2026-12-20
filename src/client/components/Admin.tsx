import { useEffect, useState } from 'react';
import type { EvalRun, EvalSummary } from '../../shared/types';
import type { LoadedIndex } from '../lib/types';

function pct(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

const MODE_LABEL: Record<string, string> = {
  bm25: 'BM25 (lexical only)',
  dense: 'Dense only (e5)',
  hybrid: 'Hybrid (BM25 + dense, RRF)',
  'hybrid-rerank': 'Hybrid + learned rerank',
};

export default function Admin({ index }: { index: LoadedIndex }) {
  const [run, setRun] = useState<EvalRun | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [openMode, setOpenMode] = useState<string | null>('hybrid-rerank');

  useEffect(() => {
    fetch(`${import.meta.env.BASE_URL}data/eval/results.json`)
      .then((response) => (response.ok ? response.json() : Promise.reject(new Error(String(response.status)))))
      .then(setRun)
      .catch((err) => setError(String(err)));
  }, []);

  const best = run?.summaries.find((s) => s.mode === 'hybrid-rerank');
  const rows: EvalSummary[] = run?.summaries ?? [];

  return (
    <main className="admin" dir="ltr">
      <h1>Operations</h1>
      <p className="lead">
        Read-only report for the deployed demo: what is in the index, how retrieval is configured, and the measured
        scores on a held-out set of Arabic questions. This page is static, so it has no login; re-running the harness is
        a repo command (<code>npm run eval</code>) that rewrites <code>data/eval/results.json</code>.
      </p>

      <section className="admin-cards">
        <div className="stat">
          <span>Documents</span>
          <strong>{index.meta.pages ? index.documents.length : 0}</strong>
        </div>
        <div className="stat">
          <span>Pages</span>
          <strong>{index.meta.pages}</strong>
        </div>
        <div className="stat">
          <span>Chunks</span>
          <strong>{index.meta.chunks}</strong>
        </div>
        <div className="stat">
          <span>Vectors</span>
          <strong>
            {index.vectors.length} × {index.meta.dim}
          </strong>
        </div>
        <div className="stat">
          <span>Embedding model</span>
          <strong className="small">{index.meta.embeddingModel}</strong>
        </div>
        <div className="stat">
          <span>Index built</span>
          <strong className="small">{new Date(index.meta.builtAt).toLocaleString('en-GB')}</strong>
        </div>
      </section>

      {error && <p className="warn">Could not load eval results: {error}</p>}
      {!run && !error && <p>Loading evaluation report…</p>}

      {run && (
        <>
          <section>
            <h2>Evaluation</h2>
            <p className="muted">
              {run.dataset.test} held-out questions ({rows[0]?.answerable} answerable, {rows[0]?.unanswerable}{' '}
              out-of-scope). Refusal threshold {run.config.refusalThreshold.toFixed(2)} was calibrated on{' '}
              {run.dataset.dev} separate dev questions. Run at {new Date(run.createdAt).toLocaleString('en-GB')}.
            </p>
            <table className="eval-table">
              <thead>
                <tr>
                  <th>Configuration</th>
                  <th>Recall@1</th>
                  <th>Recall@5</th>
                  <th>MRR</th>
                  <th>Citation</th>
                  <th>Answer</th>
                  <th>Refusal</th>
                  <th>False refusal</th>
                  <th>p50</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => {
                  const served = row.mode === 'hybrid-rerank';
                  return (
                    <tr key={row.mode} className={served ? 'best' : ''}>
                      <td>{MODE_LABEL[row.mode] ?? row.mode}</td>
                      <td>{pct(row.recallAt1)}</td>
                      <td>{pct(row.recallAt5)}</td>
                      <td>{row.mrr.toFixed(3)}</td>
                      <td>{served ? pct(row.citationAccuracy) : '—'}</td>
                      <td>{served ? pct(row.answerAccuracy) : '—'}</td>
                      <td>{served ? pct(row.refusalAccuracy) : '—'}</td>
                      <td>{served ? pct(row.falseRefusalRate) : '—'}</td>
                      <td>{row.latencyP50Ms} ms</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            <p className="muted">
              Citation, answer and refusal columns are only meaningful for the configuration the app serves, so they are
              reported for it alone. Answer accuracy means the gold phrase from the correct page appears in the extracted
              answer; refusal accuracy is measured on the out-of-scope questions.
            </p>
          </section>

          <section>
            <h2>Per-question results</h2>
            <div className="mode-tabs">
              {rows.map((row) => (
                <button
                  key={row.mode}
                  className={openMode === row.mode ? 'active' : ''}
                  onClick={() => setOpenMode(row.mode)}
                >
                  {MODE_LABEL[row.mode] ?? row.mode}
                </button>
              ))}
            </div>
            {openMode && (
              <table className="eval-table small">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Question</th>
                    <th>R@1</th>
                    <th>R@5</th>
                    <th>MRR</th>
                    <th>Top page</th>
                    <th>Refused</th>
                    <th>ms</th>
                  </tr>
                </thead>
                <tbody>
                  {(run.perQuestion[openMode] ?? []).map((result) => (
                    <tr key={result.id} className={result.answerable && result.recallAt1 === 0 ? 'miss' : ''}>
                      <td>{result.id}</td>
                      <td className="question-cell">{result.question}</td>
                      <td>{result.recallAt1 ? '✓' : '·'}</td>
                      <td>{result.recallAt5 ? '✓' : '·'}</td>
                      <td>{result.mrr.toFixed(2)}</td>
                      <td>
                        {result.topDocId ?? '—'}
                        {result.topPage ? ` p${result.topPage}` : ''}
                      </td>
                      <td>{result.refused ? 'yes' : 'no'}</td>
                      <td>{result.latencyMs}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </section>

          <section>
            <h2>Configuration</h2>
            <pre>{JSON.stringify(run.config, null, 2)}</pre>
            {index.ranker && (
              <>
                <h3>Learned reranker weights</h3>
                <p className="muted">
                  Trained on {index.ranker.trainingPairs} synthetic Arabic questions drawn from the corpus; validation AUC{' '}
                  {index.ranker.validationAuc}. Bias {index.ranker.bias}.
                </p>
                <table className="eval-table small">
                  <thead>
                    <tr>
                      <th>Feature</th>
                      <th>Weight</th>
                    </tr>
                  </thead>
                  <tbody>
                    {index.ranker.featureNames.map((name, i) => (
                      <tr key={name}>
                        <td>{name}</td>
                        <td>{index.ranker!.weights[i]}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </>
            )}
          </section>

          {best && (
            <section>
              <h2>What this configuration does not do</h2>
              <ul className="muted">
                <li>Answers are extracted, not written: no generative model is used, so the text is always a quote from the cited page.</li>
                <li>The corpus is 12 Arabic articles about AI; questions outside that scope should be refused, and {pct(best.falseRefusalRate)} of in-scope questions are refused anyway.</li>
                <li>Page-level retrieval means two answers on the same page share a citation.</li>
              </ul>
            </section>
          )}
        </>
      )}
    </main>
  );
}
