import { useEffect, useRef, useState } from 'react';
import { answerQuestion, type AnswerOptions } from '../../shared/answer';
import type { Answer, CorpusDocument, RetrievalMode } from '../../shared/types';
import type { BrowserEngine, Embedder } from '../lib/engine';
import type { LoadedIndex } from '../lib/types';

interface Props {
  engine: BrowserEngine;
  embedder: Embedder;
  embedderState: { status: string; progress: number };
  documents: CorpusDocument[];
  index: LoadedIndex;
}

interface Turn {
  id: number;
  question: string;
  answer: Answer;
  mode: RetrievalMode;
  elapsedMs: number;
}

const EXAMPLES = [
  'ايه الفرق بين التعلم غير المراقب والتعلم المراقب؟',
  'مين اقترح مسرع ضوئي مدمج للمعالجة التلافيفية سنة 2021؟',
  'إزاي الشبكات الخصومية التوليدية بتشتغل؟',
  'كام مصاريف التقديم في جامعة السويدي للتكنولوجيا؟',
];

function pct(value: number): string {
  return `${Math.round(value * 100)}%`;
}

export default function Chat({ engine, embedder, embedderState, documents, index }: Props) {
  const [question, setQuestion] = useState('');
  const [turns, setTurns] = useState<Turn[]>([]);
  const [busy, setBusy] = useState(false);
  const [openTrace, setOpenTrace] = useState<number | null>(null);
  const [threshold, setThreshold] = useState(0.68);
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    void embedder.warmUp();
  }, [embedder]);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
  }, [turns.length, busy]);

  const smart = embedderState.status === 'ready';

  async function ask(text: string) {
    const trimmed = text.trim();
    if (!trimmed || busy) return;
    setBusy(true);
    setQuestion('');
    const started = performance.now();
    const mode: RetrievalMode = smart ? 'hybrid-rerank' : 'bm25';
    const options: AnswerOptions = { mode, threshold: smart ? threshold : 0 };
    try {
      const answer = await answerQuestion(trimmed, engine, options);
      setTurns((prev) => [
        ...prev,
        { id: Date.now(), question: trimmed, answer, mode, elapsedMs: Math.round(performance.now() - started) },
      ]);
    } finally {
      setBusy(false);
    }
  }

  return (
    <main className="chat">
      <section className="hero">
        <h1>Ask anything in the documents</h1>
        <p>
          {documents.length} Arabic documents, {index.meta.chunks} chunks. Keyword search plus meaning search, reranked before a page is chosen. Every answer carries the document and the page it came from.
        </p>
        <div className="engine-status">
          {embedderState.status === 'ready' && <span className="pill ok">Semantic search ready</span>}
          {embedderState.status === 'loading' && (
            <span className="pill">
              Loading the search model ({pct(embedderState.progress)}), keyword search only for now
            </span>
          )}
          {embedderState.status === 'idle' && <span className="pill">Starting the model download…</span>}
          {embedderState.status === 'error' && (
            <span className="pill warn">The model would not load, keyword search still works</span>
          )}
        </div>
      </section>

      <section className="threshold">
        <label>
          Refusal threshold: <strong>{threshold.toFixed(2)}</strong>
          <input
            type="range"
            min={0.3}
            max={0.95}
            step={0.01}
            value={threshold}
            onChange={(event) => setThreshold(Number(event.target.value))}
          />
        </label>
        <span>
          The default threshold was tuned on a separate development set. Raise it and the system refuses more often; try an off-topic question and watch the difference.
        </span>
      </section>

      {turns.length === 0 && (
        <section className="examples">
          {EXAMPLES.map((example) => (
            <button key={example} className="example" onClick={() => void ask(example)}>
              {example}
            </button>
          ))}
        </section>
      )}

      <section className="turns">
        {turns.map((turn) => (
          <article key={turn.id} className="turn">
            <div className="bubble question" dir="rtl">{turn.question}</div>
            <div className={`bubble answer ${turn.answer.refused ? 'refused' : ''}`}>
              {turn.answer.refused ? (
                <>
                  <div className="answer-head">
                    <span className="badge refused-badge">No answer in the documents</span>
                  </div>
                  <p dir="rtl">{turn.answer.answer}</p>
                  {turn.answer.hits.length > 0 && (
                    <div className="closest">
                      <span>Closest passages found, not an answer:</span>
                      {turn.answer.hits.slice(0, 3).map((hit) => (
                        <a key={`${hit.docId}-${hit.page}`} href={`corpus/${hit.docId}.pdf#page=${hit.page}`} target="_blank" rel="noreferrer">
                          <span dir="rtl">{hit.docTitle}</span> · page {hit.page}
                        </a>
                      ))}
                    </div>
                  )}
                </>
              ) : (
                <>
                  <div className="answer-head">
                    <span className="badge">Answer from the documents</span>
                    <span className="confidence" title="Confidence = question term coverage + page coverage + semantic proximity">
                      confidence {pct(turn.answer.confidence)}
                    </span>
                  </div>
                  <blockquote dir="rtl">{turn.answer.answer}</blockquote>
                  <div className="citations">
                    {turn.answer.citations.map((citation, i) => (
                      <a
                        key={citation.chunkId}
                        className="citation"
                        href={`corpus/${citation.docId}.pdf#page=${citation.page}`}
                        target="_blank"
                        rel="noreferrer"
                      >
                        <span className="citation-index">[{i + 1}]</span>
                        <span>
                          <strong dir="rtl">{citation.docTitle}</strong>
                          <small>page {citation.page}</small>
                        </span>
                      </a>
                    ))}
                  </div>
                </>
              )}

              <button className="trace-toggle" onClick={() => setOpenTrace(openTrace === turn.id ? null : turn.id)}>
                {openTrace === turn.id ? 'Hide retrieval details' : 'Why this answer? Show retrieval details'}
              </button>

              {openTrace === turn.id && (
                <div className="trace">
                  <table>
                    <thead>
                      <tr>
                        <th>#</th>
                        <th>Document</th>
                        <th>Page</th>
                        <th>BM25</th>
                        <th>Dense</th>
                        <th>RRF</th>
                        <th>Rerank</th>
                      </tr>
                    </thead>
                    <tbody>
                      {turn.answer.hits.map((hit) => (
                        <tr key={hit.chunkId} className={hit.rank === 1 ? 'top' : ''}>
                          <td>{hit.rank}</td>
                          <td dir="rtl">{hit.docTitle}</td>
                          <td>{hit.page}</td>
                          <td>{hit.bm25.toFixed(2)}</td>
                          <td>{hit.dense.toFixed(3)}</td>
                          <td>{hit.rrf.toFixed(4)}</td>
                          <td>{hit.rerank.toFixed(3)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  <p className="timing">
                    {turn.mode === 'hybrid-rerank' ? 'Hybrid search + reranking' : 'Keyword search (model still loading)'} ·{' '}
                    {turn.elapsedMs} ms · refusal threshold {turn.mode === 'hybrid-rerank' ? threshold.toFixed(2)  : 'off'}
                  </p>
                  {turn.answer.hits[0] && (
                    <details>
                      <summary>Text of the page the answer came from</summary>
                      <p className="page-text" dir="rtl">{turn.answer.hits[0].text}</p>
                    </details>
                  )}
                </div>
              )}
            </div>
          </article>
        ))}
        {busy && (
          <div className="bubble answer loading">
            <div className="spinner small" /> Searching the documents…
          </div>
        )}
        <div ref={endRef} />
      </section>

      <form
        className="composer"
        onSubmit={(event) => {
          event.preventDefault();
          void ask(question);
        }}
      >
        <input
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          placeholder="Ask in Arabic, Egyptian or standard…"
          aria-label="Your question"
        />
        <button type="submit" disabled={busy || !question.trim()}>
          Ask
        </button>
      </form>

    </main>
  );
}
