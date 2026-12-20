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
        <h1>اسأل عن أي حاجة في المستندات</h1>
        <p>
          {documents.length} مستند عربي، {index.meta.chunks} مقطع، بحث بالكلمات + بحث بالمعنى، وإعادة ترتيب قبل ما تختار الصفحة. كل
          إجابة معاها المستند والصفحة اللي اتاخدت منها.
        </p>
        <div className="engine-status">
          {embedderState.status === 'ready' && <span className="pill ok">البحث الذكي جاهز</span>}
          {embedderState.status === 'loading' && (
            <span className="pill">
              بنحمّل نموذج البحث ({pct(embedderState.progress)}) — دلوقتي بندور بالكلمات بس
            </span>
          )}
          {embedderState.status === 'idle' && <span className="pill">بنبدأ تحميل النموذج…</span>}
          {embedderState.status === 'error' && (
            <span className="pill warn">النموذج مش راضي يتحمل — البحث بالكلمات شغال</span>
          )}
        </div>
      </section>

      <section className="threshold">
        <label>
          عتبة الرفض: <strong>{threshold.toFixed(2)}</strong>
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
          العتبة الافتراضية اتحسبت على مجموعة تطوير منفصلة. كل ما ترفعها النظام يرفض أكتر — جرّب سؤال بره الموضوع وشوف الفرق.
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
            <div className="bubble question">{turn.question}</div>
            <div className={`bubble answer ${turn.answer.refused ? 'refused' : ''}`}>
              {turn.answer.refused ? (
                <>
                  <div className="answer-head">
                    <span className="badge refused-badge">مفيش إجابة في المستندات</span>
                  </div>
                  <p>{turn.answer.answer}</p>
                  {turn.answer.hits.length > 0 && (
                    <div className="closest">
                      <span>أقرب حاجة لقيتها (مش إجابة):</span>
                      {turn.answer.hits.slice(0, 3).map((hit) => (
                        <a key={`${hit.docId}-${hit.page}`} href={`corpus/${hit.docId}.pdf#page=${hit.page}`} target="_blank" rel="noreferrer">
                          {hit.docTitle} — صفحة {hit.page}
                        </a>
                      ))}
                    </div>
                  )}
                </>
              ) : (
                <>
                  <div className="answer-head">
                    <span className="badge">إجابة من المستندات</span>
                    <span className="confidence" title="درجة الثقة = تغطية مفردات السؤال + تغطية الصفحة + القرب الدلالي">
                      ثقة {pct(turn.answer.confidence)}
                    </span>
                  </div>
                  <blockquote>{turn.answer.answer}</blockquote>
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
                          <strong>{citation.docTitle}</strong>
                          <small>صفحة {citation.page}</small>
                        </span>
                      </a>
                    ))}
                  </div>
                </>
              )}

              <button className="trace-toggle" onClick={() => setOpenTrace(openTrace === turn.id ? null : turn.id)}>
                {openTrace === turn.id ? 'اقفل تفاصيل الاسترجاع' : 'ليه الإجابة دي؟ شوف تفاصيل الاسترجاع'}
              </button>

              {openTrace === turn.id && (
                <div className="trace">
                  <table>
                    <thead>
                      <tr>
                        <th>#</th>
                        <th>المستند</th>
                        <th>صفحة</th>
                        <th>BM25</th>
                        <th>تشابه</th>
                        <th>RRF</th>
                        <th>إعادة ترتيب</th>
                      </tr>
                    </thead>
                    <tbody>
                      {turn.answer.hits.map((hit) => (
                        <tr key={hit.chunkId} className={hit.rank === 1 ? 'top' : ''}>
                          <td>{hit.rank}</td>
                          <td>{hit.docTitle}</td>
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
                    {turn.mode === 'hybrid-rerank' ? 'بحث هجين + إعادة ترتيب' : 'بحث بالكلمات (النموذج لسه بيتحمل)'} ·{' '}
                    {turn.elapsedMs} مللي ثانية · عتبة الرفض {turn.mode === 'hybrid-rerank' ? threshold.toFixed(2) : 'معطلة'}
                  </p>
                  {turn.answer.hits[0] && (
                    <details>
                      <summary>نص الصفحة اللي اتاخدت منها الإجابة</summary>
                      <p className="page-text">{turn.answer.hits[0].text}</p>
                    </details>
                  )}
                </div>
              )}
            </div>
          </article>
        ))}
        {busy && (
          <div className="bubble answer loading">
            <div className="spinner small" /> بندور في المستندات…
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
          placeholder="اكتب سؤالك بالمصري أو بالفصحى…"
          aria-label="سؤالك"
        />
        <button type="submit" disabled={busy || !question.trim()}>
          اسأل
        </button>
      </form>

    </main>
  );
}
