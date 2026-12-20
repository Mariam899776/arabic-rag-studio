/**
 * Answer composition, shared by the server and the browser.
 *
 * The answer is extractive on purpose: every sentence shown is copied from the
 * page that is cited, so a wrong answer can be mis-selected but never invented.
 * The refusal decision is made before any text is built.
 */
import { containsNormalized, normalizeArabic, surfaceTokens } from './arabic';
import { splitSentences } from './chunk';
import type { Answer, Citation, RetrievalMode, SearchHit } from './types';

export const REFUSAL_TEXT =
  'المستندات المتاحة مافيهاش إجابة على السؤال ده. جرب تسأل عن حاجة في الذكاء الاصطناعي أو تعلم الآلة أو البيانات، أو صيغ السؤال بشكل تاني.';

export interface Searchable {
  search(query: string, mode?: RetrievalMode, options?: { topK?: number }): Promise<{ hits: SearchHit[]; timings: Record<string, number> }>;
  vocabCoverage(query: string): number;
}

export interface AnswerOptions {
  threshold?: number;
  mode?: RetrievalMode;
  topK?: number;
  maxCitations?: number;
}

interface ScoredSentence {
  text: string;
  score: number;
  position: number;
}

function scoreSentences(question: string, chunkText: string): ScoredSentence[] {
  const queryTerms = Array.from(new Set(surfaceTokens(question).map((t) => normalizeArabic(t))));
  return splitSentences(chunkText).map((sentence, position) => {
    const normalized = normalizeArabic(sentence);
    let hits = 0;
    for (const term of queryTerms) if (normalized.includes(term)) hits += 1;
    const coverage = queryTerms.length > 0 ? hits / queryTerms.length : 0;
    const positionPrior = 1 / (1 + position * 0.15);
    return { text: sentence, score: coverage * 0.8 + positionPrior * 0.2, position };
  });
}

/** Pull the sentences that answer the question out of the chosen page. */
export function extractAnswer(question: string, chunkText: string): string {
  const scored = scoreSentences(question, chunkText);
  if (scored.length === 0) return chunkText;
  const ranked = [...scored].sort((a, b) => b.score - a.score);
  const chosen = new Set<number>();
  for (const sentence of ranked) {
    if (chosen.size >= 2) break;
    chosen.add(sentence.position);
  }
  const min = Math.min(...chosen);
  const max = Math.max(...chosen);
  const window = scored.slice(min, Math.min(max + 1, scored.length)).map((s) => s.text);
  const text = window.join(' ').trim();
  return text.length > 40 ? text : chunkText;
}

export function buildCitation(question: string, hit: SearchHit): Citation {
  const quote = extractAnswer(question, hit.text);
  return {
    docId: hit.docId,
    docTitle: hit.docTitle,
    page: hit.page,
    chunkId: hit.chunkId,
    quote,
    file: `/corpus/${hit.docId}.pdf`,
  };
}

export async function answerQuestion(
  question: string,
  engine: Searchable,
  options: AnswerOptions = {},
): Promise<Answer> {
  const threshold = options.threshold ?? 0.68;
  const mode = options.mode ?? 'hybrid-rerank';
  const maxCitations = options.maxCitations ?? 2;
  const { hits, timings } = await engine.search(question, mode, { topK: options.topK ?? 5 });
  const best = hits[0];

  const coverage = engine.vocabCoverage(question);
  const terms = Array.from(new Set(surfaceTokens(question).map((t) => normalizeArabic(t))));
  const topText = best ? normalizeArabic(best.text) : '';
  const termCoverage = terms.length > 0 ? terms.filter((t) => topText.includes(t)).length / terms.length : 0;
  const denseTop = best ? Math.max(0, best.dense) : 0;

  // Three signals, each answering a different question: does the corpus speak
  // this question's vocabulary, does the top page contain its terms, and is the
  // page semantically close at all. Absolute relevance scores are not
  // comparable across questions, so they are not used as the gate.
  const confidence = 0.5 * coverage + 0.3 * termCoverage + 0.2 * denseTop;
  timings.vocabCoverage = coverage;
  timings.termCoverage = termCoverage;
  timings.denseTop = denseTop;

  const vocabGate = threshold > 0 ? 0.7 : 0;
  if (!best || coverage < vocabGate || confidence < threshold) {
    return { refused: true, answer: REFUSAL_TEXT, citations: [], confidence, hits, timings };
  }

  const citations: Citation[] = [];
  for (const hit of hits) {
    if (citations.length >= maxCitations) break;
    if (citations.some((c) => c.docId === hit.docId && c.page === hit.page)) continue;
    if (citations.length > 0 && hit.rerank < (hits[0]?.rerank ?? 0) * 0.5) continue;
    const citation = buildCitation(question, hit);
    if (!containsNormalized(hit.text, citation.quote.slice(0, 60))) continue;
    citations.push(citation);
  }

  if (citations.length === 0) {
    return { refused: true, answer: REFUSAL_TEXT, citations: [], confidence, hits, timings };
  }

  const primary = citations[0];
  const extra = citations.slice(1);
  const answer = extra.length
    ? `${primary.quote}\n\nوأيضاً من «${extra[0].docTitle}» صفحة ${extra[0].page}: ${extra[0].quote}`
    : primary.quote;

  return { refused: false, answer, citations, confidence, hits, timings };
}
