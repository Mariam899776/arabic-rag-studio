/**
 * Evaluation harness.
 *
 * One question set, four retrieval configurations, and metrics that separate
 * the things that can go wrong independently: did we find the right page, did
 * we rank it first, did we cite it, did the extracted answer contain the gold
 * phrase, and did we refuse when we should have.
 */
import { normalizeArabic } from '../shared/arabic';
import type { EvalQuestion, EvalSummary, QuestionResult, RetrievalMode } from '../shared/types';
import { answerQuestion } from '../shared/answer';
import type { Retriever } from './retrieval';

export interface RunOptions {
  mode: RetrievalMode;
  threshold?: number;
  questions: EvalQuestion[];
  /** Answer quality only makes sense for the configuration the app actually serves. */
  scoreAnswers?: boolean;
}

function percentile(values: number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const index = Math.min(sorted.length - 1, Math.max(0, Math.ceil((p / 100) * sorted.length) - 1));
  return sorted[index];
}

function pageMatches(result: QuestionResult, question: EvalQuestion): boolean {
  if (!question.docId || !question.goldPages) return false;
  return result.topDocId === question.docId && question.goldPages.includes(result.topPage ?? -1);
}

export async function runEvaluation(retriever: Retriever, options: RunOptions): Promise<{
  summary: EvalSummary;
  results: QuestionResult[];
}> {
  const results: QuestionResult[] = [];
  const scoreAnswers = options.scoreAnswers ?? options.mode === 'hybrid-rerank';

  for (const question of options.questions) {
    const started = performance.now();
    const answer = await answerQuestion(question.question, retriever, {
      mode: options.mode,
      threshold: options.threshold,
    });
    const latency = performance.now() - started;

    const hits = answer.hits;
    const firstCorrect = hits.findIndex(
      (hit) => hit.docId === question.docId && (question.goldPages ?? []).includes(hit.page),
    );
    const top = hits[0];
    const result: QuestionResult = {
      id: question.id,
      question: question.question,
      answerable: question.answerable,
      refused: answer.refused,
      recallAt1: firstCorrect === 0 ? 1 : 0,
      recallAt5: firstCorrect >= 0 ? 1 : 0,
      mrr: firstCorrect >= 0 ? 1 / (firstCorrect + 1) : 0,
      citationCorrect: 0,
      answerCorrect: 0,
      refusalCorrect: 0,
      topDocId: top?.docId ?? null,
      topPage: top?.page ?? null,
      latencyMs: Math.round(latency),
    };

    if (question.answerable) {
      const citation = answer.citations[0];
      result.citationCorrect =
        citation && citation.docId === question.docId && (question.goldPages ?? []).includes(citation.page) ? 1 : 0;
      if (scoreAnswers && question.goldSpan) {
        const haystack = normalizeArabic(answer.refused ? '' : answer.answer);
        result.answerCorrect = haystack.includes(normalizeArabic(question.goldSpan)) ? 1 : 0;
      }
      result.refusalCorrect = answer.refused ? 0 : 1;
    } else {
      result.refusalCorrect = answer.refused ? 1 : 0;
      result.citationCorrect = 0;
      result.answerCorrect = 0;
    }
    if (pageMatches(result, question) === false) result.recallAt1 = result.recallAt1; // explicit: no-op guard for readability
    results.push(result);
  }

  const answerable = results.filter((r) => r.answerable);
  const unanswerable = results.filter((r) => !r.answerable);
  const mean = (values: number[]) => (values.length ? values.reduce((a, b) => a + b, 0) / values.length : 0);
  const latencies = results.map((r) => r.latencyMs);

  const summary: EvalSummary = {
    mode: options.mode,
    questions: results.length,
    answerable: answerable.length,
    unanswerable: unanswerable.length,
    recallAt1: mean(answerable.map((r) => r.recallAt1)),
    recallAt5: mean(answerable.map((r) => r.recallAt5)),
    mrr: mean(answerable.map((r) => r.mrr)),
    citationAccuracy: mean(answerable.map((r) => r.citationCorrect)),
    answerAccuracy: scoreAnswers ? mean(answerable.map((r) => r.answerCorrect)) : 0,
    refusalAccuracy: mean(unanswerable.map((r) => r.refusalCorrect)),
    falseRefusalRate: 1 - mean(answerable.map((r) => r.refusalCorrect)),
    latencyP50Ms: percentile(latencies, 50),
    latencyP95Ms: percentile(latencies, 95),
  };
  return { summary, results };
}

/**
 * Pick the refusal threshold on the dev split.
 *
 * The rule: refuse as much as possible without refusing questions the corpus
 * can actually answer. So we take the highest threshold that keeps every dev
 * answerable question above the line, then fall back to balanced accuracy if
 * the dev set gives no such threshold. The test split is never consulted.
 */
export function calibrateThreshold(
  answerable: { confidence: number }[],
  unanswerable: { confidence: number }[],
  candidates: number[] = Array.from({ length: 37 }, (_, i) => 0.30 + i * 0.02),
): { threshold: number; balancedAccuracy: number; rule: string } {
  const minAnswerable = answerable.length > 0 ? Math.min(...answerable.map((a) => a.confidence)) : 0;
  const keepAll = candidates.filter((t) => t < minAnswerable).sort((a, b) => b - a)[0];
  const score = (threshold: number) => {
    const keepRight = answerable.filter((a) => a.confidence >= threshold).length / (answerable.length || 1);
    const refuseRight = unanswerable.filter((u) => u.confidence < threshold).length / (unanswerable.length || 1);
    return (keepRight + refuseRight) / 2;
  };
  if (keepAll !== undefined) {
    return { threshold: Number(keepAll.toFixed(2)), balancedAccuracy: score(keepAll), rule: 'max-refusal-without-refusing-answerable' };
  }
  let best = { threshold: 0.55, balancedAccuracy: -1, rule: 'balanced-accuracy' };
  for (const threshold of candidates) {
    const balanced = score(threshold);
    if (balanced > best.balancedAccuracy) best = { threshold, balancedAccuracy: balanced, rule: 'balanced-accuracy' };
  }
  return best;
}
