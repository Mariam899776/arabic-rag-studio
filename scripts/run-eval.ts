/**
 * Runs the evaluation: calibrate the refusal threshold on the dev split, then
 * score the four retrieval configurations on the held-out test split and write
 * the numbers to data/eval/results.json (the admin page reads that file).
 */
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import type { EvalQuestion, EvalRun, EvalSummary, QuestionResult, RetrievalMode } from '../src/shared/types';
import { answerQuestion } from '../src/shared/answer';
import { calibrateThreshold, runEvaluation } from '../src/server/evaluate';
import { loadIndex, loadRanker, Retriever } from '../src/server/retrieval';
import { EMBEDDING_MODEL } from '../src/server/embed';
import { RERANK_MODEL } from '../src/server/rerank';

const ROOT = path.resolve(import.meta.dirname, '..');
const MODES: RetrievalMode[] = ['bm25', 'dense', 'hybrid', 'hybrid-rerank'];

function pct(value: number): string {
  return `${(value * 100).toFixed(1)}%`;
}

async function main() {
  const started = Date.now();
  const retriever = new Retriever(loadIndex(ROOT), { ranker: loadRanker(ROOT) });
  const all = JSON.parse(readFileSync(path.join(ROOT, 'data/eval/questions.json'), 'utf8')) as {
    questions: EvalQuestion[];
  };
  const dev = all.questions.filter((q) => q.split === 'dev');
  const test = all.questions.filter((q) => q.split === 'test');
  console.log(`index: ${JSON.stringify(retriever.stats)}`);
  console.log(`dev=${dev.length} test=${test.length}`);

  // Calibrate refusal on dev only; the test split stays untouched.
  const devAnswerable = [];
  const devUnanswerable = [];
  for (const question of dev) {
    const answer = await answerQuestion(question.question, retriever, { threshold: -1 });
    const point = { confidence: answer.confidence };
    if (question.answerable) devAnswerable.push(point);
    else devUnanswerable.push(point);
  }
  const calibration = calibrateThreshold(devAnswerable, devUnanswerable);
  console.log(
    `dev confidence: answerable=[${devAnswerable.map((d) => d.confidence.toFixed(2)).join(', ')}] ` +
      `unanswerable=[${devUnanswerable.map((d) => d.confidence.toFixed(2)).join(', ')}]`,
  );
  console.log(`calibrated threshold=${calibration.threshold.toFixed(2)} rule=${calibration.rule} devBalancedAccuracy=${calibration.balancedAccuracy.toFixed(3)}`);

  const summaries: EvalSummary[] = [];
  const perQuestion: Record<string, QuestionResult[]> = {};
  for (const mode of MODES) {
    const { summary, results } = await runEvaluation(retriever, {
      mode,
      questions: test,
      threshold: calibration.threshold,
      scoreAnswers: mode === 'hybrid-rerank',
    });
    summaries.push(summary);
    perQuestion[mode] = results;
    console.log(
      `${mode.padEnd(14)} R@1=${pct(summary.recallAt1)} R@5=${pct(summary.recallAt5)} MRR=${summary.mrr.toFixed(3)} ` +
        `cite=${pct(summary.citationAccuracy)} answer=${pct(summary.answerAccuracy)} ` +
        `refusal=${pct(summary.refusalAccuracy)} falseRefusal=${pct(summary.falseRefusalRate)} ` +
        `p50=${summary.latencyP50Ms}ms`,
    );
  }

  const run: EvalRun = {
    id: new Date().toISOString(),
    createdAt: new Date().toISOString(),
    config: {
      embeddingModel: EMBEDDING_MODEL,
      bm25: { k1: 1.5, b: 0.75 },
      rrfK: 60,
      rerankTopN: 16,
      refusalThreshold: calibration.threshold,
      candidateDepth: 40,
    },
    summaries,
    perQuestion,
    dataset: { dev: dev.length, test: test.length },
  };

  const dir = path.join(ROOT, 'data/eval');
  mkdirSync(dir, { recursive: true });
  writeFileSync(path.join(dir, 'results.json'), JSON.stringify(run, null, 2), 'utf8');
  writeFileSync(
    path.join(dir, 'config.json'),
    JSON.stringify(
      {
        refusalThreshold: calibration.threshold,
        devBalancedAccuracy: calibration.balancedAccuracy,
        rerankModel: RERANK_MODEL,
        calibratedAt: run.createdAt,
        fallbackThreshold: 0.68,
      },
      null,
      2,
    ),
    'utf8',
  );
  console.log(`wrote data/eval/results.json in ${((Date.now() - started) / 1000).toFixed(1)}s`);
}

main();
