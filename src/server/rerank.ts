/**
 * Cross-encoder reranker (bge-reranker-base, multilingual, ONNX).
 *
 * A bi-encoder compares a question and a passage independently, so it can only
 * be as precise as two separate summaries allow. A cross-encoder reads the pair
 * together and scores relevance directly, which is why it goes last: it is
 * slower per candidate, so it only ever sees the handful that survived fusion.
 */
import { AutoModelForSequenceClassification, AutoTokenizer, env } from '@huggingface/transformers';
import { surfaceTokens } from '../shared/arabic';

env.cacheDir = process.env.TRANSFORMERS_CACHE ?? '.cache/transformers';

export const RERANK_MODEL = process.env.RERANK_MODEL ?? 'Xenova/bge-reranker-base';
const MAX_PAIR_TOKENS = Number(process.env.RERANK_MAX_TOKENS ?? 512);

type Tokenizer = Awaited<ReturnType<typeof AutoTokenizer.from_pretrained>>;
type Classifier = Awaited<ReturnType<typeof AutoModelForSequenceClassification.from_pretrained>>;

let state: Promise<{ tokenizer: Tokenizer; model: Classifier } | null> | null = null;

async function load(): Promise<{ tokenizer: Tokenizer; model: Classifier } | null> {
  try {
    const [tokenizer, model] = await Promise.all([
      AutoTokenizer.from_pretrained(RERANK_MODEL),
      AutoModelForSequenceClassification.from_pretrained(RERANK_MODEL, { dtype: 'q8' }),
    ]);
    return { tokenizer, model };
  } catch (error) {
    console.error('reranker unavailable, falling back to feature scoring:', error);
    return null;
  }
}

export function getReranker(): Promise<{ tokenizer: Tokenizer; model: Classifier } | null> {
  if (!state) state = load();
  return state;
}

function sigmoid(x: number): number {
  return 1 / (1 + Math.exp(-x));
}

/**
 * Feature fallback used when the cross-encoder cannot load (offline build, CI).
 * It is deliberately simple and clearly weaker: query-term coverage of the
 * passage plus a length prior. The eval harness reports which one ran.
 */
export function featureScore(query: string, passage: string, dense: number): number {
  const queryTerms = Array.from(new Set(surfaceTokens(query)));
  if (queryTerms.length === 0) return 0;
  const passageText = passage.toLowerCase();
  const covered = queryTerms.filter((t) => passageText.includes(t)).length;
  const coverage = covered / queryTerms.length;
  return 0.65 * coverage + 0.35 * dense;
}

export async function rerankPairs(query: string, passages: string[]): Promise<number[] | null> {
  const reranker = await getReranker();
  if (!reranker) return null;
  const scores: number[] = [];
  for (const passage of passages) {
    const inputs = await reranker.tokenizer(query, {
      text_pair: passage,
      padding: true,
      truncation: true,
      max_length: MAX_PAIR_TOKENS,
    });
    const output = (await reranker.model(inputs)) as unknown as { logits: { data: Float32Array } };
    scores.push(sigmoid(Number(output.logits.data[0])));
  }
  return scores;
}
