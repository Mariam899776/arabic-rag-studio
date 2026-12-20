/**
 * Features for the learned reranker.
 *
 * The reranker scores a page that has already survived fusion. Each feature is
 * something a human would check when deciding whether a page answers the
 * question: does it contain the query's words, does it contain them together,
 * does the title mention the topic, and how do the two retrievers feel about it.
 * Weights are trained offline (scripts/train-ranker.ts) on synthetic Arabic
 * questions drawn from the corpus itself.
 */
import { normalizeArabic, rawTokens, surfaceTokens } from '../shared/arabic';

export const FEATURE_NAMES = [
  'rrfNormalised',
  'denseScore',
  'bm25Log',
  'termCoverage',
  'exactPhrase',
  'bigramOverlap',
  'proximity',
  'titleMatch',
  'lengthNorm',
  'fusionRank',
] as const;

export interface FeatureInput {
  query: string;
  pageText: string;
  docTitle: string;
  dense: number;
  bm25: number;
  rrf: number;
  maxRrf: number;
  fusionRank: number;
}

function queryTerms(query: string): string[] {
  return Array.from(new Set(surfaceTokens(query).map((t) => normalizeArabic(t))));
}

/** Smallest window of words that covers at least 60% of the query's distinct terms. */
function proximityScore(query: string, pageText: string): number {
  const terms = queryTerms(query);
  if (terms.length === 0) return 0;
  const words = rawTokens(pageText);
  const positions: number[] = [];
  words.forEach((word, index) => {
    if (terms.some((t) => word.includes(t))) positions.push(index);
  });
  if (positions.length === 0) return 0;
  const needed = Math.max(1, Math.ceil(terms.length * 0.6));
  let best = Number.POSITIVE_INFINITY;
  for (let i = 0; i + needed - 1 < positions.length; i += 1) {
    best = Math.min(best, positions[i + needed - 1] - positions[i] + 1);
  }
  return 1 / (1 + best / 10);
}

export function extractFeatures(input: FeatureInput): number[] {
  const page = normalizeArabic(input.pageText).toLowerCase();
  const terms = queryTerms(input.query);
  const covered = terms.filter((t) => page.includes(t)).length;
  const coverage = terms.length > 0 ? covered / terms.length : 0;

  const queryWords = rawTokens(input.query);
  let bigrams = 0;
  let bigramHits = 0;
  for (let i = 0; i + 1 < queryWords.length; i += 1) {
    bigrams += 1;
    const pair = `${normalizeArabic(queryWords[i])} ${normalizeArabic(queryWords[i + 1])}`;
    if (page.includes(pair)) bigramHits += 1;
  }
  const bigramOverlap = bigrams > 0 ? bigramHits / bigrams : 0;

  const title = normalizeArabic(input.docTitle).toLowerCase();
  const titleHits = terms.filter((t) => title.includes(t)).length;
  const titleMatch = terms.length > 0 ? titleHits / terms.length : 0;

  const phrase = terms.length > 1 && page.includes(normalizeArabic(input.query).toLowerCase()) ? 1 : 0;

  return [
    input.maxRrf > 0 ? input.rrf / input.maxRrf : 0,
    input.dense,
    Math.log1p(input.bm25) / 6,
    coverage,
    phrase,
    bigramOverlap,
    proximityScore(input.query, input.pageText),
    titleMatch,
    Math.log1p(input.pageText.length) / 8,
    1 / (1 + input.fusionRank),
  ];
}

export interface RankerWeights {
  featureNames: string[];
  weights: number[];
  bias: number;
  trainedAt: string;
  trainingPairs: number;
  validationAuc: number;
  note: string;
}

export function scoreFeatures(weights: RankerWeights, features: number[]): number {
  let z = weights.bias;
  for (let i = 0; i < features.length; i += 1) z += weights.weights[i] * features[i];
  return 1 / (1 + Math.exp(-z));
}
