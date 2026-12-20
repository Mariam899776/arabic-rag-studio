/**
 * Okapi BM25 over pre-tokenised Arabic chunks.
 *
 * Written directly rather than delegated to a search engine because the corpus
 * is small, the whole index fits in memory, and the evaluation harness needs to
 * switch the lexical half of retrieval on and off to measure its contribution.
 */
export interface BM25Options {
  k1?: number;
  b?: number;
}

export interface BM25Result {
  index: number;
  score: number;
}

export class BM25Index {
  readonly k1: number;
  readonly b: number;
  private readonly docs: string[][];
  private readonly docFreq = new Map<string, number>();
  private readonly termFreqs: Map<string, number>[] = [];
  private readonly docLengths: number[] = [];
  private readonly avgDocLength: number;

  constructor(docs: string[][], options: BM25Options = {}) {
    this.k1 = options.k1 ?? 1.5;
    this.b = options.b ?? 0.75;
    this.docs = docs;
    for (const tokens of docs) {
      const tf = new Map<string, number>();
      for (const token of tokens) tf.set(token, (tf.get(token) ?? 0) + 1);
      this.termFreqs.push(tf);
      this.docLengths.push(tokens.length);
      for (const term of tf.keys()) this.docFreq.set(term, (this.docFreq.get(term) ?? 0) + 1);
    }
    const total = this.docLengths.reduce((a, b) => a + b, 0);
    this.avgDocLength = docs.length > 0 ? total / docs.length : 0;
  }

  private idf(term: string): number {
    const n = this.docs.length;
    const df = this.docFreq.get(term) ?? 0;
    // BM25+ style positive IDF so a term that appears everywhere scores ~0, never negative.
    return Math.log(1 + (n - df + 0.5) / (df + 0.5));
  }

  search(queryTokens: string[], limit = 50): BM25Result[] {
    const unique = Array.from(new Set(queryTokens));
    const scores = new Array<number>(this.docs.length).fill(0);
    for (const term of unique) {
      const idf = this.idf(term);
      if (idf <= 0) continue;
      for (let i = 0; i < this.docs.length; i += 1) {
        const tf = this.termFreqs[i].get(term);
        if (!tf) continue;
        const norm = 1 - this.b + (this.b * this.docLengths[i]) / (this.avgDocLength || 1);
        scores[i] += idf * ((tf * (this.k1 + 1)) / (tf + this.k1 * norm));
      }
    }
    return scores
      .map((score, index) => ({ index, score }))
      .filter((r) => r.score > 0)
      .sort((a, b) => b.score - a.score)
      .slice(0, limit);
  }

  hasTerm(term: string): boolean {
    return this.docFreq.has(term);
  }

  get size(): number {
    return this.docs.length;
  }
}

/**
 * Reciprocal Rank Fusion. Rank-based, so BM25 (unbounded) and cosine
 * similarity (0..1) can be combined without pretending their scores are
 * comparable.
 */
export function reciprocalRankFusion(rankings: string[][], k = 60): Map<string, number> {
  const fused = new Map<string, number>();
  for (const ranking of rankings) {
    ranking.forEach((id, rank) => {
      fused.set(id, (fused.get(id) ?? 0) + 1 / (k + rank + 1));
    });
  }
  return fused;
}

export function cosine(a: Float32Array, b: Float32Array): number {
  let dot = 0;
  for (let i = 0; i < a.length; i += 1) dot += a[i] * b[i];
  return dot;
}
