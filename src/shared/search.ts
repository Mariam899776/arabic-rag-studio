/**
 * The retrieval pipeline, independent of where it runs.
 *
 * The Node server and the browser both call this function, so the numbers in
 * the evaluation report describe exactly the code path a visitor exercises.
 * Everything platform-specific (loading files, running the ONNX model) is
 * injected.
 */
import { BM25Index, cosine, reciprocalRankFusion } from './bm25';
import { tokenize } from './arabic';
import { extractFeatures, scoreFeatures, type RankerWeights } from './features';
import type { Chunk, RetrievalMode, SearchHit } from './types';

export interface SearchDeps {
  chunks: Chunk[];
  vectors: Float32Array[];
  pageText: (docId: string, page: number) => string;
  bm25: BM25Index;
  ranker: RankerWeights | null;
  embedQuery: (query: string) => Promise<Float32Array>;
  /** Optional cross-encoder; returns null when the model is not available. */
  crossEncode?: (query: string, passages: string[]) => Promise<number[] | null>;
}

export interface SearchOptions {
  depth?: number;
  rerankTopN?: number;
  topK?: number;
}

const DEFAULTS: Required<SearchOptions> = { depth: 40, rerankTopN: 16, topK: 6 };

function featureFallback(query: string, passage: string, dense: number): number {
  const terms = new Set(tokenize(query));
  if (terms.size === 0) return 0;
  const text = passage.toLowerCase();
  let hits = 0;
  for (const term of terms) if (text.includes(term)) hits += 1;
  return 0.65 * (hits / terms.size) + 0.35 * dense;
}

export async function runSearch(
  deps: SearchDeps,
  query: string,
  mode: RetrievalMode = 'hybrid-rerank',
  options: SearchOptions = {},
): Promise<{ hits: SearchHit[]; timings: Record<string, number> }> {
  const opts = { ...DEFAULTS, ...options };
  const timings: Record<string, number> = {};
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();

  const lexicalHits = mode === 'dense' ? [] : deps.bm25.search(tokenize(query), opts.depth);
  timings.bm25 = 0;

  let denseHits: { index: number; score: number }[] = [];
  if (mode !== 'bm25') {
    const t1 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const queryVector = await deps.embedQuery(query);
    denseHits = deps.vectors
      .map((vec, index) => ({ index, score: cosine(queryVector, vec) }))
      .sort((a, b) => b.score - a.score)
      .slice(0, opts.depth);
    timings.dense = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t1;
  }

  const byIndex = new Map<number, SearchHit>();
  const toHit = (index: number): SearchHit => {
    const chunk = deps.chunks[index];
    const existing = byIndex.get(index);
    if (existing) return existing;
    const hit: SearchHit = {
      chunkId: chunk.id,
      docId: chunk.docId,
      docTitle: chunk.docTitle,
      page: chunk.page,
      text: deps.pageText(chunk.docId, chunk.page) || chunk.text,
      bm25: 0,
      dense: 0,
      rrf: 0,
      rerank: 0,
      rank: 0,
    };
    byIndex.set(index, hit);
    return hit;
  };

  for (const { index, score } of lexicalHits) toHit(index).bm25 = score;
  for (const { index, score } of denseHits) toHit(index).dense = score;

  let ordered: SearchHit[];
  if (mode === 'bm25') {
    ordered = lexicalHits.map((r) => toHit(r.index));
  } else if (mode === 'dense') {
    ordered = denseHits.map((r) => toHit(r.index));
  } else {
    const fused = reciprocalRankFusion([
      lexicalHits.map((r) => deps.chunks[r.index].id),
      denseHits.map((r) => deps.chunks[r.index].id),
    ]);
    for (const hit of byIndex.values()) hit.rrf = fused.get(hit.chunkId) ?? 0;
    ordered = Array.from(byIndex.values()).sort((a, b) => b.rrf - a.rrf);
  }

  // Collapse to one candidate per page before reranking: the citation unit is
  // the page, so the reranker should read the page.
  const pageCandidates: SearchHit[] = [];
  const seen = new Set<string>();
  for (const hit of ordered) {
    const key = `${hit.docId}:${hit.page}`;
    if (seen.has(key)) continue;
    seen.add(key);
    pageCandidates.push(hit);
  }

  if (mode === 'hybrid-rerank' && pageCandidates.length > 0) {
    const t3 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const candidates = pageCandidates.slice(0, opts.rerankTopN);
    const maxRrf = Math.max(...candidates.map((c) => c.rrf), 1e-6);
    const crossScores = deps.crossEncode
      ? await deps.crossEncode(query, candidates.map((c) => c.text.slice(0, 1500)))
      : null;
    candidates.forEach((candidate, i) => {
      if (crossScores) {
        candidate.rerank = crossScores[i];
      } else if (deps.ranker) {
        candidate.rerank = scoreFeatures(
          deps.ranker,
          extractFeatures({
            query,
            pageText: candidate.text,
            docTitle: candidate.docTitle,
            dense: candidate.dense,
            bm25: candidate.bm25,
            rrf: candidate.rrf,
            maxRrf,
            fusionRank: i,
          }),
        );
      } else {
        candidate.rerank = featureFallback(query, candidate.text, Math.max(0, candidate.dense));
      }
    });
    timings.rerank = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t3;
    ordered = [...candidates].sort((a, b) => b.rerank - a.rerank);
  } else {
    timings.rerank = 0;
    ordered = pageCandidates;
    for (const hit of ordered) hit.rerank = hit.dense;
  }

  const hits = ordered.slice(0, opts.topK);
  hits.forEach((hit, i) => {
    hit.rank = i + 1;
  });
  timings.total = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
  return { hits, timings };
}
