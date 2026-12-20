/**
 * Node-side wiring for the shared retrieval pipeline: load the artifacts from
 * disk, build the BM25 index once, and hand the browser-identical search core
 * an embedder plus the learned ranker.
 */
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { BM25Index } from '../shared/bm25';
import { tokenize } from '../shared/arabic';
import { runSearch, type SearchDeps, type SearchOptions } from '../shared/search';
import type { RankerWeights } from '../shared/features';
import type { Chunk, CorpusDocument, PageRecord, RetrievalMode, SearchHit } from '../shared/types';
import type { Searchable } from '../shared/answer';
import { embedQuery, EMBEDDING_DIM, EMBEDDING_MODEL } from './embed';
import { rerankPairs } from './rerank';

export interface IndexBundle {
  chunks: Chunk[];
  vectors: Float32Array[];
  documents: CorpusDocument[];
  pageText: Map<string, string>;
  meta: { embeddingModel: string; dim: number; builtAt: string; chunks: number; pages: number };
}

export function decodeVectors(base64: string, dim: number): Float32Array[] {
  const buffer = Buffer.from(base64, 'base64');
  const flat = new Float32Array(buffer.buffer, buffer.byteOffset, buffer.byteLength / 4);
  const count = Math.floor(flat.length / dim);
  const out: Float32Array[] = [];
  for (let i = 0; i < count; i += 1) out.push(flat.slice(i * dim, (i + 1) * dim));
  return out;
}

export function encodeVectors(vectors: Float32Array[]): string {
  const flat = new Float32Array(vectors.length * vectors[0].length);
  vectors.forEach((v, i) => flat.set(v, i * v.length));
  return Buffer.from(flat.buffer, flat.byteOffset, flat.byteLength).toString('base64');
}

export function loadIndex(root = process.cwd()): IndexBundle {
  const dir = path.join(root, 'data/index');
  const chunks = JSON.parse(readFileSync(path.join(dir, 'chunks.json'), 'utf8')) as { chunks: Chunk[] };
  const meta = JSON.parse(readFileSync(path.join(dir, 'meta.json'), 'utf8')) as IndexBundle['meta'];
  const documents = JSON.parse(readFileSync(path.join(root, 'data/corpus/manifest.json'), 'utf8')) as {
    documents: CorpusDocument[];
  };
  const vectors = decodeVectors(readFileSync(path.join(dir, 'vectors.b64'), 'utf8').trim(), meta.dim);
  const pageRecords = JSON.parse(readFileSync(path.join(root, 'data/corpus/pages.json'), 'utf8')) as PageRecord[];
  const pageText = new Map(pageRecords.map((p) => [`${p.docId}:${p.page}`, p.text]));
  return { chunks: chunks.chunks, vectors, documents: documents.documents, pageText, meta };
}

export function loadRanker(root = process.cwd()): RankerWeights | null {
  try {
    return JSON.parse(readFileSync(path.join(root, 'data/index/ranker.json'), 'utf8')) as RankerWeights;
  } catch {
    return null;
  }
}

export class Retriever implements Searchable {
  readonly bundle: IndexBundle;
  private readonly bm25: BM25Index;
  private readonly deps: SearchDeps;
  readonly rerankStrategy: 'learned' | 'cross-encoder';

  constructor(bundle: IndexBundle, options: { ranker?: RankerWeights | null; crossEncoder?: boolean } = {}) {
    this.bundle = bundle;
    this.bm25 = new BM25Index(bundle.chunks.map((c) => c.tokens), { k1: 1.5, b: 0.75 });
    const crossEncoder = options.crossEncoder ?? process.env.RERANK_STRATEGY === 'cross-encoder';
    this.rerankStrategy = crossEncoder ? 'cross-encoder' : 'learned';
    this.deps = {
      chunks: bundle.chunks,
      vectors: bundle.vectors,
      pageText: (docId, page) => bundle.pageText.get(`${docId}:${page}`) ?? '',
      bm25: this.bm25,
      ranker: options.ranker ?? null,
      embedQuery,
      crossEncode: crossEncoder ? rerankPairs : undefined,
    };
  }

  get stats() {
    return {
      chunks: this.bundle.chunks.length,
      documents: this.bundle.documents.length,
      pages: this.bundle.documents.reduce((n, d) => n + d.pages, 0),
      embeddingModel: EMBEDDING_MODEL,
      dim: EMBEDDING_DIM,
      builtAt: this.bundle.meta.builtAt,
      rerankStrategy: this.rerankStrategy,
    };
  }

  /**
   * Share of the question's content words that exist anywhere in the corpus.
   * A question about the dollar exchange rate shares almost no vocabulary with
   * a corpus about machine learning.
   */
  vocabCoverage(query: string): number {
    const tokens = tokenize(query);
    if (tokens.length === 0) return 0;
    return tokens.filter((t) => this.bm25.hasTerm(t)).length / tokens.length;
  }

  search(query: string, mode: RetrievalMode = 'hybrid-rerank', options: SearchOptions = {}): Promise<{
    hits: SearchHit[];
    timings: Record<string, number>;
  }> {
    return runSearch(this.deps, query, mode, options);
  }
}
