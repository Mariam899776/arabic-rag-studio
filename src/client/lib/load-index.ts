import { BM25Index } from '../../shared/bm25';
import type { Chunk, CorpusDocument, PageRecord } from '../../shared/types';
import type { RankerWeights } from '../../shared/features';
import type { LoadedIndex } from './types';

const BASE = import.meta.env.BASE_URL;

async function json<T>(path: string): Promise<T> {
  const response = await fetch(`${BASE}${path}`);
  if (!response.ok) throw new Error(`تعذر تحميل ${path} (${response.status})`);
  return (await response.json()) as T;
}

function decodeVectors(base64: string, dim: number): Float32Array[] {
  const binary = atob(base64.trim());
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) bytes[i] = binary.charCodeAt(i);
  const flat = new Float32Array(bytes.buffer, 0, Math.floor(bytes.byteLength / 4));
  const count = Math.floor(flat.length / dim);
  const vectors: Float32Array[] = [];
  for (let i = 0; i < count; i += 1) vectors.push(flat.slice(i * dim, (i + 1) * dim));
  return vectors;
}

export async function loadIndex(onProgress?: (message: string) => void): Promise<LoadedIndex> {
  onProgress?.('بنحمّل فهرس المستندات…');
  const [{ chunks }, meta, { documents }, pages] = await Promise.all([
    json<{ chunks: Chunk[] }>('data/index/chunks.json'),
    json<LoadedIndex['meta']>('data/index/meta.json'),
    json<{ documents: CorpusDocument[] }>('data/corpus/manifest.json'),
    json<PageRecord[]>('data/corpus/pages.json'),
  ]);
  onProgress?.('بنحمّل متجهات البحث…');
  const vectorsBase64 = await fetch(`${BASE}data/index/vectors.b64`).then((r) => r.text());
  const vectors = decodeVectors(vectorsBase64, meta.dim);
  let ranker: RankerWeights | null = null;
  try {
    ranker = await json<RankerWeights>('data/index/ranker.json');
  } catch {
    ranker = null;
  }
  const pageText = new Map(pages.map((p) => [`${p.docId}:${p.page}`, p.text]));
  return { chunks, vectors, pageText, documents, meta, ranker };
}

export function makeBm25(chunks: Chunk[]): BM25Index {
  return new BM25Index(chunks.map((c) => c.tokens), { k1: 1.5, b: 0.75 });
}
