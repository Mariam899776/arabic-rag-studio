import { describe, expect, it } from 'vitest';
import { BM25Index } from '../src/shared/bm25';
import { runSearch, type SearchDeps } from '../src/shared/search';
import { chunkPage } from '../src/shared/chunk';
import type { Chunk } from '../src/shared/types';
import type { RankerWeights } from '../src/shared/features';

const pages: Record<string, string> = {
  'ml:1': 'التعلم المراقب يعتمد على بيانات مصنفة، والنموذج بيتدرب على أزواج من المدخلات والمخرجات الصحيحة.',
  'ml:2': 'في التعلم غير المراقب مافيش تسميات، والنموذج بيحاول يكتشف البنية الكامنة في البيانات.',
  'cloud:1': 'الحوسبة السحابية بتوفر الموارد الحاسوبية عند الطلب عبر الإنترنت، والسحابة العامة والخاصة.',
  'cook:1': 'الكشري طبق مصري بيتعمل من الأرز والعدس والمكرونة والصلصة.',
};

function buildDeps(): SearchDeps {
  const chunks: Chunk[] = [];
  for (const [key, text] of Object.entries(pages)) {
    const [docId, page] = key.split(':');
    chunks.push(...chunkPage(docId, docId === 'ml' ? 'تعلم الآلة' : docId, Number(page), text, { targetChars: 400, maxChars: 600, minChars: 40 }));
  }
  const bm25 = new BM25Index(chunks.map((c) => c.tokens));
  // Deterministic fake embedding: a 3-dim bag over three topic groups.
  const embed = async (text: string): Promise<Float32Array> => {
    const vector = new Float32Array([0, 0, 0]);
    const t = text.toLowerCase();
    if (t.includes('تعلم') || t.includes('مراقب') || t.includes('بيان')) vector[0] = 1;
    if (t.includes('سحاب') || t.includes('حوسب')) vector[1] = 1;
    if (t.includes('كشر') || t.includes('طبخ')) vector[2] = 1;
    if (vector.every((v) => v === 0)) vector[2] = 0.4;
    const norm = Math.hypot(...vector) || 1;
    return vector.map((v) => v / norm) as Float32Array;
  };
  const vectors = chunks.map((c) => {
    const vector = new Float32Array([0, 0, 0]);
    const t = c.text;
    if (t.includes('تعلم')) vector[0] = 1;
    if (t.includes('سحاب')) vector[1] = 1;
    if (t.includes('كشر')) vector[2] = 1;
    const norm = Math.hypot(...vector) || 1;
    return vector.map((v) => v / norm) as Float32Array;
  });
  return {
    chunks,
    vectors,
    pageText: (docId, page) => pages[`${docId}:${page}`] ?? '',
    bm25,
    ranker: null,
    embedQuery: embed,
  };
}

const ranker: RankerWeights = {
  featureNames: ['rrfNormalised', 'denseScore', 'bm25Log', 'termCoverage', 'exactPhrase', 'bigramOverlap', 'proximity', 'titleMatch', 'lengthNorm', 'fusionRank'],
  weights: [1, 1, 1, 3, 0, 0, 0, 0, 0, 1],
  bias: -3,
  trainedAt: '2026-12-20T00:00:00.000Z',
  trainingPairs: 100,
  validationAuc: 0.9,
  note: 'test weights',
};

describe('runSearch', () => {
  it('returns page-level hits with every score filled in', async () => {
    const { hits } = await runSearch(buildDeps(), 'ايه الفرق بين التعلم المراقب وغير المراقب؟', 'hybrid-rerank');
    expect(hits.length).toBeGreaterThan(0);
    expect(hits[0].page).toBeGreaterThan(0);
    expect(hits[0].text.length).toBeGreaterThan(0);
    expect(hits[0]).toHaveProperty('bm25');
    expect(hits[0]).toHaveProperty('dense');
    expect(hits[0]).toHaveProperty('rrf');
    expect(hits[0]).toHaveProperty('rerank');
  });

  it('never returns two hits from the same page', async () => {
    const { hits } = await runSearch(buildDeps(), 'التعلم', 'hybrid');
    const keys = hits.map((h) => `${h.docId}:${h.page}`);
    expect(new Set(keys).size).toBe(keys.length);
  });

  it('lexical mode finds the exact-topic page', async () => {
    const { hits } = await runSearch(buildDeps(), 'الكشري', 'bm25');
    expect(hits[0].docId).toBe('cook');
  });

  it('dense mode works with an injected embedder', async () => {
    const { hits, timings } = await runSearch(buildDeps(), 'سحابة', 'dense');
    expect(hits[0].docId).toBe('cloud');
    expect(timings.dense).toBeGreaterThanOrEqual(0);
  });

  it('uses the learned ranker when one is supplied', async () => {
    const deps = { ...buildDeps(), ranker };
    const { hits } = await runSearch(deps, 'الكشري طبق مصري', 'hybrid-rerank');
    expect(hits[0].docId).toBe('cook');
  });

  it('honours topK', async () => {
    const { hits } = await runSearch(buildDeps(), 'التعلم', 'hybrid', { topK: 2 });
    expect(hits).toHaveLength(2);
  });
});
