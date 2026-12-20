import { describe, expect, it } from 'vitest';
import { BM25Index, cosine, reciprocalRankFusion } from '../src/shared/bm25';

const docs = [
  ['تعلم', 'عميق', 'شبك', 'عصب'],
  ['حوسبه', 'سحاب', 'خادم', 'تخزين'],
  ['تعلم', 'مراقب', 'بيان', 'تصنيف'],
];

describe('BM25', () => {
  it('ranks the document containing the query terms first', () => {
    const index = new BM25Index(docs);
    const results = index.search(['حوسبه', 'سحاب']);
    expect(results[0]!.index).toBe(1);
  });

  it('returns nothing for unknown terms', () => {
    const index = new BM25Index(docs);
    expect(index.search(['طقس'])).toHaveLength(0);
  });

  it('exposes the vocabulary for the coverage gate', () => {
    const index = new BM25Index(docs);
    expect(index.hasTerm('تعلم')).toBe(true);
    expect(index.hasTerm('سيارات')).toBe(false);
  });

  it('gives a higher score to a rarer term match', () => {
    const index = new BM25Index(docs);
    const rare = index.search(['شبك'])[0]!;
    const common = index.search(['تعلم'])[0]!;
    expect(rare.score).toBeGreaterThan(common.score);
  });
});

describe('reciprocal rank fusion', () => {
  it('rewards documents that both retrievers rank highly', () => {
    const fused = reciprocalRankFusion([
      ['a', 'b', 'c'],
      ['b', 'a', 'd'],
    ]);
    expect(fused.get('a')!).toBeGreaterThan(fused.get('c')!);
    expect(fused.get('b')!).toBeGreaterThan(fused.get('d')!);
    expect(fused.get('a')!).toBeCloseTo(fused.get('b')!, 5);
  });
});

describe('cosine', () => {
  it('is 1 for identical unit vectors and 0 for orthogonal ones', () => {
    const a = new Float32Array([1, 0, 0]);
    const b = new Float32Array([1, 0, 0]);
    const c = new Float32Array([0, 1, 0]);
    expect(cosine(a, b)).toBeCloseTo(1, 5);
    expect(cosine(a, c)).toBeCloseTo(0, 5);
  });
});
