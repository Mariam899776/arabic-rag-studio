import { describe, expect, it } from 'vitest';
import { answerQuestion, extractAnswer, REFUSAL_TEXT, type Searchable } from '../src/shared/answer';
import type { SearchHit } from '../src/shared/types';

const pageText =
  'التعلم المراقب هو نوع من تعلم الآلة يعتمد على بيانات مصنفة. النموذج بيتدرب على أزواج من المدخلات والمخرجات الصحيحة. ' +
  'وفي التعلم غير المراقب مافيش تسميات خالص، والنموذج بيحاول يكتشف البنية الكامنة.';

function hit(overrides: Partial<SearchHit> = {}): SearchHit {
  return {
    chunkId: 'ml-p2-c0',
    docId: 'ml',
    docTitle: 'تعلم الآلة',
    page: 2,
    text: pageText,
    bm25: 4.2,
    dense: 0.91,
    rrf: 0.03,
    rerank: 0.88,
    rank: 1,
    ...overrides,
  };
}

function engineWith(hits: SearchHit[], coverage = 1): Searchable {
  return {
    search: async () => ({ hits, timings: {} }),
    vocabCoverage: () => coverage,
  };
}

describe('extractAnswer', () => {
  it('returns the sentence that matches the question, not the whole page', () => {
    const answer = extractAnswer('ايه هو التعلم المراقب؟', pageText);
    expect(answer).toContain('بيانات مصنفة');
    expect(answer.length).toBeLessThan(pageText.length);
  });
});

describe('answerQuestion', () => {
  it('answers with a quote copied from the cited page', async () => {
    const answer = await answerQuestion('ايه هو التعلم المراقب؟', engineWith([hit()]));
    expect(answer.refused).toBe(false);
    expect(answer.citations).toHaveLength(1);
    expect(pageText).toContain(answer.citations[0].quote.slice(0, 40));
    expect(answer.citations[0].page).toBe(2);
  });

  it('refuses when the corpus does not speak the question language', async () => {
    const answer = await answerQuestion('كام سعر الدولار النهاردة؟', engineWith([hit()], 0.2));
    expect(answer.refused).toBe(true);
    expect(answer.answer).toBe(REFUSAL_TEXT);
    expect(answer.citations).toHaveLength(0);
  });

  it('refuses when confidence sits under the threshold', async () => {
    const answer = await answerQuestion('سؤال', engineWith([hit({ dense: 0.1, rerank: 0.1 })], 1), { threshold: 0.9 });
    expect(answer.refused).toBe(true);
  });

  it('still reports the closest pages when it refuses', async () => {
    const answer = await answerQuestion('كام سعر الدولار النهاردة؟', engineWith([hit()], 0.2));
    expect(answer.hits).toHaveLength(1);
  });

  it('drops a supporting citation from the same page', async () => {
    const answer = await answerQuestion('ايه هو التعلم المراقب؟', engineWith([hit(), hit({ chunkId: 'ml-p2-c1' })]));
    expect(answer.citations).toHaveLength(1);
  });
});
