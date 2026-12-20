import { describe, expect, it } from 'vitest';
import { chunkPage, splitSentences } from '../src/shared/chunk';

describe('splitSentences', () => {
  it('splits on Arabic and latin sentence marks', () => {
    const sentences = splitSentences('التعلم العميق فرع من تعلم الآلة. هل هذا صحيح؟ نعم!');
    expect(sentences).toHaveLength(3);
  });

  it('does not split a decimal number', () => {
    expect(splitSentences('نسبة الدقة 3.5 في المئة فقط')).toHaveLength(1);
  });

  it('treats a newline as a boundary', () => {
    expect(splitSentences('سطر أول\nسطر تاني')).toHaveLength(2);
  });
});

describe('chunkPage', () => {
  const text = Array.from({ length: 30 }, (_, i) => `الجملة رقم ${i} بتتكلم عن تعلم الآلة والشبكات العصبية.`).join(' ');

  it('never crosses a page boundary', () => {
    const chunks = chunkPage('doc', 'مستند', 7, text, { targetChars: 200, maxChars: 300, minChars: 120 });
    expect(chunks.length).toBeGreaterThan(1);
    expect(chunks.every((c) => c.page === 7)).toBe(true);
    expect(chunks.every((c) => c.docId === 'doc')).toBe(true);
  });

  it('keeps chunk ids stable and ordered', () => {
    const chunks = chunkPage('doc', 'مستند', 3, text, { targetChars: 200, maxChars: 300, minChars: 120 });
    expect(chunks.map((c) => c.id)).toEqual(chunks.map((_, i) => `doc-p3-c${i}`));
  });

  it('respects the maximum size', () => {
    const chunks = chunkPage('doc', 'مستند', 1, text, { targetChars: 200, maxChars: 260, minChars: 100 });
    expect(Math.max(...chunks.map((c) => c.length))).toBeLessThanOrEqual(300);
  });

  it('carries tokens for the lexical index', () => {
    const [chunk] = chunkPage('doc', 'مستند', 1, 'التعلم العميق يستخدم الشبكات العصبية.', {
      targetChars: 400,
      maxChars: 500,
      minChars: 50,
    });
    expect(chunk.tokens.length).toBeGreaterThan(2);
  });
});
