import { describe, expect, it } from 'vitest';
import { existsSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { normalizeArabic } from '../src/shared/arabic';
import type { Chunk, CorpusDocument, EvalQuestion, PageRecord } from '../src/shared/types';

const root = path.resolve(import.meta.dirname, '..');
const read = <T,>(file: string): T => JSON.parse(readFileSync(path.join(root, file), 'utf8')) as T;

const { documents } = read<{ documents: CorpusDocument[] }>('data/corpus/manifest.json');
const pages = read<PageRecord[]>('data/corpus/pages.json');
const { chunks } = read<{ chunks: Chunk[] }>('data/index/chunks.json');
const { questions } = read<{ questions: EvalQuestion[] }>('data/eval/questions.json');

describe('corpus integrity', () => {
  it('has a PDF for every document', () => {
    for (const doc of documents) expect(existsSync(path.join(root, 'data/corpus', `${doc.id}.pdf`))).toBe(true);
  });

  it('agrees with the manifest on page counts', () => {
    for (const doc of documents) {
      const count = pages.filter((p) => p.docId === doc.id).length;
      expect(count).toBe(doc.pages);
    }
  });

  it('keeps every chunk inside one page of one document', () => {
    const pageSet = new Set(pages.map((p) => `${p.docId}:${p.page}`));
    for (const chunk of chunks) expect(pageSet.has(`${chunk.docId}:${chunk.page}`)).toBe(true);
  });

  it('covers every page with at least one chunk', () => {
    const covered = new Set(chunks.map((c) => `${c.docId}:${c.page}`));
    for (const page of pages) expect(covered.has(`${page.docId}:${page.page}`)).toBe(true);
  });
});

describe('evaluation set', () => {
  it('points every gold span at a phrase that is really on the page', () => {
    for (const question of questions.filter((q) => q.answerable)) {
      const page = pages.find((p) => p.docId === question.docId && question.goldPages?.includes(p.page));
      expect(page, `missing page for ${question.id}`).toBeTruthy();
      expect(normalizeArabic(page!.text)).toContain(normalizeArabic(question.goldSpan!));
    }
  });

  it('keeps a dev split for calibration and a separate test split', () => {
    expect(questions.some((q) => q.split === 'dev')).toBe(true);
    expect(questions.some((q) => q.split === 'test')).toBe(true);
  });

  it('has out-of-scope questions for the refusal metric', () => {
    expect(questions.filter((q) => !q.answerable).length).toBeGreaterThanOrEqual(5);
  });
});
