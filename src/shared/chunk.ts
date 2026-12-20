import { tokenize } from './arabic';
import type { Chunk } from './types';

export interface ChunkOptions {
  /** Target characters per chunk. Arabic sentences run long, so this stays modest. */
  targetChars?: number;
  minChars?: number;
  maxChars?: number;
  /** Sentences repeated between neighbouring chunks so a split answer is still readable. */
  overlapSentences?: number;
}

const DEFAULTS: Required<ChunkOptions> = {
  targetChars: 520,
  minChars: 260,
  maxChars: 780,
  overlapSentences: 1,
};

/**
 * Split Arabic prose into sentences. Arabic uses its own full stop, question
 * mark and comma (۔ ؟ ،) and text pulled from real documents also breaks on
 * newlines, so all of them count as boundaries. A decimal point between two
 * digits is not a boundary.
 */
export function splitSentences(text: string): string[] {
  const out: string[] = [];
  let current = '';
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    current += ch;
    const isBoundary = '.؟!?;؛:،'.includes(ch) || ch === '\n';
    if (!isBoundary) continue;
    const next = text[i + 1];
    if (ch === '.' && next !== undefined && /\d/.test(next) && /\d$/.test(current.slice(0, -1))) {
      continue; // 3.5 stays in one sentence
    }
    const trimmed = current.replace(/\s+/g, ' ').trim();
    if (trimmed) out.push(trimmed);
    current = '';
  }
  const tail = current.replace(/\s+/g, ' ').trim();
  if (tail) out.push(tail);
  return out;
}

/**
 * Chunk one page of one document. Chunks never cross a page boundary: a
 * citation must point at the page the sentence is actually printed on, so
 * pagination is a hard wall rather than a soft hint.
 */
export function chunkPage(
  docId: string,
  docTitle: string,
  page: number,
  text: string,
  options: ChunkOptions = {},
): Chunk[] {
  const opts = { ...DEFAULTS, ...options };
  const sentences = splitSentences(text);
  const chunks: Chunk[] = [];
  let buffer: string[] = [];
  let bufferLen = 0;
  let index = 0;

  const flush = () => {
    if (buffer.length === 0) return;
    const chunkText = buffer.join(' ').replace(/\s+/g, ' ').trim();
    if (chunkText.length === 0) return;
    chunks.push({
      id: `${docId}-p${page}-c${index}`,
      docId,
      docTitle,
      page,
      index,
      text: chunkText,
      tokens: tokenize(chunkText),
      length: chunkText.length,
    });
    index += 1;
  };

  for (const sentence of sentences) {
    const wouldExceed = bufferLen + sentence.length > opts.maxChars;
    if (wouldExceed && bufferLen >= opts.minChars) {
      flush();
      buffer = opts.overlapSentences > 0 ? buffer.slice(-opts.overlapSentences) : [];
      bufferLen = buffer.reduce((n, s) => n + s.length + 1, 0);
    }
    buffer.push(sentence);
    bufferLen += sentence.length + 1;
    if (bufferLen >= opts.targetChars) {
      flush();
      buffer = opts.overlapSentences > 0 ? buffer.slice(-opts.overlapSentences) : [];
      bufferLen = buffer.reduce((n, s) => n + s.length + 1, 0);
    }
  }
  flush();
  return chunks;
}
