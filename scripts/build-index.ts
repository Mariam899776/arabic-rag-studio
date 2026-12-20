/**
 * Chunks every page, embeds every chunk, and writes the retrieval index.
 * Run after `npm run corpus`.
 */
import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { chunkPage } from '../src/shared/chunk';
import type { Chunk, CorpusDocument, PageRecord } from '../src/shared/types';
import { embed, EMBEDDING_DIM, EMBEDDING_MODEL } from '../src/server/embed';
import { encodeVectors } from '../src/server/retrieval';

const ROOT = path.resolve(import.meta.dirname, '..');

async function main() {
  const { documents } = JSON.parse(readFileSync(path.join(ROOT, 'data/corpus/manifest.json'), 'utf8')) as {
    documents: CorpusDocument[];
  };
  const pages = JSON.parse(readFileSync(path.join(ROOT, 'data/corpus/pages.json'), 'utf8')) as PageRecord[];
  const titleById = new Map(documents.map((d) => [d.id, d.title]));

  const chunks: Chunk[] = [];
  for (const page of pages) {
    chunks.push(...chunkPage(page.docId, titleById.get(page.docId) ?? page.docId, page.page, page.text));
  }
  console.log(`chunks=${chunks.length} avgChars=${Math.round(chunks.reduce((n, c) => n + c.length, 0) / chunks.length)}`);

  const started = Date.now();
  const vectors: Float32Array[] = [];
  for (let i = 0; i < chunks.length; i += 32) {
    const batch = chunks.slice(i, i + 32);
    vectors.push(...(await embed(batch.map((c) => c.text), 'passage', 16)));
    if (i % 128 === 0) process.stdout.write(`embedded ${i}/${chunks.length}\r`);
  }
  console.log(`embedded ${chunks.length} chunks in ${((Date.now() - started) / 1000).toFixed(1)}s`);

  const dim = vectors[0]?.length ?? EMBEDDING_DIM;
  if (dim !== EMBEDDING_DIM) throw new Error(`embedding dim ${dim} != expected ${EMBEDDING_DIM}`);

  const dir = path.join(ROOT, 'data/index');
  mkdirSync(dir, { recursive: true });
  writeFileSync(path.join(dir, 'chunks.json'), JSON.stringify({ chunks }), 'utf8');
  writeFileSync(path.join(dir, 'vectors.b64'), encodeVectors(vectors), 'utf8');
  const meta = {
    embeddingModel: EMBEDDING_MODEL,
    dim,
    builtAt: new Date().toISOString(),
    chunks: chunks.length,
    pages: pages.length,
    corpusHash: createHash('sha256')
      .update(documents.map((d) => `${d.id}:${d.sha256}`).join('|'))
      .digest('hex')
      .slice(0, 16),
  };
  writeFileSync(path.join(dir, 'meta.json'), JSON.stringify(meta, null, 2), 'utf8');
  console.log(JSON.stringify(meta));
}

main();
