/**
 * Trains the learned reranker.
 *
 * Training data is synthetic but realistic: sentences from the corpus become
 * questions, the page they came from is the positive candidate, and the other
 * pages that hybrid retrieval returns for that sentence are the negatives. That
 * way the ranker learns on the same candidate distribution it will meet in
 * production, and it never sees the hand-written evaluation questions.
 */
import { readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { normalizeArabic, tokenize } from '../src/shared/arabic';
import { splitSentences } from '../src/shared/chunk';
import { BM25Index, cosine, reciprocalRankFusion } from '../src/shared/bm25';
import type { Chunk, PageRecord } from '../src/shared/types';
import { embed, EMBEDDING_DIM } from '../src/server/embed';
import { decodeVectors } from '../src/server/retrieval';
import { extractFeatures, scoreFeatures, type RankerWeights } from '../src/shared/features';

const ROOT = path.resolve(import.meta.dirname, '..');
const SYNTHETIC_QUERIES = Number(process.env.SYNTHETIC_QUERIES ?? 420);
const CANDIDATES_PER_QUERY = 10;

interface Sample {
  features: number[];
  label: number;
}

function seededRandom(seed: number) {
  let s = seed;
  return () => {
    s = (s * 1664525 + 1013904223) % 4294967296;
    return s / 4294967296;
  };
}

async function main() {
  const { chunks } = JSON.parse(readFileSync(path.join(ROOT, 'data/index/chunks.json'), 'utf8')) as { chunks: Chunk[] };
  const pages = JSON.parse(readFileSync(path.join(ROOT, 'data/corpus/pages.json'), 'utf8')) as PageRecord[];
  const meta = JSON.parse(readFileSync(path.join(ROOT, 'data/index/meta.json'), 'utf8')) as { dim: number };
  const vectors = decodeVectors(readFileSync(path.join(ROOT, 'data/index/vectors.b64'), 'utf8').trim(), meta.dim);

  const pageText = new Map(pages.map((p) => [`${p.docId}:${p.page}`, p.text]));
  const titleById = new Map(chunks.map((c) => [c.docId, c.docTitle]));
  const bm25 = new BM25Index(chunks.map((c) => c.tokens));

  // Synthetic questions: a sentence from a page, trimmed to something a person would type.
  const random = seededRandom(20261220);
  const sentences: { text: string; docId: string; page: number }[] = [];
  for (const page of pages) {
    for (const sentence of splitSentences(page.text)) {
      const words = sentence.split(/\s+/).length;
      if (words >= 8 && words <= 30) sentences.push({ text: sentence, docId: page.docId, page: page.page });
    }
  }
  const picked: typeof sentences = [];
  const used = new Set<number>();
  while (picked.length < Math.min(SYNTHETIC_QUERIES, sentences.length)) {
    const index = Math.floor(random() * sentences.length);
    if (used.has(index)) continue;
    used.add(index);
    picked.push(sentences[index]);
  }

  const samples: Sample[] = [];
  for (let i = 0; i < picked.length; i += 32) {
    const batch = picked.slice(i, i + 32);
    const queryVectors = await embed(batch.map((b) => b.text), 'query', 16);
    for (let j = 0; j < batch.length; j += 1) {
      const query = batch[j];
      const lexical = bm25.search(tokenize(query.text), 40);
      const dense = vectors
        .map((vec, index) => ({ index, score: cosine(queryVectors[j], vec) }))
        .sort((a, b) => b.score - a.score)
        .slice(0, 40);
      const fused = reciprocalRankFusion([
        lexical.map((r) => chunks[r.index].id),
        dense.map((r) => chunks[r.index].id),
      ]);
      const maxRrf = Math.max(...fused.values(), 0.0001);
      const ordered = Array.from(fused.entries()).sort((a, b) => b[1] - a[1]);
      const byPage = new Map<string, { chunkIndex: number; rrf: number; rank: number }>();
      ordered.forEach(([chunkId, rrf], rank) => {
        const chunkIndex = chunks.findIndex((c) => c.id === chunkId);
        if (chunkIndex < 0) return;
        const key = `${chunks[chunkIndex].docId}:${chunks[chunkIndex].page}`;
        if (!byPage.has(key)) byPage.set(key, { chunkIndex, rrf, rank });
      });
      const goldKey = `${query.docId}:${query.page}`;
      let goldIncluded = false;
      for (const [key, entry] of Array.from(byPage.entries()).slice(0, CANDIDATES_PER_QUERY)) {
        const chunk = chunks[entry.chunkIndex];
        const label = key === goldKey ? 1 : 0;
        if (label === 1) goldIncluded = true;
        samples.push({
          features: extractFeatures({
            query: query.text,
            pageText: pageText.get(key) ?? chunk.text,
            docTitle: titleById.get(chunk.docId) ?? chunk.docId,
            dense: dense.find((d) => d.index === entry.chunkIndex)?.score ?? 0,
            bm25: lexical.find((l) => l.index === entry.chunkIndex)?.score ?? 0,
            rrf: entry.rrf,
            maxRrf,
            fusionRank: entry.rank,
          }),
          label,
        });
      }
      if (!goldIncluded) {
        // Keep hard negatives meaningful: include the gold page with its fused score even if it fell outside the window.
        const goldChunks = chunks
          .map((c, index) => ({ c, index }))
          .filter(({ c }) => `${c.docId}:${c.page}` === goldKey);
        if (goldChunks.length > 0) {
          const best = goldChunks[0];
          samples.push({
            features: extractFeatures({
              query: query.text,
              pageText: pageText.get(goldKey) ?? best.c.text,
              docTitle: best.c.docTitle,
              dense: dense.find((d) => d.index === best.index)?.score ?? 0,
              bm25: lexical.find((l) => l.index === best.index)?.score ?? 0,
              rrf: fused.get(best.c.id) ?? 0,
              maxRrf,
              fusionRank: 40,
            }),
            label: 1,
          });
        }
      }
    }
    process.stdout.write(`samples ${samples.length}\r`);
  }

  console.log(`\nsamples=${samples.length} positives=${samples.filter((s) => s.label === 1).length}`);

  const shuffled = [...samples].sort(() => random() - 0.5);
  const split = Math.floor(shuffled.length * 0.85);
  const train = shuffled.slice(0, split);
  const validation = shuffled.slice(split);

  const dim = train[0].features.length;
  let weights = new Array(dim).fill(0);
  let bias = 0;
  const lr = 0.12;
  const l2 = 1e-3;
  for (let epoch = 0; epoch < 900; epoch += 1) {
    for (const sample of train) {
      const p = scoreFeatures({ featureNames: [], weights, bias, trainedAt: '', trainingPairs: 0, validationAuc: 0, note: '' }, sample.features);
      const error = p - sample.label;
      for (let k = 0; k < dim; k += 1) weights[k] -= lr * (error * sample.features[k] + l2 * weights[k]);
      bias -= lr * error;
    }
  }

  const ranker: RankerWeights = {
    featureNames: [
      'rrfNormalised',
      'denseScore',
      'bm25Log',
      'termCoverage',
      'exactPhrase',
      'bigramOverlap',
      'proximity',
      'titleMatch',
      'lengthNorm',
      'fusionRank',
    ],
    weights: weights.map((w) => Number(w.toFixed(5))),
    bias: Number(bias.toFixed(5)),
    trainedAt: new Date().toISOString(),
    trainingPairs: samples.length,
    validationAuc: 0,
    note: 'Logistic ranker over retrieval features, trained on synthetic Arabic questions drawn from the corpus.',
  };

  // Validation AUC: probability a positive outranks a negative.
  const positives = validation.filter((s) => s.label === 1).map((s) => scoreFeatures(ranker, s.features));
  const negatives = validation.filter((s) => s.label === 0).map((s) => scoreFeatures(ranker, s.features));
  let wins = 0;
  let total = 0;
  for (const p of positives) {
    for (const n of negatives) {
      total += 1;
      if (p > n) wins += 1;
      else if (p === n) wins += 0.5;
    }
  }
  ranker.validationAuc = total > 0 ? Number((wins / total).toFixed(4)) : 0;
  console.log('weights', JSON.stringify(ranker.weights));
  console.log('bias', ranker.bias, 'validationAuc', ranker.validationAuc);
  writeFileSync(path.join(ROOT, 'data/index/ranker.json'), JSON.stringify(ranker, null, 2), 'utf8');
  console.log('wrote data/index/ranker.json');
}

main();
