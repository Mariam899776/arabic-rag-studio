import { readFileSync } from 'node:fs';
import { loadIndex, loadRanker, Retriever } from './src/server/retrieval';
import { normalizeArabic, surfaceTokens, tokenize } from './src/shared/arabic';

const r = new Retriever(loadIndex(), { ranker: loadRanker() });
const qs = JSON.parse(readFileSync('data/eval/questions.json','utf8')).questions as any[];
for (const q of qs.filter(q=>q.split==='dev')) {
  const { hits } = await r.search(q.question, 'hybrid-rerank', { topK: 5 });
  const vocab = r.vocabCoverage(q.question);
  const terms = Array.from(new Set(surfaceTokens(q.question).map(t=>normalizeArabic(t))));
  const top = hits[0];
  const cov = terms.filter(t=>normalizeArabic(top.text).includes(t)).length/terms.length;
  const s1 = top.rerank, s2 = hits[1]?.rerank ?? 0;
  const dense1 = top.dense;
  console.log(`${q.id} ans=${q.answerable?'Y':'n'} vocab=${vocab.toFixed(2)} cov=${cov.toFixed(2)} dense1=${dense1.toFixed(3)} s1=${s1.toFixed(3)} margin=${((s1-s2)/(s1||1)).toFixed(2)}`);
}
