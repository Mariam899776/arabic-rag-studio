/**
 * Copies the built artifacts into the static public folder so the browser can
 * fetch them: the index, the corpus PDFs, and the evaluation report.
 */
import { cpSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import path from 'node:path';

const root = path.resolve(import.meta.dirname, '..');
const pub = path.join(root, 'public');

mkdirSync(path.join(pub, 'data/index'), { recursive: true });
mkdirSync(path.join(pub, 'data/corpus'), { recursive: true });
mkdirSync(path.join(pub, 'data/eval'), { recursive: true });
mkdirSync(path.join(pub, 'corpus'), { recursive: true });

for (const file of ['chunks.json', 'vectors.b64', 'meta.json', 'ranker.json']) {
  cpSync(path.join(root, 'data/index', file), path.join(pub, 'data/index', file));
}
for (const file of ['manifest.json', 'pages.json']) {
  cpSync(path.join(root, 'data/corpus', file), path.join(pub, 'data/corpus', file));
}
cpSync(path.join(root, 'data/eval/results.json'), path.join(pub, 'data/eval/results.json'));
cpSync(path.join(root, 'data/eval/config.json'), path.join(pub, 'data/eval/config.json'));

const { documents } = JSON.parse(readFileSync(path.join(root, 'data/corpus/manifest.json'), 'utf8'));
for (const doc of documents) {
  cpSync(path.join(root, 'data/corpus', `${doc.id}.pdf`), path.join(pub, 'corpus', `${doc.id}.pdf`));
}
writeFileSync(
  path.join(pub, 'data/build-info.json'),
  JSON.stringify({ copiedAt: new Date().toISOString(), documents: documents.length }, null, 2),
);
console.log(`public/ ready: ${documents.length} PDFs + index + eval report`);
