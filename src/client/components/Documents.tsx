import type { CorpusDocument } from '../../shared/types';
import type { LoadedIndex } from '../lib/types';

export default function Documents({ documents, index }: { documents: CorpusDocument[]; index: LoadedIndex }) {
  return (
    <main className="docs">
      <h1>المستندات</h1>
      <p className="lead">
        {documents.length} مقالة من ويكيبيديا العربية عن الذكاء الاصطناعي وتعلم الآلة، حوّلناها لـ PDF بصفحات حقيقية عشان الإحالة
        تكون صفحة تقدر تفتحها. إجمالي {index.meta.pages} صفحة و{index.meta.chunks} مقطع.
      </p>
      <div className="doc-grid">
        {documents.map((doc) => (
          <article key={doc.id} className="doc-card">
            <h2>{doc.title}</h2>
            <p className="doc-meta">
              {doc.pages} صفحة · {Math.round(doc.characters / 100) / 10} ألف حرف
            </p>
            <div className="doc-actions">
              <a href={`corpus/${doc.id}.pdf`} target="_blank" rel="noreferrer">
                افتح الـ PDF
              </a>
              <a href={doc.sourceUrl} target="_blank" rel="noreferrer" className="ghost">
                المصدر
              </a>
            </div>
          </article>
        ))}
      </div>
      <p className="license">كل المستندات من ويكيبيديا العربية بترخيص CC BY-SA 4.0.</p>
    </main>
  );
}
