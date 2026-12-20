import type { CorpusDocument } from '../../shared/types';
import type { LoadedIndex } from '../lib/types';

export default function Documents({ documents, index }: { documents: CorpusDocument[]; index: LoadedIndex }) {
  return (
    <main className="docs">
      <h1>Documents</h1>
      <p className="lead">
        {documents.length} articles from Arabic Wikipedia on AI and machine learning, converted to PDF with real pages so every citation points at a page you can open. {index.meta.pages} pages and {index.meta.chunks} chunks in total.
      </p>
      <div className="doc-grid">
        {documents.map((doc) => (
          <article key={doc.id} className="doc-card">
            <h2>{doc.title}</h2>
            <p className="doc-meta">
              {doc.pages} pages · {Math.round(doc.characters / 100) / 10}k characters
            </p>
            <div className="doc-actions">
              <a href={`corpus/${doc.id}.pdf`} target="_blank" rel="noreferrer">
                Open the PDF
              </a>
              <a href={doc.sourceUrl} target="_blank" rel="noreferrer" className="ghost">
                Source
              </a>
            </div>
          </article>
        ))}
      </div>
      <p className="license">All documents are from Arabic Wikipedia under CC BY-SA 4.0.</p>
    </main>
  );
}
