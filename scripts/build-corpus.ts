/**
 * Builds the document corpus: cleans each Arabic source, paginates it into
 * fixed-size pages, renders one PDF per document with real page numbers, then
 * verifies that page N of the PDF really contains the text we say it does.
 *
 * The verification step matters: every citation in the app points at
 * document + page, so the page mapping is checked against pdftotext rather
 * than trusted.
 */
import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import path from 'node:path';
import { normalizeArabic } from '../src/shared/arabic';

const ROOT = path.resolve(import.meta.dirname, '..');
const SOURCES = path.join(ROOT, 'data/sources.json');
const OUT = path.join(ROOT, 'data/corpus');
const TMP = path.join(ROOT, '.cache/corpus');
const PAGE_CHARS = 1300;

const SLUGS: Record<string, string> = {
  'ذكاء اصطناعي': 'artificial-intelligence',
  'تعلم الآلة': 'machine-learning',
  'تعلم عميق': 'deep-learning',
  'شبكة عصبونية اصطناعية': 'neural-networks',
  'معالجة اللغات الطبيعية': 'natural-language-processing',
  'استرجاع المعلومات': 'information-retrieval',
  'ذكاء اصطناعي توليدي': 'generative-ai',
  'بيانات ضخمة': 'big-data',
  'تعلم غير مراقب': 'unsupervised-learning',
  'حوسبة سحابية': 'cloud-computing',
  'علم البيانات': 'data-science',
  'نموذج لغوي كبير': 'large-language-models',
};

interface RawSource {
  title: string;
  url: string;
  raw: string;
}

const REFERENCE_HEADING = /^(مراجع|المراجع|مصادر|المصادر|وصلات خارجية|وصلات خارجيه|انظر ايضا|انظر أيضا|اقرا ايضا|اقرأ أيضا|هوامش|ملاحظات)$/;
const REFERENCE_LINE = /(اطلع عليه بتاريخ|نسخة محفوظة|arXiv|doi:|DOI:|ISBN|بوابة|تصنيف:|Archived from|Retrieved)/;

/** Turn fetched Markdown into clean Arabic prose: no images, links, footnotes or reference lists. */
function clean(raw: string): string {
  let text = raw.replace(/\r\n/g, '\n');
  text = text.replace(/!\[[^\]]*\]\([^)]*\)/g, ' ');
  text = text.replace(/\[([^\]]*)\]\([^)]*\)/g, '$1');
  text = text.replace(/^\s*#{1,6}\s*/gm, '');
  text = text.replace(/\[\s*عدل\s*\]/g, ' ');
  text = text.replace(/<sup[^>]*>[\s\S]*?<\/sup>/gi, ' ');
  text = text.replace(/<[^>]{1,40}>/g, ' ');
  text = text.replace(/[|]+/g, ' ');
  text = text.replace(/[ \t]+/g, ' ');
  const lines = text.split('\n').map((l) => l.trim());
  const kept: string[] = [];
  for (const line of lines) {
    if (!line) continue;
    if (REFERENCE_HEADING.test(line)) break;
    if (REFERENCE_LINE.test(line)) continue;
    if (line.length < 3) continue;
    const latin = (line.match(/[A-Za-z]/g) ?? []).length;
    if (latin > line.length * 0.6) continue;
    kept.push(line);
  }
  return kept.join('\n');
}

/** Pack paragraphs into pages without splitting a paragraph unless it is itself too long. */
function paginate(text: string, cap = PAGE_CHARS): string[] {
  const paragraphs = text.split('\n').map((p) => p.trim()).filter(Boolean);
  const pages: string[] = [];
  let current: string[] = [];
  let length = 0;
  const push = () => {
    if (current.length > 0) pages.push(current.join('\n'));
    current = [];
    length = 0;
  };
  for (const paragraph of paragraphs) {
    if (paragraph.length > cap) {
      push();
      for (let i = 0; i < paragraph.length; i += cap) {
        pages.push(paragraph.slice(i, i + cap));
      }
      continue;
    }
    // Cost = characters plus a per-paragraph allowance, because each paragraph
    // costs a line break and a margin; a page of short list items holds far
    // fewer characters than a page of prose.
    const cost = paragraph.length + 45;
    if (length + cost > cap) push();
    current.push(paragraph);
    length += cost;
  }
  push();
  return pages.filter((p) => p.trim().length > 0);
}

function escapeHtml(s: string): string {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

function renderHtml(title: string, docId: string, pages: string[]): string {
  const sheets = pages
    .map(
      (pageText, i) => `
  <section class="sheet">
    <header><span class="doc">${escapeHtml(title)}</span><span class="id">${escapeHtml(docId)}</span></header>
    <div class="body">${pageText
      .split('\n')
      .map((p) => `<p>${escapeHtml(p)}</p>`)
      .join('\n')}</div>
    <footer>صفحة ${i + 1} من ${pages.length}</footer>
  </section>`,
    )
    .join('\n');
  return `<!doctype html>
<html dir="rtl" lang="ar"><head><meta charset="utf-8">
<style>
  @page { size: A4; margin: 16mm 15mm 18mm 15mm; }
  html, body { margin: 0; padding: 0; }
  body { font-family: 'Noto Sans Arabic', 'Noto Naskh Arabic', 'DejaVu Sans', sans-serif; direction: rtl; color: #111; }
  .sheet { height: 263mm; overflow: hidden; page-break-after: always; position: relative; }
  .sheet:last-child { page-break-after: auto; }
  header { display: flex; justify-content: space-between; font-size: 8.5pt; color: #666;
           border-bottom: 1px solid #bbb; padding-bottom: 3mm; margin-bottom: 5mm; }
  .body p { font-size: 11.5pt; line-height: 1.95; margin: 0 0 2mm; text-align: justify; }
  footer { position: absolute; bottom: 0; left: 0; right: 0; text-align: center; font-size: 8.5pt; color: #666; }
</style></head><body>
${sheets}
</body></html>`;
}

function run(cmd: string, args: string[]): string {
  return execFileSync(cmd, args, { encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
}

function main() {
  const sources: RawSource[] = JSON.parse(readFileSync(SOURCES, 'utf8'));
  mkdirSync(OUT, { recursive: true });
  mkdirSync(TMP, { recursive: true });

  const documents = [];
  const pageRecords: { docId: string; page: number; text: string }[] = [];
  let verificationFailures = 0;

  for (const source of sources) {
    const slug = SLUGS[source.title];
    if (!slug) {
      console.warn(`skip (no slug): ${source.title}`);
      continue;
    }
    const cleaned = clean(source.raw);
    const pages = paginate(cleaned);
    const docId = slug;
    const htmlPath = path.join(TMP, `${docId}.html`);
    const pdfPath = path.join(OUT, `${docId}.pdf`);
    writeFileSync(htmlPath, renderHtml(source.title, docId, pages), 'utf8');
    if (existsSync(pdfPath)) rmSync(pdfPath);
    run('google-chrome', [
      '--headless=new',
      '--disable-gpu',
      '--no-sandbox',
      '--no-pdf-header-footer',
      '--virtual-time-budget=8000',
      `--print-to-pdf=${pdfPath}`,
      `file://${htmlPath}`,
    ]);

    const info = run('pdfinfo', [pdfPath]);
    const pdfPages = Number(/Pages:\s+(\d+)/.exec(info)?.[1] ?? '0');
    if (pdfPages !== pages.length) {
      console.error(`PAGE COUNT MISMATCH ${docId}: rendered ${pdfPages}, expected ${pages.length}`);
      verificationFailures += 1;
    }
    // Page-mapping verification.
    // pdftotext mangles Arabic shaping (lam-alef ligatures come back as "اإل"),
    // so word matching is unreliable. Instead we anchor on signals that survive
    // extraction: per-page character volume, and numbers that are unique in the
    // document (digits are not reshaped).
    const docNumbers = new Map<string, number>();
    for (const page of pages) {
      for (const match of page.match(/[0-9]{4,}/g) ?? []) {
        docNumbers.set(match, (docNumbers.get(match) ?? 0) + 1);
      }
    }
    for (let i = 0; i < pages.length; i += 1) {
      let extracted = '';
      try {
        extracted = run('pdftotext', ['-f', String(i + 1), '-l', String(i + 1), '-enc', 'UTF-8', pdfPath, '-']);
      } catch {
        extracted = '';
      }
      const extractedLength = extracted.replace(/\s+/g, '').length;
      const expectedLength = pages[i].replace(/\s+/g, '').length;
      const ratio = expectedLength > 0 ? extractedLength / expectedLength : 1;
      if (expectedLength > 400 && (ratio < 0.9 || ratio > 1.6)) {
        verificationFailures += 1;
        console.error(`page volume off ${docId} p${i + 1}: ${extractedLength}/${expectedLength} = ${ratio.toFixed(2)}`);
      }
      const anchors = Array.from(new Set(pages[i].match(/[0-9]{4,}/g) ?? [])).filter(
        (n) => (docNumbers.get(n) ?? 0) === 1,
      );
      for (const anchor of anchors) {
        if (!extracted.includes(anchor)) {
          verificationFailures += 1;
          console.error(`page anchor missing ${docId} p${i + 1}: ${anchor}`);
        }
      }
      pageRecords.push({ docId, page: i + 1, text: pages[i] });
    }

    const bytes = readFileSync(pdfPath);
    documents.push({
      id: docId,
      slug,
      title: source.title,
      sourceUrl: source.url,
      license: 'CC BY-SA 4.0 (Arabic Wikipedia)',
      pages: pages.length,
      characters: pages.reduce((n, p) => n + p.length, 0),
      sha256: createHash('sha256').update(bytes).digest('hex').slice(0, 16),
      file: `/corpus/${docId}.pdf`,
    });
    console.log(`${docId.padEnd(30)} pages=${pages.length} chars=${pages.reduce((n, p) => n + p.length, 0)}`);
  }

  writeFileSync(path.join(OUT, 'manifest.json'), JSON.stringify({ documents }, null, 2), 'utf8');
  writeFileSync(path.join(OUT, 'pages.json'), JSON.stringify(pageRecords), 'utf8');
  console.log(
    `documents=${documents.length} pages=${pageRecords.length} chars=${pageRecords.reduce((n, p) => n + p.text.length, 0)} verificationFailures=${verificationFailures}`,
  );
  if (verificationFailures > 0) process.exitCode = 1;
}

main();
