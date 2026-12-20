# مساعد المستندات العربية — Arabic RAG with citations and a measured evaluation

An Arabic-first question-answering system over real Arabic documents. It retrieves with two
different methods at once, fuses them, reranks the survivors, and answers with the exact document
and page the sentence came from — or says plainly that the documents do not contain the answer.

Built and measured by **Mariam Shebl** &lt;mariam230103201@sut.edu.eg&gt;.

**Live demo:** https://mariam899776.github.io/arabic-rag-studio/

Everything runs in the browser. There is no server, no API key and no paid service: the index is
precomputed at build time and the embedding model is downloaded once by the visitor and cached in
the browser.

The model is multilingual e5 small, fetched from Hugging Face on first visit. This build asks for
the 8-bit file (`dtype: q8`, 118 MB), which is the smallest one this model actually ships that keeps
its retrieval quality: the 4-bit ONNX file in the same repo is 399 MB, larger than the 8-bit one, so
it buys nothing. Even so, 118 MB is a long wait on a phone, so the page does not wait for it: keyword
search answers the first question immediately, the model loads in the background, and the status line
changes to "Semantic search on" when it is ready.

![The chat, answering an Arabic question with two page citations](docs/screenshot-live-answer.png)

---

## What it does

1. You ask a question the way an Egyptian student would actually ask it, in dialect or in MSA
   (`إزاي الشبكات الخصومية التوليدية بتشتغل؟`, `مين وصف البيرسيبترون وسنة كام؟`).
2. The question is normalised for Arabic (diacritics, alef/ya/ta-marbuta variants, Arabic-Indic
   digits, bidi control characters) and searched two ways: BM25 over a lightly stemmed index, and
   cosine similarity over e5 embeddings.
3. The two ranked lists are fused with Reciprocal Rank Fusion, collapsed to one candidate per page,
   and the top 16 pages are reranked by a logistic ranker trained on Arabic questions drawn from
   this corpus.
4. The best page is quoted: the sentences that answer the question are extracted, and the answer
   carries the document title, the page number and a link that opens that exact page of the PDF.
5. If the question's vocabulary is mostly absent from the corpus, or the evidence is weak, the
   system refuses and shows the closest pages as "closest matches, not an answer" instead of
   pretending.

There is no generative model in the answer path. Answers are extracted quotes, so the failure mode
is "picked the wrong passage", never "invented a fact".

![The operations report with the measured scores](docs/screenshot-admin.png)

---

## Architecture

```
data/sources.json          12 Arabic Wikipedia articles (AI / ML topics)
        │
        ├─ scripts/build-corpus.ts     clean → paginate → render PDFs → verify page mapping
        │                              (329 pages, 287k characters, real page numbers)
        ├─ scripts/build-index.ts      Arabic normalisation → sentence-aware chunking that never
        │                              crosses a page → 749 chunks → e5 embeddings (384-d)
        └─ scripts/train-ranker.ts     synthetic Arabic questions from the corpus → 4,207
                                       query/page pairs → logistic ranker weights

browser
  BM25 (749 chunks) ─┐
  e5 query embedding ─┴→ RRF fusion → page collapse → learned rerank → answer extraction → citation
```

The retrieval pipeline lives in `src/shared/search.ts` and is used unchanged by the browser, by the
Node evaluation harness and by the tests, so the published numbers describe the code the visitor
actually runs.

### Why each piece exists

| Piece | Reason |
| --- | --- |
| Arabic normalisation + light stemmer | `التعلم` / `التَّعَلُّم` / `تعلم` must collide; `إ` / `ا` / `آ` are the same letter to a reader and different bytes to a computer. |
| BM25 + dense + RRF | Lexical search nails names, numbers and rare terms; embeddings catch paraphrase. RRF combines them by rank, because a BM25 score and a cosine similarity are not comparable numbers. |
| Page-level collapse before reranking | The citation unit is a page, so the reranker reads pages. A chunk that wins lexically is not always the chunk holding the answer. |
| Learned reranker | Trained offline on the candidate distribution it meets in production. Fast (13 ms) and inspectable: the weights are in the admin report. |
| Vocabulary-coverage gate | A question about the dollar exchange rate shares almost no words with a corpus about machine learning. This separates in-scope from out-of-scope far better than any absolute relevance score. |
| Extractive answers | Zero cost, zero hallucination, and the quote is verifiable against the cited page. |

---

## Measured results

44 held-out Arabic questions: 35 answerable (each with a gold document, gold page and a verbatim
gold phrase) and 9 deliberately out-of-scope. The refusal threshold was calibrated on a separate
dev split of 10 questions and never on the test split. Rebuild with `npm run eval`.

| Configuration | Recall@1 | Recall@5 | MRR | p50 latency |
| --- | --- | --- | --- | --- |
| BM25 only | 68.6% | 94.3% | 0.780 | <1 ms |
| Dense only (e5-small, 8-bit) | 68.6% | 97.1% | 0.795 | 9 ms |
| Hybrid (BM25 + dense, RRF) | 68.6% | **97.1%** | **0.805** | 9 ms |
| Hybrid + learned rerank (served) | **71.4%** | 91.4% | 0.814 | 12 ms |

End-to-end behaviour of the served configuration:

| Metric | Score |
| --- | --- |
| Citation accuracy (cited page is the gold page) | 65.7% |
| Answer accuracy (gold phrase present in the extracted answer) | 68.6% |
| Refusal accuracy on out-of-scope questions | 88.9% |
| False refusal rate on in-scope questions | 8.6% |

Notes on the numbers, because they are not all flattering:

- Reranking buys **+2.8 points of Recall@1** over plain fusion and loses 5.7 points of Recall@5,
  because reordering 16 candidates can push a correct page from rank 3 to rank 6. If the product
  cared about "somewhere in the top 5" rather than "first", plain hybrid fusion would be the better
  default.
- A cross-encoder reranker (`bge-reranker-base`, 4/8-bit ONNX) was implemented and measured first.
  It scored **worse** than plain fusion on this corpus (Recall@1 54.3% against 71.4%): the quantised
  model produced very low scores for genuinely relevant Arabic pages. It is still in the repo
  (`RERANK_STRATEGY=cross-encoder`) and reported honestly rather than deleted.
- The served model is the 8-bit quantised file (118 MB). The 4-bit file published for this model is
  399 MB, bigger than the 8-bit one, and in an earlier build it cost about 5 points of dense
  Recall@1 (62.9% against 68.6%) for a larger download. `EMBEDDING_DTYPE=q4 npm run index && npm run
  eval` reproduces those numbers; every figure in this README comes from the served configuration.
- 8.6% of answerable questions are refused. That is the deliberate trade for refusing 88.9% of
  questions the corpus cannot answer; the threshold is a slider in the UI so the trade is visible.

---

## Running it

```bash
npm install
npm run corpus        # rebuild the PDFs (needs Chrome + poppler) — artifacts are committed
npm run index         # chunk + embed (downloads the model once)
npm run train-ranker  # retrain the logistic reranker
npm run eval          # writes data/eval/results.json
npm run dev:client    # http://localhost:5173
npm run build         # static site in dist/client
npm test              # 42 unit + data-integrity tests
```

`npm run eval` is the harness: it calibrates the refusal threshold on the dev split, then scores
four configurations on the test split and writes both the summary and the per-question breakdown
that the admin report displays.

---

## What it cannot do

- **It cannot answer beyond its 12 documents.** They are Arabic Wikipedia articles about AI and
  machine learning. Anything else should be refused, and about one in ten in-scope questions is
  refused too.
- **It cannot compose.** Answers are extracted sentences, not written summaries. Ask a question
  whose answer spans three pages and you will get the best page, plus at most one supporting page.
- **It is not a search engine for the open web.** There is no crawling and no freshness; the corpus
  is frozen at build time.
- **Arabic dialect coverage is uneven.** The normaliser handles the common Egyptian question words,
  but heavy Franco-Arabic (`3` for ع, `7` for ح) is not transliterated.
- **The admin page is a static report, not a protected console.** It shows no private data (public
  articles, public scores), so it ships without a login. A server deployment with real auth is not
  part of this demo.
- **Long pages lose context.** Chunks are ~430 characters and never cross a page boundary, which
  keeps citations exact but can split one argument across two chunks.

---

## Data and licensing

The corpus is 12 articles from Arabic Wikipedia, redistributed under CC BY-SA 4.0, converted to PDF
for stable page numbers. Every citation opens the PDF at the cited page, so any claim can be checked
by hand. Code is MIT.
