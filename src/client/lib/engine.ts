import { tokenize } from '../../shared/arabic';
import type { SearchDeps } from '../../shared/search';
import { runSearch } from '../../shared/search';
import type { RetrievalMode, SearchHit } from '../../shared/types';
import type { Searchable } from '../../shared/answer';
import { makeBm25 } from './load-index';
import type { LoadedIndex } from './types';

/**
 * Runs the identical pipeline the Node server and the evaluation harness use,
 * with the embedding step delegated to the worker.
 */
export class BrowserEngine implements Searchable {
  private deps: SearchDeps;

  constructor(index: LoadedIndex, embedQuery: (text: string) => Promise<Float32Array>) {
    this.deps = {
      chunks: index.chunks,
      vectors: index.vectors,
      pageText: (docId, page) => index.pageText.get(`${docId}:${page}`) ?? '',
      bm25: makeBm25(index.chunks),
      ranker: index.ranker,
      embedQuery,
    };
  }

  vocabCoverage(query: string): number {
    const tokens = tokenize(query);
    if (tokens.length === 0) return 0;
    return tokens.filter((t) => this.deps.bm25.hasTerm(t)).length / tokens.length;
  }

  search(
    query: string,
    mode: RetrievalMode = 'hybrid-rerank',
    options: { topK?: number } = {},
  ): Promise<{ hits: SearchHit[]; timings: Record<string, number> }> {
    return runSearch(this.deps, query, mode, options);
  }
}

export class Embedder {
  private worker: Worker | null = null;
  private pending = new Map<number, { resolve: (v: Float32Array) => void; reject: (e: Error) => void }>();
  private counter = 0;
  status: 'idle' | 'loading' | 'ready' | 'error' = 'idle';
  progress = 0;
  onStatus?: (status: Embedder['status'], progress: number) => void;

  private ensureWorker(): Worker {
    if (this.worker) return this.worker;
    const worker = new Worker(new URL('../worker/embed.worker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = (event: MessageEvent) => {
      const data = event.data;
      if (data.type === 'ready') {
        this.status = 'ready';
        this.progress = 1;
        this.onStatus?.(this.status, this.progress);
      } else if (data.type === 'progress') {
        this.progress = data.total ? Math.min(0.99, data.loaded / data.total) : this.progress;
        this.onStatus?.(this.status, this.progress);
      } else if (data.type === 'vector') {
        this.pending.get(data.id)?.resolve(data.vector);
        this.pending.delete(data.id);
      } else if (data.type === 'error') {
        this.status = 'error';
        this.onStatus?.(this.status, 0);
        if (data.id) {
          this.pending.get(data.id)?.reject(new Error(data.message));
          this.pending.delete(data.id);
        }
      }
    };
    this.worker = worker;
    return worker;
  }

  async warmUp(): Promise<void> {
    if (this.status === 'ready') return;
    this.status = 'loading';
    this.onStatus?.(this.status, this.progress);
    this.ensureWorker().postMessage({ type: 'init' });
  }

  async embed(text: string): Promise<Float32Array> {
    await this.warmUp();
    const worker = this.ensureWorker();
    const id = (this.counter += 1);
    return new Promise<Float32Array>((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      worker.postMessage({ type: 'embed', id, text });
      setTimeout(() => {
        if (this.pending.has(id)) {
          this.pending.delete(id);
          reject(new Error('embedding timeout'));
        }
      }, 120000);
    });
  }
}
