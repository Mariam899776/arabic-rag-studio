export interface LoadedIndex {
  chunks: import('../../shared/types').Chunk[];
  vectors: Float32Array[];
  pageText: Map<string, string>;
  documents: import('../../shared/types').CorpusDocument[];
  meta: { embeddingModel: string; dim: number; builtAt: string; chunks: number; pages: number; corpusHash?: string };
  ranker: import('../../shared/features').RankerWeights | null;
}
