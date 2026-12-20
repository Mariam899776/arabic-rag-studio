export interface CorpusDocument {
  id: string;
  slug: string;
  title: string;
  sourceUrl: string;
  license: string;
  pages: number;
  characters: number;
  sha256: string;
  file: string;
}

export interface PageRecord {
  docId: string;
  page: number;
  text: string;
}

export interface Chunk {
  id: string;
  docId: string;
  docTitle: string;
  page: number;
  index: number;
  text: string;
  tokens: string[];
  length: number;
}

export interface CandidateScores {
  bm25: number;
  dense: number;
  rrf: number;
  rerank: number;
}

export interface SearchHit extends CandidateScores {
  chunkId: string;
  docId: string;
  docTitle: string;
  page: number;
  text: string;
  rank: number;
}

export interface Citation {
  docId: string;
  docTitle: string;
  page: number;
  chunkId: string;
  quote: string;
  file: string;
}

export interface Answer {
  refused: boolean;
  answer: string;
  citations: Citation[];
  confidence: number;
  hits: SearchHit[];
  timings: Record<string, number>;
}

export interface EvalQuestion {
  id: string;
  split: 'dev' | 'test';
  question: string;
  answerable: boolean;
  docId?: string;
  goldPages?: number[];
  goldSpan?: string;
  note?: string;
}

export interface QuestionResult {
  id: string;
  question: string;
  answerable: boolean;
  refused: boolean;
  recallAt1: number;
  recallAt5: number;
  mrr: number;
  citationCorrect: number;
  answerCorrect: number;
  refusalCorrect: number;
  topDocId: string | null;
  topPage: number | null;
  latencyMs: number;
}

export type RetrievalMode = 'bm25' | 'dense' | 'hybrid' | 'hybrid-rerank';

export interface EvalSummary {
  mode: RetrievalMode;
  questions: number;
  answerable: number;
  unanswerable: number;
  recallAt1: number;
  recallAt5: number;
  mrr: number;
  citationAccuracy: number;
  answerAccuracy: number;
  refusalAccuracy: number;
  falseRefusalRate: number;
  latencyP50Ms: number;
  latencyP95Ms: number;
}

export interface EvalRun {
  id: string;
  createdAt: string;
  config: {
    embeddingModel: string;
    bm25: { k1: number; b: number };
    rrfK: number;
    rerankTopN: number;
    refusalThreshold: number;
    candidateDepth: number;
  };
  summaries: EvalSummary[];
  perQuestion: Record<string, QuestionResult[]>;
  dataset: { dev: number; test: number };
}
