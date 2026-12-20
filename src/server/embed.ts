/**
 * Embedding model wrapper (transformers.js, ONNX runtime).
 *
 * Multilingual e5 runs locally: no API key, no per-query cost, and the same
 * model produces document and query vectors so the two spaces always agree.
 * e5 expects the "query: " / "passage: " prefixes; dropping them measurably
 * hurts retrieval, so they are applied here and nowhere else.
 */
import { env, pipeline } from '@huggingface/transformers';

env.cacheDir = process.env.TRANSFORMERS_CACHE ?? '.cache/transformers';
const DTYPE = (process.env.EMBEDDING_DTYPE ?? 'q4') as 'q4' | 'q8' | 'fp32' | 'int8';
env.allowRemoteModels = true;

export const EMBEDDING_MODEL = process.env.EMBEDDING_MODEL ?? 'Xenova/multilingual-e5-small';
export const EMBEDDING_DIM = Number(process.env.EMBEDDING_DIM ?? 384);

type FeatureExtractor = (texts: string[], options: Record<string, unknown>) => Promise<{ tolist(): number[][] }>;

let extractorPromise: Promise<FeatureExtractor> | null = null;

export function getExtractor(): Promise<FeatureExtractor> {
  if (!extractorPromise) {
    extractorPromise = (pipeline as any)('feature-extraction', EMBEDDING_MODEL, { dtype: DTYPE }) as Promise<FeatureExtractor>;
  }
  return extractorPromise;
}

function toVectors(output: { tolist(): number[][] }): Float32Array[] {
  return output.tolist().map((row) => {
    const vec = new Float32Array(row.length);
    let norm = 0;
    for (let i = 0; i < row.length; i += 1) {
      vec[i] = row[i];
      norm += row[i] * row[i];
    }
    norm = Math.sqrt(norm) || 1;
    for (let i = 0; i < row.length; i += 1) vec[i] /= norm; // cosine == dot product
    return vec;
  });
}

export async function embed(texts: string[], kind: 'query' | 'passage', batchSize = 16): Promise<Float32Array[]> {
  const extractor = await getExtractor();
  const prefix = kind === 'query' ? 'query: ' : 'passage: ';
  const out: Float32Array[] = [];
  for (let i = 0; i < texts.length; i += batchSize) {
    const batch = texts.slice(i, i + batchSize).map((t) => prefix + t);
    const result = await extractor(batch, { pooling: 'mean', normalize: true });
    out.push(...toVectors(result));
  }
  return out;
}

export async function embedQuery(text: string): Promise<Float32Array> {
  const [vec] = await embed([text], 'query', 1);
  return vec;
}
