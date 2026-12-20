/// <reference lib="webworker" />
/**
 * Embedding worker: runs multilingual-e5 in the browser with ONNX/WASM.
 * Keeping it off the main thread means the chat stays responsive while the
 * 118MB model downloads and while a query is embedded.
 */
import { env, pipeline } from '@huggingface/transformers';

env.allowLocalModels = false;
env.useBrowserCache = true;

const MODEL = 'Xenova/multilingual-e5-small';
let extractorPromise: Promise<any> | null = null;

async function getExtractor() {
  if (!extractorPromise) {
    extractorPromise = pipeline('feature-extraction', MODEL, {
      dtype: 'q8',
      progress_callback: (progress: any) => {
        if (progress?.status === 'progress' && progress.total) {
          self.postMessage({ type: 'progress', loaded: progress.loaded, total: progress.total, file: progress.file });
        }
      },
    });
  }
  return extractorPromise;
}

self.onmessage = async (event: MessageEvent) => {
  const data = event.data;
  if (data.type === 'init') {
    try {
      await getExtractor();
      self.postMessage({ type: 'ready' });
    } catch (error) {
      self.postMessage({ type: 'error', message: String(error) });
    }
    return;
  }
  if (data.type === 'embed') {
    try {
      const extractor = await getExtractor();
      const output = await extractor([`query: ${data.text}`], { pooling: 'mean', normalize: true });
      const vector = new Float32Array(output.tolist()[0]);
      self.postMessage({ type: 'vector', id: data.id, vector }, [vector.buffer]);
    } catch (error) {
      self.postMessage({ type: 'error', id: data.id, message: String(error) });
    }
  }
};
