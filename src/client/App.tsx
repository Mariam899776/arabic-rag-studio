import { useEffect, useMemo, useState } from 'react';
import { BrowserEngine, Embedder } from './lib/engine';
import { loadIndex } from './lib/load-index';
import type { LoadedIndex } from './lib/types';
import Chat from './components/Chat';
import Documents from './components/Documents';
import Admin from './components/Admin';

type Route = 'chat' | 'docs' | 'admin';

function routeFromHash(): Route {
  const hash = window.location.hash.replace('#', '');
  if (hash.startsWith('/docs')) return 'docs';
  if (hash.startsWith('/admin')) return 'admin';
  return 'chat';
}

export default function App() {
  const [index, setIndex] = useState<LoadedIndex | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [status, setStatus] = useState('Setting things up…');
  const [route, setRoute] = useState<Route>(routeFromHash);
  const [embedderState, setEmbedderState] = useState<{ status: string; progress: number }>({ status: 'idle', progress: 0 });

  const embedder = useMemo(() => {
    const instance = new Embedder();
    instance.onStatus = (status, progress) => setEmbedderState({ status, progress });
    return instance;
  }, []);

  useEffect(() => {
    loadIndex(setStatus)
      .then((loaded) => {
        setIndex(loaded);
        setStatus('');
      })
      .catch((err) => setError(String(err)));
  }, []);

  useEffect(() => {
    const onHash = () => setRoute(routeFromHash());
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);

  const engine = useMemo(() => {
    if (!index) return null;
    return new BrowserEngine(index, (text) => embedder.embed(text));
  }, [index, embedder]);

  return (
    <div className="app">
      <header className="topbar">
        <a className="brand" href="#/">
          <span className="brand-mark">◧</span>
          <span>
            <strong>Arabic Document Assistant</strong>
            <small>Hybrid search, reranking, page citations</small>
          </span>
        </a>
        <nav>
          <a className={route === 'chat' ? 'active' : ''} href="#/">Chat</a>
          <a className={route === 'docs' ? 'active' : ''} href="#/docs">Documents</a>
          <a className={route === 'admin' ? 'active' : ''} href="#/admin">Admin</a>
        </nav>
      </header>

      {error && (
        <main className="state-screen">
          <h1>Could not load the index</h1>
          <p>{error}</p>
        </main>
      )}

      {!error && !index && (
        <main className="state-screen">
          <div className="spinner" />
          <h1>Preparing the documents</h1>
          <p>{status}</p>
        </main>
      )}

      {!error && index && engine && route === 'chat' && (
        <Chat engine={engine} embedder={embedder} embedderState={embedderState} documents={index.documents} index={index} />
      )}
      {!error && index && route === 'docs' && <Documents documents={index.documents} index={index} />}
      {!error && index && route === 'admin' && <Admin index={index} />}

      <footer className="footer">
        <span>
          Documents are from Arabic Wikipedia under CC BY-SA 4.0. Answers are quoted verbatim from the page cited, and the system refuses when the documents do not contain an answer.
        </span>
      </footer>
    </div>
  );
}
