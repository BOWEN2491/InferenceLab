/** Application shell and source-bundle loading for the Bench and Evidence workspaces. */

import { lazy, Suspense, useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Bench } from './bench.tsx';
import { loadEvidence } from './evidence-data.ts';
import type { EvidenceBundle } from './evidence-data.ts';
import './workstation.css';

const Evidence = lazy(async () => ({ default: (await import('./evidence.tsx')).Evidence }));

function Brand() {
  return <div className="brand"><span className="brand-mark">
    <svg viewBox="0 0 28 28" aria-hidden="true">
      <path d="M4 14h5l3-7 4 14 3-7h5" fill="none" stroke="currentColor" strokeWidth="1.7"
        strokeLinejoin="round" strokeLinecap="round"/>
    </svg></span><span><b>InferenceLab</b><small>Flight Recorder</small></span></div>;
}

function App() {
  const [view, setView] = useState(window.location.hash === '#evidence' ? 'evidence' : 'bench');
  const [theme, setTheme] = useState(localStorage.getItem('inferencelab-theme') === 'light' ? 'light' : 'dark');
  const [bundle, setBundle] = useState<EvidenceBundle | null>(null);
  const [error, setError] = useState(false);
  useEffect(() => {
    const setHashView = () => setView(window.location.hash === '#evidence' ? 'evidence' : 'bench');
    window.addEventListener('hashchange', setHashView);
    return () => window.removeEventListener('hashchange', setHashView);
  }, []);
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem('inferencelab-theme', theme);
  }, [theme]);
  useEffect(() => {
    const abort = new AbortController();
    void loadEvidence(abort.signal).then(setBundle).catch(() => { if (!abort.signal.aborted) setError(true); });
    return () => abort.abort();
  }, []);
  return <>
    <a className="skip-link" href="#main">Skip to workspace</a>
    <header className="app-header">
      <Brand/>
      <nav aria-label="Workspaces">
        <a href="#bench" aria-current={view === 'bench' ? 'page' : undefined}>Bench</a>
        <a href="#evidence" aria-current={view === 'evidence' ? 'page' : undefined}>Evidence</a>
      </nav>
      <button aria-label={'Switch to ' + (theme === 'dark' ? 'light' : 'dark') + ' theme'} className="theme-button"
        onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}>
        <span aria-hidden="true">{theme === 'dark' ? '☼' : '◐'}</span>{theme === 'dark' ? 'Light' : 'Dark'}
      </button>
    </header>
    {view === 'bench' ? <Bench bundle={bundle} error={error}/> : <Suspense fallback={<main>Loading evidence workspace…</main>}>
      <Evidence bundle={bundle} error={error}/>
    </Suspense>}
  </>;
}

createRoot(document.getElementById('root')!).render(<App/>);
