import { StrictMode, useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Status } from './components';
import { hubReady, useSession } from './hub';
import type { Hub } from './hub/types';
import { Docs } from './pages/Docs';
import { Home } from './pages/Home';
import { KeyPage } from './pages/KeyPage';
import { New } from './pages/New';
import { Requests } from './pages/Requests';
import { parseRoute, useLocation } from './router';
import './styles.css';

const UPSTREAM = 'https://hazyresearch.stanford.edu/blog/2026-11-25-platos-key';

function Account({ hub }: { hub: Hub }) {
  const session = useSession(hub);
  if (hub.mode === 'static') return null;
  return session
    ? <button type="button" className="link-button" onClick={() => hub.signOut()} title="Sign out"><span className="mono">@{session.handle}</span></button>
    : <button type="button" className="link-button" onClick={() => hub.signIn()}>Sign in</button>;
}

function App() {
  const { pathname, search } = useLocation();
  const route = parseRoute(pathname);
  const [hub, setHub] = useState<Hub | null>(null);
  const [failure, setFailure] = useState<string | null>(null);
  useEffect(() => {
    hubReady.then(setHub, (error: unknown) => setFailure(error instanceof Error ? error.message : String(error)));
  }, []);
  useEffect(() => {
    if (route.page === 'home') document.title = "Plato's Key · keys between models";
    if (route.page === 'missing') document.title = "Not found · Plato's Key";
  }, [route.page]);

  const current = (page: string) => (route.page === page ? 'page' : undefined);
  return (
    <>
      <a className="skip-link" href="#content">Skip to content</a>
      <header className="site-header">
        <nav className="shell" aria-label="Main">
          <a className="brand mono" href="/" aria-current={current('home')}>platoskey</a>
          <a href="/requests" aria-current={current('requests')}>Requests</a>
          <a href="/new" aria-current={current('new')}>New</a>
          <a href="/docs" aria-current={current('docs')}>Docs</a>
          <span className="spacer" />
          {hub && <Account hub={hub} />}
        </nav>
      </header>
      <main className="shell" id="content" tabIndex={-1}>
        {failure && <Status tone="error">Could not start: {failure}</Status>}
        {hub && route.page === 'home' && <Home hub={hub} search={search} />}
        {hub && route.page === 'key' && <KeyPage key={`${route.owner}/${route.name}`} hub={hub} owner={route.owner} name={route.name} />}
        {hub && route.page === 'requests' && <Requests hub={hub} />}
        {hub && route.page === 'new' && <New hub={hub} />}
        {route.page === 'docs' && <Docs />}
        {route.page === 'missing' && <><h1>Not found</h1><p>Nothing lives at this address. <a href="/">Browse keys</a>.</p></>}
      </main>
      <footer className="site-footer">
        <p className="shell">
          Independent, unofficial hub · Plato's Key research by <a href={UPSTREAM} rel="noreferrer noopener" target="_blank">Stanford Hazy Research</a>
          {hub?.mode === 'static' && <span> · Static snapshot <time className="mono" dateTime={hub.snapshotDate ?? undefined}>{hub.snapshotDate}</time></span>}
        </p>
      </footer>
    </>
  );
}

createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>);
