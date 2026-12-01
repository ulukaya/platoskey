// History API routing for five pages. Plain <a href="/…"> links work everywhere: one
// document-level click handler turns same-origin navigations into pushState.
import { useSyncExternalStore } from 'react';
import { HANDLE_RE, NAME_RE } from '../shared/card';

export type Route =
  | { page: 'home' }
  | { page: 'key'; owner: string; name: string }
  | { page: 'requests' }
  | { page: 'new' }
  | { page: 'docs' }
  | { page: 'missing' };

export function parseRoute(pathname: string): Route {
  const parts = pathname.split('/').filter(Boolean).map((part) => {
    try {
      return decodeURIComponent(part);
    } catch {
      return '';
    }
  });
  if (parts.length === 0) return { page: 'home' };
  if (parts.length === 1) {
    if (parts[0] === 'requests' || parts[0] === 'new' || parts[0] === 'docs') return { page: parts[0] };
    return { page: 'missing' };
  }
  if (parts.length === 2 && HANDLE_RE.test(parts[0]) && NAME_RE.test(parts[1])) {
    return { page: 'key', owner: parts[0], name: parts[1] };
  }
  return { page: 'missing' };
}

const listeners = new Set<() => void>();
const notify = () => listeners.forEach((listener) => listener());

export function navigate(to: string, options: { replace?: boolean } = {}) {
  const before = window.location.pathname;
  if (options.replace) window.history.replaceState(null, '', to);
  else window.history.pushState(null, '', to);
  notify();
  if (!options.replace && window.location.pathname !== before) {
    window.scrollTo(0, 0);
    document.getElementById('content')?.focus({ preventScroll: true });
  }
}

/** Paths served as files or by the API, never by the client router. */
const isServerPath = (pathname: string) => /^\/(api|assets|spec)\//.test(pathname);

function onClick(event: MouseEvent) {
  if (event.defaultPrevented || event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
  const link = (event.target as Element | null)?.closest?.('a[href]') as HTMLAnchorElement | null;
  if (!link || link.target || link.hasAttribute('download')) return;
  const url = new URL(link.href);
  if (url.origin !== window.location.origin || isServerPath(url.pathname)) return;
  event.preventDefault();
  navigate(url.pathname + url.search + url.hash);
}

function subscribe(listener: () => void) {
  if (listeners.size === 0) {
    window.addEventListener('popstate', notify);
    document.addEventListener('click', onClick);
  }
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

/** Current location as "pathname?search"; re-renders on navigation. */
export function useLocation(): { pathname: string; search: string } {
  const href = useSyncExternalStore(subscribe, () => window.location.pathname + window.location.search);
  const split = href.indexOf('?');
  return split < 0 ? { pathname: href, search: '' } : { pathname: href.slice(0, split), search: href.slice(split) };
}

export const keyPath = (owner: string, name: string) => `/${encodeURIComponent(owner)}/${encodeURIComponent(name)}`;
