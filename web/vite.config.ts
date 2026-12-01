import { readFileSync } from 'node:fs';
import react from '@vitejs/plugin-react';
import { defineConfig } from 'vitest/config';

// `vite preview` serves the production build with the same response headers Cloudflare
// Pages applies from public/_headers, so a CSP violation shows up locally.
function pagesHeaders(): Record<string, string> {
  const headers: Record<string, string> = {};
  let inGlobalBlock = false;
  for (const line of readFileSync(new URL('public/_headers', import.meta.url), 'utf8').split('\n')) {
    if (!line.trim() || line.trim().startsWith('#')) continue;
    if (!/^\s/.test(line)) {
      inGlobalBlock = line.trim() === '/*';
    } else if (inGlobalBlock) {
      const separator = line.indexOf(':');
      headers[line.slice(0, separator).trim()] = line.slice(separator + 1).trim();
    }
  }
  return headers;
}

export default defineConfig({
  base: '/',
  plugins: [react()],
  preview: { headers: pagesHeaders() },
  test: {
    environment: 'node',
    include: ['tests/**/*.test.ts'],
  },
});
