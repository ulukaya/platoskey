// One router for /api/v1/*. Pages mounts it through the catch-all in ../[[path]].ts, and
// tests call `handleApi` directly with fake dependencies.
//
//   GET    /keys                          list published keys
//   POST   /keys                          push (hosted upload or Hugging Face link)
//   GET    /keys/:owner/:name             resolve for pull   (:name.card.json -> raw card)
//   POST   /keys/:id/finalize             inspect and publish an upload
//   POST   /keys/:owner/:name/attest      report a reproduction
//   POST   /tokens    DELETE /tokens/:id  personal access tokens (browser session only)
//   POST   /requests                      request a key / upvote
//   GET    /me                            who the credential belongs to

import { createRequest, createToken, deleteToken, whoAmI } from '../_handlers/account';
import { attestKey, createKey, finalizeKey, listKeys, resolveKey } from '../_handlers/keys';
import type { Ctx, Env } from './context';
import { errorResponse, HttpError } from './http';
import { createDb } from './supabase';

export interface ApiDeps {
  db?: Ctx['db'];
  fetch?: typeof fetch;
  now?: () => Date;
  waitUntil?: (promise: Promise<unknown>) => void;
}

type Handler = (ctx: Ctx, ...params: string[]) => Promise<Response>;
const routes: Array<[method: string, pattern: RegExp, handler: Handler]> = [
  ['GET', /^\/keys$/, listKeys],
  ['POST', /^\/keys$/, createKey],
  ['POST', /^\/keys\/([^/]+)\/finalize$/, finalizeKey],
  ['POST', /^\/keys\/([^/]+)\/([^/]+)\/attest$/, attestKey],
  ['GET', /^\/keys\/([^/]+)\/([^/]+)$/, resolveKey],
  ['POST', /^\/tokens$/, createToken],
  ['DELETE', /^\/tokens\/([^/]+)$/, deleteToken],
  ['POST', /^\/requests$/, createRequest],
  ['GET', /^\/me$/, whoAmI],
];

export async function handleApi(request: Request, env: Env, deps: ApiDeps = {}): Promise<Response> {
  try {
    const url = new URL(request.url);
    const prefix = '/api/v1';
    if (!url.pathname.startsWith(`${prefix}/`)) throw new HttpError(404, 'not_found', 'Unknown endpoint.');
    let path: string;
    try {
      path = decodeURIComponent(url.pathname.slice(prefix.length)).replace(/\/+$/, '');
    } catch {
      throw new HttpError(400, 'bad_path', 'Malformed URL.');
    }

    const fetchImpl = deps.fetch ?? fetch;
    const ctx: Ctx = {
      request,
      url,
      env,
      fetch: fetchImpl,
      db: deps.db ?? createDb(env, fetchImpl),
      now: deps.now ?? (() => new Date()),
      waitUntil: deps.waitUntil ?? (() => undefined),
    };

    let pathMatched = false;
    for (const [method, pattern, handler] of routes) {
      const match = pattern.exec(path);
      if (!match) continue;
      pathMatched = true;
      if (method === request.method) return await handler(ctx, ...match.slice(1));
    }
    throw pathMatched
      ? new HttpError(405, 'method_not_allowed', 'Method not allowed.')
      : new HttpError(404, 'not_found', 'Unknown endpoint.');
  } catch (error) {
    return errorResponse(error);
  }
}
