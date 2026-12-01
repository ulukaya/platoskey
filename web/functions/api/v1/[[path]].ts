// Cloudflare Pages Function: every /api/v1/* request enters here.
// Routing, handlers and helpers live in ./_lib and ./_handlers (no route exports there).

import type { Env } from './_lib/context';
import { handleApi } from './_lib/router';

interface PagesContext {
  request: Request;
  env: Env;
  waitUntil(promise: Promise<unknown>): void;
}

export const onRequest = (context: PagesContext): Promise<Response> =>
  handleApi(context.request, context.env, { waitUntil: (promise) => context.waitUntil(promise) });
