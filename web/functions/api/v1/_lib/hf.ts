// "Import from Hugging Face": index a .safetensors file that stays on Hugging Face.
// The link is pinned to a commit SHA, the size and SHA-256 come from Hugging Face's own
// file metadata, and the safetensors header is range-fetched and validated exactly like a
// hosted upload. Nothing is rehosted.

import { SHA256_RE } from '../../../../shared/card';
import { HttpError, sha256Hex } from './http';
import { MAX_FILE_BYTES, MAX_HEADER_BYTES } from './limits';

const HF = 'https://huggingface.co';
const SEGMENT = '[A-Za-z0-9][A-Za-z0-9._-]{0,95}';
const HF_FILE_RE = new RegExp(`^/(${SEGMENT})/(${SEGMENT})/(?:blob|resolve)/([A-Za-z0-9][A-Za-z0-9._-]{0,99})/(.+\\.safetensors)$`);
const COMMIT_RE = /^[0-9a-f]{40}$/;
/** Files without an LFS pointer carry no SHA-256, so they are hashed here; cap what gets buffered. */
const MAX_INLINE_HASH_BYTES = 32 * 1024 * 1024;

export interface HfFileRef {
  repo: string;
  ref: string;
  path: string;
}

export interface ResolvedHfFile {
  repo: string;
  commit: string;
  path: string;
  size: number;
  sha256: string;
  /** Commit-pinned download URL. */
  url: string;
  /** The first 8 + N bytes of the file (the safetensors header). */
  headerPrefix: Uint8Array;
}

/** Accepts only https://huggingface.co/<org>/<model>/(blob|resolve)/<ref>/<path>.safetensors. */
export function parseHfUrl(value: unknown): HfFileRef {
  let url: URL;
  try {
    url = new URL(String(value));
  } catch {
    throw new HttpError(422, 'invalid_hf_url', 'Not a URL.');
  }
  if (url.protocol !== 'https:' || url.hostname !== 'huggingface.co' || url.port || url.username || url.password) {
    throw new HttpError(422, 'invalid_hf_url', 'Only https://huggingface.co links to a .safetensors file can be imported.');
  }
  let pathname: string;
  try {
    pathname = decodeURIComponent(url.pathname);
  } catch {
    throw new HttpError(422, 'invalid_hf_url', 'Malformed URL path.');
  }
  const match = HF_FILE_RE.exec(pathname);
  const path = match?.[4] ?? '';
  if (!match || path.length > 300 || path.split('/').some((part) => !part || part === '.' || part === '..') || /[\u0000-\u001f\\?#%]/.test(path)) {
    throw new HttpError(422, 'invalid_hf_url', 'Expected https://huggingface.co/<org>/<model>/blob/<revision>/<file>.safetensors.');
  }
  return { repo: `${match[1]}/${match[2]}`, ref: match[3], path };
}

const encodePath = (path: string) => path.split('/').map(encodeURIComponent).join('/');

async function hfJson(fetchImpl: typeof fetch, url: string, init?: RequestInit): Promise<unknown> {
  let response: Response;
  try {
    response = await fetchImpl(url, { ...init, headers: { Accept: 'application/json', ...(init?.headers ?? {}) } });
  } catch {
    throw new HttpError(502, 'hf_unreachable', 'Could not reach Hugging Face.');
  }
  if (response.status === 401 || response.status === 403 || response.status === 404) {
    throw new HttpError(422, 'hf_not_found', 'Repository, revision or file not found on Hugging Face (private and gated repos cannot be imported).');
  }
  if (!response.ok) throw new HttpError(502, 'hf_unreachable', `Hugging Face answered ${response.status}.`);
  return response.json();
}

export async function resolveHfFile(ref: HfFileRef, fetchImpl: typeof fetch = fetch): Promise<ResolvedHfFile> {
  // 1. Pin the revision to a commit.
  const revision = (await hfJson(fetchImpl, `${HF}/api/models/${ref.repo}/revision/${encodeURIComponent(ref.ref)}`)) as { sha?: unknown };
  const commit = String(revision.sha ?? '');
  if (!COMMIT_RE.test(commit)) throw new HttpError(502, 'hf_unreachable', 'Hugging Face did not return a commit SHA.');

  // 2. Size and content hash from Hugging Face's file metadata.
  const info = (await hfJson(fetchImpl, `${HF}/api/models/${ref.repo}/paths-info/${commit}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ paths: [ref.path], expand: false }),
  })) as Array<{ type?: string; path?: string; size?: unknown; lfs?: { oid?: unknown; size?: unknown } }>;
  const file = Array.isArray(info) ? info.find((item) => item.path === ref.path && item.type === 'file') : undefined;
  if (!file) throw new HttpError(422, 'hf_not_found', 'File not found at that revision.');
  const size = Number(file.lfs?.size ?? file.size);
  if (!Number.isSafeInteger(size) || size < 10) throw new HttpError(422, 'invalid_artifact', 'File is too small to be a safetensors file.');
  if (size > MAX_FILE_BYTES) throw new HttpError(413, 'file_too_large', `File exceeds ${MAX_FILE_BYTES} bytes.`);

  const url = `${HF}/${ref.repo}/resolve/${commit}/${encodePath(ref.path)}`;

  // 3. Fetch the header bytes (and, without an LFS hash, the whole small file).
  let sha256 = typeof file.lfs?.oid === 'string' && SHA256_RE.test(file.lfs.oid) ? file.lfs.oid : '';
  const wantWhole = !sha256;
  if (wantWhole && size > MAX_INLINE_HASH_BYTES) {
    throw new HttpError(422, 'hf_no_sha256', 'Hugging Face reports no SHA-256 for this file and it is too large to hash here.');
  }
  const end = wantWhole ? size - 1 : Math.min(size, 8 + MAX_HEADER_BYTES) - 1;
  let response: Response;
  try {
    response = await fetchImpl(url, { headers: { Range: `bytes=0-${end}` } });
  } catch {
    throw new HttpError(502, 'hf_unreachable', 'Could not download the file header from Hugging Face.');
  }
  if (response.status !== 200 && response.status !== 206) {
    throw new HttpError(response.status === 404 ? 422 : 502, 'hf_unreachable', `Hugging Face answered ${response.status} for the file.`);
  }
  const bytes = new Uint8Array(await readCapped(response, end + 1));
  if (wantWhole) {
    if (bytes.byteLength !== size) throw new HttpError(502, 'hf_unreachable', 'Hugging Face returned a different number of bytes than it reported.');
    sha256 = await sha256Hex(bytes);
  }
  return { repo: ref.repo, commit, path: ref.path, size, sha256, url, headerPrefix: bytes.subarray(0, Math.min(bytes.byteLength, 8 + MAX_HEADER_BYTES)) };
}

/** Read at most `limit` bytes of a response body, even if the server ignores the Range header. */
async function readCapped(response: Response, limit: number): Promise<ArrayBuffer> {
  const reader = response.body?.getReader();
  if (!reader) return new ArrayBuffer(0);
  const chunks: Uint8Array[] = [];
  let total = 0;
  while (total < limit) {
    const { done, value } = await reader.read();
    if (done) break;
    const take = value.subarray(0, limit - total);
    chunks.push(take);
    total += take.byteLength;
  }
  await reader.cancel().catch(() => undefined);
  const out = new Uint8Array(total);
  let offset = 0;
  for (const chunk of chunks) {
    out.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return out.buffer;
}

/**
 * false only on a definite "no such public model". Hugging Face answers 401 for repos
 * that do not exist or are private, and 200 for public and gated ones. Outages and rate
 * limits do not block a push.
 */
export async function modelExistsOnHf(modelId: string, fetchImpl: typeof fetch = fetch): Promise<boolean> {
  try {
    const response = await fetchImpl(`${HF}/api/models/${modelId}`, { method: 'GET', headers: { Accept: 'application/json' } });
    return response.status !== 401 && response.status !== 404;
  } catch {
    return true;
  }
}
