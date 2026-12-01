// R2 access for the upload pipeline.
//
//   incoming bucket (private)  <- presigned PUT straight from the CLI, never through a Worker
//   public bucket (dl.platoskey.dev) <- written only by /finalize, content-addressed
//
// The presigner is plain AWS Signature Version 4 over the Web Crypto API. The signed
// headers include content-type and content-length, so the URL is good for exactly one
// declared size and nothing else.

import { PRESIGN_TTL_SECONDS } from './limits';

/** The parts of an R2 bucket binding this API uses (structurally compatible with R2Bucket). */
export interface BucketObject {
  size: number;
  /** Changes whenever the object is overwritten with different bytes. */
  etag: string;
}
export interface BucketObjectBody extends BucketObject {
  body: ReadableStream;
  arrayBuffer(): Promise<ArrayBuffer>;
}
export interface BucketLike {
  head(key: string): Promise<BucketObject | null>;
  /** With `onlyIf`, an object that fails the precondition comes back without a body. */
  get(
    key: string,
    options?: { range?: { offset: number; length: number }; onlyIf?: { etagMatches?: string } },
  ): Promise<BucketObjectBody | BucketObject | null>;
  put(
    key: string,
    value: ReadableStream | ArrayBuffer | Uint8Array,
    options?: {
      sha256?: string;
      httpMetadata?: { contentType?: string; contentDisposition?: string; cacheControl?: string };
    },
  ): Promise<unknown>;
  delete(key: string): Promise<void>;
}

export const incomingObjectKey = (keyId: string) => `incoming/${keyId}.safetensors`;
export const publicObjectKey = (sha256: string) => `sha256/${sha256}.safetensors`;
export const publicObjectUrl = (downloadOrigin: string, sha256: string) =>
  `${downloadOrigin.replace(/\/+$/, '')}/${publicObjectKey(sha256)}`;

const encoder = new TextEncoder();
const hex = (buffer: ArrayBuffer) => [...new Uint8Array(buffer)].map((byte) => byte.toString(16).padStart(2, '0')).join('');

async function hmac(key: ArrayBuffer | Uint8Array, message: string): Promise<ArrayBuffer> {
  const cryptoKey = await crypto.subtle.importKey('raw', key as BufferSource, { name: 'HMAC', hash: 'SHA-256' }, false, ['sign']);
  return crypto.subtle.sign('HMAC', cryptoKey, encoder.encode(message));
}

// RFC 3986 unreserved characters stay; everything else is percent-encoded.
const uriEncode = (value: string) =>
  encodeURIComponent(value).replace(/[!'()*]/g, (ch) => `%${ch.charCodeAt(0).toString(16).toUpperCase()}`);

export interface PresignInput {
  method: 'GET' | 'PUT';
  host: string;
  /** Absolute path, unencoded: "/bucket/key". */
  path: string;
  region: string;
  accessKeyId: string;
  secretAccessKey: string;
  expiresSeconds: number;
  /** Extra headers the client must send exactly as given. `host` is always signed. */
  signedHeaders?: Record<string, string>;
  now?: Date;
}

/** SigV4 query-string presigning for an S3-compatible endpoint. */
export async function presignUrl(input: PresignInput): Promise<string> {
  const now = input.now ?? new Date();
  const amzDate = now.toISOString().replace(/[-:]|\.\d{3}/g, '');
  const date = amzDate.slice(0, 8);
  const scope = `${date}/${input.region}/s3/aws4_request`;

  const headers: Record<string, string> = { host: input.host };
  for (const [name, value] of Object.entries(input.signedHeaders ?? {})) headers[name.toLowerCase()] = value.trim();
  const headerNames = Object.keys(headers).sort();

  const query: Array<[string, string]> = [
    ['X-Amz-Algorithm', 'AWS4-HMAC-SHA256'],
    ['X-Amz-Credential', `${input.accessKeyId}/${scope}`],
    ['X-Amz-Date', amzDate],
    ['X-Amz-Expires', String(input.expiresSeconds)],
    ['X-Amz-SignedHeaders', headerNames.join(';')],
  ];
  const canonicalQuery = query.map(([key, value]) => `${uriEncode(key)}=${uriEncode(value)}`).sort().join('&');
  const canonicalPath = input.path.split('/').map(uriEncode).join('/');
  const canonicalRequest = [
    input.method,
    canonicalPath,
    canonicalQuery,
    ...headerNames.map((name) => `${name}:${headers[name]}`),
    '',
    headerNames.join(';'),
    'UNSIGNED-PAYLOAD',
  ].join('\n');

  const stringToSign = [
    'AWS4-HMAC-SHA256',
    amzDate,
    scope,
    hex(await crypto.subtle.digest('SHA-256', encoder.encode(canonicalRequest))),
  ].join('\n');

  let key: ArrayBuffer | Uint8Array = encoder.encode(`AWS4${input.secretAccessKey}`);
  for (const part of [date, input.region, 's3', 'aws4_request']) key = await hmac(key, part);
  const signature = hex(await hmac(key, stringToSign));
  return `https://${input.host}${canonicalPath}?${canonicalQuery}&X-Amz-Signature=${signature}`;
}

export interface R2Credentials {
  R2_ACCOUNT_ID: string;
  R2_ACCESS_KEY_ID: string;
  R2_SECRET_ACCESS_KEY: string;
  R2_INCOMING_BUCKET: string;
}

export interface PresignedUpload {
  url: string;
  method: 'PUT';
  headers: Record<string, string>;
  expires_in: number;
}

/** A 10-minute PUT URL for one object in the incoming bucket, locked to type and length. */
export async function presignIncomingPut(env: R2Credentials, objectKey: string, contentLength: number, now?: Date): Promise<PresignedUpload> {
  const headers = { 'content-type': 'application/octet-stream', 'content-length': String(contentLength) };
  const url = await presignUrl({
    method: 'PUT',
    host: `${env.R2_ACCOUNT_ID}.r2.cloudflarestorage.com`,
    path: `/${env.R2_INCOMING_BUCKET}/${objectKey}`,
    region: 'auto',
    accessKeyId: env.R2_ACCESS_KEY_ID,
    secretAccessKey: env.R2_SECRET_ACCESS_KEY,
    expiresSeconds: PRESIGN_TTL_SECONDS,
    signedHeaders: headers,
    now,
  });
  return { url, method: 'PUT', headers, expires_in: PRESIGN_TTL_SECONDS };
}
