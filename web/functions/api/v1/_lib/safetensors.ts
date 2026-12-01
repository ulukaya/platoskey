// Strict safetensors header parser. Pure functions over bytes: no I/O, no Node APIs.
//
// File layout: 8 bytes little-endian u64 N, then N bytes of JSON, then tensor data.
// A file is accepted only if every byte is accounted for: the header is small, plain
// JSON; each tensor has an allowed float dtype and a byte range equal to shape x dtype
// size; ranges tile the data section from 0 with no gap or overlap; and
// 8 + N + data length equals the file size. Pickles, zip archives, polyglots with
// appended payloads and anything else that is not exactly a safetensors file fail here.

import { ALLOWED_DTYPES, MAX_FILE_BYTES, MAX_HEADER_BYTES, MAX_TENSORS } from './limits';

export type SafetensorsErrorCode =
  | 'file_too_large'
  | 'file_too_small'
  | 'header_too_large'
  | 'header_truncated'
  | 'header_not_json'
  | 'header_invalid'
  | 'too_many_tensors'
  | 'dtype_not_allowed'
  | 'offsets_not_contiguous'
  | 'trailing_bytes'
  | 'card_mismatch';

export class SafetensorsError extends Error {
  constructor(readonly code: SafetensorsErrorCode, message: string) {
    super(message);
    this.name = 'SafetensorsError';
  }
}

export interface TensorInfo {
  name: string;
  dtype: string;
  shape: number[];
  start: number;
  end: number;
}

export interface SafetensorsHeader {
  headerBytes: number;
  dataBytes: number;
  tensors: TensorInfo[];
  metadata: Record<string, string>;
}

/** The slice of a Key Card the tensor table is checked against. */
export interface CardTensorSpec {
  donor: { dim: number | number[] };
  recipient: { dim: number | number[] };
  transform: {
    matrix_orientation?: string;
    tensor_names?: Record<string, string>;
  };
}

const fail = (code: SafetensorsErrorCode, message: string): never => {
  throw new SafetensorsError(code, message);
};

const isPlainObject = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

const isIndex = (value: unknown): value is number =>
  typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;

/** Bytes to fetch before the header can be parsed: 8 + N. Validates N. */
export function headerSpan(first8: Uint8Array, fileSize: number): number {
  if (!Number.isSafeInteger(fileSize) || fileSize > MAX_FILE_BYTES) {
    fail('file_too_large', `file is larger than ${MAX_FILE_BYTES} bytes`);
  }
  if (fileSize < 10 || first8.byteLength < 8) fail('file_too_small', 'file is too small to be a safetensors file');
  const n = new DataView(first8.buffer, first8.byteOffset, 8).getBigUint64(0, true);
  if (n > BigInt(MAX_HEADER_BYTES)) {
    fail('header_too_large', `declared header length ${n} exceeds ${MAX_HEADER_BYTES} bytes (not a safetensors file?)`);
  }
  if (n < 2n) fail('header_invalid', 'declared header length is too small');
  const span = 8 + Number(n);
  if (span > fileSize) fail('header_truncated', 'declared header length runs past the end of the file');
  return span;
}

// JSON.parse keeps the last of two duplicate keys, while other parsers keep the first or
// reject. Refuse the ambiguity so every reader sees the same tensor table.
function assertNoDuplicateKeys(text: string): void {
  const stack: Array<Set<string> | null> = [];
  let expectKey = false;
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (ch === '"') {
      const start = i + 1;
      i += 1;
      while (i < text.length && text[i] !== '"') i += text[i] === '\\' ? 2 : 1;
      const keys = stack[stack.length - 1];
      if (expectKey && keys) {
        const key = JSON.parse(`"${text.slice(start, i)}"`) as string;
        if (keys.has(key)) fail('header_invalid', `duplicate key ${JSON.stringify(key)} in header`);
        keys.add(key);
        expectKey = false;
      }
    } else if (ch === '{') {
      stack.push(new Set());
      expectKey = true;
    } else if (ch === '[') {
      stack.push(null);
      expectKey = false;
    } else if (ch === '}' || ch === ']') {
      stack.pop();
      expectKey = false;
    } else if (ch === ',') {
      expectKey = stack[stack.length - 1] != null;
    }
  }
}

/**
 * Parse and validate the header. `prefix` must hold at least the first
 * `headerSpan(prefix, fileSize)` bytes of the file; `fileSize` is the full object size.
 */
export function parseSafetensorsHeader(prefix: Uint8Array, fileSize: number): SafetensorsHeader {
  const span = headerSpan(prefix, fileSize);
  if (prefix.byteLength < span) fail('header_truncated', 'not enough bytes supplied to read the header');
  const headerBytes = span - 8;
  const raw = prefix.subarray(8, span);
  if (raw[0] !== 0x7b) fail('header_not_json', 'header does not start with "{" (not a safetensors file)');

  let text = '';
  let parsed: unknown;
  try {
    text = new TextDecoder('utf-8', { fatal: true }).decode(raw);
    parsed = JSON.parse(text);
  } catch {
    fail('header_not_json', 'header is not valid UTF-8 JSON');
  }
  if (!isPlainObject(parsed)) return fail('header_not_json', 'header is not a JSON object');
  assertNoDuplicateKeys(text);

  const metadata: Record<string, string> = {};
  const tensors: TensorInfo[] = [];
  for (const [name, value] of Object.entries(parsed)) {
    if (name === '__metadata__') {
      if (!isPlainObject(value)) return fail('header_invalid', '__metadata__ must be an object');
      for (const [key, item] of Object.entries(value)) {
        if (typeof item !== 'string') return fail('header_invalid', '__metadata__ values must be strings');
        metadata[key] = item;
      }
      continue;
    }
    if (!name || name.length > 128) fail('header_invalid', 'tensor names must be 1-128 characters');
    if (!isPlainObject(value)) return fail('header_invalid', `tensor ${JSON.stringify(name)} is not an object`);
    const keys = Object.keys(value).sort().join(',');
    if (keys !== 'data_offsets,dtype,shape') {
      fail('header_invalid', `tensor ${JSON.stringify(name)} must have exactly dtype, shape and data_offsets`);
    }
    const { dtype, shape, data_offsets: offsets } = value;
    if (typeof dtype !== 'string' || !Object.hasOwn(ALLOWED_DTYPES, dtype)) {
      return fail('dtype_not_allowed', `tensor ${JSON.stringify(name)} has dtype ${JSON.stringify(dtype)}; allowed: ${Object.keys(ALLOWED_DTYPES).join(', ')}`);
    }
    if (!Array.isArray(shape) || shape.length > 8 || !shape.every((dim) => isIndex(dim) && dim >= 1)) {
      return fail('header_invalid', `tensor ${JSON.stringify(name)} has an invalid shape`);
    }
    if (!Array.isArray(offsets) || offsets.length !== 2 || !offsets.every(isIndex)) {
      return fail('header_invalid', `tensor ${JSON.stringify(name)} has invalid data_offsets`);
    }
    const [start, end] = offsets as [number, number];
    let bytes = ALLOWED_DTYPES[dtype];
    for (const dim of shape as number[]) {
      bytes *= dim;
      if (bytes > MAX_FILE_BYTES) fail('header_invalid', `tensor ${JSON.stringify(name)} is larger than the file can be`);
    }
    if (end - start !== bytes) {
      fail('header_invalid', `tensor ${JSON.stringify(name)}: data_offsets span ${end - start} bytes but shape x dtype is ${bytes}`);
    }
    tensors.push({ name, dtype, shape: shape as number[], start, end });
    if (tensors.length > MAX_TENSORS) fail('too_many_tensors', `more than ${MAX_TENSORS} tensors`);
  }
  if (!tensors.length) fail('header_invalid', 'file contains no tensors');

  tensors.sort((a, b) => a.start - b.start);
  let cursor = 0;
  for (const tensor of tensors) {
    if (tensor.start !== cursor) {
      fail('offsets_not_contiguous', `tensor ${JSON.stringify(tensor.name)} starts at ${tensor.start}, expected ${cursor}`);
    }
    cursor = tensor.end;
  }
  if (8 + headerBytes + cursor !== fileSize) {
    fail('trailing_bytes', `file is ${fileSize} bytes but header and tensors account for ${8 + headerBytes + cursor}`);
  }
  return { headerBytes, dataBytes: cursor, tensors, metadata };
}

const ROLES = ['W', 'mu_src', 'mu_tgt', 'scale', 'bias'] as const;

/** Every tensor the card names must exist, and W (plus means, bias, scale) must fit the card's dims. */
export function checkHeaderAgainstCard(header: SafetensorsHeader, card: CardTensorSpec): void {
  const dIn = card.donor.dim;
  const dOut = card.recipient.dim;
  if (typeof dIn !== 'number' || typeof dOut !== 'number') {
    return fail('card_mismatch', 'donor.dim and recipient.dim must be single integers for a hosted key');
  }
  const names = card.transform.tensor_names ?? {};
  if (!names.W) fail('card_mismatch', 'card.transform.tensor_names must name the W tensor');
  const byName = new Map(header.tensors.map((tensor) => [tensor.name, tensor]));
  const shapeOf = (role: string): number[] | undefined => {
    const stored = names[role];
    if (stored === undefined) return undefined;
    const tensor = byName.get(stored);
    if (!tensor) return fail('card_mismatch', `card names tensor ${JSON.stringify(stored)} (${role}) but the file does not contain it`);
    return tensor.shape;
  };
  for (const role of Object.keys(names)) {
    if (!(ROLES as readonly string[]).includes(role)) fail('card_mismatch', `unknown tensor role ${JSON.stringify(role)}`);
  }

  const expectW = card.transform.matrix_orientation === 'col_vector_Wx' ? [dOut, dIn] : [dIn, dOut];
  const w = shapeOf('W')!;
  if (w.length !== 2 || w[0] !== expectW[0] || w[1] !== expectW[1]) {
    fail('card_mismatch', `W has shape [${w.join(', ')}] but the card implies [${expectW.join(', ')}]`);
  }
  const vector = (role: string, dim: number) => {
    const shape = shapeOf(role);
    if (shape && !(shape.length === 1 && shape[0] === dim)) {
      fail('card_mismatch', `${role} has shape [${shape.join(', ')}] but the card implies [${dim}]`);
    }
  };
  vector('mu_src', dIn);
  vector('mu_tgt', dOut);
  vector('bias', dOut);
  const scale = shapeOf('scale');
  if (scale) {
    const count = scale.reduce((product, dim) => product * dim, 1);
    if (count !== 1 && count !== dOut) fail('card_mismatch', `scale has ${count} elements; expected 1 or ${dOut}`);
  }
}

/** Convenience for callers that already hold the leading bytes of the file. */
export function validateSafetensors(prefix: Uint8Array, fileSize: number, card?: CardTensorSpec): SafetensorsHeader {
  const header = parseSafetensorsHeader(prefix, fileSize);
  if (card) checkHeaderAgainstCard(header, card);
  return header;
}
