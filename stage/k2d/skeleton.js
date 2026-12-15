export const SKELETON_JSON_LIMITS = Object.freeze({
  maxBytes: 4_194_304, maxDepth: 64, maxStringBytes: 1_048_576,
  maxElements: 200_000, maxObjectKeys: 10_000,
});

const encoder = new TextEncoder();
const decoder = new TextDecoder('utf-8', { fatal: true, ignoreBOM: true });
const escapes = { '"': '"', '\\': '\\', '/': '/', b: '\b', f: '\f', n: '\n', r: '\r', t: '\t' };

function reject(code) {
  throw Object.assign(new SyntaxError('Invalid K2D2: ' + code), { code });
}

function view(raw) {
  if (ArrayBuffer.isView(raw)) return new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength);
  if (raw instanceof ArrayBuffer) return new Uint8Array(raw);
  reject('bytes');
}

export function isK2D2Magic(raw) {
  const b = view(raw);
  return b.length >= 4 && b[0] === 75 && b[1] === 50 && b[2] === 68 && b[3] === 50;
}

class Decimal {
  constructor(raw) { this.raw = raw; }
}

function decode(raw, limits) {
  const cfg = { ...SKELETON_JSON_LIMITS, ...limits };
  for (const n of Object.values(cfg)) if (!Number.isSafeInteger(n) || n < 0) reject('limits');
  const bytes = view(raw);
  if (bytes.length > cfg.maxBytes) reject('json');
  if (bytes[0] === 239 && bytes[1] === 187 && bytes[2] === 191) reject('bom');
  let text;
  try { text = decoder.decode(bytes); } catch { reject('json'); }
  let i = 0, elements = 0;
  const literal = /true|false|null|-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?/y;
  const chunk = /[^"\\\x00-\x1f]+/y;
  function space() {
    while (text[i] === ' ' || text[i] === '\n' || text[i] === '\r' || text[i] === '\t') i++;
  }
  function string() {
    if (text[i++] !== '"') reject('json');
    let s = '';
    for (;;) {
      chunk.lastIndex = i;
      if (chunk.test(text)) {
        s += text.slice(i, chunk.lastIndex);
        i = chunk.lastIndex;
      }
      if (s.length > cfg.maxStringBytes) reject('json');
      const c = text[i++];
      if (c === '"') break;
      if (c !== '\\') reject('json');
      const e = text[i++];
      if (e === 'u') {
        const hex = text.slice(i, i + 4);
        if (!/^[0-9a-fA-F]{4}$/.test(hex)) reject('json');
        s += String.fromCharCode(parseInt(hex, 16));
        i += 4;
      } else {
        if (!Object.hasOwn(escapes, e)) reject('json');
        s += escapes[e];
      }
    }
    if (!s.isWellFormed() || encoder.encode(s).length > cfg.maxStringBytes) reject('json');
    return s;
  }
  function read(depth) {
    if (++elements > cfg.maxElements) reject('json');
    space();
    const c = text[i];
    if (c === '"') return string();
    if (c === '{' || c === '[') {
      if (depth >= cfg.maxDepth) reject('json');
      const map = c === '{', end = map ? '}' : ']', out = map ? new Map() : [];
      i++;
      space();
      if (text[i] !== end) {
        for (;;) {
          if (map) {
            if (out.size >= cfg.maxObjectKeys) reject('json');
            const key = string();
            space();
            if (out.has(key) || text[i++] !== ':') reject('json');
            out.set(key, read(depth + 1));
          } else out.push(read(depth + 1));
          space();
          if (text[i] !== ',') break;
          i++;
          space();
        }
      }
      if (text[i++] !== end) reject('json');
      return out;
    }
    literal.lastIndex = i;
    const match = literal.exec(text);
    if (!match) reject('json');
    i = literal.lastIndex;
    if (c === 'n') return null;
    if (c === 'f' || c === 't') return c === 't';
    return new Decimal(match[0]);
  }
  const root = read(0);
  space();
  if (i !== text.length) reject('json');
  return root;
}

function integer(value, lo, hi = Number.MAX_SAFE_INTEGER) {
  if (!(value instanceof Decimal) || value.raw.length > 17 || value.raw === '-0' ||
      !/^-?(?:0|[1-9][0-9]*)$/.test(value.raw)) reject('integer');
  const n = BigInt(value.raw);
  if (n < lo || n > hi) reject('integer');
  return Number(n);
}

function real(value) {
  if (typeof value === 'number') return value;
  if (!(value instanceof Decimal)) reject('number');
  const n = Number(value.raw);
  if (!Number.isFinite(n)) reject('number');
  return n;
}

function plain(value) {
  if (value instanceof Decimal) return real(value);
  if (Array.isArray(value)) return value.map(plain);
  if (value instanceof Map) return Object.fromEntries(Array.from(value, ([k, v]) => [k, plain(v)]));
  return value;
}

function emit(value) {
  if (value instanceof Map) {
    const pairs = [...value.keys()].sort().map(k => JSON.stringify(k) + ':' + emit(value.get(k)));
    return '{' + pairs.join(',') + '}';
  }
  if (Array.isArray(value)) return '[' + value.map(emit).join(',') + ']';
  return JSON.stringify(plain(value));
}

async function digest(bytes) {
  if (!globalThis.crypto?.subtle) reject('crypto');
  const hash = await globalThis.crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(hash), b => b.toString(16).padStart(2, '0')).join('');
}

async function projection(value) {
  const canonical = encoder.encode(emit(value));
  return { canonical, sha256: await digest(canonical) };
}

export async function canonicalizeSkeletonJson(raw, limits) {
  return projection(decode(raw, limits));
}

function object(value, required, optional = '') {
  if (!(value instanceof Map)) reject('object');
  if (required) {
    const keys = required.split(' '), allowed = keys.concat(optional ? optional.split(' ') : []);
    for (const k of value.keys()) if (!allowed.includes(k)) reject('unknown');
    for (const k of keys) if (!value.has(k)) reject('missing');
  }
  return value;
}

function array(value) {
  if (!Array.isArray(value)) reject('array');
  return value;
}

function vector(value, size) {
  if (!Array.isArray(value) || value.length !== size) reject('vector');
  return value.map(real);
}

function id(value) {
  if (typeof value !== 'string' || !/^[!-~]+$/.test(value)) reject('id');
  return value;
}

function ids(values) {
  const keys = new Set();
  for (const key of array(values)) {
    if (keys.has(id(key))) reject('duplicate');
    keys.add(key);
  }
  return [...keys];
}

function rows(s, key) {
  const list = array(s.get(key));
  const keys = ids(list.map(row => row instanceof Map && row.get('id')));
  const byId = new Map(list.map((row, i) => [keys[i], row]));
  const sorted = keys.sort().map(k => byId.get(k));
  s.set(key, sorted);
  return sorted;
}

function validateRig(s) {
  const parents = new Map();
  let roots = 0;
  for (const bone of rows(s, 'bones')) {
    object(bone, 'id parent rest local');
    vector(bone.get('rest'), 2);
    vector(bone.get('local'), 3);
    const parent = bone.get('parent');
    if (parent === null) roots++;
    else id(parent);
    parents.set(bone.get('id'), parent);
  }
  if (roots !== 1) reject('root');
  const resolved = new Set([null]);
  for (const start of parents.keys()) {
    const path = new Set();
    for (let p = start; !resolved.has(p); p = parents.get(p)) {
      if (!parents.has(p)) reject('bone');
      if (path.has(p)) reject('cycle');
      path.add(p);
    }
    for (const p of path) resolved.add(p);
  }
  for (const chain of rows(s, 'chains')) {
    const keys = 'z0 s zmin rootZ endZ';
    object(chain, 'id root mid end sigma foldPole', keys);
    const a = chain.get('root'), b = chain.get('mid'), c = chain.get('end');
    if (!parents.has(a) || parents.get(b) !== a || parents.get(c) !== b) reject('chain');
    if (!integer(chain.get('sigma'), -1, 1)) reject('sigma');
    if (vector(chain.get('foldPole'), 2).every(x => x === 0)) reject('pole');
    for (const k of keys.split(' ')) chain.set(k, chain.has(k) ? real(chain.get(k)) : 0);
    if (chain.get('zmin') < 0 || chain.get('rootZ') !== chain.get('endZ')) reject('depth');
  }
  for (const contact of rows(s, 'contacts')) {
    object(contact, 'id link local state', 'target');
    if (!parents.has(contact.get('link'))) reject('bone');
    if (!['anchored','free'].includes(contact.get('state'))) reject('state');
    vector(contact.get('local'), 2);
    if (contact.has('target')) vector(contact.get('target'), 2);
  }
  return parents;
}

async function readBlocks(doc, bindings, payload, external) {
  const entries = [];
  for (const binding of bindings) {
    entries.push(binding.get('weights'));
    if (binding.has('mask')) entries.push(binding.get('mask'));
  }
  if (payload) {
    if (integer(doc.get('payloadSize'), 0) !== payload.length) reject('size');
    if (doc.has('surface')) for (const entry of array(doc.get('surface'))) entries.push(entry);
  } else if (!(external instanceof Map) || external.size !== entries.length) reject('blocks');
  const blocks = new Map(), ranges = new Map();
  for (const entry of entries) {
    object(entry, payload ? 'id len sha256 off' : 'id len sha256');
    const key = id(entry.get('id'));
    if (blocks.has(key)) reject('duplicate');
    const len = integer(entry.get('len'), 1);
    let data;
    if (payload) {
      const off = integer(entry.get('off'), 0);
      if (off > payload.length - len || ranges.has(off)) reject('range');
      ranges.set(off, off + len);
      data = payload.subarray(off, off + len);
      entry.delete('off');
    } else data = external.get(key);
    blocks.set(key, data);
  }
  if (payload) {
    let end = 0;
    for (let i = 0; i < entries.length; i++) end = ranges.get(end);
    if (end !== payload.length) reject('range');
  }
  for (const entry of entries) {
    const data = blocks.get(entry.get('id'));
    if (!(data instanceof Uint8Array)) reject('blocks');
    if (data.length !== integer(entry.get('len'), 1)) reject('length');
    if (await digest(data) !== entry.get('sha256')) reject('digest');
  }
  return blocks;
}

function validateWeights(data, palette) {
  for (let i = 0; i < data.length; i += 8) {
    let sum = 0, prev = 256, last;
    for (let k = 0; k < 4; k++) {
      const index = data[i+k], w = data[i+k+4];
      if (!w && index) reject('padding');
      if (index >= palette.length) reject('index');
      if (w > prev || (w && w === prev && palette[index] <= last)) reject('weight_order');
      if (w) for (let j = 0; j < k; j++) if (data[i+j] === index) reject('weight_duplicate');
      prev = w;
      last = palette[index];
      sum += w;
    }
    if (sum !== 255) reject('weight_sum');
  }
}

async function project(doc, payload, external) {
  if (payload && (!(doc instanceof Map) || doc.get('magic') !== 'K2D2')) reject('magic');
  if (payload) object(doc, 'magic payloadSize skeleton', 'surface receipts');
  else object(doc, 'skeleton', 'receipts');
  const receipts = doc.has('receipts') ? object(doc.get('receipts')) : new Map();
  for (const [key, hash] of receipts) {
    id(key);
    if (typeof hash !== 'string' || !/^[0-9a-f]{64}$/.test(hash)) reject('receipt');
  }
  const s = object(doc.get('skeleton'), 'version canvas slices drawOrder bones chains contacts bindings', 'reg gravity');
  integer(s.get('version'), 1, 1);
  const canvas = object(s.get('canvas'), 'w h');
  for (const k of ['w','h']) integer(canvas.get(k), 1);
  if (!s.has('gravity')) s.set('gravity', [0,0]);
  if (!s.has('reg')) s.set('reg', [1,0,0,0,1,0]);
  vector(s.get('gravity'), 2);
  const [a,b,,c,d] = vector(s.get('reg'), 6), det = a*d - b*c;
  if (!Number.isFinite(det) || det === 0) reject('registration');
  const slices = ids(s.get('slices')).sort(), order = ids(s.get('drawOrder'));
  const available = new Set(slices);
  if (slices.length !== order.length || order.some(k => !available.has(k))) reject('draw_order');
  s.set('slices', slices);
  const bones = validateRig(s);
  const bindings = rows(s, 'bindings');
  const blocks = await readBlocks(doc, bindings, payload, external);
  for (const row of bindings) {
    object(row, 'id slice palette grid weights', 'mask');
    if (!available.delete(row.get('slice'))) reject('slice');
    const palette = ids(row.get('palette'));
    if (!palette.length || palette.length > 256) reject('palette');
    if (palette.some(k => !bones.has(k))) reject('bone');
    const grid = object(row.get('grid'), 'nx ny');
    const count = (integer(grid.get('nx'), 1, 65535) + 1) * (integer(grid.get('ny'), 1, 65535) + 1);
    if (count > 65536) reject('grid');
    const data = blocks.get(row.get('weights').get('id'));
    if (data.length !== 8 * count) reject('length');
    validateWeights(data, palette);
  }
  return { ...await projection(s), skeleton: plain(s), blocks, receipts: plain(receipts) };
}

export async function projectSkeletonIr(rawIrBytes, blocksMap, limits) {
  return project(decode(rawIrBytes, limits), null, blocksMap);
}

export async function projectSkeletonK2dHeader(rawHeaderBytes, payloadBytes, limits) {
  return project(decode(rawHeaderBytes, limits), view(payloadBytes));
}

export async function parseK2D2Bundle(raw, limits = SKELETON_JSON_LIMITS) {
  const bytes = view(raw);
  if (bytes.length < 8) reject('length');
  if (!isK2D2Magic(bytes)) reject('magic');
  const length = new DataView(bytes.buffer, bytes.byteOffset, 8).getUint32(4, true);
  if (!length || length > bytes.length - 8) reject('length');
  const payloadBase = 8 + length, payload = bytes.subarray(payloadBase);
  const result = await projectSkeletonK2dHeader(bytes.subarray(8, payloadBase), payload, limits);
  return { version: 2, magic: 'K2D2', model: null, bytes, payloadBase, payloadSize: payload.byteLength, ...result };
}
