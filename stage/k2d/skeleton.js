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
  if (typeof value === 'number' && Number.isFinite(value)) return value;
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

async function readBlocks(doc, bindings, payload, external, images = []) {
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
  const named = entries.length;
  entries.push(...images);
  for (const [i, entry] of entries.entries()) {
    if (i < named) object(entry, payload ? 'id len sha256 off' : 'id len sha256');
    const key = i < named ? id(entry.get('id')) : entry;
    if (blocks.has(key)) reject('duplicate');
    const len = integer(entry.get('len'), 1);
    let data;
    if (payload) {
      const off = integer(entry.get('off'), 0);
      if (off > payload.length - len || ranges.has(off)) reject('range');
      ranges.set(off, off + len);
      data = payload.subarray(off, off + len);
      if (i < named) entry.delete('off');
    } else data = external.get(key);
    blocks.set(key, data);
  }
  if (payload) {
    let end = 0;
    for (let i = 0; i < entries.length; i++) end = ranges.get(end);
    if (end !== payload.length) reject('range');
  }
  for (const [i, entry] of entries.entries()) {
    const data = blocks.get(i < named ? entry.get('id') : entry);
    if (i >= named) blocks.delete(entry);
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

async function project(doc, payload, external, images) {
  if (payload && (!(doc instanceof Map) || doc.get('magic') !== 'K2D2')) reject('magic');
  if (payload) object(doc, 'magic payloadSize skeleton', 'surface receipts');
  else object(doc, 'skeleton', 'receipts');
  const receipts = doc.has('receipts') ? object(doc.get('receipts')) : new Map();
  for (const [key, hash] of receipts) {
    id(key);
    if (typeof hash !== 'string' || !/^[0-9a-f]{64}$/.test(hash)) reject('receipt');
  }
  const s = object(doc.get('skeleton'), 'version canvas slices drawOrder bones chains contacts bindings', 'reg gravity axes');
  integer(s.get('version'), 1, 1);
  const canvas = object(s.get('canvas'), 'w h');
  for (const k of ['w','h']) integer(canvas.get(k), 1);
  if (!s.has('gravity')) s.set('gravity', [0,0]);
  if (!s.has('reg')) s.set('reg', [1,0,0,0,1,0]);
  vector(s.get('gravity'), 2);
  const [a,b,,c,d] = vector(s.get('reg'), 6), det = a*d - b*c;
  if (!Number.isFinite(det) || det === 0) reject('registration');
  if (s.has('axes')) normalizedAxes(s.get('axes'));
  const slices = ids(s.get('slices')).sort(), order = ids(s.get('drawOrder'));
  const available = new Set(slices);
  if (slices.length !== order.length || order.some(k => !available.has(k))) reject('draw_order');
  s.set('slices', slices);
  const bones = validateRig(s);
  const bindings = rows(s, 'bindings');
  const blocks = await readBlocks(doc, bindings, payload, external, images);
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
  const doc = decode(bytes.subarray(8, payloadBase), limits), images = [];
  if (!(doc instanceof Map) || doc.get('magic') !== 'K2D2') reject('magic');
  const stageFields = doc.has('stage') ? object(doc.get('stage')) : null;
  if (stageFields?.has('axes')) reject('stage');
  const stage = stageFields && plain(stageFields);
  if (stage && !doc.has('layers')) validateStage(stage);
  const surfaceVersion = doc.has('surfaceVersion') ? integer(doc.get('surfaceVersion'), 1, 1) : null;
  const layers = doc.has('layers') ? new Map() : null;
  if (surfaceVersion && !layers || layers && doc.has('surface')) reject('surface');
  if (layers) for (const row of array(doc.get('layers'))) {
    object(row, 'slice id name x y w h mime off len sha256', 'path opacity blend clip hidden ir surface bustTarget dressHem');
    const key = id(row.get('slice'));
    if (layers.has(key)) reject('slice');
    integer(row.get('id'), 0);
    for (const k of ['x','y']) integer(row.get(k), Number.MIN_SAFE_INTEGER);
    for (const k of ['w','h']) integer(row.get(k), 1);
    for (const k of ['name','path','mime','blend']) if (row.has(k) && typeof row.get(k) !== 'string') reject('string');
    for (const k of ['clip','hidden','bustTarget','dressHem']) if (row.has(k) && typeof row.get(k) !== 'boolean') reject('boolean');
    const opacity = row.has('opacity') ? real(row.get('opacity')) : 1;
    if (opacity < 0 || opacity > 1 || !row.get('mime')) reject('layer');
    images.push(row);
    if (row.has('ir')) object(row.get('ir'));
    if (row.has('surface') !== !!surfaceVersion) reject('surface');
    if (surfaceVersion) {
      const domain = object(row.get('ir')).get('domain');
      const maps = object(row.get('surface'), 'form', 'strand finish');
      if (typeof domain !== 'string' || !domain || maps.has('strand') !== (domain === 'hair')) reject('domain');
      if (maps.has('finish') && typeof maps.get('finish') !== 'string') reject('finish');
      for (const k of ['form','strand']) if (maps.has(k)) images.push(object(maps.get(k), 'off len sha256'));
    }
    layers.set(key, plain(row));
  }
  for (const k of ['stage','layers','surfaceVersion']) doc.delete(k);
  const result = await project(doc, payload, null, images), order = result.skeleton.drawOrder;
  if (layers) {
    if (layers.size !== order.length || order.some(k => !layers.has(k))) reject('slice');
    validatePlayableSkeleton(result.skeleton, stage);
  }
  return { version: 2, magic: 'K2D2', model: null, bytes, payloadBase, payloadSize: payload.length, ...result,
    layers: layers && order.map(k => layers.get(k)), surfaceVersion, stage };
}

export const SKELETON_MESH_LAYOUT = Object.freeze({ version: 1, order: 'row-major', diagonal: 'original' });

const add = (p, v, t = 1) => [p[0]+t*v[0], p[1]+t*v[1]];
const sub = (p, q) => add(p, q, -1);
const norm = v => Math.hypot(...v);
const dot = (p, q) => p.reduce((s, x, i) => s+x*q[i], 0);
const perp = ([x,y], sign = 1) => [-sign*y, sign*x];
const turn = (v, a) => add(v.map(x => x*Math.cos(a)), perp(v), Math.sin(a));
const delta = (u, v) => Math.atan2(dot(perp(u), v), dot(u, v));

function unit(v) {
  const values = vector(v, 2), length = norm(values);
  if (!length || !Number.isFinite(length)) reject('direction');
  return values.map(x => x/length);
}

function normalizedAxes(axes) {
  const a = axes instanceof Map ? Object.fromEntries(axes) : axes;
  if (!a || Array.isArray(a) || !Object.hasOwn(a, 'u') || !Object.hasOwn(a, 's') || Object.keys(a).length !== 2) reject('axes');
  const U = unit(a.u), S = unit(a.s);
  if (!(Math.abs(dot(perp(U), S)) > 1e-8)) reject('axes');
  return { U, S };
}

function validateStage(stage) {
  if (Object.hasOwn(stage, 'axes')) reject('stage');
  function visit(value) {
    if (!value || typeof value !== 'object') return;
    if (Object.hasOwn(value, 'len') && Object.hasOwn(value, 'sha256')) reject('stage');
    for (const [k,v] of Object.entries(value)) {
      if (['lowerRig','limbs','heldGrip','lower_sha256','bodyProfile','off'].includes(k)) reject('stage');
      visit(v);
    }
  }
  visit(stage);
}

export function solveChain(H, A, { a, b, s = 0, sigma = 1, zmin = 0, pole, handedness = 1, L = Math.max(a,b) }) {
  const chord = sub(A,H), d = norm(chord), r2 = s*s + zmin*zmin;
  const eps = 64 * Number.EPSILON * Math.max(a,b);
  const alpha = Math.sqrt(Math.max(0,a*a-r2)), beta = Math.sqrt(Math.max(0,b*b-r2));
  if (!(a > 0 && b > 0 && zmin >= 0 && Math.abs(sigma) === 1 && Math.abs(handedness) === 1 &&
        Math.sqrt(r2) <= Math.min(a,b)+eps && d+eps >= Math.abs(alpha-beta) && d <= alpha+beta+eps) ||
      (!d && (a !== b || !s))) reject('reach');
  const n = d ? perp(unit(chord), handedness) : unit(pole);
  const u = perp(n,-handedness), c = a === b ? d/2 : (d+(a-b)*(a+b)/d)/2;
  const z2 = a*a-c*c-s*s;
  if (z2 < zmin*zmin-eps*a) reject('depth');
  const z = sigma*Math.sqrt(Math.max(zmin*zmin,z2)), K = add(add(H,u,c),n,s);
  const p = norm(sub(K,H)), q = norm(sub(A,K));
  if (!(Math.min(p,q) > L*1e-8 && Math.abs(Math.hypot(p,z)-a) <= eps &&
        Math.abs(Math.hypot(q,z)-b) <= eps)) reject('projection');
  return { H, K, A, z, n };
}

function contactsFor(rig, list) {
  const groups = new Map(), contacts = [];
  ids(list.map(c => c.id));
  for (const c of [...list].sort((a,b) => a.id < b.id ? -1 : 1)) {
    const bone = rig.rest.get(c.link);
    if (!bone || !['anchored','free'].includes(c.state)) reject('contact');
    if (c.state === 'free') continue;
    const local = vector(c.local,2), key = JSON.stringify([c.link,...local]);
    const point = add(bone.p, rig.direction(turn(local,bone.angle)),rig.L);
    const target = c.target === undefined ? point : rig.register(vector(c.target,2));
    const group = groups.get(key) ?? [];
    if (!target.every(Number.isFinite) || group.some(t => norm(sub(target,t)) > 1e-5)) reject('contact');
    if (!group.length) contacts.push({ id:c.id, link:c.link, point, target });
    group.push(target);
    groups.set(key,group);
  }
  return contacts;
}

export function validatePlayableSkeleton(skeleton, stage = null) {
  if (stage) validateStage(stage);
  const { canvas:{ w,h }, reg = [1,0,0,0,1,0], bones, chains, contacts } = skeleton;
  const [a,b,x,c,d,y] = reg, det = a*d-b*c, L = Math.max(w,h), handedness = Math.sign(det);
  if (!Number.isFinite(det) || !handedness) reject('registration');
  const direction = ([u,v]) => [a*u+b*v,c*u+d*v];
  const register = ([u,v]) => add([x,y],direction([u*w,v*h]));
  const rest = new Map(), children = new Map(), order = [];
  for (const bone of bones) {
    if (!children.has(bone.parent)) children.set(bone.parent,[]);
    children.get(bone.parent).push(bone);
  }
  const queue = [...(children.get(null) ?? [])];
  if (queue.length !== 1) reject('root');
  for (const bone of queue) {
    const parent = rest.get(bone.parent), [dx,dy,angle] = bone.local;
    const pos = add(parent?.pos ?? [0,0],turn([dx,dy],parent?.angle ?? 0),L);
    if (rest.has(bone.id) || !(norm(sub(pos,[bone.rest[0]*w,bone.rest[1]*h])) <= 1e-4*L)) reject('rest');
    const entry = { ...bone, pos, angle:(parent?.angle ?? 0)+angle, p:add([x,y],direction(pos)), i:order.length+2 };
    if (![...entry.p,entry.angle].every(Number.isFinite)) reject('rest');
    rest.set(bone.id,entry);
    order.push(entry);
    for (const child of children.get(bone.id) ?? []) queue.push(child);
  }
  if (order.length !== bones.length) reject('bone');
  const point = k => rest.get(k)?.p ?? reject('axes');
  const axes = Object.hasOwn(skeleton, 'axes') && skeleton.axes !== undefined ? normalizedAxes(skeleton.axes) : null;
  const U = axes?.U ?? unit(sub(point('neck'),point('pelvis')));
  const S = axes?.S ?? perp(U,handedness);
  const ends = new Set();
  for (const chain of chains) {
    const { root,mid,end,sigma,foldPole,z0=0,zmin=0,s=0,rootZ=0,endZ=0 } = chain;
    if (rootZ !== endZ || sigma*z0 < 0 || Math.abs(z0) < zmin) reject('depth');
    const start = rest.get(root), joint = rest.get(mid), tip = rest.get(end);
    if (joint?.parent !== root || tip?.parent !== mid || ends.has(mid) || ends.has(end)) reject('chain');
    ends.add(mid); ends.add(end);
    const H = start.p, K = joint.p, A = tip.p, z = z0*L;
    const a = Math.hypot(norm(sub(K,H)),z), b = Math.hypot(norm(sub(A,K)),z);
    const pole = unit(direction(turn(foldPole,rest.get(start.parent)?.angle ?? 0)));
    const spec = { a,b,sigma,zmin:zmin*L,handedness,L,pole };
    const check = solveChain(H,A,{ ...spec,s:s*L });
    if (norm(sub(check.K,K)) > L*1e-8 || Math.abs(check.z-z) > L*1e-7) reject('chain_rest');
    const radius = Math.hypot(s*L,z), length = norm(sub(A,H));
    const phi = Math.atan2(length*radius,dot(sub(K,H),sub(A,K))-z*z);
    joint.chain = { ...spec, z, phi, axis:perp(check.n,-handedness), swivel:Math.atan2(s*L,Math.abs(z)), tip };
    tip.tip = true;
  }
  const rig = { L, handedness, U, S, order, rest, register, direction, gravity:skeleton.gravity ?? [0,0] };
  rig.contacts = contactsFor(rig,contacts);
  const links = new Set(contacts.map(c => c.link));
  for (const bone of order) {
    if (rest.get(bone.parent)?.tip && links.has(bone.parent) && links.has(bone.id)) bone.tipPivot = true;
  }
  if (rig.contacts.some(c => norm(sub(c.target,c.point)) !== 0)) reject('static_anchor');
  return rig;
}

function poseBones(rig, q, previous, contacts = [], aimChildren = false) {
  const { U,S,order,rest,handedness } = rig, bones = new Map();
  const pins = new Map(contacts.map(c => [c.link,c]));
  for (const bone of order) {
    const { id,parent,i,chain } = bone;
    const base = bones.get(parent), origin = rest.get(parent), pin = pins.get(id);
    let angle = (base?.angle ?? 0)+handedness*q[i], p, branch;
    if (!base) p = add(add(bone.p,S,q[0]),U,q[1]);
    else if (chain) {
      const { a,b,axis,phi,tip } = chain;
      const bend = phi+q[i], swivel = chain.swivel+q[tip.i];
      if (bend < 0 || bend > Math.PI || Math.abs(swivel) > Math.PI/2) reject('bend');
      const half = bend === Math.PI ? 0 : Math.cos(bend/2);
      const d = Math.hypot(a-b,2*Math.sqrt(a*b)*half);
      const radius = d ? a*b*Math.sin(bend)/d : a;
      const A = add(base.p,turn(axis,base.angle),d);
      const old = previous?.get(id);
      const pole = old ? turn(old.branch.n,base.angle-previous.get(parent).angle) : turn(chain.pole,base.angle);
      branch = solveChain(base.p,A,{ ...chain,s:radius*Math.sin(swivel),pole });
      if (old && dot(branch.n,pole) < 0) reject('branch');
      if (q[i] === 0 && q[tip.i] === 0) {
        branch.z = chain.z;
        branch.K = add(base.p,turn(sub(bone.p,origin.p),base.angle));
        branch.A = add(base.p,turn(sub(tip.p,origin.p),base.angle));
      }
      p = branch.K;
    } else if (bone.tip) p = base.branch.A;
    else if (bone.tipPivot) {
      if (aimChildren && pin && pins.has(parent)) {
        const axis = sub(pin.point,origin.p);
        angle = norm(axis) ? delta(axis,sub(pin.target,base.p)) : 0;
        q[i] = handedness*(angle-base.angle);
      }
      p = add(base.p,turn(sub(bone.p,origin.p),angle));
    } else p = add(base.p,turn(sub(bone.p,origin.p),base.angle));
    let stretch = 0, axis;
    if (chain || bone.tip) {
      const e = sub(bone.p,origin.p), f = sub(p,base.p);
      axis = unit(e);
      stretch = norm(f)/norm(e)-1;
      angle = delta(e,f);
    }
    const frame = { p, angle, branch, axis, stretch, rest:bone.p };
    if (pin && norm(sub(mapped(frame,pin.point),pin.target)) <= 1e-10) {
      frame.p = sub(pin.target,mapped({ ...frame,p:[0,0] },pin.point));
      if (chain) branch.K = frame.p;
      if (bone.tip) base.branch.A = frame.p;
    }
    bones.set(id,frame);
  }
  return bones;
}

function mapped(bone, point) {
  let v = sub(point,bone.rest);
  if (bone.stretch) v = add(v,bone.axis,dot(v,bone.axis)*bone.stretch);
  return add(bone.p,turn(v,bone.angle));
}

export function skinMeshVertices(rest, weights, palette, bones, out = new Float32Array(rest.length), cache) {
  if (!(weights instanceof Uint8Array) || rest.length%2 || weights.length !== 4*rest.length ||
      out.length !== rest.length) reject('length');
  if (!cache) {
    ids(palette);
    validateWeights(weights,palette);
    cache = new Float64Array(8*palette.length);
  }
  for (let k=0; k<palette.length; k++) {
    const { p,rest:r,angle,stretch,axis } = bones.get(palette[k]) ?? reject('bone');
    const c = Math.cos(angle), s = Math.sin(angle), a = axis?.[0] ?? 0, b = axis?.[1] ?? 0;
    const t = stretch ?? 0, u = (c*a-s*b)*t, v = (s*a+c*b)*t, j = k*8;
    cache[j] = p[0]; cache[j+1] = p[1]; cache[j+2] = r[0]; cache[j+3] = r[1];
    cache[j+4] = c+u*a; cache[j+5] = u*b-s; cache[j+6] = s+v*a; cache[j+7] = c+v*b;
  }
  for (let i=0; i<rest.length; i+=2) {
    let x = 0, y = 0;
    for (let j=i*4; j<i*4+4 && weights[j+4]; j++) {
      const k = weights[j]*8, u = rest[i]-cache[k+2], v = rest[i+1]-cache[k+3], w = weights[j+4];
      x += w*(cache[k]+cache[k+4]*u+cache[k+5]*v);
      y += w*(cache[k+1]+cache[k+6]*u+cache[k+7]*v);
    }
    out[i] = x/255;
    out[i+1] = y/255;
  }
  return out;
}

export function checkSignedAreaFloat32(rest, pos, triangles, handedness = 1) {
  if (!(pos instanceof Float32Array) || rest.length !== pos.length || triangles.length%3 || Math.abs(handedness) !== 1) return false;
  for (let i=0; i<triangles.length; i+=3) {
    const a = triangles[i]*2, b = triangles[i+1]*2, c = triangles[i+2]*2;
    const restArea = (rest[b]-rest[a])*(rest[c+1]-rest[a+1])-(rest[c]-rest[a])*(rest[b+1]-rest[a+1]);
    const signed = restArea*handedness*((pos[b]-pos[a])*(pos[c+1]-pos[a+1])-(pos[c]-pos[a])*(pos[b+1]-pos[a+1]));
    if (!(signed > 0 && Number.isFinite(signed))) return false;
  }
  return true;
}

const h = 1/120;
const osc = () => ({ x:0, v:0 });
function stepOsc(s, target, w, z = 1, acc = 0) {
  const k = w*w, d = 1 + 2*z*w*h + k*h*h;
  const v = (s.v + (acc + k*(target-s.x))*h)/d;
  return { x:s.x + v*h, v };
}
const clamp = (v, lo, hi) => Math.max(lo,Math.min(hi,v));
const finite = v => v.every(Number.isFinite);
const attempt = fn => {
  try { return fn(); } catch (e) {
    if (!(e instanceof SyntaxError && e.code)) throw e;
    return null;
  }
};

function projectRows(q, rows, errors, lo, hi) {
  const basis = [], next = q.slice();
  function enforce(row, error) {
    for (const r of basis) {
      const f = dot(row,r);
      for (let j=0; j<row.length; j++) row[j] -= f*r[j];
    }
    const length = Math.sqrt(dot(row,row));
    if (length < 1e-11) return;
    const n = row.map(x => x/length);
    basis.push(n);
    for (let j=0; j<q.length; j++) next[j] -= n[j]*error/length;
  }
  rows.forEach((row,i) => enforce(row,errors[i]+dot(row,next.map((x,j) => x-q[j]))));
  for (let i=0; i<q.length; i++) {
    const e = next[i]-clamp(next[i],lo[i],hi[i]);
    if (e) enforce(q.map((_,j) => +(j === i)),e);
  }
  return next.map((x,i) => clamp(x,lo[i],hi[i]));
}

function boundedStep(prev, target, limits, evaluate, dt = h) {
  const lo = [], hi = [];
  let q = prev.q.map((x,i) => {
    const { min,max,vmax,amax } = limits[i];
    lo[i] = Math.max(min,x+dt*Math.max(-vmax,prev.v[i]-amax*dt));
    hi[i] = Math.min(max,x+dt*Math.min(vmax,prev.v[i]+amax*dt));
    if (lo[i] > hi[i]+1e-12) reject('bounds');
    return clamp(target[i],lo[i],hi[i]);
  });
  if (!finite(q)) reject('target');
  let frame = evaluate(q);
  for (let round=0; round<3 && frame.residual > 1e-10; round++) {
    const rows = frame.errors.map(() => []);
    for (let i=0; i<q.length; i++) {
      const step = 1e-6*Math.max(1,Math.abs(q[i]));
      const probe = sign => {
        const copy = q.slice();
        copy[i] += sign*step;
        return attempt(() => evaluate(copy))?.errors;
      };
      const a = probe(-1), b = probe(1);
      rows.forEach((r,j) => r.push(((b ?? frame.errors)[j]-(a ?? frame.errors)[j])/(a && b ? 2*step : step)));
    }
    const next = projectRows(q,rows,frame.errors,lo,hi);
    const full = attempt(() => evaluate(next));
    if (full && full.residual < frame.residual) {
      q = next;
      frame = full;
    } else {
      q = q.map((x,i) => (x+next[i])/2);
      frame = evaluate(q);
    }
  }
  if (!(frame.residual <= 1e-10) || !finite(q) || frame.anchorError !== 0) reject('constraint');
  const v = q.map((x,i) => (x-prev.q[i])/dt);
  for (const [i,{min,max,vmax,amax}] of limits.entries()) {
    if (q[i] < min || q[i] > max || Math.abs(v[i]) > vmax+1e-9 ||
        Math.abs(v[i]-prev.v[i]) > amax*dt+1e-9) reject('bounds');
  }
  return { ...prev, ...frame, q, v };
}

export function createSkeletonSolver(skeleton, options = {}) {
  const rig = validatePlayableSkeleton(skeleton,options.stage);
  const { order,L,U,S } = rig;
  const chainCount = new Map();
  for (const {chain,parent} of order) if (chain) chainCount.set(parent,(chainCount.get(parent) ?? 0)+1);
  const det = dot(perp(S),U);
  const { speed=4*L, acceleration=30*L, spin=12, angularAcceleration=180 } = options.motion ?? {};
  const zero = Array(order.length+2).fill(0);
  const limits = zero.map((_,i) => {
    const bone = order[i-2], chain = bone?.chain;
    const { min=-Infinity, max=Infinity, vmax=i<2 ? Math.min(L,speed) : 4,
      amax=i<2 ? Math.min(6*L,acceleration*(rig.contacts.length ? 1.9 : .95)) : 30 } = options.limits?.[i] ?? {};
    if (!(min <= max && vmax >= 0 && amax >= 0 && finite([vmax,amax]))) reject('limits');
    if (bone?.tip) {
      const { swivel } = rig.rest.get(bone.parent).chain;
      return { min:Math.max(min,-Math.PI/2-swivel), max:Math.min(max,Math.PI/2-swivel), vmax,amax };
    }
    return { min:chain ? Math.max(min,-chain.phi) : min, max:chain ? Math.min(max,Math.PI-chain.phi) : max, vmax,amax };
  });
  const lever = (p,c) => dot(perp(sub(rig.rest.get(p).p,rig.rest.get(c).p),rig.handedness),S);
  const G = (9.81/1.7)*L, shift = L/100, wCtrl = speed > 0 ? acceleration/speed : 0;
  const arms = new Map();
  for (const {chain,parent,i} of order) {
    if (!chain || chainCount.get(parent) !== 1) continue;
    const root = rig.rest.get(parent);
    const role = options.roles?.[parent] ?? parent.replace(/_[LR]$/, '');
    if (root.chain || root.tip || role !== 'shoulder') continue;
    const len = chain.a+chain.b, leff = 2*len/3;
    const axis = lever(chain.tip.id,parent)/Math.max(norm(sub(chain.tip.p,root.p)),1e-6*L);
    if (options.motion) limits[root.i].armAccel = limits[i].armAccel = acceleration/len;
    arms.set(parent,{ len, leff, axis, omega:Math.sqrt(G/Math.max(leff,1e-6*L)) });
  }
  const spine = ['chest','spine','pelvis'].every(k => rig.rest.has(k)) && lever('chest','spine');
  const waist = spine && lever('spine','pelvis');
  const ys = order.map(b => dot(b.p,U));
  const H = Math.max(Math.max(...ys)-Math.min(...ys),2*Math.abs(waist || 0),1e-5*L);
  const kp = options.kp ?? -shift/H, kc = options.kc ?? -kp;
  const segOmega = (a,b,fallback) => {
    const len = (rig.rest.has(a) && rig.rest.has(b) && norm(sub(rig.rest.get(b).p,rig.rest.get(a).p))) || fallback;
    return Math.sqrt(G/Math.max(2*len/3,1e-6*L));
  };
  const wSpine = segOmega('spine','chest',H/4), wChest = segOmega('pelvis','chest',H/2);
  const wNeck = segOmega('chest','neck',H/8);
  const atRest = () => ({
    weight:osc(), dy:osc(), lift:osc(), lean:osc(), chestX:osc(), chest:osc(), shoulder:osc(), neck:osc(),
    arms:Object.fromEntries(Array.from(arms.keys(),id => [id,osc()])),
  });
  const track = (s,x) => options.motion ? stepOsc(s,x,wCtrl) : { x, v:0 };
  const stats = { candidates:0, suffixLen:0, verifySteps:0, rejected:0, fallbacks:0, maxStall:0 };
  let current, suffix, remainder, stall, off = false;

  function evaluate(q, contacts, previous) {
    const bones = poseBones(rig,q,previous,contacts);
    const errors = contacts.flatMap(c => sub(mapped(bones.get(c.link),c.point),c.target));
    const anchorError = errors.reduce((m,x) => Math.max(m,Math.abs(x)),0);
    if (options.constraints) errors.push(...options.constraints(q));
    return { bones, errors, anchorError, residual:errors.reduce((m,x) => Math.max(m,Math.abs(x)),0) };
  }

  const bounded = (i,x) => clamp(x,limits[i].min,limits[i].max);
  function boundSwivel(target, {tip,zmin,swivel}, radius) {
    const max = Math.acos(zmin/Math.max(zmin,radius));
    target[tip.i] = bounded(tip.i,clamp(target[tip.i],-max-swivel,max-swivel));
  }

  function boundTarget(target) {
    target.forEach((x,i) => target[i] = bounded(i,x));
    for (const {chain,i} of order) {
      if (!chain?.zmin) continue;
      const { a,b,phi,swivel,zmin,tip } = chain;
      const bend = phi+target[i], d = Math.hypot(a-b,2*Math.sqrt(a*b)*Math.cos(bend/2));
      const radius = d ? a*b*Math.sin(bend)/d : a;
      boundSwivel(target,chain,radius);
      const r = Math.min(a,b,zmin/Math.cos(swivel+target[tip.i]));
      const u = Math.asin(r/a), v = Math.asin(r/b);
      target[i] = bounded(i,clamp(target[i],u+v-phi,Math.PI-Math.abs(u-v)-phi));
    }
  }

  function aim(target, contacts, substep = false) {
    const move = add([S[0]*target[0],S[1]*target[0]],U,target[1]);
    const travel2 = dot(move,move), goals = [];
    let scale = 1, margin = Infinity;
    const pins = new Map(contacts.map(c => [c.link,c]));
    const predicted = poseBones(rig,target);
    for (const {chain,parent,i} of order) {
      if (!chain) continue;
      const { a,b,tip } = chain, pin = pins.get(tip.id);
      if (!pin || norm(sub(pin.point,tip.p))) continue;
      const root = rig.rest.get(parent);
      const free = root.parent !== null && !root.chain && !root.tip && chainCount.get(parent) === 1 && !pins.has(parent);
      if (substep && (!free || norm(sub(pin.target,predicted.get(tip.id).p)) <= 1e-10)) continue;
      const chord = sub(pin.target,predicted.get(parent).p);
      const d = norm(chord);
      if (free && chain.zmin && d) {
        const c = (d+(a-b)*(a+b)/d)/2, r2 = a*a-c*c;
        if (r2 >= chain.zmin**2) boundSwivel(target,chain,Math.sqrt(r2));
      }
      const r = chain.zmin ? chain.zmin/Math.cos(chain.swivel+target[tip.i]) : 0;
      const alpha = Math.sqrt(a*a-r*r), beta = Math.sqrt(b*b-r*r);
      const lo = Math.abs(alpha-beta), hi = alpha+beta;
      const limit = clamp(d,lo,hi);
      if (free) margin = Math.min(margin,hi-limit,limit-lo);
      if (free && !substep && travel2 && d !== limit) {
        const base = add(chord,move), p = dot(base,move), c = dot(base,base)-limit*limit;
        const sign = d > hi ? 1 : -1;
        if (sign*c < 0) scale = Math.min(scale,(p+sign*Math.sqrt(p*p-travel2*c))/travel2);
      }
      goals.push({root,chain,i,free,chord,lo,hi});
    }
    target[0] = bounded(0,scale*target[0]);
    target[1] = bounded(1,scale*target[1]);
    for (const {root,chain,i,free,chord,lo,hi} of goals) {
      const { a,b,phi } = chain, axis = add(chord,move,1-scale);
      const d = clamp(norm(axis),lo,hi);
      if (free && norm(axis)) {
        const inherited = predicted.get(root.parent).angle;
        target[root.i] = bounded(root.i,rig.handedness*delta(turn(chain.axis,inherited),axis));
      }
      target[i] = bounded(i,2*Math.atan2(Math.sqrt((a+b)**2-d*d),Math.sqrt(d*d-(a-b)**2))-phi);
    }
    return margin/Math.sqrt(travel2 || 1);
  }

  function projectGoal(prev, goal, contacts) {
    if (!contacts.length) return;
    boundTarget(goal);
    aim(goal,contacts,true);
    const bones = poseBones(rig,goal,prev.bones,contacts,true);
    const shift = contacts.reduce((v,c) =>
      add(v,sub(c.target,mapped(bones.get(c.link),c.point)),1/contacts.length),[0,0]);
    goal[0] += dot(perp(shift),U)/det;
    goal[1] += dot(perp(S),shift)/det;
  }

  function withinMotion(prev, bones, dt) {
    for (const [id,b] of bones) {
      const old = prev.bones.get(id), da = b.angle-old.angle;
      const dz = (b.branch?.z ?? 0)-(old.branch?.z ?? 0);
      b.velocity = [...sub(b.p,old.p),dz].map(x => x/dt);
      b.spin = Math.atan2(Math.sin(da),Math.cos(da))/dt;
      if (norm(b.velocity) > speed || Math.abs(b.spin) > spin ||
          (old.velocity && (norm(b.velocity.map((v,i) => v-old.velocity[i])) > acceleration*dt ||
           Math.abs(b.spin-old.spin) > angularAcceleration*dt))) return false;
    }
    return true;
  }

  function advance(prev, goal, dt = h) {
    projectGoal(prev,goal,prev.contacts);
    const next = boundedStep(prev,goal,limits,q => evaluate(q,prev.contacts,prev.bones),dt);
    next.previous = prev.bones;
    if (!withinMotion(prev,next.bones,dt)) reject('motion');
    return next;
  }

  function brake(start) {
    let n = start.v.reduce((m,v,i) => v ? Math.max(m,Math.ceil(Math.abs(v)/(limits[i].amax*h))) : m,1);
    if (options.motion && acceleration > 0) for (const b of start.bones.values())
      if (b.velocity) n = Math.max(n,Math.ceil(norm(b.velocity)*1.02/(acceleration*h)));
    if (n > 32) reject('brake');
    for (const steps of new Set([n,Math.min(32,2*n),Math.min(32,4*n)])) {
      const path = attempt(() => {
        const result = [];
        let p = start;
        for (let k=steps; k>0; k--) {
          stats.verifySteps++;
          p = advance(p,p.q.map((x,i) => x+p.v[i]*h*(k-1)/k));
          result.push(p);
        }
        if (p.v.some(v => v !== 0)) reject('brake');
        return result;
      });
      if (path) return path;
    }
    reject('brake');
  }

  function reset() {
    const q = off ? zero.slice() : options.initialQ?.slice() ?? zero.slice();
    const v = off ? zero.slice() : options.initialV?.slice() ?? zero.slice();
    if (q.length !== zero.length || v.length !== zero.length || !finite(q) || !finite(v) ||
        limits.some(({min,max,vmax,amax},i) => q[i]<min || q[i]>max || Math.abs(v[i])>vmax || !amax && v[i])) reject('initial');
    const frame = evaluate(q,rig.contacts);
    if (!(frame.residual <= 1e-10) || frame.anchorError !== 0) reject('initial');
    if (v.every(x => x === 0)) for (const bone of frame.bones.values()) {
      bone.velocity = [0,0,0];
      bone.spin = 0;
    }
    current = { ...frame,q,v,contacts:rig.contacts,dynamics:atRest(),cursor:0,rng:0,time:0 };
    suffix = brake(current);
    remainder = stall = 0;
    stats.suffixLen = suffix.length;
    return current;
  }

  function drive(input) {
    const gain = input.user?.body ?? 1, time = current.time+h;
    const breath = input.breath === false ? 0 : input.breath ?? Math.sin(time*Math.PI/2);
    const prev = current.dynamics;
    const drag = add(input.drag ?? [0,0],input.gravity ?? rig.gravity,shift);
    const dx = dot(perp(drag),U)/det;
    const weight = track(prev.weight,input.w ?? 0);
    const dy = track(prev.dy,dot(perp(S),drag)/det);
    const lift = track(prev.lift,breath*shift/5);
    const lean = track(prev.lean,input.lean ?? 0);
    const q = [dx+weight.x*shift,dy.x+lift.x];
    const chestX = stepOsc(prev.chestX,current.q[0],wSpine,1,2*wSpine*current.v[0]);
    const chest = stepOsc(prev.chest,kc*weight.x,wChest);
    const shoulder = stepOsc(prev.shoulder,chest.x,wNeck);
    const neck = stepOsc(prev.neck,shoulder.x,wNeck);
    const rotations = new Map([['pelvis',kp*weight.x],['chest',chest.x],['shoulder',shoulder.x],['neck',neck.x]]);
    if (Math.abs(spine) > 1e-5*L)
      rotations.set('spine',lean.x+(chestX.x-current.q[0]-kp*weight.x*waist)/spine);
    const ax = (chestX.v-prev.chestX.v)/h;
    const dynamics = { weight,dy,lift,lean,chestX,chest,shoulder,neck,arms:{} };
    for (const [id,{omega,axis,leff}] of arms)
      dynamics.arms[id] = stepOsc(prev.arms[id],0,omega,0.5,-ax*axis/leff);
    const world = new Map(), roles = options.roles ?? {}, localRad = input.localRad ?? {};
    for (const {id,parent} of order) {
      const angle = world.get(parent) ?? 0;
      const role = Object.hasOwn(roles,id) ? roles[id] : id.replace(/_[LR]$/, '');
      const swing = dynamics.arms[id]?.x ?? 0;
      const local = Object.hasOwn(localRad,id) ? localRad[id] : (rotations.has(role) ? rotations.get(role)-angle+swing : 0);
      q.push(local);
      world.set(id,angle+local);
    }
    return { time, dynamics, target:(input.q ?? q).map(x => gain*x) };
  }

  function propose(input, fraction) {
    const { time,dynamics,target } = drive(input);
    const { arms, ...body } = dynamics;
    if (target.length !== zero.length || !finite(target) ||
        ![...Object.values(body),...Object.values(arms)].every(s => Number.isFinite(s.x) && Number.isFinite(s.v))) reject('target');
    const contacts = input.contacts && (input.contacts.length !== 0 || current.contacts.length)
      ? contactsFor(rig,input.contacts) : current.contacts;
    const held = input.contacts && new Set(current.contacts.map(c => c.id));
    if (input.contacts) for (const c of contacts) {
      if (held.has(c.id)) continue;
      const point = mapped(current.bones.get(c.link),c.point);
      const sample = current.previous ?? (current.v.some(Boolean)
        ? poseBones(rig,current.q.map((x,i) => x+current.v[i]*h)) : current.bones);
      if (norm(sub(point,c.target)) > 0.05 || norm(sub(point,mapped(sample.get(c.link),c.point))) > 0.5*h) reject('capture');
    }
    boundTarget(target);
    const margin = contacts.length ? aim(target,contacts) : Infinity;
    let goal = current.q.map((x,i) => {
      const { amax:hard,vmax,armAccel=Infinity } = limits[i], cap = Math.min(hard,armAccel);
      const amax = Number.isFinite(margin) && i <= order[0].i ? cap/2 : cap, stride = amax*h*h;
      const distance = (target[i]-x)*fraction;
      if (!stride) return x;
      const steps = Math.max(1,Math.ceil((Math.sqrt(1+8*Math.abs(distance)/stride)-1)/2));
      const approach = i < 2 && Number.isFinite(margin) ? Math.sqrt(cap*Math.abs(distance))*(Math.abs(distance)/L+margin)**0.25 : vmax;
      const speed = Math.min(approach,vmax,32*amax*h,(Math.abs(distance)/steps+(steps-1)*stride/2)/h);
      return x+h*clamp(Math.sign(distance)*speed,current.v[i]-amax*h,current.v[i]+amax*h);
    });
    if (options.motion && !input.q) {
      const feasible = q => attempt(() => {
        projectGoal(current,q,contacts);
        return withinMotion(current,poseBones(rig,q,current.bones,contacts),h);
      });
      if (!feasible(goal.slice())) {
        const safe = contacts === current.contacts && suffix[0] ? suffix[0].q : current.q;
        const candidate = t => safe.map((x,i) => x+(goal[i]-x)*t);
        let lo = 0, hi = 1;
        for (let j=0;j<12;j++) {
          const mid = (lo+hi)/2;
          if (feasible(candidate(mid))) lo = mid;
          else hi = mid;
        }
        goal = candidate(lo);
      }
    }
    const next = advance({ ...current, contacts, dynamics, time, cursor:input.cursor ?? current.cursor, rng:input.rng ?? current.rng },goal);
    if (input.contacts) for (const c of contacts) {
      const from = mapped(current.bones.get(c.link),c.point), to = mapped(next.bones.get(c.link),c.point);
      if (norm(sub(to,c.target)) !== 0 || (held.has(c.id) && norm(sub(to,from)) !== 0)) reject('capture');
    }
    return { next, path:brake(next) };
  }

  function tick(input) {
    if (off) {
      current = suffix.shift() ?? current;
      current = { ...current,dynamics:atRest() };
      return;
    }
    for (const fraction of [1,0.5]) {
      stats.candidates++;
      const trial = attempt(() => propose(input,fraction));
      if (trial) {
        current = trial.next;
        suffix = trial.path;
        stall = 0;
        return;
      }
      stats.rejected++;
    }
    stats.rejectedCursor = input.cursor ?? current.cursor;
    stats.fallbacks++;
    stats.maxStall = Math.max(stats.maxStall,++stall);
    current = suffix.shift() ?? current;
  }

  function step(dt,input = {}) {
    if (!(dt >= 0 && dt <= 1)) reject('time');
    if (input.user?.body !== undefined) off = input.user.body === 0;
    remainder += dt;
    while (remainder >= h-1e-14) {
      tick(input);
      remainder -= h;
    }
    stats.suffixLen = suffix.length;
    if (remainder <= 1e-12 || !suffix.length) return current;
    const goal = current.q.map((x,i) => x+(suffix[0].q[i]-x)*remainder/h);
    return attempt(() => advance(current,goal,remainder)) ?? current;
  }

  reset();
  return { rig, step, reset, stats, get state() { return current; } };
}
