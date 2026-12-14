import { createHash } from 'node:crypto';
import { checkMotionTail } from './motion_audit.mjs';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  armBridgeGap,
  enclosedHole,
  normalDelta,
  motionContacts,
  motionMounts,
  rigidPanel,
  lostLayers,
  hasPaint,
  contactGap,
  failures,
  jawSteps,
  lightIsolated,
  paintIsolated,
  requiredLayers,
  shoulderSpur,
  squareNotch,
  napeCut,
} from './motion_metrics.mjs';
import { topwearMotion, resolveMotionPath } from '../stage/k2d/engine.js';

function healthy() {
  return {
    yaw: 40,
    roll: 20,
    brow: 1,
    blink: 1,
    swing: 4,
    pointer: 8,
    face: 4,
    hair: 5,
    faceH: 300,
    jaw: [],
    rigid: true,
    anchors: 4,
    slip: 0,
    sweeps: 387,
    shoulderSamples: 64,
    lampDelta: 80,
    samples: 122,
    drawError: 0,
    bands: ['jaw', 'sleeve-1', 'sleeve1'].map(name => ({ name, samples: 122, contacts: 80, longest: 0, rest: 0 })),
  };
}

test('motion cannot pass on a frozen axis, invisible owner, stale mesh or absent observations', () => {
  assert.deepEqual(failures(healthy()), []);
  for (const key of [
    'yaw',
    'roll',
    'brow',
    'blink',
    'swing',
    'pointer',
    'face',
    'hair',
    'samples',
    'anchors',
    'sweeps',
    'shoulderSamples',
    'lampDelta',
  ]) {
    for (const value of [0, NaN]) assert.ok(failures({ ...healthy(), [key]: value }).length, key);
  }
  assert.ok(failures({ ...healthy(), bands: [] }).length);
  const empty = healthy();
  empty.bands[0].samples = 0;
  assert.ok(failures(empty).length);
  assert.ok(failures({ ...healthy(), drawError: 1 }).length);
  const layers = [
    '輪郭ベース',
    '首',
    '眉R',
    '眉L',
    '前髪',
    '白目R',
    '白目L',
    '上まつ毛R',
    '上まつ毛L',
    '後ろ髪',
    '上衣',
    'sleeve_outer_viewer_left',
    'sleeve_outer_viewer_right',
  ].map(name => ({ name, path: name, w: 40, h: 40 }));
  assert.deepEqual(requiredLayers(layers), []);
  assert.equal(
    hasPaint({ x: 0, y: 0, w: 20, h: 20 }, () => 0),
    false,
  );
  for (const l of layers) assert.ok(requiredLayers(layers.filter(k => k !== l)).length, l.name);
});

test('opposing owners reveal a transparent slit on two backgrounds, a third surface closes it', () => {
  const w = 90,
    h = 30;
  function measure(cover, oneOwner) {
    const black = new Uint8Array(w * h * 4),
      white = black.slice();
    for (let i = 0; i < w * h; i++) {
      const x = i % w,
        channel = x < 40 ? 0 : x >= 45 ? (oneOwner ? 0 : 1) : cover ? 2 : -1;
      if (channel < 0) white.fill(255, i * 4, i * 4 + 4);
      else black[i * 4 + channel] = white[i * 4 + channel] = 255;
    }
    return contactGap(black, white, w, h, 15);
  }
  assert.equal(measure(false, false).longest, h);
  assert.equal(measure(false, true).longest, 0);
  assert.equal(measure(true, false).longest, 0);
  const m = healthy();
  Object.assign(m.bands[1], measure(false, false));
  assert.deepEqual(failures(m), ['owner gap:sleeve-1']);
});

test('local alpha rejects a cut corner and a serrated jaw, preserving loop openings and soft chins', () => {
  for (const scale of [1, 2, 3]) {
    const s = 100 * scale,
      l = { x: 0, y: 0, w: s, h: s };
    const square = (x, y) => (x > s / 3 && x < (2 * s) / 3 && y > s / 3 && y < (2 * s) / 3 ? 0 : 255);
    const round = (x, y) => (Math.hypot(x - s / 2, y - s / 2) < s / 4 ? 0 : 255);
    assert.ok(squareNotch(l, square, s));
    assert.equal(squareNotch(l, round, s), null);
    const chin = (x, y) => (y < s - 0.6 * Math.abs(x - s / 2) ? 255 : 0);
    const nick = (x, y) => chin(x, y + (x % 20 < 10 ? s * 0.12 : 0));
    assert.equal(jawSteps(l, chin).length, 0);
    assert.ok(jawSteps(l, nick).length > 2);
  }
});

test('rigidity alone does not define a fitted front and every prop resolves to the grip path', () => {
  const L = { name: 'trim', rigidity: 'rigid', path: '上半身' };
  assert.equal(rigidPanel({ L }), false);
  assert.equal(rigidPanel({ L: { ...L, bustTarget: true } }), true);
  assert.equal(rigidPanel({ L: { ...L, name: 'topwear_base' } }), true);
  assert.equal(rigidPanel({ L: { ...L, path: '上半身/リボン' } }), true);
  assert.equal(resolveMotionPath(L, [2, 3]), L.path);
  assert.equal(resolveMotionPath({ ...L, runtime: { attach: { frame: 'prop' } } }, [2, 3]), 'held');
  assert.equal(resolveMotionPath({ ...L, name: 'held_object' }, [2, 3]), 'held');
  assert.equal(resolveMotionPath({ ...L, name: 'held_object' }, null), L.path);
});

test('fixed parts track their own moving support and collar contacts remain measurable', () => {
  const move = dx => (x, y, out) => { out[0] = x + dx; out[1] = y; };
  const part = (name, owner, dx, extra = {}) => ({
    L: { name, path: '上半身', x: 0, y: 0, w: 8, h: 8, ...extra }, owner, deform: move(dx),
  });
  const arm = part('forearm', 'arm_r', 11, { path: '上半身/腕' });
  const trim = part('trim', 'arm_r', 11, { rigidity: 'rigid' });
  const neck = part('pendant', 'neck', 7);
  const shirt = part('shirt', 'body', 2, { bustTarget: true });
  const back = part('held_back', 'prop', 0);
  const front = part('held_object', 'prop', 0);
  function sample(parts, grip = [2, 3]) {
    const check = motionContacts(parts, move(0), grip, () => () => 255);
    check.measure(32);
    return check.rows;
  }
  const contacts = sample([trim, arm, neck, shirt, back, front]);
  assert.equal(contacts.find(c => c.layer === 'trim').slip, 0);
  assert.equal(contacts.find(c => c.layer === 'pendant').slip, 5);
  assert.deepEqual(failures({ ...healthy(), contacts }), []);
  const errors = (...parts) => failures({ ...healthy(), contacts: sample(parts) });
  assert.ok(errors(trim).length);
  const ir = { attach: { frame: 'arm_r', edges: [{ kind: 'fixed' }] } };
  assert.ok(errors({ ...trim, owner: undefined, L: { ...trim.L, ir } }, arm).length);
  assert.ok(errors(trim, { ...arm, deform: move(0) }).length);
  assert.ok(errors({ ...trim, L: { ...trim.L, ir: { attach: { frame: 'arm_l' } } } }, arm).length);
  front.deform = (x, y, out) => { out[0] = x + (y - 3); out[1] = y; };
  assert.deepEqual(errors(front, back), ['attachment slip:held_object/held_back']);
  assert.ok(failures({ ...healthy(), contacts: sample([back], null) }).length);
  assert.ok(failures({ ...healthy(), contacts, slip: 0.51 }).includes('rigid panel slip'));
});

test('swapping a rigid seam for a spring trips the same drift gate without freezing the torso', () => {
  const base = { name: 'topwear_base', path: '上半身', x: 0, y: 0, w: 2, h: 2 };
  const panel = { ...base, path: '上半身/リボン', rigidity: 'rigid' };
  let time = 0;
  const body = () => 10 * Math.sin(time),
    spring = () => body() + 2 * Math.cos(time);
  const pixels = () => new Uint8Array(16).fill(255);
  const fixed = topwearMotion(base, [base, panel], body, spring, pixels);
  const loose = topwearMotion(base, [base], body, spring, pixels);
  const measure = fn => {
    let slip = 0;
    for (time = 0; time < 7; time += 1 / 60) slip = Math.max(slip, Math.abs(fn() - body()));
    return failures({ ...healthy(), slip });
  };
  assert.deepEqual(measure(fixed), []);
  assert.deepEqual(measure(loose), ['rigid panel slip']);
});

test('counterfactuals require positive response and exact zero off-owner change', () => {
  for (const response of [1, 32, 255]) {
    assert.ok(paintIsolated(response, 0, 0, 0));
    assert.ok(!paintIsolated(response, 1, 0, 0));
    assert.ok(!paintIsolated(response, 0, 1, 0));
    assert.ok(!paintIsolated(response, 0, 0, 1));
    assert.ok(lightIsolated({ peak: response }, { peak: 0 }));
    assert.ok(!lightIsolated({ peak: response }, { peak: 1 }));
  }
  assert.ok(!paintIsolated(0, 0, 0, 0));
  assert.ok(!lightIsolated({ peak: 0 }, { peak: 0 }));
});

test('a candidate cannot shed its rigid attachment or hide a repeated layer to escape sampling', () => {
  const pin = { name: 'pin', rigidity: 'rigid' };
  const trim = { name: 'trim' };
  const before = [pin, trim, trim];
  assert.deepEqual(lostLayers(before, before), []);
  assert.deepEqual(lostLayers(before, [trim, pin]), ['trim']);
  assert.deepEqual(lostLayers(before, [trim, trim, { ...pin, hidden: true }]), ['pin']);
  assert.deepEqual(lostLayers(before, [trim, trim, { name: 'pin' }]), ['pin']);
});

test('the isolated nape rejects flat ledges and oblique cuts but permits curved tips and free ends', () => {
  const edge = (shape, skin = () => 255) =>
    napeCut({ y: 0, h: 160 }, (x, y) => Math.min(255, Math.max(0, Math.round(255 * (shape(x) - y)))), skin, 80, 80, 120);
  for (const shape of [() => 99, x => 110 - x / 3, x => Math.floor(66 + x / 3)]) {
    assert.ok(edge(shape));
    assert.ok(failures({ ...healthy(), napeCut: edge(shape) }).includes('straight nape cut'));
    assert.equal(edge(shape, () => 0), null);
  }
  assert.equal(edge(x => 119 - ((x - 80) ** 2) / 120), null);
  assert.equal(edge(() => 99, x => (x >= 60 && x < 75 ? 255 : 0)), null);
});

test('only an exposed garment point seated in a matching skin notch fails', () => {
  for (const dir of [-1, 1]) {
    const panel = (x, y) => (x * dir > 60 - Math.max(0, 30 - 2 * Math.abs(y - 50)) ? 255 : 0);
    const skin = (x, y) => 255 - panel(x, y);
    const spur = shoulderSpur(panel, skin, 0, 0, 200, dir);
    assert.ok(spur);
    assert.equal(
      shoulderSpur(panel, () => 255, 0, 0, 200, dir),
      null,
    );
    assert.equal(
      shoulderSpur((x, y) => (x * dir > 55 ? 255 : 0), skin, 0, 0, 200, dir),
      null,
    );
    assert.ok(failures({ ...healthy(), exposedSpur: spur }).includes('exposed panel spur'));
  }
});

test('real-map comparison excludes clear background and counts channel deltas above quantization', () => {
  const a = [10, 20, 30, 255, 40, 50, 60, 255, 0, 0, 0, 255];
  const b = [10, 13, 30, 255, 41, 50, 60, 255, 90, 0, 0, 255];
  assert.deepEqual(normalDelta(a, b, [...a.slice(0, 8), 0, 0, 0, 0]), { peak: 7, changed: 1, samples: 2 });
});

test('motion evidence binds the exact model, frozen assembly and passing relight report', () => {
  const tail = { k2d_sha256: 'model', receipt_sha256: 'proof', motion_audit_sha256: null };
  checkMotionTail(tail, 'model', 'proof');
  assert.throws(() => checkMotionTail(tail, 'other', 'proof'));
  assert.throws(() => checkMotionTail(tail, 'model', 'other'));
  const check = changes => {
    const raw = JSON.stringify({
      sha256: 'model',
      receipt_sha256: 'proof',
      ok: true,
      errors: [],
      metrics: { relight: { ok: true } },
      ...changes,
    });
    tail.motion_audit_sha256 = createHash('sha256').update(raw).digest('hex');
    checkMotionTail(tail, 'model', 'proof', raw);
  };
  check({});
  assert.throws(() => checkMotionTail(tail, 'model', 'proof', '{}'));
  for (const mutation of [{ ok: false }, { sha256: 'other' }, { metrics: {} }, { errors: ['gap'] }])
    assert.throws(() => check(mutation));
});

test('motionMounts tracks deformed meshes on hand grips and sleeve mounts without flagging torso trims', () => {
  const move = (dx, dy = 0) => (x, y, out) => {
    out[0] = x + dx;
    out[1] = y + dy;
  };
  const rectMesh = (x, y, w, h, dx = 0, dy = 0) => {
    const rest = new Float32Array([x, y, x + w, y, x, y + h, x + w, y + h]);
    const pos = new Float32Array([x + dx, y + dy, x + w + dx, y + dy, x + dx, y + h + dy, x + w + dx, y + h + dy]);
    return { columns: 2, n: 4, rest, pos };
  };
  const box = (name, x, y, w, h, owner, dx = 0, extra = {}) => ({
    L: { name, path: '上半身', x, y, w, h, ...extra },
    owner,
    deform: move(dx),
    mesh: rectMesh(x, y, w, h, dx),
  });
  const rectAlpha = L => (x, y) => (x >= L.x && x < L.x + L.w && y >= L.y && y < L.y + L.h ? 255 : 0);

  const torso = box('topwear_base', 40, 0, 80, 120, 'body', 0, { bustTarget: true });
  const hand = box('forearm_hand_viewer_right', 100, 40, 50, 40, 'arm_r', 12, { path: '上半身/腕', limbSide: 1 });
  const sleeve = box('sleeve_outer_viewer_right', 100, 20, 40, 100, 'arm_r', 14, { limbSide: 1 });

  const bag = box('accessory_9', 132, 60, 40, 80, 'arm_r', 12, { ir: { domain: 'dielectric', attach: { frame: 'arm_r' } } });
  bag.mesh = rectMesh(132, 60, 40, 80, 0);
  const fan = box('accessory_1', 124, 0, 36, 100, 'body', 0, { ir: { domain: 'dielectric', attach: { frame: 'head' } } });
  const tassel = box('accessory_5', 124, 116, 16, 40, 'body', 0, { ir: { domain: 'dielectric', attach: { frame: 'body' } } });
  const brooch = box('accessory_6', 84, 30, 24, 30, 'body', 0, { ir: { domain: 'dielectric', attach: { frame: 'body' } } });
  const bracelet = box('accessory_4', 142, 52, 16, 12, 'arm_r', 12, { ir: { domain: 'dielectric', attach: { frame: 'arm_r' } } });
  const cuffTrim = box('accessory_7', 124, 48, 14, 20, 'arm_r', 14, { ir: { domain: 'dielectric', attach: { frame: 'arm_r' } } });

  const probe = motionMounts([fan, torso, hand, sleeve, bag, tassel, brooch, bracelet, cuffTrim], rectAlpha);
  probe.measure(10);
  const byLayer = Object.fromEntries(probe.rows.map(r => [r.layer, r]));
  assert.equal(byLayer.accessory_6, undefined);
  assert.equal(byLayer.accessory_7.parent, 'sleeve_outer_viewer_right');
  assert.equal(byLayer.accessory_7.minSlip, 0);
  assert.equal(byLayer.accessory_9.parent, 'forearm_hand_viewer_right');
  assert.ok(byLayer.accessory_9.minSlip >= 11.9);
  assert.equal(byLayer.accessory_1.parent, 'forearm_hand_viewer_right');
  assert.ok(byLayer.accessory_1.minSlip >= 11.9);
  assert.equal(byLayer.accessory_5.parent, 'sleeve_outer_viewer_right');
  assert.ok(byLayer.accessory_5.minSlip >= 13.9);
  assert.equal(byLayer.accessory_4.parent, 'forearm_hand_viewer_right');
  assert.equal(byLayer.accessory_4.minSlip, 0);

  const errs = failures({ ...healthy(), faceH: 200, mounts: probe.rows });
  assert.ok(errs.includes('mount slip:accessory_9/forearm_hand_viewer_right'));
  assert.ok(errs.includes('mount slip:accessory_1/forearm_hand_viewer_right'));
  assert.ok(errs.includes('mount slip:accessory_5/sleeve_outer_viewer_right'));
  assert.ok(!errs.includes('mount slip:accessory_4/forearm_hand_viewer_right'));
  assert.ok(!errs.includes('mount slip:accessory_7/sleeve_outer_viewer_right'));

  bag.mesh = rectMesh(132, 60, 40, 80, 12);
  const fixed = motionMounts([torso, hand, sleeve, bag, brooch, bracelet, cuffTrim], rectAlpha);
  fixed.measure(10);
  assert.deepEqual(failures({ ...healthy(), faceH: 200, mounts: fixed.rows }), []);
});

test('enclosedHole and armBridgeGap catch interior slits and severed upper arms without exterior false positives', () => {
  const w = 64,
    h = 64;
  const rgba = new Uint8Array(w * h * 4);
  for (let y = 8; y < 56; y++)
    for (let x = 8; x < 56; x++) rgba[(y * w + x) * 4 + 3] = 255;
  assert.equal(enclosedHole(rgba, w, h), null);
  for (let y = 24; y < 30; y++)
    for (let x = 20; x < 30; x++) rgba[(y * w + x) * 4 + 3] = 0;
  const hole = enclosedHole(rgba, w, h, 100, 100);
  assert.equal(hole.area, 60);
  assert.deepEqual(failures({ ...healthy(), faceH: 200, foundationHole: hole }), ['foundation hole']);
  assert.deepEqual(failures({ ...healthy(), faceH: 200, foundationHole: { area: 12, box: [0, 0, 3, 2] } }), []);

  const solid = () => 255;
  assert.equal(armBridgeGap(solid, [0, 0], [0, 100], 8), null);
  const severed = (x, y) => (y >= 40 && y < 65 ? 0 : 255);
  const gap = armBridgeGap(severed, [0, 0], [0, 100], 8);
  assert.equal(gap.gap, 25);
  assert.deepEqual(failures({ ...healthy(), faceH: 200, armBridges: [{ side: 1, ...gap }] }), ['arm bridge gap:1']);
  const openTail = (x, y) => (y < 60 ? 255 : 0);
  assert.equal(armBridgeGap(openTail, [0, 0], [0, 100], 8), null);
});
