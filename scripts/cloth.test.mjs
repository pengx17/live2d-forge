import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { clothFlex, clothRole, garmentMotion } from '../stage/k2d/cloth.js';
import { runtimeIR, validIR } from '../stage/k2d/layer_ir.js';
import { shadowOrders } from '../stage/k2d/engine.js';

test('cloth roles exclude bare skin, hard details and explicit surface hints', () => {
  for (const name of ['首', '輪郭ベース', '頬', '前髪', 'forearm_hand_viewer_left', 'accessory_1']) {
    assert.equal(clothRole({ name }), 0);
  }
  const name = 'topwear_front_detail_bow';
  assert.equal(clothRole({ name, rigidity: 'rigid' }), 0);
  assert.equal(clothRole({ name, surface: 'silver' }), 0);
  const roles = ['lower_garment_base', 'sleeve_outer_viewer_left', name, '上衣'].map(name => clothRole({ name }));
  assert.deepEqual(roles, [1, 2, 3, 4]);
});

function flex(transform) {
  const rest = [0, 0, 3, 0, 6, 0, 0, 2, 3, 2, 6, 2, 0, 4, 3, 4, 6, 4];
  const pos = [];
  for (let i = 0; i < rest.length; i += 2) pos.push(...transform(rest[i], rest[i + 1]));
  const dst = new Float32Array(22).fill(-1);
  clothFlex({ pos, rest, columns: 3, nv: 9 }, dst, 2);
  assert.deepEqual([dst[0], dst[1], dst[20], dst[21]], [-1, -1, -1, -1]);
  return dst.slice(2, 20);
}

test('cloth slope ignores translation and uniform scaling on rectangular grids', () => {
  for (const k of [1, 2]) {
    assert.ok(flex((x, y) => [x*k + 41, y*k - 25]).every(v => v === 0));
  }
});

test('cloth slope reverses under opposing shear and stays continuous at grid edges', () => {
  for (const scale of [0.125, 500]) {
    const a = flex((x, y) => [x, y + scale*x]);
    const b = flex((x, y) => [x, y - scale*x]);
    assert.ok(a.every((v, i) => v === -b[i] && v === a[i % 2] && v > 0 && v < 0.334));
  }
});


const header = {
  domain: 'fabric', mat: [0.64, 0, 0.48, 0], weight: 0.7, rigidity: 0.22,
  attach: { frame: 'body', anchor: [0.5, 0.35], parent: 'shirt', occluded: false,
    edges: [{ neighbor: 'shirt', kind: 'fixed', underlap_px: 3 }] },
  seamGroup: 7, occluder: false,
};

test('IR validates the whole header and ignores invalid or partial overrides', () => {
  const layer = { name: 'accessory_1', surface: 'wax', y: 10, h: 100 };
  for (const key of Object.keys(header)) {
    const ir = { ...header };
    delete ir[key];
    assert.equal(runtimeIR({ ...layer, ir }, 100).authored, false);
  }
  for (const patch of [{ mat: [0, 1, NaN, 0] }, { weight: -1 }, { rigidity: 1.1 },
    { attach: { frame: 'arm_l', edges: [null] } }, { seamGroup: 256 }, { occluder: 0 }]) {
    assert.equal(validIR({ ...header, ...patch }), false);
  }
  const ir = runtimeIR({ ...layer, ir: header }, 100);
  assert.equal(ir.root, 0.25);
  assert.equal(ir.domain, 'fabric');
  assert.equal(ir.occluder, false);
  assert.deepEqual(ir.mat, header.mat);
  const wax = runtimeIR(layer, 100);
  assert.equal(wax.domain, 'dielectric');
  assert.equal(wax.role, 0);
  assert.equal(wax.mat[1], 0);
  assert.equal(runtimeIR({ ...layer, surface: 'silver' }, 100).domain, 'metal');
  assert.equal(runtimeIR({ ...layer, surface: 'matte' }, 100).domain, 'fabric');
});

test('fixed seams share order while sliding seams retain separate surfaces', () => {
  const a = { runtime: runtimeIR({ ir: header }, 100) };
  const b = { runtime: runtimeIR({ ir: { ...header, attach: { frame: 'body' } } }, 100) };
  assert.deepEqual(shadowOrders([a, { ...a }, b]), [0.5, 0.5, 1]);
});

test('drape anchors the waist, responds to mass and never stretches rigid layers', () => {
  const layer = { name: 'lower_garment_base', x: 0, y: 10, w: 100, h: 100 };
  const rest = [0, 10, 50, 35, 100, 110];
  const motion = garmentMotion();
  const pose = patch => {
    const ir = runtimeIR({ ...layer, ir: { ...header, ...patch } }, 100);
    const mesh = { columns: 3, rest, pos: rest.slice() };
    motion.apply(mesh, layer, ir.role, ir);
    return mesh.pos;
  };
  motion.step(0, 0, 0, 1, 0);
  for (let i = 0; i < 15; i++) motion.step(1 / 60, i * 1000 / 60, 1, 1, 0);
  const free = pose({});
  assert.deepEqual(free.slice(0, 4), rest.slice(0, 4));
  assert.ok(Math.abs(free[4] - rest[4]) > 1);
  assert.notDeepEqual(pose({ weight: 0 }), pose({ weight: 1 }));
  assert.deepEqual(pose({ rigidity: 1 }), rest);
  motion.reset();
  assert.deepEqual(pose({}), rest);
});

test('embedded form descriptors retain legacy cloth motion and explicit finishes', () => {
  const form = { off: 192, len: 88 };
  const layer = { name: 'lower_garment_base' };
  assert.deepEqual(runtimeIR({ ...layer, surface: { form } }, 100), runtimeIR(layer, 100));
  for (const finish of ['silver', 'matte', 'wax']) {
    assert.deepEqual(runtimeIR({ ...layer, surface: { form, finish } }, 100),
      runtimeIR({ ...layer, surface: finish }, 100));
  }
});

test('runtime and packer use the same domains before and after wrapping finishes', () => {
  const data = readFileSync(new URL('../packages/k2d/surface_cases.json', import.meta.url), 'utf8');
  for (const { expect, ...layer } of JSON.parse(data).cases) {
    const ir = runtimeIR(layer, 100);
    assert.equal(ir.domain, expect, JSON.stringify(layer));
    assert.deepEqual(runtimeIR({ ...layer, surface: { finish: layer.surface } }, 100), ir);
  }
});
