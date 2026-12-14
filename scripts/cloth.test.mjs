import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { clothFlex, clothRole, garmentMotion } from '../stage/k2d/cloth.js';
import { runtimeIR, validIR } from '../stage/k2d/layer_ir.js';
import { bindCloth, shadowOrders } from '../stage/k2d/engine.js';
import { createHead3D } from '../stage/k2d/head3d_k2d.js';
import { createLimbPhysics, legTransform } from '../stage/k2d/limb_physics_k2d.js';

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

function panel(name, w, h, owner, ir) {
  const L = { name, x: 0, y: 0, w, h, ir };
  const columns = 11, rest = new Float32Array(2 * columns * columns);
  for (let i = 0; i < rest.length; i += 2) {
    rest[i] = (i / 2 % columns) * w / 10;
    rest[i + 1] = Math.floor(i / 2 / columns) * h / 10;
  }
  const mesh = { columns, rest, pos: rest.slice(), n: rest.length / 2 };
  const runtime = runtimeIR(L, h);
  return { L, owner, mesh, ir: runtime, clothRole: runtime.role };
}

function drive(p, wind, freedom = p.freedom) {
  const motion = garmentMotion();
  motion.step(0, 0, 0, 1, wind);
  for (let i = 1; i <= 12; i++) motion.step(1 / 60, i * 1000 / 60, 1, 1, wind);
  const { rest, pos } = p.mesh;
  pos.set(rest);
  motion.apply(p.mesh, p.L, p.clothRole, p.ir, freedom);
  return pos.map((v, i) => v - rest[i]);
}

test('floor friction constrains only horizontal drape, preserving lift and suspended hems', () => {
  for (const scale of [0.5, 2]) for (const wind of [0, 1]) for (const ir of [undefined, header]) {
    for (const [clearance, face, free] of [[0, 200, 0], [0.08, 200, 0.5], [0.16, 200, 1], [0.6, 200, 1], [0, 400, 1]]) {
      const p = panel('lower_garment_base', 600 * scale, 1000 * (1 - clearance) * scale, null, ir);
      const loose = drive(p, wind);
      bindCloth([p], 0, 1000 * scale, face * scale);
      const actual = drive(p, wind);
      assert.ok(Math.abs(loose.at(-2)) > 1);
      assert.ok(Math.abs(actual.at(-2) - free * loose.at(-2)) < 0.001);
      assert.ok(Math.abs(actual[120]) > 0.05);
      assert.deepEqual(actual.filter((_, i) => i % 2), loose.filter((_, i) => i % 2));
      if (free === 1) assert.deepEqual(actual, loose);
    }
  }
});

function paint(l) {
  const data = new Uint8Array(l.w * l.h * 4);
  for (let y = 0; y < l.h; y++) for (let x = 0; x < l.w; x++) {
    if (!l.name.startsWith('forearm') || (x >= 45 && x < 55 && y >= l.h / 2)) data[(y*l.w + x)*4 + 3] = 255;
  }
  return data;
}

test('a broken floor binding exposes toe drift while a lifted foot stays mobile', () => {
  const curves = {
    face: { cx: 160, y0: 60, R: Array(180).fill(80) },
    eyeR: { xa: 105, xb: 140, iris: [123, 150] },
    eyeL: { xa: 180, xb: 215, iris: [197, 150] },
  };
  const model = { size: [320, 1400], curves, waistY: 500 };
  const head = createHead3D(model, [], { depth: 1, bodyMove: 1, yawMax: 14, upMax: 9, downMax: 13, rollMax: 10, headTilt: 0.8 });
  const skirt = panel('lower_garment_base', 300, 900);
  skirt.L.y = model.waistY;
  const mesh = { columns: 1, n: 1, rest: [160, 1382], pos: [] };
  skirt.mesh = mesh;
  const limbs = createLimbPhysics(model, [skirt.L], {}, head, { body: 1 });
  const raised = legTransform({ name: 'leg_lifted', x: 80, y: 600, w: 80, h: 600 }, false, head.bodyT, limbs.legs);
  const motion = garmentMotion(), toe = [];
  bindCloth([skirt], limbs.waistY, head.BODY_BOTTOM, head.FACE_H);
  let broken = 0, grounded = 0, lift = 0;
  for (let i = 0; i < 300; i++) {
    const dt = 1/60, ms = i*1000/60, s = Math.sin(i*2*Math.PI/63);
    const F = { yaw: 14*s, pitch: 0, roll: 10*s, bodyX: 0.7*s, bodyZ: 0, mouthOpen: 0, _actingBreath: 0 };
    head.updateHeadPose(F.yaw, 0, F.roll, false, ms, dt, F, 1);
    limbs.step(dt, ms, { F, idle: false, dragAccX: 0 });
    motion.step(dt, ms, F.bodyX + F.yaw/110, 1, 1);
    raised(120, 1190, toe);
    lift = Math.max(lift, Math.abs(toe[0]-120));
    limbs.lowerLimbDeform(160, 1382, mesh.pos, skirt.L);
    const x = mesh.pos[0];
    motion.apply(mesh, skirt.L, 1, skirt.ir);
    broken = Math.max(broken, Math.abs(mesh.pos[0]-160));
    mesh.pos[0] = x;
    motion.apply(mesh, skirt.L, 1, skirt.ir, skirt.freedom);
    grounded = Math.max(grounded, Math.abs(mesh.pos[0]-160));
  }
  assert.ok(broken > 5 && grounded < 0.25 && lift > 1, JSON.stringify({ broken, grounded, lift }));
});

test('same-arm contact eases into free fabric without folding either triangle', () => {
  for (const [side, owner] of [['left', 'arm_l'], ['right', 'arm_r']]) for (const h of [80, 240]) {
    const p = panel('sleeve_outer_viewer_' + side, 100, h, owner);
    const hand = panel('forearm_hand_viewer_' + side, 100, h, owner);
    const loose = drive(p, 1);
    const center = 2 * (6 * 11 + 5);
    assert.ok(Math.abs(loose[center]) > 0.1);
    bindCloth([p, hand], 0, 1000, 200, paint);
    const delta = drive(p, 1);
    assert.deepEqual([...delta.slice(center, center + 2)], [0, 0]);
    assert.equal(delta[center - 10], loose[center - 10]);
    const row = p.freedom.slice(center/2, center/2+6);
    assert.ok(row[1] === 0 && row[1] < row[2] && row[2] < row[3] && row[3] < row[4] && row[4] === 1);
    const { pos } = p.mesh;
    const cross = (a, b, c) => (pos[b]-pos[a])*(pos[c+1]-pos[a+1]) - (pos[c]-pos[a])*(pos[b+1]-pos[a+1]);
    for (let i = 0; i < 220; i += 2) {
      if (i % 22 === 20) continue;
      assert.ok(cross(i, i+2, i+22) > 0 && cross(i+24, i+22, i+2) > 0);
    }
  }
});

test('missing, opposite, hidden or separated hands cannot pin a passing sleeve', () => {
  const hand = panel('forearm_hand_viewer_right', 100, 100, 'arm_r');
  const same = panel('forearm_hand_viewer_left', 100, 100, 'arm_l');
  for (const other of [null, hand, { ...same, L: { ...same.L, hidden: true } },
    { ...same, L: { ...same.L, x: 120 } }]) {
    const p = panel('sleeve_outer_viewer_left', 100, 100, 'arm_l');
    const loose = drive(p, 1);
    bindCloth(other ? [p, other] : [p], 0, 1000, 200, paint);
    assert.deepEqual(drive(p, 1), loose);
  }
});

test('sleeve trim follows the current support triangles even when painted first', () => {
  const sleeve = panel('sleeve_outer_viewer_left', 100, 100, 'arm_l');
  const attach = { ...header.attach, parent: sleeve.L.name, frame: 'arm_l',
    edges: [{ neighbor: sleeve.L.name, kind: 'fixed', underlap_px: 0 }] };
  const trim = panel('accessory_1', 75, 75, 'arm_l', { ...header, attach });
  const sliding = panel('accessory_2', 75, 75, 'arm_l', { ...header, attach: { ...attach,
    edges: [{ neighbor: sleeve.L.name, kind: 'sliding', underlap_px: 3 }] } });
  const order = bindCloth([trim, sleeve, sliding], 0, 1000, 200, paint);
  assert.equal(order[0], sleeve);
  assert.equal(sliding.deformMesh, undefined);
  assert.ok(trim.ir.authored);
  for (const offset of [7, -5]) {
    const { pos, rest } = sleeve.mesh;
    pos.set(rest);
    pos[24] += offset;
    trim.deformMesh(trim.mesh);
    assert.equal(trim.mesh.pos[24], 7.5 + offset * 0.5);
    assert.equal(trim.mesh.pos[0], 0);
    assert.equal(trim.mesh.pos[48], 15);
  }
});

test('removing the painted seam restores the open gap under lateral drive', () => {
  const sleeve = panel('sleeve_outer_viewer_left', 100, 240, 'arm_l');
  const hand = panel('forearm_hand_viewer_left', 100, 240, 'arm_l');
  const parts = [sleeve, hand];
  bindCloth(parts, 0, 1000, 200, paint);
  const joined = drive(sleeve, 0);
  bindCloth(parts, 0, 1000, 200, l => l === hand.L ? new Uint8Array(l.w*l.h*4) : paint(l));
  const detached = drive(sleeve, 0);
  const edge = 2 * (6*11 + 5);
  assert.equal(joined[edge], 0);
  assert.ok(Math.abs(detached[edge]) > 2);
});
