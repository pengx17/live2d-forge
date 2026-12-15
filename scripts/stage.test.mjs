import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';
import { lightIsolated, normalDelta } from './motion_metrics.mjs';
import { checkArmOwnership, checkIrisShift, checkSleeveTrim, copiedTrim } from './pose_qa.mjs';
import { K2DStagePlayer, sampleVoiceFrame } from '../stage/k2d/k2d_stage_player.js';
import { canonicalizeSkeletonJson, isK2D2Magic, projectSkeletonIr, projectSkeletonK2dHeader, SKELETON_MESH_LAYOUT,
  validatePlayableSkeleton, solveChain, createSkeletonSolver, skinMeshVertices, checkSignedAreaFloat32 } from '../stage/k2d/skeleton.js?v=10.3.20';
import { skeletonStage, skeletonRecorder, createK2DEngine, parseK2D2Bundle, readK2DBundle, SKELETON_JSON_LIMITS,
  mouthIntent, bindLipArch, mouthBoundary, oralDepth, parseK2DBundle, applyPose, bindCloth, checkHairOrder, isCollarAccessory, flexibleBow, topwearMotion, rigidPinGroup, shadowOrders, inwardTravel, irisOffset, irisLens, eyeProjection, paintedScleraY, lashHalfWidth, lashOffset, heldTransform } from '../stage/k2d/engine.js';
import { createHead3D } from '../stage/k2d/head3d_k2d.js';
import { fitScalp, constrainRearMesh } from '../stage/k2d/scalp_k2d.js';
import { createHairInertiaPhysics, jawAttachment, contactWeight } from '../stage/k2d/hair_inertia_k2d.js';
import { createLimbPhysics, isLegLayer, isPlantedLeg, legTransform, lowerRigLeg } from '../stage/k2d/limb_physics_k2d.js';
import { clothFlex, clothRole, garmentMotion } from '../stage/k2d/cloth.js';
import { createActingDirector } from '../stage/k2d/acting_director.js';
import { createPaintedExpression, expressionName, validGuide } from '../stage/k2d/painted_expression.js';
import { bindOrnaments, ornamentVolume } from '../stage/k2d/ornament_volume.js';
import { runtimeIR, validIR } from '../stage/k2d/layer_ir.js';
import { resolveMedium } from '../stage/k2d/webgpu_renderer.js';
import { BLOOM_WGSL as bloom } from '../stage/k2d/wgsl_bloom.js';
import { GBUF_WGSL as gbuf } from '../stage/k2d/wgsl_gbuffer.js';
import { RELIGHT_POST_WGSL as relight } from '../stage/k2d/wgsl_relight.js';
import { resolveHairShader, STYLES, stageLook, resolveStyle, usesWindowLight } from '../stage/modules/relight_studio.js';

test('rear hair follows the upper face silhouette at any model scale', () => {
  const alpha = new Uint8Array(80 * 80 * 4);
  const fit = (s, offset) => fitScalp({
    HX: 40 * s, FACE_H: 80 * s, FACE_TOP: 0, CHIN_Y: 80 * s, R0: 28 * s, PY: 48 * s,
  }, { x: offset * s, y: 0, w: 80 * s, h: 80 * s }, alpha, 80);
  assert.equal(fit(1, 0), null);
  for (let i = 0; i < 80 * 80; i++) {
    if (Math.hypot((i % 80 - 39.5) / 34, (Math.floor(i / 80) - 39.5) / 39) < 1) alpha[4 * i + 3] = 255;
  }
  const a = fit(1, 0), b = fit(2, 4);
  assert.equal(b.cx, 2 * (a.cx + 4));
  assert.equal(a.weight(a.cx, a.cy), 1);
  assert.equal(a.weight(a.cx, a.cy + 1.6 * a.ry), 0);
  const rim = a.weight(a.cx + a.rx, a.cy);
  assert.ok(rim > 0 && rim < 1);
  assert.equal(rim, b.weight(b.cx + b.rx, b.cy));
});

test('rear mesh unfolds without drifting roots, joins or point queries', () => {
  const rest = Float32Array.of(0, 0, 10, 0, 20, 0, 0, 10, 10, 10, 20, 10, 0, 20, 10, 20, 20, 20);
  const pos = rest.map((v, i) => v + (i % 2 ? 7 : -4));
  const idx = [0, 1, 3, 1, 4, 3, 1, 2, 4, 2, 5, 4, 3, 4, 6, 4, 7, 6, 4, 5, 7, 5, 8, 7];
  const pins = [1, 1, 1, 1, 0, 1, 0, 0, 0], joins = [0, 0, 0, 0, 0, 0, 1, 1, 1];
  const mesh = constrainRearMesh({ rest, pos, idx }, pins, joins);
  const ref = pos.slice();
  mesh.project();
  assert.deepEqual(pos, ref);
  pos[8] += 80;
  const center = [pos[8], pos[9]];
  mesh.project();
  mesh.correctPoint(10, 10, center);
  assert.ok(Math.hypot(center[0] - pos[8], center[1] - pos[9]) < 1e-5);
  for (let i = 0; i < pos.length; i++) {
    if (i !== 8 && i !== 9) assert.equal(pos[i], ref[i]);
  }
  for (let t = 0; t < idx.length; t += 3) {
    const [a, b, c] = idx.slice(t, t + 3).map(v => 2 * v);
    assert.ok((pos[b] - pos[a]) * (pos[c + 1] - pos[a + 1]) > (pos[c] - pos[a]) * (pos[b + 1] - pos[a + 1]));
  }
});

test('all models default to matte hair and explicit shader choices take precedence', () => {
  assert.equal(resolveHairShader('oc_celeste'), 'matte');
  assert.equal(resolveHairShader('oc_celeste', 'unknown'), 'matte');
  assert.equal(resolveHairShader('guofeng_qinglan_nb3'), 'matte');
  assert.equal(resolveHairShader('unknown', 'unknown'), 'matte');
  for (const mode of ['classic', 'matte', 'silk', 'band']) {
    assert.equal(resolveHairShader('oc_celeste', mode), mode);
    assert.equal(resolveHairShader('guofeng_qinglan_nb3', mode), mode);
  }
});

function mockLayerAlpha(t, data) {
  const ctx = { drawImage() {}, getImageData: () => ({ data }) };
  const old = globalThis.document;
  t.after(() => { if (old === undefined) delete globalThis.document; else globalThis.document = old; });
  globalThis.document = { createElement: () => ({ getContext: () => ctx }) };
}

function supportGrid(name) {
  const rest = [0, 0, 100, 0, 0, 100, 100, 100];
  return { L: { x: 0, y: 0, w: 100, h: 100, name },
    mesh: { n: 4, columns: 2, rest, pos: Float32Array.from(rest) } };
}

function accessory(name, rest, ir = {}) {
  const L = { x: 0, y: 0, w: 100, h: 100, name, path: '上半身/リボン' };
  L.runtime = { weight: .32, rigidity: .18, domain: 'fabric', attach: {}, ...ir };
  return { L, ir: L.runtime, mesh: { rest, n: rest.length / 2, pos: new Float32Array(rest.length) } };
}

test('bow projects onto current triangles, with separate loop, middle and tip dynamics', () => {
  const run = (hz, patch = {}) => {
    const shirt = supportGrid('topwear_base');
    const bow = accessory('ribbon', [50,16, 8,16, 92,16, 25,55, 25,95, 75,95], patch);
    const order = bindOrnaments([bow, shirt], [100, 100]);
    assert.deepEqual(order, [shirt, bow]);
    function frame(x, wind = 0, dt = 1/hz) {
      shirt.mesh.pos.set([x,0, x+100,0, x,100, x+100,100]);
      bow.mesh.pos.fill(0);
      bow.constraint(dt, 1, [wind, 0]);
      const d = bow.mesh.pos.map((v,i) => v - bow.mesh.rest[i] - (i%2 ? 0 : x));
      assert.ok(Math.hypot(d[0], d[1]) < .001);
      return d;
    }
    frame(0);
    const first = frame(8);
    assert.ok(first[8] < -1 && first[8] !== first[10]);
    const track = Array.from({ length: 3*hz }, () => frame(8));
    assert.ok(Math.max(...track.map(d => d[8])) > .1);
    assert.ok(Math.abs(track.at(-1)[8]) < .01);
    frame(-8);
    bow.constraint.reset();
    assert.equal(frame(12)[8], 0);
    shirt.mesh.pos[6] += 10;
    bow.constraint(0, 1, [0,0]);
    assert.equal(bow.mesh.pos[0], 62);
    const data = Array.from({ length: 2*hz }, (_,i) => frame(12, i < hz/2 ? 2 : 0));
    const peak = k => Math.max(...data.map(d => d[k]));
    const time = k => data.findIndex(d => d[k] === peak(k))/hz;
    assert.ok(time(8) > time(6));
    assert.ok(data.some(d => d[3]*d[5] < 0));
    assert.ok(data.slice(hz/2).some(d => d[8] < 0));
    return peak(8);
  };
  const ref = run(60);
  assert.ok(ref > 8);
  for (const hz of [30,120]) assert.ok(Math.abs(run(hz)-ref) < .25);
  assert.ok(run(60, { weight: .95 }) < ref);
  assert.ok(run(60, { rigidity: .6 }) < ref);
});

test('chain ends stay pinned, a pendant swings as a rigid piece and matching ink locks it', t => {
  const data = new Uint8Array(100 * 100 * 4);
  for (let y = 0; y < 100; y++) {
    const radius = 2 + Math.min(18, Math.abs(72 - y));
    for (let x = 60 - radius; x <= 60 + radius; x++) data[4 * (100 * y + x) + 3] = 255;
  }
  mockLayerAlpha(t, data);
  const base = supportGrid('首'), panel = supportGrid('inlay');
  panel.L.bustTarget = true;
  const full = new Uint8Array(data.length).fill(255);
  for (const duplicate of [false, true]) {
    const p = accessory('pendant', [60,72, 60,94, 10,10, 90,10, 66,94]);
    p.owner = 'neck';
    p.L.path = '上半身';
    const order = bindOrnaments([p, panel, base], [100,100], l => l === panel.L && !duplicate ? full : data);
    assert.equal(order[0], duplicate ? panel : base);
    const { pos } = p.mesh;
    p.constraint(1/60, 1, [0,0]);
    for (let i = 0; i < 24; i++) p.constraint(1/60, 1, [2,0]);
    assert.equal(pos[4], 10);
    assert.equal(pos[6], 90);
    assert.ok(Math.abs(Math.hypot(pos[2]-pos[8], pos[3]-pos[9])-6) < .0001);
    if (duplicate) assert.deepEqual([...pos], p.mesh.rest);
    else assert.ok(Math.abs(pos[2] - pos[0]) > .5);
    base.mesh.pos[6] = 110;
    p.constraint.reset?.();
    p.constraint(0, 1, [0,0]);
    assert.ok(Math.abs(pos[0] - (duplicate ? 60 : 63.2)) < .001);
    base.mesh.pos[6] = 100;
  }
});

test('fixed chest trim and hard pins cannot inherit free ribbon motion', () => {
  const shirt = supportGrid('topwear_base');
  const front = accessory('topwear_front_detail', [60,72, 90,91]);
  front.L.bustTarget = true;
  const pin = accessory('brooch', [50,50, 60,50, 60,60], { domain: 'metal' });
  pin.L.path = '上半身';
  const a = accessory('left', [50,16], { attach: { parent: 'right' } });
  const b = accessory('right', [50,16], { attach: { parent: 'left' } });
  a.mesh.columns = b.mesh.columns = 2;
  const orphan = accessory('bow', [50,16], { attach: { parent: 'missing' } });
  bindOrnaments([front, pin, a, b, orphan, shirt], [100,100]);
  for (const p of [a,b,orphan]) assert.equal(p.constraint, undefined);
  for (let i = 0; i < 60; i++) {
    const delta = 4*Math.sin(i/5);
    shirt.mesh.pos[6] = 100 + delta;
    for (const p of [front,pin]) p.constraint(1/60, 1, [2,0]);
    assert.ok(Math.abs(front.mesh.pos[0]-60-.32*delta) < .001);
    const q = pin.mesh.pos;
    assert.ok(Math.abs(Math.hypot(q[2]-q[0], q[3]-q[1])-10) < .001);
  }
});

test('shared legacy pin pieces sample the same final hair triangle with no scale or shear', () => {
  const hair = supportGrid('lock');
  const pins = ['upper','lower'].map(name => accessory(name, [60,72, 60,90, 80,72]));
  const spec = { anchor: [60,72], surf: 'clumpFront', follow: 'lock' };
  for (const p of pins) {
    p.pin = spec;
    p.L.path = '頭/ピン留め';
  }
  const labels = pins.map(p => p.L);
  assert.ok(labels.every(l => rigidPinGroup(l, labels, { upper: spec, lower: spec })));
  const order = bindOrnaments([...pins, hair], [100,100]);
  assert.equal(order[0], hair);
  for (const shift of [0, 10, -7]) {
    hair.mesh.pos[6] = 100 + shift;
    hair.mesh.pos[7] = 100 - shift;
    for (const p of pins) {
      p.constraint(1/60, 1, [2,0]);
      const q = p.mesh.pos;
      assert.ok(Math.abs(q[0]-60-.32*shift) < .001 && Math.abs(q[1]-72+.32*shift) < .001);
      assert.ok(Math.abs(Math.hypot(q[4]-q[0], q[5]-q[1])-20) < .001);
    }
    assert.deepEqual(pins[0].mesh.pos, pins[1].mesh.pos);
  }
});

test('sleeve bow inherits its current trim binding once, a transparent shirt cannot bind a knot', () => {
  const sleeve = supportGrid('sleeve');
  sleeve.owner = 'arm_l';
  sleeve.clothRole = 2;
  const attach = { parent: 'sleeve', frame: 'arm_l', edges: [{ neighbor: 'sleeve', kind: 'fixed' }] };
  const bow = accessory('cuff_bow', [50,16, 25,95], { attach });
  bow.L.path = '上半身/腕';
  bow.owner = sleeve.owner;
  const order = bindOrnaments(bindCloth([bow, sleeve], 0, 100, 20), [100,100]);
  assert.equal(order[0], sleeve);
  for (const x of [0, 7, -3]) {
    sleeve.mesh.pos.set([x,0, x+100,0, x,100, x+100,100]);
    bow.deformMesh();
    bow.constraint(1/60, 1, [1,0]);
    assert.equal(bow.mesh.pos[0], 50 + x);
    assert.equal(bow.mesh.pos[1], 16);
  }
  const orphan = accessory('bow', [50,16]);
  bindOrnaments([orphan, supportGrid('topwear_base')], [100,100], () => new Uint8Array(40000));
  assert.equal(orphan.constraint, undefined);
});

test('head volume preserves the stud and braid root', (t) => {
  const data = new Uint8Array(100 * 100 * 4).fill(255);
  mockLayerAlpha(t, data);
  const L = { x: 0, y: 0, w: 100, h: 100 };
  const pose = { cr: 1, sr: 0, sinY: 0, sinP: 0 };
  const head = { pose, body: { cr: 1, sr: 0 }, R0: 100 };
  for (const [kind, pins, free] of [
    ['ear', [50, 8], [50, 74]],
    ['braid', [60, 24], [60, 60]],
  ]) {
    const rest = Float32Array.from([...pins, ...free]);
    const pos = rest.map(x => x + 10);
    const original = pos.slice();
    const project = ornamentVolume(kind, L, { rest, pos, n: pos.length / 2 }, head);
    pose.sinY = pose.sinP = 0;
    project();
    assert.deepEqual(pos, original, kind);
    for (const sign of [-1, 1]) {
      pos.set(original);
      pose.sinY = sign * 0.22;
      pose.sinP = sign * 0.12;
      project();
      assert.ok(pos.every(Number.isFinite), kind);
      assert.deepEqual(pos.slice(0, pins.length), original.slice(0, pins.length), kind);
      assert.ok(sign * (pos.at(-2) - original.at(-2)) > 1, kind);
    }
  }
});

test('rigid items keep their grip and span during a turn', () => {
  for (const a of [-0.31, 0, 0.31]) {
    const body = { cr: Math.cos(a), sr: Math.sin(a) };
    const torso = (x, y, p) => { p[0] = x + 5; p[1] = y * 0.94; };
    const move = heldTransform([15, 50], body, torso);
    const p = [], q = [];
    move(15, 50, p);
    assert.deepEqual(p, [20, 47]);
    move(315, -350, q);
    assert.ok(Math.abs(Math.hypot(p[0] - q[0], p[1] - q[1]) - 500) < 1e-8);
  }
});

test('leg panels bypass sleeve and trailing cloth physics even in old bundles', () => {
  const h = rig();
  const layers = ['leg_far', 'leg_near', 'coat'].map(name => ({
    name, path: '上半身', x: h.HX, y: 120, w: 3 * h.R0, h: 600, bustTarget: name === 'leg_near',
  }));
  const limbs = createLimbPhysics({}, layers, {}, h, { body: 1 });
  assert.deepEqual(Object.keys(limbs.topwearSeamMeta), ['coat']);
  assert.equal(limbs.wideSleeveByLayer.leg_far, undefined);
  assert.ok(isLegLayer({ name: 'front', path: '下装/脚' }));
  assert.ok(isLegLayer({ name: 'leg_viewer_left', path: '下装', dressHem: true }));
  assert.ok(!isLegLayer({ name: 'leg_charm', path: '上半身' }));
  assert.ok(!isLegLayer({ name: 'skirt_front', path: '下装', dressHem: true }));
});

test('the planted shoe stays put while the other swings from its joint', () => {
  const leg = { x: 20, y: 40, w: 60, h: 250 };
  const torso = (x, y, p) => { p[0] = x + 12; p[1] = y - 3; };
  for (const planted of [true, false]) {
    const move = legTransform(leg, planted, torso, { theta: 0.02, omega: -0.08 });
    const p = [];
    move(50, 40, p);
    assert.deepEqual(p, [62, 37]);
    move(50, 280, p);
    if (planted) assert.deepEqual(p, [50, 280]);
    else assert.ok(Math.abs(p[0] - 50) > 1);
  }
});

test('a raised hand cannot be the shoulder and a long sleeve cannot supply fingertips',async()=>{
  for(const side of [-1,1]) for(const scale of [1,2]){
    const pt=(x,y)=>[(100+side*x)*scale,y*scale];
    const arm={side,sh:pt(10,40),el:pt(40,80),wr:pt(60,45),tip:pt(60,15)};
    const layer=(name,x,y,w,h)=>({name,limbSide:side,x:pt(side>0?x:x+w,y)[0],y:y*scale,w:w*scale,h:h*scale});
    const layers=[layer('arm_upper_viewer_test',0,30,46,60),layer('forearm_hand_viewer_test',35,5,35,85),
      layer('sleeve_outer_viewer_test',0,30,45,95)];
    const decode=async l=>new Uint8Array(l.w*l.h*4).fill(255);
    const check=changes=>checkArmOwnership({limbs:{arms:[{...arm,...changes}]},layers},decode);
    assert.deepEqual(await check({}),[]);
    assert.match((await check({sh:arm.tip})).join(' '),/shoulder/i);
    assert.match((await check({tip:pt(26,116)})).join(' '),/tip/i);
    assert.match((await check({wr:pt(26,75)})).join(' '),/wrist/i);
    assert.match((await check({wr:[NaN,0]})).join(' '),/invalid/i);
    assert.deepEqual(await check({wr:undefined}),[]);
    assert.deepEqual(await check({tip:pt(35,79)}),[]);
    layers[2].hidden=true;
    assert.deepEqual(await check({tip:pt(26,116)}),[]);
    layers[1].limbSide=-side;
    assert.deepEqual(await check({sh:arm.tip}),[]);
  }
});

test('a cuff edge can leave the hand tip outside the sleeve when the entire hand misses its layer', async()=>{
  const arm={side:1,sh:[50,50],el:[50,150],wr:[50,220],tip:[50,250]};
  const layers=['arm_upper_R','forearm_hand_R','sleeve_outer_R'].map((name,i)=>
    ({name,limbSide:1,x:i===1?100:0,y:0,w:100,h:i===2?252:300}));
  const decode=async(l,b)=>{
    const data = new Uint8Array(4*b.w*b.h);
    for (let y=0; y<b.h; y++) for(let x=0; x<b.w; x++)
      if (y+b.y<l.h && x+b.x>=l.x) data[4*(y*b.w+x)+3]=255;
    return data;
  };
  const check=()=>checkArmOwnership({limbs:{arms:[arm]},layers},decode);
  assert.match((await check()).join(' '),/wrist/i);
  arm.wr=[120,220];
  assert.deepEqual(await check(),[]);
});

function bundle(off, len) {
  const meta = Buffer.from(JSON.stringify({ layers: [{ off, len }] }));
  const buf = Buffer.concat([Buffer.from('K2D10000'), meta, Buffer.alloc(6)]);
  buf.writeUInt32LE(meta.length, 4);
  return buf;
}

test('lash width follows only the opaque run at the lid, independent of folds, tips and scale', () => {
  for (const scale of [1, 2, 4]) for (const mirror of [false, true]) {
    const layer = { x: 10, y: 20, w: 24 * scale, h: 32 * scale };
    const eye = { H: 18 * scale, xa: layer.x + 2 * scale, U: [] };
    const data = new Uint8Array(4 * layer.w * layer.h);
    for (let i = 0; i < 20 * scale; i++) {
      const x = eye.xa - layer.x + i, j = mirror ? 20 * scale - 1 - i : i;
      const y = 16 * scale + Math.floor(j / 6);
      eye.U.push(layer.y + y + 0.25);
      for (let dy = -10 * scale; dy < 2 * scale; dy++) {
        const fold = dy < -7 * scale, tip = j < 6 * scale;
        data[4 * ((y + dy) * layer.w + x) + 3] = fold || tip || dy >= -2 * scale ? 255 : 24;
      }
    }
    assert.equal(lashHalfWidth(eye, layer, () => data), 2 * scale);
    assert.equal(lashHalfWidth({ ...eye, H: 6 * scale }, layer, () => data), scale);
    const adjacent = eye.U.map(y => y + 2 * scale);
    assert.equal(lashHalfWidth({ ...eye, U: adjacent }, layer, () => data), 2 * scale);
  }
});

test('alternate eye paths skip sampling and unreliable lash coverage keeps the original mapping', () => {
  const eye = { H: 12, xa: 0, U: Array(16).fill(6) };
  const layer = { x: 0, y: 0, w: 16, h: 12 };
  for (const flag of ['paintedLid', 'ke', 'hasClosed', 'hasFrames']) {
    assert.equal(lashHalfWidth({ ...eye, [flag]: true }, layer, assert.fail), 0);
  }
  const data = new Uint8Array(4 * layer.w * layer.h);
  data.fill(255, 0, 4 * layer.w * 3);
  data.fill(255, 4 * (6 * layer.w + 6), 4 * (6 * layer.w + 8));
  assert.equal(lashHalfWidth(eye, layer, () => data), 0);
  for (const d of [-12, -1, 0, 2, 14]) for (const close of [0, 0.4, 0.5, 0.8, 1]) {
    const original = d * (1 - (d > 0 ? 0.84 : 0.62) * close);
    assert.equal(lashOffset(d, close, 0), original);
    if (close <= 0.5) assert.equal(lashOffset(d, close, 2), original);
  }
});

test('lash core retains its slope while distant tips gather monotonically through closure', () => {
  for (const sign of [-1, 1]) {
    const offset = (r, close) => sign * lashOffset(sign * r, close, 2);
    for (let i = 0; i <= 100; i++) {
      const close = i / 100, floor = 1 - (sign > 0 ? 0.84 : 0.62) * close;
      for (let r = 0; r < 30; r += 0.125) {
        const y = offset(r, close);
        assert.ok(offset(r + 0.125, close) - y >= 0.125 * floor - 1e-12);
        assert.ok(y >= r * floor && y <= r && y - r * floor < 2);
        assert.equal(lashOffset(sign * r * 2, close, 4), sign * y * 2);
      }
    }
    const h = 1e-6;
    assert.ok(offset(h, 1) / h > 0.99999);
    for (const t of [0.5, 1]) {
      const slope = u => (offset(1, u + h) - offset(1, u)) / h;
      assert.ok(Math.abs(slope(t) - slope(t - h)) < 1e-4);
    }
  }
});

test('painted lids contain the sclera at both corners during a partial blink', () => {
  for (const side of [-1, 1]) {
    assert.equal(paintedScleraY(12, 15, 0, side, 20), 12);
    assert.ok(paintedScleraY(12, 15, 0.55, side, 20) > 15);
    assert.equal(paintedScleraY(22, 15, 0.55, side, 20), 22);
  }
  assert.equal(paintedScleraY(12, 15, 0.55, 0, 20), 15);
});

test('mask passes always clear and only draw visible members of the solo group', () => {
  const src = readFileSync(new URL('../stage/k2d/engine.js', import.meta.url), 'utf8');
  const pass = src.match(/gpu\.beginMaskPass\(\);[\s\S]*?gpu\.endMaskPass\(\);/)[0];
  function draw(soloGroup, opacity) {
    const calls = [];
    const gpu = {
      beginMaskPass: () => calls.push('begin'), endMaskPass: () => calls.push('end'),
      drawMask: (channel, mesh, tex, alpha) => calls.push([channel, alpha]),
    };
    const p = { L: { opacity }, alpha: () => 0.5 };
    runInNewContext(pass, {
      gpu, soloGroup, stage:null, drawGroupOf: d => d.p === p ? 'face' : 'body', depthEyes: true,
      pFace: p, pWhiteR: p, pWhiteL: p, pIrisR: p, pIrisL: p, eyeCovers: [p], sockets: [],
    });
    return calls;
  }
  assert.deepEqual(draw(null, 0), ['begin', 'end']);
  assert.deepEqual(draw('hair', 1), ['begin', 'end']);
  const visible = ['begin', [0, 1], [1, 0.5], [2, 0.5], [3, 0.5], [3, 0.5]];
  assert.deepEqual(draw('face'), [...visible, [4, 0.5], 'end']);
  assert.deepEqual(draw(null, 0.001), [...visible, [4, 0.0005], 'end']);
});

test('iris slopes are independent and both clear when depth lighting stops', () => {
  const src = readFileSync(new URL('../stage/k2d/webgpu_renderer.js', import.meta.url), 'utf8');
  const write = src.slice(src.indexOf('if (relightCfg.irisLens)'), src.indexOf('device.queue.writeBuffer(relightUniformBuf'));
  const u = new Float32Array(84).fill(7);
  for (const irisLens of [[0.25, -0.5, 1, 1], null, [0, 0, 1, 0], undefined]) {
    const leftSlope = [-0.25, 0.5];
    runInNewContext(write, { u, relightCfg: { irisLens, leftSlope } });
    assert.deepEqual([...u.slice(72, 75)], [7, ...(irisLens ? leftSlope : [0, 0])]);
    assert.deepEqual([...u.slice(75, 81)], [7, ...(irisLens ?? [0, 0, 0, 0]), 7]);
  }
});

test('rear trial rejects third-pass drift and requires a positive foreground response', () => {
  const src = readFileSync(new URL('./motion_light.mjs', import.meta.url), 'utf8');
  const pixel = r => ({ data: new Uint8ClampedArray([r, 0, 0, 255]) });
  const canvas = { width: 1, height: 1 };
  const parts = ['頭/前髪', '後ろ髪'].map(path => ({ L: { path, x: 0, y: 0, w: 1, h: 1, opacity: 1, form: canvas } }));
  const original = { enabled: true };
  let solo = 'body', hair = false, config = original, color, stripe;
  const tile = () => ({
    canvas, drawImage() {}, clearRect() {}, getImageData: () => pixel(color),
    putImageData: img => { stripe = img.data[0]; },
  });
  const trial = runInNewContext(src.slice(src.indexOf('function rearTrial')) + '\nrearTrial', { tile, normalDelta, lightIsolated });
  function run(same, drift, crop = () => {}) {
    let round = 0, front;
    const k = {
      VIEW: { cx: 5, cy: 6, half: 7 }, model: { size: [1, 1], surfaceVersion: 1 }, head: { HX: 0, CHIN_Y: 1, FACE_H: 1 },
      getShowHair: () => hair, setShowHair: v => { hair = v; },
      getLayerSolo: () => solo, setLayerSolo: v => { solo = v; },
      getRelightConfig: () => config, setRelightConfig: v => { config = v; },
      gpu: { setLayerSurface() { round++; front = same ? 223 : stripe; } },
      reset() {}, stepExternal() {
        assert.ok(hair && solo === 'hair');
        color = parts[0].L.opacity ? front : 128 + (round === 3 ? drift : 0);
      },
    };
    try {
      return trial(k, canvas, parts, [], () => ({}), crop);
    } finally {
      assert.equal(config, original);
      assert.equal(solo, 'body');
      assert.equal(hair, false);
      assert.deepEqual(k.VIEW, { cx: 5, cy: 6, half: 7 });
      assert.deepEqual(parts.map(p => p.L.opacity), [1, 1]);
    }
  }
  for (const same of [true, false]) {
    const result = run(same, 0);
    assert.equal(result.exposed.peak, 0);
    assert.equal(result.caster.changed, same ? 0 : 1);
    assert.equal(result.ok, !same);
    const drift = run(same, 1);
    assert.equal(drift.control.peak, 0);
    assert.equal(drift.exposed.peak, 1);
    assert.equal(drift.ok, false);
  }
  assert.throws(() => run(false, 0, () => { throw Error('crop failed'); }), /crop failed/);
});

test('iris projection preserves the frontal pose and separates surface and pupil through a turn', () => {
  const eye = { irisPx: [0, 0], lrx: 24, lry: 26, visW: 80, H: 35, group: { sx: 1, sy: 1 }, side: 1, open: 1 };
  const front = eyeProjection(eye, { sinY: 0, sinP: 0 }, 1);
  assert.equal(front.xx, 1);
  assert.equal(front.yy, 1);
  assert.equal(Math.hypot(front.xy, front.pupilX, front.pupilY, front.glintX, front.glintY), 0);
  for (const irisPx of [[12, 0], [-12, 0], [0, -4], [0, 7]]) {
    const lens = eyeProjection({ ...eye, irisPx }, { sinY: 0, sinP: 0 }, 1);
    assert.ok(irisPx[0] * lens.glintX + irisPx[1] * lens.glintY < 0);
  }
  const pose = { sinY: 0.18, sinP: -0.1 };
  const near = eyeProjection({ ...eye, side: -1 }, pose, 1);
  const far = eyeProjection({ ...eye, group: { sx: 0.84, sy: 1 } }, pose, 1);
  assert.ok(far.x > near.x && far.far > near.far);
  for (const lens of [near, far, eyeProjection({ ...eye, irisPx: [12, 4] }, pose, 1)]) {
    assert.ok(lens.pupilX < 0 && lens.glintX > 0 && lens.pupilY < 0 && lens.glintY > 0);
    assert.ok(lens.xx < 1 && lens.yy < 1 && lens.xx * lens.yy > lens.xy ** 2);
  }
  const tiny = eyeProjection(eye, pose, 0.18);
  assert.ok(tiny.detail > 0 && tiny.detail < 1 && tiny.glintX < near.glintX);
  const closed = eyeProjection({ ...eye, ke: { apert: 0 } }, pose, 1);
  assert.equal(Math.hypot(closed.detail, closed.far, closed.glintX, closed.pupilY), 0);
});

test('the pupil follows the refracted ray at the painted iris center', () => {
  for (const sign of [-1, 1]) {
    for (const pose of [[0.2, -0.1, 0, 0], [0, 0, 0.9, 0.7], [0.6, -0.5, 1, 1]]) {
      const [yaw, pitch, gx, gy] = pose.map(v => v * sign);
      const { x, y, pupilX, pupilY } = irisLens(yaw, pitch, gx, gy, 1);
      assert.ok(x * sign > 0 && y * sign > 0);
      assert.ok(pupilX * sign < 0 && pupilY * sign < 0);
      const angle = Math.atan(Math.hypot(x, y));
      const travel = 0.44 * Math.tan(Math.asin(Math.sin(angle) / 1.38));
      assert.ok(Math.abs(Math.hypot(pupilX, pupilY) - travel) < 1e-8);
      assert.ok(travel < 0.19);
    }
  }
});

test('the iris lens closes per eye and fades continuously through a squint', () => {
  const lens = aperture => irisLens(0.5, -0.4, 1, 1, aperture);
  for (const eye of [lens(0), lens(0.18), lens(0.22)]) {
    assert.equal(eye.gate, 0);
    assert.equal(Math.hypot(eye.pupilX, eye.pupilY), 0);
  }
  assert.ok(Math.abs(lens(0.42).gate - 0.5) < 1e-8);
  assert.ok(lens(0.42).x < lens(1).x && lens(0.42).y < lens(1).y);
  assert.deepEqual(lens(0.62), lens(1));
});

test('shadow order follows the stack and joins only adjacent parts of a surface', () => {
  const mid = { path: '頭/中髪' }, face = { name: '輪郭ベース' }, fringe = { path: '頭/前髪' };
  const pin = { path: '頭/ピン留め' };
  assert.deepEqual(shadowOrders([]), []);
  assert.deepEqual(shadowOrders([mid, face, fringe, pin]), [0.25, 0.5, 0.75, 1]);
  assert.deepEqual(shadowOrders([face, mid, { ...mid }, fringe, mid]), [0.25, 0.5, 0.5, 0.75, 1]);
  const hand = [{ name: 'hand_wrist_palm' }, { name: 'hand_fingers' }];
  const clothes = ['topwear_base', 'sleeve_outer_viewer_right', 'outerwear_front_plackets'];
  assert.deepEqual(shadowOrders([...clothes.map(name => ({ name })), ...hand]), [0.25, 0.5, 0.75, 1, 1]);
});

test('iris offsets use the drawn directional travel and inward foreshortening', () => {
  const eye = { key: 'R', group: { sx: 1 }, gxNeg: 8, gxPos: 6, gyUp: 4, gyDown: 6 };
  const partner = { group: { sx: 0.75 } };
  assert.deepEqual(irisOffset({ ...eye, gx: 1, gy: -0.5 }, partner), [4.5, -2]);
  assert.deepEqual(irisOffset({ ...eye, gx: -1, gy: 0.5 }, partner), [-8, 3]);
});

test('Law 9 checks both eyes against their own dimensions at any model scale', () => {
  for (const scale of [0.5, 1, 2]) {
    const size = { rw: 40 * scale, rh: 20 * scale, lw: 60 * scale, lh: 30 * scale };
    for (const [direction, r, l, travel] of [
      ['left', 'rx', 'lx', -5], ['right', 'rx', 'lx', 5],
      ['top', 'ry', 'ly', -2.5], ['down', 'ry', 'ly', 4],
    ]) {
      const offset = { rx: 0, ry: 0, lx: 0, ly: 0, [r]: travel * scale, [l]: travel * scale * 1.5 };
      assert.ok(checkIrisShift(direction, offset, size));
      assert.equal(checkIrisShift(direction, { ...offset, [l]: offset[r] }, size), false);
      for (const key of [r, l]) {
        for (const factor of [0, -1, 0.2, Infinity, NaN]) {
          assert.equal(checkIrisShift(direction, { ...offset, [key]: offset[key] * factor }, size), false);
        }
      }
      for (const key of Object.keys(size)) {
        assert.equal(checkIrisShift(direction, offset, { ...size, [key]: 0 }), false);
      }
    }
  }
});

test('Law 9 rejects weak travel on large eyes and subpixel noise on tiny eyes', () => {
  const large = { rw: 100, lw: 100, rh: 50, lh: 50 };
  assert.equal(checkIrisShift('right', { rx: 6, lx: 6, ry: 0, ly: 0 }, large), false);
  assert.equal(checkIrisShift('top', { rx: 0, lx: 0, ry: -3.6, ly: -3.6 }, large), false);
  assert.equal(checkIrisShift('right', { rx: 0.3, lx: 0.3, ry: 0, ly: 0 }, { rw: 2, lw: 2, rh: 1, lh: 1 }), false);
});

test('narrow eyes keep enough inward travel without crossing the other eye', () => {
  for (const width of [35, 38]) assert.ok(inwardTravel(width, 0, 7) * 0.78 > 5);
  for (let width = 8; width <= 160; width++) {
    const travel = inwardTravel(width, 15, 12);
    assert.ok(travel <= width * 0.22 && travel < 12);
    if (width >= 64) assert.equal(travel, Math.min(width * 0.22, Math.max(width * 0.17, 15 * 0.62), 12 * 0.86));
  }
});

test('inner hair follows the jaw under roll without pinning the ends', () => {
  for (const scale of [0.5, 1, 2]) {
    const weight = (x, y) => jawAttachment(40 + x * scale, 80 + y * scale, 40, 80, 100 * scale, 250 * scale);
    assert.ok(weight(-40, 0) > 0.9);
    assert.equal(weight(-40, 0), weight(40, 0));
    assert.equal(weight(100, 0), 0);
    assert.equal(weight(0, 50), 0);
    for (let i = -15; i < 60; i++) assert.ok(weight(0, i + 1) <= weight(0, i));
  }
});

test('K2D ranges are integral and constrained to the view', () => {
  for (let off = -2; off <= 8; off++) {
    for (const len of [0, 1, 2, 6, 7, 1.5, 2 ** 53]) {
      const input = bundle(off, len);
      if (off >= 0 && len > 0 && Number.isInteger(len) && off + len <= 6) {
        const b = parseK2DBundle(input);
        assert.equal(b.bytes.length - b.payloadBase, 6);
      } else assert.throws(() => parseK2DBundle(input), /texture range/);
    }
  }
  const b = bundle(0, 6);
  for (let i = 0; i < b.length; i++) assert.throws(() => parseK2DBundle(b.subarray(0, i)));
});

const skeletonFixture = path => readFileSync(new URL('../packages/k2d/testdata/skeleton/' + path, import.meta.url));

function framed(header, payload = [], magic = 'K2D2') {
  const meta = Buffer.from(header);
  const data = Buffer.concat([Buffer.from(magic), Buffer.alloc(4), meta, Buffer.from(payload)]);
  data.writeUInt32LE(meta.length, 4);
  return data;
}

const pairedBundle = () => framed(skeletonFixture('header/paired.json'), skeletonFixture('bytes/payload.bin'));

test('K2D1 stays synchronous and rejects skeleton ownership even when null', () => {
  const raw = bundle(0, 6);
  assert.equal(parseK2DBundle(raw).bytes, raw);
  assert.throws(() => parseK2DBundle(pairedBundle()), /Invalid K2D1/);
  for (const value of ['null','{}']) {
    const header = '{"layers":[],"skeleton":' + value + '}';
    assert.throws(() => parseK2DBundle(framed(header, [], 'K2D1')), /cannot carry skeleton/);
  }
});

test('K2D2 uses only the supplied view and projects relocated blocks identically', async () => {
  const raw = pairedBundle(), padded = Buffer.concat([Buffer.alloc(7), raw, Buffer.alloc(9)]);
  const view = new DataView(padded.buffer, padded.byteOffset + 7, raw.length);
  assert.ok(isK2D2Magic(view));
  assert.ok(isK2D2Magic(Uint8Array.from(raw).buffer));
  assert.ok(!isK2D2Magic(view.buffer.slice(view.byteOffset, view.byteOffset + 3)));
  const bundle = await parseK2D2Bundle(view);
  assert.equal(bundle.bytes.length, raw.length);
  assert.equal(bundle.payloadBase, raw.length - 4780);
  assert.equal(bundle.payloadSize, 4780);
  assert.equal(bundle.model, null);
  assert.equal(bundle.magic, 'K2D2');
  assert.equal(bundle.canonical.length, 1335);
  assert.ok(skeletonFixture('canonical.json').equals(bundle.canonical));
  assert.equal(bundle.sha256, 'f2dadbff3f144326072500ffaa65bcc1f217deec132f380f9ebc4e1e6b27ecc4');
  assert.deepEqual(bundle.skeleton.drawOrder, ['z','a']);
  assert.deepEqual(bundle.skeleton.slices, ['a','z']);
  assert.ok(!Object.hasOwn(bundle.skeleton.bindings[0].weights, 'off'));
  assert.equal(bundle.blocks.size, 4);
  assert.ok(skeletonFixture('bytes/weight.bin').equals(bundle.blocks.get('w')));
  assert.match(bundle.receipts.input, /^[0-9a-f]{64}$/);
  const moved = framed(skeletonFixture('header/moved.json'), skeletonFixture('bytes/moved.bin'));
  assert.equal((await parseK2D2Bundle(moved)).sha256, bundle.sha256);
});

test('K2D2 rejects short frames, wrong magic and invalid little-endian lengths', async () => {
  const frame = framed('{}');
  for (let i = 0; i < 8; i++) await assert.rejects(parseK2D2Bundle(frame.subarray(0,i)), { code: 'length' });
  await assert.rejects(parseK2D2Bundle(bundle(0,6)), { code: 'magic' });
  for (const length of [0, 3, 0xffffffff]) {
    frame.writeUInt32LE(length, 4);
    await assert.rejects(parseK2D2Bundle(frame), { code: 'length' });
  }
});

test('K2D2 rejects ambiguous raw JSON before interpreting fields', async () => {
  await assert.rejects(parseK2D2Bundle(framed('\ufeff{}')), { code: 'bom' });
  for (const s of ['{"a":1,"\\u0061":2}', '{"😀":0,"\\ud83d\\ude00":0}', '"\\ud800"', '"\\udfff"',
    '"\n"', '"\\q"', '{}x', '01', '1.', '+1', [34,0xc0,0xaf,34], [34,0xed,0xa0,0x80,34]]) {
    await assert.rejects(parseK2D2Bundle(framed(s)), { name: 'SyntaxError', code: 'json' });
  }
});

test('K2D2 integer slots reject float, negative zero and lossy lexemes', async () => {
  const empty = skeletonFixture('header/empty.json').toString();
  for (const raw of ['-0','1.0','1e0','1e-400','9007199254740991.1','9007199254740993']) {
    const input = empty.replace('"w":1', '"w":' + raw);
    await assert.rejects(parseK2D2Bundle(framed(input)), { code: 'integer' });
  }
});

test('K2D2 validates ownership, physical coverage and actual payload bytes', async () => {
  await assert.rejects(parseK2D2Bundle(framed('{"magic":"K2D2","payloadSize":0}')), { code: 'missing' });
  const empty = skeletonFixture('header/empty.json').toString();
  for (const key of ['lowerRig','limbs','heldGrip','form','strand']) {
    await assert.rejects(parseK2D2Bundle(framed('{"' + key + '":null,' + empty.slice(1))), { code: 'unknown' });
  }
  const raw = pairedBundle();
  raw[raw.length-1] ^= 1;
  await assert.rejects(parseK2D2Bundle(raw), { code: 'digest' });
  for (const name of ['overlap','mid-gap','trailer']) {
    const meta = skeletonFixture('header/' + name + '.json');
    const payload = skeletonFixture(name === 'trailer' ? 'bytes/tail.bin' : 'bytes/payload.bin');
    await assert.rejects(parseK2D2Bundle(framed(meta, payload)), { code: 'range' });
  }
});

test('skeleton limits count decoded UTF-8 bytes, values and containers', async () => {
  assert.ok(Object.isFrozen(SKELETON_JSON_LIMITS));
  assert.deepEqual(SKELETON_JSON_LIMITS, {
    maxBytes: 4194304, maxDepth: 64, maxStringBytes: 1048576, maxElements: 200000, maxObjectKeys: 10000,
  });
  for (const [key, n, text] of [
    ['maxBytes', 5, '"雪"'], ['maxDepth', 64, '['.repeat(64) + ']'.repeat(64)],
    ['maxStringBytes', 4, '{"\\ud83d\\ude00":0}'], ['maxStringBytes', 3, '"雪"'],
    ['maxStringBytes', 4, '"a\\u96ea"'], ['maxObjectKeys', 2, '{"a":0,"b":{"a":1,"b":2}}'],
    ['maxElements', 6, '{"k":[null,true,1,"v"]}'],
  ]) {
    const input = Buffer.from(text);
    await canonicalizeSkeletonJson(input, { [key]: n });
    await assert.rejects(canonicalizeSkeletonJson(input, { [key]: n-1 }), { code: 'json' });
  }
  const meta = skeletonFixture('header/empty.json');
  await parseK2D2Bundle(framed(meta), { maxBytes: meta.length });
  await assert.rejects(parseK2D2Bundle(framed(meta), { maxBytes: meta.length - 1 }), { code: 'json' });
  await assert.rejects(canonicalizeSkeletonJson(Buffer.from('['.repeat(65) + ']'.repeat(65))), { code: 'json' });
  const keys = Array.from({ length: 10001 }, (_, i) => '"' + i + '":0');
  await canonicalizeSkeletonJson(Buffer.from('{' + keys.slice(1).join(',') + '}'));
  await assert.rejects(canonicalizeSkeletonJson(Buffer.from('{' + keys.join(',') + '}')), { code: 'json' });
});

test('P0 corpus matches SHA-256, canonical bytes and first rejection across all transports', async () => {
  const manifest = JSON.parse(skeletonFixture('manifest.json'));
  const reference = skeletonFixture('canonical.json');
  let total = 0, identical = 0;
  for (const kind of ['jcs','ir','header']) for (const row of manifest[kind]) {
    const raw = skeletonFixture(row.path);
    const result = kind === 'jcs' ? canonicalizeSkeletonJson(raw)
      : kind === 'ir' ? projectSkeletonIr(raw, new Map(Object.entries(row.blocks).map(([k,p]) => [k,skeletonFixture(p)])))
      : projectSkeletonK2dHeader(raw, skeletonFixture(row.payload));
    if (!row.ok) await assert.rejects(result, { name: 'SyntaxError', code: row.reject_code }, row.path);
    else {
      const { canonical, sha256 } = await result;
      assert.equal(sha256, row.canonical_sha256, row.path);
      if (sha256 === manifest.canonical.sha256) {
        assert.ok(reference.equals(canonical), row.path);
        identical++;
      }
    }
    total++;
  }
  assert.deepEqual([total, identical], [126,5]);
});


const testAxes = { axes:{ u:[0,-1], s:[1,0] } };
const tick120 = 1/120;
function playable() {
  const doc = JSON.parse(skeletonFixture('header/paired.json')), bytes = skeletonFixture('bytes/payload.bin');
  const { off,len,sha256 } = doc.surface[0];
  delete doc.surface;
  const layer = { name:'', x:-1, y:0, w:8, h:8, mime:'image/png', off,len,sha256, bustTarget:true, dressHem:false };
  const block = i => ({ off:bytes.length+len*i,len,sha256 });
  const a = { ...layer, slice:'a', id:0, ir:{domain:'hair'}, surface:{ form:block(0), strand:block(1) } };
  const z = { ...layer, ...block(2), slice:'z', id:1, ir:{domain:'skin'}, surface:{ form:block(3), finish:'matte' } };
  const payload = Buffer.concat([bytes,...Array(4).fill(bytes.subarray(off,off+len))]);
  Object.assign(doc.skeleton,testAxes);
  Object.assign(doc,{ layers:[a,z], surfaceVersion:1, stage:{nested:{axes:null}}, payloadSize:payload.length });
  return { doc, payload };
}

test('playable blocks share one payload partition and leave the P0 digest unchanged', async () => {
  const {doc,payload} = playable(), raw = framed(JSON.stringify(doc),payload);
  const b = await parseK2D2Bundle(raw);
  const paired = JSON.parse(skeletonFixture('header/paired.json'));
  Object.assign(paired.skeleton,testAxes);
  const reference = await projectSkeletonK2dHeader(Buffer.from(JSON.stringify(paired)),skeletonFixture('bytes/payload.bin'));
  assert.equal(b.sha256,reference.sha256);
  assert.deepEqual(b.layers.map(l => l.slice),['z','a']);
  assert.deepEqual(b.stage,doc.stage);
  assert.equal(b.surfaceVersion,1);
  assert.equal(b.model,null);
  assert.equal(b.blocks.size,3);
  assert.equal(b.bytes[b.payloadBase+b.layers[0].off],payload[b.layers[0].off]);
  assert.equal(skeletonStage(b).model.layers,b.layers);
  for (const slot of [doc.layers[1],doc.layers[0].surface.strand,doc.layers[1].surface.form]) {
    const changed = raw.slice();
    changed[b.payloadBase+slot.off] ^= 1;
    await assert.rejects(parseK2D2Bundle(changed),{code:'digest'});
  }
  doc.layers[0].off = doc.skeleton.bindings[0].weights.off;
  await assert.rejects(parseK2D2Bundle(framed(JSON.stringify(doc),payload)),{code:'range'});
});

test('skeleton axes retain their scales in the digest and normalize only for playback', async () => {
  const {skeleton} = JSON.parse(skeletonFixture('header/empty.json'));
  const project = axes => projectSkeletonIr(Buffer.from(JSON.stringify({skeleton:{...skeleton,axes}})),new Map());
  assert.equal(Object.hasOwn((await project()).skeleton,'axes'),false);
  const base = await project({u:[1,0],s:[0,1.5]});
  for (const axes of [{u:[2,0],s:[0,1.5]},{u:[1e200,0],s:[0,1e-200]}]) {
    const result = await project(axes);
    assert.notEqual(result.sha256,base.sha256);
    assert.deepEqual(result.skeleton.axes,axes);
    const {U,S} = validatePlayableSkeleton(result.skeleton);
    assert.deepEqual([U,S],[[1,0],[0,1]]);
  }
});

test('axis shape precedes direction checks in projection and playback', async () => {
  const raw = skeletonFixture('header/empty.json').toString();
  for (const [value,code] of [
    ...['null','[]','[1,2]','42','{}','{"u":[1,0]}','{"u":[1,0],"s":[0,1],"z":1}',
      '{"u":[1,0],"z":1}','{"u":[1,0],"s":[1,1e-8]}'].map(v => [v,'axes']),
    ['{"u":[0,0],"s":[0,1]}','direction'], ['{"u":[1.5e308,1.5e308],"s":[0,1]}','direction'],
    ['{"u":[1e309,0],"s":[0,1]}','number'], ['{"u":[1],"s":[0,1]}','vector'],
  ]) {
    const header = raw.replace('"version":','"axes":'+value+',"version":');
    await assert.rejects(parseK2D2Bundle(framed(header)),{code});
    assert.throws(() => validatePlayableSkeleton({...testRig(),axes:JSON.parse(value)}),{code});
  }
});

test('playable metadata rejects aliases, old drivers, nulls and untyped surfaces', async () => {
  const {doc,payload} = playable();
  const invalid = raw => assert.rejects(parseK2D2Bundle(framed(raw,payload)),SyntaxError);
  for (const change of [
    d => d.surface = [], d => d.layers = null, d => d.surfaceVersion = null, d => d.stage = null,
    d => delete d.layers, d => delete d.surfaceVersion, d => d.surfaceVersion = 2,
    d => d.layers[0].limbSide = 1, d => d.layers[0].id = -1, d => d.layers[0].bustTarget = 'yes',
    d => d.layers[0].opacity = 1.1, d => d.layers[0].slice = 'z', d => d.layers[1].slice = 'x',
    d => delete d.layers[0].ir.domain, d => delete d.layers[1].surface, d => delete d.layers[1].surface.form,
    d => d.layers[0].surface.extra = 1, d => d.layers[0].ir.domain = 'fabric', d => delete d.layers[0].surface.strand,
    d => d.skeleton.axes.s = [0,2], d => d.stage.blob = d.layers[0].surface.form,
  ]) {
    const copy = structuredClone(doc);
    change(copy);
    await invalid(JSON.stringify(copy));
  }
  await invalid(JSON.stringify(doc).replace('"surfaceVersion":1','"surfaceVersion":1.0'));
  for (const key of ['lowerRig','limbs','heldGrip','lower_sha256','bodyProfile']) {
    const escaped = '\\u00'+key.charCodeAt(0).toString(16)+key.slice(1);
    await invalid(JSON.stringify(doc).replace('"stage":{','"stage":{"'+escaped+'":null,'));
  }
  const bare = JSON.parse(skeletonFixture('header/empty.json'));
  for (const v of ['null','{"u":[1,0],"s":[0,1]}','{"u":[1e309,0],"s":[0,1]}']) {
    const raw = JSON.stringify(bare).replace('{','{"stage":{"axes":'+v+'},');
    await assert.rejects(parseK2D2Bundle(framed(raw)),{code:'stage'});
  }
  Object.assign(bare.skeleton,testAxes);
  bare.layers = [];
  assert.equal((await parseK2D2Bundle(framed(JSON.stringify(bare)))).surfaceVersion,null);
});

function testRig(contacts = []) {
  const joint = (id,parent,x,y,dx,dy) => ({id,parent,rest:[x/400,y/400],local:[dx/400,dy/400,0]});
  return { canvas:{w:400,h:400}, bones:[joint('pelvis',null,100,100,100,100),
    joint('knee','pelvis',200,100,100,0),joint('foot','knee',300,100,100,0),
    joint('toe','foot',310,100,10,0),joint('chest','pelvis',100,60,0,-40),
    joint('neck','chest',100,40,0,-20)],
    chains:[{id:'leg',root:'pelvis',mid:'knee',end:'foot',sigma:1,foldPole:[0,-1]}], contacts };
}
const lock = (link, target, id=link) => ({id,link,local:[0,0],state:'anchored',target});
const nearValue = (x,y,eps=1e-8) => assert.ok(Math.abs(x-y)<=eps, x+' vs '+y);

test('K2D2 rejects duplicate layer IDs and oversized dimensions before image or canvas access', async () => {
  for (const patch of [{id:1}, {w:16385}, {h:16385}, {w:16384,h:16385}]) {
    const {doc,payload} = playable();
    Object.assign(doc.layers[0],patch);
    const bundleBytes = framed(JSON.stringify(doc),payload);
    await assert.rejects(createK2DEngine(null,{query:new URLSearchParams(),bundleBytes}), /layer (id|dimensions)/);
  }
});

test('hidden mouth sources require a draw slot and active texture references', () => {
  const {doc} = playable(), l = doc.layers[0];
  doc.stage = { p2lMouth:{meshes:[{tex:'lip',nv:3,rest:btoa('a'.repeat(24)),uv:btoa('b'.repeat(24)),idx:btoa('abcdef')}]} };
  Object.assign(l,{name:'lip',hidden:true});
  assert.throws(() => skeletonStage(doc),/mouth/);
  l.path = '頭/顔/口P2L';
  assert.ok(skeletonStage(doc));
  l.opacity = 0;
  assert.throws(() => skeletonStage(doc),/mouth/);
});

function capture() {
  const calls = [];
  let offset;
  const device = {
    beginFrame(view) { offset = 0; calls.push(view); },
    uploadPos(m) { m.dynOffset = offset; offset += m.pos.byteLength; },
    drawMesh(m,tex,alpha,options) { calls.push({ m,tex,alpha,options }); },
    makeLayer(fn) { fn(); }, garmentStrength:() => 1, endFrame() { calls.push('end'); },
  };
  return Object.assign(skeletonRecorder(device), { calls });
}

test('layers seal two position versions of the same lash without re-running either closure', () => {
  const {gpu,commit,calls} = capture(), mesh = { count:3,pos:new Float32Array(6),uvBuf:{} };
  let invoked = 0;
  gpu.beginFrame([1,2]);
  for (const alpha of [0.003,0.4,1]) gpu.makeLayer(() => {
    mesh.pos.fill(++invoked);
    gpu.uploadPos(mesh);
    gpu.drawMesh(mesh,{},1);
  },null,null,alpha);
  assert.equal(invoked,2);
  assert.equal(calls.length,0);
  gpu.endFrame();
  commit(false);
  assert.equal(invoked,2);
  assert.deepEqual(calls.slice(1,3).map(({m}) => [m.pos[0],m.dynOffset]),[[1,0],[2,24]]);
  assert.equal(calls[1].m.uvBuf,mesh.uvBuf);
});

test('the frame snapshots tint, eye ray, lens and view while preserving texture identity', () => {
  const {gpu,commit,calls} = capture(), tex = {}, m = {count:3,pos:new Float32Array(6)};
  const tint = new Float32Array([1,0,0,1]), lens = {detail:1}, view = [4,5];
  gpu.beginFrame(view);
  gpu.uploadPos(m);
  const eyeSurface = {lens,side:-1};
  gpu.drawMesh(m,tex,1,{ tint,eyeSurface,irisRay:lens });
  tint[0] = view[0] = lens.detail = 0;
  eyeSurface.side = 1;
  gpu.drawMesh(m,tex,1,{tint,eyeSurface});
  commit(false);
  assert.equal(calls[1].tex,tex);
  assert.equal(calls[1].m,calls[2].m);
  const opt = calls[1].options;
  assert.deepEqual([opt.eyeSurface.side,calls[2].options.eyeSurface.side],[-1,1]);
  assert.deepEqual([calls[0][0],opt.tint[0],opt.irisRay.detail,opt.eyeSurface.lens.detail,calls[2].options.tint[0]],[4,1,1,1,0]);
});

test('capacity refusal precedes beginFrame including composites, outline positions and textile slopes', () => {
  for (const kind of ['composite','outline','cloth']) {
    const {gpu,commit,calls} = capture();
    const m = {count:6,nv:4,columns:2,pos:new Float32Array(kind === 'composite' ? 8 : 4194300)};
    gpu.beginFrame([],true);
    gpu.uploadPos(m);
    if (kind === 'composite') {
      for (let i=0;i<4096;i++) gpu.drawMesh(m,{},1);
      gpu.makeLayer(() => {});
    } else if (kind === 'outline') gpu.drawFaceOutline([],1,1,0,1,[0,0,1,1]);
    else {
      gpu.beginGbufPass(1);
      gpu.drawGbufMesh(m,{},[],[],{clothRole:1});
      gpu.endGbufPass();
    }
    assert.throws(() => commit(false),RangeError);
    assert.equal(calls.length,0);
  }
});

test('bound grids use registered rest once and source winding on reflected frames', async () => {
  const {doc,payload} = playable();
  doc.skeleton.reg = [-1,0,10,0,1,0];
  const stage = skeletonStage(await parseK2D2Bundle(framed(JSON.stringify(doc),payload)));
  const l = stage.model.layers[0], gpu = { makeMesh:(pos,uv,idx) => ({pos,uv,idx}) };
  const p = stage.bind(gpu,l,stage.bindings.get(l.slice)), m = p.mesh;
  p.deformMesh(m);
  stage.finish(p,0);
  assert.deepEqual([...m.idx.slice(0,6)],[0,1,9,1,10,9]);
  assert.deepEqual([m.columns,m.n,m.pos[0],m.pos[1]],[9,81,10-l.x,l.y]);
  m.pos[2] += 2;
  assert.throws(() => stage.finish(p,0),/Inverted/);
});

test('cloth bench forces the free parent track even with secondary motion off', () => {
  const layer = {id:1,x:0,y:0,w:10,h:10,ir:{role:1}};
  const weights = new Uint8Array(32);
  for (let i=0; i<4; i++) { weights[8*i] = i%2; weights[8*i+4] = 255; }
  const stage = skeletonStage({layers:[layer],skeleton:{...testRig([lock('foot')]),bindings:[]},
    blocks:new Map([['w',weights]])});
  const p = stage.bind({makeMesh:(pos,uv,idx) => ({pos,uv,idx})},layer,
    {grid:{nx:1,ny:1},palette:['foot','chest'],weights:{id:'w'}});
  for (const clothPulse of [2,0]) {
    stage.step(tick120,{breath:0,clothPulse,secondary:false});
    p.deformMesh(p.mesh);
    assert.deepEqual([...p.mesh.pos],[0,0,10+clothPulse,0,0,10,10+clothPulse,10]);
  }
});

test('skipped frames seal the same positions and issue no renderer calls', () => {
  const record = skip => {
    const rec = capture(), mesh = {count:3,pos:new Float32Array(6)};
    rec.gpu.beginFrame([0,1]);
    rec.gpu.makeLayer(() => {
      mesh.pos[0] = 12;
      rec.gpu.uploadPos(mesh);
      rec.gpu.drawMesh(mesh,{},1);
    });
    rec.gpu.endFrame();
    rec.commit(skip);
    assert.equal(rec.calls.length,skip ? 0 : 3);
    assert.equal(rec.frame.skipped,Number(skip));
    return rec.frame.versions[0].pos;
  };
  assert.deepEqual(record(true),record(false));
});

test('director skip steps reach the player separately and legacy playback keeps its cadence', () => {
  const src = readFileSync(new URL('../stage/modules/stage_app.js', import.meta.url),'utf8');
  const dispatch = src.match(/if \(doDraw\) \{ player.draw\(\);[^}]*\}\s*else if \([^)]+\) player.draw\(false\);/)[0];
  const raf = src.match(/stepDirector\(rawDt,[^;]+;\s*dragPhys.useFrameDelta = false;\s*player.draw\(\);/)[0];
  for (const skeletal of [false,true]) {
    const events = [], player = Object.assign(Object.create(K2DStagePlayer.prototype), {
      _timeMs:0,_pendingDt:0,_params:{},_syncCanvasAndView() {},
      k2d:{ getSkeletonDebug:skeletal, stepExternal(dt,t,p,draw) { events.push([dt,draw,p.skeleton]); } },
    });
    for (const doDraw of [false,false,true]) {
      player.update(tick120);
      if (!events.length) player.setLimbDrive({skeleton:{breath:0}});
      runInNewContext(dispatch,{player,skeletal,doDraw,dt:tick120,t:0,paintMotes() {}});
    }
    assert.deepEqual(events,skeletal ? [[tick120,false,{breath:0}],[tick120,false,undefined],[tick120,true,undefined]] : [[3*tick120,true,{breath:0}]]);
    events.length = 0;
    runInNewContext(raf,{rawDt:tick120,dragPhys:{},player,stepDirector(dt,override,doDraw) {
      player.update(dt);
      player.setLimbDrive({skeleton:{breath:-0.25,drag:[3,4]}});
      runInNewContext(dispatch,{player,skeletal,doDraw});
    }});
    assert.deepEqual(events,[[tick120,true,{breath:-0.25,drag:[3,4]}]]);
  }
});

test('local hair follows a common translation once with signed gravity about the pin', () => {
  const run = g => {
    const stage = skeletonStage({layers:[],skeleton:{...testRig(),bindings:[]},blocks:new Map()});
    const L = {x:0,y:0,w:20,h:40,runtime:{domain:'hair',attach:{}}};
    const p = { L, mesh:{pos:new Float32Array([10,0,10,40])}, deform:(x,y,o) => { o[0]=x; o[1]=y; } };
    for (let i=0; i<60; i++) stage.step(1/60,{drag:[10-4*g,0],gravity:[g,0],breath:0});
    stage.finish(p,1/60);
    return [...p.mesh.pos];
  };
  assert.deepEqual(run(0),[20,0,20,40]);
  const a = run(1), b = run(-1);
  assert.deepEqual(a.slice(0,2),[20,0]);
  assert.ok(a[2]>20 && b[2]<20);
  nearValue(a[2]+b[2],40,1e-5);
});

test('world wind and impulse enter the rotated chest frame once', () => {
  const skeleton = {...testRig(),bindings:[],reg:[0,-1,0,1,0,0]};
  const stage = skeletonStage({layers:[],skeleton}), calls = [];
  const phys = { setWind:(...v) => calls.push(v), injectImpulse:(...v) => calls.push(v) };
  const update = stage.adapt(phys);
  phys.setWind(3,4);
  update(); update();
  phys.injectImpulse(-6,7,8);
  assert.deepEqual(calls,[[4,-3],[4,-3],[7,6,8]]);
  assert.deepEqual(phys.getWind(),[3,4]);
});

test('rigid quarter turns have zero fabric strain and a pinned skirt cannot lift', () => {
  const mesh = { rest:[0,0,10,0,0,10,10,10], pos:[30,20,30,30,20,20,20,30],
    nv:4, columns:2, materialBasis:[0,-1,1,0] };
  const slopes = new Float32Array(8);
  clothFlex(mesh,slopes,0);
  assert.ok(slopes.every(v => v === 0));
  const drape = garmentMotion(), before = mesh.pos.slice();
  drape.step(1/60,0,0,1,1);
  drape.step(1/60,17,1,1,1);
  drape.apply(mesh,{x:0,y:0,w:10,h:14,name:''},1,{},[1,1,0,1]);
  assert.deepEqual(mesh.pos.slice(4,6),before.slice(4,6));
  assert.notDeepEqual(mesh.pos.slice(6),before.slice(6));
});

test('signed breath overrides the director and zero body gain leaves local head articulation', () => {
  const director = createActingDirector(), h = rig(), out = [];
  for (const breath of [0,false,-0.25]) {
    const act = director.step(1/60,900,{breath});
    assert.deepEqual([act.breath,act.rebound],[Number(breath),0]);
  }
  assert.notEqual(director.step(1/60,900,{}).breath,0);
  h.updateHeadPose(20,10,8,true,900,1/60,{bodyX:1,bodyZ:1,bodyY:1,bodyLean:1,roll:8},0,{offset:[0,0],angle:0});
  h.bodyT(120,390,out);
  assert.deepEqual(out,[120,390]);
  assert.ok(h.pose.sinY !== 0);
  assert.equal(h.body.roll,0);
});

test('K2D1 uses the native renderer directly and K2D2 frame-external calls stay live', () => {
  const src = readFileSync(new URL('../stage/k2d/engine.js',import.meta.url),'utf8');
  const setup = src.match(/const recorder = stage && skeletonRecorder[^;]+;\s*const gpu = [^;]+;/)[0];
  const calls = [], device = {uploadPos:m => calls.push(m)};
  const native = runInNewContext(setup+' gpu',{stage:null,device});
  assert.equal(native,device);
  const mesh = {};
  skeletonRecorder(device).gpu.uploadPos(mesh);
  assert.equal(calls[0],mesh);
});

test('playability enforces signed depth, authoritative FK and a nonsingular basis', () => {
  const spec = testRig();
  for (const bad of [{z0:-0.01},{zmin:0.1},{z0:0.01,zmin:0.1},{rootZ:0.1},{s:0.1},{foldPole:[0,0]}])
    assert.throws(() => validatePlayableSkeleton({...spec,chains:[{...spec.chains[0],...bad}]}));
  assert.throws(() => validatePlayableSkeleton(spec,testAxes),{code:'stage'});
  assert.throws(() => validatePlayableSkeleton({...spec,reg:[1,1,0,2,2,0]}));
  spec.bones[1].rest[0] += 0.00011;
  assert.throws(() => validatePlayableSkeleton(spec),{code:'rest'});
  const sparse = testRig();
  sparse.bones.pop();
  assert.throws(() => validatePlayableSkeleton(sparse),{code:'axes'});
  assert.deepEqual(validatePlayableSkeleton({...sparse,...testAxes}).U,[0,-1]);
  assert.throws(() => createSkeletonSolver(testRig([lock('foot',[0,0])])),{code:'static_anchor'});
});

test('equal-depth elimination preserves both spatial lengths including one-sided extension', () => {
  const chain = (x,extra) => solveChain([0,0],[x,0],{a:100,b:100,...extra});
  const {K,z} = chain(160);
  assert.deepEqual(K,[80,0]);
  assert.equal(z,60);
  assert.equal(chain(160,{sigma:-1}).z,-60);
  assert.throws(() => chain(200.001));
  assert.throws(() => chain(19,{b:80}));
  assert.throws(() => chain(160,{zmin:61}));
  nearValue(chain(199.99).z,0.9999875);
  const solver = createSkeletonSolver(testRig());
  const frame = solver.step(tick120,{breath:0,localRad:{knee:0.02}});
  assert.ok(frame.bones.get('knee').branch.z > 0);
  assert.ok(frame.bones.get('foot').p[0] < 300);
  const held = createSkeletonSolver(testRig([lock('foot')]));
  const rotations = [37,90].map(deg => {
    const a = Math.cos(deg*Math.PI/180), b = Math.sin(deg*Math.PI/180);
    const rotated = createSkeletonSolver({...testRig([lock('foot')]),reg:[a,-b,0,b,a,0]});
    return () => {
      const {bones} = rotated.step(tick120,{breath:0,drag:[5*a,5*b]});
      const [x,y] = bones.get('knee').p;
      return [a*x+b*y,a*y-b*x];
    };
  });
  for (let i=0; i<120; i++) {
    const f = held.step(tick120,{breath:0,drag:[5,0]});
    assert.deepEqual(f.bones.get('foot').p,[300,100]);
    assert.ok(f.q[0] >= 0 && f.q[0] <= 5+1e-8);
    for (const advance of rotations) advance().forEach((v,j) => nearValue(v,f.bones.get('knee').p[j],1e-5));
  }
  nearValue(held.state.q[0],5);
  assert.equal(held.stats.fallbacks,0);
});

test('folded chains use the signed pole and reject impossible or zero projected segments', () => {
  const solve = (x,opts={}) => solveChain([0,0],[x,0],{a:100,b:100,pole:[0,1],s:60,...opts});
  assert.deepEqual(solve(0).K,[0,60]);
  nearValue(solve(1e-6).K[1],60);
  for (const bad of [{pole:[0,0]},{b:99},{s:0}]) assert.throws(() => solve(0,bad));
  const rig = testRig([lock('pelvis')]);
  rig.bones[1].local = [0,-0.2,0]; rig.bones[1].rest = [0.25,0.05];
  rig.bones[2].local = [0,0.2,0]; rig.bones[2].rest = [0.25,0.25];
  rig.bones[3].rest = [0.275,0.25];
  Object.assign(rig.chains[0],{s:0.2,z0:0.15});
  const solver = createSkeletonSolver(rig);
  const pose = solver.step(tick120,{localRad:{knee:-0.01}});
  assert.equal(solver.stats.fallbacks,0);
  assert.ok(pose.bones.get('knee').p[1] < 100);
  assert.deepEqual(pose.bones.get('pelvis').p,[100,100]);
});

test('skin maps each projected segment once and keeps transverse width and rigid child length', () => {
  const bend = Math.acos(0.28), q = [0,0,0,bend,0,0,0,0];
  const solver = createSkeletonSolver(testRig());
  const {bones} = createSkeletonSolver(testRig(),{initialQ:q}).state;
  const rest = new Float32Array([100,110,200,110,300,110,310,110]);
  const weights = Uint8Array.from([0,0,1,2].flatMap(i => [i,0,0,0,255,0,0,0]));
  const skin = (pose,w=weights) => skinMeshVertices(rest,w,['knee','foot','toe'],pose);
  assert.deepEqual(skin(solver.state.bones),rest);
  assert.deepEqual([...skin(bones)],[100,110,180,110,260,110,270,110]);
  const mixed = Uint8Array.from([0,1,0,0,128,127,0,0]);
  const xy = skinMeshVertices([310,110],mixed,['foot','toe'],bones);
  nearValue(xy[0],(268*128+270*127)/255,0.00002);
  assert.equal(xy[1],110);
  assert.throws(() => skin(bones,weights.slice(1)));
  assert.deepEqual(SKELETON_MESH_LAYOUT,{version:1,order:'row-major',diagonal:'original'});
});

test('signed areas use the final float mesh and registration winding', () => {
  const rest = [0,0,1,0,1,0.1], t = [0,1,2], a = Math.PI/18;
  const check = (x,y,hand) => checkSignedAreaFloat32(rest,new Float32Array([0,0,x,y,1,0.1]),t,hand);
  assert.ok(check(1,0));
  assert.ok(!check(Math.cos(a),Math.sin(a)));
  assert.ok(!check(0,0));
  assert.ok(check(-1,0,-1));
  assert.equal(validatePlayableSkeleton({...testRig(),reg:[-1,0,400,0,1,0]}).handedness,-1);
});

test('hard bounds reject infeasible equalities and a zero-acceleration moving start', () => {
  const initialQ = [0.01,0,0,0,0,0,0,0];
  const solver = createSkeletonSolver(testRig(),{initialQ,limits:[{min:0,vmax:100,amax:2000}]});
  solver.step(tick120,{contacts:[lock('pelvis',[99.96/400,0.25])],cursor:7});
  assert.equal(solver.stats.rejected,2);
  assert.equal(solver.state.cursor,0);
  assert.deepEqual(solver.state.q,initialQ);
  const bounded = createSkeletonSolver(testRig(),{initialQ,limits:[{min:0,vmax:100,amax:2000}]});
  assert.equal(bounded.step(tick120,{drag:[-0.04,0],breath:0}).q[0],0);
  assert.throws(() => createSkeletonSolver(testRig(),{initialQ,limits:[{min:0}],constraints:q => [q[0]+0.04]}));
  assert.throws(() => createSkeletonSolver(testRig(),{initialV:initialQ,limits:[{amax:0}]}));
  assert.throws(() => createSkeletonSolver(testRig(),{initialV:initialQ,limits:[{amax:0.01}]}),{code:'brake'});
});

test('failed captures consume certified braking states one by one and roll back event and filter', () => {
  const solver = createSkeletonSolver(testRig(),{limits:[{amax:120,vmax:100}]});
  const before = solver.step(6*tick120,{drag:[50,0],cursor:3,rng:42,w:0.4});
  nearValue(before.v[0],6);
  for (let k=1; k<=7; k++) {
    const frame = solver.step(tick120,{contacts:[lock('neck',[0,0])],cursor:8,rng:99,w:-1});
    nearValue(frame.v[0],Math.max(6-k,0));
    assert.equal(frame.cursor,3);
    assert.equal(frame.rng,42);
    assert.deepEqual(frame.contacts,[]);
    assert.deepEqual(frame.filter,before.filter);
  }
  assert.equal(solver.stats.suffixLen,0);
  assert.equal(solver.stats.maxStall,7);
  assert.ok(solver.stats.verifySteps <= solver.stats.candidates*96);
});

test('braking reprojects coupled coordinates even when a resting component has to accelerate', () => {
  const solver = createSkeletonSolver(testRig(),{
    initialQ:[0.1,0.01,0,0,0,0,0,0], initialV:[24,0,0,0,0,0,0,0],
    limits:[{amax:1440},{amax:2000}], constraints:q => [q[1]-q[0]**2],
  });
  let frame = solver.step(tick120,{user:{body:0}});
  assert.ok(frame.v[1] > 0);
  for (let k=0;k<32;k++) {
    nearValue(frame.q[1],frame.q[0]**2);
    frame = solver.step(tick120);
  }
  assert.ok(frame.v.every(v => v === 0));
});

test('contact grouping checks pairwise Double distance and keeps the least id', () => {
  const solver = createSkeletonSolver(testRig());
  const at = (id,f) => lock('pelvis',[(100+1e-5*f)/400,(100+1e-5*f)/400],id);
  const pins = (...items) => solver.step(tick120,{contacts:items,breath:0}).contacts;
  assert.equal(pins(at('b',0.8),at('a',0)).length,0);
  assert.equal(pins(at('b',0.6),at('a',0),at('c',-0.6)).length,0);
  assert.deepEqual(pins(at('b',0.6),at('a',0)).map(c => c.id),['a']);
  assert.deepEqual(solver.step(tick120,{drag:[10,0]}).bones.get('pelvis').p,[100,100]);
});

function twoFeet(z0 = 0.1, zmin = 0) {
  const joint = (id,parent,x,y,dx,dy) => ({id,parent,rest:[x/400,y/400],local:[dx/400,dy/400,0]});
  const bones = [joint('pelvis',null,200,200,200,200),joint('neck','pelvis',200,80,0,-120)];
  const chains = [], contacts = [];
  for (const [side,x] of [['L',170],['R',230]]) {
    const root = 'hip_'+side, mid = 'knee_'+side, end = 'foot_'+side;
    bones.push(joint(root,'pelvis',x,210,x-200,10),joint(mid,root,x,290,0,80),joint(end,mid,x,370,0,80));
    chains.push({id:side,root,mid,end,z0,zmin,sigma:1,foldPole:[1,0]});
    contacts.push(lock(end));
  }
  return { canvas:{w:400,h:400},bones,chains,contacts };
}

test('cached palette transforms refresh rotations and transverse stretch without changing checked reads', () => {
  const point = [4,2], weights = Uint8Array.of(0,1,0,0,128,127,0,0);
  const bone = {rest:[1,2],p:[2,3],angle:0,axis:[0.6,0.8],stretch:-0.5};
  const bones = new Map([['a',bone],['b',{rest:[0,0],p:[0,0],angle:0}]]);
  const skin = (w,cache) => skinMeshVertices(point,w,['a','b'],bones,new Float64Array(2),cache);
  const cache = new Float64Array(16);
  assert.deepEqual(skin(weights,cache),skin(weights));
  bone.angle = Math.PI/2;
  const [x,y] = skin(weights,cache);
  nearValue(x,(128*2.72+127*4)/255);
  nearValue(y,(128*5.46+127*2)/255);
  assert.throws(() => skin(new Uint8Array(8)),{code:'weight_sum'});
});

test('a released cloth contact refreshes the cached mobility without a pulse', () => {
  const layer = {id:1,x:0,y:0,w:10,h:10,ir:{role:1}};
  const weights = Uint8Array.from({length:32},(_,i) => i%8===4 ? 255 : 0);
  const stage = skeletonStage({layers:[layer],skeleton:{...testRig([lock('foot')]),bindings:[]},
    blocks:new Map([['w',weights]])});
  const part = stage.bind({makeMesh:pos => ({pos})},layer,{grid:{nx:1,ny:1},palette:['foot'],weights:{id:'w'}});
  for (const contacts of [undefined,[],undefined]) {
    stage.step(tick120,{breath:0,contacts});
    part.deformMesh(part.mesh);
    assert.ok(part.freedom.every(x => x === (stage.state.contacts.length ? 0 : 1)));
  }
  assert.equal(stage.state.contacts.length,0);
});

function armSolver(reg,contacts=[]) {
  const joint = (id,parent,x,y,dx,dy) => ({id,parent,rest:[x/400,y/400],local:[dx/400,dy/400,0]});
  const bones = [joint('pelvis',null,200,200,200,200),joint('neck','pelvis',200,80,0,-120),
    joint('shoulder_R','pelvis',240,100,40,-100),joint('shoulder_L','pelvis',160,100,-40,-100),
    joint('elbow_L','shoulder_L',160,180,0,80),joint('wrist_L','elbow_L',160,260,0,80)];
  const chains = [{id:'arm',root:'shoulder_L',mid:'elbow_L',end:'wrist_L',sigma:1,z0:.08,foldPole:[1,0]}];
  return createSkeletonSolver({canvas:{w:400,h:400},reg,bones,chains,contacts},
    {motion:{speed:145,acceleration:1300}});
}

test('only the shoulder with a hanging chain trails travel in the registered lateral direction', () => {
  for (const reg of [undefined,[-1,0,400,0,1,0],[0,-1,400,1,0,0]]) {
    const solver = armSolver(reg), [x,y] = solver.rig.S;
    for (let i=0;i<360;i++) {
      const d = Math.min(i/60,1)*8;
      const {bones} = solver.step(tick120,{drag:[x*d,y*d],breath:0});
      const arm = bones.get('shoulder_L'), wrist = bones.get('wrist_L');
      assert.equal(bones.get('shoulder_R').angle,0);
      if (i===50) {
        assert.ok((wrist.p[0]-arm.p[0])*x+(wrist.p[1]-arm.p[1])*y < -1);
        nearValue(wrist.angle,arm.angle);
      }
      if (i===359) nearValue(arm.angle,0,1e-6);
    }
    assert.equal(solver.stats.rejected,0);
    solver.step(tick120,{user:{body:0}});
    assert.ok(solver.state.filter.every(x=>x===0));
    assert.equal(solver.reset().filter.length,3);
  }
});

test('wrist pins take precedence over trailing swing and release restores local control', () => {
  const solver = armSolver(undefined,[lock('wrist_L')]);
  for (let i=0;i<90;i++) {
    const {bones} = solver.step(tick120,{drag:[Math.min(i/60,1)*6,0],breath:0});
    assert.deepEqual(bones.get('wrist_L').p,[160,260]);
  }
  for (let i=0;i<150;i++) {
    const {bones} = solver.step(tick120,{drag:[6-Math.min(i/60,1)*6,0],breath:0,contacts:[]});
    if (i===50) assert.ok(bones.get('shoulder_L').angle<0);
  }
  for (let i=0;i<60;i++) {
    const {bones} = solver.step(tick120,{drag:[i/10,0],breath:0,localRad:{shoulder_L:0}});
    if (i===50) nearValue(bones.get('shoulder_L').angle,0);
  }
  assert.equal(solver.stats.fallbacks,0);
  const legs = createSkeletonSolver(twoFeet());
  assert.equal(legs.step(tick120,{w:1,breath:0}).filter[23],undefined);
});

test('an anchored trunk trails lateral travel and recovers its chest line on both sides', () => {
  const rig = twoFeet();
  Object.assign(rig.bones[1],{parent:'chest',local:[0,-.05,0]});
  rig.bones.push({id:'spine',parent:'pelvis',rest:[.5,.4],local:[0,-.1,0]},
    {id:'chest',parent:'spine',rest:[.5,.25],local:[0,-.15,0]},
    {id:'shoulder_L',parent:'chest',rest:[.4,.25],local:[-.1,0,0]});
  for (const sign of [-1,1]) {
    const {solver} = skeletonStage({layers:[],skeleton:{...rig,bindings:[]}});
    for (let i=0; i<180; i++) {
      const w = sign*(1-Math.cos(Math.PI*Math.min(1,i/60)))/2;
      const {bones} = solver.step(1/60,{w,breath:0});
      if (i===36) {
        assert.ok(sign*(bones.get('pelvis').p[0]-bones.get('chest').p[0]) > .1);
        assert.ok(sign*(bones.get('shoulder_L').angle-bones.get('chest').angle) < 0);
      }
      assert.deepEqual(bones.get('foot_R').p,[230,370]);
    }
    nearValue(solver.state.bones.get('chest').p[0],200+sign*4,.001);
    nearValue(solver.state.bones.get('pelvis').angle,-sign*.025);
    assert.equal(solver.stats.fallbacks,0);
  }
});

test('default pelvic roll spends at most a quarter of the shift on the waist lever', () => {
  const shift = 4;
  for (const [waist,kp,expected] of [
    [72,undefined,-.25*shift/72], [20,undefined,-.025], [40,undefined,-.025],
    [72,-.04,-.04], [72,0,0], [0,undefined,-.025], [null,undefined,-.025],
  ]) for (const w of [-1,1]) {
    const rig = twoFeet();
    if (waist !== null) rig.bones.push(
      {id:'spine',parent:'pelvis',rest:[.5,.5-waist/400],local:[0,-waist/400,0]},
      {id:'chest',parent:'spine',rest:[.5,.25],local:[0,(waist-100)/400,0]});
    const solver = createSkeletonSolver(rig,{kp});
    for (let i=0;i<120;i++) solver.step(1/60,{w,breath:0});
    const {bones} = solver.state, angle = bones.get('pelvis').angle;
    nearValue(angle,w*expected,1e-12);
    if (kp === undefined && waist !== null) {
      assert.ok(Math.abs(angle*waist) <= .25*shift+1e-9);
      nearValue(bones.get('chest').p[0],200+w*shift,.001);
    }
    assert.equal(solver.stats.fallbacks,0);
  }
});

test('stage motion respects face-scaled bounds from the first tick and reaches a short drag pulse', () => {
  for (const height of [2,98]) {
    const f = height===2 ? 196 : height;
    const stage = skeletonStage({layers:[],stage:{curves:{face:{R:Array(height).fill(1)}}},
      skeleton:{...testRig(),bindings:[]}});
    let peak = 0, old = stage.state;
    for (let i=0; i<90; i++) {
      const x = .015*f*(1-Math.cos(2*Math.PI*Math.min(i,36)/36));
      stage.step(tick120,{drag:[x,0],breath:0});
      for (const [key,b] of stage.state.bones) {
        const v = old.bones.get(key).velocity;
        assert.ok(Math.hypot(...b.velocity) <= 145*f/196);
        assert.ok(Math.hypot(...b.velocity.map((u,j) => u-v[j]))/tick120 <= 1300*f/196);
      }
      peak = Math.max(peak,stage.state.q[0]);
      old = stage.state;
    }
    nearValue(peak,.03*f,.0015*f);
    assert.equal(stage.solver.stats.fallbacks,0);
  }
});

test('viewport overrides cannot inject skeletal displacement or suppress explicit skeletal drag', () => {
  const src = readFileSync(new URL('../stage/modules/stage_app.js',import.meta.url),'utf8');
  const literal = src.match(/skeletal && \{ skeleton:(\{ breath:signed,[\s\S]*?\.\.\.override\?\.skeleton \})/)[1];
  const drive = Function('override','steering','player',`
    const signed=0, idleAlive=1, swayWaveBody=.5, idleSpeakAtten=1, outYaw=0, outBodyX=1, dragNormX=0, dragNormY=0;
    return ${literal};
  `);
  const player = {k2d:{head:{FACE_H:200}}}, view = {drag:[80,-40]};
  const idle = drive(view,0,player);
  assert.equal(idle.idleWave,.5);
  assert.ok(idle.drag.every(x => x === 0));
  assert.ok(drive(view,1,player).drag[0] > 0);
  assert.deepEqual(drive({...view,skeleton:{drag:[1,2]}},1,player).drag,[1,2]);
});

test('co-rotated lantern offsets keep eye highlights local under uniform registration scale', () => {
  const src = readFileSync(new URL('../stage/k2d/engine.js',import.meta.url),'utf8');
  const body = src.match(/(const tracking = 0\.15 \* lens\.detail[\s\S]*?)\s*\}\s*e\.lens = lens;/)[1];
  const project = Function('stage','lamp','lens','dx','dy',body+';return [lens.glintX,lens.glintY]');
  const light = (stage,x,y) => project(stage,{strength:1},{detail:1,glintX:0,glintY:0},x,y);
  const reference = light(null,.2,.1);
  for (const angle of [37,90]) {
    const a = Math.cos(angle*Math.PI/180), b = Math.sin(angle*Math.PI/180);
    const stage = skeletonStage({layers:[],skeleton:{...testRig(),bindings:[],reg:[2*a,-2*b,0,2*b,2*a,0]}});
    light(stage,.2*a-.1*b,.2*b+.1*a).forEach((x,i) => nearValue(x,reference[i]));
  }
});

test('two pinned feet allow lateral pelvic travel and independent roll without sliding', () => {
  const rig = twoFeet();
  for (const [x,w] of [[10,0],[0,1],[10,0.5],[-10,1]]) {
    const solver = createSkeletonSolver(rig,{kp:0.03});
    for (let i=0; i<120; i++) {
      const f = solver.step(tick120,{drag:[x,0],w,breath:0});
      assert.deepEqual(f.bones.get('foot_L').p,[170,370]);
      assert.deepEqual(f.bones.get('foot_R').p,[230,370]);
    }
    const pelvis = solver.state.bones.get('pelvis');
    nearValue(pelvis.p[0],200+x+4*w);
    nearValue(pelvis.p[1],200);
    nearValue(pelvis.angle,0.03*w);
    assert.equal(solver.stats.fallbacks,0);
  }
  const free = createSkeletonSolver({...rig,contacts:[]});
  const caught = free.step(tick120,{contacts:[lock('foot_L',[170.02/400,370/400])],breath:0});
  assert.equal(caught.contacts.length,1);
  assert.deepEqual(caught.bones.get('foot_L').p,[170.02,370]);
});

test('a pinned rigid child holds both sole points while the ankle turns under load', () => {
  for (const flip of [1,-1]) {
    const rig = twoFeet();
    rig.reg = [flip,0,flip<0 ? 400 : 0,0,1,0];
    const bare = createSkeletonSolver(rig);
    for (const {end,id} of rig.chains) {
      const sole = 'sole_'+id, [x,y] = rig.bones.find(b => b.id===end).rest;
      const drop = id==='L' ? 0 : .05;
      rig.bones.push({id:sole,parent:end,rest:[x,y+drop],local:[0,drop,0]});
      for (const dx of [-12,18]) rig.contacts.push({...lock(sole,undefined,sole+dx),local:[dx/400,.05-drop]});
    }
    const solver = createSkeletonSolver(rig);
    const weights = Uint8Array.of(0,0,0,0,255,0,0,0,0,0,0,0,255,0,0,0);
    let turn = 0;
    for (let i=0; i<240; i++) {
      const w = Math.sin(i*Math.PI/160), input = {w,drag:[8*w,0],breath:0};
      const {bones} = solver.step(tick120,input), ref = bare.step(tick120,input);
      for (const {end,id} of rig.chains) {
        const sole = 'sole_'+id, foot = bones.get(end), [x,y] = foot.rest;
        assert.deepEqual(foot.p,foot.rest);
        assert.deepEqual(foot.p,ref.bones.get(end).p);
        assert.equal(foot.angle,ref.bones.get(end).angle);
        turn = Math.max(turn,Math.abs(foot.angle));
        const points = [x-12*flip,y+20,x+18*flip,y+20];
        assert.deepEqual([...skinMeshVertices(points,weights,[sole],bones,new Float64Array(4))],points);
        assert.equal(bones.get(sole).stretch,0);
        assert.equal(bones.get(sole).angle,0);
      }
    }
    assert.ok(turn>.01);
    assert.equal(solver.stats.fallbacks,0);
    const contacts = rig.contacts.slice(0,2);
    for (let i=0; i<120; i++) solver.step(tick120,{contacts,localRad:{sole_L:.12,sole_R:-.08},breath:0});
    nearValue(solver.state.bones.get('sole_L').angle,flip*.12);
    nearValue(solver.state.bones.get('sole_R').angle,-flip*.08);
    assert.equal(solver.stats.fallbacks,0);
  }
});

test('motion bounded step inputs converge from reset without rejected candidates', () => {
  const {solver} = skeletonStage({layers:[],skeleton:{...twoFeet(),bindings:[]}});
  for (const [w,y] of [[1,0],[-.15,0],[0,10]]) {
    solver.reset();
    for (let i=0; i<240; i++) {
      const state = solver.step(tick120,{w,drag:[0,y],breath:0});
      if (!i) assert.ok(Math.hypot(...state.q.slice(0,2)) < .01);
    }
    nearValue(solver.state.q[0],4*w);
    nearValue(solver.state.q[1],-y);
    assert.equal(solver.stats.rejected,0);
    assert.equal(solver.stats.fallbacks,0);
  }
});

test('reset at a breathing extremum preserves monotonic weight response through a gaze release', () => {
  const rig = twoFeet();
  rig.canvas = {w:2000,h:2000};
  rig.bones.push({id:'spine',parent:'pelvis',rest:[.5,.4],local:[0,-.1,0]},
    {id:'chest',parent:'spine',rest:[.5,.25],local:[0,-.15,0]});
  const {solver} = skeletonStage({layers:[],skeleton:{...rig,bindings:[]}});
  let last = 0;
  for (const gain of [.8,1,1.2,1.4]) {
    solver.reset();
    for (let i=0; i<90; i++) solver.step(1/60,{breath:-1,w:-.12*gain});
    const distance = -solver.state.q[0];
    assert.ok(distance>last);
    last = distance;
    for (let i=0; i<150; i++) {
      const attention = Math.min(1,i/30,Math.max(0,(80-i)/20));
      solver.step(1/60,{breath:-1,attention,drag:[-6*attention,0],w:0});
    }
    assert.equal(solver.stats.rejected,0);
    assert.equal(solver.stats.fallbacks,0);
    solver.step(tick120,{user:{body:0}});
    assert.ok(solver.state.filter.every(x=>x===0));
    assert.ok(solver.reset().filter.every(x=>x===0));
    solver.step(tick120,{user:{body:1},breath:0});
  }
});

test('mirrored registration lifts the loaded hip along the local up axis', () => {
  const solver = createSkeletonSolver({...twoFeet(),reg:[-1,0,400,0,1,0]});
  const {U,S,handedness,rest} = solver.rig;
  assert.equal(handedness,-1);
  for (let i=0; i<120; i++) solver.step(tick120,{w:1,breath:0});
  const {bones,q} = solver.state, {angle,p} = bones.get('pelvis');
  const c = Math.cos(angle), s = Math.sin(angle);
  nearValue((c*S[0]-s*S[1])*U[0]+(s*S[0]+c*S[1])*U[1],-Math.sin(q[2]));
  for (const id of ['hip_L','hip_R']) {
    const offset = rest.get(id).p.map((x,i) => x-rest.get('pelvis').p[i]);
    const lift = bones.get(id).p.reduce((sum,x,i) => sum+(x-p[i]-offset[i])*U[i],0);
    assert.ok(lift*(offset[0]*S[0]+offset[1]*S[1]) > 0);
  }
  assert.equal(solver.stats.fallbacks,0);
});

test('unreachable drags stop at the first shared reach boundary without losing roll or braking', () => {
  for (const [z0,x,w,n,zmin=0] of [[0.05,40,1,120],[0.1,80,1,240],[0.03,30,0.5,120],[0.05,40,1,120,0.02]]) {
    const solver = createSkeletonSolver(twoFeet(z0,zmin));
    const angle = -0.025*w, c = Math.cos(angle), s = Math.sin(angle);
    const radius2 = 160**2+4*400**2*(z0*z0-zmin*zmin);
    const limit = Math.min(...[-30,30].map(dx =>
      dx*(1-c)+10*s+Math.sqrt(radius2-(170-dx*s-10*c)**2)));
    for (let i=0; i<n; i++) {
      const f = solver.step(tick120,{drag:[x,0],w,breath:0});
      assert.deepEqual(f.bones.get('foot_L').p,[170,370]);
      assert.deepEqual(f.bones.get('foot_R').p,[230,370]);
      assert.ok(f.q[0] <= limit+1e-6 && solver.stats.suffixLen > 0);
    }
    nearValue(solver.state.q[0],limit,1e-5);
    nearValue(solver.state.q[2],angle);
    assert.equal(solver.stats.fallbacks,0);
    solver.step(32*tick120,{user:{body:0}});
    assert.ok(solver.state.v.every(v => v === 0));
  }
});

test('knee and swivel commands are bounded before pinned prediction and free motion', () => {
  for (const [z0,localRad,zmin=0] of [[0.1,{knee_L:-1}],[0,{knee_L:-0.001}],[0.1,{foot_L:2}],[0.1,{foot_L:2},0.02]]) {
    const solver = createSkeletonSolver(twoFeet(z0,zmin));
    for (let i=0; i<120; i++) {
      const f = solver.step(tick120,{drag:[10,0],localRad,breath:0});
      assert.deepEqual(f.bones.get('foot_L').p,[170,370]);
      assert.deepEqual(f.bones.get('foot_R').p,[230,370]);
      if (i === 19) assert.ok(f.q[0] > 5);
    }
    assert.equal(solver.stats.fallbacks,0);
  }
  for (const sign of [-1,1]) {
    const solver = createSkeletonSolver({...twoFeet(),contacts:[]});
    const i = solver.rig.rest.get('foot_L').i;
    for (let k=0; k<200; k++) {
      const f = solver.step(tick120,{localRad:{foot_L:2*sign},breath:0});
      assert.ok(Math.abs(f.q[i]) <= Math.PI/2);
    }
    nearValue(solver.state.q[i],sign*Math.PI/2);
    assert.equal(solver.stats.fallbacks,0);
  }
});

test('dynamic contacts close a small gap, hold the target exactly and release without a reset', () => {
  const solver = createSkeletonSolver(testRig(),{initialQ:[4,0,0,0,0,0,0,0]});
  const capture = x => solver.step(tick120,{contacts:[lock('pelvis',[x/400,0.25])],drag:[4,0],breath:0});
  assert.equal(capture(104.06).contacts.length,0);
  const hit = capture(104.02);
  assert.equal(hit.contacts.length,1);
  assert.deepEqual(hit.bones.get('pelvis').p,[104.02,100]);
  assert.deepEqual(capture(104.02).bones.get('pelvis').p,[104.02,100]);
  for (let i=0;i<5;i++) assert.deepEqual(solver.step(tick120,{drag:[20,0]}).bones.get('pelvis').p,[104.02,100]);
  const mesh = skinMeshVertices([100,100],Uint8Array.of(0,0,0,0,255,0,0,0),['pelvis'],solver.state.bones);
  assert.deepEqual([...mesh],[Math.fround(104.02),100]);
  const free = solver.step(tick120,{contacts:[],drag:[20,0]});
  assert.equal(free.contacts.length,0);
  assert.ok(free.q[0]>4);
  nearValue(free.v[0],2400*tick120);
  assert.equal(solver.reset().q[0],4);
  const moving = createSkeletonSolver(testRig(),{initialV:[1,0,0,0,0,0,0,0]});
  assert.equal(moving.step(tick120,{contacts:[lock('pelvis')]}).contacts.length,0);
  const straight = createSkeletonSolver(testRig(),{initialV:[0,0,0,0.001,0,0,0,0]});
  assert.equal(straight.step(tick120,{contacts:[lock('foot')],breath:0}).contacts.length,1);
});

test('registered free motion commutes with rotation of gravity, drag and rest at 37 and 90 degrees', () => {
  function simulate(degrees) {
    const r = degrees*Math.PI/180, a = Math.cos(r), b = Math.sin(r);
    const solver = createSkeletonSolver({...testRig(),reg:[a,-b,0,b,a,0]});
    const {bones} = solver.step(0.1,{drag:[a*4,b*4],gravity:[-b,a],w:0.3,localRad:{knee:0.12}});
    assert.equal(solver.stats.fallbacks,0);
    const rest = [190*a-110*b,190*b+110*a];
    const [u,v] = skinMeshVertices(rest,Uint8Array.of(0,0,0,0,255,0,0,0),['knee'],bones);
    return { joints:[...bones.values()].map(({p:[x,y]}) => [x*a+y*b,y*a-x*b]), mesh:[u*a+v*b,v*a-u*b] };
  }
  const base = simulate(0);
  for (const deg of [37,90]) {
    const {joints,mesh} = simulate(deg);
    joints.flat().forEach((v,i) => nearValue(v,base.joints.flat()[i],1e-5));
    mesh.forEach((v,i) => nearValue(v,base.mesh[i],0.002));
  }
});

test('body shutdown survives rejected input and reset, independent of the breath source', () => {
  const solver = createSkeletonSolver(testRig());
  for (const breath of [0,false]) assert.equal(solver.step(tick120,{breath}).q[1],0);
  assert.ok(solver.step(tick120).q[1]>0);
  solver.step(tick120,{user:{body:0},drag:[10,0]});
  solver.reset();
  const frame = solver.step(0.1,{drag:[10,1],gravity:[1,0],w:1,contacts:[lock('neck',[0,0])]});
  assert.ok(frame.q.every(v => v === 0));
  assert.ok(solver.step(tick120,{user:{body:1},drag:[10,0]}).q[0]>0);
});

test('fixed substeps preserve both roll signs and keep fractional samples out of history', () => {
  for (const kc of [-0.03,0.03]) {
    const solver = createSkeletonSolver(testRig(),{kc});
    const cmd = {w:1,breath:0};
    solver.step(0.2,cmd);
    const saved = solver.state;
    assert.ok(saved.bones.get('pelvis').angle<0);
    assert.ok(saved.bones.get('chest').angle*kc>0);
    solver.step(tick120/2,cmd);
    assert.equal(solver.state,saved);
    solver.step(tick120/2,cmd);
    const other = createSkeletonSolver(testRig(),{kc});
    assert.deepEqual(solver.state.q,other.step(25*tick120,cmd).q);
  }
});

test('readK2DBundle discriminates legacy models and validation-only bundles', async () => {
  const v1 = bundle(0,6);
  assert.deepEqual(await readK2DBundle(v1), { version:1, ...parseK2DBundle(v1) });
  const v2 = await readK2DBundle(pairedBundle());
  assert.equal(v2.version, 2);
  assert.equal(v2.model, null);
  await assert.rejects(readK2DBundle(pairedBundle(), { maxBytes: 8 }), { code: 'json' });
});

test('engine rejects layerless K2D2 after validation and before canvas access', async () => {
  const open = bundleBytes => createK2DEngine(null, { query:new URLSearchParams(), bundleBytes });
  await assert.rejects(open(pairedBundle()), /K2D2 playback requires layers/);
  await assert.rejects(open(framed('[]')), { code: 'magic' });
});

test('engine applies HTTP, validation and playback gates in order', async t => {
  const open = () => createK2DEngine(null, { query:new URLSearchParams(), bundleUrl:'fixture.k2d' });
  let response = new Response(null, { status:403 });
  t.mock.method(globalThis, 'fetch', async () => response);
  await assert.rejects(open(), /HTTP 403/);
  response = new Response(framed('[]'));
  await assert.rejects(open(), { code:'magic' });
  response = new Response(pairedBundle());
  await assert.rejects(open(), /K2D2 playback requires layers/);
});

test('bare JSON cannot bypass skeleton ownership checks', async t => {
  let model;
  t.mock.method(globalThis, 'fetch', async () => Response.json(model));
  for (model of [{skeleton:null}, {skeleton:{}}, {magic:'K2D2'}]) {
    await assert.rejects(createK2DEngine(null, { query:new URLSearchParams() }), /Bare JSON model cannot carry/);
  }
});

test('browser reader requires Web Crypto and has no native JSON parser or Node dependencies', async () => {
  const src = readFileSync(new URL('../stage/k2d/skeleton.js', import.meta.url), 'utf8');
  assert.doesNotMatch(src, /node:|\bBuffer\b|JSON\.parse/);
  const prop = Object.getOwnPropertyDescriptor(globalThis, 'crypto');
  try {
    Object.defineProperty(globalThis, 'crypto', { configurable:true, value:{} });
    await assert.rejects(parseK2D2Bundle(pairedBundle()), { name:'SyntaxError', code:'crypto' });
  } finally {
    Object.defineProperty(globalThis, 'crypto', prop);
  }
});

test('invalid pose samples leave both targets and springs finite', () => {
  const cur = { yaw: 2 }, dst = { yaw: 7 };
  for (const yaw of [NaN, Infinity, -Infinity, null, '5']) {
    applyPose({ yaw, eyeL: -1 }, dst, cur, true);
    assert.deepEqual(cur, { yaw: 2, eyeL: 0 });
    assert.equal(dst.yaw, 7);
  }
  applyPose({ yaw: 500 }, dst, cur, false);
  assert.equal(dst.yaw, 30);
  assert.equal(cur.yaw, 2);
});

test('hair strata sandwich the face and long bangs stop at the jaw limit', () => {
  const torso = { path: '上半身' }, face = { name: '輪郭ベース' }, mid = { path: '頭/中髪' };
  const front = { path: '頭/前髪', y: 40, h: 78 };
  const reasons = layers => checkHairOrder(layers, 100, 100).map(v => v.reason);
  assert.deepEqual(reasons([torso, mid, face, front]), []);
  for (const bad of [[mid, torso, face, front], [torso, face, mid, front], [torso, mid, front, face]]) {
    assert.deepEqual(reasons(bad), ['mid_hair_zorder_broken']);
  }
  assert.deepEqual(reasons([{ ...front, h: 79 }]), ['front_hair_below_chin_missing_mid_stratum']);
});

const ornamentIR = {
  domain: 'dielectric', mat: [.2, 0, .15, .65], rigidity: .2, weight: .4,
  seamGroup: 1, occluder: true, attach: { frame: 'body', parent: 'topwear_base' },
};

test('layer IR validates optional coverage and motion independently', () => {
  const read = ir => runtimeIR({ name: 'detail', ir }, 100);
  const old = read(ornamentIR);
  assert.ok(old.authored);
  assert.equal(old.amodal, null);
  assert.equal(old.attach.mode, undefined);
  for (const amodal of ['seam', 'continue', 'absent']) {
    assert.equal(read({ ...ornamentIR, amodal }).amodal, amodal);
  }
  for (const value of ['unknown', '', null, 0, [], false]) {
    assert.equal(validIR({ ...ornamentIR, amodal: value }), false);
    assert.equal(validIR({ ...ornamentIR, attach: { ...ornamentIR.attach, mode: value } }), false);
  }
});

test('authored collar ownership ignores names, paths and crop bounds', () => {
  const layer = { name: 'necklace', path: '上半身', x: 75, y: 95, w: 10, h: 15 };
  for (const frame of ['body', 'head', 'arm_l', 'arm_r', 'neck']) {
    const attach = { ...ornamentIR.attach, frame };
    const runtime = runtimeIR({ ...layer, ir: { ...ornamentIR, attach } }, 200);
    assert.equal(isCollarAccessory({ ...layer, runtime }, 80, 40, 100, 100), frame === 'neck');
    assert.equal(isCollarAccessory({ runtime, get path() { assert.fail('read legacy path'); } }), frame === 'neck');
  }
});

test('explicit supports distinguish rigid, fitted, single hinge and elastic motion', () => {
  const run = (mode, frame, parent, name) => {
    const support = supportGrid(name);
    const attach = { frame, parent, mode, anchor: [.5,.16] };
    const ir = runtimeIR({ name: 'detail', ir: { ...ornamentIR, attach } }, 100);
    assert.equal(ir.attach.mode, mode);
    const p = accessory('detail', [50,16, 25,95, 75,95], ir);
    p.L.path = '上半身';
    const ink = new Uint8Array(40000).fill(255);
    assert.equal(bindOrnaments([p, support], [100,100], () => ink)[0], support);
    p.constraint(1/60, 1, [0,0]);
    support.mesh.pos[6] += 10;
    for (let i = 0; i < 24; i++) p.constraint(1/60, 1, [2,1]);
    return p.mesh.pos;
  };
  const rigid = run('rigid', 'head', 'face_complete', '輪郭ベース');
  assert.deepEqual([...rigid], [50,16, 25,95, 75,95]);
  const fitted = run('fitted', 'body', 'topwear_base', 'topwear_base');
  assert.deepEqual([...fitted], [50,16, 27,95, 82,95]);
  const hinge = run('hinged', 'neck', 'neck_chest_skin', '首');
  assert.ok(Math.abs(hinge[2]-25) > .1);
  assert.ok(Math.abs(Math.hypot(hinge[4]-hinge[2], hinge[5]-hinge[3])-50) < .001);
  const free = run('free', 'arm_l', 'sleeve', 'sleeve');
  assert.ok(Math.abs(free[2]-27) > .1 && Math.abs(free[4]-82) > .1);
  assert.ok(Math.abs(Math.hypot(free[4]-free[2], free[5]-free[3])-50) > 1);
});

test('attachment metadata leaves hair, skin and eye deformation intact', () => {
  const face = supportGrid('輪郭ベース');
  for (const domain of ['hair', 'skin', 'eye']) {
    const attach = { frame: 'head', parent: 'face_complete', mode: 'fitted' };
    const p = accessory('detail', [50,16], { domain, attach });
    bindOrnaments([p, face], [100,100]);
    assert.equal(p.constraint, undefined);
  }
});

test('matching panel ink locks even an explicitly free ornament', () => {
  const panel = supportGrid('inlay'), neck = supportGrid('首');
  panel.L.bustTarget = true;
  const p = accessory('detail', [50,16, 25,95], { attach: { frame: 'neck', mode: 'free' } });
  p.owner = 'neck';
  const ink = new Uint8Array(40000).fill(255);
  assert.equal(bindOrnaments([p, neck, panel], [100,100], () => ink)[0], panel);
  panel.mesh.pos[6] += 10;
  for (let i = 0; i < 24; i++) p.constraint(1/60, 1, [2,1]);
  assert.deepEqual([...p.mesh.pos], [50,16, 27,95]);
});

test('legacy collar jewelry follows the neck only inside the chest region', () => {
  const follows = (name, x, y) => isCollarAccessory({ name, x, y, w: 10, h: 15, path: '上半身' },
    80, 40, 100, 100, { chestCy: 170 });
  for (const name of ['necklace', 'Choker', '首飾']) {
    assert.ok(follows(name, 75, 95));
    assert.ok(!follows(name, 160, 95) && !follows(name, 75, 230));
  }
  assert.ok(!follows('shirt', 75, 95));
});

function rig(height = 640) {
  const model = { size: [320, height], curves: { face: { cx: 160, y0: 60, R: Array(180).fill(80) } } };
  model.curves.eyeR = { xa: 105, xb: 140, iris: [123, 150] };
  model.curves.eyeL = { xa: 180, xb: 215, iris: [197, 150] };
  return createHead3D(model, [], { depth: 1, bodyMove: 1, yawMax: 14, upMax: 9, downMax: 13, rollMax: 10, headTilt: 0.8 });
}

// Characterize legacy routing before introducing explicit sole anchors.
function legacyFootSweep(pad) {
  const curves = {
    face: { cx: 1024, y0: 170 - pad, R: Array(300).fill(125) },
    eyeR: { xa: 930, xb: 1000, iris: [970, 340 - pad] },
    eyeL: { xa: 1048, xb: 1118, iris: [1080, 340 - pad] },
  };
  const model = { size: [2048, 2048], yMax: 2048, curves, waistY: 1000 - pad };
  const head = createHead3D(model, [], { depth: 1, bodyMove: 1, yawMax: 27, upMax: 9, downMax: 13, rollMax: 15, headTilt: 0.8 });
  const legs = ['leg_far', 'leg_near'].map((name, i) =>
    ({ name, x: 814 + 300 * i, y: 1148 - pad, w: 120, h: 900 }));
  const planted = legs.map(l => isPlantedLeg(l, legs, head.BODY_BOTTOM));
  const deform = legs.map((l, i) => planted[i] ? legTransform(l, true, head.bodyT, {}) : head.bodyT);
  const panel = { name: 'lower_garment_base', path: '下装', x: 784, y: model.waistY, w: 480, h: 1048 };
  const limbs = createLimbPhysics(model, [panel], {}, head, { body: 1 });
  const drape = garmentMotion(), mesh = { pos: [], rest: [1174, 2048 - pad], columns: 1 };
  const [x, y] = mesh.rest;
  let peak = 0, before = 0, after = 0;
  for (let i = 0; i < 387; i++) {
    const dt = 1 / 60, ms = i * 1000 / 60, s = Math.sin(2 * Math.PI * i / 63);
    const F = { yaw: 27 * s, pitch: 0, roll: 15 * s, bodyX: 0.7 * s, bodyZ: 0, mouthOpen: 0, _actingBreath: 0 };
    head.updateHeadPose(F.yaw, 0, F.roll, false, ms, dt, F, 1);
    limbs.step(dt, ms, { F, idle: false, dragAccX: 0 });
    drape.step(dt, ms, F.bodyX + F.yaw / 110, 1, 0);
    for (const [j, leg] of legs.entries()) {
      const u = leg.x + leg.w / 2, p = [];
      deform[j](u, y, p);
      peak = Math.max(peak, Math.hypot(p[0] - u, p[1] - y));
    }
    limbs.lowerLimbDeform(x, y, mesh.pos, panel);
    before = Math.max(before, Math.hypot(mesh.pos[0] - x, mesh.pos[1] - y));
    drape.apply(mesh, panel, clothRole(panel));
    after = Math.max(after, Math.hypot(mesh.pos[0] - x, mesh.pos[1] - y));
  }
  return { planted, peak, before, after };
}

test('legacy paired feet lose both floor locks at exactly two percent padding', () => {
  for (const pad of [0, 17, 18, 64, 128]) {
    const { planted, peak } = legacyFootSweep(pad);
    assert.deepEqual(planted, [pad < 18, pad < 18]);
    assert.ok(pad < 18 ? peak < 1e-6 : peak > 3, `padding ${pad}, peak ${peak}`);
  }
});

test('lowerRig v1 plants padded feet, honors lifted stance and shares ankle motion with separate shoes', () => {
  for (const pad of [25, 64, 128]) {
    const curves = {
      face: { cx: 1024, y0: 170 - pad, R: Array(300).fill(125) },
      eyeR: { xa: 930, xb: 1000, iris: [970, 340 - pad] },
      eyeL: { xa: 1048, xb: 1118, iris: [1080, 340 - pad] },
    };
    const size = [2048, 2048];
    const legs = [
      { name: 'leg_far', path: '下装/脚', x: 814, y: 1148 - pad, w: 120, h: 900 },
      { name: 'leg_near', path: '下装/脚', x: 1114, y: 1148 - pad, w: 120, h: 900 },
    ];
    const shoe = { name: 'boot_far', path: '下装', x: 814, y: 1848 - pad, w: 120, h: 200 };
    const mkSpec = (frame, layer, shoeName, stance, x) => ({
      frame, layer, shoe: shoeName, domain: 'fabric', stance,
      hip: [x / 2048, (1188 - pad) / 2048],
      knee: [x / 2048, (1560 - pad) / 2048],
      ankle: [x / 2048, (1910 - pad) / 2048],
      heel: [(x - 20) / 2048, (2020 - pad) / 2048],
      toe: [(x + 30) / 2048, (2024 - pad) / 2048],
    });
    const lowerRig = {
      version: 1,
      legs: [
        mkSpec('leg_l', 'leg_far', 'boot_far', 'planted', 874),
        mkSpec('leg_r', 'leg_near', 'leg_near', 'planted', 1174),
      ],
    };
    const model = { size, yMax: 2048, curves, waistY: 1000 - pad, lowerRig };
    const head = createHead3D(model, [], { depth: 1, bodyMove: 1, yawMax: 27, upMax: 9, downMax: 13, rollMax: 15, headTilt: 0.8 });
    const all = [...legs, shoe];
    assert.deepEqual(all.map(l => isPlantedLeg(l, all, head.BODY_BOTTOM, lowerRig)), [true, true, true]);
    assert.equal(lowerRigLeg(shoe, lowerRig), lowerRig.legs[0]);
    const legDeform = legs.map((l, i) => legTransform(l, true, head.bodyT, {}, lowerRig.legs[i], size));
    const shoeDeform = legTransform(legs[0], true, head.bodyT, {}, lowerRig.legs[0], size);
    let soleDrift = 0, ankleDrift = 0, hipDrift = 0;
    for (let i = 0; i < 387; i++) {
      const dt = 1 / 60, ms = i * 1000 / 60, s = Math.sin(2 * Math.PI * i / 63);
      const F = { yaw: 27 * s, pitch: 0, roll: 15 * s, bodyX: 0.7 * s, bodyZ: 0, mouthOpen: 0, _actingBreath: 0 };
      head.updateHeadPose(F.yaw, 0, F.roll, false, ms, dt, F, 1);
      for (let j = 0; j < 2; j++) {
        const sp = lowerRig.legs[j];
        for (const pt of [sp.ankle, sp.heel, sp.toe]) {
          const x = pt[0] * 2048, y = pt[1] * 2048, p = [];
          legDeform[j](x, y, p);
          soleDrift = Math.max(soleDrift, Math.hypot(p[0] - x, p[1] - y));
        }
        const hx = sp.hip[0] * 2048, hy = legs[j].y, a = [], b = [];
        head.bodyT(hx, hy, a);
        legDeform[j](hx, hy, b);
        hipDrift = Math.max(hipDrift, Math.hypot(a[0] - b[0], a[1] - b[1]));
      }
      const ax = lowerRig.legs[0].ankle[0] * 2048, ay = lowerRig.legs[0].ankle[1] * 2048 - 10;
      const pLeg = [], pShoe = [];
      legDeform[0](ax, ay, pLeg);
      shoeDeform(ax, ay, pShoe);
      ankleDrift = Math.max(ankleDrift, Math.hypot(pLeg[0] - pShoe[0], pLeg[1] - pShoe[1]));
    }
    assert.ok(soleDrift < 1e-6, `pad ${pad} soleDrift ${soleDrift}`);
    assert.ok(ankleDrift < 1e-6, `pad ${pad} ankleDrift ${ankleDrift}`);
    assert.ok(hipDrift < 1e-6, `pad ${pad} hipDrift ${hipDrift}`);
  }

  const floorLeg = { name: 'leg_support', path: '下装/脚', x: 814, y: 1148, w: 120, h: 900 };
  const liftedShoe = { name: 'boot_lifted', path: '下装', x: 814, y: 1848, w: 120, h: 200 };
  const liftedRig = {
    version: 1,
    legs: [{
      frame: 'leg_l', layer: 'leg_support', shoe: 'boot_lifted', domain: 'fabric', stance: 'lifted',
      hip: [874 / 2048, 1188 / 2048], knee: [874 / 2048, 1560 / 2048],
      ankle: [874 / 2048, 1910 / 2048], heel: [854 / 2048, 2020 / 2048], toe: [904 / 2048, 2024 / 2048],
    }],
  };
  assert.equal(isPlantedLeg(floorLeg, [floorLeg], 2048, liftedRig), false);
  assert.equal(isPlantedLeg(liftedShoe, [floorLeg, liftedShoe], 2048, liftedRig), false);
  const torso = (x, y, p) => { p[0] = x + 12; p[1] = y - 6; };
  const state = { theta: 0.03, omega: -0.05 };
  const legLift = legTransform(floorLeg, false, torso, state, liftedRig.legs[0], [2048, 2048]);
  const shoeLift = legTransform(floorLeg, false, torso, state, liftedRig.legs[0], [2048, 2048]);
  const a1 = [], a2 = [], h1 = [], t1 = [];
  legLift(874, 1910, a1); shoeLift(874, 1910, a2);
  shoeLift(854, 2020, h1); shoeLift(904, 2024, t1);
  assert.ok(Math.hypot(a1[0] - a2[0], a1[1] - a2[1]) < 1e-6);
  const restLen = Math.hypot(50, 4), curLen = Math.hypot(t1[0] - h1[0], t1[1] - h1[1]);
  assert.ok(Math.abs(curLen / restLen - 1) < 1e-6);
  assert.ok(Math.hypot(t1[0] - 904, t1[1] - 2024) > 5);
});

test('lowerRig v1 padded supports drive skirt stance without duplicating separate shoes', () => {
  const head = rig(1400);
  const far = { name: 'leg_far', path: '下装/脚', x: 25, y: 500, w: 100, h: 740 };
  const near = { name: 'leg_near', path: '下装/脚', x: 165, y: 500, w: 130, h: 800 };
  const shoe = { name: 'boot_near', path: '下装', x: 165, y: 1200, w: 130, h: 120 };
  const panel = { name: 'skirt_front', path: '下装', x: 10, y: 500, w: 300, h: 350 };
  const run = (withRig, withShoe, mirror = false) => {
    const flip = l => mirror ? { ...l, x: 320 - l.x - l.w } : l;
    const legs = [flip(far), flip(near)];
    const sh = flip(shoe);
    const lowerRig = withRig ? {
      version: 1,
      legs: [
        { frame: 'leg_l', layer: 'leg_far', shoe: 'leg_far', domain: 'fabric', stance: 'planted', hip: [0.23, 0.37], knee: [0.23, 0.62], ankle: [0.23, 0.84], heel: [0.21, 0.88], toe: [0.26, 0.88] },
        { frame: 'leg_r', layer: 'leg_near', shoe: withShoe ? 'boot_near' : 'leg_near', domain: 'fabric', stance: 'planted', hip: [0.72, 0.37], knee: [0.72, 0.65], ankle: [0.72, 0.88], heel: [0.70, 0.93], toe: [0.75, 0.93] },
      ],
    } : undefined;
    const layers = withShoe ? [...legs, sh, panel] : [...legs, panel];
    const limbs = createLimbPhysics({ size: [320, 1400], waistY: 500, lowerRig }, layers, {}, head, { body: 1 });
    const director = createActingDirector({ seed: 2026 });
    const left = [], right = [];
    for (let i = 0; i < 756; i++) {
      const dt = 1 / 60, ms = i * 1000 / 60;
      const { breath, rebound } = director.step(dt, ms, { idle: true });
      const F = { yaw: 0, pitch: 0, roll: 0, mouthOpen: 0, bodyX: 0, _actingBreath: breath, _actingRebound: rebound };
      limbs.step(dt, ms, { F, idle: true, dragAccX: 0 });
      if (i < 252) continue;
      const l = [], r = [];
      limbs.lowerLimbDeform(10, 850, l, panel);
      limbs.lowerLimbDeform(310, 850, r, panel);
      left.push(l[0]); right.push(r[0]);
    }
    const span = a => Math.max(...a) - Math.min(...a);
    return span(right) - span(left);
  };
  assert.ok(Math.abs(run(false, false, false) - run(false, false, true)) < 1e-6);
  assert.ok(run(true, false, false) > 5 && run(true, false, true) < -5);
  assert.ok(run(true, true, false) > 5 && run(true, true, true) < -5);
});

test('a merged garment point can travel after the base deformation damps its motion', () => {
  const { before, after } = legacyFootSweep(0);
  assert.ok(before > 0 && before < 1);
  assert.ok(after > 90 && after < 110);
});

function idlePanel(length) {
  const head = rig(1400), waistY = 500;
  const panel = { name: 'panel', path: '下装', x: 10, y: waistY, w: 300, h: length };
  const limbs = createLimbPhysics({ waistY }, [panel], {}, head, { body: 1 });
  const director = createActingDirector({ seed: 2026 });
  const phys = createHairInertiaPhysics({}, {}, head, { sway: 1, inertia: 1, turn: 1 }, {}, { sway: 1 });
  const planted = legTransform({ x: 80, y: 600, w: 80, h: 800 }, true, head.bodyT, limbs.legs);
  const point = (x, t) => {
    const p = [];
    limbs.lowerLimbDeform(x, waistY + length * t, p, panel);
    return p;
  };
  return Array.from({ length: 600 }, (_, i) => {
    const dt = 1 / 60, ms = i * 1000 / 60;
    const { yaw, pitch, roll, breath, mouthOpen } = director.step(dt, ms, { idle: true });
    const F = { yaw, pitch, roll, mouthOpen, bodyX: 0, _actingBreath: breath };
    head.updateHeadPose(yaw, pitch, roll, true, ms, dt, F, 1);
    phys.step(dt, { eyes: {}, eyeRest: 1, idle: true, exprName: 'neutral', dragAccX: 0, dragAccY: 0 });
    limbs.step(dt, ms, { F, idle: true, dragAccX: 0 });
    const seam = [], toe = [];
    head.bodyT(30, waistY, seam);
    assert.deepEqual(point(30, 0), seam);
    planted(120, 1380, toe);
    assert.deepEqual(toe, [120, 1380]);
    return { left: point(30, 0.8)[0], right: point(290, 0.8)[0],
      mid: point(30, 0.55), low: point(30, 0.87), sole: point(160, 0.98) };
  });
}

const travel = values => Math.max(...values) - Math.min(...values);

test('native idle opens a suspended hem on opposite sides without pulling the waist or planted foot', () => {
  const frames = idlePanel(380);
  const widths = frames.map(f => f.right - f.left);
  const change = travel(widths) / 260;
  assert.ok(change > 0.04 && change < 0.09, `relative opening ${change}`);
  const narrow = frames[widths.indexOf(Math.min(...widths))];
  const wide = frames[widths.indexOf(Math.max(...widths))];
  assert.ok(wide.left < narrow.left && wide.right > narrow.right);
  const mean = key => frames.reduce((sum, f) => sum + f[key], 0) / frames.length;
  const left = mean('left'), right = mean('right');
  assert.ok(frames.reduce((sum, f) => sum + (f.left - left) * (f.right - right), 0) < 0);
});

test('native idle retains movement in the middle of a long panel and damps the floor edge', () => {
  const frames = idlePanel(900);
  const mid = travel(frames.map(f => f.mid[0])), low = travel(frames.map(f => f.low[0]));
  assert.ok(mid > 1 && low > 0 && low < mid * 0.6, `mid ${mid}, low ${low}`);
  assert.ok(travel(frames.map(f => f.low[1])) > 0.5 * travel(frames.map(f => f.mid[1])));
});

test('a shoe painted into a floor-length panel stays planted through native idle', () => {
  const frames = idlePanel(900);
  for (const axis of [0, 1]) {
    const drift = travel(frames.map(f => f.sole[axis]));
    assert.ok(drift < 0.25, `axis ${axis} drift ${drift}`);
  }
});

test('a low flounce bends over its own length and a cropped portrait stays free at the canvas edge', () => {
  const head = rig(), waistY = 400;
  const panels = [{ name: 'flounce', x: 60, y: 460, w: 200, h: 90 },
    { name: 'crop', x: 20, y: 390, w: 280, h: 250 }];
  const limbs = createLimbPhysics({ waistY }, panels, {}, head, { body: 1 });
  limbs.legs.hemTheta = 0.02;
  for (const layer of panels) {
    const root = Math.max(waistY, layer.y), end = layer.y + layer.h, p = [];
    limbs.lowerLimbDeform(160, root, p, layer);
    assert.deepEqual(p, [160, root]);
    limbs.lowerLimbDeform(160, end, p, layer);
    assert.ok(p[0] - 160 > 0.01 * (end - root));
  }
});

test('torso stays grounded at its pivot during sway roll and breathing', () => {
  const h = rig(), out = [];
  Object.assign(h.body, { lean: 1, cr: 1, sr: 0 });
  h.bodyT(h.HX + 100, h.CHIN_Y, out);
  assert.ok(out[0] > h.HX + 100 && out[0] <= h.HX + 102.5);
  for (let i = -10; i <= 10; i++) {
    Object.assign(h.body, { sway: i, lean: i / 10, liftY: i, breath: 1, sr: Math.sin(i), cr: Math.cos(i) });
    h.bodyT(h.HX, h.BODY_BOTTOM, out);
    assert.deepEqual(out, [h.HX, h.BODY_BOTTOM]);
    h.bodyT(h.HX, h.CHIN_Y, out);
    assert.ok(out.every(Number.isFinite));
  }
});

test('free elbows stay within mirrored stops through impulse and reset', () => {
  const h = rig();
  const arms = [-1, 1].map(side => ({ side, sh: [160 + side * 60, 250],
    el: [160 + side * 90, 350], tip: [160 + side * 95, 480], handAnchored: false }));
  const l = createLimbPhysics({ limbs: { arms } }, [], {}, h, { body: 1 });
  assert.equal(l.arms.length, 2);
  l.limbDrive.active = true;
  for (let i = 0; i < 300; i++) {
    const dir = i % 60 < 30 ? 1 : -1;
    h.body.roll = dir * 0.25;
    l.limbDrive.dragNormX = dir;
    l.step(1 / 60, i * 1000 / 60, { F: { yaw: dir * 20 }, idle: false, dragAccX: 0 });
    for (const a of l.arms) {
      assert.ok(a.side * a.theta1 >= -0.012);
      assert.ok(a.side * a.theta2 >= -0.010 && a.side * a.theta2 <= 0.005);
    }
  }
  assert.ok(l.arms.some(a => Math.abs(a.theta1) > 0.0001));
  l.reset();
  for (const a of l.arms) assert.equal(Math.abs(a.theta1) + Math.abs(a.theta2), 0);
});

test('the stage offers seven bilingual looks in display order', () => {
  assert.deepEqual(STYLES.map(({ id, zh, en }) => [id, zh, en]), [
    ['off', '清透', 'Clean'], ['acrylic', '丙烯笔触', 'Acrylic'],
    ['gold', '岩彩金箔', 'Gold Leaf'], ['comic', '网点漫画', 'Comic'],
    ['holo', '全息镭射', 'Holo Foil'], ['cel', '赛璐璐', 'Cel'], ['wash', '水彩', 'Watercolor'],
  ]);
  for (const { id } of STYLES) assert.equal(resolveStyle(id.toUpperCase()), id);
});

test('window light requires the loaded greenhouse plate and its daylight preset', () => {
  const clean = { ...stageLook(new URLSearchParams()), enabled: true, windowLight: true };
  assert.equal(usesWindowLight('conservatory', 'golden', clean), true);
  for (const scene of [null, 'none', 'atelier', 'balcony', 'rain_study', 'observatory']) {
    assert.equal(usesWindowLight(scene, 'golden', clean), false);
  }
  for (const mood of ['off', 'moon', 'candle']) {
    assert.equal(usesWindowLight('conservatory', mood, clean), false);
  }
});

test('the greenhouse leaves print styles, classic optics and comparisons alone', () => {
  const clean = { ...stageLook(new URLSearchParams()), enabled: true, windowLight: true };
  const alternatives = STYLES.slice(1).map(({ id }) => ({ style: id }));
  for (const change of [...alternatives, { optics: 'classic' }, { enabled: false }, { windowLight: false }]) {
    assert.equal(usesWindowLight('conservatory', 'golden', { ...clean, ...change }), false);
  }
});

test('clean defaults to studio optics and tolerates retired style links', () => {
  for (const query of ['', 'style=oil', 'styleOil=1', 'style=unknown']) {
    const look = stageLook(new URLSearchParams(query));
    assert.deepEqual(look, { style: 'off', optics: 'studio' });
    assert.equal(resolveMedium(look), 1);
  }
  assert.equal(resolveMedium({ enabled: false }), 0);
  assert.equal(resolveMedium(stageLook(new URLSearchParams('optics=classic'))), 0);
});

test('switching artwork keeps the clean comparison setting', () => {
  const look = stageLook(new URLSearchParams('style=gold&optics=classic'));
  assert.equal(resolveMedium(look), 2);
  for (const [style, expected] of [['comic', 3], ['acrylic', 4], ['holo', 5], ['cel', 6], ['wash', 7], ['off', 0]]) {
    look.style = resolveStyle(style);
    assert.equal(resolveMedium(look), expected);
  }
});

test('only the conductor domain can supply metallic response', () => {
  assert.match(gbuf, /let ms = u\.material\.y \* u\.info\.y;/);
  assert.doesNotMatch(gbuf, /uMatMap|uDepthMap|rawMetal/);
});

test('lighting evaluates a single response per material and light', () => {
  assert.doesNotMatch(relight, /studioCfg|singlePass|isRedGem|isCoolGem|warmBareSkin|evalGemLight/);
  assert.match(relight, /let dielectric = accMask \* \(1\.0 - metalMask\)/);
  assert.match(relight, /let clothBase = .*1\.0 - accMask/);
  for (const light of ['L_key', 'Ll_save']) {
    assert.ok(relight.includes('paintedJewel(N, V_live, ' + light + ', baseLin'));
    assert.ok(relight.includes('textileLight(N_use, yarnNormal, ' + light));
    assert.ok(relight.includes('strandLight(T_surf,N_use,V_live,' + light));
    assert.ok(relight.includes('conductorLight(N, V_live, ' + light));
  }
  assert.match(relight, /base \* light \* echo/);
  assert.doesNotMatch(relight, /max\(baseLin, vec3f\(0\.04, 0\.025, 0\.065\)/);
});

test('accessory diffraction follows specular alignment with no animated noise', () => {
  const source = relight.slice(relight.indexOf('fn glint('), relight.indexOf('fn portraitLight('));
  assert.match(source, /dot\(N, normalize\(V \+ L\)\)/);
  const peaks = relight.slice(relight.indexOf('var polish ='), relight.indexOf('if (fxHairAniso', relight.indexOf('var polish =')));
  for (const light of ['L_key', 'Ll_save']) {
    for (const fn of ['paintedJewel', 'conductorLight'])
      assert.equal(peaks.split(fn + '(N, V_live, ' + light).length, 2);
    assert.ok(peaks.includes('glint(N_sharp, V_live, ' + light));
  }
  assert.match(peaks, /starEmit = .*polish .*accMask/);
  assert.match(peaks, /bloomEmit \+= .*starEmit/);
  assert.match(bloom, /textureSampleLevel\(uSpark, .*\.a/);
  assert.doesNotMatch(source + peaks + bloom, /vHash|sin\(|tSec|b\.extra\.y/);
});

test('satin loses direction on flat normals while keeping the GGX footprint for both lights', () => {
  assert.match(relight, /let widthT = mix\(sqrt\(warp \* weft\), warp, weight\)/);
  assert.match(relight, /let widthB = warp \* weft \/ widthT/);
  for (const light of ['L_key','Ll_save'])
    assert.ok(relight.includes('textileLight(N_use, yarnNormal, '+light));
  assert.ok(relight.includes('satinLobe(n, v, l, axis, 0.15, 0.52)'));
  assert.doesNotMatch(relight, /fn fabricLight/);
});

test('acrylic strokes bake once per sprite revision and retain the height texture', async t => {
  if (!globalThis.GPUTextureUsage) {
    globalThis.GPUTextureUsage = { TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 };
    t.after(() => { delete globalThis.GPUTextureUsage; });
  }
  const { createPaintCache } = await import('../stage/k2d/acrylic.js');
  const tracked = [], draws = [];
  const texture = { createView() {} };
  const pass = { setPipeline() {}, setBindGroup() {}, end() {}, dispatchWorkgroups(x,y) { draws.push([x,y]); } };
  const gpu = {
    queue: { submit() {} }, createBindGroup() {}, createShaderModule() {},
    createTexture: () => texture,
    createComputePipeline: () => ({ getBindGroupLayout() {} }),
    createCommandEncoder: () => ({ beginComputePass: () => pass, finish() {} }),
  };
  const bake = createPaintCache(gpu, {}, () => ({ bg: {} }), () => {}, tracked);
  const sprite = { tex: texture, w: 95, h: 317, mipLevelCount: 9 };
  const binding = bake(sprite);
  assert.equal(bake(sprite), binding);
  assert.deepEqual(draws, [[12, 40]]);
  sprite.revision = 1;
  assert.equal(bake(sprite), binding);
  assert.equal(draws.length, 2);
  assert.equal(tracked.length, 1);
  assert.notEqual(bake({ ...sprite }), binding);
  assert.equal(tracked.length, 2);
});

test('print marks stay in the layer pass and reuse the material attachment', () => {
  const start = gbuf.indexOf('fn media(');
  const end = gbuf.indexOf('@fragment', start);
  assert.ok(start >= 0 && end > start);
  const marks = gbuf.slice(start, end);
  assert.match(marks, /let p = coord \*/);
  assert.doesNotMatch(marks, /in\.scr|tSec|r\.flags|uSceneColor/);
  assert.match(gbuf, /media\(in\.uv, cuv,/);
  assert.match(gbuf, /out\.mat = vec4f\(clamp\(dye/);
  assert.match(relight, /paint = gm\.rgb \//);
});

test('G-buffer interpolates premultiplied coverage instead of material IDs', () => {
  assert.match(gbuf, /isSkinOut\s*=\s*select\(0\.0, 1\.0, matType > 1\.5 && matType < 4\.5\)/);
  assert.match(gbuf, /out\.depth\s*=\s*vec4f\(dVal \* a, ms \* a, isSkinOut \* a, a\)/);
  assert.match(relight, /matEnc\s*=\s*clamp\(gd\.b \/ gd\.a, 0\.0, 1\.0\)/);
});

test('partial hair coverage keeps resolved caster order through the hairline', () => {
  assert.ok(gbuf.includes('u.layer.x * u.info.z * a'));
  assert.ok(relight.includes('surfaceOrder = clamp(gf.g / gf.a, 0.0, 1.0);'));
  assert.ok(relight.includes('if (surfaceOrder == 0.0)'));
});

test('skin, backing fabric and exposed hair all sample the current layer UV', () => {
  const detail = gbuf.slice(gbuf.indexOf('if (isAcc > 0.5)'), gbuf.indexOf('let ds = form.b'));
  assert.match(detail, /if \(any\(formSize > depthSize\)\)/);
  assert.match(detail, /let depthTexel = round\(in\.uv \* depthSize \* 256\.0\) \/ 256\.0/);
  assert.match(detail, /form\.b = textureSampleLevel\(uForm, uSampler, depthTexel \/ formSize, 0\.0\)\.b/);
  assert.equal(gbuf.replace(detail, '').match(/textureSampleLevel\(uForm,/g)?.length, 1);
  assert.match(gbuf, /textureSampleLevel\(uForm, uSampler, in\.uv,/);
  assert.doesNotMatch(gbuf, /uNormMap|uHairSurface|uClothSurface/);
});

test('fiber response uses a single lookup and shifts the two lobes independently', () => {
  assert.equal(gbuf.match(/textureSampleLevel\(uStrand,/g)?.length, 1);
  assert.match(gbuf, /textureSampleLevel\(uStrand, uSampler, in\.uv,/);
  assert.doesNotMatch(gbuf, /brushAxis|fiberMean/);
  assert.equal(relight.match(/normalize\(T \+ N \*/g)?.length, 2);
  assert.match(relight, /sqrt\(base\)/);
});

test('legacy bow paths honor explicit rigidity', () => {
  const panel = { path: '上半身/リボン', bustTarget: true };
  assert.ok(flexibleBow(panel));
  for (const rigidity of [true, 0, 'stiff', ['rigid']]) assert.ok(flexibleBow({ ...panel, rigidity }));
  assert.ok(!flexibleBow({ ...panel, rigidity: 'rigid' }));
  assert.ok(!flexibleBow({ path: '上半身' }));
});

test('fitted fronts and their painted support follow the breathing torso without lateral slip', () => {
  const fabric = { name: 'topwear_base', path: '上半身', bustTarget: true, x: 4, y: 6, w: 8, h: 8 };
  const panel = { ...fabric, name: 'front', path: '上半身/リボン', rigidity: 'rigid', x: 8, y: 4 };
  const pixels = new Map([fabric, panel].map(l => [l, new Uint8Array(l.w * l.h * 4).fill(255)]));
  const torso = (x, y, out) => { out[0] = x + 3; out[1] = y - 2; };
  const spring = (x, y, out) => { torso(x, y, out); out[0] += 5; };
  const motion = (l, front = panel) => topwearMotion(l, [fabric, front], torso, spring, part => pixels.get(part));
  for (const l of [panel, fabric]) {
    const p = [];
    motion(l)(9, 8, p);
    assert.deepEqual(p, [12, 6]);
  }
  const bow = { ...panel, rigidity: undefined };
  assert.ok(flexibleBow(bow));
  assert.equal(motion(bow, bow), spring);
  assert.equal(motion(fabric, bow), spring);
  assert.equal(motion(fabric, { ...panel, hidden: true }), spring);
  assert.equal(motion({ ...fabric, name: 'cardigan_front_plackets' }), spring);
  // The same crop can contain two disjoint silhouettes.
  pixels.get(panel).fill(0);
  for (let y = 0; y < panel.h; y++) pixels.get(panel)[4 * (y * panel.w + 6) + 3] = 255;
  assert.equal(motion(fabric), spring);
});

test('a shared pin requires unanimous rigid pieces on an existing hair anchor', () => {
  const layers = ['a', 'b'].map(name => ({ name, path: '頭/ピン留め', rigidity: 'rigid' }));
  const pin = { anchor: [14, 19], follow: 'bangs', surf: 'clumpFront' };
  const pins = { a: pin, b: { ...pin } };
  const active = () => layers.map(l => rigidPinGroup(l, layers, pins));
  assert.deepEqual(active(), [true, true]);
  delete layers[1].rigidity;
  assert.deepEqual(active(), [false, false]);
  layers[1].rigidity = 'rigid';
  pins.b.follow = 'back';
  assert.deepEqual(active(), [false, false]);
  assert.equal(rigidPinGroup(layers[0], layers, {}), false);
  assert.equal(rigidPinGroup(layers[0], layers, { a: { ...pin, anchor: [NaN, 1] } }), false);
});

test('rigid ear pieces lose only the second bend and retain existing limits', () => {
  const make = (rigidity, path = '頭/耳飾') => {
    const byName = { drop: { name: 'drop', x: 12, y: 24, w: 16, h: 170, path, rigidity } };
    const spec = { id: 'drop', type: 'pendulum', layers: ['drop'], frame: { surf: 'ear' }, gain: 9, max: 9 };
    return createHairInertiaPhysics({ physics: [spec] }, byName, rig(), {}, {}, {}).PHYS[0];
  };
  const original = make(), rigid = make('rigid');
  assert.equal(rigid.stiff, true);
  assert.deepEqual(rigid, { ...original, stiff: true });
  assert.equal(rigid.gain, 0.78);
  assert.equal(rigid.max, 0.40);
  assert.ok(!original.stiff && !make(1).stiff && !make('rigid', '上半身').stiff);
});

test('earrings hang with gravity, trail roll inertia, stay rigid and C1 across pivot, and hold still without wind', () => {
  const h = rig();
  const earLayer = { name: 'earR', x: 96, y: 150, w: 12, h: 30 };
  const model = {
    physics: [{
      id: 'earring_R_0', type: 'pendulum', stiff: false, layers: ['earR'],
      pivot: [0.5, 0.08], frame: { surf: 'ear', stand: true, anchor: [102, 152.4] },
      gain: 0.72, k: 72, c: 5.2, grav: 1, max: 0.38,
    }],
  };
  const phys = createHairInertiaPhysics(model, { earR: earLayer }, h, { sway: 1, inertia: 1, turn: 1 }, {}, { sway: 1 });
  const s = phys.PHYS[0];
  assert.equal(s.stiff, true);

  // Zero wind + motionless head => strictly zero phantom earring sway.
  const stIdle = { eyes: {}, eyeRest: 1, idle: true, exprName: 'neutral' };
  for (let i = 0; i < 60; i++) phys.step(1 / 60, stIdle);
  assert.equal(Math.abs(s.phi), 0);

  // Sudden CW head roll (head/ear accelerates RIGHT +x) => initial inertial kick trails LEFT (phi < 0).
  h.pose.headRollDelta = 0.20;
  phys.step(1 / 60, stIdle);
  assert.ok(s.w < 0, `expected negative inertial kick on CW roll onset, got w=${s.w}`);

  // Settled CW head roll => gravity restores earring vertically (phi > 0, stiff => phi2 === phi).
  for (let i = 0; i < 240; i++) phys.step(1 / 60, stIdle);
  assert.ok(s.phi > 0.15, `expected settled gravity phi > 0.15, got ${s.phi}`);
  assert.equal(s.phi2, s.phi);

  // C1 continuity across y = s.py (no stud tear between d = -1 and d = +1).
  const idFrame = { apply: (x, y, out) => { out[0] = x; out[1] = y; } };
  const part = phys.physPart(earLayer, s, () => idFrame, () => null, idFrame);
  const pAbove = [0, 0], pBelow = [0, 0];
  part.deform(s.px + 5, s.py - 0.5, pAbove);
  part.deform(s.px + 5, s.py + 0.5, pBelow);
  assert.ok(Math.hypot(pBelow[0] - pAbove[0], pBelow[1] - pAbove[1]) < 1.25);
});

test('hair gravity, upward ahoge sway, dress hem arc lift, and clumpPose body-roll stay physically consistent', () => {
  const h = rig();
  const phys = createHairInertiaPhysics({ physics: [] }, {}, h, { sway: 1, inertia: 1, turn: 1 }, {}, { sway: 1 });
  const ahoge = { name: 'アホ毛', x: 155, y: 20, w: 10, h: 40 };
  const aPart = phys.hairPart(ahoge, 'ahoge', h.SHELL.bun, ahoge.y + ahoge.h, -ahoge.h);
  const st = { eyes: {}, eyeRest: 1, idle: true, exprName: 'neutral' };
  h.pose.headRollDelta = 0.18;
  for (let i = 0; i < 240; i++) phys.step(1 / 60, st);
  assert.ok(phys.SWAY.ahoge.phi > 0.01, `expected gravity-aligned positive hair phi, got ${phys.SWAY.ahoge.phi}`);
  const pTip = [0, 0], pRest = [0, 0];
  h.surfMap(h.SHELL.bun, 160, 22, pRest); h.hairPose(160, 22, pRest);
  aPart.deform(160, 22, pTip);
  assert.ok(Math.abs(pTip[0] - pRest[0]) > 0.1, 'upward ahoge tip should sway instead of freezing at t=0');

  // dressHemT lifts upward (smaller y) when swaying sideways.
  const out0 = [0, 0], out1 = [0, 0];
  h.body.hemPhi = 0; h.dressHemT(h.HX + 60, h.BODY_BOTTOM, out0);
  h.body.hemPhi = 0.3; h.dressHemT(h.HX + 60, h.BODY_BOTTOM, out1);
  assert.ok(out1[1] < out0[1], `expected dress hem to lift up on sway, got ${out1[1]} vs ${out0[1]}`);

  // clumpPose under pure body.roll matches bodyT without double-rotating lower hair.
  h.reset();
  h.updateHeadPose(0, 0, 0, false, 0, 1 / 60, { roll: 0, bodyX: 0, bodyY: 0, bodyZ: 15, bodyLean: 0 }, 1);
  const pBody = [0, 0], pClump = [h.HX + 20, h.CHIN_Y + 0.6 * h.FACE_H];
  h.bodyT(pClump[0], pClump[1], pBody);
  h.clumpPose(pClump[0], pClump[1], pClump);
  assert.ok(Math.hypot(pClump[0] - pBody[0], pClump[1] - pBody[1]) < 1.5,
    `clumpPose diverged from bodyT under pure body roll: ${pClump} vs ${pBody}`);
});

test('limbs hang with gravity under body roll and engine never references undefined pose.sinR', () => {
  const h = rig();
  const arms = [-1, 1].map(side => ({ side, sh: [160 + side * 60, 250],
    el: [160 + side * 90, 350], tip: [160 + side * 95, 480], handAnchored: false }));
  const l = createLimbPhysics({ limbs: { arms } }, [], {}, h, { body: 1 });
  l.limbDrive.active = true;
  h.body.roll = 0.18;
  for (let i = 0; i < 240; i++) l.step(1 / 60, i * 1000 / 60, { F: { yaw: 0, roll: 0, bodyX: 0, mouthOpen: 0 }, idle: false, dragAccX: 0 });
  for (const a of l.arms) {
    assert.ok(a.theta1 > 0.005, `arm side=${a.side} should hang with positive theta1 under CW roll, got ${a.theta1}`);
  }
  const engSrc = readFileSync(new URL('../stage/k2d/engine.js', import.meta.url), 'utf8');
  assert.doesNotMatch(engSrc, /\bpose\.sinR\b/);
});

test('externalDirector suppresses duplicate look-away saccades', () => {
  const act = createActingDirector({ seed: 1337 });
  for (let i = 0; i < 1800; i++) {
    const out = act.step(1 / 60, i * 1000 / 60, { idle: true, pointerActive: false, speaking: false, externalDirector: true });
    assert.notEqual(out.activeBeat, 'glance_return');
    assert.ok(Math.abs(out.gazeY) < 1e-6, `unexpected externalDirector gazeY=${out.gazeY}`);
  }
});

function pinnedRig(query = '', paired = true) {
  const pin = { anchor: [1245, 253], follow: 'bangs', surf: 'clumpFront' };
  const model = { size: [2048, 2048], head3dMode: 'true3d', hairClumps: { bangs: {} },
    rigidPins: { headwear_base: pin, headwear_detail_front: paired ? pin : null }, curves: {
    face: { cx: 1039, y0: 200, R: Array(344).fill(138) },
    eyeR: { xa: 927, xb: 1002, iris: [965, 367] },
    eyeL: { xa: 1060, xb: 1131, iris: [1095, 357] },
  } };
  return createHead3D(model, [], { depth: 0.92, bodyMove: 1, yawMax: 14, upMax: 9, downMax: 13, rollMax: 10, headTilt: 0.82 }, new URLSearchParams(query));
}

test('paired pin shell leaves the face, braid and other rigs on their original surfaces', () => {
  const a = pinnedRig('hairShell=0'), b = pinnedRig();
  assert.ok(!a.hairShell && b.hairShell && !pinnedRig('', false).hairShell);
  const point = (h, layer, y) => {
    const p = [];
    h.surfMap(layer, 1014, y, p);
    return p;
  };
  for (const yaw of [-30, 0, 30]) {
    for (const h of [a, b]) h.updateHeadPose(yaw, 0, 0, false, 0, 0, { bodyX: 0, roll: 0 }, 0);
    for (const y of [117, 280, 420, 610, 845]) {
      assert.deepEqual(point(a, a.SKIN, y), point(b, b.SKIN, y));
      assert.deepEqual(point(a, a.SHELL.midHair, y), point(b, b.SHELL.midHair, y));
    }
    const dx = point(b, b.SHELL.clumpFront, 195)[0] - point(a, a.SHELL.clumpFront, 195)[0];
    assert.ok(yaw ? dx * Math.sign(yaw) > 10 : dx === 0);
    for (const pitch of [-24, 0, 24]) {
      b.updateHeadPose(yaw, pitch, 0, false, 0, 0, { bodyX: 0, roll: 0 }, 0);
      for (const x of [973, 1014, 1048]) {
        for (const y of [230, 245, 268]) {
          const root = [], skin = [];
          b.surfMap(b.SHELL.clumpFront, x, y, root);
          b.surfMap(b.SKIN, x, y, skin);
          assert.ok(Math.hypot(root[0] - skin[0], root[1] - skin[1]) < 0.1);
        }
      }
    }
  }
});

test('pin relief is neutral at rest and maintains triangle orientation on combined turns', () => {
  const h = pinnedRig();
  const frame = { ax: 1245, ay: 253, p: [1245, 253], apply(x, y, o) { o[0] = x; o[1] = y; } };
  const project = (dx, dy, petals) => {
    const out = [];
    h.projectPin(frame, petals, frame.ax + dx, frame.ay + dy, out);
    return out;
  };
  for (const yaw of [-13, 0, 13]) for (const pitch of [-12, 0, 9]) {
    const rad = Math.PI / 180;
    Object.assign(h.pose, { cr: 1, sr: 0, sinY: Math.sin(yaw * rad), cosY: Math.cos(yaw * rad), sinP: Math.sin(pitch * rad), cosP: Math.cos(pitch * rad) });
    if (yaw === 0 && pitch === 0) assert.deepEqual(project(42, 24, true), [1287, 277]);
    if (yaw !== 0) assert.ok(Math.abs(project(0, 0, true)[0] - project(0, 0, false)[0]) > 3);
    for (const petals of [false, true]) for (let x = -112; x < 92; x += 10) for (let y = -79; y < 113; y += 10) {
      const a = project(x, y, petals), b = project(x + 1, y, petals), c = project(x, y + 1, petals);
      assert.ok((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]) > 0);
    }
  }
});

test('hair contact interpolates in rest space and leaves free ends alone', () => {
  const map = { x: 10, y: 20, step: 5, w: 2, h: 2, weights: [255, 0, 0, 0] };
  assert.equal(contactWeight(map, 10, 20), 1);
  assert.equal(contactWeight(map, 12.5, 22.5), 0.25);
  assert.equal(contactWeight(map, 9, 21), 0);
  assert.equal(contactWeight(map, 10, 80), 0);
});

function rearRig(yaw = 24, true3d = false) {
  const model = { size: [640, 680], curves: { face: { cx: 320, y0: 60, R: Array(180).fill(80) } },
    autoSafeEnvelope: false, head3dMode: true3d ? 'true3d' : undefined };
  const tune = { depth: 1, bodyMove: 1, yawMax: 30, upMax: 9, downMax: 13, rollMax: 10, headTilt: 0.8, fluff: 0 };
  const h = createHead3D(model, [], tune);
  h.updateHeadPose(yaw, 0, 0, false, 0, 1 / 60, { bodyX: 0, roll: 0 }, 0);
  const physics = createHairInertiaPhysics(model, {}, h, tune, {}, { sway: 1 });
  const add = (name, props = {}, x = 80) => physics.clumpPart({ name, x, y: 60, w: 480, h: 480 },
    { g: 'back', field: true, strands: [rearGuide(320)], ...props }, () => ({ time: 0, idle: false }));
  return { h, add };
}

function rearGuide(x, width) {
  return { g: 'back', root: [x, 60], tip: [x, 540], width };
}

function projectHair(part, x, y) {
  const point = [];
  part.deform(x, y, point);
  return point;
}

test('voice frames use absolute time, preserve contact samples and release every channel at the boundary', () => {
  const tracks = { open: [0, 1, 0], jaw: [0, 0.5, 0], A: [0, 1, 0], seal: [0, 1, 0], mouthX: [-0.6, 0, 0.6] };
  const clip = { tracks, fps: 60, n_frames: 3, duration: 0.05 };
  const at = t => sampleVoiceFrame(clip, t, 0.8);
  assert.equal(at(1 / 60).mouth.ParamMouthSeal, 1);
  assert.ok(Object.values(at(2 / 60).mouth).every(Number.isFinite));
  const mid = at(1 / 120);
  assert.equal(mid.mouth.ParamMouthOpenY, 0.4);
  assert.equal(mid.mouth.ParamJawOpen, 0.2);
  assert.equal(mid.mouth.ParamA, 0.5);
  assert.equal(mid.mouth.ParamMouthX, -0.3);
  assert.equal(mid.get('eyeOpen', 0.17), 0.17);
  for (const t of [-1, clip.duration, NaN, 10]) {
    assert.equal(at(t).valid, false);
    assert.ok(Object.values(at(t).mouth).every(v => v === 0));
  }
  const old = sampleVoiceFrame({ tracks: { open: [0, 1], bite: [NaN] } }, 1 / 60).mouth;
  assert.equal(old.ParamMouthOpenY, 0.5);
  assert.deepEqual([old.ParamMouthSeal, old.ParamMouthBite, old.ParamMouthX], [0, 0, 0]);
  const seal = Array(125).fill(0);
  seal[123] = 1;
  assert.equal(sampleVoiceFrame({ fps: 60, n_frames: 125, tracks: { seal } }, 123 / 60).mouth.ParamMouthSeal, 1);
});

test('speech preserves low openings and vowel width while a seal wins over jaw, bite and press', () => {
  const drive = p => mouthIntent({}, p, {}, null, true);
  assert.equal(drive({ ParamMouthOpenY: 0.018 }).aperture, 0.018);
  const vowel = c => drive({ ParamMouthOpenY: 0.04, ['Param' + c]: 1 });
  assert.ok(vowel('I').width - vowel('U').width > 0.35);
  const pose = { ParamJawOpen: 0.95, ParamO: 1, ParamMouthPressLipOpen: 1, ParamMouthBite: 1 };
  const bite = drive(pose), seal = drive({ ...pose, ParamMouthSeal: 1 });
  assert.equal(seal.aperture, 0);
  assert.ok(Math.abs(bite.aperture - 0.12) < 1e-6);
  const curve = { xa: 0, xb: 50, U0: [0, -5, 0], L0: [0, 15, 0], C0: [0, 0, 0] };
  for (let i = 0; i <= 24; i++) {
    const a = mouthBoundary(curve, seal, i / 24, {});
    const b = mouthBoundary(curve, bite, i / 24, {});
    assert.equal(a.u, a.l);
    assert.ok(b.l >= b.u && b.l - b.u <= 0.701);
  }
});

test('contact keeps closed columns welded and leaves enough skin beyond a displaced mouth corner', () => {
  const src = readFileSync(new URL('../stage/k2d/engine.js', import.meta.url), 'utf8');
  const code = src.slice(src.indexOf('function contact()'), src.indexOf('const getP = name'));
  const lip = y => ({
    nv: 10, rim: new Float32Array(5),
    rest: [0, 0, 1, 0, 2, 0, 3, 0, 4, 0, 0, y, 1, y, 2, y, 3, y, 4, y],
    work: [0, 0, -1, 0, 2, y, 5, 0, 4, 0, 0, y, 1, y, 2, y, 3, y, 4, y],
  });
  const upper = lip(-1), lower = lip(1), closed = { alpha: 1, work: new Float32Array(40) };
  runInNewContext(code + 'contact()', {
    upper, lower, closed, lips: [upper, lower], pad: 1, cols: 3, lipCols: 5, fullGap: 10, mouthHw0: 2,
    relaxRim: bindLipArch(upper, lower, null, 5, 3),
    intent: { bite: 0, seal: 1, aperture: 0 }, lerp: (a, b, t) => a + (b - a) * t, clamp: (v, a, b) => Math.max(a, Math.min(v, b)),
  });
  assert.equal(closed.work[5], closed.work[25]);
  assert.ok(upper.work[0] < upper.work[2] && lower.work[8] > lower.work[6]);
  assert.equal(lower.work[15], 1);
});

test('the player delivers mouth channels once without stretching or rounding them again', () => {
  let pose;
  const player = Object.assign(Object.create(K2DStagePlayer.prototype), {
    _params: {}, _syncCanvasAndView() {}, k2d: { stepExternal(dt, time, p) { pose = p; } },
  });
  player.expression({ speech: true });
  const p = { ParamU: 1, ParamMouthOpenY: 0.7, ParamMouthFunnel: 0.82, ParamMouthSeal: 1,
    ParamMouthPuckerWiden: -0.8, ParamMouthX: -0.6, ParamMouthBite: 0.2, ParamMouthForm: -0.77 };
  for (const [name, value] of Object.entries(p)) player.setParameter(name, value);
  player.draw();
  assert.deepEqual([pose.expression.speech, pose.mouthWidth, pose.mouthRound], [true, 1, 0]);
  for (const [name, value] of Object.entries(p)) assert.equal(pose.p2lMouthParams[name], value);
  const idle = mouthIntent({ mouthOpen: 0 });
  assert.deepEqual([idle.seal, idle.bite, idle.lateral, idle.aperture], [0, 0, 0, 0]);
});

function lipFixture(cols, rows, notched = true) {
  const pad = 2, lipCols = cols + 2 * pad;
  const mesh = (stride, count, offset, y) => {
    const rest = new Float32Array(stride * count * 2);
    for (let r = 0; r < count; r++) {
      for (let c = 0; c < stride; c++) {
        const j = 2 * (r * stride + c), u = (c - offset) / (cols - 1);
        rest[j] = 80 * u;
        rest[j + 1] = 12 * u * (1 - u) + (notched ? 2 * Math.cos(6 * Math.PI * u) : 0) + y(r, u);
      }
    }
    return { nv: rest.length / 2, rest, work: rest.slice() };
  };
  const upper = mesh(lipCols, rows, pad, r => -8 * r);
  const lower = mesh(lipCols, rows, pad, (r, u) => 8 * r + 80 * u * (1 - u));
  const oral = mesh(cols, 3, 0, (r, u) => 40 * r * u * (1 - u));
  return { upper, lower, oral, lipCols, pad, fit: bindLipArch(upper, lower, oral, lipCols, cols) };
}

test('lip arch preserves the corners, peak gap and oral seam at different mesh densities', () => {
  for (const cols of [13, 31]) {
    const { upper, lower, oral, pad, fit } = lipFixture(cols, 4);
    fit({ aperture: 0.45, round: 0.6, bite: 0 });
    const ys = [];
    for (let i = 0; i < cols; i++) {
      const j = 2 * (i + pad) + 1;
      ys.push(upper.work[j]);
      for (const [lip, row] of [[upper, 0], [lower, 2]]) {
        assert.equal(lip.work[j - 1], lip.rest[j - 1]);
        assert.equal(lip.work[j], oral.work[2 * (row * cols + i) + 1]);
        if (i === 0 || i === cols - 1) assert.equal(lip.work[j], lip.rest[j]);
      }
    }
    const center = cols + 2 * pad;
    assert.ok(Math.abs(lower.work[center] - upper.work[center] - 20) < 1e-5);
    const curvature = ys.slice(2).map((y, i) => y - 2 * ys[i + 1] + ys[i]);
    assert.ok(Math.max(...curvature) - Math.min(...curvature) < 1e-5);
  }
});

test('corner taper contracts only the first upper strip symmetrically and leaves the fitted rim intact', () => {
  const cols = 19, a = lipFixture(cols, 4), noStrip = lipFixture(cols, 2);
  for (const m of [a, noStrip]) m.fit({ aperture: 0.45, round: 0, bite: 0 });
  const stride = a.lipCols * 2;
  for (const key of ['upper', 'lower']) {
    assert.deepEqual(a[key].work.slice(0, stride), noStrip[key].work.slice(0, stride));
  }
  assert.deepEqual(a.oral.work, noStrip.oral.work);
  const { work } = a.upper;
  for (let c = 0; c < a.lipCols; c++) {
    const j = 2 * c + 1, mirror = stride - j;
    const thickness = work[j] - work[j + stride];
    assert.ok(thickness > 0);
    assert.ok(Math.abs(thickness - (work[mirror] - work[mirror + stride])) < 1e-5);
    if (c === a.pad) assert.ok(thickness < 4);
    if (c === (a.lipCols - 1) / 2) assert.ok(thickness > 6);
    for (const lip of [a.upper, a.lower]) {
      const shift = lip.work[j] - lip.rest[j];
      for (const r of lip === a.upper ? [2, 3] : [1, 2, 3]) {
        const k = j + stride * r;
        assert.ok(Math.abs(lip.work[k] - lip.rest[k] - shift * (1 - r / 3)) < 1e-5);
      }
    }
  }
});

test('rest, sealed or biting lips and smooth seams skip arch and corner changes', () => {
  for (const [notched, aperture, bite] of [[true, 0, 0], [true, 0.3, 1], [false, 0.4, 0]]) {
    const m = lipFixture(17, 4, notched);
    m.fit({ aperture, bite, round: 1 });
    for (const lip of [m.upper, m.lower, m.oral]) assert.deepEqual(lip.work, lip.rest);
  }
});

test('a keyed mouth closes on the contact frame even after a wide vowel', () => {
  const src = readFileSync(new URL('../stage/k2d/engine.js', import.meta.url), 'utf8');
  const code = src.slice(src.indexOf('function keyMouthStep'), src.indexOf('function updateMouth'));
  const intent = mouthIntent({}, { ParamMouthSeal: 1, ParamJawOpen: 1 }, {}, null, true);
  let calls = 0;
  const keyMouth = { names: ['closed', 'a'], step: (w, dt, rate) => {
    calls++;
    assert.deepEqual([{ ...w }, dt, rate], [{ closed: 1 }, 0, 0]);
  } };
  runInNewContext(code + 'keyMouthStep(1 / 60)', { keyMouth, intent, speaking: true, kmDirect: { a: 1 } });
  assert.equal(calls, 1);
});

test('mouth overrides are frame-local and speech keeps the full vowel vector under a painted smile', () => {
  const face = { mouthOpen: 0.13, mouthForm: 0.2, mouthWidth: 1, mouthRound: 0.3 };
  const smile = { mouth: { ParamMouthOpenY: 0, ParamMouthForm: 0.75 } };
  const params = Object.freeze({ ParamMouthOpenY: 0.51, ParamU: 0.7, ParamE: 0.2, ParamMouthFunnel: 0.44 });
  const live = mouthIntent(face, params, {}, smile, true);
  assert.equal(live.open, 0.51);
  assert.equal(live.form, 0.75);
  assert.equal(live.p.ParamU, 0.7);
  assert.equal(live.p.ParamE, 0.2);
  assert.equal(live.p.ParamMouthFunnel, 0.44);
  assert.equal(mouthIntent(face, params, {}, smile).open, 0);
  const fading = mouthIntent(face, {}, {}, { name: null, mouth: { ...smile.mouth, ParamMouthFunnel: 0 } });
  assert.equal(fading.open, face.mouthOpen);
  assert.equal(fading.p.ParamMouthFunnel, face.mouthRound);
  assert.equal(fading.form, 0.75);
  assert.equal(mouthIntent(face, { ParamJawOpen: 0.4 }).open, 0.4);
  const track = mouthIntent(face, {}, { vol: 0.8, i: 0.9 });
  assert.equal(track.p.ParamI, 0.9);
  assert.equal(track.p.ParamU, 0);
  assert.equal(mouthIntent(face, { ParamMouthOpenY: 0 }).open, 0);
  assert.equal(mouthIntent(face).open, face.mouthOpen);
  assert.equal(mouthIntent(face, {}, { vol: 0, i: 1 }).total, 0);
});

test('five-point lip residual preserves authored rest, joins both edges and separates vowels', () => {
  const curve = { xa: 2, xb: 102, U0: [40, 36, 34, 36, 40], L0: [40, 48, 61, 48, 40], C0: [43, 44, 46, 44, 42] };
  const boundary = (input, u) => mouthBoundary(curve, mouthIntent(input), u, {});
  for (let i = 0; i <= 4; i++) {
    const rest = boundary({}, i / 4);
    assert.equal(rest.x, 2 + i * 25);
    assert.equal(rest.u, curve.C0[i]);
    assert.equal(rest.l, rest.u);
  }
  for (const form of [-1, 1]) {
    const closed = boundary({ mouthForm: form }, 0);
    assert.equal(closed.u, closed.l);
    assert.ok((43 - closed.u) * form > 0);
    for (let i = 0; i <= 100; i++) {
      const b = boundary({ mouthForm: form, mouthOpen: i / 100 }, 0.5);
      assert.ok(b.l >= b.u);
      assert.equal(oralDepth(b.u, b.u, b.l, 0.5), 0);
      assert.equal(oralDepth(b.l, b.u, b.l, 0.5), 0);
    }
  }
  const [a, i, u, e, o] = [...'AIUEO'].map(c => mouthIntent({ mouthOpen: 0.61 }, { ['Param' + c]: 1 }));
  assert.ok(i.width > e.width && e.width > a.width && a.width > o.width && o.width > u.width);
  assert.ok(a.aperture > o.aperture && o.aperture > e.aperture && e.aperture > u.aperture && u.aperture > i.aperture);
  assert.ok(oralDepth(47, 34, 61, 0.5) > oralDepth(47, 34, 61, 0.5, 0.38));
  for (const u of [0, 1]) assert.equal(oralDepth(47, 34, 61, u), 0);
});

test('chin drop follows the shared rim and vanishes at mouth height and on the neck', () => {
  const { h } = rearRig(0, true);
  const lip = h.CHIN_Y - 40;
  const drop = (x, y) => {
    const point = [0, 0];
    h.dropChin(x, y, lip, 5, point);
    return point[1];
  };
  assert.equal(drop(h.HX, lip), 0);
  assert.equal(drop(h.HX, h.CHIN_Y), 5);
  assert.equal(drop(h.HX, h.CHIN_Y + 0.2 * h.FACE_H), 0);
  assert.equal(drop(h.HX + h.R0, h.CHIN_Y), 0);
  const before = [], after = [];
  h.jawUndersideDeform(h.HX, h.CHIN_Y, before, lip, 0);
  h.jawUndersideDeform(h.HX, h.CHIN_Y, after, lip, 5);
  assert.ok(Math.abs(after[1] - before[1] - 5) < 1e-5);
  for (const true3d of [true, false]) {
    for (const yaw of [-24, 0, 24]) {
      const { h: rig } = rearRig(yaw, true3d);
      const lipY = rig.CHIN_Y - 40, x0 = rig.HX - 0.6 * rig.R0, w = 1.2 * rig.R0;
      const y0 = rig.CHIN_Y - 40, y1 = rig.CHIN_Y + 0.2 * rig.FACE_H, cols = 13, rows = 13;
      const pts = [];
      for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
        const pt = [0, 0];
        rig.jawUndersideDeform(x0 + (w * c) / (cols - 1), y0 + ((y1 - y0) * r) / (rows - 1), pt, lipY, 10);
        pts.push(pt);
      }
      for (let r = 0; r < rows - 1; r++) for (let c = 0; c < cols - 1; c++) {
        const i = r * cols + c;
        for (const [a, b, d] of [[i, i + 1, i + cols], [i + 1, i + cols + 1, i + cols]]) {
          const area = (pts[b][0] - pts[a][0]) * (pts[d][1] - pts[a][1]) - (pts[b][1] - pts[a][1]) * (pts[d][0] - pts[a][0]);
          assert.ok(area >= -1e-6);
        }
      }
      const center0 = [], center1 = [];
      rig.jawUndersideDeform(rig.HX, rig.CHIN_Y, center0, lipY, 0);
      rig.jawUndersideDeform(rig.HX, rig.CHIN_Y, center1, lipY, 10);
      assert.ok(center1[1] - center0[1] > 9.5);
    }
  }
});

test('rear projection agrees across crops and stays oriented through both yaw extremes', () => {
  for (const yaw of [-24, 24]) {
    const { h, add } = rearRig(yaw);
    const part = add('sheet'), other = add('crop', {}, 40);
    const single = add('one', { field: false, ...rearGuide(320) });
    const shared = add('shared', { shared: true });
    assert.notDeepEqual(projectHair(part, 400, 160), projectHair(shared, 400, 160));
    const rest = [], pos = [], n = 61;
    for (let y = 60; y <= 540; y += 8) for (let x = 80; x <= 560; x += 8) rest.push(x, y);
    part.deformMesh({ rest, pos, n: n * n });
    for (let i = 0; i < pos.length; i += 2) {
      if (i / 2 % n === n - 1 || i / 2 >= n * (n - 1)) continue;
      for (const d of [1, -1]) {
        const a = d === 1 ? i : i + 2 * (n + 1), b = a + 2 * d, c = a + 2 * n * d;
        const ux = pos[b] - pos[a], uy = pos[b + 1] - pos[a + 1];
        const vx = pos[c] - pos[a], vy = pos[c + 1] - pos[a + 1];
        assert.ok(ux * vy - uy * vx > 0.7 * 64);
        assert.ok(Math.abs(ux * vx + uy * vy) < 0.055 * Math.hypot(ux, uy) * Math.hypot(vx, vy));
      }
    }
    for (const x of [120, 240, 320, 416, 520]) {
      const j = 2 * (n * 25 + (x - 80) / 8);
      for (const p of [other, single]) {
        const [u, v] = projectHair(p, x, 260);
        assert.ok(Math.hypot(u - pos[j], v - pos[j + 1]) < 1e-4);
      }
    }
    h.reset();
    assert.equal('tw' in h.body || 'tv' in h.body, false);
  }
  const { add } = rearRig(24, true);
  assert.deepEqual(projectHair(add('a'), 360, 170), projectHair(add('b', { shared: true }), 360, 170));
});

test('rear hair still covers both neck edges during a turn without pinning the free ends', () => {
  for (const side of [-1, 1]) for (const yaw of [10, 15, 20]) {
    const { h, add } = rearRig(-side * yaw, true);
    const sheet = add('rear'), still = add('still');
    const bend = -side * 0.3;
    Object.assign(sheet.clump, { phi: bend, q1: bend, q2: bend, q3: bend });
    const x = h.HX + side * 0.6 * h.R0, rest = [], pos = [], neck = [];
    for (let y = 250; y <= 282; y += 2) rest.push(x, y);
    sheet.deformMesh({ rest, pos, n: rest.length / 2 });
    for (let i = 0; i < rest.length; i += 2) {
      const y = rest[i + 1];
      h.bodyT(x, y, neck);
      assert.ok(side * (pos[i] - neck[0]) >= 0);
      const [u, v] = projectHair(sheet, x, y);
      assert.ok(Math.hypot(u - pos[i], v - pos[i + 1]) < 1e-4);
    }
    for (const [u, v] of [[h.HX + side * 180, 266], [x, 490]]) {
      assert.ok(Math.abs(projectHair(sheet, u, v)[0] - projectHair(still, u, v)[0]) > 8);
    }
  }
});

test('full strand width controls normalized influence identically on the mesh and point paths', () => {
  function tip(width) {
    const { add } = rearRig(0);
    const part = add('sheet', { strands: [rearGuide(280, width), rearGuide(360)] });
    part.clump.q3 = 0.3;
    const mesh = { rest: [358, 500], pos: [], n: 1 };
    part.deformMesh(mesh);
    const [x, y] = projectHair(part, ...mesh.rest);
    assert.ok(Math.hypot(x - mesh.pos[0], y - mesh.pos[1]) < 1e-4);
    return Math.abs(x - 358);
  }
  const legacy = tip();
  for (const width of [80, 0, -1, NaN, Infinity]) assert.equal(tip(width), legacy);
  assert.ok(tip(20) < legacy && legacy < tip(320));
});

test('contact resolves forward references, rejects dead ends and cycles, and defaults only when absent', () => {
  const map = { x: 200, y: 60, step: 240, w: 2, h: 2, weights: [255, 255, 255, 255] };
  const { add } = rearRig();
  const rear = add('rear'), old = add('old', { contact: map });
  const targeted = add('selected', { contact: { ...map, target: 'other' } });
  const invalid = [null, '', 'missing', 'self', 'constructor'].map((target, i) =>
    add(target === 'self' ? target : 'invalid' + i, { contact: { ...map, target } }));
  invalid.push(add('bad weights', { contact: { ...map, weights: [255, 0, 256, 0] } }));
  const cycle = ['a', 'b', 'c'].map((name, i) => add(name, { contact: { ...map, target: 'bca'[i] } }));
  const mid = add('中髪', { g: 'side', shell: 'midHair', contact: map });
  const front = add('前髪', { g: 'bangs' }), other = add('other', { g: 'side', shell: 'sideL' });
  const sample = part => projectHair(part, 300, 180);
  assert.notDeepEqual(sample(front), sample(other));
  assert.notDeepEqual(sample(rear), sample(front));
  for (const p of [old, mid]) assert.deepEqual(sample(p), sample(front));
  assert.deepEqual(sample(targeted), sample(other));
  for (const p of [...invalid, ...cycle]) assert.deepEqual(sample(p), sample(rear));
});

function surfaceFixture(surface, version = 1, name = '前髪') {
  const layers = [{ name, off: 0, len: 2, surface }];
  const meta = Buffer.from(JSON.stringify({ surfaceVersion: version, layers }));
  const buf = Buffer.concat([Buffer.from('K2D10000'), meta, Buffer.alloc(6)]);
  buf.writeUInt32LE(meta.length, 4);
  return buf;
}

test('surface blocks cannot overlap the drawing or each other', () => {
  const form = { off: 2, len: 2 }, strand = { off: 4, len: 2 };
  const b = surfaceFixture({ form, strand });
  assert.deepEqual(parseK2DBundle(b).model.layers[0].surface, { form, strand });
  assert.throws(() => parseK2DBundle(b.subarray(0,-1)), /surface range/);
  for (const off of [0, 1, 3, 4]) {
    const overlap = surfaceFixture({ form: { ...form, off }, strand });
    assert.throws(() => parseK2DBundle(overlap), /Overlapping/);
  }
});

test('surface version and strand presence must match the layer domain', () => {
  const form = { off: 2, len: 2 }, strand = { off: 4, len: 2 };
  assert.throws(() => parseK2DBundle(surfaceFixture({ form }, 2)), /version/);
  for (const [s, name] of [[{ form }, '前髪'], [{ form, strand }, '首'], [{}, '首']])
    assert.throws(() => parseK2DBundle(surfaceFixture(s, 1, name)), /mismatched/);
  assert.doesNotThrow(() => parseK2DBundle(surfaceFixture({ form }, 1, '首')));
});

test('arm trim needs distinct backing even if the duplicate is recompressed',()=>{
  const w=64,h=40;
  const trim=new Uint8Array(w*h*4), liner=new Uint8Array(trim.length);
  for (let y=0;y<h;y++) for(let x=0;x<w;x++) {
    const i=4*(y*w+x), ink=x<22 ? 120 : 180;
    liner.set([160,160,160,255],i);
    if (y>=6 && y<34 && x>=8 && x<36) trim.set([ink,ink,ink,255],i);
  }
  const check=under=>copiedTrim(trim,under,w,h);
  assert.deepEqual(check(liner),[]);
  assert.deepEqual(check(new Uint8Array(trim.length)),[]);
  const copy=liner.slice();
  for(let i=0;i<trim.length;i+=4) if(trim[i+3]) copy.fill(trim[i]+5,i,i+3);
  assert.deepEqual(check(copy).map(p=>p.bbox),[[8,6,35,33]]);
  for(let i=0;i<trim.length;i+=4) if(trim[i+3]) trim.fill(160,i,i+3);
  assert.deepEqual(check(liner),[]);
});

test('trim evidence includes only matched texels of rejected components, never the entire box',()=>{
  const w=20, h=16;
  const trim=new Uint8Array(4*w*h), liner=new Uint8Array(trim.length);
  const expected=[];
  for (let y=0;y<h;y++) for (let x=0;x<w;x++) {
    const p=y*w+x;
    const ink=x%2 ? 55 : 200;
    const edge=x===0 || x===w-1 || y===0 || y===h-1;
    if (!edge && (x<5 || x>13 || y<4 || y>10)) continue;
    trim.set([ink,ink,ink,255],4*p);
    liner.set([ink,ink,ink,255],4*p);
    if (edge && x===4) liner[4*p+3]=0;
    else if (edge && x===5) liner[4*p]=0;
    else if (edge) expected.push(p);
    else {
      trim.fill(100,4*p,4*p+3);
      liner.fill(100,4*p,4*p+3);
    }
  }
  const marks = copiedTrim(trim, liner, w, h, true);
  assert.equal(marks.length, 1);
  const [{trimLocalIndices, ...summary}] = marks;
  assert.deepEqual([summary], copiedTrim(trim, liner, w, h));
  assert.deepEqual(trimLocalIndices, expected);
});

test('trim checks select a visible carrier below the ornament and sample both in trim coordinates', () => {
  const sleeve = {name:'sleeve_outer_left', x:5, y:0, w:50, h:100, limbSide:-1};
  const trim = {name:'accessory_1', x:9, y:11, w:8, h:6, limbSide:-1};
  const layers = [sleeve, {...sleeve, limbSide:1}, {...sleeve, hidden:true},
    {...sleeve, opacity:0}, {...sleeve, x:17}, trim, {...sleeve}];
  const art = new Uint8Array(8*6*4);
  for (let p = 0; p < 48; p++) art.set([p%2 ? 200 : 55, 90, 40, 255], 4*p);
  const sampled = [];
  const hits = checkSleeveTrim({layers}, (l, box) => {
    assert.equal(box, trim);
    sampled.push(l);
    return art;
  }, copiedTrim);
  assert.equal(sampled.length, 2);
  assert.equal(sampled[0], trim);
  assert.equal(sampled[1], sleeve);
  assert.deepEqual(hits, [{trim:trim.name, sleeve:sleeve.name, trimBox:[9,11,8,6],
    marks:[{bbox:[0,0,7,5], matched:48, count:48}]}]);
});

const guide = JSON.parse(readFileSync(new URL('../stage/expressions/oc_celeste.json', import.meta.url)));
function expressionRig() {
  const eye = key => ({
    key, n: 5, H: 30, visW: 64, xa: 10, cx: 42, cy: 375,
    U: [374, 362, 360, 364, 376], L: [375, 388, 390, 386, 377], Cc: [377, 382, 383, 382, 377],
  });
  const eyes = { L: eye('L'), R: eye('R') };
  const rig = createPaintedExpression(guide, eyes);
  const tick = (cue, open = 1, params = {}, acting = null) => {
    const face = { eyeL: open, eyeR: open, eyeSmile: 0, cheek: 0, browY: 0, browAngle: 0, browForm: 0,
      gazeX: 0, gazeY: 0, mouthOpen: 0, mouthForm: 0 };
    return { state: rig.step(1 / 60, cue, acting, face, 1, params), face };
  };
  return { rig, eyes, tick };
}

test('painted expressions opt in via the manifest and match their paired cheek texture', () => {
  const entries = JSON.parse(readFileSync(new URL('../stage/manifest.json', import.meta.url)));
  const entry = entries.find(e => e.id === guide.model);
  assert.ok(validGuide(guide));
  assert.equal(validGuide({ ...guide, closed: [] }), false);
  assert.equal(validGuide({ ...guide, poses: {} }), false);
  const url = new URL(entry.expressionGuide, new URL('../stage/', import.meta.url));
  assert.equal(url.pathname.split('/').at(-1), guide.model + '.json');
  url.pathname = url.pathname.replace(/\.json$/, '.png');
  const png = readFileSync(url);
  assert.deepEqual([png.readUInt32BE(16), png.readUInt32BE(20)], [guide.cheek.w, guide.cheek.h]);
  for (const id of ['guofeng_qinglan_nb3', 'obsidian_lyra', 'otome_chenzhou']) {
    assert.equal(entries.find(e => e.id === id), undefined);
  }
});

test('voice overrides a reaction, which overrides a free acting beat', () => {
  const beat = { activeBeat: 'serene_sigh' };
  assert.equal(expressionName(null, beat), 'sigh');
  beat.activeReaction = 'cheek';
  assert.equal(expressionName(null, beat), 'shy');
  assert.equal(expressionName('neutral', beat), null);
  assert.equal(expressionName('surprised', beat), 'curious');
  for (const suffix of ['', '_en']) {
    const { emotions } = JSON.parse(readFileSync(new URL('../stage/voice_oc_celeste' + suffix + '.json', import.meta.url)));
    assert.deepEqual(emotions.slice(0, 4).map(e => expressionName(e.mood, beat)), ['smile', 'curious', 'shy', 'wink']);
  }
});

test('switching painted poses preserves speech and zero weight cancels all face offsets immediately', () => {
  const { tick } = expressionRig();
  const params = Object.freeze({ ParamMouthOpenY: 0.71, ParamMouthFunnel: 0.26, ParamA: 0.88, ParamMouthForm: -0.2 });
  for (const mood of Object.keys(guide.poses)) {
    for (let i = 0; i < 32; i++) {
      const { state } = tick({ mood, speech: true }, 1, params);
      assert.equal(state.mouth.ParamMouthOpenY, params.ParamMouthOpenY);
      assert.equal(state.mouth.ParamMouthFunnel, params.ParamMouthFunnel);
      assert.ok(!('ParamA' in state.mouth));
      if (i === 31) assert.equal(state.weight, 1);
    }
    const zero = tick({ mood, weight: 0 }, 0.2, params);
    assert.equal(zero.state, null);
    assert.deepEqual(zero.face, expressionRig().tick(null, 0.2, params).face);
    assert.equal(tick(null).state, null);
  }
  const before = tick({ mood: 'shy' }).state;
  const after = tick({ mood: 'curious' }).state;
  assert.ok(before.weight > 0 && before.weight < after.weight && after.weight < 1);
  assert.ok(after.blush > 0);
});

test('a wink waits for open eyes, raises the painted arc and covers a late double blink only once', () => {
  const { eyes, tick } = expressionRig();
  const cue = { mood: 'teasing' };
  for (let i = 0; i < 18; i++) {
    const { face, state } = tick(cue, 0);
    assert.equal(state.guarded, false);
    assert.equal(face.eyeL, 0);
  }
  let closures = 0, closed = false;
  for (let i = 0; i < 120; i++) {
    const { face, state } = tick(cue, (i >= 12 && i <= 25) || (i >= 32 && i <= 49) ? 0 : 1);
    assert.ok(face.eyeL >= 0.98);
    if (face.eyeR < 0.01) {
      if (!closed) closures++;
      const { closedShift: dy, squintShift } = eyes.R;
      assert.ok(dy[2] < dy[0] && dy[2] < dy[4] && squintShift[2] < 0);
      assert.equal(eyes.L.squintShift[2], 0);
    }
    closed = face.eyeR < 0.01;
    if (i > 52) assert.equal(state.guarded, false);
  }
  assert.equal(closures, 1);
  assert.equal(tick(cue, 0).face.eyeL, 0);
});

test('all five idle expressions reuse the original beat timing and motion', () => {
  const plain = createActingDirector({ seed: 2026 });
  const enhanced = createActingDirector({ seed: 2026, painted: true });
  const seen = new Set();
  for (let i = 0; i < 3000; i++) {
    const ctx = { idle: true, externalDirector: true };
    const baseline = plain.step(0.05, i * 200, ctx);
    const actual = enhanced.step(0.05, i * 200, ctx);
    assert.equal(actual.activeBeat, baseline.activeBeat);
    assert.equal(actual.yaw, baseline.yaw);
    assert.equal(actual.irisSize, baseline.irisSize);
    const mood = expressionName(null, actual);
    if (mood) seen.add(mood);
  }
  assert.deepEqual(seen, new Set(Object.keys(guide.poses)));
});

test('dark satin cloth scales specular tint and gain by albedo instead of injecting chrome white', () => {
  assert.ok(relight.includes('let dyed = baseLin / (lum+0.035)'));
  assert.ok(relight.includes('let fiber = select(dyed, mix(vec3f(1.0),dyed,'));
  assert.ok(relight.includes("reflectance = 0.082 + 0.59*sqrt(lum)"));
  assert.doesNotMatch(relight, /mix\(base, vec3f\(1\.0\), 0\.26\)/);
});
