import { test } from 'node:test';
import assert from 'node:assert/strict';

import { SKELETON_MESH_LAYOUT, isK2D2Magic, validatePlayableSkeleton, solveChain, createSkeletonSolver,
  skinMeshVertices, checkSignedAreaFloat32 } from '../stage/k2d/skeleton.js';
import { hasHairClump, usesPaintedBlink, isEarPath, initialView, skeletonStage, createK2DEngine, parseK2D2Bundle, parseK2DBundle, shadowOrders,
  sampleVoiceFrame, mouthIntent, mouthBoundary, bindLipArch, inwardTravel, irisOffset, eyeProjection, garmentAlpha, bakeClip, createBust } from '../stage/k2d/engine.js';
import { clothFlex, garmentMotion, bustOutline } from '../stage/k2d/cloth.js';
import { ornamentVolume } from '../stage/k2d/ornament_volume.js';
import { runtimeIR } from '../stage/k2d/layer_ir.js';
import { scalpForRig } from '../stage/k2d/scalp_k2d.js';

function framed(header, payload = [], magic = 'K2D2') {
  const meta = Buffer.from(header);
  const data = Buffer.concat([Buffer.from(magic), Buffer.alloc(4), meta, Buffer.from(payload)]);
  data.writeUInt32LE(meta.length, 4);
  return data;
}

const testAxes = { axes:{ u:[0,-1], s:[1,0] } };
const tick120 = 1/120;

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

const header = {
  domain: 'fabric', mat: [0.64, 0, 0.48, 0], weight: 0.7, rigidity: 0.22,
  attach: { frame: 'body', anchor: [0.5, 0.35], parent: 'shirt', occluded: false,
    edges: [{ neighbor: 'shirt', kind: 'fixed', underlap_px: 3 }] },
  seamGroup: 7, occluder: false,
};

function playable() {
  const weights = { id:'weights', off:2, len:32 };
  const binding = { id:'b', slice:'a', grid:{nx:1,ny:1}, palette:['pelvis'], weights };
  const skeleton = { ...testRig(), version:1, slices:['a','z'], drawOrder:['z','a'], bindings:[binding] };
  const layer = { x:0,y:0,w:10,h:10,len:1 };
  const layers = [
    { ...layer, slice:'a', id:0, name:'panel', off:0, ir:{...header,role:2} },
    { ...layer, slice:'z', id:1, name:'trim', off:1, ir:{...header,role:0,rigidity:1,amodal:'seam',
      attach:{...header.attach,parent:'a',mode:'rigid'}} },
  ];
  const payload = Uint8Array.from({length:34},(_,i) => i%8 === 6 ? 255 : 0);
  return { doc:{magic:'K2D2',skeleton,layers,payloadSize:payload.length}, payload };
}

test('K2D2 respects view bounds, validates every span and orders layers by slice', async () => {
  const {doc,payload} = playable();
  const bytes = framed(JSON.stringify(doc),payload);
  const view = Buffer.concat([Buffer.alloc(3),bytes,Buffer.alloc(7)]).subarray(3,3+bytes.length);
  assert.ok(isK2D2Magic(view));
  const bundle = await parseK2D2Bundle(view);
  assert.deepEqual(bundle.layers.map(l => l.slice),['z','a']);
  assert.deepEqual(bundle.blocks.get('weights'),new Uint8Array(payload.subarray(2)));
  for (const size of [0,4,7,8,bytes.length-1]) await assert.rejects(parseK2D2Bundle(view.subarray(0,size)));
  for (const mutate of [
    d => d.magic = 'K2D1', d => d.payloadSize++, d => d.skeleton.drawOrder.reverse().fill('a'),
    d => d.skeleton.slices.pop(), d => d.layers[1].slice = 'a', d => d.layers[1].slice = 'b',
    d => d.layers[0].off = -1, d => d.layers[1].off = 2, d => d.layers[1].len = 0.5,
    d => d.skeleton.bindings[0].weights.off++, d => d.skeleton.bindings[0].grid.ny++,
    d => d.skeleton.bindings[0].mask = {id:'mask',off:0,len:1},
    d => d.stage = {lowerRig:null}, d => d.skeleton.lowerRig = {}, d => d.surfaceVersion = 1,
  ]) {
    const copy = structuredClone(doc);
    mutate(copy);
    await assert.rejects(parseK2D2Bundle(framed(JSON.stringify(copy),payload)));
  }
});

test('surface blocks cannot intersect an image or a binding', async () => {
  const {doc,payload} = playable();
  const data = [...payload,0,0,0];
  doc.payloadSize = data.length;
  doc.surfaceVersion = 1;
  doc.layers[0].ir.domain = 'hair';
  doc.layers[0].surface = {form:{off:34,len:1},strand:{off:35,len:1}};
  doc.layers[1].surface = {form:{off:36,len:1}};
  const parse = () => parseK2D2Bundle(framed(JSON.stringify(doc),data));
  assert.equal((await parse()).surfaceVersion,1);
  for (const off of [0,1,2,33,34,36,37]) {
    doc.layers[0].surface.strand.off = off;
    await assert.rejects(parse());
  }
});

test('stage shares authored material and motion data and attaches by slice, independent of paint order', async () => {
  const {doc,payload} = playable();
  const st = skeletonStage(await parseK2D2Bundle(framed(JSON.stringify(doc),payload)));
  const [trim,panel] = st.model.layers;
  for (const l of [trim,panel]) assert.deepEqual(l.runtime,runtimeIR(l,400));
  const r = trim.runtime;
  assert.deepEqual([r.authored,r.role,r.amodal,r.fixedGroup,r.seamGroup,r.rigidity,r.root,trim.rigidity],
    [true,0,'seam',7,7,1,1,'rigid']);
  assert.equal(panel.runtime.role,2);
  assert.deepEqual(shadowOrders([panel,trim]),[1,1]);
  const parent = st.bind({makeMesh:(pos,uv,idx) => ({pos,uv,idx})},panel,st.bindings.get('a'));
  const child = { L:trim,mesh:{n:1,rest:[5,5],pos:[]} };
  assert.deepEqual(st.ordered([child,parent]),[parent,child]);
  parent.mesh.pos.set([3,4,13,4,3,14,13,14]);
  child.deformMesh();
  assert.deepEqual(child.mesh.pos,[8,9]);
  trim.ir.attach.parent = panel.name;
  const other = { L:trim };
  assert.equal(st.ordered([other,parent])[0],other);
});

test('explicit zero role wins over names and incomplete material records keep their hem fallback', () => {
  const layer = {id:0,name:'lower_garment_base',dressHem:true};
  for (const [ir,role] of [[{...header,role:0},0],[{...header,role:3},3],[{role:2},2],[{},1]]) {
    const stage = skeletonStage({layers:[{...layer,ir}],skeleton:{...testRig(),bindings:[]}});
    assert.equal(stage.model.layers[0].runtime.role,role);
  }
});

test('K2D2 rejects duplicate layer IDs and oversized dimensions before image or canvas access', async () => {
  for (const patch of [{id:1}, {w:16385}, {h:16385}, {w:16384,h:16385}]) {
    const {doc,payload} = playable();
    Object.assign(doc.layers[0],patch);
    const bundleBytes = framed(JSON.stringify(doc),payload);
    await assert.rejects(createK2DEngine(null,{query:new URLSearchParams(),bundleBytes}), /layer (id|dimensions)/);
  }
});

function bundle(off, len) {
  const meta = Buffer.from(JSON.stringify({ layers: [{ off, len }] }));
  const buf = Buffer.concat([Buffer.from('K2D10000'), meta, Buffer.alloc(6)]);
  buf.writeUInt32LE(meta.length, 4);
  return buf;
}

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

test('failed captures consume certified braking states one by one and roll back events and dynamics', () => {
  const solver = createSkeletonSolver(testRig(),{limits:[{amax:120,vmax:100}]});
  const before = solver.step(6*tick120,{drag:[50,0],cursor:3,rng:42,w:0.4});
  nearValue(before.v[0],6);
  const snapshot = structuredClone(before.dynamics);
  for (let k=1; k<=7; k++) {
    const frame = solver.step(tick120,{contacts:[lock('neck',[0,0])],cursor:8,rng:99,w:-1});
    nearValue(frame.v[0],Math.max(6-k,0));
    assert.equal(frame.cursor,3);
    assert.equal(frame.rng,42);
    assert.deepEqual(frame.contacts,[]);
    assert.deepEqual(frame.dynamics,snapshot);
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

function armSolver(reg,contacts=[],length=160) {
  const joint = (id,parent,x,y,dx,dy) => ({id,parent,rest:[x/400,y/400],local:[dx/400,dy/400,0]});
  const bones = [joint('pelvis',null,200,200,200,200),joint('neck','pelvis',200,80,0,-120),
    joint('shoulder_R','pelvis',240,100,40,-100),joint('shoulder_L','pelvis',160,100,-40,-100),
    joint('elbow_L','shoulder_L',160,100+length/2,0,length/2),joint('wrist_L','elbow_L',160,100+length,0,length/2)];
  const chains = [{id:'arm',root:'shoulder_L',mid:'elbow_L',end:'wrist_L',sigma:1,z0:.08,foldPole:[1,0]}];
  return createSkeletonSolver({canvas:{w:400,h:400},reg,bones,chains,contacts},
    {motion:{speed:145,acceleration:1300}});
}

test('only a full skeletal view defaults to the midpoint between pelvis and lower knee', () => {
  const head = {HX:200, FACE_TOP:40, FACE_H:80, S:1}, view = {cx:200,cy:200,half:210};
  const full = {solver:createSkeletonSolver(twoFeet())}, bust = {solver:armSolver()};
  const read = (stage,query='',mv=view,h=head) => initialView({view:mv},stage,new URLSearchParams(query),h);
  assert.deepEqual(read(full),{cx:200,cy:122.5,half:122.5});
  for (const stage of [null,bust]) {
    assert.deepEqual(read(stage),view);
    assert.deepEqual(read(stage,'half=80'),view);
  }
  assert.deepEqual(read(full,'cy=190'),{...view,cy:190});
  assert.deepEqual(read(full,'half=201'),{...view,half:201});
  assert.deepEqual(read(full,'zoom=2'),{...view,half:105});
  assert.deepEqual(read(full,'',{...view,half:100}),{...view,half:100});
  assert.deepEqual(read(full,'',view,{...head,FACE_H:2}),view);
});

test('invalid half-height overrides fall back to a positive authored or scaled view', () => {
  const stage = {solver:createSkeletonSolver(twoFeet())};
  for (const half of ['0','-1','NaN','Infinity']) {
    const q = new URLSearchParams({half}), head = {FACE_H:80,S:2};
    assert.equal(initialView({view:{half:210}},stage,q,head).half,210);
    assert.equal(initialView({},stage,q,head).half,2120);
  }
});

function dragRig(legs) {
  const rig = twoFeet();
  if (legs) rig.canvas = {w:2048,h:2048};
  else {
    rig.bones.length = 2;
    rig.chains = [];
    rig.contacts = [lock('pelvis',undefined,'anchor_pelvis_0')];
  }
  rig.bones[1].parent = 'chest';
  rig.bones[1].local[1] = -.05;
  rig.bones.push({id:'spine',parent:'pelvis',rest:[.5,.4],local:[0,-.1,0]},
    {id:'chest',parent:'spine',rest:[.5,.25],local:[0,-.15,0]},
    {id:'shoulder_L',parent:'chest',rest:[.4,.25],local:[-.1,0,0]},
    {id:'elbow_L',parent:'shoulder_L',rest:[.4,.45],local:[0,.2,0]},
    {id:'wrist_L',parent:'elbow_L',rest:[.4,.65],local:[0,.2,0]});
  rig.chains.push({id:'arm',root:'shoulder_L',mid:'elbow_L',end:'wrist_L',sigma:1,z0:.08,foldPole:[1,0]});
  return {...rig,bindings:[]};
}

for (const legs of [false,true]) test(legs ? 'planted legs keep swinging wrists within motion bounds' :
  'pelvis anchors cancel root travel before testing upper-body motion', () => {
  for (const step of [false,true]) {
    const {solver} = skeletonStage({layers:[],skeleton:dragRig(legs)});
    let travel = 0;
    for (let f=0;f<180;f++) {
      const phase = 2*Math.PI*f/180;
      const x = solver.rig.L*(step ? .02 : (legs ? .03 : .01)*Math.sin(phase));
      const w = legs ? 0 : (step ? .5 : .5*Math.sin(phase));
      const frame = solver.step(1/60,{drag:[x,0],w,breath:0});
      assert.equal(frame.anchorError,0);
      if (!legs) assert.deepEqual(frame.bones.get('pelvis').p,[200,200]);
      const wrist = frame.bones.get('wrist_L');
      travel = Math.max(travel,Math.abs(wrist.p[0]-wrist.rest[0]));
      const prev = frame.previous.get('wrist_L');
      assert.ok(Math.hypot(...wrist.velocity) <= 145 && Math.abs(wrist.spin) <= 12);
      assert.ok(Math.hypot(...wrist.velocity.map((v,i) => v-prev.velocity[i])) <= 1300*tick120);
      assert.ok(Math.abs(wrist.spin-prev.spin) <= 180*tick120);
    }
    assert.ok(travel > 0);
    assert.equal(solver.stats.rejected,0);
    assert.equal(solver.stats.fallbacks,0);
  }
});

test('step drags and anchored pelvices couple spine lag to actual pelvis motion without backward whip', () => {
  const rig = dragRig(true);
  const byId = Object.fromEntries(rig.bones.map(b => [b.id,b]));
  byId.spine.rest = byId.pelvis.rest.slice();
  byId.spine.local = [0,0,0];
  byId.chest.rest = [.5,.4];
  byId.chest.local = [0,-.1,0];
  for (const id of [rig.bones[1].id,'shoulder_L','elbow_L','wrist_L']) byId[id].rest[1] += .15;
  for (const amp of [.02,.05]) {
    const {solver} = skeletonStage({layers:[],skeleton:rig},{motion:{speed:145*2.5,acceleration:1300*2.5}});
    for (let f=0;f<180;f++) {
      const frame = solver.step(1/60,{drag:[f >= 12 ? amp*solver.rig.L : 0,0],w:0,breath:false});
      const chest = frame.bones.get('chest'), pelvis = frame.bones.get('pelvis'), spine = frame.bones.get('spine');
      assert.ok(chest.p[0]-chest.rest[0] >= -1e-9);
      assert.ok(Math.abs(spine.angle-pelvis.angle) < .1);
    }
    assert.equal(solver.stats.rejected,0);
    assert.equal(solver.stats.fallbacks,0);
  }
  const {solver:pinned} = skeletonStage({layers:[],skeleton:dragRig(false)});
  for (let f=0;f<60;f++) {
    const frame = pinned.step(1/60,{drag:[.02*pinned.rig.L,0],w:0,breath:false});
    assert.deepEqual(frame.bones.get('chest').p,frame.bones.get('chest').rest);
  }
  assert.equal(pinned.stats.rejected,0);
  assert.equal(pinned.stats.fallbacks,0);
});

test('compact trunks, long legs and inverted rigs settle in their own spine frames', () => {
  for (const [torso,leg] of [[.05,.4],[.2,.6],[.3,.4]]) {
    const rig = twoFeet();
    for (const b of rig.bones) {
      if (b.id === 'neck') b.local[1] = -torso;
      if (/^(foot|knee)_/.test(b.id)) b.local[1] = leg/2;
      if (b.parent) b.rest[1] = rig.bones.find(p => p.id === b.parent).rest[1]+b.local[1];
    }
    for (const deg of [0,37,90,180]) {
      const c = Math.cos(deg*Math.PI/180), s = Math.sin(deg*Math.PI/180);
      const solver = createSkeletonSolver({...rig,reg:[c,-s,0,s,c,0]},{motion:{speed:145,acceleration:1300}});
      for (let i=0;i<480;i++) {
        const frame = solver.step(tick120,{w:1,breath:0});
        assert.ok(frame.q.every(Number.isFinite));
        assert.equal(frame.anchorError,0);
      }
      nearValue(solver.state.q[0],4);
      nearValue(solver.state.bones.get('pelvis').angle,-4/(400*(torso+leg+.025)));
      assert.equal(solver.stats.fallbacks,0);
    }
  }
});

test('a longer hanging arm settles slower under critical damping with zero ringing or step rebound', () => {
  const measure = length => {
    const solver = armSolver(undefined,[],length);
    for (let i=0;i<120;i++) assert.equal(solver.step(tick120,{drag:[1,0],breath:0}).dynamics.arms.shoulder_L.x,0);
    let halfAt = -1, ang = 0;
    for (let i=0;i<180;i++) {
      ang = solver.step(1/60,{armRad:{shoulder_L:0.03},breath:0}).bones.get('shoulder_L').angle;
      assert.ok(Number.isFinite(ang) && ang <= 0.03+1e-9); if (halfAt < 0 && ang >= 0.015) halfAt = i;
    }
    nearValue(ang,0.03,1e-4);
    for (let i=0;i<360;i++) {
      ang = solver.step(1/60,{armRad:{shoulder_L:0},breath:0}).bones.get('shoulder_L').angle;
      assert.ok(Number.isFinite(ang) && ang >= -1e-9, `negative rebound ${ang} at f=${i}`);
    }
    assert.equal(solver.stats.fallbacks,0); nearValue(ang,0,1e-6); return halfAt;
  };
  assert.ok(measure(240) > measure(80));
});

test('only the shoulder with a hanging chain tracks armRad equivariantly with zero drag whip', () => {
  for (const reg of [undefined,[-1,0,400,0,1,0],[0,-1,400,1,0,0]]) {
    const solver = armSolver(reg), [x,y] = solver.rig.S, sgn = solver.rig.handedness, restDynamics = structuredClone(solver.state.dynamics);
    for (let i=0;i<180;i++) { const d = Math.min(i/60,1)*8, {bones} = solver.step(tick120,{drag:[x*d,y*d],breath:0}); assert.equal(bones.get('shoulder_L').angle,0); assert.equal(bones.get('shoulder_R').angle,0); }
    for (let i=0;i<180;i++) { const {bones} = solver.step(1/60,{armRad:{shoulder_L:0.03},breath:0}); assert.equal(bones.get('shoulder_R').angle,0); nearValue(bones.get('wrist_L').angle,bones.get('shoulder_L').angle); }
    for (let i=0;i<240;i++) { const ang = sgn*solver.step(1/60,{armRad:{shoulder_L:0},breath:0}).bones.get('shoulder_L').angle; assert.ok(ang >= -1e-9); if (i===239) nearValue(ang,0,1e-5); }
    assert.equal(solver.stats.rejected,0); solver.step(tick120,{user:{body:0}});
    assert.deepEqual(solver.state.dynamics,restDynamics); assert.deepEqual(solver.reset().dynamics,restDynamics);
  }
});

test('pelvis and chest counter-rotate by shift over height unless explicitly driven', () => {
  for (const [kp,kc] of [[undefined,undefined],[-.04,undefined],[0,0],[.01,.02]]) {
    const rig = twoFeet();
    rig.bones.push({id:'chest',parent:'pelvis',rest:[.5,.25],local:[0,-.25,0]});
    const solver = createSkeletonSolver(rig,{kp,kc});
    for (let i=0;i<480;i++) solver.step(tick120,{w:1,breath:0});
    const angle = kp ?? -4/290;
    nearValue(solver.state.bones.get('pelvis').angle,angle);
    nearValue(solver.state.bones.get('chest').angle,kc ?? -angle);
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

test('a pinned rigid child holds both sole points while the ankle turns under load', () => {
  for (const flip of [1,-1]) {
    const rig = twoFeet();
    rig.reg = [flip,0,flip<0 ? 400 : 0,0,1,0];
    for (const {end,id} of rig.chains) {
      const sole = 'sole_'+id, [x,y] = rig.bones.find(b => b.id===end).rest;
      const drop = id==='L' ? 0 : .05;
      rig.bones.push({id:sole,parent:end,rest:[x,y+drop],local:[0,drop,0]});
      for (const dx of [-12,18]) rig.contacts.push({...lock(sole,undefined,sole+dx),local:[dx/400,.05-drop]});
    }
    const bare = createSkeletonSolver({...rig,contacts:rig.contacts.slice(0,2)});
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
  const closed = eyeProjection({ ...eye, open: 0 }, pose, 1);
  assert.equal(Math.hypot(closed.detail, closed.far, closed.glintX, closed.pupilY), 0);
});

test('iris offsets use the drawn directional travel and inward foreshortening', () => {
  const eye = { key: 'R', group: { sx: 1 }, gxNeg: 8, gxPos: 6, gyUp: 4, gyDown: 6 };
  const partner = { group: { sx: 0.75 } };
  assert.deepEqual(irisOffset({ ...eye, gx: 1, gy: -0.5 }, partner), [4.5, -2]);
  assert.deepEqual(irisOffset({ ...eye, gx: -1, gy: 0.5 }, partner), [-8, 3]);
});

test('narrow eyes keep natural inward travel without burying tight inner corners or crossing the other eye', () => {
  for (const width of [35, 38]) assert.ok(inwardTravel(width, 0, 7) >= width * 0.11 && inwardTravel(width, 0, 7) <= width * 0.14);
  for (let width = 8; width <= 160; width++) {
    const travel = inwardTravel(width, 15, 12);
    assert.ok(travel <= width * 0.19 && travel < 12);
    if (width >= 64) assert.equal(travel, Math.min(width * 0.19, Math.max(width * 0.11, 15 * 0.65), 12 * 0.84));
  }
});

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
  assert.equal(seal.aperture, 0); assert.ok(Math.abs(bite.aperture - 0.12) < 1e-6);
  const curve = { xa: 0, xb: 50, U0: [0, -5, 0], L0: [0, 15, 0], C0: [0, 0, 0] };
  for (let i = 0; i <= 24; i++) {
    const a = mouthBoundary(curve, seal, i / 24, {}), b = mouthBoundary(curve, bite, i / 24, {});
    assert.equal(a.u, a.l); assert.ok(b.l >= b.u && b.l - b.u <= 0.701);
  }
});

function lipFixture(cols, rows, notched = true) {
  const pad = 2, lipCols = cols + 2 * pad, mesh = (stride, count, offset, y) => {
    const rest = new Float32Array(stride * count * 2);
    for (let r = 0; r < count; r++) for (let c = 0; c < stride; c++) {
      const j = 2 * (r * stride + c), u = (c - offset) / (cols - 1);
      rest[j] = 80 * u; rest[j + 1] = 12 * u * (1 - u) + (notched ? 2 * Math.cos(6 * Math.PI * u) : 0) + y(r, u);
    }
    return { nv: rest.length / 2, rest, work: rest.slice() };
  };
  const upper = mesh(lipCols, rows, pad, r => -8 * r), lower = mesh(lipCols, rows, pad, (r, u) => 8 * r + 80 * u * (1 - u));
  const oral = mesh(cols, 3, 0, (r, u) => 40 * r * u * (1 - u));
  return { upper, lower, oral, lipCols, pad, fit: bindLipArch(upper, lower, oral, lipCols, cols) };
}

test('lip arch preserves the corners, peak gap and oral seam at different mesh densities', () => {
  for (const cols of [13, 31]) {
    const { upper, lower, oral, pad, fit } = lipFixture(cols, 4), ys = [], center = cols + 2 * pad;
    fit({ aperture: 0.45, round: 0.6, bite: 0 });
    for (let i = 0; i < cols; i++) {
      const j = 2 * (i + pad) + 1; ys.push(upper.work[j]);
      for (const [lip, row] of [[upper, 0], [lower, 2]]) {
        assert.equal(lip.work[j - 1], lip.rest[j - 1]); assert.equal(lip.work[j], oral.work[2 * (row * cols + i) + 1]);
        if (i === 0 || i === cols - 1) assert.equal(lip.work[j], lip.rest[j]);
      }
    }
    assert.ok(Math.abs(lower.work[center] - upper.work[center] - 20) < 1e-5);
    assert.ok(Math.max(...ys.slice(2).map((y, i) => y - 2 * ys[i + 1] + ys[i])) - Math.min(...ys.slice(2).map((y, i) => y - 2 * ys[i + 1] + ys[i])) < 1e-5);
  }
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
  for (const k of [1, 2]) assert.ok(flex((x, y) => [x*k + 41, y*k - 25]).every(v => v === 0));
});

test('cloth slope reverses under opposing shear and stays continuous at grid edges', () => {
  for (const scale of [0.125, 500]) {
    const a = flex((x, y) => [x, y + scale*x]);
    const b = flex((x, y) => [x, y - scale*x]);
    assert.ok(a.every((v, i) => v === -b[i] && v === a[i % 2] && v > 0 && v < 0.334));
  }
});

test('drape anchors the waist, responds to mass and never stretches rigid layers', () => {
  const layer = { name: 'lower_garment_base', dressHem:true, x: 0, y: 10, w: 100, h: 100 }, rest = [0, 10, 50, 35, 100, 110];
  const motion = garmentMotion(), pose = patch => {
    const ir = runtimeIR({ ...layer, ir: { ...header, ...patch } }, 100), mesh = { columns: 3, rest, pos: rest.slice() };
    motion.apply(mesh, layer, ir.role, ir); return mesh.pos;
  };
  motion.step(0, 0, 0, 1, 0);
  for (let i = 0; i < 15; i++) motion.step(1 / 60, i * 1000 / 60, 1, 1, 0);
  const free = pose({});
  assert.deepEqual(free.slice(0, 4), rest.slice(0, 4)); assert.ok(Math.abs(free[4] - rest[4]) > 1);
  assert.notDeepEqual(pose({ weight: 0 }), pose({ weight: 1 })); assert.deepEqual(pose({ rigidity: 1 }), rest);
  motion.reset(); assert.deepEqual(pose({}), rest);
});

test('rigid quarter turns have zero fabric strain and a pinned skirt cannot lift', () => {
  const mesh = { rest:[0,0,10,0,0,10,10,10], pos:[30,20,30,30,20,20,20,30], nv:4, columns:2, materialBasis:[0,-1,1,0] };
  const slopes = new Float32Array(8), drape = garmentMotion(), before = mesh.pos.slice();
  clothFlex(mesh,slopes,0); assert.ok(slopes.every(v => v === 0));
  drape.step(1/60,0,0,1,1); drape.step(1/60,17,1,1,1);
  drape.apply(mesh,{x:0,y:0,w:10,h:14,name:''},1,{},[1,1,0,1]);
  assert.deepEqual(mesh.pos.slice(4,6),before.slice(4,6)); assert.notDeepEqual(mesh.pos.slice(6),before.slice(6));
});

test('flow-only hairClumps entries do not route layers into strand-curve clump physics', () => {
  assert.deepEqual([null, {}, { flow: { w: 4, h: 4 } }, { field: true }].map(hasHairClump), [false, false, false, false]);
  assert.deepEqual([{ field: true, strands: [] }, { root: [0, 0], tip: [0, 10] }].map(hasHairClump), [true, true]);
});

test('paintedBlink disables sclera squash only when closed curve or upper-lid skin exists', () => {
  assert.deepEqual([[false,true,true],[true,false,false],[true,true,false],[true,false,true],[true,true,true]].map(a => usesPaintedBlink(...a)),
    [false, false, true, true, true]);
});

test('earring path falls back alongside ear path when unconfigured', () => {
  assert.deepEqual(['頭/耳', '頭/耳飾', '頭/前髪', '', undefined].map(isEarPath), [true, true, false, false, false]);
});

test('ordered leaves head-frame and head-path attachments off body trim binding while keeping same-frame body trims', async () => {
  const {doc,payload} = playable();
  const st = skeletonStage(await parseK2D2Bundle(framed(JSON.stringify(doc),payload)));
  const panel = st.model.layers[1];
  const makeParent = () => st.bind({makeMesh:(pos,uv,idx) => ({pos,uv,idx})},panel,st.bindings.get('a'));
  const makeChild = (frame,mode,path) => ({
    L:{ path,runtime:{ attach:{ parent:'a',frame,mode } } },
    mesh:{ n:1,rest:[5,5],pos:[] },
  });
  for (const [frame,mode,path] of [['head','rigid','頭/顔/輪郭'],['head','fitted',''],
    [undefined,'rigid','頭/顔/輪郭'],['body','rigid','後ろ髪'],[undefined,'fitted','結び髪/三つ編み'],['body','rigid','表情差分/赤面']]) {
    const parent = makeParent(), child = makeChild(frame,mode,path);
    assert.deepEqual(st.ordered([child,parent]),[child,parent]);
    assert.deepEqual([child.trimSupport,child.deformMesh,parent.supportsTrim],[undefined,undefined,undefined]);
  }
  const parent = makeParent(), trim = makeChild('body','fitted','上半身/リボン');
  assert.deepEqual(st.ordered([trim,parent]),[parent,trim]);
  assert.equal(trim.trimSupport,parent); assert.equal(parent.supportsTrim,true);
  parent.mesh.pos.set([3,4,13,4,3,14,13,14]);
  trim.deformMesh();
  assert.deepEqual(trim.mesh.pos,[8,9]);
});

test('scalpForRig admits pipeline-free rigs backed by rigid 後頭部 without altering nb3 or unbacked rigs', () => {
  const prev = globalThis.document, had = Object.hasOwn(globalThis, 'document');
  const rgba = new Uint8ClampedArray(80 * 80 * 4);
  for (let y = 0; y < 80; y++) for (let x = 10; x < 70; x++) rgba[4 * (y * 80 + x) + 3] = 255;
  globalThis.document = { createElement: () => ({ width: 0, height: 0,
    getContext: () => ({ drawImage() {}, getImageData: () => ({ data: rgba }) }) }) };
  try {
    const face = { x: 0, y: 0, w: 200, h: 300, img: {} };
    const head = { isTrue3D: true, HX: 100, FACE_H: 200, FACE_TOP: 50, CHIN_Y: 250, R0: 80, PY: 140 };
    const hairClumps = { '後ろ髪': { g: 'back', field: {} } };
    assert.ok(scalpForRig({ pipeline: 'nb3', hairClumps }, { '輪郭ベース': face }, head));
    assert.ok(scalpForRig({ hairRigid: ['後頭部'], hairClumps }, { '輪郭ベース': face, '後頭部': {} }, head));
    assert.equal(scalpForRig({ hairRigid: ['後頭部'], hairClumps }, { '輪郭ベース': face }, head), null);
    assert.equal(scalpForRig({ hairClumps }, { '輪郭ベース': face, '後頭部': {} }, head), null);
    assert.equal(scalpForRig({ hairClumps }, { '輪郭ベース': face }, head), null);
    assert.equal(scalpForRig({ hairRigid: ['後頭部'], hairClumps }, { '輪郭ベース': face, '後頭部': {} }, { ...head, isTrue3D: false }), null);
    assert.equal(scalpForRig({ hairRigid: ['後頭部'], hairClumps: {} }, { '輪郭ベース': face, '後頭部': {} }, head), null);
  } finally {
    if (had) globalThis.document = prev; else delete globalThis.document;
  }
});

test('supersampled layer images scale to logical bounds in alpha sampling, braid silhouette, and clip baking', () => {
  const prevDoc = globalThis.document, hadDoc = Object.hasOwn(globalThis, 'document');
  const prevOff = globalThis.OffscreenCanvas, hadOff = Object.hasOwn(globalThis, 'OffscreenCanvas');
  const calls = [];
  const makeCanvas = (w = 0, h = 0) => {
    const c = { width: w, height: h, ops: [] };
    const ctx = { globalCompositeOperation: 'source-over',
      drawImage(...args) { c.ops.push({ op: this.globalCompositeOperation, args }); },
      getImageData: (x, y, rw, rh) => ({ data: new Uint8ClampedArray(rw * rh * 4) }) };
    c.getContext = () => ctx; calls.push(c); return c;
  };
  globalThis.document = { createElement: () => makeCanvas() };
  globalThis.OffscreenCanvas = function (w, h) { return makeCanvas(w, h); };
  try {
    const img4 = { width: 80, height: 40 }, img1 = { width: 20, height: 10 };
    assert.equal(garmentAlpha({ w: 20, h: 10, img: img4 }).length, 20 * 10 * 4);
    assert.deepEqual(calls[0].ops, [{ op: 'source-over', args: [img4, 0, 0, 20, 10] }]);
    garmentAlpha({ w: 20, h: 10, img: img1 });
    assert.deepEqual(calls[1].ops, [{ op: 'source-over', args: [img1, 0, 0, 20, 10] }]);
    const braidImg = { width: 80, height: 160 };
    ornamentVolume('braid', { x: 0, y: 0, w: 20, h: 40, img: braidImg },
      { n: 1, rest: new Float32Array([10, 20]), pos: new Float32Array([10, 20]) }, { pose: { sinY: 0, sinP: 0, cr: 1, sr: 0 }, R0: 80 });
    assert.deepEqual([calls[2].width, calls[2].height], [20, 40]);
    assert.deepEqual(calls[2].ops, [{ op: 'source-over', args: [braidImg, 0, 0, 20, 40] }]);
    const l2 = { x: 10, y: 20, w: 50, h: 40, img: { width: 100, height: 80 } }, l2Src = l2.img;
    const b1 = { x: 0, y: 10, w: 100, h: 80, img: { width: 100, height: 80 } };
    bakeClip(l2, b1);
    assert.equal(l2.img, calls[3]); assert.deepEqual([l2.img.width, l2.img.height], [100, 80]);
    assert.deepEqual(l2.img.ops, [{ op: 'source-over', args: [l2Src, 0, 0, 100, 80] }, { op: 'destination-in', args: [b1.img, -20, -20, 200, 160] }]);
    const l1 = { x: 10, y: 20, w: 50, h: 40, img: { width: 50, height: 40 } }, l1Src = l1.img;
    const b4 = { x: 0, y: 10, w: 100, h: 80, img: { width: 400, height: 320 } };
    bakeClip(l1, b4);
    assert.deepEqual([l1.img.width, l1.img.height], [50, 40]);
    assert.deepEqual(l1.img.ops, [{ op: 'source-over', args: [l1Src, 0, 0, 50, 40] }, { op: 'destination-in', args: [b4.img, -10, -10, 100, 80] }]);
    const l4 = { x: 10, y: 20, w: 50, h: 40, img: { naturalWidth: 200, naturalHeight: 160, width: 50, height: 40 } }, l4Src = l4.img;
    bakeClip(l4, { x: 0, y: 10, w: 100, h: 80, img: { width: 200, height: 160 } });
    assert.deepEqual([l4.img.width, l4.img.height], [200, 160]);
    assert.equal(l4.img.ops[0].args[0], l4Src);
    assert.deepEqual(l4.img.ops[1].args.slice(1), [-40, -40, 400, 320]);
  } finally {
    if (hadDoc) globalThis.document = prevDoc; else delete globalThis.document;
    if (hadOff) globalThis.OffscreenCanvas = prevOff; else delete globalThis.OffscreenCanvas;
  }
});

test('createK2DEngine validates surface.form and strand dimensions against decoded bitmap pixels', async () => {
  const prevNav = Object.getOwnPropertyDescriptor(globalThis, 'navigator');
  const prevBmp = globalThis.createImageBitmap, hadBmp = Object.hasOwn(globalThis, 'createImageBitmap');
  let sizes, closed, seen, stop, timer;
  Object.defineProperty(globalThis, 'navigator', { configurable: true,
    value: { gpu: { requestAdapter: () => new Promise((_, rej) => { stop = rej; }) } } });
  globalThis.createImageBitmap = async (blob) => {
    const [id] = new Uint8Array(await blob.arrayBuffer()), [width, height] = sizes[id];
    if (++seen === sizes.length - 1) timer = setImmediate(() => stop(new Error('STOP')));
    return { width, height, close() { closed.push(id); } };
  };
  async function run({ name, w, h, img, form, strand, finish, ok }) {
    sizes = [null, img, form, ...(strand ? [strand] : [])];
    closed = []; seen = 0; timer = null;
    const surface = { form: { off: 1, len: 1 }, ...(strand ? { strand: { off: 2, len: 1 } } : {}), ...(finish ? { finish } : {}) };
    const layer = { name, path: '', x: 0, y: 0, w, h, off: 0, len: 1, surface };
    const payload = strand ? [1, 2, 3] : [1, 2];
    const bundleBytes = framed(JSON.stringify({ size: [512, 512], surfaceVersion: 1, layers: [layer] }), payload, 'K2D1');
    try {
      await assert.rejects(createK2DEngine(null, { query: new URLSearchParams(), bundleBytes }),
        ok ? /^Error: STOP$/ : /K2D surface dimensions do not match layer/);
    } finally { if (timer) clearImmediate(timer); }
    return closed;
  }
  try {
    for (const [spec, exp] of [[{ name: '瞳ベースR', w: 22, h: 18, img: [88, 72], form: [22, 18], ok: true }, []], [{ name: '瞳ベースR', w: 22, h: 18, img: [88, 72], form: [6, 5], ok: false }, [2]],
      [{ name: 'accessory_1', w: 160, h: 160, img: [320, 320], form: [320, 320], finish: 'gold', ok: true }, []], [{ name: 'accessory_1', w: 160, h: 160, img: [320, 320], form: [160, 160], finish: 'gold', ok: true }, []],
      [{ name: 'accessory_1', w: 160, h: 160, img: [320, 320], form: [80, 80], finish: 'gold', ok: true }, []], [{ name: 'accessory_1', w: 160, h: 160, img: [320, 320], form: [40, 40], finish: 'gold', ok: false }, [2]],
      [{ name: '前髪', w: 20, h: 30, img: [40, 60], form: [10, 15], strand: [40, 60], ok: true }, []], [{ name: '前髪', w: 20, h: 30, img: [40, 60], form: [10, 15], strand: [20, 30], ok: false }, [3]],
      [{ name: 'topwear_base', w: 20, h: 30, img: [20, 30], form: [5, 8], ok: true }, []], [{ name: 'topwear_base', w: 20, h: 30, img: [20, 30], form: [10, 15], ok: false }, [2]]]) assert.deepEqual(await run(spec), exp);
  } finally {
    if (prevNav) Object.defineProperty(globalThis, 'navigator', prevNav); else delete globalThis.navigator;
    if (hadBmp) globalThis.createImageBitmap = prevBmp; else delete globalThis.createImageBitmap;
  }
});

test('K2D2 cloth drive tracks torso shift equivariantly without pinning root-anchored skirt freedom', () => {
  const layer = {id:1,x:100,y:200,w:100,h:100,name:'lower_garment_base',ir:{role:1}}, w = new Uint8Array(48);
  for (let k=0; k<6; k++) w.set(k >= 4 ? [0,1,0,0,180,75,0,0] : [1,0,0,0,255,0,0,0],8*k);
  const st = skeletonStage({layers:[layer],skeleton:dragRig(false),blocks:new Map([['w',w]])});
  const part = st.bind({makeMesh:pos => ({pos})},layer,{grid:{nx:1,ny:2},palette:['pelvis','spine'],weights:{id:'w'}});
  const drape = garmentMotion(), spin = input => {
    st.reset(); drape.reset();
    let d0 = 0, d1 = 0, mid = 0, bot = 0;
    for (let f=0; f<60; f++) {
      st.step(1/60,{breath:0,...input}); d0 = Math.min(d0,st.drive); d1 = Math.max(d1,st.drive);
      drape.step(1/60,f*1000/60,st.drive/100,1,0); part.deformMesh(part.mesh);
      const base = part.mesh.pos.slice(); drape.apply(part.mesh,layer,1,{},part.freedom);
      mid = Math.max(mid,Math.abs(part.mesh.pos[4]-base[4]),Math.abs(part.mesh.pos[6]-base[6]));
      bot = Math.max(bot,Math.abs(part.mesh.pos[8]-base[8]),Math.abs(part.mesh.pos[10]-base[10]));
    }
    return { span:d1-d0, mid, bot };
  };
  const lean = spin({drag:[100,0],w:1,lean:.3}), shift = spin({w:1});
  nearValue(st.state.q[0],0,1e-12); assert.ok(part.freedom.every(x => x === 1));
  assert.ok(lean.span > 1 && lean.bot > 1 && lean.bot > lean.mid);
  assert.ok(shift.span > .1 && shift.bot > shift.mid && spin({localRad:{neck:.4}}).span === 0);
  const two = skeletonStage({layers:[],skeleton:dragRig(true)});
  for (let f=0; f<240; f++) two.step(1/60,{drag:[20,0],breath:0});
  assert.ok(two.state.q[0] > 5); nearValue(two.drive,two.state.q[0],1e-3);
  const run = (reg,axes,input,rig = dragRig(false)) => {
    const s = skeletonStage({layers:[],skeleton:{...rig,reg,...(axes ? {axes} : {})}});
    for (let f=0; f<60; f++) s.step(1/60,input);
    return s;
  };
  const ref = run(undefined,undefined,{breath:0,w:1,lean:.2}).drive;
  for (const flip of [1,-1]) for (const deg of [0,37,90,180]) {
    const c = Math.cos(deg*Math.PI/180), s = Math.sin(deg*Math.PI/180);
    nearValue(run([flip*c,-s,0,flip*s,c,0],undefined,{breath:0,w:1,lean:.2}).drive,ref,1e-10);
  }
  const oblique = run(undefined,{u:[0,-1],s:[.96,-.28]},{breath:1},{...testRig(),bindings:[]});
  assert.ok(Math.abs(oblique.state.q[1]) > .01); nearValue(oblique.drive,0,1e-12);
});

test('garmentMotion follows local wind vectors equivariantly and stays still at zero wind', () => {
  const layer = { name: 'lower_garment_base', x: 0, y: 0, w: 100, h: 100 }, rest = [0, 0, 100, 0, 50, 100];
  const evalW = (wind, weight = .5, n = 90, t0 = 0, basis) => {
    const d = garmentMotion();
    for (let i = 0; i < n; i++) d.step(1/60, t0, 0, 1, typeof wind === 'function' ? wind(i) : wind);
    const mesh = { columns: 3, rest, pos: rest.slice(), ...(basis ? { materialBasis: basis } : {}) };
    d.apply(mesh, layer, 1, { weight, rigidity: .2 });
    return mesh.pos[4] - rest[4];
  };
  assert.equal(evalW([0, 0], .5, 60, 1234), 0);
  const up = evalW([0, 5]), pos = evalW([5, 0]) - up, neg = evalW([-5, 0]) - up, drag = evalW([-11.7, 0]) - up;
  assert.ok(pos > 0 && drag < neg && neg < 0); nearValue(pos, -neg, 1e-12);
  assert.ok(evalW([8, 0], .1) - evalW([0, 8], .1) > evalW([8, 0], .9) - evalW([0, 8], .9));
  const huge = evalW([1e4, 0]) - up, decay = evalW(i => i < 60 ? [1e4, 0] : [0, 0], .5, 240);
  assert.ok(Number.isFinite(huge) && huge < 100 && Math.abs(decay) < huge * .05);
  const locOf = (reg, u, v) => { const s = skeletonStage({ layers: [], skeleton: { ...dragRig(false), reg } }); for (let i = 0; i < 30; i++) s.step(1/60, { breath: 0, lean: .2 }); return s.local(u, v); };
  const w0 = [6, -2], base = locOf(undefined, ...w0);
  for (const flip of [1, -1]) for (const deg of [0, 37, 90, 180]) {
    const c = Math.cos(deg*Math.PI/180), s = Math.sin(deg*Math.PI/180);
    const loc = locOf([flip*c,-s,0,flip*s,c,0], flip*c*w0[0] - s*w0[1], flip*s*w0[0] + c*w0[1]);
    nearValue(loc[0], base[0], 1e-12); nearValue(loc[1], base[1], 1e-12);
  }
  const mir = skeletonStage({ layers: [], skeleton: { ...dragRig(false), reg: [-1,0,400,0,1,0] } }).local(10, 0);
  assert.ok(evalW(mir, .5, 90, 0, [-1,0,0,1]) - evalW([0, 10], .5, 90, 0, [-1,0,0,1]) > 0);
});

test('createBust drives smooth topwear cups, anchors above shoulderY, obeys O(2) basis and zeroes when off', () => {
  assert.equal(createBust({ size: [2048, 2048] }), null);
  const b = createBust({ size: [2048, 2048], bustCups: { canvas: 2048, shoulderY: 700, chestCy: 950, r: [960, 950, 100, 120], l: [1200, 950, 100, 120] } });
  const base = { active: true, off: false, userBody: 1, breath: 0, bounceY: 0, sway: 0, roll: 0, yaw: 0, pitch: 0, dragAccX: 0, limbDrive: {} };
  for (let i = 0; i < 45; i++) b.step(1/60, { ...base, breath: .5 + .5 * Math.sin(i * .1), sway: i * .4, roll: .03, yaw: i * .2, dragAccX: 8000 });
  const rest = Float64Array.from([960, 700, 1200, 700, 960, 950, 1200, 950]), idx = Uint16Array.of(0, 1, 2, 1, 3, 2);
  const mk = mb => { const m = { n: 4, rest, pos: Float32Array.from(rest), idx, materialBasis: mb }; b.apply(m); return m.pos; };
  const p = mk([1, 0, 0, 1]), dx = p[4] - 960, dy = p[5] - 950, out = [960, 950]; b.deform(out, 960, 950);
  assert.deepEqual([...p.slice(0, 4)], [960, 700, 1200, 700]);
  assert.ok(Math.hypot(dx, dy) > 1 && checkSignedAreaFloat32(rest, p, idx, 1));
  nearValue(out[0], p[4], 1e-4); nearValue(out[1], p[5], 1e-4);
  for (const [mb, ex, ey] of [[[-1, 0, 0, 1], -dx, dy], [[0, -1, 1, 0], -dy, dx]]) { const pr = mk(mb); nearValue(pr[4] - 960, ex, 1e-4); nearValue(pr[5] - 950, ey, 1e-4); }
  b.step(1/60, { ...base, off: true, sway: 500, yaw: 90 }); assert.deepEqual([...mk([1, 0, 0, 1])], [...rest]);
  b.step(1/60, { ...base, sway: 500, yaw: 90 }); assert.ok(Math.hypot(b.rx, b.ry) < .05);
});
test('bustOutline reads the clavicle and cup rims from the deformed support mesh', () => {
  const rest = Float64Array.from([0,0, 100,0, 200,0, 0,100, 100,100, 200,100, 0,200, 100,200, 200,200]), mesh = { columns: 3, n: 9, rest, pos: rest.map((v, i) => i % 2 ? v + 7 : 2 * v + 5) };
  const o = bustOutline({ r: { cx: 50, cy: 120, rx: 20, ry: 30 }, l: { cx: 150, cy: 120, rx: 20, ry: 30 }, shoulderY: 40 }, { L: { x: 0, y: 0, w: 200, h: 200 }, mesh })();
  assert.deepEqual([[...o.clavicle.flat(), ...o.cups[0].center, ...o.cups[1].rim[6]].map(v => +v.toFixed(3)), o.cups[0].rim.length], [[65, 47, 345, 47, 105, 127, 305, 157], 25]);
});
