import {test} from 'node:test';
import assert from 'node:assert/strict';
import {meshStrain} from './mesh_strain.mjs';

const layer={name:'panel',model:'a'.repeat(64),cols:2,n:4,x:20,y:10,w:12,h:12,
  alpha:Buffer.alloc(144,255).toString('base64')};
const square=[0,0,12,0,0,12,12,12];
const clip=(...positions)=>({model:layer.model,fps:60,frames:positions.map((pos,i)=>({
  i,geometry:{parts:[{...layer,pos}]}
}))});
const still=clip(square,square);
const changed=pos=>meshStrain(layer,still,still,clip(square,pos));

test('reference frames separate idle stretch from a rigid turn and translation',()=>{
  const idle=clip(square,[0,0,18,0,0,12,18,12]);
  const result=meshStrain(layer,idle,idle,clip(square,[10,10,10,28,-2,10,-2,28]));
  assert.equal(result.fromControl.peak.error,0);
  assert.equal(result.fromRest.peak.max,1.5);
  assert.equal(result.fromRest.peak.frame,1);
  assert.equal(result.flips,0);
});

test('compression, shear and reflections cannot hide behind uniform horizontal edge lengths',()=>{
  const compressed=changed([0,0,12,0,0,6,12,6]);
  assert.equal(compressed.fromRest.peak.min,.5);
  const shear=changed([0,0,12,0,12,12,24,12]);
  assert.ok(Math.abs(shear.fromControl.peak.error-(Math.sqrt(5)-1)/2)<1e-10);
  const reflected=changed([0,0,12,0,0,-12,12,-12]);
  assert.equal(reflected.flips,2);
  assert.equal(reflected.paintedFlips,2);
});

test('empty padding stays out of painted percentiles but retains its fold count',()=>{
  const mask=Buffer.alloc(144);
  mask[4*12+4]=255;
  const result=meshStrain({...layer,alpha:mask.toString('base64')},still,still,clip(square,[0,0,12,0,0,12,0,0]));
  assert.equal(result.flips,1);
  assert.equal(result.paintedFlips,0);
  assert.equal(result.painted,1);
  assert.equal(result.fromControl.peak.error,0);
  assert.deepEqual(result.fromControl.peak.center,[24,14]);
});

test('reject mismatched clips, changed topology, missing artwork and unreliable controls',()=>{
  const bad=clip(square,square);
  bad.frames[1].geometry.parts[0].cols=3;
  const wrongTime=clip(square,square);
  wrongTime.frames[1].i=0;
  for(const row of [bad,wrongTime,clip(square),clip(square,[NaN,...square.slice(1)]),{...still,model:'b'.repeat(64)}])
    assert.throws(()=>meshStrain(layer,still,still,row));
  assert.throws(()=>meshStrain(layer,still,clip(square,square.map(v=>v+1)),still),/repeat/);
  assert.throws(()=>meshStrain(layer,still,still,{...still,fps:30}),/rate/);
  const flat=clip(square,square.map(()=>1));
  assert.throws(()=>meshStrain(layer,flat,flat,still),/degenerate/);
  assert.throws(()=>meshStrain({...layer,alpha:Buffer.alloc(144).toString('base64')},still,still,still),/painted/);
});
