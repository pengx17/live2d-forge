import {test} from 'node:test';
import assert from 'node:assert/strict';
import {contactResponse} from './contact_response.mjs';

const clip=()=>({
  model:'a'.repeat(64),coordinateFrame:'fixed',
  frames:Array.from({length:20},(_,i)=>({time:i/60,hand:[[i,0]],cloth:[[i,0]]}))
});
test('contact response separates motion at the same instant after removing the control',()=>{
  const a=clip(), r=clip(), b=clip();
  b.frames[2].hand=[[2,30]];
  b.frames[2].cloth=[[2,30]];
  b.frames[7].cloth=[[7,4]];
  assert.deepEqual(contactResponse(a,r,b),{frame:7,hand:0,cloth:4,relative:4,source:'cloth'});
  b.frames[7].hand=[[7,5]];
  b.frames[7].cloth=[[7,0]];
  assert.equal(contactResponse(a,r,b).source,'hand');
  b.frames[7].cloth=[[7,-2]];
  assert.equal(contactResponse(a,r,b).source,'both');
  b.frames[7].cloth=[[7,5]];
  assert.equal(contactResponse(a,r,b).source,'unresolved');
});
test('a single bad point cannot stand in for a contact region',()=>{
  const a=clip();
  for(const row of a.frames)for(const k of ['hand','cloth'])row[k]=[[1,1],[1,2],[1,3]];
  const b=structuredClone(a);
  b.frames[3].hand[0]=[60,0];
  assert.equal(contactResponse(a,a,b).source,'unresolved');
});
test('reject changed controls, missing points, stale models and incompatible sampling',()=>{
  for(const edit of [c=>c.frames.pop(),c=>c.frames[5].hand.pop(),c=>c.frames[2].time=0,
    c=>c.frames[3].time+=.001,c=>c.frames[4].hand[0][0]=NaN,c=>c.model='b'.repeat(64),
    c=>c.coordinateFrame='waist',c=>c.frames[1].cloth[0][1]=.01]){
    const repeat=clip();edit(repeat);
    assert.throws(()=>contactResponse(clip(),repeat,clip()));
  }
});
