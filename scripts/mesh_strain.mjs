import {readFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';

function edges(pos,[i,j,k]) {
  return [pos[j]-pos[i],pos[k]-pos[i],pos[j+1]-pos[i+1],pos[k+1]-pos[i+1]];
}

function det([a,b,c,d]) { return a*d-b*c; }

// Singular values of the deformation gradient ignore rigid motion, including large turns.
function strain([a,b,c,d],[x,y,z,w]) {
  const area=x*w-y*z;
  if (!(area>0)) throw Error('Folded or degenerate reference triangle');
  const u=(a*w-b*z)/area, v=(b*x-a*y)/area;
  const s=(c*w-d*z)/area, t=(d*x-c*y)/area;
  const sum=Math.hypot(u+t,s-v), diff=Math.hypot(u-t,s+v);
  const max=(sum+diff)/2, min=Math.abs(sum-diff)/2;
  if (!Number.isFinite(max)) throw Error('Invalid deformation');
  return {min,max,error:Math.max(max-1,1-min)};
}

function paintedTriangles(layer,alpha) {
  const {cols,n,w,h,x,y}=layer, rows=n/cols;
  if (![cols,rows,w,h].every(v=>Number.isSafeInteger(v)&&v>=2) ||
      !Number.isFinite(x) || !Number.isFinite(y) || alpha.length!==w*h)
    throw Error('Invalid grid or alpha dimensions');
  const rest=[], triangles=[];
  for (let i=0;i<n;i++) rest.push((i%cols)*w/(cols-1),Math.floor(i/cols)*h/(rows-1));
  function add(i,j,k) {
    const ids=[2*i,2*j,2*k];
    const cx=(rest[2*i]+rest[2*j]+rest[2*k])/3, cy=(rest[2*i+1]+rest[2*j+1]+rest[2*k+1])/3;
    const opaque=(u,v)=>alpha[Math.floor(v)*w+Math.floor(u)]>190;
    const painted=opaque(cx,cy)||ids.some(a=>opaque((cx+rest[a])/2,(cy+rest[a+1])/2));
    triangles.push({ids,painted,rest:edges(rest,ids),center:[x+cx,y+cy]});
  }
  for (let i=0;i<n-cols;i++) if (i%cols!==cols-1) {
    add(i,i+1,i+cols);
    add(i+1,i+1+cols,i+cols);
  }
  if (!triangles.some(t=>t.painted)) throw Error('No painted samples');
  return triangles;
}

function collect() {
  const errors=[];
  let peak;
  return {
    add(value,frame,center) {
      errors.push(value.error);
      if (!peak || value.error>peak.error) peak={...value,frame,center};
    },
    report() {
      errors.sort((a,b)=>a-b);
      const p=.95*(errors.length-1), lo=Math.floor(p);
      return {p95:errors[lo]+(p-lo)*(errors[Math.ceil(p)]-errors[lo]),peak};
    }
  };
}

// Input clips contain unprojected grid positions. The layer carries its original 8-bit alpha plane.
export function meshStrain(layer,control,repeat,driven) {
  const clips=[control,repeat,driven], count=control.frames?.length;
  if (typeof layer.model!=='string' || !/^[0-9a-f]{64}$/i.test(layer.model) || !layer.name || !count ||
      !Number.isFinite(control.fps) || control.fps<=0 ||
      clips.some(c=>c.model!==layer.model || c.fps!==control.fps || !Array.isArray(c.frames) || c.frames.length!==count))
    throw Error('Incompatible model, rate or frame count');
  const triangles=paintedTriangles(layer,Buffer.from(layer.alpha,'base64'));
  const absolute=collect(), motion=collect();
  let flips=0, paintedFlips=0;
  for (let i=0;i<count;i++) {
    const [a,r,b]=clips.map(c=>{
      const f=c.frames[i], parts=f.geometry.parts.filter(p=>p.name===layer.name);
      const [p]=parts;
      if (f.i!==i || parts.length!==1 || ['x','y','w','h','cols','n'].some(k=>p[k]!==layer[k]) ||
          !Array.isArray(p.pos) || p.pos.length!==2*layer.n || !p.pos.every(Number.isFinite))
        throw Error('Missing frame, changed grid or invalid positions');
      return p.pos;
    });
    if (a.some((v,j)=>v!==r[j])) throw Error('Control did not repeat');
    for (const t of triangles) {
      const base=edges(a,t.ids), current=edges(b,t.ids);
      if (!(det(base)>0)) throw Error('Folded or degenerate control');
      if (det(current)<=0) {
        flips++;
        if (t.painted) paintedFlips++;
      }
      if (!t.painted) continue;
      absolute.add(strain(current,t.rest),i,t.center);
      motion.add(strain(current,base),i,t.center);
    }
  }
  return {model:layer.model,layer:layer.name,frames:count,fps:control.fps,triangles:triangles.length,
    painted:triangles.filter(t=>t.painted).length,flips,paintedFlips,
    fromRest:absolute.report(),fromControl:motion.report()};
}

if (process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href) {
  const args=process.argv.slice(2);
  if (args.length!==4) throw Error('Supply layer with base64 alpha, control, repeated control and driven JSON');
  const result=meshStrain(...args.map(f=>JSON.parse(readFileSync(f,'utf8'))));
  console.log(JSON.stringify(result,null,2));
  if (result.flips) process.exitCode=2;
}
