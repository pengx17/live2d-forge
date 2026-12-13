import {readFileSync} from 'node:fs';
import {pathToFileURL} from 'node:url';

function median(values) {
  values.sort((a,b)=>a-b);
  return (values[Math.floor((values.length-1)/2)]+values[Math.floor(values.length/2)])/2;
}

export function contactResponse(control,repeat,driven) {
  const clips=[control,repeat,driven];
  const n=control.frames.length, points=control.frames[0]?.hand?.length;
  if (n<2 || !points || typeof control.model!=='string' || !/^[0-9a-f]{64}$/i.test(control.model))
    throw Error('Expected model SHA256 and paired contact samples');
  for (const clip of clips) {
    if (clip.coordinateFrame!=='fixed' || clip.model!==control.model ||
        !Array.isArray(clip.frames) || clip.frames.length!==n) throw Error('Incompatible contact clips');
  }
  let peak;
  for (let i=0;i<n;i++) {
    const [a,r,b]=clips.map(c=>c.frames[i]);
    if (!Number.isFinite(a.time) || (i && a.time<=control.frames[i-1].time) ||
        a.time!==b.time || a.time!==r.time) throw Error('Incompatible contact timing');
    function shifts(k) {
      for (const row of [a,r,b]) {
        if (!Array.isArray(row[k]) || row[k].length!==points ||
            row[k].some(p=>!Array.isArray(p) || p.length!==2 || !p.every(Number.isFinite)))
          throw Error('Missing or invalid paired contact points');
      }
      return a[k].map(([x,y],j)=>{
        if (x!==r[k][j][0] || y!==r[k][j][1]) throw Error('Control did not repeat');
        return [b[k][j][0]-x,b[k][j][1]-y];
      });
    }
    const h=shifts('hand'), c=shifts('cloth');
    const relative=median(h.map(([x,y],j)=>Math.hypot(x-c[j][0],y-c[j][1])));
    if (peak && relative<=peak.relative) continue;
    const length=v=>median(v.map(([x,y])=>Math.hypot(x,y)));
    const hand=length(h), cloth=length(c);
    const source=relative<1?'unresolved':hand>=1?(cloth>=1?'both':'hand'):cloth>=1?'cloth':'unresolved';
    peak={frame:i,hand,cloth,relative,source};
  }
  return peak;
}

if (process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href) {
  const args=process.argv.slice(2);
  if (args.length!==3) throw Error('Supply control, repeated control and driven JSON clips');
  const result=contactResponse(...args.map(f=>JSON.parse(readFileSync(f,'utf8'))));
  console.log(JSON.stringify(result,null,2));
  if (result.source==='cloth' || result.source==='unresolved') process.exitCode=2;
}
