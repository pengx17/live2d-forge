export function clothRole(layer) {
  if (layer.rigidity === 'rigid' || layer.surface) return 0;
  if (/^(lower_garment_base|下装)$/.test(layer.name)) return 1;
  if (/^(sleeve_outer_viewer_(left|right)|outerwear_back|outerwear_front_plackets)$/.test(layer.name)) return 2;
  if (/^(topwear_base|topwear_front_detail(_bow)?)$/.test(layer.name)) return 3;
  return /^(腕2?[RL]|上衣2?)$/.test(layer.name) ? 4 : 0;
}

// Central differences on the material grid give continuous slopes across
// triangle diagonals. Translation drops out, including camera movement.
export function clothFlex(mesh, dst, offset) {
  const { pos, rest, columns, nv, materialBasis } = mesh;
  const [a,b,c,d0] = materialBasis ?? [1,0,0,1], det = a*d0-b*c;
  const dx = 1 / (rest[2] - rest[0]);
  const dy = 1 / (rest[columns * 2 + 1] - rest[1]);
  for (let i = 0; i < nv; i++) {
    const col = i % columns;
    const l = 2 * (col ? i - 1 : i);
    const r = 2 * (col < columns - 1 ? i + 1 : i);
    const u = 2 * (i >= columns ? i - columns : i);
    const d = 2 * (i + columns < nv ? i + columns : i);
    const sx = 2 * dx / (r - l);
    const sy = 2 * dy * columns / (d - u);
    const rx = pos[r]-pos[l], ry = pos[r+1]-pos[l+1], ux = pos[d]-pos[u], uy = pos[d+1]-pos[u+1];
    const xx = (materialBasis ? (d0*rx-b*ry)/det : rx)*sx-1;
    const yy = (materialBasis ? (a*uy-c*ux)/det : uy)*sy-1;
    const xy = (materialBasis ? (d0*ux-b*uy)/det : ux)*sy;
    const yx = (materialBasis ? (a*ry-c*rx)/det : ry)*sx;
    const shear = xy + yx;
    const twist = 0.5 * (yx - xy);
    const bend = twist * 3.5 + shear * 2.8;
    const pinch = (yy - xx) * 6.0 + shear * 1.5;
    dst[offset++] = bend / (1 + Math.abs(bend) * 3);
    dst[offset++] = pinch / (1 + Math.abs(pinch) * 3);
  }
}

const saturate = v => Math.max(0, Math.min(1, v));
const ease = v => { const t = saturate(v); return t*t*(3 - 2*t); };

export function sleeveFreedom(mesh, sleeve, hand, pixels, reach) {
  const { columns, n } = mesh;
  const rows = n / columns;
  const left = Math.max(sleeve.x, hand.x - reach), top = Math.max(sleeve.y, hand.y - reach);
  const right = Math.min(sleeve.x + sleeve.w, hand.x + hand.w + reach);
  const bottom = Math.min(sleeve.y + sleeve.h, hand.y + hand.h + reach);
  if (left >= right || top >= bottom) return;
  const a = pixels(sleeve), b = pixels(hand);
  const covered = (x, y) => x >= 0 && x < hand.w && y >= 0 && y < hand.h && b[(y*hand.w + x)*4 + 3] >= 128;
  const freedom = new Float32Array(n).fill(1);
  for (let y = top; y < bottom; y++) {
    for (let x = left; x < right; x++) {
      if (a[((y-sleeve.y)*sleeve.w + x-sleeve.x)*4 + 3] < 128) continue;
      const u = x - hand.x, v = y - hand.y;
      if (!(covered(u,v) || covered(u-reach,v) || covered(u+reach,v) || covered(u,v-reach) || covered(u,v+reach))) continue;
      const i = Math.floor((x-sleeve.x)*(columns-1)/sleeve.w);
      const j = Math.floor((y-sleeve.y)*(rows-1)/sleeve.h);
      const k = i + j*columns;
      freedom[k] = freedom[k+1] = freedom[k+columns] = freedom[k+columns+1] = 0;
    }
  }
  // Lock the whole contact cell, then release across three mesh intervals.
  for (let k = 0; k < n; k++) {
    if (freedom[k] !== 0) continue;
    const i = k % columns, j = Math.floor(k / columns);
    for (let y = Math.max(0,j-2); y <= Math.min(rows-1,j+2); y++) {
      for (let x = Math.max(0,i-2); x <= Math.min(columns-1,i+2); x++) {
        const t = y*columns + x;
        freedom[t] = Math.min(freedom[t], ease(Math.hypot(x-i, y-j)/3));
      }
    }
  }
  return freedom;
}

export function bindSleeveTrim(mesh, support) {
  const { L, mesh: base } = support;
  const nx = base.columns - 1, ny = base.n / base.columns - 1;
  const indices = new Int32Array(mesh.n * 3);
  const weights = new Float32Array(mesh.n * 2);
  for (let i = 0; i < mesh.n; i++) {
    const u = saturate((mesh.rest[2*i] - L.x)/L.w) * nx;
    const v = saturate((mesh.rest[2*i+1] - L.y)/L.h) * ny;
    const x = Math.min(nx-1, Math.floor(u)), y = Math.min(ny-1, Math.floor(v));
    const lower = u-x + v-y > 1;
    const k = 2 * (y*base.columns + x + (lower ? base.columns+1 : 0));
    const step = lower ? -2 : 2;
    indices[3*i] = k;
    indices[3*i+1] = k + step;
    indices[3*i+2] = k + step*base.columns;
    weights[2*i] = lower ? x+1-u : u-x;
    weights[2*i+1] = lower ? y+1-v : v-y;
  }
  return () => {
    const { pos, rest } = base;
    for (let i = 0; i < mesh.n; i++) {
      const u = weights[2*i], v = weights[2*i+1];
      for (let axis = 0; axis < 2; axis++) {
        const a = indices[3*i]+axis, b = indices[3*i+1]+axis, c = indices[3*i+2]+axis;
        mesh.pos[2*i+axis] = mesh.rest[2*i+axis] + (pos[a]-rest[a])*(1-u-v) + (pos[b]-rest[b])*u + (pos[c]-rest[c])*v;
      }
    }
  };
}

export function bustOutline(bust, support) {
  const ring = Array.from({ length: 25 }, (_, i) => [Math.cos(i*Math.PI/12), Math.sin(i*Math.PI/12)]);
  const rest = Float64Array.from([bust.r.cx - bust.r.rx, bust.shoulderY, bust.l.cx + bust.l.rx, bust.shoulderY,
    ...[bust.r, bust.l].flatMap(c => [c.cx, c.cy, ...ring.flatMap(([x, y]) => [c.cx + c.rx*x, c.cy + c.ry*y])])]);
  const mesh = { n: rest.length/2, rest, pos: new Float64Array(rest.length) };
  const follow = bindSleeveTrim(mesh, support);
  const point = i => [mesh.pos[2*i], mesh.pos[2*i+1]];
  const cup = at => ({ center: point(at), rim: ring.map((_, i) => point(at+1+i)) });
  return () => {
    follow();
    return { clavicle: [point(0), point(1)], cups: [cup(2), cup(28)] };
  };
}

export function garmentMotion() {
  let joint;
  function step(dt, time, drive, strength, wind) {
    if (!joint) {
      joint = { drive, root: drive, hem: drive, velocity: 0, lower: 0, gust: 0, gustV: 0 };
    }
    const j = joint, vec = Array.isArray(wind), wx = vec ? wind[0] || 0 : 0;
    const target = vec ? Math.tanh(wx * 0.011) : 0;
    const steps = Math.ceil(Math.min(dt, 0.1)*120);
    for (let i = 0; i < steps; i++) {
      const h = Math.min(dt, 0.1)/steps;
      const x = j.drive + (drive - j.drive)*(i+1)/steps;
      j.velocity += ((x-j.root)*81 - 12*j.velocity)*h;
      j.root += j.velocity*h;
      j.lower += ((j.root-j.hem)*32 - 6.3*j.lower)*h;
      j.hem += j.lower*h;
      j.gustV += ((target-j.gust)*32 - 6.3*j.gustV)*h;
      j.gust += j.gustV*h;
    }
    j.drive = drive;
    j.lag = Math.tanh((j.root-drive)*2.4);
    j.swing = Math.tanh((j.hem-drive)*1.55);
    j.blow = Math.tanh(j.gust*1.55);
    j.strength = strength;
    j.wind = vec ? saturate(Math.hypot(wx, wind[1] || 0)/2.2) : wind;
    j.phase = time * 0.00235;
  }
  function apply(mesh, layer, role, ir, freedom) {
    const j = joint;
    if (!j || !j.strength || !mesh.columns || (role !== 1 && role !== 2)) return;
    const { rest, pos, materialBasis } = mesh;
    const skirt = role === 1;
    const sleeve = layer.name.startsWith('sleeve_') || ir?.attach?.frame?.startsWith('arm_');
    const edges = ir?.attach?.edges;
    let bound;
    for (let i = 0; i < (edges?.length ?? 0); i++) {
      if (edges[i].neighbor === ir.attach.parent) { bound = edges[i]; break; }
    }
    const overlap = bound?.kind === 'sliding' ? Math.min(0.15, bound.underlap_px / Math.max(1,layer.h)) : 0;
    const weight = ir?.weight ?? (skirt ? 0.52 : 0.75);
    const compliance = 1 - (ir?.rigidity ?? (skirt ? 0.18 : 0.31));
    const soft = 1 - 0.6*weight;
    const bend = j.lag*(1-weight) + j.swing*weight + j.blow*soft;
    const amp = compliance*j.strength*Math.min(layer.h, layer.w*1.8);
    const air = j.wind*soft;
    const offset = Math.sin(j.phase)*air;
    const root = Math.max(skirt ? 0.14 : sleeve ? 0.20 : 0.47, Math.min(0.90,(ir?.root ?? 0)+overlap));
    for (let k = 0; k < rest.length; k += 2) {
      const v = (rest[k+1]-layer.y)/layer.h;
      if (v <= root) continue;
      const x = (rest[k]-layer.x)/layer.w - 0.5;
      const t = saturate((v-root)/(1-root));
      const a = ease(t);
      const mobility = freedom?.[k >> 1] ?? 1;
      const px = pos[k], py = pos[k+1];
      if (skirt) {
        const wave = Math.sin(j.phase*1.35 + x*21 - t*2.2);
        const tension = Math.abs(bend) + 0.24*Math.abs(j.lag);
        const travel = j.lag*(1-t) + bend*t;
        pos[k] += amp*a*mobility*(0.114*travel + 0.076*x*tension + 0.022*offset + 0.012*wave*air);
        const lift = 0.021*x*travel - 0.012*tension + 0.006*wave*air;
        pos[k+1] += amp*a*lift*(1-ease((v-0.80)/0.20))*(materialBasis ? mobility : 1);
      } else {
        const free = sleeve ? 1-ease((t-0.51)/0.44) : 1;
        const drape = amp*a*free*mobility;
        pos[k] += drape*((sleeve ? 0.058 : 0.033)*bend + 0.009*air*Math.sin(j.phase-2*t+x*4));
        pos[k+1] += drape*(0.009*Math.abs(bend) + 0.009*x*j.lag);
      }
      if (materialBasis) {
        const [a,b,c,d] = materialBasis, dx = pos[k]-px, dy = pos[k+1]-py;
        pos[k] = px+a*dx+b*dy;
        pos[k+1] = py+c*dx+d*dy;
      }
    }
  }
  return { step, apply, reset() { joint = null; } };
}
