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
  const { pos, rest, columns, nv } = mesh;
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
    const xx = (pos[r] - pos[l]) * sx - 1;
    const yy = (pos[d + 1] - pos[u + 1]) * sy - 1;
    const xy = (pos[d] - pos[u]) * sy;
    const yx = (pos[r + 1] - pos[l + 1]) * sx;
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

export function garmentMotion() {
  let joint;
  function step(dt, time, drive, strength, wind) {
    if (!joint) {
      joint = { drive, root: drive, hem: drive, velocity: 0, lower: 0 };
    }
    const j = joint;
    const steps = Math.ceil(Math.min(dt, 0.1)*120);
    for (let i = 0; i < steps; i++) {
      const h = Math.min(dt, 0.1)/steps;
      const x = j.drive + (drive - j.drive)*(i+1)/steps;
      j.velocity += ((x-j.root)*81 - 12*j.velocity)*h;
      j.root += j.velocity*h;
      j.lower += ((j.root-j.hem)*32 - 6.3*j.lower)*h;
      j.hem += j.lower*h;
    }
    j.drive = drive;
    j.lag = Math.tanh((j.root-drive)*2.4);
    j.swing = Math.tanh((j.hem-drive)*1.55);
    j.strength = strength;
    j.wind = wind;
    j.phase = time * 0.00235;
  }
  function apply(mesh, layer, role, ir) {
    const j = joint;
    if (!j || !j.strength || !mesh.columns || (role !== 1 && role !== 2)) return;
    const { rest, pos } = mesh;
    const skirt = role === 1;
    const sleeve = layer.name.startsWith('sleeve_') || ir?.attach.frame.startsWith('arm_');
    const bound = ir?.attach.edges?.find(e => e.neighbor === ir.attach.parent);
    const overlap = bound?.kind === 'sliding' ? Math.min(0.15, bound.underlap_px / Math.max(1,layer.h)) : 0;
    const weight = ir?.weight ?? (skirt ? 0.52 : 0.75);
    const compliance = 1 - (ir?.rigidity ?? (skirt ? 0.18 : 0.31));
    const swing = j.lag*(1-weight) + j.swing*weight;
    const amp = compliance*j.strength*Math.min(layer.h, layer.w*1.8);
    const air = j.wind*(1-0.6*weight);
    const offset = Math.sin(j.phase)*air;
    const root = Math.max(skirt ? 0.14 : sleeve ? 0.20 : 0.47, Math.min(0.90,(ir?.root ?? 0)+overlap));
    for (let k = 0; k < rest.length; k += 2) {
      const v = (rest[k+1]-layer.y)/layer.h;
      if (v <= root) continue;
      const x = (rest[k]-layer.x)/layer.w - 0.5;
      const t = saturate((v-root)/(1-root));
      const a = ease(t);
      if (skirt) {
        const wave = Math.sin(j.phase*1.35 + x*21 - t*2.2);
        const tension = Math.abs(swing) + 0.24*Math.abs(j.lag);
        const travel = j.lag*(1-t) + swing*t;
        pos[k] += amp*a*(0.114*travel + 0.076*x*tension + 0.022*offset + 0.012*wave*air);
        const lift = 0.021*x*travel - 0.012*tension + 0.006*wave*air;
        pos[k+1] += amp*a*lift*(1-ease((v-0.80)/0.20));
      } else {
        const free = sleeve ? 1-ease((t-0.51)/0.44) : 1;
        const drape = amp*a*free;
        pos[k] += drape*((sleeve ? 0.058 : 0.033)*swing + 0.009*air*Math.sin(j.phase-2*t+x*4));
        pos[k+1] += drape*(0.009*Math.abs(swing) + 0.009*x*j.lag);
      }
    }
  }
  return { step, apply, reset() { joint = null; } };
}
