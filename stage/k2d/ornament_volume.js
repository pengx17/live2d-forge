import { bindSleeveTrim } from './cloth.js?v=10.3.16';
import { clamp, lerp, sstep } from './head3d_k2d.js?v=10.3.20';

// Smooth the opaque silhouette without counting flyaways or transparent padding.
function silhouette(L) {
  const c = document.createElement('canvas');
  c.width = L.w; c.height = L.h;
  const ctx = c.getContext('2d');
  ctx.drawImage(L.img, 0, 0);
  const a = ctx.getImageData(0, 0, L.w, L.h).data;
  const rows = [];
  for (let y = 0; y < L.h; y++) {
    let mass = 0, m1 = 0, m2 = 0;
    for (let x = 0; x < L.w; x++) {
      if (a[4 * (y * L.w + x) + 3] < 208) continue;
      mass++; m1 += x; m2 += x * x;
    }
    rows.push([mass, m1, m2]);
  }
  return (y, r) => {
    let n = 0, a = 0, b = 0;
    for (let j = Math.max(0, y - r); j <= Math.min(L.h - 1, y + r); j++) {
      const w = 1 - Math.abs(j - y) / r;
      n += rows[j][0] * w; a += rows[j][1] * w; b += rows[j][2] * w;
    }
    if (n < 1) return [L.w / 2, 0];
    return [a / n, Math.sqrt(Math.max(0, 3 * (b / n - (a / n) ** 2)))];
  };
}

// Integrate in the moving frame. Constant support velocity produces no steady deflection.
function joint(frequency, damping, limit) {
  let q = 0, v = 0;
  return (dt, speed, target) => {
    if (dt < 0) { q = v = 0; return 0; }
    v += dt * (frequency * frequency * (target - q) - 2 * damping * frequency * (v - speed));
    q += dt * (v - speed);
    return limit * Math.tanh(q / limit);
  };
}

function duplicate(layer, other, pixels) {
  if (layer.x >= other.x + other.w || other.x >= layer.x + layer.w ||
      layer.y >= other.y + other.h || other.y >= layer.y + layer.h) return false;
  const a = pixels(layer), b = pixels(other);
  let count = 0, same = 0, ink = 0;
  for (let y = 0; y < layer.h; y++) {
    const v = y + layer.y - other.y;
    for (let x = 0; x < layer.w; x++) {
      const u = x + layer.x - other.x;
      const src = a[4 * (y * layer.w + x) + 3] >= 128;
      if (src) count++;
      if (v < 0 || v >= other.h || u < 0 || u >= other.w || b[4 * (v * other.w + u) + 3] < 128) continue;
      ink++;
      if (src) same++;
    }
  }
  // A solid backing also covers the chain. Require agreement in both directions.
  return count >= 8 && same > 0.68 * count && same > 0.68 * ink;
}

function pendant(L) {
  const profile = silhouette(L);
  let radius = 0.08 * L.w, root;
  for (let j = Math.ceil(0.52 * L.h); j < 0.86 * L.h; j++) {
    const [x, r] = profile(j, Math.max(1, Math.ceil(0.025 * L.h)));
    if (r > 0 && r < radius) { radius = r; root = [L.x + x, L.y + j]; }
  }
  return root;
}

function suspension(part, parent, kind, root) {
  const { L, mesh, ir } = part;
  const { w, h } = L;
  const [x, y] = root;
  const chain = kind === 'chain', rigid = kind === 'rigid';
  const arm = Math.max(1, L.y + h - y);
  const span = Math.min(parent.L.w * 0.045, parent.L.x + parent.L.w - x);
  const points = { n: 2, rest: [x, y, x + span, y], pos: new Float64Array(4) };
  const probe = bindSleeveTrim(points, parent);
  const follow = part.trimSupport || rigid ? null : bindSleeveTrim(mesh, parent);
  const mass = 0.6 + ir.weight;
  const soft = rigid ? 0 : 1 - ir.rigidity;
  const rate = (1 + ir.rigidity) / Math.sqrt(mass);
  const angles = new Float64Array(6);
  const springs = rigid ? [] : chain ? [joint(12*rate, .4, .39)] : [
    joint(12*rate, .40, .39), joint(9*rate, .41, .52),
    joint(11*rate, .39, .39), joint(8*rate, .40, .52),
    joint(17*rate, .34, .25), joint(19*rate, .35, .25)];
  let lastX, lastY, lastAngle;
  function solve(dt, strength, wind) {
    probe();
    const [ax, ay, ex, ey] = points.pos;
    const angle = Math.atan2(ey-ay, ex-ax);
    const reset = lastX === undefined || dt > 0.12 || strength <= 0;
    if (reset) {
      angles.fill(0);
      for (const step of springs) step(-1, 0, 0);
    } else if (soft && dt > 0) {
      const spin = Math.atan2(Math.sin(angle-lastAngle), Math.cos(angle-lastAngle))/dt;
      const vx = clamp(((ax-lastX)/(dt*arm) - spin) * (chain ? .72 : 2.35), -16, 16);
      const vy = clamp((ay-lastY)/(dt*h), -8, 8);
      const air = clamp(wind[0]/(2.2*mass), -1, 1);
      const lift = clamp(wind[1]/(2.2*mass), -1, 1);
      const n = Math.ceil(dt*240), step = dt/n;
      for (let i = 0; i < n; i++) {
        if (chain) {
          angles[0] = springs[0](step, vx - vy*.22, angle*.7 + air*.055);
          continue;
        }
        for (let side = 0; side < 2; side++) {
          const sign = 2*side-1, a = 2*side;
          angles[a] = springs[a](step, vx + sign*vy*.22, angle*.7 + air*.19);
          angles[a+1] = springs[a+1](step, .18*vx, angles[a] + air*.07);
          angles[4+side] = springs[4+side](step, sign*vy*2.2 + vx*1.05, .15*air + sign*.13*lift);
        }
      }
    }
    lastX = ax; lastY = ay; lastAngle = angle;
    follow?.();
    const gain = soft * clamp(strength, 0, 1);
    const c = Math.cos(angle), s = Math.sin(angle);
    const swing = angle - angles[0]*gain;
    const cs = Math.cos(swing), sn = Math.sin(swing);
    const lag = chain ? angles[0]*gain*arm*.24 : 0;
    for (let i = 0; i < mesh.pos.length; i += 2) {
      const dx = mesh.rest[i]-x, dy = mesh.rest[i+1]-y;
      if (chain || rigid) {
        const weight = rigid ? 1 : sstep(-0.48*h, 0, dy);
        mesh.pos[i] = lerp(mesh.pos[i], ax + c*lag + cs*dx - sn*dy, weight);
        mesh.pos[i+1] = lerp(mesh.pos[i+1], ay + s*lag + sn*dx + cs*dy, weight);
        continue;
      }
      const side = sstep(-.13*w, .13*w, dx);
      const loop = sstep(.10*w, .36*w, Math.abs(dx)) * (1-sstep(.11*h, .34*h, dy));
      const ear = lerp(angles[4], angles[5], side)*gain*loop;
      const rootAngle = lerp(angles[0], angles[2], side)*gain;
      const tipAngle = lerp(angles[1], angles[3], side)*gain;
      const length = Math.max(0, dy-.13*h);
      const first = Math.min(length, .38*arm), second = length-first;
      const u = first*Math.sin(rootAngle) + second*Math.sin(tipAngle) + dx*(Math.cos(ear)-1) - dy*Math.sin(ear);
      const v = first*(Math.cos(rootAngle)-1) + second*(Math.cos(tipAngle)-1) + dx*Math.sin(ear) + dy*(Math.cos(ear)-1);
      mesh.pos[i] += c*u - s*v;
      mesh.pos[i+1] += s*u + c*v;
    }
  }
  solve.reset = () => { lastX = undefined; };
  return solve;
}

export function flexibleBow(layer) {
  return (layer.path === '上半身/リボン' || /^リボン[12]/.test(layer.name)) &&
    layer.name !== 'topwear_front_detail' && layer.rigidity !== 'rigid' &&
    layer.runtime?.domain !== 'metal' && layer.runtime?.rigidity !== 1;
}

const motionKind = { rigid: 'rigid', fitted: 'fixed', hinged: 'chain', free: 'bow' };

export function bindOrnaments(parts, size, pixels) {
  const visible = parts.filter(p => !p.L.hidden && !p.diff);
  const byName = new Map();
  for (const p of visible) byName.set(p.L.name, byName.has(p.L.name) ? null : p);
  const find = name => byName.get(name);
  const cloth = find('topwear_base') || find('上衣');
  const links = new Map();
  for (const p of visible) {
    const { L, ir } = p;
    const attach = ir?.attach;
    const mode = attach?.mode;
    if (p.pin && !mode) {
      const parent = find(p.pin.follow);
      const [x, y] = p.pin.anchor;
      if (parent?.mesh.columns && x >= parent.L.x && x < parent.L.x + parent.L.w &&
          y >= parent.L.y && y < parent.L.y + parent.L.h) {
        links.set(p, { parent, kind: 'rigid', root: p.pin.anchor });
      }
      continue;
    }
    if (!attach) continue;
    const neck = ir.authored || mode ? attach.frame === 'neck' : p.owner === 'neck';
    let kind = motionKind[mode];
    let bow = kind === 'bow';
    if (mode) {
      // Hair, skin and eyes already have dedicated deformation paths.
      if (ir.domain === 'hair' || ir.domain === 'skin' || ir.domain === 'eye') continue;
      if (!attach.parent && !neck && attach.frame !== 'body' && !p.trimSupport) continue;
    } else {
      bow = flexibleBow(L) || (p.trimSupport && /(?:^|_)(?:bow|ribbon|tassel)(?:_|$)/i.test(L.name));
      const panel = L.bustTarget && L.name === 'topwear_front_detail';
      const hard = ir.domain === 'metal' || ir.rigidity === 1 || L.rigidity === 'rigid';
      const brooch = /brooch|胸針|button/i.test(L.name);
      if (!neck && !bow && !panel && !brooch && !p.trimSupport) continue;
      if (attach.frame?.startsWith('arm_') && !p.trimSupport) continue;
      if (attach.frame === 'head' && !attach.parent) continue;
      if (brooch || (hard && (neck || p.trimSupport))) kind = 'rigid';
      else if (neck) kind = 'chain';
      else kind = bow && !hard ? 'bow' : 'fixed';
    }
    const owner = attach.parent === 'neck_chest_skin' ? '首'
      : attach.parent === 'face_complete' ? '輪郭ベース' : attach.parent;
    const parent = p.trimSupport || (owner ? find(owner) : neck ? find('首') : cloth);
    if (!parent || parent === p || !parent.mesh.columns) continue;
    if ((neck || mode) && pixels) {
      const copy = visible.find(q => q !== p && q.L.bustTarget && duplicate(L, q.L, pixels));
      if (copy) { links.set(p, { parent: copy, kind: 'duplicate' }); continue; }
    }
    let root = [L.x + .5*L.w, L.y + (bow ? .16 : .5)*L.h];
    if (attach.anchor) {
      const [u,v] = attach.anchor.map((a,i) => a * size[i]);
      // Generated IR may put the anchor on the crop's empty top edge.
      if (u >= L.x && u < L.x+L.w && v >= L.y && v < L.y+L.h &&
          (!pixels || pixels(L)[4*(Math.floor(v-L.y)*L.w + Math.floor(u-L.x))+3] >= 128)) root = [u,v];
    }
    if (!mode && kind === 'chain') {
      const pivot = pendant(L);
      if (pivot) root = pivot;
      else kind = 'fixed';
    }
    if (p.trimSupport && kind === 'fixed') continue;
    const base = parent.L;
    if (root[0] < base.x || root[0] >= base.x+base.w || root[1] < base.y || root[1] >= base.y+base.h) continue;
    if (kind === 'bow' && pixels && !p.trimSupport) {
      const col = Math.floor(root[0] - base.x), row = Math.floor(root[1] - base.y);
      if (pixels(base)[4*(row*base.w+col)+3] < 128) continue;
    }
    links.set(p, { parent, kind, root });
  }
  const order = [], done = new Set();
  function visit(p) {
    if (done.has(p)) return;
    const link = links.get(p);
    if (link) {
      const seen = new Set([p]);
      for (let next = link.parent; next; next = links.get(next)?.parent) {
        if (seen.has(next)) {
          for (const member of seen) links.delete(member);
          return visit(p);
        }
        seen.add(next);
      }
      visit(link.parent);
      p.constraint = link.kind === 'fixed' || link.kind === 'duplicate'
        ? bindSleeveTrim(p.mesh, link.parent)
        : suspension(p, link.parent, link.kind, link.root);
    }
    done.add(p);
    order.push(p);
  }
  for (const p of parts) visit(p);
  return order;
}

export function ornamentVolume(kind, L, mesh, head) {
  const { w, h } = L, { pose, R0 } = head;
  const data = new Float32Array(mesh.n * 5);
  const ear = kind === 'ear', braid = kind === 'braid';
  const profile = braid ? silhouette(L) : null;
  let last = -1, centre, radius;
  for (let i = 0; i < mesh.n; i++) {
    const x = mesh.rest[2 * i] - L.x, y = mesh.rest[2 * i + 1] - L.y;
    const u = x / w, v = y / h;
    let dx = x - w / 2, dy = y, z = 0, weight = 1, free = 0;
    if (kind === 'ear') {
      const stud = sstep(0.08, 0.24, v);
      free = sstep(0.30, 0.64, v);
      dy -= 0.08 * h;
      const lobe = Math.exp(-((u - 0.47) ** 2 * 9 + (v - 0.74) ** 2 * 20));
      z = w * stud * (0.19 + 0.05 * free + 0.18 * lobe);
      weight = sstep(0.10, 0.25, v);
    } else {
      const row = Math.round(y);
      if (row !== last) { [centre, radius] = profile(row, Math.ceil(0.045 * h)); last = row; }
      dx = x - centre; dy = 0;
      const q = dx / Math.max(0.07 * w, radius);
      z = Math.min(0.24 * w, radius) * (0.34 + 0.78 * Math.exp(-1.16 * q * q));
      weight = sstep(0.40, 0.58, v) * (1 - 0.45 * sstep(0.64, 0.79, v));
      free = sstep(0.3, 0.8, v);
    }
    data.set([dx, dy, z, weight, free], i * 5);
  }
  return () => {
    // Apply only the projected delta so existing spring motion and seam constraints survive.
    const yaw = ear ? pose.sinY : 0.65 * pose.sinY;
    const pitch = ear ? pose.sinP : 0.24 * pose.sinP;
    if (!yaw && !pitch) return;
    const c = pose.cr, s = pose.sr;
    const f = 8.8 * R0;
    for (let i = 0, j = 0; i < mesh.pos.length; i += 2, j += 5) {
      const dx = data[j], dy = data[j + 1], z = data[j + 2], w = data[j + 3], t = data[j + 4];
      if (!w) continue;
      const ay = yaw * (ear ? 1.2 + 0.62 * t : 1 - 0.19 * t);
      const ap = pitch * (ear ? 1 - 0.65 * t : 1);
      const sy = Math.sin(ay), cy = Math.cos(ay), sp = Math.sin(ap), cp = Math.cos(ap);
      const tx = dx * cy + z * sy, tz = z * cy - dx * sy;
      const ty = dy * cp - tz * sp;
      const k = f / Math.max(f * 0.5, f + z - tz * cp - dy * sp);
      const ax = (tx * k - dx) * w, by = (ty * k - dy) * w;
      mesh.pos[i] += c * ax - s * by;
      mesh.pos[i + 1] += s * ax + c * by;
    }
  };
}
