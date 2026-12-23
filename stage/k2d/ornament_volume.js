import { bindSleeveTrim } from './cloth.js';
import { clamp, lerp, sstep } from './head3d_k2d.js';

const { abs, atan2, ceil, cos, floor, hypot, max, min, pow, round, sin, sqrt, tanh } = Math;

// Smooth the opaque silhouette without counting flyaways or transparent padding.
function silhouette(L) {
  if (typeof document === 'undefined' || !L.img) return null;
  const c = document.createElement('canvas');
  c.width = L.w; c.height = L.h;
  const ctx = c.getContext('2d');
  ctx.drawImage(L.img, 0, 0, L.w, L.h);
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
    for (let j = max(0, y - r); j <= min(L.h - 1, y + r); j++) {
      const w = 1 - abs(j - y) / r;
      n += rows[j][0] * w; a += rows[j][1] * w; b += rows[j][2] * w;
    }
    if (n < 1) return [L.w / 2, 0];
    return [a / n, sqrt(max(0, 3 * (b / n - (a / n) ** 2)))];
  };
}

// Integrate in the moving frame. Constant support velocity produces no steady deflection.
function joint(frequency, damping, limit) {
  let q = 0, v = 0;
  return (dt, speed, target) => {
    if (dt < 0) { q = v = 0; return 0; }
    v += dt * (frequency * frequency * (target - q) - 2 * damping * frequency * (v - speed));
    q += dt * (v - speed);
    return limit * tanh(q / limit);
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
  if (!profile) return null;
  let radius = 0.10 * L.w, root;
  for (let j = ceil(0.52 * L.h); j < 0.86 * L.h; j++) {
    const [x, r] = profile(j, max(1, ceil(0.025 * L.h)));
    if (r > 0 && r < radius) { radius = r; root = [L.x + x, L.y + j]; }
  }
  return root;
}

function bowKnotAnchor(L) {
  const profile = silhouette(L);
  if (!profile) return [L.x + 0.5 * L.w, L.y + 0.22 * L.h];
  const [cx] = profile(round(0.24 * L.h), max(2, ceil(0.10 * L.h)));
  return [L.x + clamp(cx, 0.25 * L.w, 0.75 * L.w), L.y + 0.22 * L.h];
}

function createDriver(parent, kind, root, [w, h, minY, maxY, halfSpan, weight, rigidity]) {
  const [x, y] = root;
  const chain = kind === 'chain', rigid = kind === 'rigid', tassel = kind === 'tassel', prop = kind === 'pendulum';
  const pb = parent.L, arm = prop ? max(160, pb.h * 1.8) : max(1, maxY - y);
  const px0 = clamp(x, pb.x + 2, max(pb.x + 2, pb.x + pb.w - 4));
  const py0 = clamp(y, pb.y + 2, max(pb.y + 2, pb.y + pb.h - 2));
  const ox = x - px0, oy = y - py0, span = max(2, min(pb.w * .045, pb.x + pb.w - 1 - px0));
  const points = { n: 2, rest: [px0, py0, px0 + span, py0], pos: new Float64Array(4) };
  const probe = bindSleeveTrim(points, parent);
  const mass = 0.6 + weight, soft = rigid ? 0 : (prop || chain) ? 1 : 1 - rigidity;
  const rate = (prop ? 0.9 : chain ? 1.0 : 1 + rigidity) / sqrt(mass);
  const angles = new Float64Array(6);
  const springs = rigid ? [] : chain ? [joint(8.8 * rate, .54, .42)]
    : prop ? [joint(8.5 * rate, .52, .18)]
    : tassel ? [joint(9.8 * rate, .54, .32), joint(7.6 * rate, .54, .42)] : [
      joint(10.0 * rate, .55, .48), joint(7.4 * rate, .54, .56),
      joint(8.2 * rate, .54, .48), joint(6.0 * rate, .53, .56),
      joint(13.5 * rate, .55, .18), joint(15.2 * rate, .56, .18)];
  const phaseSeed = ((x * .037 + y * .019) % 6.2831853 + 6.2831853) % 6.2831853;
  const split = .56 * arm, tailLen = max(1, arm - split);
  const bendMax = min(.45, .55 * tailLen / max(1, halfSpan)), maxCross = .045 * w / arm;
  let phase = phaseSeed, lastX, lastY, lastAngle, ax, ay, c, s, cs, sn, lag, a0, a1, c0, s0, b0, b1, b2, b3, e0, e1;
  const gust = (f1, p1, f2, p2, w1) => sin(phase * f1 + p1) * w1 + sin(phase * f2 + p2) * (1 - w1);
  function step(dt, strength, wind, motion) {
    probe();
    const [pax, pay, ex, ey] = points.pos;
    const angle = atan2(ey - pay, ex - pax);
    c = cos(angle); s = sin(angle);
    ax = pax + c * ox - s * oy; ay = pay + s * ox + c * oy;
    if (lastX === undefined || dt > .12 || strength <= 0) {
      angles.fill(0); phase = phaseSeed;
      for (const fn of springs) fn(-1, 0, 0);
    } else if (soft && dt > 0) {
      phase += dt;
      const spin = atan2(sin(angle - lastAngle), cos(angle - lastAngle)) / dt;
      const vx = tassel || prop
        ? clamp((ax - lastX) / (dt * arm) * (prop ? .95 : 1.45), -14, 14)
        : clamp(((ax - lastX) / (dt * arm) - spin) * (chain ? 1.55 : 3.90), -18, 18);
      const vy = clamp((ay - lastY) / (dt * max(1, h)), -8, 8);
      const turn = clamp(motion?.turn || 0, -1, 1);
      const lean = clamp(motion?.lean || 0, -1, 1);
      const yaw = clamp(motion?.yaw || 0, -1, 1);
      const air = clamp((wind?.[0] || 0) / (2.2 * mass), -1, 1), lift = clamp((wind?.[1] || 0) / (2.2 * mass), -1, 1);
      const airMag = clamp(hypot(wind?.[0] || 0, wind?.[1] || 0) / 1.8, 0, 1);
      const bodyCue = turn * .05 + lean * .20 + yaw * .03;
      const n = min(6, max(1, ceil(dt * 120))), hStep = dt / n;
      for (let i = 0; i < n; i++) {
        if (chain) {
          angles[0] = springs[0](hStep, vx - vy * .25, angle * .85 + lean * .16 - turn * .06 + air * .08);
        } else if (prop) {
          angles[0] = springs[0](hStep, vx, air * .06 + gust(1.55, .3, 2.6, 0, .6) * airMag * .022);
        } else if (tassel) {
          angles[0] = springs[0](hStep, vx, air * .17 + bodyCue * .22 + gust(2, .4, 3.4, 0, .65) * airMag * .065);
          angles[1] = springs[1](hStep, .2 * vx, angles[0] + air * .09 + sin(phase * 2.7 - .8) * airMag * .085);
        } else for (let side = 0; side < 2; side++) {
          const sign = 2 * side - 1, a = 2 * side;
          const asymCue = bodyCue * (side ? 1.12 : .88) + sign * (turn * .055 + yaw * .025);
          angles[a] = springs[a](hStep, vx * (side ? 1.18 : .82) + sign * vy * .38,
            angle * .80 + asymCue + air * .28 + gust(2.1, side * 1.45, 3.5, side * 2.5, .65) * airMag * .095);
          angles[a + 1] = springs[a + 1](hStep, .50 * vx * (side ? 1.16 : .84),
            angles[a] * (side ? 1.08 : .94) + air * .16 + sign * (turn * .045 + yaw * .03) + sin(phase * 2.8 - .9 + side * 1.6) * airMag * .105);
          angles[4 + side] = springs[4 + side](hStep, sign * vy * 2.4 + vx * 1.50,
            .18 * air + sign * (.14 * lift + .08 * turn) + sin(phase * 3.1 + side * 1.9) * airMag * .065);
        }
      }
    }
    lastX = ax; lastY = ay; lastAngle = angle;
    const gain = soft * clamp(strength, 0, 1), swing = angle - angles[0] * gain;
    cs = cos(swing); sn = sin(swing); lag = chain ? angles[0] * gain * arm * .18 : 0;
    a0 = angles[0] * gain; a1 = a0 + clamp(angles[1] * gain - a0, -bendMax, bendMax);
    c0 = cos(a0); s0 = sin(a0);
    b0 = a0; b2 = clamp(angles[2] * gain, b0 - maxCross, b0 + .34);
    b1 = angles[1] * gain; b3 = clamp(angles[3] * gain, b1 - maxCross * 1.10, b1 + .38);
    e0 = angles[4] * gain; e1 = angles[5] * gain;
  }
  function apply(mesh, follow) {
    follow?.();
    for (let i = 0; i < mesh.pos.length; i += 2) {
      const rx = mesh.rest[i], ry = mesh.rest[i + 1];
      const dx = rx - x, dy = ry - y;
      if (rigid) {
        mesh.pos[i] = ax + cs * dx - sn * dy;
        mesh.pos[i + 1] = ay + sn * dx + cs * dy;
      } else if (chain) {
        const wt = sstep(-.16 * h, .08 * h, dy);
        if (wt <= 1e-4) continue;
        const pA = -a0, r = .26 * h, dxC = r * tanh(dx / r), cp = cos(pA), sp = sin(pA);
        const u = (cp - 1) * dxC - sp * dy + lag * clamp(dy / arm, 0, 1);
        const v = sp * dxC + (cp - 1) * dy;
        mesh.pos[i] += wt * (c * u - s * v);
        mesh.pos[i + 1] += wt * (s * u + c * v);
      } else if (prop || (tassel && dy <= split)) {
        mesh.pos[i] = ax + dx * c0 + dy * s0;
        mesh.pos[i + 1] = ay - dx * s0 + dy * c0;
      } else if (tassel) {
        const dy1 = dy - split, ang = lerp(a0, a1, clamp(dy1 / tailLen, 0, 1)), mid = .5 * (a0 + ang);
        mesh.pos[i] = ax + split * s0 + dy1 * sin(mid) + dx * cos(ang);
        mesh.pos[i + 1] = ay + split * c0 + dy1 * cos(mid) - dx * sin(ang);
      } else {
        const vNorm = clamp((ry - minY) / max(1, h), 0, 1);
        const side = tanh(dx / max(2, .08 * w));
        const uVert = clamp((vNorm - .38) / .62, 0, 1);
        const loop = sstep(.20 * w, .42 * w, abs(dx)) * sstep(.12, .26, vNorm) * (1 - sstep(.36, .52, vNorm));
        if (uVert <= 1e-4 && loop <= 1e-4) continue;
        const rootA = .5 * (b0 + b2) + .5 * (b2 - b0) * side;
        const tipA = .5 * (b1 + b3) + .5 * (b3 - b1) * side;
        const ear = (.5 * (e0 + e1) + .5 * (e1 - e0) * side) * loop;
        const whip = pow(uVert, 1.35), flare = pow(uVert, 1.60);
        const swingX = (.55 * sin(rootA) + .45 * sin(tipA)) * arm * 1.25 * whip;
        const liftY = -(abs(tipA) * .16 + max(0, side * tipA) * .08) * arm * flare;
        const u = swingX + dx * (cos(ear) - 1) - dy * sin(ear);
        const v = liftY + dx * sin(ear) + dy * (cos(ear) - 1);
        mesh.pos[i] += c * u - s * v;
        mesh.pos[i + 1] += s * u + c * v;
      }
    }
  }
  return { step, apply, reset: () => { lastX = undefined; phase = phaseSeed; } };
}

function insideParent(L, pb) {
  return L.x >= pb.x - .15 * L.w && L.x + L.w <= pb.x + pb.w + .15 * L.w &&
    L.y >= pb.y - .15 * L.h && L.y + L.h <= pb.y + pb.h + .15 * L.h;
}

function suspension(part, parent, kind, root, group) {
  const { L, mesh, ir } = part;
  const follow = (kind === 'bow' || kind === 'chain') && parent.mesh.columns && (!part.binding || insideParent(L, parent.L))
    ? bindSleeveTrim(mesh, parent)
    : (part.binding || part.trimSupport || kind === 'rigid' || kind === 'tassel' || kind === 'pendulum'
      ? null : bindSleeveTrim(mesh, parent));
  const driver = group ? (group.driver ??= createDriver(parent, kind, root, group.geom))
    : createDriver(parent, kind, root, [L.w, L.h, L.y, L.y + L.h, max(abs(L.x - root[0]), abs(L.x + L.w - root[0]), 1), ir.weight, ir.rigidity]);
  const seen = group ? (group.seen ??= new Set()) : null;
  function solve(dt, strength, wind, motion) {
    if (!seen) driver.step(dt, strength, wind, motion);
    else { if (!seen.size || seen.has(part)) { seen.clear(); driver.step(dt, strength, wind, motion); } seen.add(part); }
    driver.apply(mesh, follow);
  }
  solve.reset = () => { seen?.clear(); driver.reset(); };
  return solve;
}

function orderLinks(parts, links, attach) {
  if (!links.size) return parts;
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
      attach(p, link);
    }
    done.add(p);
    order.push(p);
  }
  for (const p of parts) visit(p);
  return order;
}

export function flexibleBow(layer) {
  return (layer.path === '上半身/リボン' || /^リボン[12]/.test(layer.name)) &&
    layer.rigidity !== 'rigid' && layer.runtime?.domain !== 'metal' && layer.runtime?.rigidity !== 1;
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
      if (ir.domain === 'hair' || ir.domain === 'skin' || ir.domain === 'eye') continue;
      if (!attach.parent && !neck && attach.frame !== 'body' && !p.trimSupport) continue;
      if (mode === 'fitted' && ir.rigidity < 0.45 && flexibleBow(L)) { kind = 'bow'; bow = true; }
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
    let root = bow ? bowKnotAnchor(L) : [L.x + .5 * L.w, L.y + .5 * L.h];
    if (attach.anchor) {
      const [u, v] = attach.anchor.map((a, i) => a * size[i]);
      if (u >= L.x && u < L.x + L.w && v >= L.y && v < L.y + L.h &&
          (!pixels || pixels(L)[4 * (floor(v - L.y) * L.w + floor(u - L.x)) + 3] >= 128)) root = [u, v];
    }
    if (!mode && kind === 'chain') {
      const pivot = pendant(L);
      if (pivot) root = pivot;
      else kind = 'fixed';
    }
    if (p.trimSupport && kind === 'fixed') continue;
    const base = parent.L;
    if (root[0] < base.x || root[0] >= base.x + base.w || root[1] < base.y || root[1] >= base.y + base.h) continue;
    if (kind === 'bow' && pixels && !p.trimSupport) {
      const col = floor(root[0] - base.x), row = floor(root[1] - base.y);
      if (pixels(base)[4 * (row * base.w + col) + 3] < 128) continue;
    }
    links.set(p, { parent, kind, root });
  }
  return orderLinks(parts, links, (p, link) => {
    p.constraint = link.kind === 'fixed' || link.kind === 'duplicate'
      ? bindSleeveTrim(p.mesh, link.parent)
      : suspension(p, link.parent, link.kind, link.root);
  });
}

export function bindK2D2Ornaments(parts, size) {
  const bySlice = new Map();
  for (const p of parts) if (p.binding && p.L.slice) bySlice.set(p.L.slice, p);
  const groups = new Map();
  for (const p of parts) {
    const { L, ir } = p, attach = ir?.attach, mode = attach?.mode;
    if (!p.binding || L.hidden || p.diff || p.trimSupport || L.dressHem || !attach || attach.frame === 'head' || !attach.parent) continue;
    const softLegacyBow = mode === 'fitted' && ir.rigidity < .45 && flexibleBow(L);
    if ((mode !== 'free' && mode !== 'hinged' && !softLegacyBow) || ['hair', 'skin', 'eye'].includes(ir.domain)) continue;
    const parent = bySlice.get(attach.parent);
    if (!parent || parent === p || !parent.mesh.columns) continue;
    const hasAnc = Array.isArray(attach.anchor) && attach.anchor.length >= 2;
    const neckChain = mode === 'hinged' && attach.frame === 'neck';
    if (!hasAnc && !neckChain && !(softLegacyBow || (mode === 'free' && ir.domain !== 'metal' && ir.rigidity < .95 && L.rigidity !== 'rigid' && flexibleBow(L)))) continue;
    const base = parent.L;
    let root;
    if (hasAnc) {
      const u = attach.anchor[0] * size[0], v = attach.anchor[1] * size[1];
      if (u >= base.x && u < base.x + base.w && v >= base.y && v < base.y + base.h) root = [u, v];
    }
    if (!root) {
      const fb = neckChain ? (pendant(L) || [L.x + .5 * L.w, L.y + .72 * L.h]) : bowKnotAnchor(L);
      root = [clamp(fb[0], base.x + 2, max(base.x + 2, base.x + base.w - 3)), clamp(fb[1], base.y + 2, max(base.y + 2, base.y + base.h - 2))];
    }
    const key = `${parent.L.slice}:${round(root[0] * 2)},${round(root[1] * 2)}`;
    let g = groups.get(key);
    if (!g) groups.set(key, g = { parent, root, members: [], hasAnc: false, neckChain: false });
    g.hasAnc ||= hasAnc;
    g.neckChain ||= neckChain;
    g.members.push(p);
  }
  const links = new Map();
  for (const g of groups.values()) {
    let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity, wSum = 0, softRig = -1;
    let allRigid = true, hasFree = false, hasHinged = false, hasDrape = false, hasSoft = false;
    for (const { L, ir } of g.members) {
      minX = min(minX, L.x); minY = min(minY, L.y);
      maxX = max(maxX, L.x + L.w); maxY = max(maxY, L.y + L.h);
      wSum += ir.weight;
      const rigid = ir.rigidity >= .95 || L.rigidity === 'rigid';
      if (!rigid) allRigid = false;
      if (ir.attach.mode === 'free' || (ir.attach.mode === 'fitted' && flexibleBow(L))) hasFree = true;
      else hasHinged = true;
      if (ir.role === 1) hasDrape = true;
      if (!rigid && ir.domain !== 'metal') { hasSoft = true; if (softRig < 0) softRig = ir.rigidity; }
    }
    const gw = max(1, maxX - minX), gh = max(1, maxY - minY), asp = gh / gw, avgW = wSum / g.members.length;
    const kind = g.neckChain ? 'chain'
      : !allRigid && (hasDrape || (hasFree && asp >= 2.2) || (hasHinged && asp >= 2.2 && avgW < .6)) ? 'tassel'
      : hasFree && hasSoft ? 'bow' : hasHinged && g.hasAnc ? 'pendulum' : null;
    if (!kind) continue;
    g.geom = [gw, gh, minY, maxY, max(abs(minX - g.root[0]), abs(maxX - g.root[0]), 1), avgW, softRig < 0 ? g.members[0].ir.rigidity : softRig];
    for (const m of g.members) links.set(m, { parent: g.parent, kind, root: g.root, group: g });
  }
  return orderLinks(parts, links, (p, link) => {
    p.clothRole = 0;
    p.constraint = suspension(p, link.parent, link.kind, link.root, link.group);
  });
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
    } else if (profile) {
      const row = round(y);
      if (row !== last) { [centre, radius] = profile(row, ceil(0.045 * h)); last = row; }
      dx = x - centre; dy = 0;
      const q = dx / max(0.07 * w, radius);
      z = min(0.24 * w, radius) * (0.34 + 0.78 * Math.exp(-1.16 * q * q));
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
      const sy = sin(ay), cy = cos(ay), sp = sin(ap), cp = cos(ap);
      const tx = dx * cy + z * sy, tz = z * cy - dx * sy;
      const ty = dy * cp - tz * sp;
      const k = f / max(f * 0.5, f + z - tz * cp - dy * sp);
      const ax = (tx * k - dx) * w, by = (ty * k - dy) * w;
      mesh.pos[i] += c * ax - s * by;
      mesh.pos[i + 1] += s * ax + c * by;
    }
  };
}
