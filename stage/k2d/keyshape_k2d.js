import { clamp, lerp, sstep } from './head3d_k2d.js?v=10.3.20';

export function setupKeyShapes(env) {
  const { gpu, model, byName, eyes, S } = env;
  const out = [0, 0];

  const BASE = [['closed', 0], ['o20', 0.2], ['o50', 0.5], ['o70', 0.7], ['open', 1], ['wide', 1.2]];
  const ROWS = 8;

  function makeKeyEye(key) {
    const KE = model.keyEye && model.keyEye[key];
    if (!KE) return null;
    const e = eyes[key], n = e.n, xa = e.xa;
    const K = {};
    const stepX = Math.max(4, 9 * S);
    const mk = (nm, L, k, fAbove) => {
      const nx = Math.max(6, Math.ceil(L.w / stepX));
      const nv = (nx + 1) * ROWS;
      const rest = new Float32Array(nv * 2);
      const uv = new Float32Array(nv * 2);
      const col = new Int16Array(nx + 1);
      const idx = [];
      for (let i = 0; i <= nx; i++) {
        const x = L.x + (L.w * i) / nx;
        const j = clamp(Math.round(x - xa), 0, n - 1);
        col[i] = j;
        const T = k.T[j], B = Math.max(k.B[j], T + 1), Lw = Math.max(k.L[j], B);
        const top = Math.min(L.y, T - 1), bot = Math.max(L.y + L.h, Lw + 1);
        const ys = [top, T, (T + B) / 2, B, B + (Lw - B) / 3, B + (2 * (Lw - B)) / 3, Lw, bot];
        for (let r = 0; r < ROWS; r++) {
          const v = i * ROWS + r;
          rest[v * 2] = x;
          rest[v * 2 + 1] = ys[r];
          uv[v * 2] = i / nx;
          uv[v * 2 + 1] = (ys[r] - L.y) / L.h;
          if (i < nx && r < ROWS - 1) idx.push(v, v + ROWS, v + 1, v + 1, v + ROWS, v + ROWS + 1);
        }
      }
      const mesh = gpu.makeMesh(new Float32Array(nv * 2), uv, new Uint16Array(idx));
      return { nm, L, k, nx, col, rest, mesh, tex: gpu.makeTexture(L.img), w: 0, fAbove, closed: !!k.closed };
    };
    const arr = (v) => Float32Array.from(v);
    for (const nm in KE) {
      const L = byName['目キー_' + nm + key];
      if (!L || !KE[nm].T) continue;
      const k = { T: arr(KE[nm].T), B: arr(KE[nm].B), L: arr(KE[nm].L), closed: KE[nm].closed };
      K[nm] = mk(nm, L, k, 1);
    }
    if (!K.open || !K.closed) return null;

    const under = byName['目キー_under' + key] ? mk('under', byName['目キー_under' + key], K.open.k, 0.4) : null;
    const corner = byName['目キー_corner' + key] ? mk('corner', byName['目キー_corner' + key], K.open.k, 1) : null;
    const ck = model.keyEyeCrease, cL = byName['目キー_crease' + key];
    const crease = cL && ck && K[ck] ? mk('crease', cL, K[ck].k, 0.4) : null;

    const has = (nm) => !!K[nm];
    const area = (nm) => {
      const k = K[nm].k;
      let s = 0;
      for (let i = Math.floor(n * 0.25); i < Math.ceil(n * 0.75); i++) s += Math.max(k.L[i] - k.B[i], 0);
      return s;
    };
    const base = BASE.filter(([nm]) => has(nm)).map(([nm, v]) => [nm, v]);
    {
      const a0 = area('open');
      const mid = base.filter(([nm]) => nm !== 'closed' && nm !== 'open' && nm !== 'wide');
      const cal = mid.map(([nm]) => area(nm) / Math.max(a0, 1));
      if (a0 > 1 && cal.every((v, i) => v > 0.03 && v < 0.97 && (i === 0 || v > cal[i - 1] + 0.03))) {
        mid.forEach((entry, i) => { entry[1] = cal[i]; });
      }
    }

    const T = new Float32Array(n), B = new Float32Array(n), Lw = new Float32Array(n);
    const ke = { K, under, corner, crease, T, B, Lw, apert: 1 };
    const add = (k, w) => {
      if (!w) return;
      for (let i = 0; i < n; i++) { T[i] += w * k.T[i]; B[i] += w * k.B[i]; Lw[i] += w * k.L[i]; }
    };
    const baseW = (o, f, wt) => {
      let a = base[0], b = base[0], t = 0;
      if (o >= base[base.length - 1][1]) a = b = base[base.length - 1];
      else for (let i = 0; i < base.length - 1; i++) {
        if (o >= base[i][1] && o <= base[i + 1][1]) { a = base[i]; b = base[i + 1]; t = (o - a[1]) / (b[1] - a[1]); break; }
      }
      wt[a[0]] = (wt[a[0]] || 0) + f * (1 - t);
      wt[b[0]] = (wt[b[0]] || 0) + f * t;
    };
    const wG = {}, wI = {};
    const REST = clamp(typeof model.keyEyeRest === 'number' ? model.keyEyeRest : 1, 0.6, 1);
    const XF = (t) => sstep(0.38, 0.62, t);
    const pic = (nm) => ((nm === 'o20' || nm === 'o50' || nm === 'o70' || nm === 'wide') && K.open ? 'open' : nm);

    ke.update = (o, s, tilt, jito, shut) => {
      o = clamp(o, 0, 1.2);
      s = has('smileClosed') && has('smileNarrow') ? clamp(s, 0, 1) : 0;
      const o1 = Math.min(o, 1);
      if (REST < 1) o = o <= 1 ? o * REST : REST + (o - 1) * (1.2 - REST) / 0.2;
      const sad = has('sad') ? clamp(-tilt, 0, 1) * o1 : 0;
      const gl_ = has('glare') ? clamp(tilt, 0, 1) * o1 : 0;
      const jt = has('jito') ? clamp(jito, 0, 1) * o1 : 0;
      const sh = has('shut') ? clamp(shut, 0, 1) : 0;

      for (const k in wG) wG[k] = 0;
      baseW(o, 1 - s, wG);
      if (s > 0) { wG.smileClosed = (wG.smileClosed || 0) + s * (1 - o1); wG.smileNarrow = (wG.smileNarrow || 0) + s * o1; }
      if (sh > 0 && wG.closed) { wG.shut = (wG.shut || 0) + wG.closed * sh; wG.closed *= 1 - sh; }

      T.fill(0); B.fill(0); Lw.fill(0);
      for (const k in wG) if (wG[k]) add(K[k].k, wG[k]);
      const md = sad + gl_ + jt;
      if (md > 0) {
        add(K.open.k, -md);
        if (sad) add(K.sad.k, sad);
        if (gl_) add(K.glare.k, gl_);
        if (jt) add(K.jito.k, jt);
      }

      let ap = 0, ap0 = 0;
      const ko = K.open.k;
      const minBand = 2 * S;
      for (let i = 0; i < n; i++) {
        if (Lw[i] < B[i]) { const m = (Lw[i] + B[i]) / 2; Lw[i] = B[i] = m; }
        if (T[i] > B[i] - minBand) T[i] = B[i] - minBand;
        ap += Lw[i] - B[i];
        ap0 += ko.L[i] - ko.B[i];
        const hgt = Lw[i] - B[i];
        e.Ut[i] = B[i] - Math.min(4 * S, hgt);
        e.Lt[i] = Math.max(Lw[i] + Math.min(1.5 * S, hgt), e.Ut[i]);
      }
      ke.apert = ap / Math.max(ap0, 1);

      for (const k in wI) wI[k] = 0;
      {
        let a = base[0], b = base[0], t = 0;
        if (o >= base[base.length - 1][1]) a = b = base[base.length - 1];
        else for (let i = 0; i < base.length - 1; i++) {
          if (o >= base[i][1] && o <= base[i + 1][1]) { a = base[i]; b = base[i + 1]; t = (o - a[1]) / Math.max(b[1] - a[1], 1e-6); break; }
        }
        const pa = pic(a[0]), pb = pic(b[0]), x = pa === pb ? 0 : XF(t);
        wI[pa] = (wI[pa] || 0) + 1 - x;
        wI[pb] = (wI[pb] || 0) + x;
      }
      if (sh > 0 && wI.closed) { const x = XF(sh); wI.shut = (wI.shut || 0) + wI.closed * x; wI.closed *= 1 - x; }
      if (s > 0) {
        const x = XF(s), nr = XF(o1);
        if (x > 0) {
          for (const k in wI) wI[k] *= 1 - x;
          wI.smileNarrow = (wI.smileNarrow || 0) + x * nr;
          wI.smileClosed = (wI.smileClosed || 0) + x * (1 - nr);
        }
      }
      if (md > 0) {
        const x = XF(Math.min(md, 1));
        if (x > 0) {
          const p4 = (v) => v * v * v * v, qv = p4(sad) + p4(gl_) + p4(jt);
          for (const k in wI) wI[k] *= 1 - x;
          if (sad) wI.sad = (wI.sad || 0) + x * p4(sad) / qv;
          if (gl_) wI.glare = (wI.glare || 0) + x * p4(gl_) / qv;
          if (jt) wI.jito = (wI.jito || 0) + x * p4(jt) / qv;
        }
      }
      for (const nm in K) K[nm].w = wI[nm] || 0;
    };

    const place = (q, dy = 0) => {
      const m = q.mesh, d = m.pos, r = q.rest, k = q.k;
      for (let i = 0; i <= q.nx; i++) {
        const j = q.col[i], Tc = T[j], Bc = B[j];
        const flat = k.L[j] - k.B[j] < 2 * S, Lc = flat ? Bc : Lw[j];
        const x = e.lashX(r[i * ROWS * 2]);
        const v0 = i * ROWS;
        for (let rr = 0; rr < ROWS; rr++) {
          let y;
          switch (rr) {
            case 0: y = r[v0 * 2 + 1] + (Tc - k.T[j]) * q.fAbove; break;
            case 1: y = k.T[j] + (Tc - k.T[j]) * q.fAbove; break;
            case 2: y = (k.T[j] + (Tc - k.T[j]) * q.fAbove + Bc) / 2; break;
            case 3: y = Bc; break;
            case 4: y = Bc + (Lc - Bc) / 3; break;
            case 5: y = Bc + (2 * (Lc - Bc)) / 3; break;
            case 6: y = Lc; break;
            default: y = r[(v0 + 7) * 2 + 1] + (Lc - Math.max(k.L[j], Math.max(k.B[j], k.T[j] + 1)));
          }
          e.group.apply(x, y + dy, out);
          d[(v0 + rr) * 2] = out[0];
          d[(v0 + rr) * 2 + 1] = out[1];
        }
      }
      gpu.uploadPos(m);
    };

    ke.drawUnder = (sel1, sel2) => {
      if (crease) { place(crease); gpu.drawMesh(crease.mesh, crease.tex, 1, { sel1, sel2 }); }
      if (under) { place(under); gpu.drawMesh(under.mesh, under.tex, 1, { sel1, sel2 }); }
      const ca = sstep(0.62, 0.92, ke.apert);
      if (corner && ca > 0.004) { place(corner); gpu.drawMesh(corner.mesh, corner.tex, ca, { sel1, sel2 }); }
    };
    ke.drawLash = (dy = 0) => {
      for (const nm in K) {
        const q = K[nm];
        if (q.w > 0.004) { place(q, dy); gpu.drawMesh(q.mesh, q.tex, q.w); }
      }
    };
    return ke;
  }

  const NC = 24, MR = 7;
  const PADX = 9 * S, PADY = 7 * S, STROKE = 6 * S;
  const SHARP = typeof model.mouthKeySharp === 'number' ? model.mouthKeySharp : 0;

  function makeKeyMouth(group) {
    const KM = model.keyMouth;
    if (!KM) return null;
    const K = {}, names = [];
    for (const nm in KM.keys) {
      const L = byName['口キー_' + nm], k = KM.keys[nm];
      if (!L) continue;
      const N = k.U.length, U = Float32Array.from(k.U), Lo = Float32Array.from(k.Lo);
      const cols = NC + 3, nv = cols * MR;
      const uv = new Float32Array(nv * 2), uu = new Float32Array(cols), idx = [];
      for (let c = 0; c < cols; c++) {
        const u = clamp((c - 1) / NC, 0, 1), f = u * (N - 1), i0 = Math.min(Math.floor(f), N - 2), t = f - i0;
        const x = c === 0 ? k.xa - PADX : c === cols - 1 ? k.xb + PADX : k.xa + (k.xb - k.xa) * u;
        const Uy = lerp(U[i0], U[i0 + 1], t), Ly = Math.max(lerp(Lo[i0], Lo[i0 + 1], t), Uy + 1), sw = Math.min(STROKE, (Ly - Uy) / 2);
        const ys = [Uy - PADY, Uy, Uy + sw, (Uy + Ly) / 2, Ly - sw, Ly, Ly + PADY];
        uu[c] = c === 0 ? -1 : c === cols - 1 ? 2 : u;
        for (let r = 0; r < MR; r++) {
          const v = c * MR + r;
          uv[v * 2] = (x - L.x) / L.w;
          uv[v * 2 + 1] = (ys[r] - L.y) / L.h;
          if (c < cols - 1 && r < MR - 1) idx.push(v, v + MR, v + 1, v + 1, v + MR, v + MR + 1);
        }
      }
      K[nm] = { nm, L, xa: k.xa, xb: k.xb, U, Lo, N, open: !!k.open, cols, uu, mesh: gpu.makeMesh(new Float32Array(nv * 2), uv, new Uint16Array(idx)), tex: gpu.makeTexture(L.img), wg: 0, wi: 0 };
      names.push(nm);
    }
    if (!K.closed) return null;
    const N = K.closed.N, cur = { xa: 0, xb: 0, U: new Float32Array(N), Lo: new Float32Array(N) };
    const W = {};
    for (const nm of names) W[nm] = nm === 'closed' ? 1 : 0;
    const km = { K, names, W, cur, has: (nm) => !!K[nm], openAmt: 0, shapeMod: null };

    km.step = (target, dt, rate) => {
      let s = 0;
      for (const nm of names) s += Math.max(target[nm] || 0, 0);
      const k = dt > 1e-5 ? 1 - Math.exp(-dt * rate) : 1;
      let sw = 0;
      for (const nm of names) {
        const tg = s > 1e-4 ? Math.max(target[nm] || 0, 0) / s : (nm === 'closed' ? 1 : 0);
        W[nm] += (tg - W[nm]) * k;
        sw += W[nm];
      }
      for (const nm of names) W[nm] /= sw || 1;
    };

    km.update = () => {
      cur.xa = cur.xb = 0; cur.U.fill(0); cur.Lo.fill(0);
      let wo = 0, wl = 0;
      for (const nm of names) {
        const w = W[nm], q = K[nm];
        if (w < 1e-4) continue;
        cur.xa += w * q.xa; cur.xb += w * q.xb;
        for (let i = 0; i < N; i++) { cur.U[i] += w * q.U[i]; cur.Lo[i] += w * q.Lo[i]; }
        if (q.open) wo += w; else wl += w;
      }
      km.openAmt = wo;
      const SM = km.shapeMod;
      if (SM) {
        let sx = 0, sy = 0, dy = 0, ws = 0;
        for (const nm of names) {
          const w = W[nm];
          if (w < 1e-4) continue;
          const m = SM[nm];
          sx += w * (m ? m.width : 1);
          sy += w * (m ? m.open : 1);
          dy += w * (m ? m.y : 0);
          ws += w;
        }
        if (ws > 0) { sx /= ws; sy /= ws; dy /= ws; }
        if (Math.abs(sx - 1) > 1e-4 || Math.abs(sy - 1) > 1e-4 || Math.abs(dy) > 1e-4) {
          const c = (cur.xa + cur.xb) / 2, oy = dy * 0.12 * (cur.xb - cur.xa), KC = K.closed;
          cur.xa = c + (cur.xa - c) * sx;
          cur.xb = c + (cur.xb - c) * sx;
          for (let i = 0; i < N; i++) {
            const m = (KC.U[i] + KC.Lo[i]) / 2;
            cur.U[i] = m + (cur.U[i] - m) * sy + oy;
            cur.Lo[i] = m + (cur.Lo[i] - m) * sy + oy;
          }
        }
      }
      const f = sstep(0.03, 0.2, wo);
      for (const nm of names) {
        const q = K[nm];
        q.wi = q.open ? (wo > 1e-4 ? (W[nm] / wo) * f : 0) : (wl > 1e-4 ? (W[nm] / wl) * (1 - f) : 0);
      }
      if (wl <= 1e-4 && wo > 1e-4) for (const nm of names) { const q = K[nm]; if (q.open) q.wi = W[nm] / wo; }
      if (wo <= 1e-4) for (const nm of names) { const q = K[nm]; if (!q.open) q.wi = W[nm] / (wl || 1); }
      if (SHARP > 0) {
        let so = 0, sp = 0;
        for (const nm of names) { const q = K[nm]; if (q.open && q.wi > 0) { so += q.wi; sp += Math.pow(q.wi, SHARP); } }
        if (sp > 0) for (const nm of names) { const q = K[nm]; if (q.open && q.wi > 0) q.wi = so * Math.pow(q.wi, SHARP) / sp; }
      }
    };

    const place = (q) => {
      const m = q.mesh, d = m.pos;
      for (let c = 0; c < q.cols; c++) {
        const u = clamp(q.uu[c], 0, 1), f = u * (N - 1), i0 = Math.min(Math.floor(f), N - 2), t = f - i0;
        const x = q.uu[c] < 0 ? cur.xa - PADX : q.uu[c] > 1 ? cur.xb + PADX : cur.xa + (cur.xb - cur.xa) * u;
        const Uy = lerp(cur.U[i0], cur.U[i0 + 1], t), Ly = Math.max(lerp(cur.Lo[i0], cur.Lo[i0 + 1], t), Uy + 1), sw = Math.min(STROKE, (Ly - Uy) / 2);
        const ys = [Uy - PADY, Uy, Uy + sw, (Uy + Ly) / 2, Ly - sw, Ly, Ly + PADY];
        for (let r = 0; r < MR; r++) {
          group.apply(x, ys[r], out);
          const v = c * MR + r;
          d[v * 2] = out[0];
          d[v * 2 + 1] = out[1];
        }
      }
      gpu.uploadPos(m);
    };

    km.draw = () => {
      for (const nm of names) {
        const q = K[nm];
        if (q.wi > 0.004) { place(q); gpu.drawMesh(q.mesh, q.tex, q.wi); }
      }
    };
    return km;
  }

  return { makeKeyEye, makeKeyMouth };
}
