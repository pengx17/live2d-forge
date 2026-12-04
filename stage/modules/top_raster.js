// Coarse painter's-order visibility rasterizer & visible hair strand tracer.
// Renderer-agnostic (reads CPU-cached `p.textureAlphaPages` populated during texture decode, zero GPU readback stall).

export function computeTopMeshRaster(p, G = 256) {
  const rt = p.rt;
  const cell = Math.max(p.width, p.height) / G;
  const top = new Int16Array(G * G).fill(-1);
  const own = new Map();

  const alphaPages = p.textureAlphaPages || [];

  const n = Math.min(rt.p2l_render_commands(p.rig, p.commandsPointer, p.commandCapacity), p.commandCapacity);
  const cmds = Array.from(new Int32Array(rt.memory.buffer, p.commandsPointer, n));
  for (const mi of cmds) {
    if (mi < 0 || !(rt.p2l_mesh_opacity(p.rig, mi) > 0.5)) continue;
    const mesh = p.meshes[mi], page = alphaPages[mesh.texture];
    const v = p.meshVertices(mi), idx = mesh.indices, uv = mesh.uvs;
    for (let t = 0; t + 2 < idx.length; t += 3) {
      const i0 = idx[t] * 2, i1 = idx[t + 1] * 2, i2 = idx[t + 2] * 2;
      const ax = v[i0] / cell, ay = v[i0 + 1] / cell;
      const bx = v[i1] / cell, by = v[i1 + 1] / cell;
      const cx = v[i2] / cell, cy = v[i2 + 1] / cell;
      const area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay);
      if (Math.abs(area) < 1e-9) continue;
      const gx0 = Math.max(0, Math.floor(Math.min(ax, bx, cx))), gx1 = Math.min(G - 1, Math.ceil(Math.max(ax, bx, cx)));
      const gy0 = Math.max(0, Math.floor(Math.min(ay, by, cy))), gy1 = Math.min(G - 1, Math.ceil(Math.max(ay, by, cy)));
      for (let gy = gy0; gy <= gy1; gy++) {
        const qy = gy + 0.5;
        for (let gx = gx0; gx <= gx1; gx++) {
          const qx = gx + 0.5;
          const l1 = ((bx - qx) * (cy - qy) - (cx - qx) * (by - qy)) / area;
          const l2 = ((cx - qx) * (ay - qy) - (ax - qx) * (cy - qy)) / area;
          const l3 = 1 - l1 - l2;
          if (l1 < 0 || l2 < 0 || l3 < 0) continue;
          if (page) {
            const u = l1 * uv[i0] + l2 * uv[i1] + l3 * uv[i2];
            const w = l1 * uv[i0 + 1] + l2 * uv[i1 + 1] + l3 * uv[i2 + 1];
            const tx = Math.min(page.tw - 1, Math.max(0, Math.floor(u * page.tw)));
            const ty = Math.min(page.th - 1, Math.max(0, Math.floor(w * page.th)));
            if (page.alpha[ty * page.tw + tx] < 128) continue;
          }
          top[gy * G + gx] = mi;
          let o = own.get(mi);
          if (!o) { o = new Uint8Array(G * G); own.set(mi, o); }
          o[gy * G + gx] = 1;
        }
      }
    }
  }
  return { G, cell, top, own };
}

export function traceVisibleStrands(raster, mi) {
  const { G, cell, top } = raster;
  const minRun = 3, rowStep = 3;
  const strands = [];
  for (let gy = 0; gy < G; gy += rowStep) {
    const runs = [];
    let x0 = -1;
    for (let gx = 0; gx <= G; gx++) {
      const on = gx < G && top[gy * G + gx] === mi;
      if (on && x0 < 0) x0 = gx;
      else if (!on && x0 >= 0) {
        if (gx - x0 >= minRun) runs.push([x0, gx - 1]);
        x0 = -1;
      }
    }
    const used = new Set();
    for (const r of runs) {
      const mid = (r[0] + r[1]) * 0.5;
      let best = -1, bestD = 1e9;
      for (let i = 0; i < strands.length; i++) {
        const s = strands[i];
        if (used.has(i) || gy - s.gy > rowStep * 2) continue;
        const d = Math.abs(mid - s.mid);
        if (d < Math.max(8, (r[1] - r[0]) * 0.7) && d < bestD) { best = i; bestD = d; }
      }
      const pt = [(mid + 0.5) * cell, (gy + 0.5) * cell];
      if (best >= 0) {
        strands[best].pts.push(pt);
        strands[best].mid = mid;
        strands[best].gy = gy;
        used.add(best);
      } else {
        strands.push({ pts: [pt], mid, gy });
      }
    }
  }
  return strands.map(s => s.pts);
}
