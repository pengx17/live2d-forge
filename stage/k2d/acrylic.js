// A sprite only changes when its source pixels change. Bake its dry pigment and
// height together before deformation, then light the height gradient each frame.
const BRUSH_WGSL = `
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var linear: sampler;
@group(0) @binding(2) var plate: texture_storage_2d<rgba8unorm, write>;

fn hash(p: vec2f) -> vec3f {
  var v = fract(p.xyx * vec3f(0.1031, 0.1030, 0.0973));
  v += dot(v, v.yxz + 33.33);
  return fract((v.xxy + v.yzz) * v.zyx);
}

fn tone(uv: vec2f, lod: f32, fallback: f32) -> f32 {
  let c = textureSampleLevel(source, linear, uv, lod);
  let y = dot(c.rgb, vec3f(0.299, 0.587, 0.114)) / max(c.a, 0.01);
  return mix(fallback, y, smoothstep(0.28, 0.90, c.a));
}

// Fit each flat brush to the tangent of a broad fold at its fixed seed.
// Neighboring fragments thus use the same brush orientation and center tone.
fn passOfPaint(p: vec2f, inv: vec2f, size: f32, lod: f32, under: vec2f, y: f32) -> vec2f {
  var coat = under;
  var z = -1.0;
  let cell = floor(p / size);
  for (var j = -1; j <= 1; j++) {
    for (var i = -1; i <= 1; i++) {
      let id = cell + vec2f(f32(i), f32(j));
      let seed = hash(id + size);
      if (seed.z <= z) { continue; }
      let center = (id + 0.5 + (seed.xy - 0.5)*0.68) * size;
      let d = (p - center) / size;
      if (dot(d, d) > 1.53) { continue; }
      let uv = center * inv;
      let src = textureSampleLevel(source, linear, uv, lod - 0.85);
      if (src.a < 0.58) { continue; }
      let paint = dot(src.rgb, vec3f(0.299, 0.587, 0.114)) / src.a;
      let jump = abs(paint - y);
      if (jump > 0.23) { continue; }
      let dx = vec2f(size*inv.x*0.42, 0.0);
      let dy = vec2f(0.0, size*inv.y*0.42);
      let gx = tone(uv + dx, lod, paint) - tone(uv - dx, lod, paint);
      let gy = tone(uv + dy, lod, paint) - tone(uv - dy, lod, paint);
      let a = tone(uv + dx + dy, lod, paint);
      let b = tone(uv + dx - dy, lod, paint);
      let c = tone(uv - dx + dy, lod, paint);
      let e = tone(uv - dx - dy, lod, paint);
      let tangent = vec2f(-gy - 0.5*(a+c-b-e), gx + 0.5*(a+b-c-e));
      let strength = smoothstep(0.034, 0.32, length(tangent));
      let lean = (seed.x-0.5)*0.23 + 0.28*sin(uv.y*4.2+uv.x*2.4);
      let longAxis = vec2f(lean, 1.0);
      let alongFold = select(-tangent, tangent, dot(tangent,longAxis) >= 0.0);
      let t = normalize(alongFold + longAxis*(1.0-strength)*0.115);
      let along = dot(d, t);
      let crosswise = dot(d, vec2f(t.y, -t.x)) + (seed.y-0.5)*along*along*0.14;
      let width = 0.224 + seed.y*0.172;
      if (abs(crosswise) > width + 0.06) { continue; }
      let u = crosswise * size;
      let strand = hash(vec2f(floor(u * 0.81), seed.x*71.0));
      let end = 0.83 + 0.21*seed.x + strand.x*0.12 + crosswise*(seed.y-0.5)*0.39;
      let dist = min(width - abs(crosswise) + strand.y*0.023, end - abs(along));
      let dry = smoothstep(0.59, 1.09, abs(along)) * smoothstep(0.58, 0.92, strand.y);
      let cover = smoothstep(-0.024, 0.023, dist) * (1.0-dry) * (1.0-smoothstep(0.092, 0.23, jump));
      if (cover < 0.01) { continue; }
      let ridge = exp(-abs(dist*size-1.0)*0.81);
      let groove = strand.z*0.19 + 0.045*sin(2.5*u + seed.z*22.0);
      let h = 0.24 + (0.20*seed.z + 0.29*ridge + groove)*(0.39+0.61*strength);
      let dab = paint + (seed.x-0.5)*0.042 + (strand.y-0.5)*0.016;
      coat = mix(coat, vec2f(dab, h), cover);
      z = seed.z;
    }
  }
  return coat;
}

@compute @workgroup_size(8, 8)
fn paintSprite(@builtin(global_invocation_id) index: vec3u) {
  let dim = textureDimensions(plate);
  if (any(index.xy >= dim)) { return; }
  let src = textureLoad(source, vec2i(index.xy), 0);
  if (src.a <= 0.01) {
    textureStore(plate, index.xy, vec4f(0.0));
    return;
  }
  let inv = 1.0 / vec2f(dim);
  let p = vec2f(index.xy) + 0.5;
  let y = dot(src.rgb, vec3f(0.299, 0.587, 0.114)) / src.a;
  let coarse = passOfPaint(p, inv, 44.0, 4.1, vec2f(y, 0.21), y);
  let detail = smoothstep(0.036, 0.16, abs(coarse.x - y));
  var finish = coarse;
  if (detail > 0.01) {
    let fine = passOfPaint(p, inv, 15.0, 2.86, vec2f(y, coarse.y), y);
    finish = mix(coarse, fine, detail);
  }
  textureStore(plate, index.xy, vec4f(finish*src.a, 0.0, src.a));
}
`;

export function createPaintCache(device, sampler, makeTexBind, generateMipmaps, trackedTextures) {
  let pipeline;
  const cache = new WeakMap();
  return function paintSprite(sprite) {
    const hit = cache.get(sprite);
    if (hit && hit.revision === sprite.revision) return hit.bg;
    pipeline ??= device.createComputePipeline({
      layout: 'auto',
      compute: { module: device.createShaderModule({ code: BRUSH_WGSL }), entryPoint: 'paintSprite' },
    });
    const { w, h } = sprite;
    const levels = Math.min(sprite.mipLevelCount, 4);
    const tex = hit?.tex ?? device.createTexture({
      size: [w, h], format: 'rgba8unorm', mipLevelCount: levels,
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    if (!hit) trackedTextures.push(tex);
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: sprite.tex.createView() },
        { binding: 1, resource: sampler },
        { binding: 2, resource: tex.createView({ mipLevelCount: 1 }) },
      ],
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8));
    pass.end();
    device.queue.submit([encoder.finish()]);
    generateMipmaps(tex, levels);
    const bg = hit?.bg ?? makeTexBind(tex).bg;
    cache.set(sprite, { bg, tex, revision: sprite.revision });
    return bg;
  };
}
