export const BRDF_WGSL = `
fn ggxIso(N: vec3f, V: vec3f, L: vec3f, rough: f32) -> f32 {
  let ndotl = max(dot(N, L), 0.0);
  let ndotv = max(dot(N, V), 0.001);
  if (ndotl <= 0.0001) { return 0.0; }
  let H = normalize(L + V);
  let ndoth = max(dot(N, H), 0.0);
  let a = max(0.04, rough * rough);
  let a2 = a * a;
  let d = ndoth * ndoth * (a2 - 1.0) + 1.0;
  let D = a2 / (3.14159265 * max(0.0002, d * d));
  let k = (rough + 1.0) * (rough + 1.0) * 0.125;
  let gV = ndotv / (ndotv * (1.0 - k) + k);
  let gL = ndotl / (ndotl * (1.0 - k) + k);
  return min(D * gV * gL / max(0.04, 4.0 * ndotv * ndotl), 10.0);
}

fn ggxAniso(N: vec3f, V: vec3f, L: vec3f, T: vec3f, B: vec3f, alphaT: f32, alphaB: f32) -> f32 {
  let ndotl = max(dot(N, L), 0.0);
  let ndotv = max(dot(N, V), 0.001);
  if (ndotl <= 0.0001) { return 0.0; }
  let H = normalize(L + V);
  let ndoth = max(dot(N, H), 0.0);
  let tdoth = dot(T, H);
  let bdoth = dot(B, H);
  let a2 = max(0.0004, alphaT * alphaB);
  let dDenom = (tdoth * tdoth) / (alphaT * alphaT) + (bdoth * bdoth) / (alphaB * alphaB) + ndoth * ndoth;
  let D = 1.0 / (3.14159265 * a2 * max(0.0004, dDenom * dDenom));
  let k = 0.5 * (alphaT + alphaB);
  let gV = ndotv / (ndotv * (1.0 - k) + k);
  let gL = ndotl / (ndotl * (1.0 - k) + k);
  return min(D * gV * gL / max(0.05, 4.0 * ndotv * ndotl), 12.0);
}

fn kajiyaKay(T: vec3f, H: vec3f, expPow: f32) -> f32 {
  let tdoth = clamp(dot(T, H), -1.0, 1.0);
  let sinTH = sqrt(max(0.0, 1.0 - tdoth * tdoth));
  let dirAtten = smoothstep(-0.92, 0.08, tdoth);
  return dirAtten * pow(sinTH, expPow);
}

fn schlickFresnel(f0: vec3f, cosTheta: f32) -> vec3f {
  let x = clamp(1.0 - cosTheta, 0.0, 1.0);
  let x2 = x * x;
  return f0 + (vec3f(1.0) - f0) * (x2 * x2 * x);
}

fn evalCharlieSheen(roughness: f32, ndoth: f32) -> f32 {
  let r = clamp(roughness, 0.12, 1.0);
  let invR = 1.0 / (r * r);
  let cos2h = ndoth * ndoth;
  let sin2h = max(1.0 - cos2h, 0.0078125);
  return min((2.0 + invR) * pow(sin2h, invR * 0.5) / 6.2831853, 4.5);
}

// Neubelt & Pettineo (2013) cloth visibility term used in Google Filament.
fn vNeubelt(ndotv: f32, ndotl: f32) -> f32 {
  return min(1.0 / max(4.0 * (ndotl + ndotv - ndotl * ndotv), 0.04), 2.5);
}

fn evalIridescence(cosTheta: f32, thicknessNm: f32) -> vec3f {
  let opd = 2.0 * 1.33 * thicknessNm * sqrt(max(0.05, 1.0 - (1.0 - cosTheta * cosTheta) / 1.7689));
  let phase = opd * vec3f(0.0101, 0.0116, 0.0136);
  return clamp(vec3f(0.5) + vec3f(0.5) * cos(phase + vec3f(0.15, 0.45, 0.85)), vec3f(0.0), vec3f(1.0));
}

fn sampleEnvIBL(R: vec3f, rough: f32, bgMode: f32, L_key: vec3f, keyCol: vec3f, rimCol: vec3f) -> vec3f {
  let rDir = normalize(R);
  let sharp = clamp(1.0 - rough, 0.0, 1.0);
  let pKey = mix(3.5, 44.0, sharp * sharp);
  let pSoft = mix(2.0, 14.0, sharp);
  let up = clamp(rDir.y * 0.5 + 0.5, 0.0, 1.0);
  var dome = vec3f(0.0);
  if (bgMode < 1.5) {
    let skyCol = vec3f(0.58, 0.68, 0.82);
    let gndCol = vec3f(0.28, 0.19, 0.12);
    let wallCol = vec3f(0.14, 0.19, 0.18);
    dome = mix(gndCol, mix(wallCol, skyCol, smoothstep(0.35, 0.92, up)), smoothstep(0.12, 0.62, up));
    let winDir = normalize(vec3f(-0.74, 0.46, 0.48));
    let winDot = max(dot(rDir, winDir), 0.0);
    let winPane = pow(winDot, pSoft) * 1.35 + pow(winDot, pKey) * 1.85;
    let sunHot = pow(max(dot(rDir, normalize(L_key)), 0.0), pKey * 1.4) * 2.4;
    let fillDir = normalize(vec3f(0.62, 0.18, 0.76));
    let fillGlow = pow(max(dot(rDir, fillDir), 0.0), 4.0) * vec3f(0.22, 0.28, 0.30);
    dome += keyCol * (winPane * 0.65 + sunHot * 0.45) + rimCol * pow(winDot, pSoft * 0.7) * 0.35 + fillGlow;
  } else if (bgMode >= 1.5 && bgMode < 2.5) {
    let ceilCol = vec3f(0.11, 0.08, 0.12);
    let floorCol = vec3f(0.18, 0.09, 0.045);
    dome = mix(floorCol, ceilCol, smoothstep(0.18, 0.82, up));
    let kDot = max(dot(rDir, normalize(L_key)), 0.0);
    let hearth = pow(kDot, pSoft) * 1.25 + pow(kDot, pKey * 1.2) * 2.6;
    let secDir = normalize(vec3f(-L_key.x * 0.65, 0.25, 0.70));
    let secGlow = pow(max(dot(rDir, secDir), 0.0), mix(3.0, 18.0, sharp)) * vec3f(0.55, 0.30, 0.14);
    let coolBack = pow(max(dot(rDir, normalize(vec3f(0.55, 0.58, -0.58))), 0.0), 6.0) * vec3f(0.22, 0.26, 0.40);
    dome += keyCol * hearth * 0.72 + secGlow * 0.45 + coolBack * 0.35;
  } else {
    let zenCol = vec3f(0.16, 0.22, 0.38);
    let horCol = vec3f(0.08, 0.10, 0.18);
    dome = mix(horCol, zenCol, smoothstep(0.15, 0.88, up));
    let mDot = max(dot(rDir, normalize(L_key)), 0.0);
    let moonDisk = pow(mDot, pKey * 1.5) * 2.8 + pow(mDot, pSoft) * 1.05;
    let silverRim = pow(max(dot(rDir, normalize(vec3f(-0.45, 0.68, 0.56))), 0.0), mix(4.0, 22.0, sharp)) * vec3f(0.32, 0.40, 0.58);
    dome += mix(vec3f(0.86, 0.91, 1.04), rimCol, 0.50) * moonDisk * 0.75 + silverRim * 0.42;
  }
  return max(dome, vec3f(0.0));
}
`;
