import { clothRole } from './cloth.js';

const domains = ['skin', 'hair', 'fabric', 'metal', 'dielectric', 'eye'];
const frames = new Set(['head', 'neck', 'body', 'arm_l', 'arm_r', 'leg_l', 'leg_r', 'prop']);
const unit = n => Number.isFinite(n) && n >= 0 && n <= 1;
const vector = (v, n) => Array.isArray(v) && v.length === n && v.every(unit);
const edge = e => e && typeof e.neighbor === 'string' && e.neighbor && ['sliding', 'fixed'].includes(e.kind)
  && Number.isSafeInteger(e.underlap_px) && e.underlap_px >= 0;

export function validIR(ir) {
  const a = ir?.attach;
  return !!a && frames.has(a.frame) && domains.includes(ir.domain) && vector(ir.mat, 4)
    && unit(ir.rigidity) && unit(ir.weight) && Number.isInteger(ir.seamGroup) && ir.seamGroup >= 0 && ir.seamGroup <= 255
    && typeof ir.occluder === 'boolean' && (a.anchor === undefined || vector(a.anchor, 2))
    && (a.occluded === undefined || typeof a.occluded === 'boolean')
    && (a.parent == null || typeof a.parent === 'string')
    && (a.edges === undefined || (Array.isArray(a.edges) && a.edges.every(edge)));
}

function legacy(layer) {
  const { name, path = '', surface } = layer;
  if (/^(後ろ髪|結び髪|頭\/(中髪|前髪))/.test(path) || /^(前髪|中髪|後ろ髪|結び髪|後頭部|頭頂発冠|左横髪|右横髪|横前髪|中央前髪|後髪)/.test(name))
    return ['hair', [0.38, 0, 0.70, 0]];
  if (/^(輪郭ベース|顎裏|首|forearm_hand_|hand_|arm_upper_|leg_)/.test(name) || path === '頭/耳')
    return ['skin', [0.55, 0, 0, 0.45]];
  if (/^(瞳|白目|ハイライト)/.test(name)) return ['eye', [0.10, 0, 0, 0.20]];
  if (/^(上まぶた肌|頬|鼻|眉|口|上まつ毛|下まつ毛|閉じ目)/.test(name))
    return ['skin', [0.55, 0, 0, 0.45]];
  if (surface === 'wax') return ['dielectric', [0.76, 0, 0.05, 0.25]];
  if (surface === 'silver') return ['metal', [0.20, 0.92, 0, 0]];
  if (surface === 'matte') return ['fabric', [0.80, 0, 0.12, 0]];
  if (/accessory|jewel|gem|pendant|earring|hairpin|necklace|bracelet|brooch|crown|tiara|ring|choker|buckle|耳飾|ピン留め|アクセ|首飾|腕輪|宝石/i.test(path+name))
    return ['dielectric', [0.19, 0, 0.15, 0.65]];
  return ['fabric', [0.65, 0, 0.55, 0]];
}

export function runtimeIR(layer, height) {
  const authored = validIR(layer.ir);
  const ir = authored ? layer.ir : null;
  const [domain, mat] = ir ? [ir.domain, ir.mat] : legacy(layer);
  const role = domain === 'fabric' ? clothRole(ir ? { name: layer.name } : layer) : 0;
  const attach = ir?.attach ?? { frame: domain === 'hair' ? 'head' : 'body' };
  const root = attach.anchor && Number.isFinite(layer.y + layer.h + height) ? Math.max(0, Math.min(1, (attach.anchor[1]*height - layer.y)/Math.max(1,layer.h))) : 0;
  return {
    authored, domain, mat, attach, root,
    overrideMaterial: authored || ['matte', 'wax', 'silver'].includes(layer.surface),
    fixedGroup: ir?.seamGroup && attach.edges?.some(e => e.kind === 'fixed') ? ir.seamGroup : 0,
    seamGroup: ir?.seamGroup ?? 0, occluder: ir?.occluder ?? true,
    weight: ir?.weight ?? (role === 1 ? 0.52 : domain === 'hair' ? 0.35 : 0.75),
    rigidity: ir?.rigidity ?? (layer.rigidity === 'rigid' ? 1 : role === 2 ? 0.31 : 0.18),
    role: role || (authored && domain === 'fabric' ? 4 : 0),
  };
}
