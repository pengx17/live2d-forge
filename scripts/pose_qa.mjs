export async function checkArmOwnership(model, decode) {
  const errors = [];
  for (const arm of model.limbs?.arms ?? []) {
    const {side, sh, el, tip} = arm;
    const onSide = prefix => model.layers.filter(l => l.limbSide === side &&
      !l.hidden && (l.opacity ?? 1) > 0 && l.name?.startsWith(prefix));
    const upper = onSide('arm_upper_'), hand = onSide('forearm_hand_');
    if (!upper.length || !hand.length) continue;
    const points = arm.wr === undefined ? [sh,el,tip] : [sh,el,arm.wr,tip];
    if (!points.every(p => Array.isArray(p) && p.length === 2 && p.every(Number.isFinite))) {
      errors.push(`Invalid arm landmarks on side ${side}`);
      continue;
    }
    const length = (a,b) => Math.hypot(a[0]-b[0],a[1]-b[1]);
    const radius = Math.min(64, Math.max(2, Math.round(Math.min(length(sh,el),length(el,tip)) * .06)));
    const w = radius*2+1;
    async function coverage(point, layers) {
      const box = {x:Math.round(point[0])-radius,y:Math.round(point[1])-radius,w,h:w};
      const painted = new Uint8Array(w*w);
      for (const l of layers) {
        if (l.x>=box.x+w || l.y>=box.y+w || l.x+l.w<=box.x || l.y+l.h<=box.y) continue;
        const rgba = await decode(l, box);
        for (let i=0; i<painted.length; i++) if (rgba[4*i+3]>=128) painted[i]=1;
      }
      return painted.reduce((a,b)=>a+b,0)/painted.length;
    }
    const sleeve = onSide('sleeve_outer_');
    const tipCoverage = await coverage(tip,hand);
    const joints = [['shoulder',sh,upper,hand], ['fingertip',tip,hand,sleeve]];
    if (arm.wr) joints.push(['wrist',arm.wr,hand,sleeve]);
    for (const [joint, point, expected, competing] of joints) {
      const own = joint==='fingertip' ? tipCoverage : await coverage(point,expected);
      if (own>=.05) continue;
      const other = await coverage(point,competing);
      if (other>=.75) {
        if (joint==='wrist' && tipCoverage<.05) {
          errors.push(`Arm fingertip [${tip}] and wrist [${point}] on side ${side} both miss ${hand.map(l=>l.name).join('+')}, wrist lies on sleeve`);
          continue;
        }
        errors.push(`Arm ${joint} on side ${side} at [${point}] lies on ${competing.map(l=>l.name).join('+')} (${Math.round(other*100)}%), expected ${expected.map(l=>l.name).join('+')} (${Math.round(own*100)}%)`);
      }
    }
  }
  return errors;
}
