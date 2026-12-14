const motesCanvas = document.getElementById("motes");
const mctx = motesCanvas.getContext("2d");
const MOTES = Array.from({ length: 24 }, (_, i) => ({
  x: (i * 0.6180339) % 1, y: (i * 0.381966 + 0.13) % 1,
  r: 1.2 + (i % 4) * 0.75, vx: 0.004 + (i % 3) * 0.0025, vy: -0.005 - (i % 5) * 0.0018,
  alpha: 0.14 + (i % 4) * 0.06, phase: i * 1.17,
}));
const moteSprite = (() => {
  const c = document.createElement("canvas");
  c.width = c.height = 32;
  const g = c.getContext("2d");
  const gr = g.createRadialGradient(16, 16, 0, 16, 16, 16);
  gr.addColorStop(0, "rgba(255,232,196,1)");
  gr.addColorStop(0.45, "rgba(245,204,154,0.45)");
  gr.addColorStop(1, "rgba(245,204,154,0)");
  g.fillStyle = gr; g.fillRect(0, 0, 32, 32);
  return c;
})();
let motesW = 1, motesH = 1, motesAccum = 0;
function syncMotesSize() {
  const r = motesCanvas.getBoundingClientRect();
  motesW = Math.max(1, Math.round(r.width));
  motesH = Math.max(1, Math.round(r.height));
  motesCanvas.width = motesW; motesCanvas.height = motesH;
}
syncMotesSize();
window.addEventListener("resize", syncMotesSize, { passive: true });
export function drawMotes(dt, t, forceDraw, enabled) {
  const hide = !enabled || document.body.classList.contains("bg-paper");
  if (hide) {
    if (motesCanvas.style.display !== "none") motesCanvas.style.display = "none";
    motesAccum = 0; return;
  }
  if (motesCanvas.style.display === "none") { motesCanvas.style.display = ""; syncMotesSize(); forceDraw = true; }
  motesAccum += dt;
  if (!forceDraw && motesAccum < (1 / 30)) return;
  const stepDt = motesAccum; motesAccum = 0;
  mctx.clearRect(0, 0, motesW, motesH);
  for (let i = 0; i < MOTES.length; i++) {
    const m = MOTES[i];
    m.x = (m.x + m.vx * stepDt + 1) % 1;
    m.y = (m.y + m.vy * stepDt + 1) % 1;
    const tw = 0.55 + 0.45 * Math.sin(t * 1.4 + m.phase);
    const d = m.r * 6.4;
    mctx.globalAlpha = m.alpha * tw;
    mctx.drawImage(moteSprite, m.x * motesW - d * 0.5, m.y * motesH - d * 0.5, d, d);
  }
  mctx.globalAlpha = 1;
}
