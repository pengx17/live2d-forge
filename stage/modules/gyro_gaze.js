import { stT } from "./stage_i18n.js";

// Phone tilt as a gaze source: the stage behaves like a window into the room, so tilting the handset
// left or down turns the character toward the viewer who is holding it. Angles arrive in the device
// frame, so they are rotated into the screen frame and measured against a neutral captured on start.
const DEAD_DEG = 1.2;
const SPAN_X_DEG = 22;
const SPAN_Y_DEG = 16;
const RECENTER_RATE = 0.012;

export const gyroSupported = () =>
  typeof window !== "undefined" && typeof window.DeviceOrientationEvent !== "undefined";

export const gyroNeedsPermission = () =>
  gyroSupported() && typeof window.DeviceOrientationEvent.requestPermission === "function";

export async function requestGyroPermission() {
  if (!gyroNeedsPermission()) return gyroSupported() ? "granted" : "unsupported";
  try {
    return await window.DeviceOrientationEvent.requestPermission();
  } catch (_) {
    return "denied";
  }
}

export function createGyroGaze({ onGaze, onLost }) {
  let running = false;
  let neutral = null;
  let samples = 0;
  let lastSeen = 0;
  let smX = 0, smY = 0;
  let velX = 0, velY = 0;
  let prevX = null, prevY = null, prevT = 0;
  let raf = 0;

  const screenAngle = () => {
    const a = (window.screen && window.screen.orientation && window.screen.orientation.angle);
    return typeof a === "number" ? a : (window.orientation || 0);
  };

  // Device beta/gamma into screen-space tilt: x grows when the top of the screen leans right.
  const toScreen = (beta, gamma) => {
    switch (((screenAngle() % 360) + 360) % 360) {
      case 90: return [beta, -gamma];
      case 180: return [-gamma, -beta];
      case 270: return [-beta, gamma];
      default: return [gamma, beta];
    }
  };

  const onOrient = (ev) => {
    if (!running) return;
    const beta = typeof ev.beta === "number" ? ev.beta : null;
    const gamma = typeof ev.gamma === "number" ? ev.gamma : null;
    if (beta === null || gamma === null) return;
    const [sx, sy] = toScreen(beta, gamma);
    const now = performance.now();
    if (prevX !== null) {
      const dt = Math.max(0.004, Math.min(0.1, (now - prevT) / 1000));
      // Degrees per second of the handset itself: a shake should travel into the hair, not just the gaze.
      const rx = (sx - prevX) / dt;
      const ry = (sy - prevY) / dt;
      const a = 1 - Math.exp(-dt * 18);
      velX += (rx - velX) * a;
      velY += (ry - velY) * a;
    }
    prevX = sx; prevY = sy; prevT = now;
    lastSeen = now;
    if (!neutral) {
      neutral = { x: sx, y: sy };
      samples = 1;
      return;
    }
    if (samples < 12) {
      // Settle on whatever pose the handset is actually held in before steering anything.
      samples++;
      neutral.x += (sx - neutral.x) / samples;
      neutral.y += (sy - neutral.y) / samples;
      return;
    }
    // Slowly follow a new resting pose so walking around does not leave the gaze stuck off to one side.
    neutral.x += (sx - neutral.x) * RECENTER_RATE;
    neutral.y += (sy - neutral.y) * RECENTER_RATE;
    const dx = sx - neutral.x;
    const dy = sy - neutral.y;
    const band = (v, span) => {
      const m = Math.abs(v) < DEAD_DEG ? 0 : (v > 0 ? v - DEAD_DEG : v + DEAD_DEG);
      return Math.max(-1, Math.min(1, m / span));
    };
    // Tilting the right edge down swings the screen's normal left, which leaves the viewer off to the
    // right of it, so she turns right to keep facing them; standing the phone up lifts her gaze the same way.
    smX = band(dx, SPAN_X_DEG);
    smY = band(dy, SPAN_Y_DEG);
  };

  const tick = () => {
    if (!running) return;
    raf = requestAnimationFrame(tick);
    if (!neutral || samples < 12) return;
    if (performance.now() - lastSeen > 2500) {
      if (onLost) onLost();
      return;
    }
    onGaze(smX, smY, velX, velY);
  };

  return {
    isRunning: () => running,
    async start() {
      if (running || !gyroSupported()) return false;
      const state = await requestGyroPermission();
      if (state !== "granted" && gyroNeedsPermission()) return false;
      running = true;
      neutral = null;
      samples = 0;
      smX = smY = velX = velY = 0;
      prevX = prevY = null;
      lastSeen = performance.now();
      window.addEventListener("deviceorientation", onOrient, { passive: true });
      raf = requestAnimationFrame(tick);
      return true;
    },
    stop() {
      running = false;
      window.removeEventListener("deviceorientation", onOrient);
      if (raf) cancelAnimationFrame(raf);
      raf = 0;
      neutral = null;
    },
    recenter() {
      neutral = null;
      samples = 0;
    },
    // Reports whether readings ever arrived, so the UI can say so instead of looking broken.
    hasReadings: () => samples >= 12,
  };
}

export function mountGyroControl({ btn, isMobile, isEmbed, onGaze, onStop, onStatus, onError, onCloseMore }) {
  let gyroGaze = null;
  const wanted = () => { try { return localStorage.getItem("l2d_gyro") !== "0"; } catch (_) { return true; } };
  const setWanted = (on) => { try { localStorage.setItem("l2d_gyro", on ? "1" : "0"); } catch (_) {} };
  const syncBtn = () => {
    if (!btn) return;
    const on = Boolean(gyroGaze?.isRunning());
    btn.classList.toggle("active", on);
    btn.textContent = on ? (gyroGaze.hasReadings() ? stT("跟随手机", "Following") : stT("等待传感器", "Waiting…")) : stT("陀螺仪", "Gyro");
  };
  const ensure = () => (gyroGaze ||= createGyroGaze({
    onGaze: (nx, ny, vx, vy) => {
      if (btn && btn.textContent !== stT("跟随手机", "Following")) syncBtn();
      onGaze(nx, ny, vx, vy);
    },
    onLost: () => onStatus(stT("没读到陀螺仪数据", "No gyroscope readings")),
  }));
  if (btn && gyroSupported() && isMobile) {
    btn.hidden = false;
    btn.onclick = async () => {
      ensure();
      if (gyroGaze.isRunning()) { gyroGaze.stop(); onStop(); setWanted(false); syncBtn(); return; }
      setWanted(true);
      const ok = await gyroGaze.start();
      syncBtn();
      if (!ok) {
        onError(stT("陀螺仪没拿到权限：iOS 在「设置 → Safari → 动作与方向访问」里打开后再试",
          "Motion access was declined: turn on Settings → Safari → Motion & Orientation Access, then try again"));
        return;
      }
      onStatus(stT("举着手机转一转，她会跟着看你", "Tilt the phone and she follows you"));
      onCloseMore();
      setTimeout(() => {
        if (gyroGaze?.isRunning() && !gyroGaze.hasReadings()) {
          onError(stT("没收到陀螺仪数据：这台设备或浏览器可能不提供方向传感器",
            "No motion readings: this device or browser is not reporting orientation"));
        }
      }, 2500);
    };
  }
  if (isMobile && gyroSupported() && !isEmbed && wanted()) {
    ensure();
    if (gyroNeedsPermission()) {
      document.addEventListener("pointerup", async () => {
        if (!wanted() || gyroGaze.isRunning()) return;
        await gyroGaze.start(); syncBtn();
      }, { once: true });
    } else {
      gyroGaze.start().then(syncBtn);
    }
  }
  return { isRunning: () => Boolean(gyroGaze?.isRunning()) };
}
