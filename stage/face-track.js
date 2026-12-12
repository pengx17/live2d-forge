// Webcam face tracking for the stage: MediaPipe Face Landmarker, served from ./mediapipe/ so it loads without
// Google's CDN. Reports head angles in degrees and eye/mouth openness, mirrored like a mirror (the avatar turns
// to the screen side the user turns to).
const BASE = new URL("./mediapipe/", import.meta.url).href;
// Self-hosted first, as the README promises; a site that was published without running
// tools/fetch_stage_extras.mjs still gets a working tracker instead of a broken button.
const CDN = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/";
const CDN_MODEL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

async function pickSource() {
  try {
    const probe = await fetch(BASE + "vision_bundle.mjs", { method: "GET", cache: "force-cache" });
    const type = (probe.headers.get("content-type") || "").toLowerCase();
    if (probe.ok && !type.includes("text/html")) return { base: BASE, model: BASE + "face_landmarker.task" };
  } catch (_) {}
  return { base: CDN, model: CDN_MODEL };
}

function readFrame(res) {
  if (!res || !res.faceLandmarks || !res.faceLandmarks.length || !res.facialTransformationMatrixes?.length) return null;
  // Nose tip, in raw camera coordinates; the preview is mirrored, so the caller flips x to get where
  // the viewer actually is relative to the screen.
  const nose = res.faceLandmarks[0][1] || { x: 0.5, y: 0.5 };
  // Column-major 4x4; rows of the rotation part.
  const m = res.facialTransformationMatrixes[0].data;
  const r00 = m[0], r10 = m[1], r20 = m[2], r21 = m[6], r22 = m[10];
  const toDeg = 180 / Math.PI;
  const pitch = Math.atan2(r21, r22) * toDeg;
  const yaw = Math.asin(Math.max(-1, Math.min(1, -r20))) * toDeg;
  const roll = Math.atan2(r10, r00) * toDeg;
  const bs = {};
  for (const c of res.faceBlendshapes?.[0]?.categories || []) bs[c.categoryName] = c.score;
  const g = (k) => bs[k] || 0;
  return {
    yaw, pitch, roll,
    cx: nose.x, cy: nose.y,
    // MediaPipe's "Left" is the user's own left eye.
    blinkUserL: g("eyeBlinkLeft"), blinkUserR: g("eyeBlinkRight"),
    jaw: g("jawOpen"),
    smile: 0.5 * (g("mouthSmileLeft") + g("mouthSmileRight")),
    funnel: g("mouthFunnel"), pucker: g("mouthPucker"),
    browUp: 0.5 * (g("browOuterUpLeft") + g("browOuterUpRight")) + g("browInnerUp") * 0.5,
    // Gaze in the user's frame: +x toward the user's left, +y up.
    lookX: 0.5 * ((g("eyeLookOutLeft") - g("eyeLookInLeft")) + (g("eyeLookInRight") - g("eyeLookOutRight"))),
    lookY: 0.5 * ((g("eyeLookUpLeft") - g("eyeLookDownLeft")) + (g("eyeLookUpRight") - g("eyeLookDownRight"))),
  };
}

export async function startFaceTrack(video, onFrame) {
  const src = await pickSource();
  const vision = await import(src.base + "vision_bundle.mjs");
  const fileset = await vision.FilesetResolver.forVisionTasks(src.base.replace(/\/$/, "") + (src.base === CDN ? "/wasm" : ""));
  const make = (delegate) => vision.FaceLandmarker.createFromOptions(fileset, {
    baseOptions: { modelAssetPath: src.model, delegate },
    runningMode: "VIDEO",
    numFaces: 1,
    outputFaceBlendshapes: true,
    outputFacialTransformationMatrixes: true,
  });
  let landmarker;
  try { landmarker = await make("GPU"); } catch (_) { landmarker = await make("CPU"); }
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: "user" }, audio: false });
  } catch (err) {
    landmarker.close();
    const e = new Error(err && err.message ? err.message : "camera unavailable");
    e.cause = "camera";
    throw e;
  }
  video.srcObject = stream;
  video.muted = true;
  video.playsInline = true;
  await video.play();
  let stopped = false, raf = 0, lastT = -1;
  const loop = () => {
    if (stopped) return;
    raf = requestAnimationFrame(loop);
    if (video.readyState < 2 || video.currentTime === lastT) return;
    lastT = video.currentTime;
    onFrame(readFrame(landmarker.detectForVideo(video, performance.now())));
  };
  loop();
  return () => {
    stopped = true;
    cancelAnimationFrame(raf);
    stream.getTracks().forEach(t => t.stop());
    video.srcObject = null;
    landmarker.close();
  };
}
