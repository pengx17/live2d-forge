#!/usr/bin/env node
import { execFileSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const stage = path.join(root, "stage");
const entries = JSON.parse(fs.readFileSync(path.join(stage, "manifest.json"), "utf8"));

async function download(url, file, expectedHash) {
  const response = await fetch(url, { signal: AbortSignal.timeout(60000) });
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  const data = Buffer.from(await response.arrayBuffer());
  if (expectedHash && crypto.createHash("sha256").update(data).digest("hex").slice(0, 10) !== expectedHash) {
    throw new Error(`Checksum mismatch for ${url}. Use the .k2d matching stage/manifest.json.`);
  }
  fs.writeFileSync(file, data, { flag: expectedHash ? "wx" : "w" });
  console.log(path.relative(root, file));
}

if (process.argv.includes("--models")) {
  for (const { k2d, k2dHash } of entries) {
    if (!k2d) continue;
    const name = path.basename(k2d);
    const file = path.join(stage, name);
    if (fs.existsSync(file)) continue;
    if (!k2dHash) throw new Error(`Missing k2dHash for ${name}`);
    await download(`https://live2d-workflow.pages.dev/stage/${encodeURIComponent(name)}`, file, k2dHash);
  }
} else {
  const dist = path.join(root, "pages_dist", "stage");
  const media = path.join(dist, "mediapipe");
  fs.mkdirSync(media, { recursive: true });
  const base = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14";
  await download(`${base}/vision_bundle.mjs`, path.join(media, "vision_bundle.mjs"));
  for (const suffix of ["", "_nosimd"]) {
    for (const ext of ["js", "wasm"]) {
      const name = `vision_wasm${suffix}_internal.${ext}`;
      await download(`${base}/wasm/${name}`, path.join(media, name));
    }
  }
  await download("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task", path.join(media, "face_landmarker.task"));
  const vts = path.join(dist, "vts");
  fs.mkdirSync(vts, { recursive: true });
  for (const { id } of entries) {
    const cwd = path.join(root, "build", id);
    if (!fs.existsSync(path.join(cwd, "vts"))) continue;
    const file = path.join(vts, `${id}.zip`);
    fs.rmSync(file, { force: true });
    const options = { cwd, windowsHide: true, stdio: "inherit" };
    if (process.platform === "win32") {
      execFileSync("tar.exe", ["-a", "-cf", file, "--exclude=*.report.json", "vts"], options);
    } else {
      execFileSync("zip", ["-qr", file, "vts", "-x", "*.report.json"], options);
    }
  }
}
