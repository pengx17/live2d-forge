import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import { once } from "node:events";

function findChromium() {
  if (process.env.CHROME_PATH) return process.env.CHROME_PATH;
  const windows = process.platform === "win32";
  const local = process.env.LOCALAPPDATA || path.join(os.homedir(), "AppData", "Local");
  if (windows) {
    const roots = [process.env.ProgramFiles, process.env["ProgramFiles(x86)"], local].filter(Boolean);
    for (const name of ["Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe"]) {
      for (const root of roots) {
        const bin = path.join(root, name);
        if (fs.existsSync(bin)) return bin;
      }
    }
  }
  const caches = windows ? [path.join(local, "ms-playwright")] : [
    path.join(os.homedir(), "Library/Caches/ms-playwright"),
    path.join(os.homedir(), ".cache/ms-playwright"),
  ];
  for (const cache of caches) {
    if (!fs.existsSync(cache)) continue;
    for (const dir of fs.readdirSync(cache).sort().reverse()) {
      if (!dir.startsWith("chromium_headless_shell-")) continue;
      const root = path.join(cache, dir);
      for (const sub of fs.readdirSync(root)) {
        const bin = path.join(root, sub, windows ? "chrome-headless-shell.exe" : "chrome-headless-shell");
        if (fs.existsSync(bin)) return bin;
      }
    }
  }
  for (const bin of [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/usr/bin/chromium", "/usr/bin/chromium-browser", "/usr/bin/google-chrome",
  ]) {
    if (fs.existsSync(bin)) return bin;
  }
  throw new Error("Chrome, Edge or Chromium not found. Set CHROME_PATH to the browser executable.");
}

export async function launchChromium(width, height, flags = []) {
  const bin = findChromium();
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), "l2d-cdp-"));
  const args = [
    ...(path.basename(bin).includes("headless-shell") ? [] : ["--headless=new"]),
    "--remote-debugging-port=0", `--user-data-dir=${profile}`,
    "--no-first-run", "--no-default-browser-check", "--enable-unsafe-webgpu",
    ...(process.platform === "darwin" ? ["--use-angle=metal"] : []),
    ...(process.platform === "linux" ? ["--no-sandbox", "--disable-gpu-sandbox"] : []),
    ...flags, `--window-size=${width},${height}`, "about:blank",
  ];
  const proc = spawn(bin, args, { windowsHide: true, stdio: ["ignore", "ignore", "pipe"] });
  const closed = once(proc, "close").catch(() => {});
  async function close() {
    if (proc.exitCode === null && !proc.signalCode) proc.kill();
    await closed;
    fs.rmSync(profile, { recursive: true, force: true, maxRetries: 6, retryDelay: 100 });
  }
  try {
    const endpoint = await new Promise((resolve, reject) => {
      let stderr = "";
      const timer = setTimeout(() => reject(new Error(`Chromium start timeout: ${stderr}`)), 15000);
      proc.once("error", (err) => { clearTimeout(timer); reject(err); });
      proc.once("exit", (code) => {
        clearTimeout(timer);
        reject(new Error(`Chromium exited (${code}): ${stderr}`));
      });
      proc.stderr.on("data", (chunk) => {
        stderr = (stderr + chunk).slice(-4096);
        const match = stderr.match(/DevTools listening on (ws:\/\/[^\s]+)/);
        if (match) { clearTimeout(timer); resolve(match[1]); }
      });
    });
    const port = new URL(endpoint).port;
    const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
    const page = targets.find((t) => t.type === "page");
    const ws = new WebSocket(page.webSocketDebuggerUrl);
    await once(ws, "open");
    return { ws, close };
  } catch (err) {
    await close();
    throw err;
  }
}

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".svg": "image/svg+xml",
  ".wasm": "application/wasm",
  ".k2d": "application/octet-stream",
  ".p2lrt": "application/octet-stream",
  ".mp3": "audio/mpeg",
  ".mp4": "video/mp4",
  ".wav": "audio/wav",
  ".woff2": "font/woff2",
};

export function startStaticServer(dir, port = 0) {
  const root = fs.realpathSync(dir);
  return new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      try {
        const url = new URL(req.url, "http://localhost");
        let file = path.join(root, decodeURIComponent(url.pathname));
        if (fs.statSync(file).isDirectory()) file = path.join(file, "index.html");
        file = fs.realpathSync(file);
        const rel = path.relative(root, file);
        if (rel === ".." || rel.startsWith(".." + path.sep) || path.isAbsolute(rel)) throw Error("Outside stage");
        const stream = fs.createReadStream(file);
        stream.on("error", () => res.destroy());
        res.writeHead(200, { "Content-Type": MIME[path.extname(file).toLowerCase()] || "application/octet-stream", "Cache-Control": "no-store" });
        stream.pipe(res);
      } catch {
        res.writeHead(404);
        res.end("Not found");
      }
    });
    server.on("error", reject);
    server.listen(port, "127.0.0.1", () => resolve(server));
  });
}
