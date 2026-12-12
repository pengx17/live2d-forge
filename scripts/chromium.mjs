import fs from "node:fs";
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
