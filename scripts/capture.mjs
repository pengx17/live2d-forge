import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { setTimeout as delay } from "node:timers/promises";
import { pipeline } from "node:stream/promises";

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
  for (const bin of [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/usr/bin/chromium", "/usr/bin/chromium-browser", "/usr/bin/google-chrome",
  ]) {
    if (fs.existsSync(bin)) return bin;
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
  let ws;
  async function close() {
    ws?.close();
    if (proc.exitCode === null && !proc.signalCode) proc.kill();
    const timer = setTimeout(() => proc.kill("SIGKILL"), 3000);
    await closed;
    clearTimeout(timer);
    fs.rmSync(profile, { recursive: true, force: true, maxRetries: 6, retryDelay: 100 });
  }
  try {
    const endpoint = await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(Error("Chromium start timeout")), 15000);
      let log = "";
      proc.once("error", reject);
      proc.once("close", () => { clearTimeout(timer); reject(Error("Chromium exited: " + log)); });
      proc.stderr.on("data", chunk => {
        log = (log + chunk).slice(-4096);
        const match = log.match(/DevTools listening on (ws:\/\/\S+)/);
        if (match) { clearTimeout(timer); resolve(match[1]); }
      });
    });
    const port = new URL(endpoint).port;
    const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`, { signal: AbortSignal.timeout(10000) })).json();
    const page = targets.find((t) => t.type === "page");
    if (!page) throw Error("Missing CDP page target");
    ws = new WebSocket(page.webSocketDebuggerUrl);
    await once(ws, "open", { signal: AbortSignal.timeout(10000) });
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
  ".woff2": "font/woff2", ".woff": "font/woff", ".ttf": "font/ttf",
  ".gif": "image/gif", ".avif": "image/avif", ".ico": "image/x-icon",
  ".webm": "video/webm", ".ogg": "audio/ogg", ".txt": "text/plain; charset=utf-8",
  ".zip": "application/zip", ".map": "application/json",
};

export function startStaticServer(dir, port = 0) {
  const root = fs.realpathSync(dir);
  return new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      try {
        const name = decodeURIComponent(req.url.split("?")[0]);
        if (!name.startsWith("/") || name.includes("\\") || name.split("/").includes("..")) throw Error("Invalid path");
        let file = path.join(root, name);
        if (fs.statSync(file).isDirectory()) file = path.join(file, "index.html");
        file = fs.realpathSync(file);
        const rel = path.relative(root, file);
        if (rel === ".." || rel.startsWith(".." + path.sep) || path.isAbsolute(rel)) throw Error("Outside stage");
        if (!fs.statSync(file).isFile()) throw Error("Not a file");
        const stream = fs.createReadStream(file);
        res.on("close", () => stream.destroy());
        stream.on("error", () => res.destroy());
        res.writeHead(200, { "Content-Type": MIME[path.extname(file).toLowerCase()] || "application/octet-stream", "Cache-Control": "no-store" });
        stream.pipe(res);
      } catch {
        res.writeHead(404, { "Cache-Control": "no-store" });
        res.end("Not found");
      }
    });
    server.on("error", reject);
    server.listen(port, "127.0.0.1", () => resolve(server));
  });
}

export class CdpSession {
  constructor(ws) {
    this.ws = ws;
    this.errors = [];
    this.pending = new Map();
    this.id = 0;
    ws.addEventListener("message", ({ data }) => {
      const { id, result, error, method, params } = JSON.parse(data);
      if (id) this.pending.get(id)?.(error?.message, result);
      if (method === "Runtime.exceptionThrown") {
        const e = params.exceptionDetails;
        this.errors.push(e.exception?.description ?? e.text);
      }
      if (method === "Runtime.consoleAPICalled" && params.type === "error")
        this.errors.push(params.args.map(a => a.value ?? a.description).join(" "));
    });
    ws.addEventListener("close", () => {
      for (const finish of this.pending.values()) finish("CDP closed");
    });
  }

  send(method, params = {}) {
    const id = ++this.id;
    return new Promise((resolve, reject) => {
      const finish = (message, value) => {
        clearTimeout(timer);
        this.pending.delete(id);
        if (message) reject(Error(method + ": " + message));
        else resolve(value);
      };
      const timer = setTimeout(() => finish("timeout"), 30000);
      this.pending.set(id, finish);
      try { this.ws.send(JSON.stringify({ id, method, params })); }
      catch (err) { finish(err.message); }
    });
  }

  async evalJs(expression) {
    const { result, exceptionDetails: e } = await this.send("Runtime.evaluate", {
      expression, returnByValue: true, awaitPromise: true,
    });
    if (e) throw Error(e.exception?.description ?? e.text);
    return result.value;
  }

  async waitFor(expression, timeout = 30000) {
    const end = Date.now() + timeout;
    do {
      if (await this.evalJs(expression)) return;
      await delay(100);
    } while (Date.now() < end);
    throw Error("Timed out waiting for " + expression);
  }

  async screenshot(out) {
    const { data } = await this.send("Page.captureScreenshot", { format: "png" });
    const png = Buffer.from(data, "base64");
    if (out) fs.writeFileSync(out, png);
    return png;
  }

  close() { this.ws.close(); }
}

function disableBust() {
  const original = window.fetch.bind(window);
  window.fetch = async (...args) => {
    const response = await original(...args);
    if (!response.ok || !response.url || !/\.k2d$/i.test(new URL(response.url).pathname)) return response;
    const bytes = new Uint8Array(await response.clone().arrayBuffer());
    const view = new DataView(bytes.buffer);
    const magic = bytes.length >= 8 && view.getUint32(0);
    if (magic !== 0x4b324431 && magic !== 0x4b324432) return response;
    const end = 8 + view.getUint32(4, true);
    if (end > bytes.length) throw Error("Invalid K2D header length");
    const header = bytes.subarray(8, end);
    const doc = JSON.parse(new TextDecoder().decode(header));
    if (magic === 0x4b324431 && doc.bustCups) doc.bustCups = null;
    else if (magic === 0x4b324432 && doc.stage && Object.hasOwn(doc.stage, "bustCups")) delete doc.stage.bustCups;
    else return response;
    const encoded = new TextEncoder().encode(JSON.stringify(doc));
    if (encoded.length > header.length) throw Error("Rewritten header exceeds original payload offset");
    header.set(encoded);
    header.fill(32, encoded.length);
    view.setUint32(4, header.length, true);
    return new Response(bytes);
  };
}

function beginFrames(bg, manual, noBust) {
  if (bg) {
    if (!CSS.supports("background", bg)) throw Error("Invalid background");
    document.body.style.setProperty("background", bg, "important");
  }
  if (!window.__k2d) return;
  if (noBust && window.__k2d.model.bustCups)
    throw Error("Expected bustCups to be disabled");
  if (manual) {
    window.__reset1999();
    window.__p2l.reset();
  }
}

function step(dt, i, inspect) {
  const t = dt * (i + 1);
  const mouse = [0.55 * Math.sin(t * 2), 0.18 * Math.sin(t * 3)];
  const eyeOpen = Math.min(1, Math.abs(t % 3.1 - 2.6) * 10);
  let error;
  try { window.__step1999(dt, { mouse, eyeOpen, limbs: true, head3d: true }, true); }
  catch (err) { error = String(err); }
  const debug = inspect || error ? window.__k2d.getSkeletonDebug?.() : null;
  return { error, inverted: debug?.inverted, anchorError: debug?.state.anchorError,
    rejected: debug?.stats.rejected, fallbacks: debug?.stats.fallbacks };
}

async function record(cdp, { out, frames, fps }, advance) {
  const ff = spawn("ffmpeg", ["-nostdin", "-v", "error", "-y", "-f", "image2pipe", "-framerate", String(fps),
    "-c:v", "png", "-i", "pipe:0", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264",
    "-profile:v", "high", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out],
    { stdio: ["pipe", "ignore", "inherit"] });
  const done = once(ff, "close");
  async function* images() {
    for (let i = 0; i < frames; ++i) {
      await advance(i);
      yield await cdp.screenshot();
    }
  }
  try {
    const [, [code]] = await Promise.all([pipeline(images(), ff.stdin), done]);
    if (code !== 0) throw Error("ffmpeg failed: " + code);
  } finally {
    if (ff.exitCode === null) ff.kill();
  }
}

async function capture(url, opts, report) {
  const { width, height, dpr, cmd, fps } = opts;
  const browser = await launchChromium(width, height);
  const cdp = new CdpSession(browser.ws);
  try {
    await cdp.send("Page.enable");
    await cdp.send("Runtime.enable");
    await cdp.send("Emulation.setDeviceMetricsOverride", { width, height, deviceScaleFactor: dpr, mobile: false });
    if (opts.noBust) await cdp.send("Page.addScriptToEvaluateOnNewDocument", { source: "(" + disableBust + ")()" });
    const loaded = new Promise(resolve => {
      const onLoad = ({ data }) => {
        if (JSON.parse(data).method !== "Page.loadEventFired") return;
        browser.ws.removeEventListener("message", onLoad);
        resolve();
      };
      browser.ws.addEventListener("message", onLoad);
    });
    const nav = await cdp.send("Page.navigate", { url });
    if (nav.errorText) throw Error(nav.errorText);
    await Promise.race([loaded, delay(30000, null, { ref: false }).then(() => { throw Error("Page load timeout"); })]);
    if (cmd !== "shot" || await cdp.evalJs("!!document.querySelector('canvas#stage')")) {
      await cdp.waitFor("(() => { const err = document.querySelector('#error')?.textContent; if(err) throw Error(err); return !!(window.__loadedCharId && window.__getStageStatus?.().loaderHidden); })()");
    }
    await cdp.evalJs("(" + beginFrames + ")(..." + JSON.stringify([opts.bg, cmd !== "shot", opts.noBust]) + ")");
    const check = cmd === "check";
    const start = cmd !== "shot" && await cdp.evalJs("window.__k2d.getSkeletonDebug?.()?.stats");
    async function advance(i) {
      const row = await cdp.evalJs("(" + step + ")(" + [1 / fps, i, check || i === opts.frames - 1].join(",") + ")");
      if (start && row.anchorError !== undefined) {
        report.inverted = row.inverted;
        report.anchorError = Math.max(report.anchorError ?? 0, row.anchorError);
        report.rejected = row.rejected - start.rejected;
        report.fallbacks = row.fallbacks - start.fallbacks;
      }
      if (row.error) throw Error(row.error);
      report.frames++;
    }
    if (cmd === "shot") {
      await delay(opts.wait);
      await cdp.screenshot(opts.out);
    } else if (cmd === "record") await record(cdp, opts, advance);
    else for (let i = 0; i < opts.frames; ++i) await advance(i);
  } finally {
    report.errors.push(...cdp.errors);
    cdp.close();
    await browser.close();
  }
}

const help = `node scripts/capture.mjs
  serve --dir DIR [--port 0]
  shot URL --out FILE.png [--wait-ms 500] [--dpr 2]
  record URL --out FILE.mp4 --frames N [--fps 60] [--dpr 1]
  check URL [--frames 60] [--out FILE.json]
  Shared: [--stage-dir DIR] [--width 800] [--height 1056] [--no-bust] [--bg CSS]
  Use / with --stage-dir for a loopback stage. --no-bust strips bust cups from the loaded bundle.
  Set CHROME_PATH to select Chromium. Recording requires ffmpeg.`;

async function main() {
  const string = { type: "string" };
  const { values: v, positionals: [cmd, target, extra] } = parseArgs({ allowPositionals: true, options: {
    help: { type: "boolean" }, "no-bust": { type: "boolean" }, "stage-dir": string, "wait-ms": string,
    dir: string, "site-dir": string, port: string, out: string, width: string, height: string, dpr: string, bg: string, fps: string, frames: string,
  } });
  if (!cmd || v.help) return console.log(help);
  function number(key, fallback, min = 1, max = Number.MAX_SAFE_INTEGER) {
    const n = Number(v[key] ?? fallback);
    if (!(n >= min && n <= max) || (key !== "dpr" && !Number.isInteger(n))) throw Error("Invalid --" + key);
    return n;
  }
  const origin = server => "http://127.0.0.1:" + server.address().port;
  const serveDir = v.dir || v["site-dir"];
  if (cmd === "serve" && serveDir && !target) {
    const server = await startStaticServer(serveDir, number("port", 0, 0, 65535));
    return console.log(origin(server) + "/");
  }
  if (!["shot", "record", "check"].includes(cmd) || !target || extra || (cmd !== "check" && !v.out)) throw Error(help);
  const opts = { cmd, out: v.out, bg: v.bg, noBust: v["no-bust"], width: number("width", 800), height: number("height", 1056),
    dpr: number("dpr", cmd === "shot" ? 2 : 1, 0.1), wait: number("wait-ms", 500, 0),
    fps: number("fps", 60), frames: number("frames", cmd === "record" ? undefined : 60) };
  if (v.out) fs.mkdirSync(path.dirname(v.out), { recursive: true });
  const report = { errors: [], frames: 0, inverted: null, anchorError: null, rejected: null, fallbacks: null };
  let server;
  try {
    let url = target;
    if (v["stage-dir"] && target.startsWith("/")) {
      server = await startStaticServer(v["stage-dir"]);
      url = origin(server) + target;
    }
    await capture(new URL(url).href, opts, report);
  } catch (err) {
    report.errors.push(err.message);
  } finally {
    if (server) await new Promise(resolve => server.close(resolve));
  }
  if (cmd !== "shot") {
    const json = JSON.stringify(report);
    console.log(json);
    if (cmd === "check" && v.out) fs.writeFileSync(v.out, json + "\n");
  } else if (report.errors.length) throw Error(report.errors.join("\n"));
  if (report.errors.length || report.inverted != null || report.anchorError > 0) process.exitCode = 1;
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url))
  main().catch(err => { console.error(err.message); process.exitCode = 1; });
