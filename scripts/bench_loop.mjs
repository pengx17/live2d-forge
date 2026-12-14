import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import http from "node:http";
import { once } from "node:events";
import { createHash } from "node:crypto";
import { parseArgs } from "node:util";
import { pathToFileURL } from "node:url";
import { execFileSync, spawn } from "node:child_process";
import { launchChromium } from "./chromium.mjs";

const root = path.resolve(import.meta.dirname, "..");
const fitColumn = "scale=480:720:force_original_aspect_ratio=decrease:force_divisible_by=2";
const read = file => JSON.parse(fs.readFileSync(file, "utf8"));
const sha = bytes => createHash("sha256").update(bytes).digest("hex");
const git = (...args) => execFileSync("git", args, { cwd: root, encoding: "utf8", maxBuffer: 32 << 20, windowsHide: true });
const inside = (dir, file) => {
  const rel = path.relative(dir, file);
  return !path.isAbsolute(rel) && rel !== ".." && !rel.startsWith(".." + path.sep);
};

function save(file, data) {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  const tmp = file + ".tmp";
  fs.writeFileSync(tmp, JSON.stringify(data, null, 2) + "\n", { flag: "wx" });
  fs.renameSync(tmp, file);
}

function size(dir) {
  if (!fs.existsSync(dir)) return 0;
  const stat = fs.lstatSync(dir);
  if (stat.isSymbolicLink()) throw Error("Unexpected link: " + dir);
  return stat.isDirectory() ? fs.readdirSync(dir).reduce((n, f) => n + size(path.join(dir, f)), 0) : stat.size;
}

function gateHash() {
  const qa = "packages/qa/src";
  const files = ["pose_qa", "capture_qa"].map(f => "scripts/" + f + ".mjs");
  files.push("src/main.pion", "src/clip_tools.pion", "packages/cv/src/color.pion");
  for (const f of fs.readdirSync(path.join(root, qa)).sort()) if (f.endsWith(".pion")) files.push(qa + "/" + f);
  return sha(JSON.stringify(files.map(f => [f, sha(fs.readFileSync(path.join(root, f)))])));
}

function hygiene(config) {
  const blocked = [...Object.keys(config.targets), ...(config.privateTerms ?? [])].map(s => s.toLowerCase());
  const unsafe = text => /[\\/](users|home)[\\/]|\b[a-z]:[\\/]|(?:^|[\\/])loop[\\/]|[a-f0-9]{64}/i.test(text)
    || blocked.some(term => text.toLowerCase().includes(term));
  const violations = [];
  for (const range of ["--cached", "origin/main...HEAD"]) {
    const diff = (...options) => git("diff", "--no-renames", "--no-ext-diff", "--no-textconv", "--diff-filter=d", range, ...options);
    for (const line of diff("--numstat", "-z").split("\0").filter(Boolean)) {
      const file = line.split("\t").slice(2).join("\t");
      if (line.startsWith("-\t") || unsafe(file) || /(^|\/)(bench-state|bench|scorecard)\.json$|\.(png|jpe?g|webp|avif|gif|psd|k2d|mov|mp4|zip)$/i.test(file))
        violations.push({ range, file });
    }
    if (diff("-U0").split("\n").some(line => line.startsWith("+") && unsafe(line.slice(1))))
      violations.push({ range, addedText: true });
  }
  return violations;
}

async function command(cmd, args, { env, budget }, allowFailure = false) {
  console.error(">", cmd, ...args);
  const child = spawn(cmd, args, { cwd: root, env, windowsHide: true, stdio: ["ignore", "pipe", "inherit"] });
  let output = "";
  child.stdout.setEncoding("utf8").on("data", chunk => { output += chunk; process.stderr.write(chunk); });
  let exceeded;
  const monitor = setInterval(() => {
    try { budget(); } catch (err) { exceeded = err; child.kill(); }
  }, 500);
  const [code] = await once(child, "close").finally(() => clearInterval(monitor));
  if (exceeded) throw exceeded;
  budget();
  if (code !== 0 && !allowFailure) throw Error(path.basename(cmd) + " exited " + code);
  return { ok: code === 0, output };
}

async function regress(ctx, full = false) {
  const checks = {};
  for (const action of full ? ["fmt", "check", "test"] : ["test"]) {
    const args = action === "fmt" ? ["fmt", "--check"] : [action];
    const { ok, output } = await command("pionc", [...args, "--json"], ctx, true);
    const result = ok && JSON.parse(output);
    checks[action] = ok && result.ok === true && (action !== "test" || result.failed === 0);
  }
  const tests = fs.readdirSync(path.join(root, "scripts")).filter(f => f.endsWith(".test.mjs")).map(f => "scripts/" + f);
  checks.node = (await command(process.execPath, ["--test", ...tests], ctx, true)).ok;
  return checks;
}

const green = checks => Object.values(checks).every(ok => ok === true);
const verdict = (code, verdict, extra) => ({ code, verdict, ...extra });

function verificationStatus(verification) {
  const { ok, ...gates } = verification?.report ?? {};
  const names = Object.keys(gates);
  const failed = names.filter(name => gates[name]?.ok !== true);
  // The verifier returns a passing placeholder without bad_bbox if the original could not be decoded.
  const complete = ["orig_rest_fidelity", "garment_z_order", "amodal_margin", "back_hair_skull_solid",
    "hair_dedup_iou", "face_rest_fidelity", "motion_imprint", "limb_pair_separation"].every(k => names.includes(k)) &&
    Array.isArray(gates.orig_rest_fidelity?.bad_bbox);
  const passed = verification?.ok === true && ok === true && complete && !failed.length;
  return { complete, passed, total: names.length, failed };
}

function grade(state, ctx, measurement, psdHash) {
  const { ring, target, item } = ctx;
  state.ring = ring;
  const key = ring + "/" + target;
  if (ring === 2) return state.scores[key] = verdict(0, "NEED_HUMAN_EYE", { ring, target, psdHash, ...measurement });
  const { verification, ...data } = measurement;
  if (psdHash) {
    const { passed, total, failed, complete } = verificationStatus(verification);
    data.checks.verify = passed;
    data.verify = { total, failed };
    if (!data.checks.verify) {
      const reason = failed.length ? failed.join(", ") : complete ? "command failed" : "incomplete report or missing original";
      data.errors = [...(data.errors ?? []), "verify: " + reason];
      if (!data.metrics) {
        delete state.ring1_passed[target];
        return state.scores[key] = verdict(1, "VERIFY_FAILED",
          { ring, target, green: false, passed: false, streak: 0, psdHash, ...data });
      }
    }
  }
  const metric = item.metric ?? "copiedTrim";
  const value = data.metrics[metric];
  if (!Number.isFinite(value)) throw Error("Missing metric " + metric);
  const old = state.scores[key];
  const prev = old?.metric === metric ? old.metrics[metric] : undefined;
  const trend = prev == null ? "BASELINE" : value < prev ? "IMPROVED" : value > prev ? "REGRESSED" : "FLAT";
  const ready = value <= (item.max ?? 0) && green(data.checks);
  const streak = !ready && ["FLAT", "REGRESSED"].includes(trend) ? old.streak + 1 : 0;
  const passed = ready && data.live;
  if (passed) state.ring1_passed[target] = psdHash;
  else delete state.ring1_passed[target];
  if (ready) state.ready = { target, main: git("rev-parse", "origin/main").trim() };
  const result = ready ? "READY_FOR_PR" : streak >= 2 ? "STOP_LOSS" : trend;
  return state.scores[key] = verdict(streak >= 2 ? 3 : 0, result,
    { ring, target, metric, green: ready, passed, streak, psdHash, ...data });
}

function outputPath(file) {
  if (fs.existsSync(file) || path.dirname(file) === file) return fs.realpathSync(file);
  return path.join(outputPath(path.dirname(file)), path.basename(file));
}

function options(argv) {
  const options = {};
  for (const key of ["bench-dir", "work-dir", "state", "ring", "target", "max-gib"]) options[key] = { type: "string" };
  for (const key of ["json", "allow-gate-update", "ack-pr", "with-public"]) options[key] = { type: "boolean" };
  const { positionals, values: flags } = parseArgs({ args: argv, options, allowPositionals: true });
  const [action] = positionals;
  if (!flags["bench-dir"] || positionals.length !== 1 || !["status", "eval", "pr-check"].includes(action))
    throw Error("Usage: bench_loop.mjs status|eval|pr-check --bench-dir DIR [--ring 1|2 --target ID]");
  const bench = fs.realpathSync(flags["bench-dir"]);
  const config = read(path.join(bench, "bench.json"));
  const input = f => path.resolve(bench, f);
  const work = outputPath(path.resolve(flags["work-dir"] ?? path.join(os.tmpdir(), "forge-" + sha(bench).slice(0, 12))));
  const file = outputPath(path.resolve(flags.state ?? path.join(work, "bench-state.json")));
  const scratch = path.join(work, "scratch");
  for (const dest of [work, file]) {
    if (inside(bench, dest) || inside(root, dest)) throw Error("Keep work and state outside the benchmark and repository");
  }
  if (inside(scratch, file) || ["scorecard.json", "compare.png", "ring2_compare.mp4"].some(name => path.join(work, name) === file))
    throw Error("State must be separate from evaluation outputs");
  const limit = Number(flags["max-gib"] ?? 4) * 2 ** 30;
  if (!Number.isFinite(limit) || limit <= 0) throw Error("Expected a positive --max-gib");
  const budget = (extra = 0, bytes = size(work)) => {
    if (bytes + extra > limit) throw verdict(4, "SPACE_LIMIT_EXCEEDED", { bytes, extra, limit });
    return bytes + extra;
  };
  const env = { ...process.env, NB3_HAIR_FINISH: "off" };
  if (config.binDir) env.PATH = input(config.binDir) + path.delimiter + process.env.PATH;
  return { action, flags, config, input, work, file, scratch, budget, env, target: flags.target, ring: Number(flags.ring) };
}

async function execute(ctx, measure) {
  const { config, input, action, flags, file, scratch, work, ring, target, budget } = ctx;
  if (action === "pr-check") {
    const violations = hygiene(config);
    if (violations.length) return verdict(1, "HYGIENE_FAILED", { violations });
    const checks = await regress(ctx, true);
    return green(checks) ? verdict(0, "PASS", { checks }) : verdict(1, "FAIL", { checks });
  }
  const fresh = () => ({ ring: 1, scores: {}, ring1_passed: {} });
  let state = fs.existsSync(file) ? read(file) : fresh();
  // Old approvals predate independent verification and share the same gate hash.
  for (const id of Object.keys(config.targets)) {
    const key = "1/" + id;
    if (state.scores[key]?.checks?.verify === true) continue;
    if (state.ready?.target === id) delete state.ready;
    delete state.ring1_passed[id];
    if (state.scores[key]?.green) delete state.scores[key];
  }
  if (action === "eval") {
    let gate;
    try { gate = gateHash(); } catch { return verdict(2, "GATE_TAMPERED"); }
    if (state.gate && gate !== state.gate) {
      if (!flags["allow-gate-update"]) return verdict(2, "GATE_TAMPERED");
      state = { ...fresh(), ready: state.ready };
    }
    state.gate = gate;
    budget();
  }
  if (state.ready) {
    const main = git("rev-parse", "origin/main").trim();
    if (flags["ack-pr"] || (main !== state.ready.main && git("rev-parse", "HEAD").trim() === main)) {
      delete state.ready;
      save(file, state);
    }
  }
  if (action === "status") {
    const targets = {}, gaps = {};
    for (const [id, item] of Object.entries(config.targets))
      targets[id] = state.scores["1/" + id] ?? { available: !!(item.cache || item.psd) };
    for (const id of Object.keys(config.gaps ?? {})) gaps[id] = state.scores["2/" + id] ?? null;
    return verdict(0, "STATUS", { ring: state.ring, ready: state.ready ?? null, targets, gaps, work, bytes: size(work) });
  }
  if (state.ready) return verdict(6, "READY_FOR_PR", state.ready);
  const gap = ring === 2 && config.gaps?.[target];
  const id = gap ? gap.target : target;
  const item = config.targets[id];
  if (![1, 2].includes(ring) || !Object.hasOwn(config.targets, id) || (ring === 2 && !gap))
    throw Error("Expected --ring 1 --target ID or --ring 2 --target GAP from bench.json");
  if (state.scores[ring + "/" + target]?.streak >= 2) return verdict(3, "STOP_LOSS", { target });
  const approved = state.ring1_passed[id];
  if (ring === 2 && !approved) return verdict(5, "RING1_REQUIRED");
  if (!item.cache && !item.psd) throw Error("Reference only: missing offline cache or PSD");
  save(file, state);
  fs.mkdirSync(work, { recursive: true });
  fs.mkdirSync(scratch);
  try {
    const psd = path.join(scratch, "model.psd");
    Object.assign(ctx, { item, gap, psd, exe: path.join(scratch, process.platform === "win32" ? "forge.exe" : "forge") });
    if (item.psd) {
      budget(size(input(item.psd)));
      fs.copyFileSync(input(item.psd), psd);
    }
    const built = item.psd || await assemble(ctx);
    const psdHash = built ? sha(fs.readFileSync(psd)) : null;
    if (ring === 2 && psdHash !== approved) return verdict(5, "RING1_REQUIRED");
    const data = built ? await measure(ctx)
      : { metrics: { assemblyErrors: 1 }, checks: { assembly: false }, live: false };
    budget();
    if (state.gate !== gateHash()) return verdict(2, "GATE_TAMPERED");
    const card = grade(state, ctx, data, psdHash);
    save(file, state);
    save(path.join(work, "scorecard.json"), card);
    return card;
  } finally {
    fs.rmSync(scratch, { recursive: true, force: true, maxRetries: 4 });
  }
}

export async function run(argv, measure = evaluate) {
  try {
    return await execute(options(argv), measure);
  } catch (e) {
    if (e.verdict) return e;
    return verdict(1, "ERROR", { message: e.message });
  }
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const args = process.argv.slice(2);
  const result = await run(args);
  if (!args.includes("--json") && !args.includes("pr-check")) console.log("VERDICT=" + result.verdict);
  console.log(JSON.stringify(result, null, args.includes("--json") ? 0 : 2));
  process.exitCode = result.code;
}

async function assemble(ctx) {
  const { exe, scratch, psd, budget, input, item } = ctx;
  const cache = path.join(scratch, "cache");
  const source = input(item.cache);
  budget(size(source));
  fs.cpSync(source, cache, { recursive: true });
  ctx.orig = path.join(cache, "stage0", "orig_2k.png");
  await command("pionc", ["build", "--release", "-o", exe], ctx);
  const run = await command(exe, ["decompose", ctx.orig, "-o", psd, "--backend", "nb3",
    "--stage", "assemble", "--no-hair-finish", "--work-dir", cache], ctx, true);
  if (!run.ok) return false;
  ctx.qa = read(path.join(cache, "nb3_pack.json")).qa;
  return true;
}

// Serve the checkout with a temporary manifest. No private file is staged under the site root.
async function withStage(ctx, callback) {
  const { config, scratch, input } = ctx;
  const stage = path.join(root, "stage");
  const entries = read(path.join(stage, "manifest.json")).filter(entry => config.public?.includes(entry.id));
  const models = new Map([["candidate.k2d", path.join(scratch, "candidate.k2d")]]);
  for (const entry of entries) {
    const name = path.basename(entry.k2d);
    models.set(name, path.join(config.publicDir ? input(config.publicDir) : stage, name));
  }
  entries.push({ id: "candidate", label: "Candidate", k2d: "./candidate.k2d" });
  const mime = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css",
    ".wasm": "application/wasm", ".json": "application/json", ".webp": "image/webp", ".png": "image/png" };
  const server = http.createServer((req, res) => {
    const name = req.url.split("?")[0].slice(1) || "index.html";
    if (name === "manifest.json") return res.end(JSON.stringify(entries));
    const file = models.get(name) ?? path.resolve(stage, name);
    if ((!models.has(name) && !inside(stage, file)) || !fs.statSync(file, { throwIfNoEntry: false })?.isFile()) {
      res.writeHead(404).end();
      return;
    }
    res.setHeader("Content-Type", mime[path.extname(file)] ?? "application/octet-stream");
    fs.createReadStream(file).on("error", () => res.destroy()).pipe(res);
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  try {
    return await callback("http://127.0.0.1:" + server.address().port);
  } finally {
    server.close();
  }
}

async function verify(ctx) {
  const { exe, psd, scratch, item, input } = ctx;
  const orig = ctx.orig ?? input(item.orig ?? item.source ?? "");
  if (!fs.statSync(orig, { throwIfNoEntry: false })?.isFile())
    throw Error("Ring 1 requires an original image. Set orig or source for a frozen PSD.");
  const out = path.join(scratch, "verify.json");
  const { ok } = await command(exe, ["verify", psd, "--orig", orig, "--vlm", "off", "--out-json", out,
    "--audit-dir", path.join(scratch, "audit")], ctx, true);
  return { ok, report: fs.existsSync(out) ? read(out)[path.parse(psd).name] : null };
}

async function evaluate(ctx) {
  const { config, flags, scratch, exe, psd, ring, work } = ctx;
  if (!fs.existsSync(exe)) await command("pionc", ["build", "--release", "-o", exe], ctx);
  const verification = ring === 1 ? await verify(ctx) : undefined;
  if (ring === 1 && !verificationStatus(verification).passed) return { checks: {}, live: false, verification };
  const args = ["build", psd, "-o", path.join(scratch, "candidate.k2d")];
  if (ctx.orig) args.push("--orig", ctx.orig);
  const mouth = path.join(scratch, "model_open_mouth.png");
  if (fs.existsSync(mouth)) args.push("--open-mouth", mouth);
  await command(exe, args, ctx);
  if (ring === 2) return withStage(ctx, url => compare(ctx, url));
  const out = path.join(scratch, "live.json");
  const demos = flags["with-public"] ? config.public : [];
  if (flags["with-public"] && !demos?.length) throw Error("No public models configured");
  await withStage(ctx, url => command(process.execPath, ["scripts/capture_qa.mjs", "k2d-live",
    "--url", url, "--out-json", out, "--chars", "candidate", ...demos], ctx, true));
  const { candidate, ...reports } = read(out);
  const checks = await regress(ctx);
  if (demos.length) checks.public = demos.every(id => reports[id]?.ok === true);
  const metrics = {
    assemblyErrors: ctx.qa && !ctx.qa.pass_qa ? 1 : 0,
    copiedTrim: candidate.trimMatches.flatMap(m => m.marks).reduce((n, m) => n + m.matched, 0),
    checkArmOwnership: candidate.errors.filter(s => /^(Arm |Invalid arm )/.test(s)).length,
    liveErrors: candidate.errors.length,
  };
  if (ctx.qa) {
    checks.assembly = ctx.qa.pass_qa;
    fs.renameSync(path.join(scratch, "cache/audit/audit_overview_heatmap.png"), path.join(work, "compare.png"));
  }
  checks.runtime = candidate.law10_runtime_errors === 0;
  return { metrics, checks, live: candidate.ok, errors: candidate.errors, verification };
}

// Runs in the page. Read the WebGPU canvas before the browser presents it.
export function drawFrame(i, { fps }) {
  if (!i) window.__reset1999();
  for (let j = 0; j < 60 / fps; j++) {
    const time = (i * (60 / fps) + j) / 60;
    performance.now = () => 1000 * time;
    // Even an empty override disables the stage's idle gaze and body motion.
    window.__step1999(1 / 60, null, true);
  }
  const view = document.getElementById("stage");
  const out = document.createElement("canvas");
  out.width = 480;
  out.height = 720;
  const ctx = out.getContext("2d");
  ctx.fillStyle = "#30333a";
  ctx.fillRect(0, 0, out.width, out.height);
  ctx.drawImage(view, 0, 0, out.width, out.height);
  const { maxPhi2Deg, bounceY } = window.__k2d.getTelemetry();
  return { png: out.toDataURL().split(",")[1], maxPhi2Deg, bounceY };
}

async function record(ctx, url, prefix, id, drive) {
  const { ws, close } = await launchChromium(480, 720);
  let seq = 0;
  async function send(method, params) {
    ws.send(JSON.stringify({ id: ++seq, method, params }));
    const signal = AbortSignal.timeout(30000);
    for (;;) {
      const [event] = await once(ws, "message", { signal });
      const msg = JSON.parse(event.data);
      if (msg.id !== seq) continue;
      if (msg.error || msg.result.exceptionDetails) throw Error(JSON.stringify(msg.error ?? msg.result.exceptionDetails));
      return msg.result;
    }
  }
  const js = async expression => (await send("Runtime.evaluate", { expression, returnByValue: true })).result.value;
  try {
    // Chromium only installs the new-document script for an enabled Page domain.
    await send("Page.enable");
    await send("Emulation.setDeviceMetricsOverride", { width: 480, height: 720, deviceScaleFactor: 1, mobile: false });
    await send("Page.addScriptToEvaluateOnNewDocument", {
      // Block automatic physics ticks during loading, before the first manual reset.
      source: `let seed=1;
        Math.random=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296);
        const raf = window.requestAnimationFrame.bind(window);
        window.requestAnimationFrame = fn => fn.name === "rafLoop" ? 0 : raf(fn);`,
    });
    await send("Page.navigate", { url: url + "/?embed=1&mode=all&char=" + encodeURIComponent(id) });
    const deadline = Date.now() + 25000;
    while (!await js("window.__loadedCharId === " + JSON.stringify(id))) {
      if (Date.now() > deadline) throw Error("Timed out loading " + id);
      await new Promise(r => setTimeout(r, 100));
    }
    const angles = [], bounce = [];
    let used = ctx.budget();
    for (let i = 0; i < 10 * drive.fps; i++) {
      const frame = await js("(" + drawFrame + ")(" + i + "," + JSON.stringify(drive) + ")");
      const bytes = Buffer.from(frame.png, "base64");
      used = ctx.budget(bytes.length, used);
      fs.writeFileSync(path.join(ctx.scratch, prefix + i + ".png"), bytes);
      angles.push(frame.maxPhi2Deg);
      bounce.push(frame.bounceY);
    }
    const rms = Math.sqrt(angles.reduce((sum, a) => sum + a * a, 0) / angles.length);
    return { peakTipDeg: Math.max(...angles), rmsTipDeg: +rms.toFixed(3),
      bounceRange: +(Math.max(...bounce) - Math.min(...bounce)).toFixed(2), trace: sha(JSON.stringify([angles, bounce])) };
  } finally {
    ws.close();
    await close();
  }
}

function preview(file, env) {
  const ppm = execFileSync("ffmpeg", ["-v", "error", "-i", file, "-frames:v", "1", "-vf", fitColumn,
    "-c:v", "ppm", "-f", "image2pipe", "-"], { env, windowsHide: true, maxBuffer: 2 << 20 });
  const header = /^P6\n(\d+) (\d+)\n255\n/.exec(ppm.toString("ascii", 0, 32));
  if (!header) throw Error("Invalid FFmpeg preview");
  return { width: +header[1], height: +header[2], rgb: ppm.subarray(header[0].length) };
}

// Estimate the silhouette on a flat backdrop. Keep the original fit for ambiguous footage.
function silhouette({ width, height, rgb }) {
  const foreground = i => Math.max(Math.abs(rgb[i] - rgb[0]), Math.abs(rgb[i + 1] - rgb[1]),
    Math.abs(rgb[i + 2] - rgb[2])) > 18;
  let top = height, bottom = -1, margin = width;
  for (let y = 0; y < height; y++) {
    let count = 0, rowMargin = width;
    for (let x = 0; x < width; x++) {
      if (!foreground(3 * (y * width + x))) continue;
      if (!x || !y || x === width - 1 || y === height - 1) return null;
      count++;
      rowMargin = Math.min(rowMargin, x, width - 1 - x);
    }
    if (count < 3) continue;
    top = Math.min(top, y);
    bottom = y;
    margin = Math.min(margin, rowMargin);
  }
  if (bottom - top < height / 3) return null;
  return { height: bottom - top + 1, centeredWidth: width - 2 * margin,
    centeredHeight: height - 2 * Math.min(top, height - 1 - bottom) };
}

// One fixed, aspect-preserving crop for the whole clip. Leave room for idle motion on every side.
export function referenceScale(candidate, reference) {
  const target = silhouette(candidate), source = silhouette(reference);
  if (!target || !source) return fitColumn;
  const margin = 12;
  const zoom = Math.min(target.height / source.height, (480 - 2 * margin) / source.centeredWidth,
    (720 - 2 * margin) / source.centeredHeight, 2);
  if (zoom <= 1) return fitColumn;
  const height = 2 * Math.floor(reference.height * zoom / 2);
  return "scale=-2:" + height + ",crop='min(iw,480)':'min(ih,720)'";
}

async function compare(ctx, url) {
  const { config, gap, scratch, input, item, work } = ctx;
  const fps = gap.drive?.fps ?? config.drive?.fps;
  if (![30, 60].includes(fps)) throw Error("Set drive.fps (30 or 60)");
  const drive = { mode: "idle", fps };
  const motion = {
    flagship: await record(ctx, url, "a", config.flagship, drive),
    candidate: await record(ctx, url, "b", "candidate", drive),
  };
  const video = path.join(scratch, "ring2_compare.mp4");
  const frames = prefix => ["-framerate", String(fps), "-i", path.join(scratch, prefix + "%d.png")];
  const reference = input(item.reference);
  const scale = referenceScale(preview(path.join(scratch, "b0.png"), ctx.env), preview(reference, ctx.env));
  const filter = "[2:v]fps=" + fps + "," + scale + "," +
    "pad=480:720:(ow-iw)/2:(oh-ih)/2,setsar=1[ref];[0:v][1:v][ref]hstack=inputs=3:shortest=1";
  await command("ffmpeg", ["-v", "error", ...frames("a"), ...frames("b"), "-stream_loop", "-1",
    "-i", reference, "-filter_complex", filter, "-t", "10", "-an", "-c:v", "libx264",
    "-crf", "12", "-g", "1", "-pix_fmt", "yuv420p", video], ctx);
  fs.renameSync(video, path.join(work, "ring2_compare.mp4"));
  return { drive, motion };
}
