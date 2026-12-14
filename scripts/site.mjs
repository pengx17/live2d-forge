#!/usr/bin/env node
import { execFileSync, spawn, spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import { parseK2DBundle } from "../stage/k2d/engine.js";
import http from "node:http";
import os from "node:os";
import path from "node:path";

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

function usage() {
  console.log(`Live2D Forge Showcase Site Ops (not part of the generic live2d-forge CLI)

Usage:
  node scripts/site.mjs sync [--check] [--root <dir>]
  node scripts/site.mjs serve [port] [--dir pages_dist|stage]
  node scripts/site.mjs deploy [--project <name>] [--branch <name>] [--dry-run] [--root <dir>]
  node scripts/site.mjs status [--chars <id...>] [--root <dir>]
  node scripts/site.mjs qa [--chars <id...>] [--root <dir>]
  node scripts/site.mjs release-gate --char <id> [--work-dir <nb3-cache>] [--orig <png>] [--out-dir <dir>] [--vlm codex|gemini|auto|off] [--root <dir>]`);
}

function sha256File(p) {
  return crypto.createHash("sha256").update(fs.readFileSync(p)).digest("hex");
}

function walkFiles(base, rel = "", out = []) {
  const dir = rel ? path.join(base, rel) : base;
  for (const name of fs.readdirSync(dir)) {
    if (name.startsWith("_") || name === "__pycache__" || name === ".DS_Store") continue;
    const nextRel = rel ? `${rel}/${name}` : name;
    const full = path.join(base, nextRel);
    if (fs.statSync(full).isDirectory()) walkFiles(base, nextRel, out);
    else out.push(nextRel);
  }
  return out;
}

function stripRel(s) {
  if (s.startsWith("./")) return s.slice(2);
  if (s.startsWith("/")) return s.slice(1);
  return s;
}

const EXTERNAL_STAGE_DIRS = ["mediapipe", "vts"];

function cmdSync(root, checkOnly) {
  const stageDir = path.join(root, "stage");
  const distDir = path.join(root, "pages_dist", "stage");
  const manPath = path.join(stageDir, "manifest.json");
  const drifts = [];

  if (fs.existsSync(manPath)) {
    const entries = JSON.parse(fs.readFileSync(manPath, "utf8"));
    if (!Array.isArray(entries)) {
      console.error("[site-sync] FAIL: stage/manifest.json is not an array");
      return 1;
    }
    let changed = 0;
    for (const e of entries) {
      const cid = e.id || "";
      if (!e.k2d) continue;
      const rel = stripRel(e.k2d || `./${cid}.k2d`);
      const asset = path.join(stageDir, rel);
      if (!fs.existsSync(asset)) {
        drifts.push(`missing asset referenced by manifest.json (${cid}:k2d): ${rel}`);
        continue;
      }
      const actual = sha256File(asset).slice(0, 10);
      if (e.k2dHash !== actual) {
        if (!checkOnly) {
          e.k2dHash = actual;
          changed++;
          console.log(`[site-sync] Updated manifest.json k2dHash for ${cid}: ${actual}`);
        } else {
          drifts.push(`manifest.json:${cid}:k2dHash (${e.k2dHash || "none"} != ${actual})`);
        }
      }
    }
    if (!checkOnly && changed > 0) {
      fs.writeFileSync(manPath, `${JSON.stringify(entries, null, 2)}\n`);
    }
  }

  const srcFiles = walkFiles(stageDir).sort();
  const srcSet = new Set(srcFiles);
  const externalPresent = EXTERNAL_STAGE_DIRS.filter((d) => fs.existsSync(path.join(distDir, d)));
  if (!checkOnly) {
    fs.mkdirSync(distDir, { recursive: true });
    let copied = 0, removed = 0;
    for (const rel of srcFiles) {
      const src = path.join(stageDir, rel);
      const dst = path.join(distDir, rel);
      const same = fs.existsSync(dst) && sha256File(src) === sha256File(dst);
      if (!same) {
        fs.mkdirSync(path.dirname(dst), { recursive: true });
        fs.copyFileSync(src, dst);
        copied++;
      }
    }
    for (const rel of walkFiles(distDir)) {
      if (EXTERNAL_STAGE_DIRS.some((d) => rel.startsWith(`${d}/`))) continue;
      if (!srcSet.has(rel)) {
        fs.unlinkSync(path.join(distDir, rel));
        removed++;
      }
    }
    console.log(`[site-sync] Synced ${copied} file(s), pruned ${removed} stale file(s) stage/ -> pages_dist/stage/`);
    for (const d of EXTERNAL_STAGE_DIRS) {
      if (!externalPresent.includes(d)) {
        console.log(`[site-sync] NOTE: pages_dist/stage/${d}/ is absent; run ./live2d-forge fetch-stage-extras to self-host it.`);
      }
    }
  }

  if (!fs.existsSync(distDir)) {
    drifts.push("pages_dist/stage/ does not exist");
  } else {
    const dstSet = new Set(walkFiles(distDir));
    for (const rel of srcFiles) {
      const src = path.join(stageDir, rel);
      const dst = path.join(distDir, rel);
      if (!dstSet.has(rel)) drifts.push(`missing in pages_dist/stage/: ${rel}`);
      else if (sha256File(src) !== sha256File(dst)) drifts.push(`content drift: ${rel}`);
    }
  }

  if (drifts.length > 0) {
    console.error(`[site-sync] FAIL (${drifts.length} drift(s)):`);
    for (const d of drifts.slice(0, 20)) console.error(`  - ${d}`);
    return 1;
  }
  console.log("[site-sync] PASS: stage/, manifest.json hashes, and pages_dist/stage/ are byte-identical.");
  return 0;
}

function startStaticServer(dir, port) {
  return new Promise((resolve, reject) => {
    const srv = http.createServer((req, res) => {
      const u = new URL(req.url, "http://127.0.0.1");
      let p = path.join(dir, decodeURIComponent(u.pathname));
      if (fs.existsSync(p) && fs.statSync(p).isDirectory()) p = path.join(p, "index.html");
      if (!fs.existsSync(p)) { res.writeHead(404); res.end("Not found"); return; }
      const ext = path.extname(p).toLowerCase();
      res.writeHead(200, { "Content-Type": MIME[ext] || "application/octet-stream", "Cache-Control": "no-store" });
      fs.createReadStream(p).pipe(res);
    });
    srv.on("error", reject);
    srv.listen(port, "127.0.0.1", () => resolve(srv));
  });
}

function cmdStatus(root, filter) {
  const regPath = path.join(root, "characters.json");
  const doc = JSON.parse(fs.readFileSync(regPath, "utf8"));
  const list = (doc.characters || []).filter((c) => filter.length === 0 || filter.includes(c.id));
  const mark = (ok) => (ok ? "OK" : "--");
  for (const c of list) {
    const pipe = c.pipeline || "seethrough";
    const origOk = c.orig && fs.existsSync(path.join(root, c.orig));
    const stOk = pipe === "nb3" ? true : (c.seethrough_dir && fs.existsSync(path.join(root, c.seethrough_dir, "face.png")));
    const hdOk = pipe === "nb3" ? true : (c.seethrough_head_dir && fs.existsSync(path.join(root, c.seethrough_head_dir, "head_crop_meta.json")));
    const psdOk = fs.existsSync(path.join(root, "psd", `${c.id}.psd`));
    const k2dOk = fs.existsSync(path.join(root, "stage", `${c.id}.k2d`));
    console.log(`${c.id.padEnd(24)} pipe=${pipe.padEnd(10)} orig=${mark(origOk)} seethrough=${mark(stOk)} head2x=${mark(hdOk)} psd=${mark(psdOk)} k2d=${mark(k2dOk)}`);
  }
  return 0;
}

function runChildAsync(cmd, argv) {
  return new Promise((resolve, reject) => {
    const child = spawn(cmd, argv, { stdio: "inherit", windowsHide: true });
    child.on("error", reject);
    child.on("close", (code) => resolve(code ?? 1));
  });
}

function validateTargets(root, targets) {
  const manifest = path.join(root, "stage", "manifest.json");
  const entries = fs.existsSync(manifest) ? JSON.parse(fs.readFileSync(manifest, "utf8")) : [];
  const missing = targets.filter(id => !entries.some(e =>
    e.id === id && e.k2d && fs.statSync(path.join(root, "stage", stripRel(e.k2d)), { throwIfNoEntry: false })?.isFile()
  ));
  if (missing.length) console.error(`Missing stage manifest entry or K2D file: ${missing.join(", ")}`);
  return !missing.length;
}

async function cmdQa(root, chars) {
  const k2dLiveChars = chars.length ? chars : JSON.parse(fs.readFileSync(path.join(root, "stage", "manifest.json"), "utf8"))
    .filter(e => !e.hidden && e.k2d).map(e => e.id);
  if (!validateTargets(root, k2dLiveChars)) return 1;
  if (cmdSync(root, false) !== 0) return 1;
  const distRoot = path.join(root, "pages_dist");
  const srv = await startStaticServer(distRoot, 0);
  const port = srv.address().port;
  try {
    if (k2dLiveChars.length) {
      const rc2 = await runChildAsync(
        process.execPath,
        [path.join(root, "scripts", "capture_qa.mjs"), "k2d-live", "--url", `http://127.0.0.1:${port}/stage`, "--chars", ...k2dLiveChars],
      );
      if (rc2 !== 0) return rc2;
    }
    return await runChildAsync(
      process.execPath,
      [path.join(root, "scripts", "capture_qa.mjs"), "en-audit", "--url", `http://127.0.0.1:${port}`],
    );
  } finally {
    srv.close();
  }
}

async function smokeCheckLive(root, baseUrl) {
  const manPath = path.join(root, "stage", "manifest.json");
  const entries = JSON.parse(fs.readFileSync(manPath, "utf8"));
  const urls = ["/stage/manifest.json"];
  for (const e of entries) {
    if (e.k2d) urls.push(`/stage/${stripRel(e.k2d)}`);
    if (e.p2lrt) urls.push(`/stage/${stripRel(e.p2lrt)}`);
  }
  const mapDir = path.join(root, "stage", "relight_maps");
  if (fs.existsSync(mapDir)) {
    for (const f of fs.readdirSync(mapDir).sort()) {
      if (f.endsWith(".webp")) urls.push(`/stage/relight_maps/${f}`);
    }
  }
  const failures = [];
  for (const rel of urls) {
    const fullUrl = `${baseUrl}${rel}`;
    try {
      const resp = await fetch(fullUrl, { method: "HEAD" });
      const ct = (resp.headers.get("content-type") || "").toLowerCase();
      if (resp.status !== 200 || ct.includes("text/html")) {
        failures.push(`${rel} -> HTTP ${resp.status} (${ct || "no-ct"})`);
      }
    } catch (err) {
      failures.push(`${rel} -> ${err.message}`);
    }
  }
  if (failures.length) {
    console.error(`[deploy-smoke] FAIL (${failures.length}/${urls.length} failed on ${baseUrl}):`);
    for (const f of failures) console.error(`  - ${f}`);
    return 1;
  }
  console.log(`[deploy-smoke] PASS (${urls.length}/${urls.length} live assets HTTP 200 non-HTML on ${baseUrl})`);
  return 0;
}

async function cmdReleaseGate(root, chars, opts) {
  const targets = chars.length ? chars : ["r1999_malachite_nb3"];
  const outDir = opts.outDir || path.join(os.tmpdir(), `release_gate_${targets[0]}`);
  const vlmProv = opts.vlm || "codex";
  const cliBin = path.resolve(root, process.platform === "win32" ? "live2d-forge.exe" : "live2d-forge");
  if (!validateTargets(root, targets)) return 1;
  const inputs = [cliBin, ...targets.map(id => path.join(root, "psd", `${id}.psd`))];
  if (opts.orig) inputs.push(opts.orig);
  const missing = inputs.filter(p => !fs.statSync(p, { throwIfNoEntry: false })?.isFile());
  if (missing.length) {
    console.error(`[release-gate] Missing required files: ${missing.join(", ")}`);
    return 1;
  }
  fs.mkdirSync(outDir, { recursive: true });
  const failedStages = [];

  const entries = JSON.parse(fs.readFileSync(path.join(root, "stage/manifest.json")));
  const proofs = new Map();
  for (const cid of targets) {
    const entry = entries.find(e => e.id === cid);
    const rel = stripRel(entry.k2d);
    const bundle = path.join(root, "stage", rel);
    const bytes = fs.readFileSync(bundle);
    const { model } = parseK2DBundle(bytes);
    if (model.pipeline !== "nb3") continue;
    const work = opts.workDir || path.join(root, "work", cid, "nb3_work");
    const orig = opts.orig || path.join(work, "stage0/orig_2k.png");
    try {
      const reference = execFileSync(cliBin, ["admit-assembly", path.join(root, "psd", cid + ".psd"), work, root, cid,
        model.admission?.receipt ?? "", model.admission?.psd ?? ""], { encoding: "utf8" }).trim();
      if (sha256File(orig) !== reference) throw Error("expected the reviewed stage0 original");
      if (vlmProv === "off") throw Error("motion review required. Use verify --vlm off for diagnostics");
    } catch (err) {
      console.error(`[release-gate] BLOCKED ${cid}: ${err.message}`);
      return 1;
    }
    const guide = entry.expressionGuide && path.join(root, "stage", stripRel(entry.expressionGuide.split("?")[0]));
    proofs.set(cid, { bundle, rel, orig, guide, sha: crypto.createHash("sha256").update(bytes).digest("hex") });
  }
  if (cmdSync(root, false) !== 0) return 1;

  for (const cid of targets) {
    const psdPath = path.join(root, "psd", `${cid}.psd`);
    const vArgs = ["verify", psdPath, "--vlm", "off"];
    const orig = proofs.get(cid)?.orig || opts.orig;
    if (orig) vArgs.push("--orig", orig);
    const rcV = await runChildAsync(cliBin, vArgs);
    if (rcV !== 0) failedStages.push(`verify-static:${cid}`);
  }

  const distRoot = path.join(root, "pages_dist");
  const srv = await startStaticServer(distRoot, 0);
  const port = srv.address().port;
  try {
    const k2dChars = targets;
    if (k2dChars.length) {
      const rc2 = await runChildAsync(
        process.execPath,
        [path.join(root, "scripts", "capture_qa.mjs"), "k2d-live", "--url", `http://127.0.0.1:${port}/stage`, "--chars", ...k2dChars, "--out-json", path.join(outDir, "k2d_live.json")],
      );
      if (rc2 !== 0) failedStages.push("k2d-live(Laws8-15)");

      for (const cid of k2dChars) {
        const sArgs = [path.join(root, "scripts", "capture_qa.mjs"), "release-sheet", "--url", `http://127.0.0.1:${port}/stage`, "--out-dir", outDir, "--chars", cid];
        const autoOrig = proofs.get(cid)?.orig || opts.orig || [
              path.join(root, "work", cid, "nb3_work", "stage0", "orig_2k.png"),
              path.join(root, "work", cid, "orig.png"),
            ].find((p) => fs.existsSync(p));
        if (autoOrig) sArgs.push("--orig", autoOrig);
        const rc3 = await runChildAsync(process.execPath, sArgs);
        if (rc3 !== 0) failedStages.push(`release-sheet:${cid}`);
      }
    }

    const rc4 = await runChildAsync(
      process.execPath,
      [path.join(root, "scripts", "capture_qa.mjs"), "en-audit", "--url", `http://127.0.0.1:${port}`],
    );
    if (rc4 !== 0) failedStages.push("en-audit");
  } finally {
    srv.close();
  }

  // Fresh directories prevent a previous successful crop set from being reused.
  for (const [cid, { bundle, sha, rel, guide }] of proofs) {
    if (failedStages.length) break;
    const dir = fs.mkdtempSync(path.join(outDir, "motion-"));
    const report = path.join(dir, sha, "report.json");
    const verdict = path.join(dir, "review.json");
    try {
      if (sha256File(path.join(distRoot, "stage", rel)) !== sha) throw Error("stage drift");
      const probe = [path.join(root, "scripts/motion_audit.mjs"), "--out", dir, bundle];
      if (guide) probe.push("--guide", guide);
      if (await runChildAsync(process.execPath, probe)) throw Error("motion probe failed");
      const review = ["verify", "--motion-report", report, "--vlm", vlmProv, "--out-json", verdict];
      if (await runChildAsync(cliBin, review)) throw Error("motion review failed");
      execFileSync(cliBin, ["admit-motion", sha, report, verdict]);
    } catch (err) {
      failedStages.push(`motion:${cid} (${err.message})`);
    }
  }
  if (!failedStages.length && vlmProv !== "off") {
    for (const cid of targets) {
      const s1 = path.join(outDir, `${cid}_orig_vs_rest.png`);
      const s2 = path.join(outDir, `${cid}_dynamic_stress.png`);
      const s3 = path.join(outDir, `${cid}_mouth_blink.png`);
      const s4 = path.join(outDir, `${cid}_micro_face.png`);
      const s5 = path.join(outDir, `${cid}_hair_stress.png`);
      if (![s1, s2, s3, s4, s5].every(s => fs.existsSync(s))) {
        failedStages.push(`vlm-rig-missing-sheets:${cid}`);
        continue;
      }
      const outJ = path.join(outDir, `${cid}_vlm_rig.json`);
      const vlmArgs = [
        "verify", "--vlm-rig", s1, "--dynamic", s2, "--mouth", s3,
        "--char-id", cid, "--vlm", vlmProv, "--out-json", outJ,
      ];
      vlmArgs.push("--micro-face", s4, "--hair-stress", s5);
      const rcVlm = await runChildAsync(cliBin, vlmArgs);
      if (rcVlm !== 0) failedStages.push(`vlm-rig(${vlmProv}):${cid}`);
    }
  }

  for (const [cid, { bundle, sha }] of proofs) {
    if (sha256File(bundle) !== sha) failedStages.push("bundle-changed:" + cid);
  }
  if (failedStages.length) {
    console.error(`[release-gate] BLOCKED — failed stage(s): ${failedStages.join(", ")}`);
    console.error(`[release-gate] Audit sheets & logs saved in: ${outDir}`);
    return 1;
  }
  console.log(`[release-gate] ALL GREEN (${targets.join(", ")}) — sheets in ${outDir}`);
  return 0;
}

async function cmdDeploy(root, project, branch, dryRun) {
  if (cmdSync(root, false) !== 0) return 1;
  const pagesDir = path.join(root, "pages_dist");
  if (!fs.existsSync(path.join(pagesDir, "index.html")) || !fs.existsSync(path.join(pagesDir, "stage", "manifest.json"))) {
    console.error("[site-deploy] BLOCKED: pages_dist/ missing index.html or synced stage/manifest.json");
    return 1;
  }
  if (dryRun) {
    console.log(`[site-deploy] dry-run OK: ${pagesDir} validated for ${project} (${branch})`);
    return 0;
  }
  const args = ["-y", "wrangler", "pages", "deploy", pagesDir, "--project-name", project, "--branch", branch, "--commit-dirty=true"];
  const npx = path.join(path.dirname(process.execPath), "node_modules", "npm", "bin", "npx-cli.js");
  const useNode = process.platform === "win32" && fs.existsSync(npx);
  const r = spawnSync(useNode ? process.execPath : "npx", useNode ? [npx, ...args] : args, { stdio: "inherit", windowsHide: true });
  if (r.error) throw r.error;
  if ((r.status ?? 1) !== 0) return r.status ?? 1;
  const liveBase = branch === "main" ? `https://${project}.pages.dev` : `https://${branch}.${project}.pages.dev`;
  return await smokeCheckLive(root, liveBase);
}

async function main() {
  const args = process.argv.slice(2);
  const cmd = args[0];
  if (!cmd || cmd === "-h" || cmd === "--help") { usage(); process.exit(0); }

  let root = ".";
  let checkOnly = false;
  let dir = "pages_dist";
  let port = Number(process.env.PORT || 8798);
  let project = "live2d-forge";
  let branch = "main";
  let dryRun = false;
  let orig = "";
  let outDir = "";
  let workDir = "";
  let vlm = "codex";
  const chars = [];

  for (let i = 1; i < args.length; i++) {
    const a = args[i];
    if (a === "--root" && args[i + 1]) root = args[++i];
    else if (a === "--check") checkOnly = true;
    else if (a === "--dir" && args[i + 1]) dir = args[++i];
    else if (a === "--project" && args[i + 1]) project = args[++i];
    else if (a === "--branch" && args[i + 1]) branch = args[++i];
    else if (a === "--dry-run") dryRun = true;
    else if (a === "--orig" && args[i + 1]) orig = args[++i];
    else if (a === "--work-dir" && args[i + 1]) workDir = args[++i];
    else if (a === "--out-dir" && args[i + 1]) outDir = args[++i];
    else if (a === "--vlm" && args[i + 1]) vlm = args[++i];
    else if (a === "--char" && args[i + 1]) chars.push(args[++i]);
    else if (a === "--chars") {
      while (args[i + 1] && !args[i + 1].startsWith("-")) chars.push(args[++i]);
    } else if (cmd === "serve" && /^\d+$/.test(a)) {
      port = Number(a);
    } else if (!a.startsWith("-")) {
      chars.push(a);
    }
  }

  if (cmd === "sync") process.exit(cmdSync(root, checkOnly));
  if (cmd === "status") process.exit(cmdStatus(root, chars));
  if (cmd === "deploy") process.exit(await cmdDeploy(root, project, branch, dryRun));
  if (cmd === "qa") process.exit(await cmdQa(root, chars));
  if (cmd === "release-gate") process.exit(await cmdReleaseGate(root, chars, { orig, outDir, workDir, vlm }));
  if (cmd === "serve") {
    const targetDir = path.resolve(root, dir);
    const srv = await startStaticServer(targetDir, port);
    console.log(`[site-serve] http://127.0.0.1:${srv.address().port}/ -> ${targetDir}`);
    return;
  }
  console.error(`unknown subcommand: ${cmd}`);
  usage();
  process.exit(1);
}

main().catch((err) => { console.error(err); process.exit(1); });
