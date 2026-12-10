#!/usr/bin/env node
import { spawn, spawnSync } from "node:child_process";
import crypto from "node:crypto";
import fs from "node:fs";
import http from "node:http";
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
  node scripts/site.mjs qa [--chars <id...>] [--root <dir>]`);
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
      for (const [fpath, fhash, defRel] of [
        ["p2lrt", "hash", `./${cid}.p2lrt`],
        ["k2d", "k2dHash", `./${cid}.k2d`],
      ]) {
        if (!e[fpath]) continue;
        const rel = stripRel(e[fpath] || defRel);
        const asset = path.join(stageDir, rel);
        if (!fs.existsSync(asset)) {
          drifts.push(`missing asset referenced by manifest.json (${cid}:${fpath}): ${rel}`);
          continue;
        }
        const actual = sha256File(asset).slice(0, 10);
        if (e[fhash] !== actual) {
          if (!checkOnly) {
            e[fhash] = actual;
            changed++;
            console.log(`[site-sync] Updated manifest.json ${fhash} for ${cid}: ${actual}`);
          } else {
            drifts.push(`manifest.json:${cid}:${fhash} (${e[fhash] || "none"} != ${actual})`);
          }
        }
      }
    }
    if (!checkOnly && changed > 0) {
      fs.writeFileSync(manPath, `${JSON.stringify(entries, null, 2)}\n`);
    }
  }

  const srcFiles = walkFiles(stageDir).sort();
  if (!checkOnly) {
    fs.mkdirSync(distDir, { recursive: true });
    let copied = 0;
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
    console.log(`[site-sync] Synced ${copied} file(s) stage/ -> pages_dist/stage/`);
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
    const child = spawn(cmd, argv, { stdio: "inherit" });
    child.on("error", reject);
    child.on("close", (code) => resolve(code ?? 1));
  });
}

async function cmdQa(root, chars) {
  if (cmdSync(root, false) !== 0) return 1;
  const distRoot = path.join(root, "pages_dist");
  const srv = await startStaticServer(distRoot, 0);
  const port = srv.address().port;
  const targetChars = chars.length ? chars : ["r1999_malachite", "guofeng_qinglan", "r1999_bohemian"];
  const k2dLiveChars = chars.length
    ? chars.filter((c) => fs.existsSync(path.join(root, "stage", `${c}.k2d`)))
    : ["r1999_malachite_nb3"];
  const p2lChars = targetChars.filter((c) => fs.existsSync(path.join(root, "stage", `${c}.rig_manifest.json`)));
  try {
    if (p2lChars.length) {
      const rc1 = await runChildAsync(
        process.execPath,
        [path.join(root, "scripts", "capture_qa.mjs"), "physics", "--url", `http://127.0.0.1:${port}/stage`, "--chars", ...p2lChars],
      );
      if (rc1 !== 0) return rc1;
    }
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

function cmdDeploy(root, project, branch, dryRun) {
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
  const r = spawnSync("npx", ["wrangler", "pages", "deploy", pagesDir, "--project-name", project, "--branch", branch], { stdio: "inherit" });
  return r.status ?? 1;
}

async function main() {
  const args = process.argv.slice(2);
  const cmd = args[0];
  if (!cmd || cmd === "-h" || cmd === "--help") { usage(); process.exit(0); }

  let root = ".";
  let checkOnly = false;
  let dir = "pages_dist";
  let port = Number(process.env.PORT || 8798);
  let project = "live2d-workflow";
  let branch = "main";
  let dryRun = false;
  const chars = [];

  for (let i = 1; i < args.length; i++) {
    const a = args[i];
    if (a === "--root" && args[i + 1]) root = args[++i];
    else if (a === "--check") checkOnly = true;
    else if (a === "--dir" && args[i + 1]) dir = args[++i];
    else if (a === "--project" && args[i + 1]) project = args[++i];
    else if (a === "--branch" && args[i + 1]) branch = args[++i];
    else if (a === "--dry-run") dryRun = true;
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
  if (cmd === "deploy") process.exit(cmdDeploy(root, project, branch, dryRun));
  if (cmd === "qa") process.exit(await cmdQa(root, chars));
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
