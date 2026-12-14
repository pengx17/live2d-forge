import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execFileSync, spawnSync } from "node:child_process";
import { runInNewContext } from "node:vm";
import { drawFrame, referenceScale } from "./bench_loop.mjs";

test("Ring 2 runs ten seconds of native idle at 60 Hz even with legacy drive settings", () => {
  for (const fps of [30, 60]) {
    let ticks = 0, resets = 0;
    const performance = {};
    const window = {
      __reset1999() { resets++; },
      __step1999(dt, override, draw) {
        assert.equal(resets, 1);
        assert.equal(dt, 1 / 60);
        assert.equal(override, null);
        assert.equal(draw, true);
        assert.equal(performance.now(), 1000 * (ticks++ / 60));
      },
      __k2d: { getTelemetry: () => ({ maxPhi2Deg: 3, bounceY: 1 }) },
    };
    const canvas = {
      getContext: () => ({ fillRect() {}, drawImage() {} }),
      toDataURL: () => "data:image/png;base64,AAA=",
    };
    const document = { createElement: () => canvas, getElementById: () => canvas };
    const render = runInNewContext("(" + drawFrame + ")", { performance, window, document });
    for (let i = 0; i < 10 * fps; i++) {
      const frame = render(i, { fps, hz: 0.5, drag: 3, gaze: 0.85 });
      assert.equal(frame.png, "AAA=");
      assert.equal(ticks, (i + 1) * (60 / fps));
    }
    assert.equal(ticks, 600);
  }
});

test("reference zoom matches visible height and protects wide or off-centre silhouettes", () => {
  function preview(x, y, w, h) {
    const width = 480, height = 720, rgb = Buffer.alloc(width * height * 3, 50);
    for (let row = y; row < y + h; row++) rgb.fill(200, (row * width + x) * 3, (row * width + x + w) * 3);
    return { width, height, rgb };
  }
  const candidate = preview(120, 30, 240, 660);
  const scale = ref => referenceScale(candidate, ref);
  assert.match(scale(preview(160, 140, 160, 440)), /^scale=-2:1080,crop=/);
  assert.match(scale(preview(50, 140, 380, 440)), /^scale=-2:864,crop=/);
  assert.match(scale(preview(160, 70, 160, 440)), /^scale=-2:864,crop=/);
  for (const ref of [candidate, preview(0, 0, 0, 0), preview(0, 140, 160, 440)]) {
    assert.match(scale(ref), /force_original_aspect_ratio=decrease/);
  }
});

function fixture(t) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "forge-test-"));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const repo = path.join(dir, "repo"), work = path.join(dir, "work");
  const write = (file, data = "") => {
    const dest = path.join(dir, file);
    fs.mkdirSync(path.dirname(dest), { recursive: true });
    fs.writeFileSync(dest, data);
  };
  const git = (...args) => execFileSync("git", args, { cwd: repo, stdio: "pipe" });
  write("bench/bench.json", JSON.stringify({
    targets: { sample: { metric: "copiedTrim", psd: "input.psd" } },
    gaps: { sway: { target: "sample" } },
  }));
  write("bench/input.psd", "frozen");
  for (const name of ["pose_qa", "capture_qa"]) write("repo/scripts/" + name + ".mjs");
  for (const file of ["src/main.pion", "src/clip_tools.pion", "packages/cv/src/color.pion"]) write("repo/" + file);
  write("repo/packages/qa/src/gate.pion", "original");
  for (const file of ["bench_loop.mjs", "chromium.mjs"]) {
    fs.copyFileSync(path.join(import.meta.dirname, file), path.join(repo, "scripts", file));
  }
  git("init", "-q");
  function commit() {
    git("add", ".");
    git("-c", "user.name=Test", "-c", "user.email=t@example.org", "-c", "commit.gpgsign=false", "commit", "-qm", "test");
  }
  commit();
  git("update-ref", "refs/remotes/origin/main", "HEAD");
  function cli(code, verdict, args, measurement) {
    const script = measurement ? ["--input-type=module", "-e",
      "import {run} from './scripts/bench_loop.mjs'; const r = await run(process.argv.slice(1), async () => " +
      "(" + JSON.stringify(measurement) + ")); console.log(JSON.stringify(r)); process.exitCode=r.code;", "--"]
      : ["scripts/bench_loop.mjs"];
    const r = spawnSync(process.execPath, [...script, ...args.split(" "), "--json", "--bench-dir", "../bench", "--work-dir", work],
      { cwd: repo, encoding: "utf8" });
    assert.equal(r.status, code, r.stderr + r.stdout);
    const result = JSON.parse(r.stdout);
    assert.equal(result.verdict, verdict);
    t.diagnostic(verdict + " exit " + code);
    return result;
  }
  return { cli, write, git, commit, work };
}

const first = "eval --ring 1 --target sample";
const second = "eval --ring 2 --target sway";
function score(copiedTrim, ok = true) {
  const report = { ok: true, orig_rest_fidelity: { ok: true, bad_bbox: [] },
    motion_imprint: { ok: true }, limb_pair_separation: { ok: true } };
  for (const name of ["garment_z_order", "amodal_margin", "back_hair_skull_solid", "hair_dedup_iou", "face_rest_fidelity"]) report[name] = { ok: true };
  return { metrics: { copiedTrim }, checks: { tests: ok }, live: true, verification: { ok: true, report } };
}

for (const name of ["limb_pair_separation", "motion_imprint", "orig_rest_fidelity"]) {
  test("Ring 1 blocks a green objective and revokes approval on " + name, t => {
    const { cli } = fixture(t);
    const pass = cli(0, "READY_FOR_PR", first, score(0));
    assert.deepEqual(pass.verify, { total: 8, failed: [] });
    const data = score(0);
    data.verification.ok = data.verification.report.ok = data.verification.report[name].ok = false;
    const fail = cli(0, "FLAT", first + " --ack-pr", data);
    assert.equal(fail.checks.verify, false);
    assert.equal(fail.passed, false);
    assert.deepEqual(fail.verify.failed, [name]);
    assert.deepEqual(fail.errors, ["verify: " + name]);
    cli(5, "RING1_REQUIRED", second);
  });
}

test("Ring 1 fails closed on missing, partial, skipped or inconsistent verification", t => {
  const { cli } = fixture(t);
  const cases = [
    data => delete data.verification,
    data => delete data.verification.report.garment_z_order,
    data => delete data.verification.report.orig_rest_fidelity.bad_bbox,
    data => data.verification.report.motion_imprint.ok = false,
    data => data.verification.ok = false,
  ];
  for (const [i, change] of cases.entries()) {
    const data = score(0);
    change(data);
    const result = cli(0, "BASELINE", first + " --state ../case" + i + ".json", data);
    assert.equal(result.green, false);
  }
});

test("Ring 1 revokes approval without requiring metrics from a rejected build", t => {
  const { cli } = fixture(t);
  cli(0, "READY_FOR_PR", first, score(0));
  const result = cli(1, "VERIFY_FAILED", first + " --ack-pr", { checks: {}, live: false, verification: { ok: false } });
  assert.equal(result.green, false);
  cli(5, "RING1_REQUIRED", second);
});

test("a legacy PR lock and PSD approval require a fresh verification", t => {
  const { cli, write, work } = fixture(t);
  cli(0, "READY_FOR_PR", first, score(0));
  const state = JSON.parse(fs.readFileSync(path.join(work, "bench-state.json")));
  delete state.scores["1/sample"].checks.verify;
  write("work/bench-state.json", JSON.stringify(state));
  cli(5, "RING1_REQUIRED", second);
  cli(0, "READY_FOR_PR", first, score(0));
});

test("gate edits invalidate scores and PSD approvals only on explicit update", t => {
  const { cli, write } = fixture(t);
  cli(0, "READY_FOR_PR", first, score(0));
  for (const file of ["src/main.pion", "src/clip_tools.pion", "packages/cv/src/color.pion"]) write("repo/" + file);
  write("repo/packages/qa/src/gate.pion", "changed");
  cli(2, "GATE_TAMPERED", first);
  cli(2, "GATE_TAMPERED", second);
  cli(5, "RING1_REQUIRED", second + " --ack-pr --allow-gate-update");
  cli(0, "BASELINE", first + " --ack-pr --allow-gate-update", score(3));
  write("repo/scripts/pose_qa.mjs", "changed");
  cli(2, "GATE_TAMPERED", first);
});

test("mixed flat and regressed rounds stop the target and bound storage", t => {
  const { cli, work } = fixture(t);
  cli(0, "BASELINE", first, score(7));
  cli(0, "FLAT", first, score(7));
  cli(0, "IMPROVED", first, score(5));
  cli(0, "REGRESSED", first, score(6));
  cli(3, "STOP_LOSS", first, score(6));
  cli(3, "STOP_LOSS", first);
  assert.equal(cli(0, "STATUS", "status").targets.sample.streak, 2);
  assert.deepEqual(fs.readdirSync(work).sort(), ["bench-state.json", "scorecard.json"]);
});

test("space cap and unapproved PSD block expensive work", t => {
  const { cli, write } = fixture(t);
  write("work/nested/big", Buffer.alloc(2048));
  cli(4, "SPACE_LIMIT_EXCEEDED", first + " --max-gib 0.000001");
  cli(5, "RING1_REQUIRED", second);
});

test("custom state persists, private inputs and other scratch files stay untouched", t => {
  const { cli, write, work } = fixture(t);
  const args = first + " --state ../state.json";
  cli(0, "READY_FOR_PR", args, score(0));
  cli(6, "READY_FOR_PR", args);
  cli(0, "STATUS", "status --state ../state.json --ack-pr");
  cli(1, "ERROR", first + " --state ../bench/input.psd");
  write("work/scratch/other", "reserved");
  cli(1, "ERROR", args, score(0));
  assert.equal(fs.readFileSync(path.join(work, "scratch/other"), "utf8"), "reserved");
});

test("green regression required, PR lock survives commits, approvals bind to exact PSD", t => {
  const { cli, write, git, commit } = fixture(t);
  cli(0, "BASELINE", first, score(0, false));
  cli(0, "READY_FOR_PR", first, score(0));
  cli(6, "READY_FOR_PR", second);
  write("repo/notes.md", "next");
  commit();
  cli(6, "READY_FOR_PR", first);
  git("update-ref", "refs/remotes/origin/main", "HEAD");
  cli(0, "NEED_HUMAN_EYE", second, { motion: {} });
  cli(0, "READY_FOR_PR", first, score(0));
  write("bench/input.psd", "different");
  cli(5, "RING1_REQUIRED", second + " --ack-pr");
});

test("a local objective can close while unrelated live errors still block physics", t => {
  const { cli } = fixture(t);
  cli(0, "READY_FOR_PR", first, { ...score(0), live: false });
  cli(5, "RING1_REQUIRED", second + " --ack-pr");
});

test("hygiene inspects staged and committed names, paths, added text and binaries", t => {
  const { cli, write, git, commit } = fixture(t);
  write("repo/notes.md", "Sample\n");
  commit();
  cli(1, "HYGIENE_FAILED", "pr-check");
  write("repo/notes.md", "clean\n");
  commit();
  for (const [file, data] of [[path.posix.join("loop", "tmp.txt"), "x"], ["sample.png", "x"], ["data.bin", Buffer.alloc(8)],
    ["notes.md", path.posix.join("/", "home", "demo", "private")], ["docs.md", "sample"], ["image.png", "x"]]) {
    write("repo/" + file, data);
    git("add", file);
    cli(1, "HYGIENE_FAILED", "pr-check");
    git("reset", "-q", "HEAD", "--", file);
  }
});
