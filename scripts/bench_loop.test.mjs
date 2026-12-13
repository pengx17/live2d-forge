import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { execFileSync, spawnSync } from "node:child_process";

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
  for (const name of ["pose_qa", "contact_response", "mesh_strain", "capture_qa"]) write("repo/scripts/" + name + ".mjs");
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
const score = (copiedTrim, ok = true) => ({ metrics: { copiedTrim }, checks: { tests: ok }, live: true });

test("gate edits invalidate scores and PSD approvals only on explicit update", t => {
  const { cli, write } = fixture(t);
  cli(0, "READY_FOR_PR", first, score(0));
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
