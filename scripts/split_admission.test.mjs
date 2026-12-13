import assert from 'node:assert/strict';
import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { decodePng, encodePng } from './diff_panel.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));

test('offline admission and visual review CLI', async t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'split-review-'));
  t.after(() => fs.rmSync(dir, { recursive: true, force: true }));
  const exe = path.join(dir, process.platform === 'win32' ? 'forge.exe' : 'forge');
  if (!process.env.CI && spawnSync('pionc', ['--version'], { windowsHide: true }).error?.code === 'ENOENT') {
    return t.skip('Pion compiler required for CLI integration');
  }
  execFileSync('pionc', ['build', '--release', '-o', exe], { cwd: root, windowsHide: true });
  const write = (name, data) => fs.writeFileSync(path.join(dir, name), data);
  const read = name => JSON.parse(fs.readFileSync(path.join(dir, name), 'utf8'));
  const run = (status, ...args) => {
    const result = spawnSync(exe, [...args, '--vlm', 'off'], {
      cwd: dir, encoding: 'utf8', windowsHide: true, env: { ...process.env, GEMINI_API_KEY: '' },
    });
    assert.equal(result.status, status, result.stderr + result.stdout);
  };
  const png = encodePng(24, 16, Buffer.alloc(24 * 16 * 4, 255));
  const input = 'stage0/orig_2k.png';
  const layer = 'split_layers/head_base_layer_00.png';
  const audit = ['verify', '--split-dir', '.', '--audit-dir', 'views'];
  fs.mkdirSync(path.join(dir, 'stage0'));
  fs.mkdirSync(path.join(dir, 'split_layers'));
  write(input, png);
  write('plan.json', JSON.stringify({ tasks: [{ id: 'head_base', layer_specs: [['face_skin_complete', true]] }] }));

  await t.test('native split exports have no visual approval when disabled', () => {
    write(layer, png);
    run(0, ...audit);
    const report = read('views/report.json');
    assert.equal(report.status, 'SKIPPED');
    assert.equal(report.vlm_skipped, true);
    assert.equal(report.strict_pass, false);
    assert.equal(report.views[0].instance, 'face_complete');
    const { w, h } = decodePng(fs.readFileSync(path.join(dir, 'views', report.views[0].file)));
    assert.deepEqual([w, h], [24, 16]);
    run(1, ...audit, '--tasks', 'absent');
  });

  await t.test('missing and empty required layers name the instance to resplit', () => {
    fs.unlinkSync(path.join(dir, layer));
    for (const blank of [false, true]) {
      if (blank) write(layer, encodePng(24, 16, Buffer.alloc(24 * 16 * 4)));
      run(2, ...audit);
      const report = read('views/report.json');
      assert.equal(report.status, 'UNRESOLVED');
      assert.equal(report.defects[0].instance, 'face_complete');
      assert.equal(report.defects[0].action, 'retry_instance');
    }
  });

  await t.test('motion review validates sibling crops, coordinates and coverage before skipping', () => {
    const crop = { file: 'view.png', frame: 4, x: 3.25, y: 2 };
    const motion = (code, crops) => {
      write('motion.json', JSON.stringify({ crops }));
      run(code, 'verify', '--motion-report', 'motion.json', '--out-json', 'review.json');
    };
    motion(1, []);
    motion(1, [crop]);
    write('view.png', png);
    write('rear.png', png);
    motion(1, [crop, crop]);
    motion(1, [{ ...crop, file: '../view.png' }]);
    motion(1, [{ ...crop, frame: null }]);
    motion(1, [{ ...crop, x: null }]);
    motion(2, [crop, { file: 'rear.png', x: 4, y: 2 }]);
    assert.equal(read('review.json').vlm_skipped, true);
    run(2, 'verify', '--vlm-rig', 'view.png', '--out-json', 'rig.json');
    assert.equal(read('rig.json').strict_pass, false);
    assert.equal(read('rig.json').vlm_skipped, true);
  });

  await t.test('direct assembly cannot bypass a blank face in cache', () => {
    write(input, encodePng(2048, 2048, Buffer.alloc(2048 * 2048 * 4, 255)));
    run(1, 'decompose', input, '--backend', 'nb3', '--stage', 'assemble', '--work-dir', '.', '-o', 'result.psd');
    assert.equal(read('audit/split/report.json').status, 'UNRESOLVED');
    assert.equal(fs.existsSync(path.join(dir, 'result.psd')), false);
    // A fully cached wave must run the same checks without submitting a job.
    write('stage0/clay.png', png);
    write('stage0/part_seg.png', png);
    run(1, 'decompose', input, '--backend', 'nb3', '--stage', 'split', '--work-dir', '.');
    assert.equal(read('audit/split_wave_1/report.json').status, 'UNRESOLVED');
  });
});
