import { STEPS, REF_N, LAYERS, expected, COMPUTE_WGSL, DRAW_WGSL } from './chain.js';

const SEED = 1, N = 65536, SIZE = 1024, BATCH_MS = 100, CHECK_MS = 3000;
const $ = (id) => document.getElementById(id);
let device = null, lost = null, stopFlag = false, rows = [];

function say(msg) { $('status').textContent = msg; }

async function getDevice() {
  if (!window.isSecureContext) throw new Error('This page must be opened over HTTPS (or localhost). WebGPU is off on plain http.');
  if (!navigator.gpu) throw new Error('WebGPU is not available in this browser. On iPhone use Safari on iOS 26 or newer.');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('WebGPU is present but no GPU adapter was given.');
  const d = await adapter.requestDevice();
  lost = null;
  d.lost.then((info) => { lost = 'GPU device lost: ' + info.message; say(lost); });
  const i = adapter.info || {};
  $('adapter').textContent = 'adapter: ' + [i.vendor, i.architecture, i.description].filter(Boolean).join(' ');
  return d;
}

function computeTest(d) {
  const out = d.createBuffer({ size: N * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const read = d.createBuffer({ size: N * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const uni = d.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  d.queue.writeBuffer(uni, 0, new Uint32Array([SEED, STEPS, REF_N, 0]));
  const pipe = d.createComputePipeline({ layout: 'auto', compute: { module: d.createShaderModule({ code: COMPUTE_WGSL }), entryPoint: 'main' } });
  const bind = d.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: out } }, { binding: 1, resource: { buffer: uni } }] });
  const want = expected(SEED, STEPS);
  return {
    unit: 'chain steps/s', work: N * STEPS,
    encode(enc, reps) {
      const pass = enc.beginComputePass();
      pass.setPipeline(pipe); pass.setBindGroup(0, bind);
      for (let r = 0; r < reps; r++) pass.dispatchWorkgroups(N / 64);
      pass.end();
    },
    async check() {
      const enc = d.createCommandEncoder();
      enc.copyBufferToBuffer(out, 0, read, 0, N * 4);
      d.queue.submit([enc.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const got = new Uint32Array(read.getMappedRange().slice(0));
      read.unmap();
      for (let i = 0; i < N; i++) if (got[i] !== want[i % REF_N]) return { index: i, expected: want[i % REF_N], actual: got[i] };
      return null;
    },
  };
}

function drawTest(d) {
  const fmt = 'rgba8unorm';
  const tex = d.createTexture({ size: [SIZE, SIZE], format: fmt, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
  const read = d.createBuffer({ size: SIZE * SIZE * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const mod = d.createShaderModule({ code: DRAW_WGSL });
  const add = { srcFactor: 'one', dstFactor: 'one', operation: 'add' };
  const pipe = d.createRenderPipeline({
    layout: 'auto',
    vertex: { module: mod, entryPoint: 'vs' },
    fragment: { module: mod, entryPoint: 'fs', targets: [{ format: fmt, blend: { color: add, alpha: add } }] },
  });
  const view = tex.createView();
  return {
    unit: 'pixel layers/s', work: SIZE * SIZE * LAYERS,
    encode(enc, reps) {
      for (let r = 0; r < reps; r++) {
        const pass = enc.beginRenderPass({ colorAttachments: [{ view, loadOp: 'clear', clearValue: [0, 0, 0, 0], storeOp: 'store' }] });
        pass.setPipeline(pipe);
        pass.draw(3, LAYERS);  // 240 instances of the same triangle, each one a layer
        pass.end();
      }
    },
    async check() {
      const enc = d.createCommandEncoder();
      enc.copyTextureToBuffer({ texture: tex }, { buffer: read, bytesPerRow: SIZE * 4 }, [SIZE, SIZE]);
      d.queue.submit([enc.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const got = new Uint8Array(read.getMappedRange().slice(0));
      read.unmap();
      for (let i = 0; i < got.length; i++) if (got[i] !== LAYERS) return { index: i, expected: LAYERS, actual: got[i] };
      return null;
    },
  };
}

// one submit, then wait for it: iOS Safari can fail with many command buffers in flight
async function submit(t, reps) {
  const enc = device.createCommandEncoder();
  t.encode(enc, reps);
  device.queue.submit([enc.finish()]);
  await device.queue.onSubmittedWorkDone();
}

async function start() {
  stopFlag = false; rows = [];
  $('start').disabled = true; $('stop').disabled = false; $('csv').disabled = true;
  try {
    if (!device || lost) device = await getDevice();
    const name = $('test').value;
    const t = name === 'compute' ? computeTest(device) : drawTest(device);
    // grow the submit until it takes about 15 ms
    let reps = 1;
    for (;;) {
      const t0 = performance.now();
      await submit(t, reps);
      if (performance.now() - t0 >= 15 || reps >= 4096) break;
      reps *= 2;
    }
    const first = await t.check();
    if (first) throw new Error('wrong answer before the run started: ' + JSON.stringify(first));
    const t0 = performance.now(), end = t0 + Number($('minutes').value) * 60000;
    let lastCheck = t0;
    while (performance.now() < end && !stopFlag && !lost) {
      const b0 = performance.now();
      let work = 0;
      while (performance.now() - b0 < BATCH_MS) { await submit(t, reps); work += t.work * reps; }
      const now = performance.now();
      let check = '';
      if (now - lastCheck >= CHECK_MS) {
        const bad = await t.check();
        lastCheck = performance.now();
        check = bad ? 'fail' : 'pass';
        if (bad) {
          rows.push([((now - t0) / 1000).toFixed(2), name, Math.round(work / ((now - b0) / 1000)), check]);
          throw new Error('FAIL at ' + ((now - t0) / 1000).toFixed(1) + ' s: element ' + bad.index + ' expected ' + bad.expected + ' got ' + bad.actual);
        }
      }
      rows.push([((now - t0) / 1000).toFixed(2), name, Math.round(work / ((now - b0) / 1000)), check]);
      say(name + ' ' + ((now - t0) / 1000).toFixed(0) + ' s, ' + (rows.at(-1)[2] / 1e6).toFixed(1) + ' M ' + t.unit + ', checks passed');
      draw();
    }
    if (lost) throw new Error(lost);
    const bad = await t.check();
    say(bad ? 'FAIL at the final check: ' + JSON.stringify(bad) : 'PASS: ' + name + ' ran ' + rows.length + ' batches, every check exact');
  } catch (e) {
    say(String(e.message || e));
  }
  draw();
  $('start').disabled = false; $('stop').disabled = true; $('csv').disabled = rows.length === 0;
}

function draw() {
  const c = $('chart'), g = c.getContext('2d');
  g.clearRect(0, 0, c.width, c.height);
  if (rows.length < 2) return;
  const xs = rows.map((r) => Number(r[0])), ys = rows.map((r) => r[2]);
  const xmax = Math.max(...xs), ymax = Math.max(...ys);
  g.strokeStyle = '#888'; g.strokeRect(40, 10, c.width - 50, c.height - 40);
  g.fillStyle = '#000'; g.font = '12px sans-serif';
  g.fillText((ymax / 1e6).toFixed(0) + 'M', 2, 20);
  g.fillText('0', 2, c.height - 30);
  g.fillText(xmax.toFixed(0) + ' s', c.width - 40, c.height - 15);
  g.fillText('work per second over time', 60, c.height - 15);
  g.strokeStyle = '#06c'; g.beginPath();
  rows.forEach((r, i) => {
    const x = 40 + (xs[i] / xmax) * (c.width - 50), y = c.height - 30 - (ys[i] / ymax) * (c.height - 40);
    i ? g.lineTo(x, y) : g.moveTo(x, y);
  });
  g.stroke();
}

function csv() {
  const text = 't_s,test,work_per_s,check\n' + rows.map((r) => r.join(',')).join('\n') + '\n';
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type: 'text/csv' }));
  a.download = 'webgpu_' + $('test').value + '.csv';
  a.click();
}

$('start').onclick = start;
$('stop').onclick = () => { stopFlag = true; };
$('csv').onclick = csv;
if (!window.isSecureContext) say('This page must be opened over HTTPS (or localhost).');
else if (!navigator.gpu) say('WebGPU is not available in this browser.');
