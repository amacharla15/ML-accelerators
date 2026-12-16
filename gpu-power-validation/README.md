# gpu-power-validation

Small tests that push one part of a GPU hard, check their own answers on every launch, and record power, temperature and clocks while they run.

## What it does

`gpu_tests.cu` builds one binary with six tests:

| test | part it stresses | how it checks itself |
|---|---|---|
| `fma` | FP32 units | 4 chains of `x = fmaf(x, x, -1.99)` per thread, plus a running sum of every value, compared bit for bit with the CPU |
| `sram` | shared memory | 128 rounds of read neighbour, rotate, XOR on a 2 x 16 KB seeded pattern, final pattern compared with the CPU |
| `dram` | memory bandwidth | each launch reads 256 MiB or 1 GiB, checks every value against `i * K + seed + launch`, and adds 1 |
| `chase` | memory latency | 32 threads follow a random single-cycle list (Sattolo shuffle) for 8192 hops, final index compared with the CPU |
| `tensor` | tensor cores | inline PTX `mma.sync.aligned.m16n8k16` on f16 values in -2..2, so every sum is an exact integer. Needs compute capability 8.0+, prints `SKIP` otherwise |
| `pulse` | load steps | the `fma` kernel in bursts with idle gaps, 50% duty, `--period-ms` sets the cycle |

Each launch is sized to about 5 ms and the loop runs until `--seconds`. After every launch a check kernel compares the output with the CPU answer on the GPU and copies back only an error record. The first mismatch stops the run.

`--inject` flips one bit of the output (or of the `dram` buffer) after launch 3. The run must fail and print the launch, element, expected and actual value, and which bit differs, then a command to reproduce it.

`run.py` starts `gpu_tests` and samples NVML in a thread: power, instant power, temperature, SM and memory clock, clock throttle reasons. Unsupported sensors are stored as empty and the run goes on. It writes `results/<gpu>/<test>.csv` and `summary.json`. `--baseline old_summary.json` flags any test that failed or whose work per second dropped more than `--threshold` (default 0.10). `--sensor-check` measures how often the power reading really changes, then sweeps `pulse` from 2 ms to 2 s.

`plot.py` draws power, temperature and SM clock over time for one CSV.

`web/` is a static page in plain JavaScript and WGSL (no build step) that runs through WebGPU, so it also runs in Safari on an iPhone, where Apple implements WebGPU on top of Metal. Two tests:
- compute: 65536 invocations each run a `u32` integer mixing chain, compared exactly with the same chain in JavaScript (`Math.imul`, `>>> 0`). Integers, not `f32`, because WGSL does not promise bit-exact floats.
- draw: clear a 1024 x 1024 `rgba8unorm` texture, draw 240 full-screen layers with additive blending, each adding 1/255, and repeat the pass. Every byte must be exactly 240. Blending keeps a tile-based GPU from skipping hidden layers.

It waits for `queue.onSubmittedWorkDone()` after every submit, times batches of at least 100 ms, copies the result back every 3 s to check it, draws work per second on a canvas, and offers a CSV. A browser cannot read power or temperature, so this measures slowdown under sustained load, not thermals.

## Worked example

```
./gpu_tests --test fma --seed 7 --seconds 5 --inject
```
prints one JSON line with `"result":"fail"` and a `first_bad` record holding the launch (3), the element index, expected and actual value as hex, and the bit list (exactly one bit, the flipped one). The last line is the shortest command that reproduces it, for example `repro: ./gpu_tests --test fma --seed 7 --seconds 1 --inject`.

## How to run

On a Linux machine with an NVIDIA GPU:
```
./run_pod.sh
```
It builds, runs a smoke test, the inject run for every test, every test for 60 s, the sensor check and pulse sweep, and plots. Results land in `results.tgz`. The pip `nvcc` is CUDA 13 and needs driver 580 or newer; if the machine has its own `nvcc` the script uses that instead.

Tests that need no GPU:
```
python3 -m venv .venv && .venv/bin/pip install nvidia-cuda-nvcc nvidia-cuda-runtime nvidia-ml-py pytest
.venv/bin/nvcc -O2 -std=c++17 -fmad=false -Xcompiler -Wall,-Wextra,-ffp-contract=off -arch=sm_80 -o gpu_tests gpu_tests.cu
.venv/bin/python -m pytest -q test_local.py
```
For the page: `node --test web/chain.test.mjs`, then serve `web/` over HTTPS (or localhost) and open `index.html`.

The pytest checks the CPU reference against a separate Python version (`--cpu-ref` prints it without a GPU), and checks `run.py` with a fake `gpu_tests` script and a fake NVML object.

## Results

| GPU | fma | sram | dram | chase | tensor | inject caught | power update time |
|---|---|---|---|---|---|---|---|
| RunPod GPU | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet | not measured yet |
| GTX 1650 laptop | not measured yet | not measured yet | not measured yet | not measured yet | skipped (needs 8.0+) | not measured yet | not measured yet |

Pulse sweep: not measured yet.

WebGPU page, sustained slowdown on iPhone (iOS 26 Safari): not measured yet. It was run once in headless Chromium on the SwiftShader software adapter (a CPU, not a GPU): both tests passed, and a copy with a deliberate fault (2/255 per layer, one extra chain step) failed both checks. That only shows the page and its checks work.

A pulse period shorter than the sensor's update time cannot be seen in the power readings. NVML power can be an average over a window, so a 2 ms pulse may show up only as a flat, lower average. `--sensor-check` measures the update time on each GPU, and the sweep shows the period below which the swing disappears.

## Limits

- NVIDIA's DCGM diagnostics already do production GPU stress testing. This is a small learning version.
- One GPU only (device 0). No multi-GPU or NVLink tests.
- The `fma` map `x*x - 1.99` falls into a float32 cycle of 3259 steps, and where `|x| < 0.5` it can squeeze two neighbouring floats into one, so a low-bit error inside the chain can be forgotten. The running sum is there to catch those; an error that changes neither the sum nor the final value would still be missed.
- `--inject` changes stored data from the host. It shows the checker and the triage report work; it is not a real hardware fault.
- `tensor` uses only f16 inputs on `m16n8k16`; other tensor core types are not covered. The fragment layout comes from CUTLASS (`cute/atom/mma_traits_sm80.hpp`) and has not been run on a GPU yet.
- Work per second includes launch overhead and is a rough number, not a benchmark.
