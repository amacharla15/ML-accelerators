# vortex-fault-tests

Put one small bug at a time into the RTL of [Vortex](https://github.com/vortexgpgpu/vortex), an open-source RISC-V GPU, and measure which tests catch it. All credit for the GPU design, simulators and toolchain goes to the Vortex authors; this folder only adds bug patches, tests and a runner.

- `setup.sh` clones Vortex at commit `7327493f41b7c1002a600c4a89b6ea9674f18fc5` into `~/vortex`, installs its dependencies and prebuilt RISC-V toolchain, builds for 32-bit, and runs the `arith` test on simx (the C++ model) and rtlsim (Verilator on the real RTL).
- `bugs/` holds 8 patches. Each changes one line of RTL and starts with a one-line description: ALU shift, FPU rounding, FPU min/max, load sign extension, scoreboard, thread mask, barrier, cache tag.
- `tests/` holds 7 tests in Vortex's own regression layout (`kernel.cpp`, `main.cpp`, `common.h`, `Makefile`). Each one aims at one unit, runs the same function in `common.h` on the GPU and on the host, and compares every output bit. The inputs come from fixed seeds.
- `run_matrix.py` first checks that every test passes with no bug. Then, for each bug, it applies the patch, rebuilds rtlsim, runs the 7 tests plus Vortex's `basic` and `arith`, and reverts the patch. It writes `results/matrix.json`, `results/matrix.md` and a trimmed log per run in `results/logs/`. A wrong answer, a crash, a failed RTL assertion or a hang past `TIMEOUT` (300 s) all count as caught.

rtlsim is built with `CONFIGS=-DVX_CFG_FPU_TYPE_STD`, so it simulates the RTL FPU. With the default config it uses a C++ FPU through DPI, and the FPU bugs would not be in the simulated design at all. The configuration is the default single core: 4 warps, 4 threads, 16 KB data cache.

## Worked example: a bug that every test missed

Bug `02_fpu_rne_tie` changes one case in `VX_fp_rounding.sv`. For round-to-nearest-even, a result exactly halfway between two floats should round to the even one; the bug always rounds it up. In the first run, all 8 tests missed it, including `fx_fpu`, which does int-to-float conversion, division and square root.

Why it was missed:
1. In the STD FPU only the conversion, divide and square root units instantiate `VX_fp_rounding`; add, multiply and fma round in their own logic.
2. Correctly rounded divide and square root of floats can never land exactly halfway, so only int-to-float conversion can show the bug.
3. A random 32-bit integer drops about 7 or 8 bits when converted to float. It is an exact tie with chance about 2^-8, and the bug changes the answer only when the kept bit is even (another 1/2). For the 128 conversions in `fx_fpu`, that is about 0.25 expected hits per run. A small C program that replays the test's `rand()` sequence counted 0.

The fix is `tests/fx_round`, which builds its inputs to be ties on purpose, `(k << d) | (1 << (d-1))` for a 24-bit `k`, half with an even kept bit. It passes on the clean design and fails under the bug, for example `in=0x0155ba35 expected=0x4baadd1a actual=0x4baadd1b`.

## How to run

Linux (tested on Ubuntu 24.04 in a container). Vortex plus the toolchain used about 4 GB here.

```bash
./setup.sh
python3 run_matrix.py               # all bugs
python3 run_matrix.py 02_fpu_rne_tie  # just one
```

`VORTEX_DIR` and `TOOLDIR` override `~/vortex` and `~/tools`. The script refuses to start if Vortex's `hw/` has local changes. Here, rebuilding rtlsim took about 70 s per bug, and the full matrix took about 11 minutes, 5 of them one hang timing out.

## Results

Before `fx_round` (`results/matrix_before.md`): 7 of 8 bugs caught; `02_fpu_rne_tie` was missed by all 8 tests.

After, from `results/matrix.md`:

| bug | fx_alu | fx_barrier | fx_branch | fx_cache | fx_fpu | fx_lsu | fx_round | basic | arith | caught by |
|---|---|---|---|---|---|---|---|---|---|---|
| 01_alu_sra_sign | caught (fail) | missed | missed | missed | missed | missed | missed | missed | caught (fail) | 2 of 9 |
| 02_fpu_rne_tie | missed | missed | missed | missed | missed | missed | caught (fail) | missed | missed | 1 of 9 |
| 03_fpu_minmax_swap | missed | missed | missed | missed | caught (fail) | missed | missed | missed | missed | 1 of 9 |
| 04_lsu_lb_zext | missed | missed | missed | missed | missed | caught (fail) | missed | missed | missed | 1 of 9 |
| 05_sb_fp_rd | missed | missed | missed | missed | caught (fail) | missed | caught (fail) | missed | missed | 2 of 9 |
| 06_tmask_else | caught (fail) | missed | caught (hang) | missed | missed | missed | missed | missed | missed | 2 of 9 |
| 07_bar_early | missed | caught (fail) | missed | missed | missed | missed | missed | missed | missed | 1 of 9 |
| 08_cache_tag_bit0 | missed | missed | missed | caught (fail) | caught (fail) | caught (fail) | missed | missed | missed | 3 of 9 |

All 8 bugs are now caught. The 8 original columns are identical in both runs. How each was caught, from the logs:
- 01, 02, 03, 04, 06 (fx_alu): wrong values.
- 05: only by a Vortex RTL assertion (`invalid writeback register` in `VX_scoreboard_table.sv`), which stops the simulation before any output is checked.
- 06 (fx_branch): a hang; the runner killed it at 300 s.
- 07: Vortex's scheduler watchdog assertion (all warps stalled), so in effect a hang.
- 08: wrong values in fx_fpu and fx_lsu (reads return `0xbaadf00d`), and an assertion in fx_cache.

## Limits

- Each catch is one run with one seed in one configuration. Missed bugs, not catch counts, are the useful signal, and other configs (more cores, warps or threads) were not tried.
- Bugs 05 and 07 are caught by Vortex's own assertions. Silicon has no assertions, so on a chip these tests might show 05 differently or not at all.
- The bugs are ones I chose after reading the RTL, not a random mutation sample. The table says nothing about real bug rates.
- Only rtlsim with the STD FPU was used for the matrix. simx is a separate C++ model and none of these RTL bugs affect it.
- `setup.sh` downloads the toolchain from `raw.githubusercontent.com` instead of `github.com/.../raw/` (the same files) because the network I used blocks the second. It installs only the toolchain parts the tests need and builds `make software hardware` instead of the full `make`, which also needs Vulkan packages.
