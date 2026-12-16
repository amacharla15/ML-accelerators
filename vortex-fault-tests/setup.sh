#!/bin/bash
# Clone Vortex at a pinned commit, install its dependencies and prebuilt toolchain, build it for 32-bit,
# then run arith on simx and rtlsim. Everything lands outside this repo.
set -e
VORTEX_DIR=${VORTEX_DIR:-$HOME/vortex}
TOOLDIR=${TOOLDIR:-$HOME/tools}
COMMIT=7327493f41b7c1002a600c4a89b6ea9674f18fc5
SUDO=$([ "$(id -u)" = 0 ] || echo sudo)

if [ ! -d "$VORTEX_DIR" ]; then
  git clone --recursive https://github.com/vortexgpgpu/vortex.git "$VORTEX_DIR"
fi
cd "$VORTEX_DIR"
git checkout -q $COMMIT
git submodule update --init --recursive

$SUDO ./ci/install_dependencies.sh

mkdir -p build && cd build
../configure --xlen=32 --tooldir=$TOOLDIR

# Only the parts the regression tests need (the full default set also pulls mesa, chipStar, CIRCT, yosys).
# github.com/<repo>/raw/ URLs redirect to raw.githubusercontent.com; some networks only allow the second.
if [ ! -d $TOOLDIR/verilator ]; then
  sed 's|github.com/vortexgpgpu/vortex-toolchain-prebuilt/raw/|raw.githubusercontent.com/vortexgpgpu/vortex-toolchain-prebuilt/|' ci/toolchain_install.sh > /tmp/vx_toolchain.sh
  (mkdir -p /tmp/vx_tc && cd /tmp/vx_tc && bash /tmp/vx_toolchain.sh --riscv32 --llvm --libcrt32 --libc32 --verilator)
fi

# the full "make" also builds unit tests that need the optional Vulkan packages; blackbox builds each app itself
make -s -j$(nproc) software hardware

# unmodified design, smallest configuration: 1 cluster, 1 core
./ci/blackbox.sh --driver=simx --cores=1 --app=arith
./ci/blackbox.sh --driver=rtlsim --cores=1 --app=arith
