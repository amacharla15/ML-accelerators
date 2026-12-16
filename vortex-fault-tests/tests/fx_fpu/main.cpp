#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <vector>
#include <vortex2.h>
#include "common.h"

#define CK(x) do { int r_ = (x); if (r_) { printf("Error: %s returned %d\nFAILED!\n", #x, r_); exit(1); } } while (0)

static uint32_t rnd() { return ((uint32_t)rand() << 16) ^ (uint32_t)rand(); }

// a normal float: random sign and mantissa, exponent within +-2^20
static float rnd_float() {
  uint32_t u = (rnd() & 0x807fffff) | ((127 + rand() % 41 - 20) << 23);
  float f; memcpy(&f, &u, 4);
  return f;
}

int main(int argc, char** argv) {
  uint32_t n = 64;
  int c;
  while ((c = getopt(argc, argv, "n:")) != -1) if (c == 'n') n = atoi(optarg);

  std::vector<uint32_t> in(n * 4), out(n * NOPS), want(n * NOPS);
  srand(11);
  for (uint32_t i = 0; i < n; i++) {
    float a = rnd_float(), b = rnd_float(), cc = rnd_float();
    if (i % 8 == 0) b = a;  // equal inputs for the compares
    in[i * 4 + 0] = fbits(a); in[i * 4 + 1] = fbits(b); in[i * 4 + 2] = fbits(cc);
    in[i * 4 + 3] = rnd();
    fpu_ops(a, b, cc, (int32_t)in[i * 4 + 3], &want[i * NOPS]);
  }

  vx_device_h dev; vx_queue_h q; vx_module_h mod; vx_kernel_h k;
  vx_buffer_h bi, bo;
  kernel_arg_t arg = {};
  arg.n = n;
  CK(vx_device_open(0, &dev));
  vx_queue_info_t qi = {sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0};
  CK(vx_queue_create(dev, &qi, &q));
  CK(vx_buffer_create(dev, n * 16, VX_MEM_READ_WRITE, &bi));
  CK(vx_buffer_create(dev, n * NOPS * 4, VX_MEM_READ_WRITE, &bo));
  CK(vx_buffer_address(bi, &arg.in_addr));
  CK(vx_buffer_address(bo, &arg.out_addr));
  CK(vx_enqueue_write(q, bi, 0, in.data(), n * 16, 0, nullptr, nullptr));
  CK(vx_module_load_file(dev, "kernel.vxbin", &mod));
  CK(vx_module_get_kernel(mod, "main", &k));
  vx_launch_info_t li = {};
  li.struct_size = sizeof(li);
  li.kernel = k; li.args_host = &arg; li.args_size = sizeof(arg);
  li.ndim = 1; li.grid_dim[0] = (n + 15) / 16; li.block_dim[0] = 16;
  CK(vx_enqueue_launch(q, &li, 0, nullptr, nullptr));
  CK(vx_enqueue_read(q, out.data(), bo, 0, n * NOPS * 4, 0, nullptr, nullptr));
  CK(vx_queue_finish(q, VX_TIMEOUT_INFINITE));

  int errors = 0;
  for (uint32_t i = 0; i < n * NOPS; i++) {
    if (out[i] == want[i]) continue;
    if (errors++ < 10) printf("*** error: element %u op %u expected=0x%08x actual=0x%08x\n", i / NOPS, i % NOPS, want[i], out[i]);
  }
  vx_buffer_release(bi); vx_buffer_release(bo);
  vx_kernel_release(k); vx_module_release(mod); vx_queue_release(q); vx_device_release(dev);
  if (errors) { printf("Found %d errors!\nFAILED!\n", errors); return 1; }
  printf("PASSED!\n");
  return 0;
}
