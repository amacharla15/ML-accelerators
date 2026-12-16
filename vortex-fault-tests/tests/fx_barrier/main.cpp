#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <vector>
#include <vortex2.h>
#include "common.h"

#define CK(x) do { int r_ = (x); if (r_) { printf("Error: %s returned %d\nFAILED!\n", #x, r_); exit(1); } } while (0)

int main(int argc, char** argv) {
  uint32_t grid = 2;
  int c;
  while ((c = getopt(argc, argv, "n:")) != -1) if (c == 'n') grid = atoi(optarg) / 32 ? atoi(optarg) / 32 : 1;

  vx_device_h dev; vx_queue_h q; vx_module_h mod; vx_kernel_h k;
  vx_buffer_h bo;
  CK(vx_device_open(0, &dev));
  uint64_t nw, nt;
  CK(vx_device_query(dev, VX_CAPS_NUM_WARPS, &nw));
  CK(vx_device_query(dev, VX_CAPS_NUM_THREADS, &nt));
  uint32_t block = nw * nt, n = grid * block;  // one block fills every warp of the core
  std::vector<uint32_t> out(n), want(n);
  for (uint32_t b = 0; b < grid; b++)
    for (uint32_t t = 0; t < block; t++) {
      uint32_t sum = 0;
      for (uint32_t r = 1; r <= ROUNDS; r++) sum = sum * 7 + val(r, (t + nt) % block);
      want[b * block + t] = sum;
    }

  kernel_arg_t arg = {};
  arg.n = n;
  vx_queue_info_t qi = {sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0};
  CK(vx_queue_create(dev, &qi, &q));
  CK(vx_buffer_create(dev, n * 4, VX_MEM_READ_WRITE, &bo));
  CK(vx_buffer_address(bo, &arg.out_addr));
  CK(vx_module_load_file(dev, "kernel.vxbin", &mod));
  CK(vx_module_get_kernel(mod, "main", &k));
  vx_launch_info_t li = {};
  li.struct_size = sizeof(li);
  li.kernel = k; li.args_host = &arg; li.args_size = sizeof(arg);
  li.ndim = 1; li.grid_dim[0] = grid; li.block_dim[0] = block;
  li.lmem_size = block * 4;
  CK(vx_enqueue_launch(q, &li, 0, nullptr, nullptr));
  CK(vx_enqueue_read(q, out.data(), bo, 0, n * 4, 0, nullptr, nullptr));
  CK(vx_queue_finish(q, VX_TIMEOUT_INFINITE));

  int errors = 0;
  for (uint32_t i = 0; i < n; i++) {
    if (out[i] == want[i]) continue;
    if (errors++ < 10) printf("*** error: thread %u expected=0x%08x actual=0x%08x\n", i, want[i], out[i]);
  }
  vx_buffer_release(bo);
  vx_kernel_release(k); vx_module_release(mod); vx_queue_release(q); vx_device_release(dev);
  if (errors) { printf("Found %d errors!\nFAILED!\n", errors); return 1; }
  printf("PASSED!\n");
  return 0;
}
