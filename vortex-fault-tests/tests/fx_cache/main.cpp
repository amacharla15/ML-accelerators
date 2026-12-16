#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <vector>
#include <vortex2.h>
#include "common.h"

#define CK(x) do { int r_ = (x); if (r_) { printf("Error: %s returned %d\nFAILED!\n", #x, r_); exit(1); } } while (0)

int main(int argc, char** argv) {
  uint32_t n = 64;  // threads
  int c;
  while ((c = getopt(argc, argv, "n:")) != -1) if (c == 'n') n = atoi(optarg);

  std::vector<uint32_t> host(NWORDS), out(n * NSTRIDE), want(n * NSTRIDE);
  for (uint32_t j = 0; j < NWORDS; j++) host[j] = fill(j);
  for (uint32_t g = 0; g < n; g++)
    for (uint32_t s = 0; s < NSTRIDE; s++) want[g * NSTRIDE + s] = read_sum(host.data(), g, strides[s]);

  vx_device_h dev; vx_queue_h q; vx_module_h mod; vx_kernel_h k;
  vx_buffer_h bb, bo;
  kernel_arg_t arg = {};
  arg.nthreads = n;
  CK(vx_device_open(0, &dev));
  vx_queue_info_t qi = {sizeof(qi), nullptr, VX_QUEUE_PRIORITY_NORMAL, 0};
  CK(vx_queue_create(dev, &qi, &q));
  CK(vx_buffer_create(dev, NWORDS * 4, VX_MEM_READ_WRITE, &bb));
  CK(vx_buffer_create(dev, n * NSTRIDE * 4, VX_MEM_READ_WRITE, &bo));
  CK(vx_buffer_address(bb, &arg.buf_addr));
  CK(vx_buffer_address(bo, &arg.out_addr));
  CK(vx_module_load_file(dev, "kernel.vxbin", &mod));
  CK(vx_module_get_kernel(mod, "main", &k));
  vx_launch_info_t li = {};
  li.struct_size = sizeof(li);
  li.kernel = k; li.args_size = sizeof(arg);
  li.ndim = 1; li.grid_dim[0] = (n + 15) / 16; li.block_dim[0] = 16;
  // two launches in order: fill, then read back
  kernel_arg_t fill_arg = arg, read_arg = arg;
  fill_arg.mode = 0; read_arg.mode = 1;
  li.args_host = &fill_arg;
  CK(vx_enqueue_launch(q, &li, 0, nullptr, nullptr));
  CK(vx_queue_finish(q, VX_TIMEOUT_INFINITE));
  li.args_host = &read_arg;
  CK(vx_enqueue_launch(q, &li, 0, nullptr, nullptr));
  CK(vx_enqueue_read(q, out.data(), bo, 0, n * NSTRIDE * 4, 0, nullptr, nullptr));
  CK(vx_queue_finish(q, VX_TIMEOUT_INFINITE));

  int errors = 0;
  for (uint32_t i = 0; i < n * NSTRIDE; i++) {
    if (out[i] == want[i]) continue;
    if (errors++ < 10) printf("*** error: thread %u stride %u words expected=0x%08x actual=0x%08x\n", i / NSTRIDE, strides[i % NSTRIDE], want[i], out[i]);
  }
  vx_buffer_release(bb); vx_buffer_release(bo);
  vx_kernel_release(k); vx_module_release(mod); vx_queue_release(q); vx_device_release(dev);
  if (errors) { printf("Found %d errors!\nFAILED!\n", errors); return 1; }
  printf("PASSED!\n");
  return 0;
}
