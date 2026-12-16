#include <vx_spawn2.h>
#include "common.h"

// data cache: fill a buffer much larger than the cache, then read it back with
// strides from one word up to 16 KB, which forces misses, evictions and set conflicts
__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
  auto buf = (volatile uint32_t*)arg->buf_addr;
  if (arg->mode == 0) {
    for (uint32_t j = g; j < NWORDS; j += arg->nthreads) buf[j] = fill(j);
    return;
  }
  auto out = (uint32_t*)arg->out_addr;
  for (uint32_t s = 0; s < NSTRIDE; s++) out[g * NSTRIDE + s] = read_sum(buf, g, strides[s]);
}
