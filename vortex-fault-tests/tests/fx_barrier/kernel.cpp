#include <vx_spawn2.h>
#include <vx_intrinsics.h>
#include "common.h"

// barrier: each round every thread writes its slot in local memory, waits at the barrier,
// then reads a slot written by a thread of another warp. Warps do different amounts of
// work first, so they reach the barrier at different times.
__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  uint32_t t = threadIdx.x, T = blockDim.x;
  uint32_t W = vx_num_threads(), warp = t / W;
  auto buf = (volatile uint32_t*)__local_mem();
  uint32_t sum = 0;
  for (uint32_t r = 1; r <= ROUNDS; r++) {
    volatile uint32_t spin = 0;
    for (uint32_t k = 0; k < warp * 20 * ((r & 1) + 1); k++) spin = spin + k;
    buf[t] = val(r, t);
    __syncthreads();
    sum = sum * 7 + buf[(t + W) % T];
    __syncthreads();
  }
  ((uint32_t*)arg->out_addr)[blockIdx.x * T + t] = sum;
}
