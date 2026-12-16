#include <vx_spawn2.h>
#include "common.h"

// thread masks: divergent branches and loops inside one warp, then reconvergence
__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= arg->n) return;
  auto in = (volatile uint32_t*)arg->in_addr;
  ((uint32_t*)arg->out_addr)[i] = branch_ops(i, in[i]);
}
