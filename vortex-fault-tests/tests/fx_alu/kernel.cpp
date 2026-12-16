#include <vx_spawn2.h>
#include "common.h"

// integer ALU and multiply/divide: every op on each (a, b) pair
__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= arg->n) return;
  auto a = (volatile uint32_t*)arg->a_addr;
  auto b = (volatile uint32_t*)arg->b_addr;
  auto out = (uint32_t*)arg->out_addr;
  alu_ops(a[i], b[i], out + i * NOPS);
}
