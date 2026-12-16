#include <vx_spawn2.h>
#include "common.h"

// int and unsigned to float, on inputs that are exact rounding ties
__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= arg->n) return;
  auto in = (volatile uint32_t*)arg->in_addr;
  auto out = (uint32_t*)arg->out_addr;
  round_ops(in[i * 2], (int32_t)in[i * 2 + 1], out + i * NOPS);
}
