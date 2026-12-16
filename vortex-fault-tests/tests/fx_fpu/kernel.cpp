#include <vx_spawn2.h>
#include "common.h"

// FP32 unit: add, sub, mul, div, sqrt, fma, min, max, conversions, compares, a dependent chain
__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= arg->n) return;
  auto in = (volatile uint32_t*)arg->in_addr + i * 4;
  float a, b, c;
  uint32_t ua = in[0], ub = in[1], uc = in[2];
  memcpy(&a, &ua, 4); memcpy(&b, &ub, 4); memcpy(&c, &uc, 4);
  fpu_ops(a, b, c, (int32_t)in[3], (uint32_t*)arg->out_addr + i * NOPS);
}
