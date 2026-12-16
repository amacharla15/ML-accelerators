#include <vx_spawn2.h>
#include "common.h"

// load/store unit: byte, half and word stores and loads, signed and unsigned, at every alignment
__kernel void kernel_main(kernel_arg_t* __UNIFORM__ arg) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= arg->n) return;
  auto in = (volatile uint32_t*)arg->in_addr + i * 4;
  uint32_t v[4] = {in[0], in[1], in[2], in[3]};
  lsu_ops(v, (volatile uint8_t*)arg->buf_addr + i * SLOT, (uint32_t*)arg->out_addr + i * NOUT);
}
