#pragma once
#include <stdint.h>

#define NWORDS (32 * 1024)  // 128 KB, eight times the 16 KB L1 data cache
#define NSTRIDE 5
#define READS 64

typedef struct {
  uint32_t mode;  // 0: fill the buffer, 1: read it back with several strides
  uint32_t nthreads;
  uint64_t buf_addr, out_addr;
} kernel_arg_t;

static const uint32_t strides[NSTRIDE] = {1, 16, 256, 1024, 4096};  // in words: 4 B up to 16 KB

static inline uint32_t fill(uint32_t j) { return j * 2654435761u ^ 0x5bd1e995u; }

// per thread and stride: a weighted sum of READS words, so order and value both matter
static inline uint32_t read_sum(const volatile uint32_t* buf, uint32_t g, uint32_t s) {
  uint32_t acc = 0;
  for (uint32_t k = 0; k < READS; k++) acc = acc * 31 + buf[(g * 37 + k * s) & (NWORDS - 1)];
  return acc;
}
