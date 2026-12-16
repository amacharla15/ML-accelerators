#pragma once
#include <stdint.h>

typedef struct {
  uint32_t n;
  uint64_t in_addr, out_addr;
} kernel_arg_t;

// nested if/else and loops whose trip count depends on the thread's data,
// so threads of one warp take different paths and must reconverge
static inline uint32_t branch_ops(uint32_t i, uint32_t v) {
  uint32_t r = v;
  if (v & 1) {
    for (uint32_t k = 0; k < ((v >> 4) & 7); k++) r = r * 3 + k;
    if (v & 2) r ^= 0x1000;
    else r += 0x2000;
  } else {
    for (uint32_t k = 0; k < ((v >> 8) & 3); k++) r ^= r << 1;
    if (i & 1) r -= 7;
    else r = r * 5;
  }
  if (i % 3 == 0) r += 100000;
  else if (i % 3 == 1) r += 200000;
  else r += 300000;
  return r;
}
