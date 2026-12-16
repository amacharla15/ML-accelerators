#pragma once
#include <stdint.h>

#define NOPS 14  // results per element

typedef struct {
  uint32_t n;
  uint64_t a_addr, b_addr, out_addr;
} kernel_arg_t;

// the same function runs on the GPU and on the host
static inline void alu_ops(uint32_t a, uint32_t b, uint32_t* r) {
  uint32_t s = b & 31;
  int32_t sa = (int32_t)a, sb = (int32_t)b;
  r[0] = a + b;
  r[1] = a - b;
  r[2] = a & b;
  r[3] = a | b;
  r[4] = a ^ b;
  r[5] = a << s;
  r[6] = a >> s;
  r[7] = (uint32_t)(sa >> s);
  r[8] = sa < sb;
  r[9] = a < b;
  r[10] = a * b;
  r[11] = (uint32_t)(((int64_t)sa * sb) >> 32);
  r[12] = (sb == 0 || (sa == INT32_MIN && sb == -1)) ? 0 : (uint32_t)(sa / sb);
  r[13] = b == 0 ? 0 : a % b;
}
