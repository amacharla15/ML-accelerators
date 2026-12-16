#pragma once
#include <stdint.h>
#include <math.h>
#include <string.h>

#define NOPS 14  // results per element

typedef struct {
  uint32_t n;
  uint64_t in_addr, out_addr;  // in: a, b, c as float bits and one int per element
} kernel_arg_t;

static inline uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

// the same function runs on the GPU and on the host; every op is exactly rounded in IEEE 754
static inline void fpu_ops(float a, float b, float c, int32_t ia, uint32_t* r) {
  r[0] = fbits(a + b);
  r[1] = fbits(a - b);
  r[2] = fbits(a * b);
  r[3] = fbits(a / b);
  r[4] = fbits(sqrtf(fabsf(a)));
  r[5] = fbits(fmaf(a, b, c));
  r[6] = fbits(fminf(a, b));
  r[7] = fbits(fmaxf(a, b));
  r[8] = fbits((float)ia);
  r[9] = fbits((float)(uint32_t)ia);
  r[10] = (uint32_t)(int32_t)c;  // c is kept inside int range
  r[11] = (a < b) | ((a <= b) << 1) | ((a == b) << 2);
  // a chain where each step needs the result of the one before
  float x = a;
  // one op per statement, so the compiler cannot fuse a multiply and an add
  for (int k = 0; k < 8; k++) {
    float t = fmaf(x, 0.5f, c);
    t = t * b;
    x = t - a;
  }
  r[12] = fbits(x);
  r[13] = fbits(fmaf(-a, b, c));
}
