#pragma once
#include <stdint.h>
#include <string.h>

#define NOPS 2  // results per element

typedef struct {
  uint32_t n;
  uint64_t in_addr, out_addr;  // in: one unsigned and one signed integer per element
} kernel_arg_t;

static inline uint32_t fbits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

// int to float conversions; the host picks inputs that sit exactly halfway between two floats
static inline void round_ops(uint32_t u, int32_t s, uint32_t* r) {
  r[0] = fbits((float)u);
  r[1] = fbits((float)s);
}

// k is a 24-bit float mantissa; d low bits are added that are exactly half an ulp
static inline uint32_t tie(uint32_t k, int d) { return (k << d) | (1u << (d - 1)); }
