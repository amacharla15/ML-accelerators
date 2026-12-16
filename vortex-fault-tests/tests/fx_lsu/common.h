#pragma once
#include <stdint.h>

#define SLOT 16   // bytes each element owns
#define NOUT 30   // loads checked per element

typedef struct {
  uint32_t n;
  uint64_t in_addr, buf_addr, out_addr;
} kernel_arg_t;

// stores of every width, then loads of every width and alignment from the same bytes.
// volatile keeps the compiler from forwarding stored values instead of loading them.
static inline void lsu_ops(const uint32_t* v, volatile uint8_t* p, uint32_t* r) {
  *(volatile uint32_t*)(p + 0) = v[0];
  *(volatile uint16_t*)(p + 4) = (uint16_t)v[1];
  *(volatile uint16_t*)(p + 6) = (uint16_t)(v[1] >> 16);
  for (int k = 0; k < 4; k++) p[8 + k] = (uint8_t)(v[2] >> (8 * k));
  *(volatile uint32_t*)(p + 12) = v[3];
  for (int k = 0; k < 12; k++) r[k] = (uint32_t)(int32_t)(int8_t)p[k];   // lb
  for (int k = 0; k < 6; k++) r[12 + k] = p[2 * k];                         // lbu
  for (int k = 0; k < 6; k++) r[18 + k] = (uint32_t)(int32_t)*(volatile int16_t*)(p + 2 * k);  // lh
  for (int k = 0; k < 3; k++) r[24 + k] = *(volatile uint16_t*)(p + 4 * k + 2);              // lhu
  for (int k = 0; k < 3; k++) r[27 + k] = *(volatile uint32_t*)(p + 4 * k);                  // lw
}
