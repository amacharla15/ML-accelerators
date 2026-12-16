#pragma once
#include <stdint.h>

#define ROUNDS 8

typedef struct {
  uint32_t n;
  uint64_t out_addr;
} kernel_arg_t;

static inline uint32_t val(uint32_t round, uint32_t t) { return round * 1000 + t; }
