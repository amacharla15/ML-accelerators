// gpu_tests: stress one part of the GPU, check every launch against a CPU reference.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  printf("cuda error %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(2); } } while (0)

typedef uint32_t u32;

const int FMA_STEPS = 4096, FMA_REF = 1024;           // fma: steps per launch, distinct start values
const float FMA_C = -1.99f;                            // x = x*x + c stays in [c, c*c+c] and is chaotic
const int SRAM_N = 4096, SRAM_ROUNDS = 128, SRAM_PAT = 64;
const int TC_ITERS = 2048, TC_PAT = 16;
const int CHASE_HOPS = 8192, CHASE_THREADS = 32;
const u32 DRAM_K = 2654435761u;
const int INJECT_AT = 3;

__host__ __device__ inline u32 mix(u32 x) {
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
  return x;
}
__host__ __device__ inline u32 hsh(u32 a, u32 b) { return mix(a ^ mix(b)); }
__host__ __device__ inline u32 rotl(u32 x, int k) { return (x << k) | (x >> (32 - k)); }

// start value in [-1, 1): every step below is exact, so CPU and GPU agree
__host__ __device__ inline float start_val(u32 seed, u32 i) {
  return (float)(hsh(seed, i) >> 8) * (1.0f / 8388608.0f) - 1.0f;
}
__host__ __device__ inline int tc_a(u32 seed, int p, int r, int c) { return (int)(hsh(seed ^ 0xA, p * 256 + r * 16 + c) % 5) - 2; }
__host__ __device__ inline int tc_b(u32 seed, int p, int k, int n) { return (int)(hsh(seed ^ 0xB, p * 128 + k * 8 + n) % 5) - 2; }

struct Err { u32 count, expected, actual, pad; unsigned long long index; };

// ---------------- kernels ----------------

// 4 chains per thread; sum keeps every intermediate value, so an error the map later forgets still shows
__global__ void fma_k(u32 *out, u32 seed) {
  size_t t = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  float x[4];
  u32 sum[4] = {};
  for (int j = 0; j < 4; j++) x[j] = start_val(seed, (u32)((t * 4 + j) % FMA_REF));
  for (int s = 0; s < FMA_STEPS; s++) {
#pragma unroll
    for (int j = 0; j < 4; j++) { x[j] = fmaf(x[j], x[j], FMA_C); sum[j] += __float_as_uint(x[j]); }
  }
  for (int j = 0; j < 4; j++) { out[t * 8 + j] = __float_as_uint(x[j]); out[t * 8 + 4 + j] = sum[j]; }
}

__global__ void sram_k(u32 *out, u32 seed) {
  __shared__ u32 a[SRAM_N], b[SRAM_N];
  u32 p = blockIdx.x % SRAM_PAT;
  for (int i = threadIdx.x; i < SRAM_N; i += blockDim.x) a[i] = hsh(seed, p * SRAM_N + i);
  __syncthreads();
  for (int r = 0; r < SRAM_ROUNDS; r++) {
    u32 *src = (r & 1) ? b : a, *dst = (r & 1) ? a : b;
    for (int i = threadIdx.x; i < SRAM_N; i += blockDim.x)
      dst[i] = rotl(src[(i + 1 + r) & (SRAM_N - 1)], r % 31 + 1) ^ (i * 0x9E3779B9u + r);
    __syncthreads();
  }
  for (int i = threadIdx.x; i < SRAM_N; i += blockDim.x) out[blockIdx.x * (size_t)SRAM_N + i] = a[i];
}

// reads every element, checks it against the closed form, adds 1
__global__ void dram_k(u32 *buf, size_t n, u32 base, Err *e) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    u32 v = buf[i], want = (u32)i * DRAM_K + base;
    if (v != want && atomicAdd(&e->count, 1) == 0) { e->index = i; e->expected = want; e->actual = v; }
    buf[i] = v + 1;
  }
}

__global__ void chase_k(const u32 *next, u32 *out, u32 seed, u32 n) {
  u32 p = hsh(seed, threadIdx.x) % n;
  for (int h = 0; h < CHASE_HOPS; h++) p = next[p];
  out[threadIdx.x] = p;
}

// f16 bit patterns for -2..2, low half of the register holds the lower element
__device__ u32 h16(int v) { const u32 t[5] = {0xC000, 0xBC00, 0x0000, 0x3C00, 0x4000}; return t[v + 2]; }
__device__ u32 pack(int lo, int hi) { return h16(lo) | (h16(hi) << 16); }

// mma.m16n8k16 fragment layout, from CUTLASS cute/atom/mma_traits_sm80.hpp:
// A elem k: row g + 8*((k>>1)&1), col 2t + (k&1) + 8*(k>>2)
// B elem k: row 2t + (k&1) + 8*(k>>1), col g
// C elem i: row g + 8*(i>>1),        col 2t + (i&1)
__global__ void tc_k(u32 *out, u32 seed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  size_t warp = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) >> 5;
  int p = warp % TC_PAT;
  u32 a[4], b[2];
  for (int i = 0; i < 4; i++) {
    int k0 = 2 * i, k1 = 2 * i + 1;
    a[i] = pack(tc_a(seed, p, g + 8 * ((k0 >> 1) & 1), 2 * t + (k0 & 1) + 8 * (k0 >> 2)),
                tc_a(seed, p, g + 8 * ((k1 >> 1) & 1), 2 * t + (k1 & 1) + 8 * (k1 >> 2)));
  }
  for (int i = 0; i < 2; i++) {
    int k0 = 2 * i, k1 = 2 * i + 1;
    b[i] = pack(tc_b(seed, p, 2 * t + (k0 & 1) + 8 * (k0 >> 1), g), tc_b(seed, p, 2 * t + (k1 & 1) + 8 * (k1 >> 1), g));
  }
  float d[4][4] = {};
  for (int it = 0; it < TC_ITERS; it++) {
#pragma unroll
    for (int j = 0; j < 4; j++)
      asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                   : "+f"(d[j][0]), "+f"(d[j][1]), "+f"(d[j][2]), "+f"(d[j][3])
                   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  }
  for (int j = 0; j < 4; j++)
    for (int i = 0; i < 4; i++) out[(warp * 32 + lane) * 16 + j * 4 + i] = __float_as_uint(d[j][i]);
#endif
}

__global__ void check_k(const u32 *out, const u32 *ref, size_t n, size_t rn, Err *e) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    u32 v = out[i], want = ref[i % rn];
    if (v != want && atomicAdd(&e->count, 1) == 0) { e->index = i; e->expected = want; e->actual = v; }
  }
}

// ---------------- CPU references ----------------

// same layout as one thread's out[]: 4 final values, then 4 sums
std::vector<u32> ref_fma(u32 seed) {
  std::vector<u32> r(FMA_REF * 2);
  for (int i = 0; i < FMA_REF; i++) {
    float x = start_val(seed, i);
    u32 sum = 0, b;
    for (int s = 0; s < FMA_STEPS; s++) { x = std::fmaf(x, x, FMA_C); memcpy(&b, &x, 4); sum += b; }
    r[(i / 4) * 8 + i % 4] = b;
    r[(i / 4) * 8 + 4 + i % 4] = sum;
  }
  return r;
}

std::vector<u32> ref_sram(u32 seed) {
  std::vector<u32> r(SRAM_PAT * SRAM_N), a(SRAM_N), b(SRAM_N);
  for (int p = 0; p < SRAM_PAT; p++) {
    for (int i = 0; i < SRAM_N; i++) a[i] = hsh(seed, p * SRAM_N + i);
    for (int k = 0; k < SRAM_ROUNDS; k++) {
      std::vector<u32> &src = (k & 1) ? b : a, &dst = (k & 1) ? a : b;
      for (int i = 0; i < SRAM_N; i++) dst[i] = rotl(src[(i + 1 + k) & (SRAM_N - 1)], k % 31 + 1) ^ (i * 0x9E3779B9u + k);
    }
    for (int i = 0; i < SRAM_N; i++) r[p * SRAM_N + i] = a[i];
  }
  return r;
}

// Sattolo's shuffle: one random cycle through all n slots
std::vector<u32> make_chain(u32 seed, u32 n) {
  std::vector<u32> nx(n);
  for (u32 i = 0; i < n; i++) nx[i] = i;
  for (u32 i = n - 1; i > 0; i--) { u32 j = hsh(seed ^ 0xC, i) % i; u32 t = nx[i]; nx[i] = nx[j]; nx[j] = t; }
  return nx;
}

std::vector<u32> ref_chase(const std::vector<u32> &nx, u32 seed) {
  std::vector<u32> r(CHASE_THREADS);
  for (int t = 0; t < CHASE_THREADS; t++) {
    u32 p = hsh(seed, t) % (u32)nx.size();
    for (int h = 0; h < CHASE_HOPS; h++) p = nx[p];
    r[t] = p;
  }
  return r;
}

std::vector<u32> ref_tc(u32 seed) {
  std::vector<u32> r(TC_PAT * 32 * 16);
  for (int p = 0; p < TC_PAT; p++)
    for (int lane = 0; lane < 32; lane++)
      for (int j = 0; j < 4; j++)
        for (int i = 0; i < 4; i++) {
          int row = (lane >> 2) + 8 * (i >> 1), col = 2 * (lane & 3) + (i & 1), sum = 0;
          for (int k = 0; k < 16; k++) sum += tc_a(seed, p, row, k) * tc_b(seed, p, k, col);
          float v = (float)sum * TC_ITERS;
          memcpy(&r[(p * 32 + lane) * 16 + j * 4 + i], &v, 4);
        }
  return r;
}

// ---------------- driver ----------------

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Run {
  std::string test; u32 seed;
  int blocks = 1, threads = 256;
  u32 *out = nullptr, *ref = nullptr, *buf = nullptr;
  size_t n = 0, chain = 0;
  double work = 0;  // work per launch
};

size_t out_len(const Run &r) {
  if (r.test == "sram") return (size_t)r.blocks * SRAM_N;
  if (r.test == "tensor") return (size_t)r.blocks * r.threads * 16;
  return (size_t)r.blocks * r.threads * 8;
}

void set_blocks(Run &r, int blocks) {
  r.blocks = blocks;
  r.n = out_len(r);
  if (r.out) CK(cudaFree(r.out));
  CK(cudaMalloc(&r.out, r.n * 4));
  if (r.test == "sram") r.work = (double)blocks * SRAM_ROUNDS * SRAM_N * 8;
  else if (r.test == "tensor") r.work = (double)blocks * (r.threads / 32) * 4 * TC_ITERS * 4096;
  else r.work = (double)blocks * r.threads * 4 * FMA_STEPS;
}

void launch(Run &r, int L, Err *err) {
  if (r.test == "fma" || r.test == "pulse") fma_k<<<r.blocks, r.threads>>>(r.out, r.seed);
  else if (r.test == "sram") sram_k<<<r.blocks, r.threads>>>(r.out, r.seed);
  else if (r.test == "tensor") tc_k<<<r.blocks, r.threads>>>(r.out, r.seed);
  else if (r.test == "chase") chase_k<<<1, CHASE_THREADS>>>(r.buf, r.out, r.seed, (u32)r.chain);
  else if (r.test == "dram") dram_k<<<r.blocks, r.threads>>>(r.buf, r.n, (u32)L + r.seed, err);
  CK(cudaGetLastError());
}

void usage() {
  printf("usage: gpu_tests --test fma|sram|dram|chase|tensor|pulse [--seconds S] [--seed N] [--period-ms P] [--inject] [--cpu-ref]\n");
  exit(1);
}

int main(int argc, char **argv) {
  Run r;
  double seconds = 10, period = 100;
  bool inject = false, cpu_ref = false;
  r.seed = 1;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    bool more = i + 1 < argc;
    if (a == "--test" && more) r.test = argv[++i];
    else if (a == "--seconds" && more) seconds = atof(argv[++i]);
    else if (a == "--seed" && more) r.seed = (u32)strtoul(argv[++i], nullptr, 10);
    else if (a == "--period-ms" && more) period = atof(argv[++i]);
    else if (a == "--inject") inject = true;
    else if (a == "--cpu-ref") cpu_ref = true;
    else usage();
  }
  if (r.test != "fma" && r.test != "sram" && r.test != "dram" && r.test != "chase" && r.test != "tensor" && r.test != "pulse") usage();

  // --cpu-ref prints the start of the CPU reference, no GPU needed (used by the pytest)
  if (cpu_ref) {
    std::vector<u32> v;
    if (r.test == "fma" || r.test == "pulse") v = ref_fma(r.seed);
    else if (r.test == "sram") v = ref_sram(r.seed);
    else if (r.test == "tensor") v = ref_tc(r.seed);
    else if (r.test == "chase") v = ref_chase(make_chain(r.seed, 1 << 16), r.seed);
    else for (u32 i = 0; i < 8; i++) v.push_back(i * DRAM_K + r.seed);
    printf("{\"test\":\"%s\",\"seed\":%u,\"n\":%zu,\"ref\":[", r.test.c_str(), r.seed, v.size());
    for (int i = 0; i < 8; i++) printf(i ? ",%u" : "%u", v[i]);
    printf("]}\n");
    return 0;
  }

  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  size_t free_b, total_b;
  CK(cudaMemGetInfo(&free_b, &total_b));
  bool big = total_b >= (8ull << 30);

  if (r.test == "tensor" && prop.major < 8) {
    printf("SKIP tensor needs compute capability 8.0+, this gpu is %d.%d\n", prop.major, prop.minor);
    printf("{\"test\":\"tensor\",\"seed\":%u,\"gpu\":\"%s\",\"result\":\"skip\"}\n", r.seed, prop.name);
    return 0;
  }

  Err *err;
  CK(cudaMalloc(&err, sizeof(Err)));
  CK(cudaMemset(err, 0, sizeof(Err)));
  std::vector<u32> ref;
  const char *unit = "fma/s";

  if (r.test == "dram") {
    unit = "bytes/s";
    r.n = (big ? 1024ull : 256ull) << 18;  // u32 count: 1 GiB or 256 MiB
    r.blocks = prop.multiProcessorCount * 8;
    r.work = (double)r.n * 8;
    CK(cudaMalloc(&r.buf, r.n * 4));
    std::vector<u32> h(r.n);
    for (size_t i = 0; i < r.n; i++) h[i] = (u32)i * DRAM_K + r.seed;
    CK(cudaMemcpy(r.buf, h.data(), r.n * 4, cudaMemcpyHostToDevice));
  } else if (r.test == "chase") {
    unit = "hops/s";
    u32 n = big ? (64u << 20) : (16u << 20);  // 256 MiB or 64 MiB of u32
    std::vector<u32> nx = make_chain(r.seed, n);
    ref = ref_chase(nx, r.seed);
    r.chain = n; r.n = CHASE_THREADS; r.work = (double)CHASE_THREADS * CHASE_HOPS;
    CK(cudaMalloc(&r.buf, (size_t)n * 4));
    CK(cudaMalloc(&r.out, CHASE_THREADS * 4));
    CK(cudaMemcpy(r.buf, nx.data(), (size_t)n * 4, cudaMemcpyHostToDevice));
  } else {
    if (r.test == "sram") { unit = "bytes/s"; ref = ref_sram(r.seed); }
    else if (r.test == "tensor") { unit = "flop/s"; ref = ref_tc(r.seed); }
    else ref = ref_fma(r.seed);
    // size the grid so one launch takes about 5 ms (pulse: a quarter of its period)
    double target = r.test == "pulse" ? std::fmin(5.0, std::fmax(0.25, period / 4)) : 5.0;
    int b0 = prop.multiProcessorCount * 4;
    set_blocks(r, b0);
    launch(r, 0, err);
    CK(cudaDeviceSynchronize());
    double t0 = now();
    launch(r, 0, err);
    CK(cudaDeviceSynchronize());
    double ms = (now() - t0) * 1000;
    long b = (long)(b0 * target / std::fmax(ms, 0.001));
    b = std::max(b, (long)prop.multiProcessorCount);
    size_t cap = free_b / 4 / ((out_len(r) / r.blocks) * 4);  // keep out[] under a quarter of free memory
    b = std::min(b, (long)std::min(cap, (size_t)1 << 20));
    set_blocks(r, (int)b);
  }
  if (!ref.empty()) {
    CK(cudaMalloc(&r.ref, ref.size() * 4));
    CK(cudaMemcpy(r.ref, ref.data(), ref.size() * 4, cudaMemcpyHostToDevice));
  }
  size_t ref_n = ref.size();

  double start = now(), busy = 0, fail_t = 0;
  long launches = 0;
  Err e = {};
  while (now() - start < seconds) {
    double cycle = now();
    do {
      double t0 = now();
      launch(r, (int)launches, err);
      CK(cudaDeviceSynchronize());
      busy += now() - t0;
      launches++;
      u32 *target = r.test == "dram" ? r.buf : r.out;
      if (inject && launches == INJECT_AT) {
        size_t idx = hsh(r.seed, 0xB17) % r.n;
        u32 v, bit = hsh(r.seed, 0xB18) % 32;
        CK(cudaMemcpy(&v, target + idx, 4, cudaMemcpyDeviceToHost));
        v ^= 1u << bit;
        CK(cudaMemcpy(target + idx, &v, 4, cudaMemcpyHostToDevice));
      }
      if (r.test != "dram") {
        check_k<<<prop.multiProcessorCount * 4, 256>>>(r.out, r.ref, r.n, ref_n, err);
        CK(cudaGetLastError());
      }
      CK(cudaMemcpy(&e, err, sizeof(Err), cudaMemcpyDeviceToHost));
      if (e.count) { fail_t = now() - start; break; }
    } while (r.test == "pulse" && now() - cycle < period / 2000);
    if (e.count) break;
    if (r.test == "pulse") while (now() - cycle < period / 1000) {}  // spin: sleep is too coarse on Windows
  }
  double total = now() - start;

  printf("{\"test\":\"%s\",\"seed\":%u,\"gpu\":\"%s\",\"seconds\":%.3f,\"iterations\":%ld,", r.test.c_str(), r.seed, prop.name, total, launches);
  if (r.test == "pulse") printf("\"period_ms\":%g,", period);
  printf("\"work_per_s\":%.6g,\"unit\":\"%s\",\"result\":\"%s\",\"first_bad\":", busy > 0 ? r.work * launches / busy : 0.0, unit, e.count ? "fail" : "pass");
  if (!e.count) { printf("null}\n"); return 0; }
  printf("{\"launch\":%ld,\"index\":%llu,\"expected\":\"0x%08x\",\"actual\":\"0x%08x\",\"bad_count\":%u,\"bits\":[", launches, e.index, e.expected, e.actual, e.count);
  u32 x = e.expected ^ e.actual;
  for (int b = 0, first = 1; b < 32; b++)
    if (x >> b & 1) { printf(first ? "%d" : ",%d", b); first = 0; }
  printf("]}}\n");
  std::string extra = r.test == "pulse" ? " --period-ms " + std::to_string((int)period) : "";
  if (inject) extra += " --inject";
  printf("repro: ./gpu_tests --test %s --seed %u --seconds %d%s\n", r.test.c_str(), r.seed, (int)std::ceil(fail_t), extra.c_str());
  return 1;
}
