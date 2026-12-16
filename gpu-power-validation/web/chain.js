// Shared by the page and the Node test: the integer chain in JavaScript and both WGSL shaders.
export const STEPS = 256;     // chain steps per invocation per dispatch
export const REF_N = 4096;    // invocation i starts from seed ^ (i % REF_N)
export const LAYERS = 240;    // draw test: layers per pass, each adds 1/255

export function mix(x) {
  x ^= x >>> 16; x = Math.imul(x, 0x7feb352d);
  x ^= x >>> 15; x = Math.imul(x, 0x846ca68b);
  x ^= x >>> 16;
  return x >>> 0;
}

export function chain(seed, i, steps) {
  let x = mix((seed ^ (i % REF_N)) >>> 0);
  for (let s = 0; s < steps; s++) x = mix((x + 0x9e3779b9) >>> 0);
  return x;
}

export function expected(seed, steps) {
  const r = new Uint32Array(REF_N);
  for (let i = 0; i < REF_N; i++) r[i] = chain(seed, i, steps);
  return r;
}

// u32 math in WGSL wraps on overflow, the same as Math.imul and >>> 0 in JavaScript
export const COMPUTE_WGSL = `
@group(0) @binding(0) var<storage, read_write> out: array<u32>;
@group(0) @binding(1) var<uniform> p: vec4u;  // seed, steps, ref_n, unused

fn mix(x0: u32) -> u32 {
  var x = x0;
  x ^= x >> 16u; x *= 0x7feb352du;
  x ^= x >> 15u; x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  var x = mix(p.x ^ (i % p.z));
  for (var s = 0u; s < p.y; s++) { x = mix(x + 0x9e3779b9u); }
  out[i] = x;
}`;

// one full-screen triangle; the fragment adds 1/255 to every channel through additive blending
export const DRAW_WGSL = `
@vertex
fn vs(@builtin(vertex_index) v: u32) -> @builtin(position) vec4f {
  let xy = vec2f(f32((v << 1u) & 2u), f32(v & 2u)) * 2.0 - 1.0;
  return vec4f(xy, 0.0, 1.0);
}

@fragment
fn fs() -> @location(0) vec4f { return vec4f(1.0 / 255.0); }`;
