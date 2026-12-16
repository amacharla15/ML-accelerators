// node --test chain.test.mjs : checks the JavaScript chain against a slow BigInt version
import test from 'node:test';
import assert from 'node:assert';
import { mix, chain, expected, REF_N } from './chain.js';

const M = 0xffffffffn;
function mixBig(x) {
  x ^= x >> 16n; x = (x * 0x7feb352dn) & M;
  x ^= x >> 15n; x = (x * 0x846ca68bn) & M;
  x ^= x >> 16n;
  return x;
}
function chainBig(seed, i, steps) {
  let x = mixBig(BigInt((seed ^ (i % REF_N)) >>> 0));
  for (let s = 0; s < steps; s++) x = mixBig((x + 0x9e3779b9n) & M);
  return Number(x);
}

test('mix matches BigInt and the CUDA/Python hash', () => {
  for (const x of [0, 1, 0x7fffffff, 0x80000000, 0xffffffff, 123456789]) assert.strictEqual(mix(x), Number(mixBig(BigInt(x))));
  assert.strictEqual(mix(1), 1753845952);  // same value as mix(1) in test_local.py
});

test('chain matches BigInt', () => {
  for (const i of [0, 1, 4095, 4096, 65535]) assert.strictEqual(chain(1, i, 256), chainBig(1, i, 256));
});

test('expected repeats every REF_N invocations', () => {
  const r = expected(1, 16);
  assert.strictEqual(r.length, REF_N);
  assert.strictEqual(r[5], chain(1, 5 + REF_N, 16));
});
