# Tests that run without a GPU: the CPU reference in gpu_tests.cu, and run.py with fakes.
import json, os, struct, subprocess, sys
from fractions import Fraction
import pytest
import run

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(HERE, 'gpu_tests')
M = 0xffffffff


def mix(x):
    x ^= x >> 16; x = (x * 0x7feb352d) & M
    x ^= x >> 15; x = (x * 0x846ca68b) & M
    x ^= x >> 16
    return x


def hsh(a, b):
    return mix(a ^ mix(b))


def rotl(x, k):
    return ((x << k) | (x >> (32 - k))) & M


def bits(f):
    return struct.unpack('<I', struct.pack('<f', f))[0]


def flt(u):
    return struct.unpack('<f', struct.pack('<I', u))[0]


def fma32(a, b, c):
    # exact a*b+c, then the nearest float32 (ties to even); checks the neighbours to avoid double rounding
    q = Fraction(a) * Fraction(b) + Fraction(c)
    u = bits(float(q))
    return flt(min([u - 1, u, u + 1], key=lambda v: (abs(Fraction(flt(v)) - q), v & 1)))


def cpu_ref(test):
    if not os.path.exists(BIN):
        pytest.skip('build gpu_tests first')
    out = subprocess.run([BIN, '--test', test, '--seed', '1', '--cpu-ref'], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def test_fma_ref():
    r = cpu_ref('fma')
    assert r['n'] == 2048
    c = flt(bits(-1.99))
    for i in range(4):
        x, total = (hsh(1, i) >> 8) / 8388608.0 - 1.0, 0
        for _ in range(4096):
            x = fma32(x, x, c)
            total = (total + bits(x)) & M
        assert bits(x) == r['ref'][i] and total == r['ref'][4 + i]


def test_sram_ref():
    r = cpu_ref('sram')
    n = 4096
    a = [hsh(1, i) for i in range(n)]
    b = [0] * n
    for k in range(128):
        src, dst = (b, a) if k & 1 else (a, b)
        for i in range(n):
            dst[i] = rotl(src[(i + 1 + k) & (n - 1)], k % 31 + 1) ^ ((i * 0x9E3779B9 + k) & M)
    assert a[:8] == r['ref']


def test_chase_ref():
    r = cpu_ref('chase')
    n = 1 << 16
    nx = list(range(n))
    for i in range(n - 1, 0, -1):
        j = hsh(1 ^ 0xC, i) % i
        nx[i], nx[j] = nx[j], nx[i]
    # Sattolo gives one cycle through every slot
    p, seen = 0, 0
    while True:
        p = nx[p]; seen += 1
        if p == 0:
            break
    assert seen == n
    want = []
    for t in range(8):
        p = hsh(1, t) % n
        for _ in range(8192):
            p = nx[p]
        want.append(p)
    assert want == r['ref']


def test_tensor_ref():
    r = cpu_ref('tensor')
    A = [[hsh(1 ^ 0xA, rr * 16 + c) % 5 - 2 for c in range(16)] for rr in range(16)]
    B = [[hsh(1 ^ 0xB, k * 8 + n) % 5 - 2 for n in range(8)] for k in range(16)]
    want = []
    for j in range(2):  # lane 0, accumulators 0 and 1
        for i in range(4):
            row, col = 8 * (i >> 1), i & 1
            want.append(bits(2048.0 * sum(A[row][k] * B[k][col] for k in range(16))))
    assert want == r['ref']


FAKE_BIN = '''#!/usr/bin/env python3
import json, sys
a = sys.argv
t = a[a.index('--test') + 1]
if '--inject' in a or t == 'dram':
    print(json.dumps({"test": t, "seed": 1, "iterations": 3, "work_per_s": 50.0, "unit": "x/s", "result": "fail",
                      "first_bad": {"launch": 3, "index": 7, "expected": "0x0", "actual": "0x10", "bits": [4]}}))
    print("repro: ./gpu_tests --test " + t + " --seed 1 --seconds 1 --inject")
    sys.exit(1)
print(json.dumps({"test": t, "seed": 1, "iterations": 10, "work_per_s": 100.0, "unit": "x/s", "result": "pass", "first_bad": None}))
'''


class FakeErr(Exception):
    pass


class FakeNV:
    NVML_TEMPERATURE_GPU = 0
    NVML_CLOCK_SM = 1
    NVML_CLOCK_MEM = 2
    NVML_FI_DEV_POWER_INSTANT = 186

    def nvmlInit(self): pass
    def nvmlDeviceGetHandleByIndex(self, i): return 'h'
    def nvmlDeviceGetName(self, h): return b'Fake GPU 1'
    def nvmlDeviceGetPowerUsage(self, h): return 70500
    def nvmlDeviceGetTemperature(self, h, k): return 61
    def nvmlDeviceGetClockInfo(self, h, k): return 1500 if k == 1 else 5000
    def nvmlDeviceGetCurrentClocksEventReasons(self, h): return 4
    def nvmlDeviceGetFieldValues(self, h, ids): raise FakeErr('not supported')  # like many laptop GPUs


def fake_bin(tmp_path):
    p = tmp_path / 'fake_gpu_tests'
    p.write_text(FAKE_BIN.replace('/usr/bin/env python3', sys.executable))
    p.chmod(0o755)
    return str(p)


def test_run_saves_csv_and_summary(tmp_path):
    b = fake_bin(tmp_path)
    rc = run.main(['--bin', b, '--tests', 'fma,sram', '--seconds', '1', '--out', str(tmp_path / 'res')], nv=FakeNV())
    assert rc == 0
    d = tmp_path / 'res' / 'Fake_GPU_1'
    rows = (d / 'fma.csv').read_text().splitlines()
    assert rows[0].split(',') == run.COLS
    first = dict(zip(run.COLS, rows[1].split(',')))
    assert first['power_w'] == '70.5' and first['power_instant_w'] == '' and first['throttle'] == '0x4'
    s = json.loads((d / 'summary.json').read_text())
    assert s['tests']['sram']['result'] == 'pass' and s['tests']['fma']['avg_power_w'] == 70.5


def test_baseline_flags_fail_and_slowdown(tmp_path):
    b = fake_bin(tmp_path)
    base = tmp_path / 'base.json'
    base.write_text(json.dumps({'tests': {'fma': {'work_per_s': 200.0}, 'dram': {'work_per_s': 50.0}}}))
    rc = run.main(['--bin', b, '--tests', 'fma,dram', '--seconds', '1', '--out', str(tmp_path / 'res'),
                   '--baseline', str(base), '--threshold', '0.2'], nv=FakeNV())
    assert rc == 1
    s = json.loads((tmp_path / 'res' / 'Fake_GPU_1' / 'summary.json').read_text())
    flags = run.compare(s, json.loads(base.read_text()), 0.2)
    assert flags == ['fma: work per second dropped 50%', 'dram: result fail']


def test_inject_mode(tmp_path):
    b = fake_bin(tmp_path)
    rc = run.main(['--bin', b, '--tests', 'fma', '--inject', '--out', str(tmp_path / 'res')], nv=FakeNV())
    s = json.loads((tmp_path / 'res' / 'Fake_GPU_1' / 'inject.json').read_text())
    assert rc == 0 and s['tests']['fma']['repro'].endswith('--inject')


def test_changes_and_pct():
    assert run.changes([1, 1, 2, 2, 2, 3]) == 2
    assert run.pct([5, 1, 3], 0.5) == 3
