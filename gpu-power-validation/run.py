# Runs gpu_tests and samples NVML (power, temperature, clocks) while it runs.
import argparse, csv, json, os, subprocess, sys, threading, time

TESTS = ['fma', 'sram', 'dram', 'chase', 'tensor', 'pulse']
COLS = ['t', 'power_w', 'power_instant_w', 'temp_c', 'sm_mhz', 'mem_mhz', 'throttle']
SWEEP = [2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]


def safe(f):
    # an unsupported sensor (common on laptops) becomes None
    try:
        return f()
    except Exception:
        return None


def instant_power(nv, h):
    v = nv.nvmlDeviceGetFieldValues(h, [nv.NVML_FI_DEV_POWER_INSTANT])[0]
    if v.nvmlReturn != 0:
        return None
    return v.value.uiVal / 1000


def reasons(nv, h):
    f = getattr(nv, 'nvmlDeviceGetCurrentClocksEventReasons', None) or nv.nvmlDeviceGetCurrentClocksThrottleReasons
    return hex(f(h))


def read(nv, h):
    return {
        'power_w': safe(lambda: nv.nvmlDeviceGetPowerUsage(h) / 1000),
        'power_instant_w': safe(lambda: instant_power(nv, h)),
        'temp_c': safe(lambda: nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU)),
        'sm_mhz': safe(lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM)),
        'mem_mhz': safe(lambda: nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM)),
        'throttle': safe(lambda: reasons(nv, h)),
    }


def run_test(cmd, nv, h, every):
    rows = []
    stop = threading.Event()
    t0 = time.time()

    def sample():
        while not stop.is_set():
            row = read(nv, h)
            row['t'] = round(time.time() - t0, 4)
            rows.append(row)
            time.sleep(every)

    th = threading.Thread(target=sample)
    th.start()
    p = subprocess.run(cmd, capture_output=True, text=True)
    stop.set()
    th.join()
    res = None
    for line in p.stdout.splitlines():
        if line.startswith('{'):
            res = json.loads(line)
        if line.startswith('repro:') and res:
            res['repro'] = line[7:]
    if res is None:
        res = {'test': cmd[2], 'result': 'crash', 'returncode': p.returncode, 'output': (p.stdout + p.stderr)[-500:]}
    return res, rows


def save_csv(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)


def col(rows, k):
    return [r[k] for r in rows if r.get(k) is not None]


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))] if v else None


def changes(v):
    # how many times the reading moved to a new value
    return sum(1 for a, b in zip(v, v[1:]) if a != b)


def compare(cur, base, thr):
    flags = []
    for t, r in cur['tests'].items():
        if r.get('result') not in ('pass', 'skip'):
            flags.append(t + ': result ' + str(r.get('result')))
        b = base['tests'].get(t, {})
        if b.get('work_per_s') and r.get('work_per_s') is not None:
            drop = 1 - r['work_per_s'] / b['work_per_s']
            if drop > thr:
                flags.append(t + ': work per second dropped ' + str(round(drop * 100)) + '%')
    return flags


def sensor_check(a, nv, h, out):
    # step the load on and off (1 s on, 1 s off) and see how often each power field really changes
    res, rows = run_test([a.bin, '--test', 'pulse', '--seconds', '10', '--period-ms', '2000', '--seed', str(a.seed)], nv, h, 0.001)
    save_csv(os.path.join(out, 'sensor_check.csv'), rows)
    secs = rows[-1]['t'] - rows[0]['t'] if len(rows) > 1 else 0
    info = {'samples': len(rows), 'seconds': secs, 'test_result': res.get('result')}
    for k in ['power_w', 'power_instant_w']:
        v = col(rows, k)
        n = changes(v)
        info[k + '_changes'] = n
        info[k + '_update_ms'] = round(1000 * secs / n, 1) if n else None
    print('sensor check:', json.dumps(info))
    with open(os.path.join(out, 'sensor_check.json'), 'w') as f:
        json.dump(info, f, indent=1)
    # sweep the pulse period; use instant power when the GPU has it
    key = 'power_instant_w' if info['power_instant_w_changes'] else 'power_w'
    with open(os.path.join(out, 'sweep.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['period_ms', 'field', 'samples', 'power_p5_w', 'power_p95_w', 'swing_w', 'result'])
        for p in SWEEP:
            res, rows = run_test([a.bin, '--test', 'pulse', '--seconds', '8', '--period-ms', str(p), '--seed', str(a.seed)], nv, h, 0.001)
            v = col(rows, key)
            lo, hi = pct(v, 0.05), pct(v, 0.95)
            swing = round(hi - lo, 2) if v else None
            print('pulse', p, 'ms swing', swing, 'W', res.get('result'))
            w.writerow([p, key, len(v), lo, hi, swing, res.get('result')])


def main(argv=None, nv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--bin', default='./gpu_tests')
    ap.add_argument('--tests', default=','.join(TESTS))
    ap.add_argument('--seconds', type=float, default=60)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--period-ms', type=float, default=100)
    ap.add_argument('--every-ms', type=float, default=20)
    ap.add_argument('--out', default='results')
    ap.add_argument('--baseline')
    ap.add_argument('--threshold', type=float, default=0.10)
    ap.add_argument('--inject', action='store_true')
    ap.add_argument('--sensor-check', action='store_true')
    a = ap.parse_args(argv)
    if nv is None:
        import pynvml as nv
    nv.nvmlInit()
    h = nv.nvmlDeviceGetHandleByIndex(0)
    name = nv.nvmlDeviceGetName(h)
    name = name.decode() if isinstance(name, bytes) else name
    out = os.path.join(a.out, name.replace(' ', '_'))
    os.makedirs(out, exist_ok=True)

    if a.sensor_check:
        sensor_check(a, nv, h, out)
        return 0

    summary = {'gpu': name, 'tests': {}}
    for t in a.tests.split(','):
        cmd = [a.bin, '--test', t, '--seconds', str(a.seconds), '--seed', str(a.seed), '--period-ms', str(a.period_ms)]
        if a.inject:
            cmd.append('--inject')
        res, rows = run_test(cmd, nv, h, a.every_ms / 1000)
        save_csv(os.path.join(out, t + ('_inject' if a.inject else '') + '.csv'), rows)
        p = col(rows, 'power_w')
        res['avg_power_w'] = round(sum(p) / len(p), 1) if p else None
        res['max_temp_c'] = max(col(rows, 'temp_c'), default=None)
        res['min_sm_mhz'] = min(col(rows, 'sm_mhz'), default=None)
        print(t, res.get('result'), res.get('work_per_s'), res.get('unit'), res.get('repro', ''))
        summary['tests'][t] = res

    path = os.path.join(out, 'inject.json' if a.inject else 'summary.json')
    with open(path, 'w') as f:
        json.dump(summary, f, indent=1)
    print('saved', path)

    if a.inject:
        missed = [t for t, r in summary['tests'].items() if r.get('result') not in ('fail', 'skip')]
        print('inject: every test caught the flipped bit' if not missed else 'inject: NOT caught by ' + ','.join(missed))
        return 1 if missed else 0
    if a.baseline:
        with open(a.baseline) as f:
            flags = compare(summary, json.load(f), a.threshold)
        for x in flags:
            print('FLAG', x)
        return 1 if flags else 0
    return 0


if __name__ == '__main__':
    sys.exit(main())
