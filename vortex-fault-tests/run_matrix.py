# For every bug: apply the patch to Vortex, rebuild the RTL simulator, run every test, revert.
# Writes results/matrix.json, results/matrix.md and one trimmed log per run in results/logs/.
import glob, json, os, shutil, signal, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
VX = os.environ.get('VORTEX_DIR', os.path.expanduser('~/vortex'))
BUILD = os.path.join(VX, 'build')
CONFIGS = '-DVX_CFG_FPU_TYPE_STD'  # the RTL FPU; the default rtlsim FPU is a C++ model behind DPI
MY_TESTS = sorted(os.path.basename(d) for d in glob.glob(os.path.join(HERE, 'tests', '*')))
TESTS = MY_TESTS + ['basic', 'arith']
TIMEOUT = int(os.environ.get('TIMEOUT', '300'))
OUT = os.path.join(HERE, 'results')


def sh(cmd, timeout=None, cwd=BUILD):
    # own process group, so a hung simulator can be killed with everything it started
    env = dict(os.environ, CONFIGS=CONFIGS)
    p = subprocess.Popen(cmd, shell=True, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True, errors='replace', start_new_session=True)
    try:
        out, _ = p.communicate(timeout=timeout)
        return p.returncode, out, False
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, signal.SIGKILL)
        out, _ = p.communicate()
        return None, out, True


def install_tests():
    # Vortex builds an app from tests/regression/<name> in the source and build trees
    for t in MY_TESTS:
        src = os.path.join(VX, 'tests', 'regression', t)
        if not os.path.islink(src):
            os.symlink(os.path.join(HERE, 'tests', t), src)
        dst = os.path.join(BUILD, 'tests', 'regression', t)
        os.makedirs(dst, exist_ok=True)
        shutil.copy(os.path.join(HERE, 'tests', t, 'Makefile'), dst)


def run_test(t):
    t0 = time.time()
    code, out, hung = sh('./ci/blackbox.sh --driver=rtlsim --app=' + t, timeout=TIMEOUT)
    secs = round(time.time() - t0, 1)
    if hung:
        return 'hang', out, secs
    return ('pass' if code == 0 and 'PASSED' in out else 'fail'), out, secs


def save_log(name, out):
    lines = out.splitlines()
    keep = [l for l in lines if not l.startswith(('g++', 'ccache', 'MAKEFLAGS', 'make[', '/root/tools'))]
    with open(os.path.join(OUT, 'logs', name + '.log'), 'w') as f:
        f.write('\n'.join(keep[-40:]) + '\n')


def table(res, bugs):
    head = '| bug | ' + ' | '.join(TESTS) + ' | caught by |'
    rows = [head, '|' + '---|' * (len(TESTS) + 2)]
    for b in bugs:
        r = res[b]
        if r == 'build failed':
            rows.append('| ' + b + ' | ' + ' | '.join(['build failed'] * len(TESTS)) + ' | - |')
            continue
        cells = ['caught (' + r[t] + ')' if r[t] != 'pass' else 'missed' for t in TESTS]
        n = sum(r[t] != 'pass' for t in TESTS)
        rows.append('| ' + b + ' | ' + ' | '.join(cells) + ' | ' + str(n) + ' of ' + str(len(TESTS)) + ' |')
    return '\n'.join(rows) + '\n'


def main():
    if subprocess.run(['git', 'diff', '--quiet', '--', 'hw'], cwd=VX).returncode != 0:
        sys.exit('Vortex hw/ has local changes; run "git checkout -- hw" in ' + VX + ' first')
    os.makedirs(os.path.join(OUT, 'logs'), exist_ok=True)
    install_tests()
    bugs = sorted(os.path.basename(p)[:-6] for p in glob.glob(os.path.join(HERE, 'bugs', '*.patch')))
    if len(sys.argv) > 1:
        bugs = [b for b in bugs if b in sys.argv[1:]]

    print('baseline: no bug applied')
    base = {}
    for t in TESTS:
        r, out, secs = run_test(t)
        base[t] = r
        save_log('none__' + t, out)
        print(' ', t, r, secs, 's')
    if any(r != 'pass' for r in base.values()):
        sys.exit('a test fails with no bug applied; fix that before trusting the matrix')

    res = {}
    for b in bugs:
        patch = os.path.join(HERE, 'bugs', b + '.patch')
        subprocess.run(['git', 'apply', patch], cwd=VX, check=True)
        try:
            print(b)
            lib = os.path.join(BUILD, 'sw', 'runtime', 'librtlsim.so')
            old = os.path.getmtime(lib)
            code, out, _ = sh('make -C tests/regression/arith runtime-rtlsim')
            if code == 0 and os.path.getmtime(lib) == old:
                sys.exit('simulator was not rebuilt after applying ' + b)
            if code != 0:
                res[b] = 'build failed'
                save_log(b + '__build', out)
                print('  build failed')
                continue
            res[b] = {}
            for t in TESTS:
                r, out, secs = run_test(t)
                res[b][t] = r
                save_log(b + '__' + t, out)
                print(' ', t, r, secs, 's')
        finally:
            subprocess.run(['git', 'apply', '-R', patch], cwd=VX, check=True)

    sh('make -C tests/regression/arith runtime-rtlsim')  # leave the simulator built from clean RTL
    with open(os.path.join(OUT, 'matrix.json'), 'w') as f:
        json.dump({'tests': TESTS, 'configs': CONFIGS, 'baseline': base, 'bugs': res}, f, indent=1)
    md = table(res, bugs)
    with open(os.path.join(OUT, 'matrix.md'), 'w') as f:
        f.write(md)
    print(md)


if __name__ == '__main__':
    main()
