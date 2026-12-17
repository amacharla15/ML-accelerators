# Plots power, temperature and SM clock over time from one CSV written by run.py.
import csv, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def num(x):
    return float(x) if x not in ('', None) else None


def main(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows or 't' not in rows[0]:
        print('skip', path, '(not a time series)')
        return
    t = [float(r['t']) for r in rows]
    panels = [('power_w', 'power (W)'), ('temp_c', 'temperature (C)'), ('sm_mhz', 'SM clock (MHz)')]
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 7))
    for ax, (k, label) in zip(axes, panels):
        pts = [(a, num(r[k])) for a, r in zip(t, rows) if num(r[k]) is not None]
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], lw=1)
        else:
            ax.text(0.5, 0.5, 'sensor not supported', ha='center', transform=ax.transAxes)
        ax.set_ylabel(label)
    axes[-1].set_xlabel('time (s)')
    axes[0].set_title(path)
    out = path.rsplit('.', 1)[0] + '.png'
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    print('saved', out)


if __name__ == '__main__':
    main(sys.argv[1])
