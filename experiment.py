import csv
from pathlib import Path
import numpy as np

OUT = Path('results')
CASES = ['uniform', 'rise', 'fall', 'retail']
LIMITS = [10, 30, 50]
SPLITS = ['train', 'validation', 'test']
METHODS = ['FCFS', 'Fixed', 'Adaptive', 'Frozen', 'Offline']


def data(case, split):
    i = SPLITS.index(split)
    if case == 'retail':
        values = np.loadtxt('orders.csv', delimiter=',', skiprows=1, usecols=1,
                            max_rows=[12000, 16000, 20000][i])
        return values[[0, 12000, 16000][i]:].reshape(-1, 100)
    seed = 42000 + 1000 * CASES.index(case) + [0, 300, 400][i]
    x = np.stack([np.random.default_rng(s).random(100)
                  for s in range(seed, seed + [300, 100, 100][i])])
    if case == 'uniform':
        return 100 + 900*x
    high = (np.arange(100) >= 50) == (case == 'rise')
    return 100 + 450*(x + high)


def run(x, b, start, step):
    used = np.zeros(len(x), dtype=int)
    tau = np.full(len(x), start, dtype=float)
    accepted = np.zeros_like(x, dtype=bool)
    thresholds = np.empty_like(x, dtype=float)
    for t, value in enumerate(x.T):
        thresholds[:, t] = np.where(used < b, tau, np.nan)
        take = (value >= tau) & (used < b)
        accepted[:, t] = take
        used += take
        tau = np.maximum(0, tau + step*(take - b/x.shape[1]))
    return accepted, thresholds


def oracle(x, b):
    mask = np.zeros_like(x, dtype=bool)
    np.put_along_axis(mask, x.argsort(axis=1)[:, -b:], True, axis=1)
    return mask


def tune(train, val, b):
    base = np.quantile(train, 1-b/100)
    scale = np.quantile(train, .9) - np.quantile(train, .1)
    fixed = [(q, 0.) for q in np.quantile(train, np.linspace(0, .98, 50))]
    adaptive = [(base, scale*k/100) for k in range(50)]

    def score(pair):
        return (val*run(val, b, *pair)[0]).sum(axis=1).mean()

    return [(0., 0.), max(fixed, key=score), max(adaptive, key=score), (base, 0.)]


def stats(x):
    m = x.mean()
    half = (2.023 if len(x) == 40 else 1.984 if len(x) == 100 else 1.97)*x.std(ddof=1)/np.sqrt(len(x))
    return [round(v, 5) for v in (m, m-half, m+half)]


def save(name, header, rows):
    with (OUT/name).open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header.split())
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    params = {}
    for case in CASES:
        train, val = data(case, 'train'), data(case, 'validation')
        for b in LIMITS:
            params[case, b] = tune(train, val, b)
    save('settings.csv', 'case B method start step',
         ([c, b, m, *pair] for (c, b), pairs in params.items()
          for m, pair in zip(METHODS, pairs)))
    rows, differences, paths = [], [], []
    for split in SPLITS:
        for (case, b), pairs in params.items():
            x = data(case, split)
            opt = oracle(x, b)
            best = (opt*x).sum(axis=1)
            rewards = {}
            for method, pair in zip(METHODS, pairs + [None]):
                a, tau = run(x, b, *pair) if pair else (opt, None)
                count = a.sum(axis=1)
                r = rewards[method] = (a*x).sum(axis=1)
                assert np.all(count <= b) and np.all(r <= best+1e-7)
                metrics = [r, 100*count/b, 100*np.maximum(count-b, 0)/b, 100*(1-r/best)]
                rows.append([split, case, b, method, len(x)] +
                            [v for metric in metrics for v in stats(metric)])
                if split == 'test':
                    means = (a*x).cumsum(axis=1).mean(axis=0), a.cumsum(axis=1).mean(axis=0)
                    for t, (money, used) in enumerate(zip(*means)):
                        active = tau[:, t] if pair else np.array([])
                        active = active[np.isfinite(active)]
                        paths.append([case, b, method, t+1, money, used,
                                      active.mean() if len(active) else '', len(active)])
            for ref in ['FCFS', 'Fixed', 'Frozen']:
                d = rewards['Adaptive'] - rewards[ref]
                differences.append([split, case, b, ref, *stats(d), np.median(d), (d>0).mean()])
    save('metrics.csv', 'split case B method n ' + ' '.join(
        k+s for k in ['reward','use','excess','gap'] for s in ['', '_lo', '_hi']), rows)
    save('paired.csv', 'split case B reference delta lo hi median win_rate', differences)
    save('paths_test.csv', 'case B method t revenue used threshold active', paths)
    from plots import plot
    plot()


if __name__ == '__main__':
    main()
