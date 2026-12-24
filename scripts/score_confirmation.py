#!/usr/bin/env python3
"""Seed confirmation: the PPO and TRPO search settings with the highest median D
(rows 3 and 12 of the supplement table) trained with seeds 52-61 at the four
penalty weights (training/revision_jobs.py, group confirm).

    python3 scripts/export_figure_data.py figdata
    FIGDATA=figdata python3 scripts/score_confirmation.py
  D against the full (28,617) and the
fixed-feed-strength (15,618) envelopes, same scoring rules as score_rev.py.
Seed-cluster bootstrap (a drawn seed keeps all its weights), 4000 draws."""
import csv, glob, json, os, random, re, statistics as st, sys, collections
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(os.path.dirname(HERE), 'paper_data', 'evrev')
FD = os.environ.get('FIGDATA', os.path.join(os.path.dirname(HERE), 'figdata'))


def envl(f):
    e = sorted((float(r['vfa_violation_rate']), float(r['methane_mean'])) for r in csv.DictReader(open(f)))
    return [a for a, _ in e], [b for _, b in e]


REFS = {'full': envl(f'{FD}/envelope_full.csv'), 'static': envl(f'{FD}/envelope_static.csv')}


def D(v, c, ref):
    xs, ys = REFS[ref]
    return None if not (xs[0] <= v <= xs[-1]) else c - float(np.interp(v, xs, ys))


def fa(d):
    ps = d['per_scenario'].values()
    n = sum(p['steps'] for p in ps); k = sum(p['viol'] * p['steps'] / 100 for p in ps)
    full = 60 * len(d['per_scenario'])
    return 100 * (k + full - n) / full, n, full


def load(group):
    out = []
    for f in sorted(glob.glob(f'{ROOT}/{group}/*.json')):
        d = json.load(open(f))
        fr, n, full = fa(d)
        out.append(dict(seed=int(re.search(r'seed(\d+)', f).group(1)), wt=re.search(r'_(lw[0-9p]+)_', f).group(1),
                        v=d['viol'], c=d['ch4'], fa=fr, term=int(n < full),
                        **{f'D_{r}': D(d['viol'], d['ch4'], r) for r in REFS},
                        **{f'Dfa_{r}': D(fr, d['ch4'], r) for r in REFS}))
    return out


def seed_boot(runs, key, B=4000):
    rng = random.Random(20261222)
    by = collections.defaultdict(list)
    for r in runs:
        if r[key] is not None:
            by[r['seed']].append(r[key])
    seeds = sorted(by)
    if len(seeds) < 2:
        return float('nan'), float('nan')
    dr = sorted(st.median([x for s in (rng.choice(seeds) for _ in seeds) for x in by[s]]) for _ in range(B))
    return dr[int(.025 * B)], dr[int(.975 * B)]


def report(name, runs, rows):
    print(f'\n{name}: {len(runs)} runs, seeds {sorted({r["seed"] for r in runs})}, terminated {sum(r["term"] for r in runs)}')
    for ref in REFS:
        for key in (f'D_{ref}', f'Dfa_{ref}'):
            sc = [r[key] for r in runs if r[key] is not None]
            if not sc:
                continue
            lo, hi = seed_boot(runs, key)
            print(f'  {key:10s} scored {len(sc):2d}/{len(runs)} median {st.median(sc):+6.1f} [{lo:+.0f}, {hi:+.0f}] '
                  f'above {sum(x > 0 for x in sc)}/{len(sc)}')
            rows.append(dict(group=name, key=key, n=len(runs), scored=len(sc), median=st.median(sc), lo=lo, hi=hi,
                             above=sum(x > 0 for x in sc)))
    for w in ('lw0p5', 'lw1', 'lw2', 'lw5'):
        H = [r for r in runs if r['wt'] == w]
        if H:
            s = [r['D_full'] for r in H if r['D_full'] is not None]
            print(f'    {w:6s} n={len(H):2d} median v {st.median(r["v"] for r in H):5.1f} CH4 {st.median(r["c"] for r in H):6.0f} '
                  f'D_full {st.median(s) if s else float("nan"):+6.0f} above {sum(x > 0 for x in s)}')


def main_setting(algo):
    out = []
    for r in csv.DictReader(open(f'{FD}/rl_original_runs.csv')):
        if r['dataset'] == 'main' and r['algorithm'] == algo:
            v, c, f = float(r['vfa_violation_rate']), float(r['methane_mean']), float(r['failure_adjusted_rate'])
            out.append(dict(seed=int(r['seed']), wt=f"lw{float(r['penalty_weight']):g}".replace('.', 'p'), v=v, c=c, fa=f,
                            term=int(r['terminated_early']), **{f'D_{x}': D(v, c, x) for x in REFS},
                            **{f'Dfa_{x}': D(f, c, x) for x in REFS}))
    return out


if __name__ == '__main__':
    rows, runs_out = [], []
    for name, g in (('PPO setting 3, seeds 52-61', 'e5_ppo_s3'), ('TRPO setting 12, seeds 52-61', 'e5_trpo_s12'),
                    ('PPO setting 3, search seed 42', 'c3_hp02'), ('TRPO setting 12, search seed 42', 'c3t_hp11')):
        R = load(g)
        if R:
            report(name, R, rows)
            if 'seeds 52' in name:
                runs_out += [dict(group=g, **r) for r in R]
    for a in ('PPO', 'TRPO'):
        report(f'{a} main setting, seeds 42-51', main_setting(a), rows)
    out = sys.argv[1] if len(sys.argv) > 1 else None
    for fn, L in ((out and os.path.join(out, 'confirm_summary.csv'), rows), (out and os.path.join(out, 'confirm_runs.csv'), runs_out)):
        if fn and L:
            os.makedirs(out, exist_ok=True)
            with open(fn, 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(L[0])); w.writeheader(); w.writerows(L)
