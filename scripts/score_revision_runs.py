#!/usr/bin/env python3
"""Score the methane-only and hyperparameter-search runs against the conventional envelope.

    python3 scripts/export_figure_data.py figdata
    FIGDATA=figdata python3 scripts/score_revision_runs.py

Evaluation records are in paper_data/evrev/<group>/ (see training/revision_jobs.py).
D is defined only inside the envelope's violation range; the seed bootstrap keeps
all weights of a drawn seed (4000 draws)."""
import csv, glob, json, os, random, re, statistics as st, sys, collections
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'training'))
from revision_jobs import search_settings  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(os.path.dirname(HERE), 'paper_data', 'evrev')
FD = os.environ.get('FIGDATA', os.path.join(os.path.dirname(HERE), 'figdata'))
env = sorted((float(r['vfa_violation_rate']), float(r['methane_mean']))
             for r in csv.DictReader(open(f'{FD}/envelope_full.csv')))
XS = [a for a, _ in env]; YS = [b for _, b in env]


def D(d):
    if not (XS[0] <= d['viol'] <= XS[-1]):
        return None
    return d['ch4'] - float(np.interp(d['viol'], XS, YS))


def load(group):
    out = []
    for f in glob.glob(f'{ROOT}/{group}/*.json'):
        d = json.load(open(f))
        d['seed'] = int(re.search(r'seed(\d+)', f).group(1))
        d['wt'] = re.search(r'_(lw[0-9p]+)', f).group(1)
        d['algo'] = d['algo'].lower()
        d['D'] = D(d)
        out.append(d)
    return out


def seed_boot(runs, B=4000, rng=None):
    rng = rng or random.Random(20261222)
    by = collections.defaultdict(list)
    for r in runs:
        if r['D'] is not None:
            by[r['seed']].append(r['D'])
    seeds = sorted(by)
    if len(seeds) < 2:
        return None, None
    dr = []
    for _ in range(B):
        v = [x for s in (rng.choice(seeds) for _ in seeds) for x in by[s]]
        dr.append(st.median(v))
    dr.sort()
    return dr[int(.025 * B)], dr[int(.975 * B)]


def run_boot(vals, B=4000, rng=None):
    rng = rng or random.Random(20261223)
    dr = sorted(st.median([rng.choice(vals) for _ in vals]) for _ in range(B))
    return dr[int(.025 * B)], dr[int(.975 * B)]


def summary(name, runs):
    sc = [r['D'] for r in runs if r['D'] is not None]
    if not sc:
        print(f'{name}: no scored runs ({len(runs)} found)'); return None
    lo, hi = seed_boot(runs)
    above = sum(1 for x in sc if x > 0)
    print(f'{name}: runs {len(runs)} scored {len(sc)} median D {st.median(sc):+.0f} '
          f'[{lo if lo is None else round(lo):+}, {hi if hi is None else round(hi):+}] above {above}/{len(sc)} '
          f'median v {st.median(r["viol"] for r in runs):.1f} median CH4 {st.median(r["ch4"] for r in runs):.0f}')
    for w in ('lw0p5mo', 'lw1mo', 'lw2mo', 'lw5mo', 'lw0p5', 'lw1', 'lw2', 'lw5'):
        s = [r['D'] for r in runs if r['wt'] == w and r['D'] is not None]
        v = [r['viol'] for r in runs if r['wt'] == w]
        if v:
            print(f'    {w:8s} n={len(v):2d} median v {st.median(v):5.1f}  median D '
                  f'{st.median(s) if s else float("nan"):+.0f}')
    return st.median(sc)


print('== methane-only reward (C1)')
C1 = load('c1_mo')
for a in ('ppo', 'trpo'):
    summary(a.upper(), [r for r in C1 if r['algo'] == a])

for tag, grp, cfgf in (('PPO', 'c3_hp', 'c3_configs.json'), ('TRPO', 'c3t_hp', 'c3t_configs.json')):
    cfg = search_settings()[0 if tag == 'PPO' else 1]
    print(f'\n== random search {tag}')
    rows = []
    for i in range(len(cfg)):
        runs = load(f'{grp}{i:02d}')
        sc = [r['D'] for r in runs if r['D'] is not None]
        med = st.median(sc) if sc else None
        rows.append((i, len(runs), len(sc), med, sum(1 for x in sc if x > 0),
                     st.median(r['viol'] for r in runs) if runs else None, sc))
        print(f'  {i:2d} runs {len(runs)} scored {len(sc)} median D '
              f'{"--" if med is None else f"{med:+.0f}"}  above {rows[-1][4]}  '
              f'v {rows[-1][5]}  {cfg[i]}')
    ok = [r for r in rows if r[3] is not None]
    if ok:
        b = max(ok, key=lambda r: r[3])
        allsc = [x for r in ok for x in r[6]]
        # One seed per weight: the runs of a setting differ in weight, so no
        # across-seed interval is given here (see the confirm group instead).
        print(f'  highest-median setting {b[0] + 1} (1-based): median D {b[3]:+.0f} over {b[2]} runs; '
              f'all settings: {sum(1 for x in allsc if x > 0)}/{len(allsc)} runs above, '
              f'{sum(1 for r in ok if r[3] > 0)}/{len(ok)} settings with positive median')


# ---------------------------------------------------------------- all families
print('\n== methane-only reward, all reward-penalty families (vs original reward, same seeds)')
sys.path.insert(0, HERE)
from plot_ablations import _keep, DATA as PDATA
orig = collections.defaultdict(list)
for f in glob.glob(f'{PDATA}/evres/*.json'):
    d = json.load(open(f))
    if _keep(d, 150000):
        s = int(re.search(r'seed(\d+)', d['model']).group(1))
        orig[(d.get('algo') or 'sac').lower()].append((s, D(d)))
C4 = load('c4_mo_all')
allmo = C1 + C4
for a in ('ppo', 'trpo', 'a2c', 'recurrentppo', 'sac', 'tqc', 'ddpg', 'td3', 'crossq', 'ars'):
    runs = [r for r in allmo if r['algo'] == a]
    if not runs:
        print(f'{a:13s} no runs yet'); continue
    seeds = sorted({r['seed'] for r in runs})
    sc = [r['D'] for r in runs if r['D'] is not None]
    lo, hi = seed_boot(runs)
    o = [x for s, x in orig[a] if s in seeds and x is not None]
    print(f'{a:13s} n={len(runs):2d} seeds {seeds[0]}-{seeds[-1]} median D '
          f'{st.median(sc) if sc else float("nan"):+5.0f} [{lo if lo is None else round(lo)}, {hi if hi is None else round(hi)}] '
          f'above {sum(1 for x in sc if x > 0)}/{len(sc)}  | original reward same seeds '
          f'{st.median(o) if o else float("nan"):+5.0f} (n={len(o)})  median v {st.median(r["viol"] for r in runs):.1f}')
