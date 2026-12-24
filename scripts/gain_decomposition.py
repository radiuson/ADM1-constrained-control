#!/usr/bin/env python3
"""Where the methane gain of a learned controller over a conventional
baseline comes from.

For a learned run r at violation rate v_r and a conventional baseline b at
v_b, with E the conventional envelope,

    q_r - q_b = [E(v_r) - E(v_b)] + [E(v_b) - q_b] + [q_r - E(v_r)]
              =   trade-off        + baseline gap   +  D_r

The first term is the methane the envelope itself gains between the two
violation rates, the second how far the baseline lies below the envelope, and
the third the run's difference from the envelope.  Only runs inside the
envelope's support are decomposed.

    python3 scripts/gain_decomposition.py

The baselines are named configurations of the static-multiplier sweep, and
every conventional configuration in turn for the pairwise summary.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from build_tables import DATA, DUAL, MULT_MAX, _mult  # noqa: E402
from plot_figures import load_cmdp, load_reward  # noqa: E402

FAMS = ('ppo', 'trpo', 'a2c', 'recurrentppo', 'sac', 'tqc', 'ddpg', 'td3',
        'crossq', 'ars')
STATIC = os.path.join(DATA, 'evbase')

# Fixed single configurations of the kind learned controllers are usually
# compared with: a PI loop regulating VFA at the soft limit, constant feed in
# the middle of the actuator range, both at nominal feed strength, and the
# conventional configuration with the highest methane flow at zero violations.
BASELINES = {
    'PI at the soft limit': 'pi_sp300_Kc0.1_ti20_m1',
    'PI at the soft limit, m=1.3': 'pi_sp300_Kc0.1_ti20_m1.3',
    'Constant feed 100 m3/d': 'constant_q100_m1',
}


def front(B):
    pts = sorted((b['viol'], b['ch4']) for b in B)
    E, best = [], -1.0
    for v, c in pts:
        if c > best:
            if E and E[-1][0] == v:
                E[-1] = (v, c)
            else:
                E.append((v, c))
            best = c
    return np.array([e[0] for e in E]), np.array([e[1] for e in E])


def reference():
    S = [json.load(open(f)) for f in sorted(glob.glob(f'{STATIC}/*.json'))]
    S = [b for b in S if _mult(b) <= MULT_MAX]
    return S + [json.load(open(f)) for f in sorted(glob.glob(f'{DUAL}/*.json'))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tex', default=None)
    a = ap.parse_args()

    B = reference()
    xs, ys = front(B)
    env = lambda v: float(np.interp(v, xs, ys))  # noqa: E731
    inside = lambda r: xs[0] <= r['viol'] <= xs[-1]  # noqa: E731
    R = load_reward()
    C = load_cmdp()
    groups = {k: R[k] for k in FAMS if R.get(k)}
    groups['all reward-penalty'] = [r for k in FAMS for r in R.get(k, [])]
    groups['all constrained'] = [r for v in C.values() for r in v]

    stat = {json.load(open(f))['name']: json.load(open(f))
            for f in glob.glob(f'{STATIC}/*.json')}
    base = {k: stat[n] for k, n in BASELINES.items() if n in stat}
    z = max((b for b in B if b['viol'] == 0), key=lambda b: b['ch4'])
    base['Best zero-violation configuration'] = z
    print(f'reference: {len(B)} configurations, {len(xs)} envelope points')
    for k, b in base.items():
        print(f'  {k:<36} {b["name"]:<32} q={b["ch4"]:.0f} v={b["viol"]:.2f} '
              f'gap={env(b["viol"]) - b["ch4"]:.0f}')

    # Means, so that the three components add up to the gain exactly.
    rows = []
    for bk, b in base.items():
        print(f'\nBaseline: {bk}')
        print(f'{"group":<20}{"n":>5}{"gain":>7}{"trade":>7}{"gap":>6}'
              f'{"D":>6}{"wins":>9}')
        gap = env(b['viol']) - b['ch4']
        for g, runs in groups.items():
            rs = [r for r in runs if inside(r)]
            gain = np.mean([r['ch4'] - b['ch4'] for r in rs])
            trade = np.mean([env(r['viol']) for r in rs]) - env(b['viol'])
            D = np.mean([r['ch4'] - env(r['viol']) for r in rs])
            wins = sum(r['ch4'] > b['ch4'] for r in rs)
            assert abs(gain - (trade + gap + D)) < 1e-6
            print(f'{g:<20}{len(rs):>5}{gain:>+7.0f}{trade:>+7.0f}{gap:>+6.0f}'
                  f'{D:>+6.0f}{wins:>5}/{len(rs)}')
            rows.append((bk, b, g, len(rs), gain, trade, gap, D, wins))
    if a.tex:
        lab = {'ppo': 'PPO', 'trpo': 'TRPO',
               'all reward-penalty': 'All reward-penalty',
               'all constrained': 'All constrained'}
        out = []
        for bk, b, g, n, gain, trade, gap, D, wins in rows:
            if g not in lab:
                continue
            out.append(f'{bk} & {lab[g]} & ${gain:+.0f}$ & ${trade:+.0f}$ & '
                       f'${gap:+.0f}$ & ${D:+.0f}$ & {wins}/{n} \\\\')
        open(a.tex, 'w').write('\n'.join(out) + '\n')

    # Every conventional configuration as the baseline in turn.
    cv = np.array([b['viol'] for b in B])
    cc = np.array([b['ch4'] for b in B])
    print('\nPairwise, every conventional configuration as baseline')
    print(f'{"group":<20}{"P(more CH4)":>12}{"of which more viol":>20}'
          f'{"P(dominates)":>14}')
    for g, runs in groups.items():
        w = mv = dom = n = 0
        for r in runs:
            more = r['ch4'] > cc
            w += more.sum()
            mv += (more & (r['viol'] > cv)).sum()
            dom += (more & (r['viol'] <= cv)).sum()
            n += len(cc)
        print(f'{g:<20}{w / n:>12.2f}{mv / max(w, 1):>20.2f}{dom / n:>14.3f}')


if __name__ == '__main__':
    main()
