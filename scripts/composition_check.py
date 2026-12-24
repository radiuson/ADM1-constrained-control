#!/usr/bin/env python3
"""Composition of the conventional reference.

Scores the reward-penalty runs against envelopes built from

  full      the static-multiplier families and dual-loop PI
  static    the static-multiplier families alone
  subsets   random subsets of `full` with as many configurations as `static`

and reports the family-median D of each.

    python3 scripts/composition_check.py
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import statistics as st
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from build_tables import DATA, DUAL, MULT_MAX, _mult, boot_by_seed  # noqa: E402
from plot_figures import load_reward  # noqa: E402

FAMS = ('ppo', 'trpo', 'a2c', 'recurrentppo', 'sac', 'tqc', 'ddpg', 'td3',
        'crossq', 'ars')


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


def scorer(B):
    xs, ys = front(B)

    def D(d):
        if not (xs[0] <= d['viol'] <= xs[-1]):
            return None
        return d['ch4'] - float(np.interp(d['viol'], xs, ys))
    return D, len(xs)


def med(runs, D):
    v = [x for x in (D(r) for r in runs) if x is not None]
    return (st.median(v) if v else float('nan')), len(v)


def load_static():
    B = [json.load(open(f)) for f in sorted(glob.glob(f'{DATA}/evbase/*.json'))]
    return [b for b in B if _mult(b) <= MULT_MAX]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--draws', type=int, default=200)
    ap.add_argument('--seed', type=int, default=20261110)
    a = ap.parse_args()

    S = load_static()
    Dl = [json.load(open(f)) for f in sorted(glob.glob(f'{DUAL}/*.json'))]
    F = S + Dl
    R = load_reward()
    Dfull, nf = scorer(F)
    Dstat, ns = scorer(S)
    print(f'static {len(S)} configs ({ns} envelope pts), '
          f'full {len(F)} configs ({nf} pts)')
    print('zero-violation best: full '
          f'{max(b["ch4"] for b in F if b["viol"] == 0):.0f}, static '
          f'{max(b["ch4"] for b in S if b["viol"] == 0):.0f}')
    rng = random.Random(20260919)
    print(f'{"family":<13}{"full":>7}{"static":>8}  CI(full)        CI(static)')
    for k in FAMS:
        runs = R.get(k, [])
        if not runs:
            continue
        mf, _ = med(runs, Dfull)
        ms, _ = med(runs, Dstat)
        cf = boot_by_seed(runs, Dfull, rng)
        cs = boot_by_seed(runs, Dstat, rng)
        print(f'{k:<13}{mf:>+7.0f}{ms:>+8.0f}  [{cf[0]:+.0f},{cf[1]:+.0f}]'
              f'      [{cs[0]:+.0f},{cs[1]:+.0f}]')

    rs = random.Random(a.seed)
    out = defaultdict(list)
    for _ in range(a.draws):
        D, _ = scorer(rs.sample(F, len(S)))
        for k in ('ppo', 'trpo'):
            out[k].append(med(R[k], D)[0])
    for k in ('ppo', 'trpo'):
        v = sorted(out[k])
        print(f'subsets {k}: median {st.median(v):+.0f}, 95% '
              f'[{v[int(.025 * len(v))]:+.0f},{v[int(.975 * len(v)) - 1]:+.0f}], '
              f'max {v[-1]:+.0f}, below zero {sum(x < 0 for x in v)}/{len(v)}')


if __name__ == '__main__':
    main()
