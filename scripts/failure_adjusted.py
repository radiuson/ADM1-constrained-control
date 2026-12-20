#!/usr/bin/env python3
"""Failure-adjusted scoring: the sensitivity analysis of Appendix D.

The reported violation rate v is taken over the steps a run completed, so a
run that terminates early is scored on fewer steps than one that does not.
This script rescores every scheduled step: each step after an early
termination counts as a violation and contributes zero methane, giving the
fixed-horizon rate r_C and a mean methane flow over all 420 scheduled steps.

On the conventional side the adjustment needs the completed-step count, which
only the dual-loop records store; the other 330 evaluations keep their
completed-step values.  The stored methane mean is taken over completed
steps, so the zero-filled mean is that value times n / 420.

It prints
  * the conventional zero-violation count and best flow, and the envelope
    before and after the adjustment;
  * the median D of each reward-penalty family under both scorings;
  * the difference between the pooled on-policy and off-policy class medians,
    with 95 % intervals from the two resampling schemes of
    stratified_stats.py (the appendix reports the seeds-only interval);
  * for the early-terminating constrained runs, D at v and D at r_C with the
    methane flow still averaged over completed steps.

    python3 scripts/failure_adjusted.py
"""
from __future__ import annotations

import glob
import json
import os
import random
import statistics as st
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_tables as BT  # noqa: E402
import stratified_stats as SS  # noqa: E402

FULL = 7 * BT.EPISODE_STEPS
SEED = 20260919
B = 4000


def front(pts):
    """Non-dominated points of (rate, flow), as in build_tables.envelope."""
    E, best = [], -1.0
    for v, c in sorted(pts):
        if c > best:
            if E and E[-1][0] == v:
                E[-1] = (v, c)
            else:
                E.append((v, c))
            best = c
    return [a for a, _ in E], [b for _, b in E]


def counts(per_scenario):
    n = sum(s['steps'] for s in per_scenario.values())
    k = int(round(sum(s['steps'] * s['viol'] / 100.0
                      for s in per_scenario.values())))
    return n, k


def adjusted(rate, ch4, n):
    k = int(round(rate * n / 100))
    return 100.0 * (k + FULL - n) / FULL, ch4 * n / FULL


def scorer(xs, ys):
    def D(rate, ch4):
        if not (xs[0] <= rate <= xs[-1]):
            return None
        return ch4 - float(np.interp(rate, xs, ys))
    return D


def reward_runs():
    """The main reward-penalty design: build_tables' filter, one run a cell."""
    raw = defaultdict(list)
    for f in glob.glob(f'{BT.DATA}/evres/*.json'):
        d = json.load(open(f))
        if d.get('steps') != 150000 or '_h5_' in d.get('model', ''):
            continue
        if d.get('w') not in BT.WEIGHTS:
            continue
        a = (d.get('algo') or 'sac').lower()
        want = BT.CORRECTED.get(a)
        if want and not d.get('model', '').startswith(want):
            continue
        raw[a].append(d)
    out = {}
    for a, runs in raw.items():
        seen = {}
        for d in sorted(runs, key=lambda x: x.get('model', '')):
            seen.setdefault((d.get('w'), d.get('seed')), d)
        out[a] = list(seen.values())
    return out


def class_difference(G):
    on = [a for a in SS.REWARD_ON if G[a]]
    off = [a for a in SS.REWARD_OFF if G[a]]
    rng = random.Random(SEED)
    point = SS.class_median(G, on, rng, False) - SS.class_median(G, off, rng, False)
    full = sorted(SS.class_median(G, on, rng, True) - SS.class_median(G, off, rng, True)
                  for _ in range(B))
    seeds = sorted(SS.class_median_seedblock(G, on, rng, True)
                   - SS.class_median_seedblock(G, off, rng, True) for _ in range(B))
    lo, hi = int(.025 * B), int(.975 * B)
    return point, (full[lo], full[hi]), (seeds[lo], seeds[hi])


def main():
    conv, _ = BT.envelope()
    xs0, ys0 = front([(b['viol'], b['ch4']) for b in conv])
    pts, zero = [], []
    for b in conv:
        r, c = b['viol'], b['ch4']
        if 'steps' in b and b['steps'] < FULL:
            r, c = adjusted(r, c, b['steps'])
        pts.append((r, c))
        if r == 0:
            zero.append(c)
    xs1, ys1 = front(pts)
    D0, D1 = scorer(xs0, ys0), scorer(xs1, ys1)
    print(f'conventional: {len(zero)} zero-violation evaluations, best {max(zero):.2f} m3/d')
    print(f'envelope: {len(xs0)} points -> {len(xs1)} points')
    for v in sorted(set(xs0) - set(xs1)):
        print(f'  dropped point at {v:.2f} %')

    G0 = defaultdict(lambda: defaultdict(dict))
    G1 = defaultdict(lambda: defaultdict(dict))
    R = reward_runs()
    print('\nreward-penalty median D, m3/d (completed-step -> failure-adjusted)')
    for label, a, _ in BT.REWARD_ROWS:
        early = 0
        for d in R.get(a, []):
            n, _k = counts(d['per_scenario'])
            early += n < FULL
            r, c = adjusted(d['viol'], d['ch4'], n)
            v0, v1 = D0(d['viol'], d['ch4']), D1(r, c)
            if v0 is not None:
                G0[a][d['w']][d['seed']] = v0
            if v1 is not None:
                G1[a][d['w']][d['seed']] = v1
        m = [st.median(v for w in G[a].values() for v in w.values()) if G[a] else float('nan')
             for G in (G0, G1)]
        print(f'  {label:13s} {m[0]:+7.1f} -> {m[1]:+7.1f}   '
              f'{early} early-terminating runs')

    for name, G in (('completed-step', G0), ('failure-adjusted', G1)):
        p, f, s = class_difference(G)
        print(f'\nclass difference, {name}: {p:+.1f} m3/d  '
              f'full design [{f[0]:+.0f}, {f[1]:+.0f}]  seeds only [{s[0]:+.0f}, {s[1]:+.0f}]')

    print('\nearly-terminating constrained runs, D at v -> D at r_C '
          '(methane averaged over completed steps)')
    for f in sorted(glob.glob(f'{BT.DATA}/evcmdp/*.json')):
        d = json.load(open(f))
        n, _k = counts(d['per_scenario'])
        if n < FULL:
            rc, _ = adjusted(d['viol'], d['ch4'], n)
            a, b = D0(d['viol'], d['ch4']), D0(rc, d['ch4'])
            fmt = lambda x: 'unscored' if x is None else f'{x:+.0f}'
            print(f"  {d['algo']:8s} d={d['cost_limit']} seed {d['seed']}: "
                  f"v {d['viol']:.2f} % -> r_C {rc:.2f} %, D {fmt(a)} -> {fmt(b)}")


if __name__ == '__main__':
    main()
