#!/usr/bin/env python3
"""Envelopes after each round of the neighbour search, and PPO/TRPO D against them.

References
  full_orig    evbase (mult<=1.3) + results_dualloop        (5954, paper)
  static_orig  evbase (mult<=1.3)                            (3794, paper)
  full_ext     full_orig + out_pi_ext + out_dual_ext
  static_ext   static_orig + out_pi_ext
Statistics follow build_tables: D = q - interp(E, v) inside support, median,
seed bootstrap 4000 draws.  Each family uses Random(20260919) afresh.
Also: Table 1 mean decomposition (gain_decomposition.py) with the original
baselines and with the updated best zero-violation configuration.
"""
import glob, json, os, random, statistics as st, sys, csv
import numpy as np
PUB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PUB + '/scripts')
import build_tables as BT                      # noqa: E402
from plot_figures import load_reward          # noqa: E402

def load(pattern, static_filter=False):
    B = [json.load(open(f)) for f in sorted(glob.glob(pattern))]
    return [b for b in B if BT._mult(b) <= BT.MULT_MAX] if static_filter else B

EVB = load(f'{BT.DATA}/evbase/*.json', True)
DUA = load(f'{BT.DUAL}/*.json')
RING = [b for f in sorted(glob.glob(f'{HERE}/out_ring*/*.json')) for b in [json.load(open(f))]]
PIX = load(f'{HERE}/out_pi_ext/*.json') + load(f'{HERE}/out_pi_ext2/*.json') + [b for b in RING if b['kind'] == 'pi']
DUX = load(f'{HERE}/out_dual_ext/*.json') + load(f'{HERE}/out_dual_ext2/*.json') + [b for b in RING if b['kind'] == 'dual']
REFS = {'full_orig': EVB + DUA, 'static_orig': EVB,
        'full_ext': EVB + DUA + PIX + DUX, 'static_ext': EVB + PIX}

def front(B):
    E, best = [], -1.0
    for v, c, n in sorted((b['viol'], b['ch4'], b['name']) for b in B):
        if c > best:
            if E and E[-1][0] == v: E[-1] = (v, c, n)
            else: E.append((v, c, n))
            best = c
    return E

R = load_reward()
FAMS = [('PPO', 'ppo'), ('TRPO', 'trpo')]
print(f'pi_ext {len(PIX)}  dual_ext {len(DUX)}')
out = {}
for rk, B in REFS.items():
    E = front(B); xs = [e[0] for e in E]; ys = [e[1] for e in E]
    def D(r, xs=xs, ys=ys):
        if not (xs[0] <= r['viol'] <= xs[-1]): return None
        return r['ch4'] - float(np.interp(r['viol'], xs, ys))
    z = max(c for v, c, _ in E if v == 0)
    zn = [n for v, c, n in E if v == 0][0]
    print(f'\n{rk}: {len(B)} configs, {len(E)} pts, {xs[0]:.1f}-{xs[-1]:.1f}%, '
          f'E(0)={z:.1f} [{zn}]')
    for lab, k in FAMS:
        runs = R[k]; ds = [x for x in map(D, runs) if x is not None]
        lo, hi = BT.boot_by_seed(runs, D, random.Random(20260919))
        out[(rk, lab)] = {r['model']: D(r) for r in runs}
        print(f'  {lab:5s} runs {len(runs)} scored {len(ds)} median {st.median(ds):+.1f} '
              f'[{lo:+.1f},{hi:+.1f}] above {sum(v > 0 for v in ds)}/{len(ds)}')
    with open(f'{HERE}/envelope_{rk}.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['vfa_violation_rate', 'methane_mean', 'name'])
        w.writerows(E)

# common scorable sample: runs scored under both orig and ext of each kind
print('\ncommon scorable sample')
for kind in ('full', 'static'):
    for lab, k in FAMS:
        a, b = out[(f'{kind}_orig', lab)], out[(f'{kind}_ext', lab)]
        keys = [m for m in a if a[m] is not None and b[m] is not None]
        runs = [r for r in R[k] if r['model'] in keys]
        for tag, dd in (('orig', a), ('ext', b)):
            f = lambda r, dd=dd: dd[r['model']]
            lo, hi = BT.boot_by_seed(runs, f, random.Random(20260919))
            print(f'  {kind:6s} {lab:5s} {tag:4s} n={len(runs)} median '
                  f'{st.median([dd[m] for m in keys]):+.1f} [{lo:+.1f},{hi:+.1f}]')
        ch = [b[m] - a[m] for m in keys]
        print(f'         shift ext-orig: median {st.median(ch):+.1f}, max {min(ch):+.1f}')

# ---- where the envelope rose ------------------------------------------------
print('\nenvelope rise (ext - orig) on a 0.1-pp grid')
for kind in ('full', 'static'):
    Eo, Ee = front(REFS[f'{kind}_orig']), front(REFS[f'{kind}_ext'])
    g = np.arange(0, min(Eo[-1][0], Ee[-1][0]), 0.1)
    d = np.interp(g, [e[0] for e in Ee], [e[1] for e in Ee]) - \
        np.interp(g, [e[0] for e in Eo], [e[1] for e in Eo])
    new = [e for e in Ee if e[2] not in {x[2] for x in Eo}]
    print(f'  {kind}: max rise {d.max():.1f} at {g[d.argmax()]:.1f}%, mean rise '
          f'{d.mean():.2f}, rise>5 over {100*np.mean(d>5):.0f}% of grid; '
          f'{len(new)} new points')
    for v, c, n in new:
        print(f'     {v:6.2f}% {c:7.1f} {n}')

# ---- Table 1 decomposition (means) -----------------------------------------
from plot_figures import load_cmdp   # noqa: E402
C = load_cmdp()
GR = {'PPO': R['ppo'], 'TRPO': R['trpo'],
      'All reward-penalty': [r for k in ('ppo','trpo','a2c','recurrentppo','sac',
                             'tqc','ddpg','td3','crossq','ars') for r in R.get(k, [])],
      'All constrained': [r for v in C.values() for r in v]}
stat = {b['name']: b for b in EVB}
BASE = [('PI at the soft limit', stat['pi_sp300_Kc0.1_ti20_m1']),
        ('PI at the soft limit, m=1.3', stat['pi_sp300_Kc0.1_ti20_m1.3']),
        ('Constant feed 100 m3/d', stat['constant_q100_m1'])]
print('\nTable 1 decomposition (means over runs inside support)')
for kind in ('full_orig', 'full_ext'):
    B = REFS[kind]; E = front(B)
    xs = np.array([e[0] for e in E]); ys = np.array([e[1] for e in E])
    env = lambda v: float(np.interp(v, xs, ys))
    z = max((b for b in B if b['viol'] == 0), key=lambda b: b['ch4'])
    bases = BASE + [('Best zero-violation (' + z['name'] + ')', z)]
    print(f' reference {kind}')
    for bk, b in bases:
        gap = env(b['viol']) - b['ch4']
        for g, runs in GR.items():
            rs = [r for r in runs if xs[0] <= r['viol'] <= xs[-1]]
            gain = np.mean([r['ch4'] - b['ch4'] for r in rs])
            trade = np.mean([env(r['viol']) for r in rs]) - env(b['viol'])
            Dm = np.mean([r['ch4'] - env(r['viol']) for r in rs])
            print(f'   {bk[:40]:40s} {g:19s} n={len(rs):3d} gain {gain:+6.0f} '
                  f'trade {trade:+5.0f} gap {gap:+5.0f} D {Dm:+5.0f}')
