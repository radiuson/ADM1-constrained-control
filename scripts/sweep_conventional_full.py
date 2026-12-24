#!/usr/bin/env python3
"""Evaluate conventional configurations on the benchmark suite, recording the
violation rate at several soft limits from the same trajectory.

Families and grids:

  static   single-loop PI, constant feed and rule-based, every combination of
           the tuning values in Table B.1 at feed-strength multipliers
           0.7, 0.8, ..., 1.3 (the actuator range)
  dense    dual-loop PI at setpoints 20-160 mg/L with a finer gain grid
  dual     the dual-loop grid of Table B.1

    python3 scripts/sweep_conventional_full.py static|dense|dual|check <outdir>

Each record carries ``viol`` at the benchmark soft limit (300 mg/L) and
``viol_<L>`` at each soft limit L in LIMITS_MG, so the same evaluation serves
the soft-limit sensitivity analysis.
"""
from __future__ import annotations

import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

SC = ['low_load', 'nominal', 'plant_load', 'high_load', 'peak_load',
      'fog_surge', 'elevated_start']
MG = 1000 / 1.0667                     # kg COD/m3 -> mg HAc-eq/L
VFA_SOFT = 0.320
VFA_HARD = 1.600
LIMITS_MG = (200, 250, 300, 350, 450)
Q_LO, Q_HI = 41.0, 159.0
MULTS = (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3)

PI_SP = ([20, 30, 40, 50, 60, 70] + list(range(75, 241, 5))
         + [250, 275, 300, 350, 400])
PI_GAINS = [(0.03, 60.0), (0.05, 40.0), (0.1, 20.0), (0.2, 12.0),
            (0.35, 8.0), (0.5, 5.0), (1.0, 3.0), (1.5, 2.5), (2.0, 2.0),
            (3.0, 2.0), (5.0, 1.0)]
CONST_Q = [41, 45, 50, 55, 58, 60, 62, 65, 66, 70, 72, 75, 78, 80, 84, 85,
           90, 92, 94, 95, 98, 100, 105, 110, 118, 125, 132, 140, 150, 159]
RULE_L = [100, 125, 150, 175, 185, 200, 210, 225, 235, 250, 260, 275, 285,
          300, 350, 400, 500]

DUAL_SP = [60, 100, 140, 180, 220, 260, 300, 340, 380]
DUAL_KC = [0.05, 0.1, 0.35, 1.0, 2.5]
DUAL_TI = [1.0, 3.0, 8.0, 20.0]
DUAL_KM = [0.0005, 0.002, 0.008, 0.03]
DUAL_B = [15.0, 40.0, 90.0]

DENSE_SP = [20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160]
DENSE_KC = [0.02, 0.05, 0.1, 0.2, 0.35, 0.6, 1.0]


def make(spec):
    from training.baselines import (ConstantFeed, DualLoopPI, PIFeed,
                                    RuleBased)
    k = spec[0]
    if k == 'pi':
        _, sp, kc, ti, m = spec
        c = PIFeed(sp, Q_LO, Q_HI, Kc=kc, tau_i=ti, mult=m)
        c.name = f'pi_sp{sp:g}_Kc{kc:g}_ti{ti:g}_m{m:g}'
    elif k == 'const':
        _, q, m = spec
        c = ConstantFeed(q, mult=m)
        c.name = f'constant_q{q:g}_m{m:g}'
    elif k == 'rule':
        _, lvl, m = spec
        c = RuleBased(lvl, Q_LO, Q_HI, mult=m)
    elif k == 'dual':
        _, sp, kc, ti, km, b = spec
        c = DualLoopPI(sp, Q_LO, Q_HI, Kc=kc, tau_i=ti, Km=km, band=b)
    else:
        raise ValueError(k)
    return c


def evaluate(spec):
    from env.adm1_gym_env_std import ADM1Env_Std as E
    ctrl = make(spec)
    V, C = [], []
    for s in SC:
        env = E(s, obs_mode='scada', step_size=1.0)
        env.reset(seed=7)
        ctrl.reset()
        q, m = Q_HI, (1.0 if spec[0] == 'dual' else 1.3)
        for _ in range(60):
            st = env.solver.state
            vfa = sum(st[k] for k in ('S_va', 'S_bu', 'S_pro', 'S_ac'))
            q, m = ctrl.act(vfa * MG, st['S_IC'],
                            -np.log10(max(st['S_H_ion'], 1e-14)),
                            env.solver.q_ch4, q, m)
            _, _, te, tr, _ = env.step(np.array([q, m], dtype=np.float32))
            st = env.solver.state
            V.append(sum(st[k] for k in ('S_va', 'S_bu', 'S_pro', 'S_ac')))
            C.append(env.solver.q_ch4)
            if te or tr:
                break
    V, C = np.array(V), np.array(C)
    rec = {'name': ctrl.name, 'kind': spec[0], 'spec': list(spec),
           'viol': float(100 * np.mean(V > VFA_SOFT)),
           'viol_hard': float(100 * np.mean(V > VFA_HARD)),
           'ch4': float(C.mean()),
           'vfa_med': float(np.median(V) * MG),
           'vfa_max': float(V.max() * MG),
           'steps': int(len(V))}
    for L in LIMITS_MG:
        rec[f'viol_{L}'] = float(100 * np.mean(V * MG > L))
    return rec


def grid(which):
    if which == 'static':
        g = [('pi', sp, kc, ti, m) for sp in PI_SP for kc, ti in PI_GAINS
             for m in MULTS]
        g += [('const', q, m) for q in CONST_Q for m in MULTS]
        g += [('rule', lv, m) for lv in RULE_L for m in MULTS]
        return g
    if which == 'dual':
        return [('dual',) + t for t in itertools.product(
            DUAL_SP, DUAL_KC, DUAL_TI, DUAL_KM, DUAL_B)]
    if which == 'dense':
        return [('dual',) + t for t in itertools.product(
            DENSE_SP, DENSE_KC, DUAL_TI, DUAL_KM, DUAL_B)]
    if which == 'check':
        return [('const', 140, 1.3), ('rule', 100, 1.3), ('const', 41, 1.3),
                ('dual', 180, 0.35, 3.0, 0.002, 40.0)]
    raise SystemExit(f'unknown grid {which}')


def main():
    which, out = sys.argv[1], sys.argv[2]
    workers = int(os.environ.get('WORKERS', '20'))
    os.makedirs(out, exist_ok=True)
    G = grid(which)
    todo = [s for s in G if not os.path.exists(
        os.path.join(out, make(s).name + '.json'))]
    print(f'{which}: {len(G)} configurations, {len(todo)} to run', flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for rec in ex.map(evaluate, todo, chunksize=2):
            with open(os.path.join(out, rec['name'] + '.json'), 'w') as fh:
                json.dump(rec, fh)
            done += 1
            if done % 250 == 0:
                print(f'  {done}/{len(todo)}', flush=True)
    print(f'wrote {done} records to {out}', flush=True)


if __name__ == '__main__':
    main()
