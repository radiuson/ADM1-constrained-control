#!/usr/bin/env python3
"""Gas-basis check: current (operating p_gas, 308.15 K) vs common-basis (273.15 K, 1.01325 bar)
methane flow; pilot envelopes from the replayed configurations only."""
import csv, gzip, json, os, statistics as st, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, 'results_gas_basis')
FD = os.environ.get('FIGDATA', os.path.join(ROOT, 'figdata'))   # export_figure_data.py output
P = json.load(open(os.path.join(R, 'pilot.json')))
T0, P0 = 273.15, 1.01325


def metrics(rows):
    a = np.array([r[2:7] for r in rows], float)
    q, qg, p, T, v = a.T
    q0 = q * (p / P0) * (T0 / T)
    return dict(n=len(a), viol=100 * np.mean(v > 0.320), ch4=q.mean(), ch4_0=q0.mean(),
                pmin=p.min(), pmax=p.max(), pmean=p.mean(), term=sum(r[7] for r in rows))


def envelope(pts):
    E, best = [], -1e9
    for v, c, n in sorted(pts, key=lambda x: (x[0], -x[1])):
        if c > best:
            if E and E[-1][0] == v:
                E[-1] = (v, c, n)
            else:
                E.append((v, c, n))
            best = c
    return E


def D(v, c, E):
    xs = [e[0] for e in E]; ys = [e[1] for e in E]
    return None if not (xs[0] <= v <= xs[-1]) else c - float(np.interp(v, xs, ys))


conv = json.load(gzip.open(os.path.join(R, 'steps_conv.json.gz'), 'rt'))['records']
rl = json.load(gzip.open(os.path.join(R, 'steps_rl.json.gz'), 'rt'))['records']
arch = {r['name']: r for r in csv.DictReader(open(os.path.join(FD, 'conventional_runs.csv')))}
C = {n: metrics(r) for n, r in conv.items()}
err = max(max(abs(C[n]['ch4'] - float(arch[n]['methane_mean'])), abs(C[n]['viol'] - float(arch[n]['vfa_violation_rate']))) for n in C)
print(f'conventional replay vs archive: {len(C)} configs, max |diff| {err:.2e}; terminated {sum(c["term"] > 0 for c in C.values())}')
L = {}
for r in P['learned_runs']:
    m = metrics(rl[r['model_path']]); m.update(alg=r['algorithm'], seed=r['seed'], w=r['penalty_weight'])
    m['err'] = max(abs(m['ch4'] - float(r['methane_mean'])), abs(m['viol'] - float(r['vfa_violation_rate'])))
    L[r['model_path']] = m
print(f'learned replay vs archive: {len(L)} runs, max |diff| {max(m["err"] for m in L.values()):.2e}')
allm = list(C.values()) + list(L.values())
print(f'p_gas range over all steps {min(m["pmin"] for m in allm):.4f}-{max(m["pmax"] for m in allm):.4f} bar; '
      f'controller-mean p_gas {min(m["pmean"] for m in allm):.4f}-{max(m["pmean"] for m in allm):.4f}')
rat = [m['ch4_0'] / m['ch4'] for m in allm]
print(f'ratio common/current per controller {min(rat):.5f}-{max(rat):.5f} (temperature factor alone {T0/308.15:.5f})')
full = {r['name'] for r in arch.values() if r['on_full_envelope'] == '1'}
stat = {n for n in C if arch[n]['static_reference'] == '1'}
out = {}
for ref, names in (('full', set(C)), ('static', stat)):
    Ec = envelope([(C[n]['viol'], C[n]['ch4'], n) for n in names])
    E0 = envelope([(C[n]['viol'], C[n]['ch4_0'], n) for n in names])
    same = [e[2] for e in Ec] == [e[2] for e in E0]
    print(f'\n{ref} pilot ({len(names)} configs): current-basis envelope {len(Ec)} pts, common-basis {len(E0)} pts, '
          f'same members {same}; dropped {sorted(set(e[2] for e in Ec) - set(e[2] for e in E0))[:6]} added {sorted(set(e[2] for e in E0) - set(e[2] for e in Ec))[:6]}')
    print(f'  E(0) {Ec[0][1]:.1f} -> {E0[0][1]:.1f}')
    for k, m in sorted(L.items(), key=lambda x: (x[1]['alg'], x[1]['w'], x[1]['seed'])):
        dc, d0 = D(m['viol'], m['ch4'], Ec), D(m['viol'], m['ch4_0'], E0)
        m[f'D_{ref}'], m[f'D0_{ref}'] = dc, d0
    for a in ('PPO', 'TRPO'):
        H = [m for m in L.values() if m['alg'] == a and m[f'D_{ref}'] is not None]
        dc = [m[f'D_{ref}'] for m in H]; d0 = [m[f'D0_{ref}'] for m in H]
        flips = sum((x > 0) != (y > 0) for x, y in zip(dc, d0))
        print(f'  {a:4s} n={len(H)} median D current {st.median(dc):+6.1f} | common {st.median(d0):+6.1f} '
              f'(current x T-factor {st.median(dc)*T0/308.15:+6.1f}) | above {sum(x>0 for x in dc)} -> {sum(x>0 for x in d0)} | sign flips {flips} '
              f'| max |D0 - 0.886 D| {max(abs(y - x*T0/308.15) for x, y in zip(dc, d0)):.1f}')
print('\nper run (full pilot):')
for m in sorted(L.values(), key=lambda x: (x['alg'], float(x['w']), x['seed'])):
    print(f"  {m['alg']:4s} w{m['w']:>4} s{m['seed']} viol {m['viol']:5.1f} p̄ {m['pmean']:.4f} CH4 {m['ch4']:7.1f} -> {m['ch4_0']:7.1f}  "
          f"D {m['D_full'] if m['D_full'] is None else round(m['D_full'],1)} -> {m['D0_full'] if m['D0_full'] is None else round(m['D0_full'],1)}")
json.dump({'conv': C, 'rl': L}, open(os.path.join(R, 'metrics.json'), 'w'), indent=0)
