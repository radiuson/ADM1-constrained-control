#!/usr/bin/env python3
"""Neighbour search of the conventional reference: extend the PI and dual-loop PI
grids around the configurations on the envelope until no untested neighbour remains.

Uses evaluate()/make() from the public sweep_conventional_full.py unchanged
(same 7 benchmark scenarios, 60-day horizon, actuator limits, scoring).

  pi_ext   single-loop PI, full cross of Kc x tau_i below/above the gentlest
           archived pair, all 45 setpoints and 7 multipliers.  Pairs already
           in the archived grid are skipped.
  dual_ext dual-loop PI, union grid with smaller Kc, longer tau_i, smaller
           dead band and a smaller Km; configurations already in the archived
           2160-point grid are skipped.
  check    re-evaluate archived configurations and compare to stored records.

Rationale for the ranges: tau_i is extended up to and beyond the hydraulic
retention time at minimum feed (1836 m3 / 41 m3/d = 45 d), the upper bound
SIMC-type rules place on the integral time (tau_i <= process time constant).
Kc is extended downward because the gentlest archived pair is on the envelope.

  python3 sweep_ext.py pi_ext|dual_ext|check <outdir>     (resumable)
"""
import itertools, json, os, sys
from concurrent.futures import ProcessPoolExecutor
PUB = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PUB); sys.path.insert(0, PUB + '/scripts')
import sweep_conventional_full as S  # noqa: E402

PI_KC = [0.005, 0.01, 0.02, 0.03, 0.05]
PI_TI = [40.0, 60.0, 90.0, 120.0, 180.0]
DU_KC = [0.01, 0.02, 0.05, 0.1, 0.35, 1.0, 2.5]
DU_TI = [1.0, 3.0, 8.0, 20.0, 40.0, 60.0, 120.0]
DU_KM = [0.0001, 0.0005, 0.002, 0.008, 0.03]
DU_B = [0.0, 5.0, 15.0, 40.0, 90.0]


def grid(which):
    if which == 'pi_ext':
        old = set(S.PI_GAINS)
        pairs = [(k, t) for k in PI_KC for t in PI_TI if (k, t) not in old]
        return [('pi', sp, k, t, m) for sp in S.PI_SP for k, t in pairs
                for m in S.MULTS]
    if which == 'pi_ext2':
        # second ring: on the first extension the envelope's slow single-loop
        # points still used Kc=0.005 and tau_i=180 (the new edges), and only
        # multipliers 1.2 and 1.3; keep 1.1-1.3.
        old = set(S.PI_GAINS) | {(k, t) for k in PI_KC for t in PI_TI}
        kc = [0.001, 0.002] + PI_KC
        ti = PI_TI + [240.0, 360.0, 540.0]
        pairs = [(k, t) for k in kc for t in ti if (k, t) not in old]
        return [('pi', sp, k, t, m) for sp in S.PI_SP for k, t in pairs
                for m in (1.1, 1.2, 1.3)]
    if which == 'dual_ext2':
        # second ring, local: around every dual-loop point on the full
        # envelope after the first extension, add outward values for each
        # parameter that sits on an edge of the extended grid, and take the
        # product of the per-parameter options.
        import csv, re
        ax = {'sp': (S.DUAL_SP, [420, 460]), 'kc': (DU_KC, [0.002, 0.005]),
              'ti': (DU_TI, [240.0, 360.0]), 'km': (DU_KM, [0.06, 0.12]),
              'b': (DU_B, [150.0])}
        G = set()
        for r in csv.DictReader(open(os.path.join(os.path.dirname(
                os.path.abspath(__file__)), 'envelope_full_ext_ring1.csv'))):
            m = re.match(r'dual_sp([\d.]+)_Kc([\d.]+)_ti([\d.]+)_Km([\d.e-]+)_b([\d.]+)',
                         r['name'])
            if not m:
                continue
            cur = dict(zip(ax, map(float, m.groups())))
            opts = []
            for k, (vals, out) in ax.items():
                o = [cur[k]]
                lo_edge, hi_edge = cur[k] == min(vals), cur[k] == max(vals)
                o += [v for v in out if (hi_edge and v > cur[k]) or
                      (lo_edge and v < cur[k])]
                opts.append(o)
            for t in itertools.product(*opts):
                t = (int(t[0]),) + t[1:]
                G.add(('dual',) + t)
        old = set(itertools.product(S.DUAL_SP, DU_KC, DU_TI, DU_KM, DU_B))
        return sorted(g for g in G if g[1:] not in old)
    if which == 'ring3':
        # third ring, local, closing the open directions at their limits:
        # Kc=0 (feed rate held at its maximum, only the strength loop acts),
        # tau_i=1e9 (integral action off, P-only), Km=1 (strength loop
        # effectively bang-bang), plus wider dead band and setpoint.  Edges
        # are taken against every value evaluated so far.
        import csv, re, glob as gl
        here = os.path.dirname(os.path.abspath(__file__))
        recs = []
        for d in ('out_pi_ext', 'out_pi_ext2', 'out_dual_ext', 'out_dual_ext2'):
            recs += [json.load(open(f))['spec'] for f in gl.glob(f'{here}/{d}/*.json')]
        recs += [['dual'] + list(t) for t in itertools.product(
            S.DUAL_SP, S.DUAL_KC, S.DUAL_TI, S.DUAL_KM, S.DUAL_B)]
        recs += [['pi', sp, k, t, m] for sp in S.PI_SP for k, t in S.PI_GAINS
                 for m in S.MULTS]
        seen = {tuple(r) for r in recs}
        uni = {'dual': [sorted({r[i] for r in recs if r[0] == 'dual'}) for i in range(1, 6)],
               'pi': [sorted({r[i] for r in recs if r[0] == 'pi'}) for i in range(1, 5)]}
        uni['pi'][0] = sorted(set(uni['pi'][0]) | set(S.PI_SP))
        nxt = {'dual': [([], [460, 540]), ([0.0], []), ([], [1e9]),
                        ([], [0.25, 1.0]), ([], [250.0])],
               'pi': [([], []), ([0.0], []), ([], [1e9]), ([], [])]}
        G = set()
        for fn in ('envelope_full_ext_ring2.csv', 'envelope_static_ext_ring2.csv'):
            for r in csv.DictReader(open(f'{here}/{fn}')):
                n = r['name']
                m = re.match(r'dual_sp([\d.]+)_Kc([\d.]+)_ti([\d.e+]+)_Km([\d.e-]+)_b([\d.]+)$', n)
                k = 'dual'
                if not m:
                    m = re.match(r'pi_sp([\d.]+)_Kc([\d.]+)_ti([\d.e+]+)_m([\d.]+)$', n)
                    k = 'pi'
                if not m:
                    continue
                cur = list(map(float, m.groups()))
                opts = []
                for i, c in enumerate(cur):
                    o = [c]
                    lo, hi = nxt[k][i]
                    if c == min(uni[k][i]):
                        o += lo
                    if c == max(uni[k][i]):
                        o += hi
                    opts.append(o)
                for t in itertools.product(*opts):
                    t = (int(t[0]),) + t[1:]
                    G.add((k,) + t)
        return sorted(g for g in G if g not in seen and
                      (g[0] != 'pi' or g[3] != 0.0))   # pi with Kc=0 is constant feed, already swept
    if which.startswith('ring') and which != 'ring3':
        prev = 'ring' + str(int(which[4:]) - 1)
        # (a) the Kc=0 dual-loop family in full: feed rate held at its
        #     maximum, only the strength loop acts, so tau_i is irrelevant
        #     and the family is setpoint x Km x dead band;
        # (b) one-step neighbours, one parameter at a time, of every point on
        #     the ring-3 envelopes, against the union of evaluated values.
        import csv, re, glob as gl
        here = os.path.dirname(os.path.abspath(__file__))
        recs = []
        for d in ['out_pi_ext', 'out_pi_ext2', 'out_dual_ext', 'out_dual_ext2'] + \
                [f'out_ring{q}' for q in range(3, int(which[4:]))]:
            recs += [json.load(open(f))['spec'] for f in gl.glob(f'{here}/{d}/*.json')]
        recs += [['dual'] + list(t) for t in itertools.product(
            S.DUAL_SP, S.DUAL_KC, S.DUAL_TI, S.DUAL_KM, S.DUAL_B)]
        recs += [['pi', sp, k, t, m] for sp in S.PI_SP for k, t in S.PI_GAINS
                 for m in S.MULTS]
        seen = {tuple(r) for r in recs}
        uni = {'dual': [sorted({r[i] for r in recs if r[0] == 'dual'}) for i in range(1, 6)],
               'pi': [sorted({r[i] for r in recs if r[0] == 'pi'}) for i in range(1, 5)]}
        G = set()
        sp_all = sorted(set(S.DUAL_SP) | {420, 460, 540})
        for sp in sp_all:
            for km in uni['dual'][3]:
                for b in uni['dual'][4]:
                    G.add(('dual', sp, 0.0, 120.0, km, b))
        for fn in (f'envelope_full_ext_{prev}.csv', f'envelope_static_ext_{prev}.csv'):
            for r in csv.DictReader(open(f'{here}/{fn}')):
                n = r['name']
                m = re.match(r'dual_sp([\d.]+)_Kc([\d.]+)_ti([\d.e+]+)_Km([\d.e-]+)_b([\d.]+)$', n)
                k = 'dual'
                if not m:
                    m = re.match(r'pi_sp([\d.]+)_Kc([\d.]+)_ti([\d.e+]+)_m([\d.]+)$', n)
                    k = 'pi'
                if not m:
                    continue
                cur = list(map(float, m.groups()))
                for i, c in enumerate(cur):
                    vals = uni[k][i]
                    j = min(range(len(vals)), key=lambda q: abs(vals[q] - c))
                    for jj in (j - 1, j + 1):
                        if 0 <= jj < len(vals):
                            t = list(cur); t[i] = vals[jj]
                            G.add((k, int(t[0])) + tuple(t[1:]))
        out = []
        for g in sorted(G):
            if g in seen or (g[0] == 'pi' and g[2] == 0.0):
                continue
            if g[0] == 'pi' and g[4] > 1.3:
                continue
            out.append(g)
        return out
    if which == 'dual_ext':
        old = set(itertools.product(S.DUAL_SP, S.DUAL_KC, S.DUAL_TI,
                                    S.DUAL_KM, S.DUAL_B))
        return [('dual',) + t for t in itertools.product(
            S.DUAL_SP, DU_KC, DU_TI, DU_KM, DU_B) if t not in old]
    if which == 'check':
        return [('pi', 140, 0.03, 60.0, 1.3), ('pi', 300, 0.05, 40.0, 1.3),
                ('dual', 140, 1.0, 20.0, 0.008, 40.0),
                ('dual', 260, 0.05, 20.0, 0.008, 15.0)]
    raise SystemExit(which)


def main():
    which, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    G = grid(which)
    todo = [s for s in G if not os.path.exists(
        os.path.join(out, S.make(s).name + '.json'))]
    print(f'{which}: {len(G)} configurations, {len(todo)} to run', flush=True)
    done = 0
    with ProcessPoolExecutor(max_workers=int(os.environ.get('WORKERS', 22))) as ex:
        for rec in ex.map(S.evaluate, todo, chunksize=2):
            with open(os.path.join(out, rec['name'] + '.json'), 'w') as fh:
                json.dump(rec, fh)
            done += 1
            if done % 250 == 0:
                print(f'  {done}/{len(todo)}', flush=True)
    print(f'DONE {which} wrote {done} records to {out}', flush=True)


if __name__ == '__main__':
    main()
