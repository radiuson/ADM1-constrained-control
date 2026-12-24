#!/usr/bin/env python3
"""Replay benchmark controllers and keep the daily gas record, for expressing
methane flow at 273.15 K and 1.01325 bar.

Conventional configurations use the loop of the public
sweep_conventional_full.evaluate(); learned policies use the loop of
evaluation/eval_sb3.py.  Both are copied here unchanged except that each
completed daily step also stores q_ch4, q_gas, p_gas (bar, absolute), the gas
temperature, VFA and the termination flag.  The stored record must reproduce
the archived methane mean and violation rate.

    python3 scripts/gas_basis_replay.py conv <workers>   # the 189 configurations on the two envelopes
    python3 scripts/gas_basis_replay.py rl <workers> [list.json]   # learned policies (default: the 16 PPO/TRPO runs)

Learned policies need the trained weights, which are not released; set ADM1_MODELS
to the directory the model paths in results_gas_basis/pilot.json are relative to.
"""
import gzip, json, os, re, sys
from concurrent.futures import ProcessPoolExecutor

PUB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RLROOT = os.environ.get('ADM1_MODELS', '.')
PILOT = os.path.join(PUB, 'results_gas_basis', 'pilot.json')
HERE = os.path.join(PUB, 'results_gas_basis')
sys.path.insert(0, PUB); sys.path.insert(0, PUB + '/scripts')
for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[v] = '1'
import numpy as np  # noqa: E402

SC = ['low_load', 'nominal', 'plant_load', 'high_load', 'peak_load', 'fog_surge', 'elevated_start']
MG = 1000 / 1.0667
VFA_SOFT = 0.320


def vfa(st):
    return sum(st[k] for k in ('S_va', 'S_bu', 'S_pro', 'S_ac'))


def rec(solver, s, k, te, tr):
    return [s, k, float(solver.q_ch4), float(solver.q_gas), float(solver.p_gas), float(solver.T_op),
            float(vfa(solver.state)), int(bool(te)), int(bool(tr))]


def spec_of(name):
    f = r'([0-9.e+-]+)'
    m = re.fullmatch(rf'pi_sp{f}_Kc{f}_ti{f}_m{f}', name)
    if m:
        sp, kc, ti, mm = map(float, m.groups())
        return ('pi', int(sp) if sp == int(sp) else sp, kc, ti, mm)
    m = re.fullmatch(rf'dual_sp{f}_Kc{f}_ti{f}_Km{f}_b{f}', name)
    if m:
        sp, kc, ti, km, b = map(float, m.groups())
        return ('dual', int(sp), kc, ti, km, b)
    m = re.fullmatch(rf'constant_q{f}_m{f}', name)
    if m:
        q, mm = map(float, m.groups())
        return ('const', int(q) if q == int(q) else q, mm)
    raise ValueError(name)


def conv_one(name):
    import sweep_conventional_full as S
    from env.adm1_gym_env_std import ADM1Env_Std as E
    spec = spec_of(name)
    ctrl = S.make(spec)
    assert ctrl.name == name, (ctrl.name, name)
    rows = []
    for s in SC:
        env = E(s, obs_mode='scada', step_size=1.0)
        env.reset(seed=7)
        ctrl.reset()
        q, m = S.Q_HI, (1.0 if spec[0] == 'dual' else 1.3)
        for k in range(60):
            st = env.solver.state
            q, m = ctrl.act(vfa(st) * MG, st['S_IC'], -np.log10(max(st['S_H_ion'], 1e-14)),
                            env.solver.q_ch4, q, m)
            _, _, te, tr, _ = env.step(np.array([q, m], dtype=np.float32))
            rows.append(rec(env.solver, s, k, te, tr))
            if te or tr:
                break
    return name, rows


def rl_one(model_rel):
    import torch; torch.set_num_threads(1)
    import stable_baselines3 as sb3, sb3_contrib as sbc
    from env.adm1_gym_env_std import ADM1Env_Std as E
    from env.normalized_wrapper import NormalizedADM1Env
    path = model_rel if model_rel.startswith('/') else os.path.join(RLROOT, model_rel)
    path = os.path.normpath(path)
    meta = json.load(open(os.path.join(os.path.dirname(path), 'run_meta.json')))
    algo = meta.get('algo', 'SAC').lower()
    MAP = {'sac': sb3.SAC, 'ppo': sb3.PPO, 'a2c': sb3.A2C, 'ddpg': sb3.DDPG, 'td3': sb3.TD3,
           'tqc': sbc.TQC, 'trpo': sbc.TRPO, 'crossq': sbc.CrossQ, 'ars': sbc.ARS}
    assert '_h5_' not in path and algo != 'recurrentppo'
    model = MAP[algo].load(path, device='cpu')
    rows = []
    for s in SC:
        env = NormalizedADM1Env(E(s, obs_mode='scada', step_size=1.0))
        obs, _ = env.reset(seed=7)
        base = env.env
        for k in range(200):
            act, _ = model.predict(obs, deterministic=True)
            obs, r, te, tr, _ = env.step(act)
            rows.append(rec(base.solver, s, k, te, tr))
            if te or tr:
                break
    return model_rel, rows


def main():
    mode, workers = sys.argv[1], int(sys.argv[2])
    P = json.load(open(PILOT))
    if mode == 'conv':
        jobs, fn = P['conventional_configurations'], conv_one
    else:
        jobs = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else [r['model_path'] for r in P['learned_runs']]
        fn = rl_one
    out = os.path.join(HERE, f'steps_{mode}' + (f'_{os.path.basename(sys.argv[3]).split(".")[0]}' if len(sys.argv) > 3 else '') + '.json.gz')
    res = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (k, rows) in enumerate(ex.map(fn, jobs), 1):
            res[k] = rows
            if i % 20 == 0:
                print(f'{i}/{len(jobs)}', flush=True)
    json.dump({'columns': ['scenario', 'step', 'q_ch4', 'q_gas', 'p_gas', 'T_gas', 'vfa', 'terminated', 'truncated'],
               'records': res}, gzip.open(out, 'wt'))
    print('wrote', out, len(res))


if __name__ == '__main__':
    main()
