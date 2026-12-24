#!/usr/bin/env python3
"""Shell commands for the reward-penalty training runs beyond the main campaign.

    python3 training/revision_jobs.py <outdir> [group ...]  > jobs.txt
    xargs -P 20 -d '\n' -I{} bash -c '{}' < jobs.txt

Groups (all 150 000 steps, full observation and action definitions of the main runs):
  methane_ppo_trpo  PPO and TRPO, methane-only reward, four weights, seeds 42-51
  methane_others    A2C, RecurrentPPO, SAC, TQC, DDPG, TD3, CrossQ, ARS, methane-only, seeds 42-46
  search_ppo        16 random PPO settings x four weights, seed 42
  search_trpo       16 random TRPO settings x four weights, seed 42
  confirm           selected search settings (PPO 3, TRPO 12; 1-based rows of the
                    supplement table), full reward, four weights, seeds 52-61
Each run is evaluated with evaluation/eval_sb3.py into <run>/eval_rev.json; the
records used in the paper are in paper_data/evrev/.
"""
import json, os, random, shlex, sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.environ.get('PY', sys.executable)
W = ['lw0p5', 'lw1', 'lw2', 'lw5']


def search_settings():
    rng = random.Random(20261221)
    ppo = []
    for _ in range(16):
        ppo.append({'ADM1_LR': f'{10 ** rng.uniform(-4, -3):.2e}',
                    'ADM1_NSTEPS': str(rng.choice([512, 1024, 2048, 4096])),
                    'ADM1_BATCH': str(rng.choice([64, 128, 256])),
                    'ADM1_EPOCHS': str(rng.choice([5, 10, 20])),
                    'ADM1_ENT': str(rng.choice([0.0, 0.001, 0.01])),
                    'ADM1_GAMMA': str(rng.choice([0.95, 0.99, 0.995])),
                    'ADM1_CLIP': str(rng.choice([0.1, 0.2, 0.3])),
                    'ADM1_ARCH': rng.choice(['64,64', '256,256', '400,300'])})
    rng = random.Random(20261222)
    trpo = []
    for _ in range(16):
        trpo.append({'ADM1_LR': f'{10 ** rng.uniform(-4, -3):.2e}',
                     'ADM1_NSTEPS': str(rng.choice([512, 1024, 2048, 4096])),
                     'ADM1_BATCH': str(rng.choice([64, 128, 256])),
                     'ADM1_GAMMA': str(rng.choice([0.95, 0.99, 0.995])),
                     'ADM1_ARCH': rng.choice(['64,64', '256,256', '400,300'])})
    return ppo, trpo


def job(out, tag, cfg, algo, seed, env=None):
    od = os.path.join(out, tag)
    run = f'{od}/sac_std_cur_{cfg}_seed{seed}_{algo}_norm_daily'
    log = f'{od}/{cfg}_{algo}_{seed}.log'
    e = ' '.join(f'{k}={v}' for k, v in (env or {}).items())
    return (f'mkdir -p {od} && cd {REPO} && PYTHONPATH={REPO} {e} {PY} training/train_sac_std_cur.py '
            f'--reward-config {cfg} --algo {algo} --seed {seed} --timesteps 150000 --output-dir {od} '
            f'--obs-mode scada --normalize --step-size 1.0 --verbose 0 > {log} 2>&1 && '
            f'{PY} evaluation/eval_sb3.py {run}/final_model.zip {run}/eval_rev.json >> {log} 2>&1')


def jobs(out, groups):
    ppo, trpo = search_settings()
    J = []
    if 'methane_ppo_trpo' in groups:
        J += [job(out, 'c1_mo', w + 'mo', a, s) for a in ('ppo', 'trpo') for w in W for s in range(42, 52)]
    if 'methane_others' in groups:
        flag = {'a2c': {'ADM1_ALIGN_NSTEPS': '1'}, 'crossq': {'ADM1_NATIVE_HP': '1'}}
        J += [job(out, 'c4_mo_all', w + 'mo', a, s, flag.get(a)) for w in W for s in range(42, 47)
              for a in ('tqc', 'sac', 'ddpg', 'td3', 'crossq', 'a2c', 'recurrentppo', 'ars')]
    if 'search_ppo' in groups:
        J += [job(out, f'c3_hp{i:02d}', w, 'ppo', 42, c) for i, c in enumerate(ppo) for w in W]
    if 'search_trpo' in groups:
        J += [job(out, f'c3t_hp{i:02d}', w, 'trpo', 42, c) for i, c in enumerate(trpo) for w in W]
    if 'confirm' in groups:
        J += [job(out, tag, w, a, s, c) for s in range(52, 62) for w in W
              for tag, a, c in (('e5_ppo_s3', 'ppo', ppo[2]), ('e5_trpo_s12', 'trpo', trpo[11]))]
    return J


if __name__ == '__main__':
    out = os.path.abspath(sys.argv[1])
    groups = sys.argv[2:] or ['methane_ppo_trpo', 'methane_others', 'search_ppo', 'search_trpo', 'confirm']
    print('\n'.join(jobs(out, groups)))
