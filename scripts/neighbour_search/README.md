# Neighbour search of the conventional reference

The conventional reference in the paper contains 28,617 configurations: 15,618
with fixed feed strength (15,289 single-loop PI, 210 constant feed, 119
rule-based) and 12,999 dual-loop PI.  It starts from the grids in
`../sweep_conventional_full.py` and is refined around the envelope: in each
round, every configuration on the full or fixed-strength envelope has each of
its parameters moved one step to the neighbouring value evaluated so far (and
past the edge of the evaluated range where the configuration sits on it).
Untested neighbours are evaluated, the envelopes are rebuilt, and the search
stops when a round leaves no untested neighbour.  Limiting cases are included
as parameter values: Kc = 0 (feed rate held at its maximum, strength loop only),
tau_i = 1e9 (proportional-only) and Km = 1.

All records produced by this search are already merged into
`paper_data/evbase/` (single-loop PI) and `results_dualloop/` (dual-loop PI),
so the analysis scripts in `scripts/` use the final reference directly.
`run_rounds.sh` documents the order of the rounds and can rerun them;
`envelope_*_ext_ring*.csv` are the envelopes each round started from.

| Step | Mode of `sweep_ext.py` |
|---|---|
| Wider PI gains and dual-loop grid | `pi_ext`, `dual_ext` |
| Edges of those grids | `pi_ext2`, `dual_ext2` |
| Neighbour rounds until none remain | `ring3`, `ring4`, ... (stops at `ring12`) |

The search evaluates on the seven benchmark scenarios with `evaluate()` from
`sweep_conventional_full.py`, unchanged.
