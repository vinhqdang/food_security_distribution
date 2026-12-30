# Food distribution in a flood by truck and drone

This folder holds the code and stored results for a separate study of food distribution in a flood. Villages are cut off
when roads close as the water rises, and a depot decides each period which villages receive a truck, a drone or nothing,
with limited trucks, drones and food. `MODEL.md` gives the model, the proofs, the plans and the results. This work is
separate from the food-bank papers in the rest of the repository.

## Folders

- `MODEL.md`: the study, in order: problem, model, method, experiments, and the results of each experiment.
- `src/`: scripts (`run*.py`, `prop1.py`, `fleet.py --check`) and the library modules they import.
- `results/`: stored outputs (`.txt`, `.csv`) and `large_parts/` (per-path costs as `.npz`, per-case summaries as `.json`).
- `data/`: public data sources, `estimates.txt` with the estimated values, and `fetch.py` and `estimate.py` that
  reproduce them. The experiments do not read these files; their parameters are written in `src/run_data_cases.py`.

## Setup

Tested with Python 3.13.18, numpy 2.5.5, scipy 1.18.1 and numba 0.68.1.

- `numpy` and `scipy`: used by the model, the price computations and the experiments.
- `numba`: imported only by `src/fleet.py` (the fleet look-ahead policy and its checks).
- Standard library only otherwise (`argparse`, `csv`, `json`, `multiprocessing`, `tempfile`, `itertools`, ...).
- `pandas` and `openpyxl`: needed only by `data/estimate.py`, which also downloads river data. Not needed for the results.

The repository `requirements.txt` lists these packages (`numba>=0.68.0` was added for this folder).

Processes: most scripts use four processes by default. `run.py`, `run_large_checks.py`, `rerun_converged.py` and
`run_data_followup.py` use four without an option. `run_risk_rules.py` and `run_reserve_rules.py` default to two. The
scripts `run_lookahead.py`, `prop1.py`, `fleet.py --check` and `run_diagnosis.py` (default) use one.

Run all commands from `src/`.

## Scripts

Seeds: `SEED = 20260` (defined in `run_large.py` and `run.py`). "Path seed" is the seed of the random numbers that
generate the paths of the run; "tuning" paths are used only to choose charges or prices.

| Script | What it does | Writes | Needs earlier files | Path seed | Run time |
|---|---|---|---|---|---|
| `run.py` | Checks of the single-village model, the bound and the marginal laws; tiny exact instances; seven settings with eight policies on 10,000 paths | `results/first_run.csv`, `results/first_run.txt` | nothing | 20260 | not recorded |
| `prop1.py` | Numerical checks of Proposition 1 (MODEL.md section 4) | nothing (prints) | nothing | fixed in the check functions: 11, 5, 9 | not recorded |
| `run_large.py` | Eight cases (n = 10 and 20 with base, trucks2, food2, strong) and seven policies on 500 paths with common random numbers; `--report` assembles the tables | `results/large_parts/<case>.npz` and `.json`; with `--report`: `results/large_run.csv`, `results/large_run.txt` | nothing | 20260 | per case, `large_parts/<case>.json` field `seconds`: 7,858 to 22,689 s (up to four cases in parallel) |
| `run_large_checks.py` | Checks of `large.py`: joint choice against enumeration, tiny instances against exact values, base case with n = 3 | `results/large_checks.txt` | nothing | fixed in the checks: 5 (joint choice), 3 (tiny instances), 20260 (base case) | not recorded |
| `rerun_converged.py` | Recomputes two cells with extra fallback steps for prices that did not converge: n20_food2 with `reprice_static`, n10_strong with `reprice_no_loss` | `results/large_retry.txt`, `large_parts/<case>_<mode>_retry.npz` | `large_parts/<case>.npz` (`run_large.py`) | 20260 (500 paths) | not recorded |
| `run_lookahead.py` | Look-ahead rules: expected hunger of this period and the next h = 1, 2 or 5 periods, with true or static beliefs and ties to the smaller or larger load; (h = 1, smaller) must reproduce the myopic costs exactly (asserted) | `results/large_lookahead.txt`, `results/large_lookahead.csv` | `large_parts/<case>.npz` for all eight cases | 20260 (same 500 paths) | not recorded |
| `run_risk_rules.py` | Rules A and B: option costs plus charges for a truck cut off next period, a lost drone and the food load; charges tuned on 500 paths, tested on the 500 `run_large` paths; runs its checks first unless `--skip-checks` (2 s) | `results/risk_rules.txt`, `risk_rules.csv`, `risk_rules_tuning.csv`, `large_parts/<case>_risk_rules.npz` | `large_parts/<case>.npz` | tuning 20261 (SEED + 1); test 20260 | per case in `risk_rules.txt`: 98 to 472 s |
| `run_reserve_rules.py` | Rule C: rule B with a finer food-charge grid and a food reserve; tuned on 500 paths, tested once on the 500 `run_large` paths | `results/reserve_rules.txt`, `reserve_rules_tuning.csv`, `large_parts/<case>_reserve_rule.npz` | `results/risk_rules_tuning.csv`; `large_parts/<case>.npz` | tuning 20261; test 20260 | not recorded |
| `run_urgent_rule.py` | Rule D (urgent villages first): tuned on 500 paths; tested on 2,000 new paths against fixed prices, and on the 500 `run_large` paths against the stored re-priced costs | `results/urgent_rule.txt`, `urgent_rule.csv`, `urgent_rule_tuning.csv`, `large_parts/<case>_urgent_rule.npz` | `large_parts/<case>.npz` | tuning 20261; test 20262; 20260 | not recorded |
| `run_data_cases.py` | Five parameter variants (data, data_slow, data_fast, data_calm, data_few) for n = 10 and 20, from the public-data estimates; rule D tuned on 500 paths and tested on 2,000 new paths | `results/data_cases.txt`, `data_cases.csv`, `data_cases_tuning.csv`, `large_parts/<case>_data_cases.npz` | nothing | tuning 20261; test 20263 | per case, `data_cases.csv` field `seconds`: 204 to 312 s (n = 10), 530 to 848 s (n = 20) |
| `run_data_followup.py` | Post hoc follow-up on the same test paths: fixed prices with roads planned as permanent; rule D's first move, then fixed prices | `results/data_followup.txt` | `results/data_cases.csv`; `large_parts/<case>_data_cases.npz` (all cases but data_few) | 20263 | not recorded |
| `run_fleet.py` | `FleetPolicy` (`fleet.py`) against fixed prices, rule D and a fleet-blind version on new paths: 2,000 paths for n = 10, 1,000 for n = 20; ten cases. Needs `--work` (scratch folder outside the repository) | `results/fleet.txt`, `results/fleet.csv`, `large_parts/<case>_fleet.npz` | `results/data_cases.csv` (rule D, data cases); `results/urgent_rule.csv` (rule D, base cases) | 20266 (SEED + 6); futures seed 7 | not recorded (elapsed time printed only) |
| `run_fleet_followup.py` | Post hoc checks of the fleet look-ahead: futures seed 8 instead of 7; first period only; later periods only; trucks sent in period 0 for seeds 7 to 10 | `results/fleet_followup.txt` | `large_parts/<case>_fleet.npz` | 20266 | not recorded |
| `run_fleet_size.py` | Does a smaller fleet gain more? n = 10 with M = 2, 3, 5, 7 trucks in five series (20 cases); rule D tuned again per case. Needs `--work` | `results/fleet_size.txt`, `fleet_size.csv`, `fleet_size_tuning.csv`, `large_parts/<case>_fleet_size.npz` | `results/data_cases.csv` (used to check that M = 3 gives the same rule D) | tuning 20261; paths 20267 (SEED + 7); bootstrap seed [20260, 9] | not recorded (elapsed time printed only) |
| `run_tie_break.py` | Post hoc tie-break check of fixed prices: epsilon 0, 0.02, -0.02 and 0.1 added to each option's cut-off probability, on all 30 cases of `run_fleet` and `run_fleet_size`. Needs `--work` | `results/tie_break.txt`, `tie_break.csv`, `large_parts/<name>_tie_break.npz` | `large_parts/<case>_fleet.npz` and `<case>_fleet_size.npz` (epsilon 0 must reproduce the stored fixed-price costs, asserted) | 20266 (fleet cases); 20267 (fleet_size cases) | not recorded |
| `run_tie_cases.py` | Are such ties common, and does breaking them toward safety help? 112 cases: n = 10, four variants, six new village mixes and the reference mix, M = 2 to 5. Needs `--work` | `results/tie_cases.txt`, `tie_cases.csv`, `tie_cases_tuning.csv`, `large_parts/tie_cases.npz` | `results/data_cases.csv` (reference case) | tuning 20261; paths 20268 (SEED + 8) | not recorded |
| `run_confirm.py` | Confirmation with exact prices: plain, safe, risky and mixed tie-breaks, rule D and the look-ahead on 118 cases. Needs `--work` | `results/confirm.txt`, `confirm.csv`, `large_parts/confirm.npz` | rule D parameters: `results/data_cases.csv`, `urgent_rule.csv`, `fleet_size_tuning.csv` | paths 20269 (SEED + 9) | 6,504 s in all |
| `run_open_points.py` | Proportional against safe and mixed tie-breaks; prices with and without vehicle loss once ties are settled; lower bounds of the 118 cases. Needs `--work`; `--prices <work folder of run_confirm.py>` reuses its exact prices | `results/open_points.txt`, `open_points.csv`, `large_parts/open_points.npz` | nothing in `results/` | paths 20270 (SEED + 10) | 2,427 s in all with `--prices` |
| `run_revision.py` | Runs R1 to R5 and R7 of `REVISION.md` with the engine `revision.py`; `--report` writes the tests, `--pack` the costs of every path. Needs `--work` and `--prices` (work folder of `run_confirm.py`) | `results/revision.txt`, `revision.csv`, `large_parts/revision.npz` |
| `run_round2.py` | Runs S1 to S4 of the second round in `REVISION.md`; `--check` runs its checks, `--report` writes the tests, `--pack` the costs of every path. Needs `--work` and `--stored` (work folder of `run_revision.py`) | `results/round2.txt`, `round2.csv`, `large_parts/round2.npz` |
| `run_round3.py` | Tunes the simple rule again on wider grids (third round in `REVISION.md`) and runs it on the evaluation paths; `--report` writes the tests, `--pack` the costs of every path. Needs `--work`, `--stored` and `--stored2` (work folders of `run_revision.py` and `run_round2.py`) | `results/round3.txt`, `round3.csv`, `large_parts/round3.npz` |
| `run_exact_small.py` | Exact optimum and exact cost of the price policies for 2 to 4 villages (the largest instance needs about 9 GB of memory) | `results/exact_small.txt`, `exact_small.csv` |
| `run_diagnosis.py` | Diagnosis paragraph of MODEL.md section 6: fixed prices with at most j trucks to exposed villages in period 0 (j = 0 to M); trucks missing in periods 1 and 2; four cases | `results/diagnosis.txt` | nothing | 20264 (SEED + 4), 400 paths | not recorded |

Library modules, with no output of their own: `model.py` (section 3, the model and simulator), `village.py` (single
village on information states), `policy.py` (simple policies on the simulator), `bound.py` (Proposition 2 bound),
`checks.py` and `exact.py` (checks and exact tiny instances), `large.py` (price policy for many villages, joint choice,
simulator), `large_checks.py` (checks of `large.py`), `fleet.py` (fleet look-ahead; see its `--check` option), `exact_prices.py` (exact fixed prices and the mixed tie-break), `open_points.py` (proportional tie-break and prices without vehicle loss).

## Run order

1. `run.py` (independent; optional).
2. `run_large.py` (all eight cases; about 2 to 6 hours per case with 500 paths, per the recorded times), then `run_large.py --report`.
3. `run_large_checks.py` (independent).
4. After step 2: `rerun_converged.py`, `run_lookahead.py`, `run_risk_rules.py`, `run_urgent_rule.py`.
5. After step 4: `run_reserve_rules.py` (needs `risk_rules_tuning.csv`).
6. `run_data_cases.py` (independent), then `run_data_followup.py` and `run_tie_cases.py`, and `run_fleet_size.py`.
7. After steps 4 and 6: `run_fleet.py --work <scratch folder>`.
8. After step 7: `run_fleet_followup.py` (scratch folder in the environment variable `FLEET_WORK`, default the system temp folder).
9. After steps 6 and 7: `run_tie_break.py --work <scratch folder>` (needs `large_parts` from steps 6 and 7).
10. `run_diagnosis.py` (independent).
11. After steps 4 and 6: `run_confirm.py --work <scratch folder>` (about 2 hours with four processes).
12. After step 11: `run_open_points.py --work <scratch folder> --prices <work folder of step 11>`.
13. After step 11: `run_revision.py --work <scratch folder> --prices <work folder of step 11> --bounds needed`, then the same with `--report` and with `--pack`; `run_exact_small.py`. About 8 hours of one core for the first, one hour for the second.
14. After step 13: `run_round2.py --work <scratch folder> --stored <work folder of run_revision.py>`, then the same with `--report` and with `--pack`. About 6 hours with four processes, of which S4 took nearly 4.
15. After steps 11, 13 and 14: `run_round3.py --work <scratch folder> --stored <work folder of run_revision.py> --stored2 <work folder of run_round2.py>`, then the same with `--report` and with `--pack`. About 3.5 hours with four processes.

## Checks

The checks keep their failures in the output and are not loosened. Some stop on an assertion.

- `python prop1.py`: Proposition 1 on random cases (prints only).
- `python run.py`: the checks of the single-village model, the bound and the marginal laws, followed by the policy comparison. Writes `first_run.*`.
- `python run_large_checks.py`: checks of `large.py`. Writes `results/large_checks.txt`.
- `python fleet.py --check`: four checks of the fleet look-ahead (`check_knapsack`, `check_edges`, `check_blind_parity`, `check_futures`). Prints only.
- `run_risk_rules.py` runs its checks first (`checks took 2 s` in `risk_rules.txt`) unless `--skip-checks` is given.
- `run_tie_break.py` asserts that epsilon 0 reproduces the stored fixed-price costs; `run_tie_cases.py` compares the
  first 20 paths with the epsilon 0 policy; `run_fleet_followup.py` runs 20-path sanity checks.

## Verifying a result

Most scripts write into `results/` by default and overwrite the stored files. The scripts `run.py`, `run_large.py`,
`run_large_checks.py`, `rerun_converged.py`, `run_lookahead.py`, `run_reserve_rules.py`, `run_urgent_rule.py` and
`run_data_followup.py` have no `--out` option, so their output always goes to `results/`. To check a result without
changing the stored files, copy the whole `flood_relief/` folder to another place, run the script there (its paths are
relative to its own `src/` folder), and compare the new files with the stored ones. Where a script has `--out`, the
same can be done with `--out <folder>` (`run_fleet_followup.py` takes a file name there, not a folder). Several scripts with `--out` also refuse trial settings (non-default paths or
cases) that would write into `results/`.

## MODEL.md: which subsection uses which result file

| MODEL.md subsection (section 6 unless stated) | Result files |
|---|---|
| Section 4, "First result" | none by file name |
| First numbers: three villages | `results/first_run.txt` |
| Next experiment: 10 to 20 villages | none by file name |
| Results: 10 to 20 villages | `results/large_run.txt`, `results/large_lookahead.txt`, `results/large_retry.txt` |
| Next comparison: simple rules that charge for risk | `results/risk_rules.txt`, `results/reserve_rules.txt` |
| Urgent villages first | `results/urgent_rule.txt` |
| Parameters from public flood data | `results/data_cases.txt`, `results/data_followup.txt` |
| Looking ahead with the whole fleet | `results/diagnosis.txt`, `results/data_cases.csv`, `results/fleet.txt`, `results/fleet_followup.txt` |
| Does a smaller fleet gain more? | `results/fleet_size.txt` |
| Why three trucks: a tie | `results/tie_break.txt` |
| Are such ties common, and does breaking them toward safety help? | `results/tie_cases.txt` |
| Confirmation with exact prices | `results/confirm.txt`; lower bounds in `results/open_points.csv` |
| Two open points | `results/open_points.txt` |
| Revision: separate charges, exact tie-breaks, different starts, joint variation, other price policies | `results/revision.txt`, `revision.csv`; plan and summary in `REVISION.md` |
| Second round: simple rule on villages that differ, weights on exposed villages, crossing closure chances | `results/round2.txt`, `round2.csv`; plan and summary in `REVISION.md` |
| Third round: simple rule tuned on wider grids | `results/round3.txt`, `round3.csv`; plan and summary in `REVISION.md` |
| Exact optimum of small instances | `results/exact_small.txt`, `exact_small.csv` |

## Manuscript

`manuscript/` holds the paper written from these results; see its README for how to compile it.
