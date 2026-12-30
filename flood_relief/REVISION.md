# Revision of the manuscript: plan written before the runs

This file lists the further experiments, the policies and the tests. It was written before any of these runs. Path seed: SEED + 11
(not used before), 2,000 paths unless noted. "Saving of A against B" is 1 - mean(A)/mean(B). Averages over cases use one
bootstrap draw of path indices for all cases (2,000 draws). A difference is called clear beyond 2.5 standard errors.

## Engine (`src/revision.py`)

One village type per distinct (a, g, initial state), with any number of types. Every village may start in its own known state.

* **Prices.** `price(S, zc, lf)` maximises the bound to a relative gap of 1e-5 with truck cut-off charges on or off (zc) and
  drone loss charges on or off (lf).
* **Policies.** Option costs are the continuation costs at these prices without current prices (equation 6 of the paper). The joint
  choice respects the true limits. With p = the sum over trips of P(truck cut off tomorrow):
  * `perturb(eps)`: minimise cost + eps p (0.02 safe, 0 plain, -0.02 risky);
  * `lex(delta, sign)`: minimise p (sign +1, safe) or -p (sign -1, risky) over all joint actions with cost at most the minimum + delta;
    exact, by dynamic programming over sets of undominated (cost, p) pairs;
  * `current`: the current prices are kept in the option costs, with eps = 0.02;
  * `reopt`: the prices are maximised again on every day from the actual state (relative gap 1e-3), with eps = 0.02.
* **Simulation** returns, per path: cost, hunger cost per village, longest run of days with shortage per village, units delivered per
  village, trucks cut off per day, drones lost.
* **Small consumption** (`c0`): a village of class 0 with stock uses one unit with probability c0 on each day. c0 = 0 is the model of
  the paper; c0 = 1/9 matches the consumption of 10 people from units of 90 rations in expectation. The planner knows c0.

## Runs

| Run | Cases | Policies |
|---|---|---|
| R1 truck and drone charges apart | four data cases with n = 10, M = 2, 3, 5, 7; four with n = 20 | charges (truck, drone) = 00, 10, 01, 11, all with eps 0.02 |
| R2 exact tie-break | the 96 mix cases, 1,000 paths | lex(delta) for delta 1e-8, 1e-6, 1e-5, 1e-3, safe and risky; perturb 0.02, 0, -0.02 |
| R3 different starts | 40 random starts: classes 0 or 1 with probability 1/2, stock 0 to 6 uniform, road open with probability 0.9; reference parameters, M = 2 or 3 (20 each) | 00, 11, perturb safe, plain, risky, lex 1e-6 safe and risky |
| R4a one at a time | reference case, M = 3: storm drone loss 0, .01, .05, .10, .15, .25; arrivals x 0.5, 1, 1.5; food x 0.5, 0.75, 1, 1.25, 1.5; drones 3, 5, 7, 9; v = .5, .68, .85 | 00, 10, 01, 11; safe and risky |
| R4b jointly | 60 Latin hypercube draws over the ranges of R4a, a(1) and b x 0.5 to 1.5, M = 2 to 5, starts as in R3, 1,000 paths | as R4a |
| R5 small consumption | four data cases, n = 10, M = 3, c0 = 1/9 | 00, 11, safe, risky |
| R6 exact optimum | n = 2 with T = 3 to 5, n = 3 with T = 3 to 4 as far as they can be solved; data parameters and random starts | exact optimum, 11 safe, 11 risky, 00; expected costs computed exactly, no simulation |
| R7 other price policies | four data cases, n = 10, M = 3, and M = 2 and 5 of the reference | current, reopt, 11 safe |
| R8 who bears the shortage | all runs above | per village type: hunger cost, longest shortage, probability of no delivery, worst village |

## Tests

1. Trucks alone: saving of 10 against 00, average over the eight cases with n = 10, M = 2 and 3. 2. Drones alone: 01 against 00, same
cases. 3. Both against the better single charge, same cases.
4. Exact tie-break: lex(1e-6) safe against lex(1e-6) risky over the 96 mix cases, and over the cases where the two differ on the first day.
5. Different starts: lex(1e-6) safe against risky over the 40 cases; share of cases in which the two differ on the first day and
on any day of any path. 6. Charges with different starts: 11 against 00 over the 40 cases.
7. R4b: 11 against 00 and safe against risky, average, share of positive cases, and the linear rank correlation with each input.
8. Small consumption: same sign and size of the savings as with c0 = 0.
9. R7: reopt and current against 11 safe.

Results that go against the present text are reported and the text is changed.

## Theory to be tested (two days)

Let V(m) be the least cost from tomorrow on with m trucks, L the number of trucks cut off, d_j = V(M-j) - V(M-j+1) the value of the
j-th truck lost, and let V be convex and non-increasing (it is if tomorrow is the last day and trucks are the only limit). Then the
cost of the losses is the sum over j of d_j P(L >= j), and d_1 <= d_2 <= ... A price mu charges mu E[L].

* (a) For roads whose chance of closing rises with the water, common water gives at least the expected cost of independent closures
  with the same single chances.
* (b) For k trucks in like villages with the same mean chance of closing, a larger contrast between low and high water costs at least
  as much.
* (c) If the price mu is at most d_1, then of two plans with the same priced cost the one whose loss is smaller in the increasing
  convex order costs no more. If mu > d_1 this can fail.

This leads to a further policy, `fleet(delta)`: among the joint actions with cost at most the minimum + delta, minimise E[L^2], with L
the number of the trucks sent today that are cut off tomorrow, computed with the common water. Added to R2, R3 (delta 1e-6 and 1e-2).

10. `fleet(1e-6)` against `lex(1e-6)` safe, and `fleet(1e-2)` against `lex(1e-2)` safe, over the 96 mix cases.
11. Two-day example with exact numbers: equal expected loss, different contrast.

## Notes written after the runs

* R6 was extended: n = 2 up to T = 6, n = 4 with T = 3, five sets of random starts per size. Eight of the 84 instances (n = 3, T = 4) did not fit into memory and were skipped; they were solved in the second round with a higher memory limit.
* R2 also ran `lex(1e-2)` on the safe side, needed for test 10. R7b (`reopt`) used 200 paths, because it computes prices on every day.
* c0: a village of ten that uses its last unit on a day is not counted as hungry on that day.
* The bounds of the price problems not used by a policy were not computed in R2, R3, R5 and R7.
* Test 3 takes the single charge with the lower mean cost of each case. The risky side with c0 = 0 in test 8 is the reference case only.
* Test 11 is Table "Three trucks sent on a day of rising water" of the manuscript.

Results: `results/revision.txt` and `revision.csv` (costs of every path in `results/large_parts/revision.npz`), `results/exact_small.txt`.

| Test | Result (saving, standard error) |
|---|---|
| 1 trucks alone | 20.5% (1.1) |
| 2 drones alone | 3.8% (0.3) |
| 3 both against the better single charge | 2.6% (0.4) |
| 4 exact tie-break, safe against risky | 2.8% (0.3) over 96 cases; 9.2% (1.0) over the 29 that differ on the first day |
| 5 the same with different starts | 0.6% (0.1); 7 of 40 cases differ on the first day, 18 on some day |
| 6 charges with different starts | 7.9% (0.2), positive in all 40 cases |
| 7 all varied | charges 2.9% (0.1), positive in 47 of 60; safe against risky 0.5% (0.1) |
| 8 small consumption | charges 25.5% (1.2) against 23.9% (1.3); safe against risky 14.5% (1.5) |
| 9 other price policies | current prices kept: 29.9% (1.1) more costly; prices computed anew every day: 2.8% (1.1) cheaper, not beyond 2.5 standard errors |
| 10 fleet against lex | 0.0% (0.0) for both values of delta |

Against the earlier text: the saving of about 20% holds for villages that start alike and is much smaller otherwise; the tie-break matters little when villages differ;
the fleet measure adds nothing to the expected number of trucks lost; charging for loss shifts hunger to the exposed villages.

# Second round: plan written before the runs

Written after a further review of the manuscript and before any of the runs below. Paths of the earlier revision runs (seed SEED + 11) are
used again where a new policy is compared with stored costs; tuning uses separate paths (seed SEED + 1, 500 paths). A difference is called clear beyond
2.5 standard errors. Results against the present text are reported and the text is changed.

| Run | Cases | Policies |
|---|---|---|
| S1 simple rule, villages that differ | the 40 cases of R3 and the 60 of R4b, same paths | simple rule, tuned for every case as in the main cases; proportional assignment |
| S2 weights on exposed villages | the eight cases of R1 with n = 10, M = 2 and 3, and the 40 of R3 | both charges, eps 0.02, hunger cost of exposed villages times 1.25, 1.5, 2, 3 in the prices and choices (1 is stored); reported costs are unweighted |
| S3 closure chances that cross | n = 10: five villages with closure chances (0.05, 0.44) for falling and rising water and five with (q, 0.33), q = 0.05, 0.18, 0.31, all with the headcount rates of exposed villages; four data variants; M = 2, 3 (24 cases) | both charges with eps 0.02; lex and fleet with delta 1e-6, 1e-2, 1e-1 |
| S4 prices computed anew every day | the six cases of R7 | reopt against stored both charges on 1,000 further paths (numbers 200 to 1,199), not looked at before |

Tests. 12. Safe prices against the simple rule: average over the 40 cases, over the 60, and over the draws with M = 2, 3 and M = 4, 5; number of cases with a saving.
13. Prices without loss charges against the simple rule, same groups. 14. Safe prices against proportional assignment, same groups.
15. S2: for each weight the change of the total and of the exposed cost against weight 1 and against no charges. 16. S3: number of cases and share of decisions
in which lex and fleet differ, and the saving of fleet against lex, for each delta. 17. S4: saving of reopt on the further paths alone; the first 200 paths are not added.

Not new runs, computed from stored results and therefore exploratory: hunger cost of exposed villages with and without charges over the 40 and 60 cases;
median, 90th percentile, absolute and aggregate gaps of the small instances.
Expected from theory: with statewise ordered closure chances lex and fleet choose alike; they can differ only where the chances cross.

### Notes and results of the second round

* Proportional assignment groups villages by type and start. With a common start this is the assignment used before (0 differences in 2,000 paths).
* In S2 the policies with weight 1 and without charges were run again to get the cost by type of village on every path; their costs equal the stored ones on every path.
* The eight small instances left out of R6 for lack of memory were solved. The numbers of the 76 others did not change.
* Not planned: the splits of S3 by q, the number of cases in which exposed villages are worse off, and the cost by type of village at ties.
* S4 was finished after the first version of this note. All 120 jobs ran without failure, and the manuscript now gives this result instead of the one on the first 200 paths (2.82%, standard error 1.15).

| Test | Result (saving, standard error) |
|---|---|
| 12 safe prices against the simple rule | 40 cases 2.5% (0.2), cheaper in 35; 60 cases 4.4% (0.2), cheaper in 55; with M = 2, 3 2.8% (0.2), with M = 4, 5 6.0% (0.2) |
| 13 no loss charge against the simple rule | 40 cases -6.0% (0.3); 60 cases 1.4% (0.2); with M = 2, 3 -2.3% (0.3), with M = 4, 5 5.1% (0.2) |
| 14 safe prices against proportional assignment | 40 cases 0.4% (0.1); 60 cases 0.2% (0.1); with M = 4, 5 -0.1% (0.1) |
| 15 weight on exposed villages, 48 cases, total and exposed cost against no charge | 1.25: -8.5% and +1.2%; 1.5: -6.5% and -6.3%; 2: -2.1% and -20.2%; 3: +2.5% and -28.9% |
| 16 fleet against lex, crossing chances (q = 0.05 is ordered and a control) | first day differs in 5, 6, 8 of 24 cases (delta 1e-6, 1e-2, 1e-1); saving 0.3% (0.2), 0.5% (0.2), 0.7% (0.3), not clear |
| 17 prices computed anew every day against prices computed once, 1,000 further paths | 3.3% (0.7), cheaper in all 6 cases, 2.2% to 5.3% |

# Third round: plan written before the runs

Written after a further review of the manuscript. The review noted that the food charge of the simple rule sits at the upper end of its grid in 32 of the
100 cases of S1. The other grids have the same problem: c_T is at its upper end in 14 cases, c_D in 2, c_X in 5, and h is at its lower end in 88.

| Run | Cases | Policy |
|---|---|---|
| G1 | the 40 cases of R3 and the 60 of R4b, same paths as S1 | simple rule tuned again on the same 500 tuning paths with wider grids |
| G2 | the ten main cases on the paths of the first run (`confirm`), and the eight cases of R1 with n = 10, M = 2 and 3 on the paths of R1 | the same |

Wider grids: h in {0, 1, 2, 3, 5}; c_X in {0, .025, .05, .1, .2, .4, .8, 1.6, 3.2}; c_T and c_D in {0, .5, 1, 2, 4, 8, 16}; c_F in {0, .002, .01, .03, .05, .1, .2, .4}.
For every h the coordinate search starts from zero and from the parameters found before, and takes the point with the lowest mean cost on the tuning paths.
The earlier parameters are among the points compared, so the tuning mean cannot get worse. All cases are tuned again and not only those at an end of the grid.
The new rule replaces the old one in the manuscript whatever the result.

Tests, clear beyond 2.5 standard errors. 18. Safe prices against the rule with the wider grids, same groups as test 12, and the ten main cases one by one and by
size. 19. Prices without loss charges against that rule, same groups. Reported besides: how often each parameter is at an end of the wider grids; old against new rule.

Exploratory, from case means: in how many cases the safe prices lower the total cost, the cost of exposed villages, and both, against the new rule;
the cost by type of village under the rule in the eight cases that start alike and in the 100 that do not. The counts for the old rule in the 100 cases
were known when this was written (exposed cost lower in 38 of 40 and 56 of 60, both lower in 33 and 52); the cases that start alike had not been looked at.

# Notes and results of the third round

All 118 jobs ran (`src/run_round3.py`, `results/round3.txt`, `round3.csv`, `large_parts/round3.npz`). The old parameters were run again and give the stored costs exactly.

The wider search changed the parameters in 40 of the 118 cases (38 of the 100, one of the eight, one of the ten). On the evaluation paths the new rule is cheaper in 23 of
these and more expensive in 17: 500 tuning paths are not enough to rank rules that are close. The largest loss that matters for the text is the Slow case with n = 10,
where the new rule costs 2.6% more than the old one. As planned, the new rule is used everywhere.

| Test | Result (average saving, standard error) | Old rule |
|---|---|---|
| 18. Safe prices against the rule, different starts (40) | 2.6% (0.2), positive in 35: clear | 2.5% (0.2), 35 |
| 18. The same, all varied (60) | 4.1% (0.2), positive in 54: clear | 4.4% (0.2), 55 |
| 18. Main data cases, n = 10 / n = 20 | 5.2% (0.8) / 6.5% (0.6): clear; each of the ten cases clear | 4.6% (0.8) / 6.5% (0.6) |
| 19. No loss charge against the rule, different starts | -5.9% (0.3): clearly worse | -6.0% (0.3) |
| 19. The same, all varied, 2-3 trucks / 4-5 trucks | -2.5% (0.3) / +4.8% (0.2): clear | -2.3% (0.3) / +5.1% (0.2) |

Upper ends of the wider grids: h in 2 of the 100 cases, c_T in 2, c_F in 3, none for c_X and c_D; 6 cases have at least one.

Exploratory, from case means. Safe prices against the new rule lower the cost of exposed villages in 39 of 40, 55 of 60 and 8 of 8 (alike), and both that and the total in 34,
50 and 8. The cost of safe villages is higher by 11%, 11% and 28%. A weight of 1.25 on exposed villages lowers both in 32 of 40 (total 1.6% below the rule), but with
alike starts in only 3 of 8, and the total is then 3.9% above the rule.

The look-ahead uses the simple rule among its candidates. It was not run again and keeps the values of the earlier search.
