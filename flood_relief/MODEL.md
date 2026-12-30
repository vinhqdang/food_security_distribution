# Food distribution in a flood: problem and model

Status: working model, first version. Separate from the food-bank papers in the rest of this repository.

## 1. The problem in one sentence

Each period, decide how much food goes to which village, by truck or by drone, so that as few people as
possible go hungry for as short a time as possible, when roads flood and reopen, headcounts change as people
arrive, news is old, and a vehicle that leaves may not come back.

**What the paper is about.** Roads flood, reopen and flood again; people arrive without warning; and a trip made today can
take a vehicle away from tomorrow. The question is how to share out scarce food under these three facts. The common water
(Section 4) is part of the model and a supporting result, not the main point.

Food allocation is the main decision. Everything else matters because it changes how much food can be
delivered later. A change to this file that makes food allocation secondary is a change of problem.

## 2. What is uncertain, and why the uncertainties belong together

* **Headcount.** A village that reported 10 people may hold 540 a few periods later. This is a jump, not an
  error around a mean.
* **Roads.** An open road can flood; a flooded road can reopen and flood again.
* **News.** A report is true when it is made. It is used later.
* **Vehicles.** A truck that delivers can be cut off on the way back. A drone can be lost.

High water closes roads and sends people to higher ground. Headcount and road state are therefore dependent:
the village that needs more food tends to be the one that is harder to reach.

## 3. Model

Periods t = 0..T-1, villages i = 1..n, one depot. Food is counted in units of 90 rations (one ration feeds one
person for one period).

**Common water.** W_t in {0 (falling), 1 (rising)} is a Markov chain with P(1|0) = u, P(1|1) = v, v >= u. It is
observed at the depot (gauge, forecast service).

**Village state, hidden from the depot.** Road R in {0 cut, 1 open}; headcount class N in {0,1,2} for 10, 180 and
540 people; stock S in 0..12 units; hunger H in {0,1,2} (consecutive periods with unmet need, capped).

**Period t.**
1. The depot sees W_t and the news received so far. For each village it picks one action:
   nothing; truck with 6 or 12 units; drone with 1 unit. A truck cannot be sent to a village where a truck is
   already cut off.
2. *Truck.* If R = 1 it unloads and sees (N, S, H). If R = 0 it turns back with its load, is free again next
   period, and the depot learns R = 0. *Drone.* With probability l(W_t) it is lost with its unit and nothing is
   learned. Otherwise it unloads and sees (R, N, S, H). Stock above 12 is wasted.
3. People eat. Need is 0, 2, 6 units for classes 0, 1, 2. (One unit feeds 10 people for 9 periods, longer than
   the horizon, so class 0 uses no stock but is hungry when S = 0.) Hungry people are 10 or 0 for class 0 and
   90 (need - S)^+ otherwise. The cost is c_H per 90 hungry people with c = (1, 2, 4), where H is the value
   before this period. Then H becomes min(H+1, 2) if anyone was hungry and 0 otherwise.
4. W_{t+1} is drawn. Given W_{t+1}, independently over villages and between road and headcount: an open road is
   cut with probability a_i(W_{t+1}), a cut road reopens with probability b(W_{t+1}), and N rises by one class
   with probability g_i(W_{t+1}). The probabilities a_i and g_i belong to village i (in the experiments: to its type, safe, exposed or refuge;
   with three villages all are alike). For every village a_i and g_i increase and b decreases in water, and a_i(w) <= 1 - b(w). The index i is dropped where one village is meant.
5. A truck that unloaded returns if R_{t+1} = 1. Otherwise it is cut off (Z = 1) until the road is open. The
   depot learns R_{t+1} in both cases, and every period while Z = 1.

**Shared resources.** M trucks, K drones, food inflow F_t kept at the depot until used:
* trucks sent at t + trucks cut off at t <= M;
* drones sent at t + drones lost before t <= K;
* food loaded at t + food used before t <= F_0 + ... + F_t, where the load of a truck that turned back is not used.

**Start and information.** At t = 0 the depot knows W_0 and the state (R, N, S, H) of every village; no truck is out and no drone is lost. Later it
knows the water path, its own actions and the news of steps 2 and 5. A cut-off truck reports only whether the road is open, not the
headcount or stock. All parameters are known. The experiments start every village at R = 1, N = 0 (10 people), S = 1, H = 0, with W_0 = 1.

**Objective.** Minimise the expected total hunger cost over periods 0..T-1. There is no cost or value after T-1. Trip costs can be added to the action costs.

All dependence between villages, and between roads and headcounts, comes from W. Given the water path, villages
are independent except through shared resources.

## 4. First result: treating roads and headcounts as independent never overstates the need, and can understate it

One truck is at a village in period t and unloads q units beyond what is eaten in period t, which it sees, at a cost
k > 0 per unit (its value elsewhere). Let L >= 0 be the number of consecutive periods, starting with t+1, in which the
road is cut: L = 0 if R_{t+1} = 1. Let N_s >= 0 be the need in period t+1+s, and D = sum_{s < L} N_s the need that
arises while the village cannot be reached. Unmet need costs p > k per unit, so the cost is
C(q) = k q + p E(D - q)^+. Let D' be the same sum when N = (N_s) and L are independent with unchanged marginal laws.

**Proposition 1.** In the model of Section 3, given the water and the village state in period t:
(a) E(D - q)^+ >= E(D' - q)^+ for every q >= 0. A planner who treats roads and headcounts as independent
never overstates the expected shortage, at any load.
(b) If only one period remains after t, so that L <= 1, the smallest optimal load is at least the smallest optimal load under independence.

*Proof.* The water chain is stochastically monotone because v >= u, so it can be written as an increasing function
of the previous state and an independent uniform variable. The indicator of a cut road is likewise increasing in
its previous value (a <= 1 - b), in the water, and in an independent uniform variable, and N_s is increasing in the
previous class, the water and an independent uniform variable. So N and L are increasing functions of the same
independent variables and are associated (Esary, Proschan and Walkup, 1967).
Write phi(N, l) = (N_0 + ... + N_{l-1} - q)^+. Then
phi(N, L) = phi(N, 0) + sum_{l >= 0} [phi(N, l+1) - phi(N, l)] 1{L > l}.
Each difference is (A + N_l - q)^+ - (A - q)^+ with A = N_0 + ... + N_{l-1}. It is increasing in N_l, and in A
because x -> x^+ is convex and N_l >= 0. So it is increasing in N, as 1{L > l} is in L, and association gives
E[difference * 1{L > l}] >= E[difference] P(L > l). Summing over l (the horizon is finite) proves (a).
For (b), D = N_0 1{L = 1}, and P(D > q) = P(N_0 > q, L = 1) >= P(N_0 > q) P(L = 1) = P(D' > q) for q >= 0. The
smallest optimal load is min{q >= 0 : P(D > q) <= k/p}, which is no smaller for D than for D'. QED

Part (b) does not extend to L > 1 by this argument: (a) orders expected shortages, not quantiles.

**Example.** The road is cut next period with probability 0.2, and exactly then the headcount rises from 10 to 180 (need 0 to 2
units). The numbers are stylised.
With k/p = 0.1, the true chance of a cut-off surge is 0.2 > 0.1, so the load should be 2 units. Under
independence it is 0.04 < 0.1, and nothing is loaded.

The proposition uses one linear penalty for unmet need, not the hunger cost of Section 3, and leaves out drones, which
can still reach a village whose road is cut.

## 5. Method: price the vehicles, then allocate

Relax the three shared constraints with prices that depend on the period and the current water: mu_t(w) for a truck,
nu_t(w) for a drone, eta_t(w) for a unit of food at the depot. The problem splits into one problem per village.
Let E_t^w denote expectation given W_t = w. The full charges are:

* truck at village i in period t: mu_t(w), charged also in every later period in which the truck is cut off;
* drone sent: nu_t(w), plus l(w) * E_t^w[ sum_{s>t} nu_s(W_s) ];
* q units loaded: eta_t(w) q, plus q * P(the food is used) * E_t^w[ sum_{s>t} eta_s(W_s) ].

So **losing a drone costs the sum of its future prices**, and **sending a truck costs its price now plus its price over
the time it is expected to be cut off**. Prices are in hunger cost, so a vehicle has a value in meals.

**Proposition 2.** For all non-negative prices, the sum of the village optimal values minus
E[ sum_t ( mu_t(W_t) M + nu_t(W_t) K + eta_t(W_t) (F_0+...+F_t) ) ] is a lower bound on the optimal hunger cost.

*Proof.* Any feasible policy satisfies the shared constraints on every path, so adding price times (use minus
capacity), which is non-positive, cannot raise its cost. Collecting terms by village gives the charges above. The
decision at t is taken before W_{t+1}, l(W_t) depends only on W_t, and whether the food of a truck is used depends on
R_t, which is independent of the later water given W_t and the history; so the future sums can be replaced by their
conditional expectations. In the relaxed problem a village policy may also use information from other villages, but
given the water path the other villages carry no information about village i, so this does not help. Minimising over
policies village by village gives the bound. QED

**Policy.** Maximise the bound over prices. In each period, take the village values at those prices, remove the
charges for resources used in the current period only, and choose the actions by a small integer program under the true
remaining trucks, drones and food. The gap to the bound measures how far the policy can be from optimal.

**What is known and what is specific.** Price relaxation of weakly coupled dynamic programs is a known method (Hawkins, 2003; Adelman and Mersereau, 2008).
Brown and Zhang (2022) treat it with a common random signal and with prices that depend on the signal's history. Solving again in every period is known
too (Gast, Gaujal and Yan, 2022, among others). When prices leave ties, how they are broken matters: Brown and Smith (2020) show
that breaking them at random can keep a policy a fixed fraction away from the bound however large the problem, that the optimal mixed solution of the price problem is the
right tie-breaker as the problem grows, and that solving again does not replace it. None of this is claimed here. Specific to this work are the
information state, the two kinds of vehicle loss and their prices, and the common water.

**Prices on the water history** (as in Brown and Zhang, 2022). Proposition 2 and its proof hold unchanged when the prices of period t depend on the
whole observed water path (W_0, ..., W_t) instead of W_t alone. The bound can only improve. With T = 6 there are 63
histories and so 189 prices. The policies below nevertheless use prices on the current water only, (t, W_t). This is a limit of the method:
Brown and Zhang state in their abstract that such restricted prices in general leave a gap that grows linearly with the number of projects, here villages.

**Re-pricing.** The policy above keeps the prices computed at the start. Resources then drift away from the plan: drones are
lost, trucks are cut off, food is used faster or slower. At the start of period t the depot knows the information state
of every village, the drones still alive K_t, the food at the depot D_t and the cut-off trucks. Applying Proposition 2 to
the problem that starts there, with M trucks, K_t drones and D_t + F_{t+1} + ... + F_s units of food up to period s,
gives a lower bound on the cost still to come for every feasible policy. The re-priced policy maximises that bound, uses
the new prices for the decision of period t only, and repeats the step in the next period.

## 6. Experiments

This section is a log in the order in which things were done, so that it stays visible what was planned before a run and what was found after it. Later parts correct
earlier ones. *Standing results* are in the last two parts, "Confirmation with exact prices" and "Two open points"; every earlier comparison with "fixed prices" uses prices that leave ties to chance and were
sometimes not fully optimised. The same holds for the re-priced policies, and so for what they say about pricing vehicle loss. All of these must be read with that in mind. "Gap" of a price search always means (upper value - best value) / best value.

### First numbers: three villages

Code in `src/`, output in `results/first_run.txt`. All parameters are invented: T = 6, n = 3, M = 1, K = 2, F_0 = 12,
F_t = 6, u = 0.3, v = 0.7, a = (0.05, 0.35), b = (0.4, 0.1), g = (0.05, 0.35), l = (0.05, 0.25), W_0 = 1, and every
village starts with an open road, 10 people, stock 1 and no hunger. One item is varied at a time.

* **Changing roads matter.** The price policy costs 4 to 27 percent less than a myopic policy that takes the last seen
  road state as permanent. The price policy planned with that same wrong belief is worse still, because it looks further
  ahead with a wrong model, so the myopic version is the fair comparison.
* **Pricing later use matters only sometimes.** Against a myopic policy with correct beliefs the price policy costs 5 to
  12 percent less in three of seven settings and is level or up to 1 percent worse in the others.
* **The price of vehicle loss matters in two settings** (about 7 percent) and is negligible elsewhere.
* **The common water hardly matters for decisions here.** A planner that believes roads and headcounts follow independent
  waters costs at most 0.4 percent more. Water is observed every period, so both planners agree on the present and
  differ only on the future. Section 4 is therefore a supporting result, not the main point.
* **The bound is loose** (11.4 against a policy cost of 20.3 in the base setting). On six tiny instances solved exactly
  the price policy is within 2.2 percent of optimal while the bound is 18 to 50 percent below the optimum. The myopic
  policy is also within 2.0 percent there, so these instances do not separate the policies.


### Next experiment: 10 to 20 villages (written before running it)

Villages are of three types in equal shares as far as possible: *safe* (road a = (0.02, 0.15)), *exposed* (road
a = (0.05, 0.5)) and *refuge* (g = (0.1, 0.5)). All else is as in the base setting. Per three villages there are one
truck, two drones, 12 units of food at the start and 6 per period, rounded: n = 10 (M 3, K 7, F_0 40, F 20) and n = 20
(M 7, K 13, F_0 80, F 40). Settings for each n: base; twice the trucks; twice the food per period; strong water
(a(1) + 0.2 and g(1) + 0.2 for every type).

* **Main comparison:** re-priced policy against the myopic policy with correct beliefs, in all eight cases.
* **Value of modelling road change:** re-priced policy against the re-priced policy and the myopic policy that both take the
  last seen road state as permanent.
* **Value of pricing vehicle loss:** re-priced policy with and without the later charges for cut-off trucks and lost drones.
* **Value of re-pricing:** against prices fixed at the start.
* **Distance to optimal:** gap to the water-history bound.

All eight cases are reported, whatever the sign.

### Results: 10 to 20 villages

500 common paths per case; output in `results/large_run.txt`, `large_lookahead.txt` and `large_retry.txt`. Cost is expected
total hunger cost. "Saving" is how much less the re-priced policy costs.

| Case | Re-priced | Fixed prices | Myopic (planned comparison) | Saving | Best simple rule (added later) | Saving |
|---|---|---|---|---|---|---|
| n = 10, base | 51.9 | 52.6 | 60.9 | 14.8% | 55.8 | 6.9% |
| n = 10, twice the trucks | 34.8 | 34.8 | 41.3 | 15.8% | 41.3 | 15.8% |
| n = 10, twice the food | 48.3 | 49.2 | 60.4 | 20.0% | 52.1 | 7.4% |
| n = 10, strong water | 131.3 | 131.4 | 149.4 | 12.1% | 136.6 | 3.9% |
| n = 20, base | 95.1 | 98.4 | 108.6 | 12.4% | 103.4 | 8.0% |
| n = 20, twice the trucks | 64.9 | 65.0 | 80.3 | 19.2% | 80.2 | 19.1% |
| n = 20, twice the food | 89.0 | 90.3 | 107.6 | 17.3% | 95.6 | 6.9% |
| n = 20, strong water | 240.6 | 241.4 | 269.5 | 10.7% | 251.9 | 4.5% |

* **The planned myopic policy is weak, so the planned saving (11 to 20 percent) overstates the gain.** It sees one period
  ahead, and when a load of 6 and a load of 12 cost the same over that horizon it takes 6. This was found after the
  results were known. Six simple rules were then run (horizon 1, 2 or to the end; ties to the smaller or the larger load), all listed
  in `large_lookahead.txt`. The table shows the best of the six in each case, chosen on the same paths, which favours the
  simple rules. Against these the saving is 4 to 19 percent. **Do not quote either
  figure**: these six rules share a second weakness. Rule D ("Urgent villages first" below) is the stronger simple rule, and the standing comparison with it is in "Confirmation with exact prices".
* **Re-pricing itself adds little.** Fixed prices are within 2 percent in seven cases, with differences below two standard
  errors. The clear exception is n = 20, base (3.2, standard error 0.9). The gain comes from pricing trucks, drones and
  food at all, not from repeating the calculation.
* **Changing roads matter.** For the same simple rule, correct road beliefs instead of permanent ones save 3 to 10
  percent. The re-priced policy with the wrong road belief is far worse (up to 2.4 times the cost), but part of that is harm from
  looking far ahead with a wrong model, so it is not the measure to quote.
* **Pricing vehicle loss** saves 4 to 18 percent in six cases. With twice the trucks it saves 2 percent or less, which is not
  clearly different from zero. Both policies compared leave ties to chance; the question is taken up again in "Two open points".
* **Distance to optimal:** the cost is at most 12 to 29 percent above the water-history bound (as a share of the bound). The true distance is unknown: the
  optimisation of that bound had not converged (remaining gap 1 to 20 percent of the bound).

Limits. Some re-pricing decisions missed the price tolerance (0.2 to 10 percent of them per case); this can only make the
re-priced policy differ from its ideal version, not invalidate its cost. Two comparison cells are recomputed with
a longer optimisation: n = 20 with twice the food and wrong road beliefs (120.3 becomes 120.5, 18 decisions still above
tolerance), and n = 10 with strong water and no vehicle-loss prices (unchanged at 137.1). See `large_retry.txt`. In the first of the two the worst of those 18 decisions is far from optimal (gap 11.5, more than ten times its best value), so
that cell describes a badly optimised policy with wrong beliefs, not the best one could do with them. A re-pricing decision takes 1.6 to 5 seconds. All parameters are invented.

Open: real flood data.

### Next comparison: simple rules that charge for risk (written before running it)

The simple rules so far ignore that a trip can cost a vehicle. Two stronger families, for every village and action, add
constant charges to the expected hunger of this period and the next h periods without later deliveries (h = 1, 2 or 5,
ties to the larger load), and then allocate jointly and exactly within the true limits:

* **Rule A, vehicle risk:** c_T times the probability that the truck is cut off at the start of the next period, plus c_D times the
  probability that the drone is lost.
* **Rule B, vehicle risk and food:** rule A plus c_F per unit of food sent.

The charges are constants: they do not depend on the period, the water or what is left. In each of the eight cases h and
the charges are tuned by simulation on 500 tuning paths with their own seed, then the tuned rule is run once on the 500
paths used above. Tuning is a coordinate search from zero charges over the grids c_T, c_D in {0, 0.25, 0.5, 1, 2, 4, 8, 16}
and c_F in {0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6}, for each h.

Main result: re-priced and fixed-price policy minus tuned rule A, and minus tuned rule B, in all eight cases, whatever the sign.
If rule B matches the price policies, the contribution cannot be the policy's performance. It would then be the model, the bound,
and prices that need no tuning by simulation.

**Results of rules A and B** (`results/risk_rules.txt`), kept for the record but not to be quoted, for the reason given
in the next part. Both price policies cost less than tuned rules A and B in all eight cases (re-priced: 4 to 19 percent less). Tuning set
c_T to zero in five cases and c_D to zero in all. Rule B equals rule A everywhere because the smallest food charge on the
stated grid was already too large. Rule C (`results/reserve_rules.txt`), added afterwards with a finer food grid and a
food reserve at the depot, changes almost nothing.

### Urgent villages first (written before running it)

A check of rules A and B, before their results were added here, found another accidental weakness in every simple rule so
far. They assume no later deliveries, so a village whose road is about to close looks exactly like one whose road is safe, and
the code gave such ties to the first village in the list, which is always a safe one. The savings in the results
table above are therefore still too large, most of all with twice the trucks. **They should not be quoted.**

**Rule D** serves threatened villages first. Its cost of an action is rule B's, minus a credit c_X per unit of food sent by
truck times the probability that the road is open and closes in the next period. Ties between villages go to exposed, then refuge, then
safe villages. Grids: c_X in {0, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8}, c_T and c_D in {0, 0.5, 1, 2, 4}, c_F in {0, 0.002, 0.01,
0.03}, h in {1, 2, 5}. Tuning is by the same coordinate search on the 500 tuning paths.

* **Main comparison:** tuned rule D against fixed prices on 2,000 new paths that no earlier step has used, in all eight cases.
  Fixed prices stand in for the re-priced policy, which is too slow for 2,000 paths and costs about the same or less.
* **Second comparison:** tuned rule D against the re-priced policy on the 500 earlier paths.
* **Changing roads, measured again:** rule D without charges, with correct and with permanent road beliefs, on the new paths.

**Results of rule D** (`results/urgent_rule.txt`). Standard errors in brackets. (At the time this was the comparison to quote; superseded by "Confirmation with exact prices".)

| Case | Fixed prices | Rule D | Difference, 2,000 new paths | Saving of fixed prices | Saving of re-priced policy, 500 earlier paths |
|---|---|---|---|---|---|
| n = 10, base | 50.2 | 52.6 | 2.34 (0.47) | 4.5% | 7.8% (4.37, 0.89) |
| n = 10, twice the trucks | 32.8 | 33.0 | 0.10 (0.31) | 0.3% | 0.4% (0.15, 0.63) |
| n = 10, twice the food | 45.5 | 49.6 | 4.16 (0.38) | 8.4% | 8.9% (4.69, 0.82) |
| n = 10, strong water | 124.6 | 132.5 | 7.87 (0.66) | 5.9% | 4.1% (5.63, 1.20) |
| n = 20, base | 87.9 | 92.4 | 4.50 (0.62) | 4.9% | 6.1% (6.17, 1.14) |
| n = 20, twice the trucks | 59.5 | 65.5 | 5.95 (0.48) | 9.1% | 8.6% (6.10, 0.99) |
| n = 20, twice the food | 80.5 | 85.1 | 4.57 (0.57) | 5.4% | 6.2% (5.91, 1.15) |
| n = 20, strong water | 230.7 | 238.9 | 8.16 (0.85) | 3.4% | 4.8% (12.15, 1.74) |

* **The price policy costs 3 to 9 percent less in seven of eight cases, and is level in one** (n = 10 with twice the trucks). The
  seven differences are at least 4.9 standard errors. The former gains of 16 and 19 percent with twice the trucks were
  mostly the tie rule; 0.3 and 9 percent remain.
* **Serving threatened villages first is most of what matters when trucks are plentiful.** It is one line of advice: before
  the water rises, send food where the road is about to close, not where it stays open. The price policy finds this
  without being told.
* **Changing roads matter.** For the same rule, correct instead of permanent road beliefs save 5 to 8 percent, in all
  eight cases and at every horizon. This replaces the 3 to 10 percent above.
* **Charging a simple rule for vehicle risk does not help it.** Tuning set c_T and c_D to zero in all eight cases. The price
  policies do lose from ignoring vehicle loss (above), so this holds for the simple rules only.
* Tuning is itself noisy: with n = 10 and strong water the rule without charges did slightly better on the new paths than the tuned
  one. Taking the best of rule D and its no-charge versions on the test paths leaves savings of 0.3 to 9.1 percent.

Limits: the order exposed, refuge, safe is set by hand from the true parameters; all parameters are invented; the
stronger rules were found by looking for weaknesses, so a still stronger one may exist.

### Parameters from public flood data (written before running it)

Sources, code and weaknesses are in `data/README.md`, the numbers in `data/estimates.txt`. One period is one day.

| Parameter | Used so far | Data | Used in this test |
|---|---|---|---|
| Water, u and v | 0.3, 0.7 | 0.20, 0.68 (seven floods pooled; 0.07 to 0.43 and 0.43 to 0.81) | 0.20, 0.68 |
| Road closes while water rises, a(1), by village type | 0.15, 0.35, 0.5 | share of flood days a street is closed: 0.08 and 0.21 at the 90% and 95% quantiles, 0.32 to 0.58 (mean 0.44) for the ten worst | safe 0.08, refuge 0.21, exposed 0.44 |
| Road reopens, b | 0.4 falling, 0.1 rising | rural flood records: 0.24 per day in the first three days, 0.09 as a constant rate; the 19 that mention a closure: 0.09 and 0.04; Virginia: mean 88 hours, about 0.27 | 0.25, 0.10 |
| Drone lost, l | 0.05, 0.25 | calm: about 1 in 1,000 flights end by parachute, the figure given by Zipline's chief executive for Rwanda (Ackerman, IEEE Spectrum, 1 March 2019), and not every such landing loses the drone; storm: nothing found | 0.001, 0.25 |
| Headcount rises, g | 0.05, 0.35 (refuge 0.1, 0.5) | first days not recorded; from day 39 on a site at least doubles on 1.3% of days | unchanged |

**Still assumed:** a(0) (0.02, 0.05, 0.05), the split of b by water, l(1), and g. No source records water and roads together.
The values of a(1) are a choice guided by the data, not an estimate: the source gives how often a street is closed on a
flood day, for hours, and not the chance that an open road is cut in a day of rising water. Half of the streets in it are closed on
about 1% of flood days, so even "safe" here means a street that floods more often than most.

The first draft of this table was corrected after a check and before any run: the road records had been counted once per
road segment, and street names spelled differently had been counted as different streets.

**Cases**, each with n = 10 and n = 20 and the resources of the base case:
* `data`: the last column;
* `data_slow`: roads reopen slowly, b = (0.09, 0.04); `data_fast`: b = (0.40, 0.20);
* `data_calm`: drones are hardly ever lost, l = (0.001, 0.01);
* `data_few`: few arrivals, g = 0.013 for all types and both water states.

**Tests**, as for rule D: tuning on 500 paths, then 2,000 new paths with a new seed (SEED + 3).
1. Correct against permanent road beliefs, rule without charges, h in {1, 2, 5}. The earlier saving was 5 to 8 percent.
2. Urgent-first against the same rule with ties given to safe villages first and no credit c_X. Both without other charges.
3. Tuned rule D against fixed prices. The earlier saving was 0 to 9 percent.

A lesson is said to hold in a case if its saving is positive by more than two standard errors.

**Results** (`results/data_cases.txt`, 2,000 new paths; savings in percent, negative means worse, standard errors in the file).
Ranges are over h = 1, 2, 5.

| Case | 1. Correct road beliefs, simple rule | 2. Urgent first | 3. Fixed prices against rule D |
|---|---|---|---|
| n = 10, data | 4.4 to 5.7 | 0.5 to 1.4 | -7.5 |
| n = 10, slow | 3.8 to 5.1 | 0.5 to 0.8 | -12.0 |
| n = 10, fast | 7.3 to 8.4 | 0.6 to 1.6 | -2.4 |
| n = 10, calm | 3.0 to 4.4 | 0.1 to 2.4 | -11.1 |
| n = 20, data | -2.6 to 2.5 | 3.7 to 7.9 | 4.9 |
| n = 20, slow | -2.1 to 1.3 | 3.6 to 6.1 | 5.9 |
| n = 20, fast | 1.4 to 7.4 | 4.1 to 6.8 | 8.2 |
| n = 20, calm | -4.4 to -1.1 | 5.0 to 9.5 | 7.9 |

With few arrivals the cost is about 0.3 to 1.3 in all, nobody is hungry for long, and percentages say little (in the file).

* **Lesson 1 (roads change) holds with 10 villages, not in general with 20.** With 20 villages the simple rule can do better with the
  wrong belief: with the correct one it costs up to 4.4 percent more.
* **Lesson 2 (urgent first) holds with 20 villages at every horizon.** With 10 villages the gain is at most 2.4 percent and exceeds two
  standard errors at one or two horizons out of three, and at none when roads reopen slowly.
* **The price policy with ties left to chance is not reliably better.** It costs 5 to 8 percent less than rule D with 20 villages and 2 to 12 percent more with 10
  (three of the four differences are beyond two standard errors). The saving of 0 to 9 percent above does not carry over. *Later corrected:* with 10 villages these fixed prices lose because a price tie
  is broken the wrong way; with ties broken toward safety they are 3.2 to 5.5 percent cheaper than rule D ("Confirmation with exact prices").

**Follow-up, decided after seeing these results** (`results/data_followup.txt`), so to be read as explanation, not as a test.
* *Why the price policy loses with 10 villages:* its first move. With the data values it sends all three trucks to the exposed villages in
  period 0. When rule D chooses in period 0 only, the cost falls by 3 to 12 percent and is level with rule D. With 20 villages the same change
  does not help (from 0.3 percent better to 5 percent worse). The reason suspected at the time, that prices miss that a small fleet can be lost all at once, turned out to be at most
  a small part of it: the first move was a price tie (see "Why three trucks: a tie").
* *Is it the wrong belief that helps, or the rule that is poor?* For the price policy, correct instead of permanent road beliefs save 9 to
  21 percent with 10 villages and 23 to 43 percent with 20, in all eight cases. So knowing that roads change is worth
  much to a policy that plans ahead, and little or less than nothing to a rule that assumes no later deliveries.

### Looking ahead with the whole fleet (written before running it)

**Diagnosis** (`results/diagnosis.txt`; 400 paths, seed SEED + 4, not used again for tests; n = 10, data). With at most 0, 1, 2 or 3 trucks sent to exposed villages in
period 0, the fixed-price policy costs 36.5, 37.2, 39.4 and 42.9: each further truck does more harm than the one before. Taking
one, two or three trucks away in periods 1 and 2 adds 3.3, 2.6 and 2.0, so already the first is worth more than its expected price
(1.2 in period 1 and 2.3 in period 2 while water rises, 0 while it falls; 2.0 in expectation over both periods). With 20 villages one to five missing trucks add 1.7, 2.5, 3.9, 4.7 and 4.0. So
the fault is not only that the loss of many trucks at once is undercharged; prices that depend on the water alone do not see how many trucks are left.

**Repair: fleet look-ahead (a parallel rollout).** In period t the depot compares joint actions by simulating the rest of the horizon with the
true fleet, drone and food limits, so a truck that is cut off is missing for every village.

1. *Candidates.* The price policy's choice after adding to each truck option k1 p_i + k2 p_i (sum of p_j over villages j ranked before i),
   where p_i is the probability that the truck is cut off next period and villages are ranked by what a truck gains there at
   the prices. The second term counts pairs of trucks cut off together. k1 in {0, 1, 2, 4, 8}, k2 in {0, 10, 30, 100}. Also rule D's choice. Duplicates are dropped.
2. *Simulation.* From the depot's information state, R = 200 futures, the same random numbers for all candidates. After period t the
   actions follow a base policy: once fixed prices, once tuned rule D (parameters of `data_cases.csv`). A candidate's value is the lower of its two means.
3. *Choice.* Start from the base policy whose own continuation is cheaper. Move to the best candidate only if the mean paired saving exceeds
   one standard error. In the last period the choice is exact and needs no simulation.

With exact means, a policy of this kind costs no more than the better base policy (Bertsekas and Castañon, 1999, for one base policy; Chang, Givan and Chong, 2004, for several). With 200 futures
this is not guaranteed, hence the test. The method is known; its use to price the joint loss of vehicles is what is examined here.

**Fleet-blind version**, to see what matters: the same, but in the simulated futures a truck that is cut off is replaced at once.
Everything else, including the hunger in the cut-off village, stays.

**Tests** on new paths, seed SEED + 5: 2,000 paths with n = 10, 1,000 with n = 20; the cases `data`, `data_slow`, `data_fast`, `data_calm`, and `base`
of the earlier experiment as a check outside the cases in which the fault was found.
1. Look-ahead against fixed prices and against rule D. *The repair works* if it is nowhere worse than either by more than two standard
   errors and better than fixed prices by more than two in at least three of the four data cases with n = 10.
2. Fleet-blind against look-ahead. *Seeing the fleet matters* in a case if this difference exceeds two standard errors.
3. Description: trucks sent to exposed villages in period 0, by policy.

R, the grids and the one-standard-error margin are set here and are not tuned. They may be changed only for speed, before any test path is used, and
the change will be stated.

**Changed before any result was seen.** A first run on seed SEED + 5 was stopped and deleted unread, because a review of the code found two faults.
(a) The candidate called rule D broke ties between loads differently from rule D. (b) The decision of period 0 is the same on every
path, so with 200 futures one lucky draw would decide a whole case, and the standard errors over paths would not show it. Period 0 now uses 10,000
futures, the later periods 200 as before. The tests use seed SEED + 6.

**Results** (`results/fleet.txt`; paired differences on the same paths, standard errors in brackets, negative = look-ahead is cheaper).

| case | look-ahead minus fixed prices | look-ahead minus rule D | fleet-blind minus look-ahead | trucks to exposed villages in period 0: look-ahead / blind / fixed prices / rule D |
|---|---|---|---|---|
| n = 10 data | -3.91 (0.80), -9.3% | -2.01 (0.38), -5.0% | 3.49 (0.79) | 0 / 3 / 3 / 0 of 3 |
| n = 10 slow | -6.06 (0.88), -12.2% | -1.85 (0.41), -4.1% | 5.78 (0.88) | 0 / 3 / 3 / 0 |
| n = 10 fast | -1.05 (0.67), -3.1% | -1.34 (0.40), -3.9% | 0.99 (0.67) | 0 / 3 / 3 / 0 |
| n = 10 calm | -3.42 (0.64), -11.2% | -1.51 (0.31), -5.3% | 3.31 (0.64) | 0 / 3 / 3 / 0 |
| n = 10 base | -0.24 (0.31), -0.5% | -2.66 (0.42), -5.0% | 3.00 (0.45) | 0 / 0 / 0 / 0 |
| n = 20 data | -0.92 (1.11), -1.4% | -3.65 (0.94), -5.3% | 1.04 (1.11) | 1 / 7 / 7 / 4 of 7 |
| n = 20 slow | -0.43 (0.35), -0.6% | -4.39 (0.90), -5.6% | 0.21 (0.33) | 2 / 2 / 2 / 4 |
| n = 20 fast | -0.50 (0.41), -0.9% | -3.92 (0.82), -6.8% | 0.99 (0.81) | 2 / 4 / 2 / 4 |
| n = 20 calm | -0.67 (0.90), -1.4% | -4.95 (0.60), -9.6% | 0.88 (0.90) | 1 / 7 / 7 / 1 |
| n = 20 base | -1.46 (0.55), -1.6% | -6.12 (0.78), -6.5% | 1.59 (0.53) | 1 / 1 / 1 / 1 |

*Read with the correction under "Why three trucks: a tie" below: most of the saving against fixed prices with n = 10 comes from a tie in the fixed prices, not from the look-ahead.*

1. *The repair works* by the rule set above, just at its threshold and largely because of the tie explained below: nowhere worse than either policy, and better than fixed prices by more than two standard
   errors in three of the four data cases with n = 10 (not in `fast`). It is better than rule D by more than two in all ten cases. Against
   fixed prices with n = 20 only `base` is clear.
2. *Seeing the fleet matters* in `data`, `slow`, `calm` and `base` with n = 10 and in `base` with n = 20; not shown in the other five.

**Follow-up, chosen after seeing these results** (`results/fleet_followup.txt`; n = 10, first 1,000 of the same paths).
* *Seed of the simulated futures.* With another seed the saving against fixed prices is 4.05 (1.17), 7.30 (1.27), 2.16 (0.96) and 2.68 (0.92) in `data`, `slow`, `fast`,
  `calm`, so the finding is not luck of that seed. The seed alone moves the mean cost by 0.0 to 1.1, though, which the standard errors above leave out.
  The numbers of trucks per village type in period 0 are the same for four seeds in all ten cases.
* *Where the saving comes from.* Look-ahead in period 0 and fixed prices afterwards saves 2.37 (1.20), 5.28 (1.32), 1.15 (0.96) and 2.24 (0.93); fixed prices in period 0 and
  look-ahead afterwards saves 0.79 (0.33), 0.77 (0.34), 0.45 (0.30) and 0.27 (0.23). Most of it is the first decision.

**What this does not show.** The cases share random numbers and related parameters, and the fault was found in `data` with n = 10, so three cases are not three independent
confirmations. That a small fleet gains more than a large one is not shown: n = 10 and 20 differ in more than the fleet and were not compared by a test. The blind version keeps the
fleet-aware prices and penalties and changes every decision; in `base` with n = 10 it is worse than fixed prices, so there its loss shows a bad policy rather than a gain of the
look-ahead. Avoiding exposed villages in period 0 is not the whole story either: rule D does so too with n = 10 and still costs more.

### Does a smaller fleet gain more? (written before running it)

**Question.** Is looking ahead with the whole fleet worth more when there are fewer trucks? The comparison of n = 10 with n = 20 above cannot tell, since more
than the fleet differs there.

**Setup.** n = 10; cases `data`, `data_slow`, `data_fast`, `data_calm`; only the number of trucks changes, M in {2, 3, 5, 7}. Drones, food, villages, chances and the random
numbers of a path stay the same. The fixed prices are computed again and rule D is tuned again for every M (500 paths, seed SEED + 1, procedure of `run_data_cases.py`).
3,000 new paths, seed SEED + 7, common to all cases and all M. Policies: look-ahead, fleet-blind look-ahead, fixed prices, rule D, all as above.
A second series repeats `data` with twice the food (F0 and F), because with more trucks food may become the bottleneck instead of trucks.

**Measures.** For each M, the relative saving s(M) = 1 - mean cost of look-ahead / mean cost of fixed prices, averaged over the four cases, and in the same way
b(M) = 1 - mean cost of look-ahead / mean cost of fleet-blind. Standard errors by bootstrap over paths (2,000 draws), one draw of paths being used for all cases, policies and M together.

**Tests.**
1. *A smaller fleet gains more* if s(2) - s(7) exceeds two standard errors and no step from one M to the next larger one raises s by more than two standard errors.
2. *The reason is the loss of trucks* if the same holds for b.
3. If s(7) - s(2) exceeds two standard errors, the opposite holds. In every other case the question stays open.

Absolute savings, each case alone and the series with twice the food are reported as description. If the absolute savings point the other way from s, the claim must
name the relative saving. Trucks sent to exposed villages in period 0 are reported next to the number of refuge villages, but are not evidence for the claim: once there are more
trucks than refuge villages, some must go elsewhere whatever the policy thinks.

**Known limits, noted before the run.** (a) With seven trucks and the usual food, food is the bottleneck: trucks are rarely all in use after period 0 and their fixed price is
zero in `data`. A small b(7) is then close to automatic, so test 2 alone says little more than that spare trucks make losses harmless. The series with twice the food, where trucks stay
scarce for longer, shows whether the pattern needs a shift from truck to food shortage. (b) The search for fixed prices stops with a small remaining gap for M = 2 and 3
(relative gap 0.004 and 0.009 in `data`; tolerance 0.001) and none for M = 5 and 7. A slightly weaker comparison policy at small M would favour the claim.

**Results** (`results/fleet_size.txt`; averages over the four cases, bootstrap standard errors in brackets).

| M | s: saving against fixed prices | b: saving against fleet-blind | fixed prices minus look-ahead |
|---|---|---|---|
| 2 | 1.6% (0.4) | 1.4% (0.4) | 0.78 (0.18) |
| 3 | 12.1% (1.3) | 11.7% (1.3) | 4.74 (0.53) |
| 5 | 1.8% (0.4) | 1.2% (0.3) | 0.46 (0.09) |
| 7 | -0.5% (0.4) | -0.1% (0.1) | -0.13 (0.09) |

s(2) - s(7) is 2.1 points (0.6), but s rises by 10.5 points (1.3) from two trucks to three, and b does the same. Tests 1, 2 and 3 all fail: *the question stays open*, and the claim that a
smaller fleet gains more may not be made. In `data` with seven trucks the look-ahead is worse than fixed prices by 0.57 (0.15), 2.4%, so it is not "never worse".
Twice the food gives the same shape: 1.3, 4.5, 0.7 and -0.8%.

### Why three trucks: a tie (found after the results, `results/tie_break.txt`)

With three trucks the fixed prices value "all trucks to exposed villages" and "all trucks to refuge villages" in period 0 within 0.001 of each other (of 35 to 59) in all four cases. The policy
picks one arbitrarily, and it is the bad one. Such ties are to be expected when prices are optimal (Brown and Smith, 2020), so more exact prices do not remove them.

*Fixed prices with a tie-break*: 0.02 times the chance that the truck is cut off is added to each option, which is small next to the priced costs and settles mainly ties. On the same paths:

| M | tie-break against fixed prices | look-ahead against tie-break |
|---|---|---|
| 2 | 0.0% (0.0) | 1.5% (0.4) |
| 3 | 10.2% (1.3) | 2.1% (0.4) |
| 5 | -0.1% (0.0) | 1.9% (0.4) |
| 7 | 0.0% (0.0) | -0.5% (0.4) |

A weight of 0.1 gives nearly the same. A tie-break toward risk (-0.02) with two trucks in `calm` costs 8.0 (0.7) more, 24%.

**Correction of the look-ahead results above.** The savings of 9 to 12% with n = 10 were measured correctly but are mostly not due to looking ahead with the whole fleet. On the same paths, against fixed
prices with the tie-break, the look-ahead saves 2.9% (`data`, difference 1.14 (0.27)), 2.4% (`slow`, 1.05 (0.29)), 0.1% (`fast`, 0.04 (0.20)) and 2.1% (`calm`, 0.58 (0.15)), and in `base` it is 0.8% worse
(0.38 (0.32)). With n = 20 no difference reaches two standard errors in either direction. The fleet-blind version starts from the same fixed prices, so its loss at three trucks is not clean
evidence for the value of seeing the fleet.

**What remains.** (a) Prices alone do not distinguish sending all trucks into danger from sending them to safety, although the simulated costs differ by about 10%; a tie-break toward safety removes most of
that loss at no computing cost. (b) Beyond that, the look-ahead saves about 2% with two to five trucks and nothing with seven. Against the tie-break policy the rule of test 1 would be met (2.0 points (0.6)
between two and seven trucks), but savings with two, three and five trucks cannot be told apart, and this comparison was chosen after seeing the results. Point (a) and the average of point (b) over
two to five trucks are tested on new paths in the next part; the result with seven trucks is not, and is tested in "Confirmation with exact prices". With n = 10 there are three refuge and three exposed villages, and whether the tie at three trucks depends on that mix is not known.

### Are such ties common, and does breaking them toward safety help? (written before running it)

**Setup.** n = 10; villages (safe, exposed, refuge) in the six new mixes (6,2,2), (2,4,4), (4,2,4), (4,4,2), (3,2,5), (3,5,2); M in {2, 3, 4, 5}; parameters `data`, `data_slow`, `data_fast`,
`data_calm`: 96 cases. Drones and food as before. The old mix (4,3,3), where the tie was found, is run as a reference (16 cases) and enters no test. 2,000 new paths, seed SEED + 8, common to all cases.
Policies: fixed prices; fixed prices with the tie-break toward safety (0.02) and toward risk (-0.02). In the 28 `data` cases (24 of them in new mixes) also the look-ahead, with rule D tuned per case as before.

**A case has a tie** if the two tie-breaks send different numbers of trucks to exposed villages in period 0 and the priced costs of the two choices, without the added term, differ by less than 0.01.

**Tests** (new mixes only; standard errors by bootstrap over paths, 2,000 draws, the same draw for all cases).
1. *Ties are common* if at least a quarter of the 96 cases have one.
2. *Safety is the right side* if, averaged over the cases with a tie, the relative saving of the safe against the risky tie-break exceeds two standard errors, and the safe one is worse by more than
   two standard errors in at most a tenth of these cases.
3. *The rule is worth adding* if its relative saving against plain fixed prices, averaged over all 96 cases, exceeds two standard errors.
4. *Looking ahead adds something* if its relative saving against the safe tie-break, averaged over the 24 `data` cases, exceeds two standard errors.

The weight 0.02 is kept from the runs above and not tuned. Ties by M, by mix and by parameters are reported as description.

**Results** (`results/tie_cases.txt`; bootstrap standard errors in brackets, which cover the simulated paths, not the choice of cases). All four tests hold.

| Test | Result | Verdict |
|---|---|---|
| 1. Ties are common | 29 of 96 cases (24 needed) | holds |
| 2. Safety is the right side | 8.0% (0.8) saved against the risky side; worse in 0 of 29 | holds |
| 3. The rule is worth adding | 0.8% (0.1) saved against fixed prices | holds |
| 4. Looking ahead adds something | 1.8% (0.3) saved against the safe tie-break | holds |

*What the averages hide (description, not tested).*
* Test 1 holds only because of three trucks, the fleet size at which the tie was first found: 5, 20, 4 and 0 of 24 cases with 2, 3, 4 and 5 trucks have one. Without three trucks it is 9 of 72, below a quarter. So
  *ties are common with three trucks in this design*, no more. Tests 2 to 4 hold without them too: 10.9% (0.9), 0.5% (0.1) and 1.6% (0.3). The four parameter sets share the same mixes, so the 96 cases are not 96 independent pieces of evidence.
* The 0.8% of test 3 comes from few cases. In 13 of the 29 ties plain fixed prices already take the bad side, and there the rule saves 5.6% (1.0), between 1.6 and 15.8%. In the other 16 they
  happen to take the good side and the rule changes nothing (0.0%), nor does it in the 67 cases without a tie (0.0%; at worst 0.3% more cost, in one case). The rule is a cheap protection against
  an occasional large loss, not a steady gain.
* The look-ahead beats the safe tie-break by more than two standard errors in 11 of 24 cases and is never worse by that much; single savings run from -1.1 to 5.9%.

*Limits.* All cases have ten villages, seven drones and the same food. The weight 0.02, the threshold 0.01 and the thresholds of the tests were chosen by us before the run. The search for
fixed prices aims at a gap of 0.001 but stops after 400 steps: in 7 of the 28 `data` cases (5 with two trucks, 2 with three) the gap is larger, up to 0.009. In a tie, which side plain fixed prices
take is thus an accident of the computation.

### Confirmation with exact prices (written before running it)

A review of everything above found four weak points. (a) Plain fixed prices were compared with rule D before the ties were known. On the old paths, fixed prices with the safe
tie-break are 2 to 4 percent cheaper than rule D with 10 villages, where plain fixed prices were up to 9 percent dearer (up to 12 percent on the paths of the data cases), so the conclusion "not better than rule D with 10 villages" may be wrong.
(b) The search for fixed prices often stopped before reaching its tolerance (7 of the 28 `data` cases of the last experiment; largest gap 0.9%). (c) Breaking ties at random or by a hand-made
rule is not the known remedy. Brown and Smith (2020) break them with the optimal *mixed* solution of the price problem. (d) The seven-truck result of the look-ahead has not been tested on new paths.

**Prices.** For all policies the prices are computed to a relative gap of 0.00001. A case that does not reach it is reported as such.
*Added before the run:* the search then continues until the value at the solution of the final linear program agrees with that program, because the weights below belong to that solution and not to
any other near-optimal prices.

**Mixed tie-break.** At the optimal prices each village has several best plans, and a weighted mixture of them uses the shared resources exactly as allowed on average. The weights are the multipliers of the cutting planes in
the final linear program. In every period each village draws an action from the mixture, given its own information state; a bonus of 0.01 is given to the drawn action, and the usual small integer program
chooses. The draws are fixed per path, village and period.

**Policies.** Plain fixed prices; safe (0.02) and risky (-0.02) tie-break; mixed tie-break; rule D with the parameters tuned earlier for the case; look-ahead.

**Part A.** The 96 new-mix cases of the last experiment, 1,000 new paths: plain, safe, risky, mixed. **Part B.** The ten cases of the first look-ahead experiment (n = 10 and 20; four data variants
and `base`), 2,000 new paths: plain, safe, mixed, rule D, and with n = 10 the look-ahead. **Part C.** n = 10, four data variants, M in {2, 5, 7}, 2,000 new paths: safe, mixed, look-ahead. All paths use seed SEED + 9.

**Tests** (average relative savings over the cases named; "clear" means beyond two bootstrap standard errors).
1. *With ties settled, prices beat rule D also with 10 villages:* safe against rule D over the four data cases with n = 10 is clearly positive, and in none of the four clearly negative. The same is asked for n = 20.
2. *Safety is the right side, with exact prices:* tests 2 and 3 of the last experiment, repeated on Part A. The number of ties is counted again, in all and by M; since the last experiment showed them mostly at
   M = 3, no claim that ties are common in general will be made whatever the count.
3. *Is the simple rule as good as the known remedy?* Safe against mixed over all 96 cases of Part A, and over its tie cases. If clearly positive the simple rule is better, if clearly negative the known remedy is better;
   otherwise no difference is shown.
4. *Looking ahead adds something at a given fleet size:* look-ahead against safe, over the four data cases, for M = 2, 3, 5 and 7 separately. Four tests, so a value must exceed 2.5 standard errors (Bonferroni, two-sided 5%).

#### Results (`results/confirm.txt`; all 118 price searches reached the tolerance)

Average relative savings, bootstrap standard errors in brackets.

| Test | Comparison | Result | Holds |
|---|---|---|---|
| 1 | safe against rule D, n = 10 | 4.6% (0.8); each of the four cases clearly positive, 3.2 to 5.5% | yes |
| 1 | safe against rule D, n = 20 | 6.5% (0.7); each of the four cases clearly positive, 5.0 to 8.0% | yes |
| 2 | safe against risky, 29 tie cases | 8.8% (1.3); clearly worse in none | yes |
| 2 | the same without M = 3, 9 tie cases | 11.6% (1.3); clearly worse in none | yes |
| 2 | safe against plain, 96 cases | 1.7% (0.3); without M = 3: 0.7% (0.1) | yes |
| 3 | safe against mixed, 96 cases | 1.5% (0.4) | simple rule better than this form of mixing (see also the next part) |
| 3 | safe against mixed, 29 tie cases | 4.3% (1.0) | simple rule better |
| 4 | look-ahead against safe, M = 2 | 1.0% (0.5), below 2.5 standard errors | no |
| 4 | look-ahead against safe, M = 3 | 1.6% (0.4) | yes |
| 4 | look-ahead against safe, M = 5 | 4.0% (0.5) | yes |
| 4 | look-ahead against safe, M = 7 | 0.1% (0.5) | no |

Mean cost in the four data cases with three trucks (n = 10) and seven trucks (n = 20):

| Case | plain | mixed | safe | rule D | look-ahead | lower bound |
|---|---|---|---|---|---|---|
| n10 data | 42.4 | 40.5 | 37.6 | 39.5 | 37.1 | 26.6 |
| n10 slow | 50.2 | 47.3 | 41.9 | 44.3 | 41.0 | 31.4 |
| n10 fast | 33.8 | 32.7 | 31.4 | 33.1 | 31.0 | 20.7 |
| n10 calm | 30.6 | 28.9 | 26.8 | 27.7 | 26.4 | 20.5 |
| n20 data | 69.2 | 68.0 | 66.8 | 71.7 | | 52.9 |
| n20 slow | 77.8 | 79.4 | 77.8 | 81.9 | | 63.1 |
| n20 fast | 55.7 | 54.5 | 54.4 | 57.9 | | 40.4 |
| n20 calm | 49.5 | 49.0 | 48.4 | 52.6 | | 41.8 |

**Reading (this replaces the earlier conclusions about fixed prices).**
* *Prices beat rule D, the best simple rule we found, also in the four data cases with 10 villages and three trucks (and in `base`: 5.4% (0.9)), once ties go to the safe side.* Rule D was not run with other fleet sizes here. The finding "not better than rule D with 10 villages" was an effect of the tie:
  plain fixed prices are again dearer than rule D there. Rule D was tuned on 500 paths per case; the safe rule has one number, 0.02, fixed before this run for all cases.
* *Ties* (in period 0, the only period where they were counted): the same 29 of the 96 cases as before, now with exact prices: 5, 20, 4 and 0 of 24 with 2, 3, 4 and 5 trucks. They are a matter of three trucks in this design. In 19 of the 29 plain fixed prices
  end up clearly on the wrong side or between, and there safe saves 8.3% (1.3); in the other ten and in the 67 cases without a tie it changes the average by less than 0.1%. (This split was made after the run.) One of the 67
  (`fast`, mix 6-2-2, four trucks) gains 4.3% although the first period is the same, so ties later in the horizon can matter too.
* *The mixed tie-break, in the form tested, is not enough with few trucks and 10 villages.* Tested was "Markov random mixing": each village draws for itself in every period. Brown and Smith (2020) name two more forms and use
  another, proportional assignment, in their own examples; the next part tests it. Averaged over the four data cases with 10 villages and three trucks, the mixed form saves 4.6% (0.9) against plain prices, and the safe rule saves 7.5% (1.3) against the mixed form; averaged over the four with 20 villages
  no difference between mixed and safe is shown (1.3% (1.0)). These three figures were computed after the run. A likely reason, not tested: the mixture uses the vehicles as allowed *on average*, and at a tie it still sends trucks where they may be
  cut off together. This does not contradict Brown and Smith, whose result is for a growing number of items, one shared resource and no loss of it.
* *The safe rule does not always win* (more on this in the next part). Against mixed it is clearly worse in 1 of the 96 cases (2.8% (1.4)) and, outside Part A, in `slow` with five trucks (3.5% (1.0)) and with seven (0.7% (0.3)).
* *Looking ahead* adds 1.6 percent with three trucks and 4.0 percent with five. With seven trucks nothing is found. With two trucks the 1.0% is not beyond the threshold, so the earlier "about 2 percent with two to five trucks"
  is supported for three and five trucks only. In no case is it clearly worse than the safe rule. No trend in the fleet size is claimed.
* *Distance to optimal:* in the 22 cases of Parts B and C at most 12 to 36 percent of the cost of the best policy tested could still be saved (cost minus bound, divided by cost; largest with two trucks; bounds in `results/open_points.csv`). How much of that is the bound's looseness is unknown.

*Limits.* All of this holds for this family of parameters, partly assumed, with six periods, 10 or 20 villages of three types and one starting state. Standard errors cover the random paths,
not the choice of cases; the look-ahead uses one seed for its simulated futures, and another seed moved mean costs by up to 1.1 in an earlier check. Tests 1 to 3 carry no allowance for multiple testing. The cases of Parts A to C are
those of earlier experiments, on new paths: this confirms the findings for those cases and does not extend them.

### Two open points: the usual form of mixing, and vehicle loss with ties settled (written before running it)

A second review found two gaps. (a) In their numerical examples Brown and Smith (2020) break ties by *proportional assignment* and report that it does slightly better than the form tested above. (b) The saving from
pricing vehicle loss was measured only between policies that leave ties to chance. The safe tie-break is itself a small charge on being cut off, so it may bring part of that saving without any price for loss.

**Proportional assignment.** The mixture is a set of complete plans with weights. At the start each village is given one plan for the whole horizon. Within a village type with m villages, plan k is given to floor(m x weight_k) villages, and the
remaining villages are drawn at random with the remaining weights, without giving one plan more than one extra village (systematic sampling). In every period the village's plan names one action for the state the village is in; that action gets the
bonus 0.01 and the usual integer program chooses. The assignment is drawn anew for each path. A plan is defined in every state, so no village is without a named action.

**No price for loss.** Prices and option costs are computed, to the same tolerance, without counting cut-off trucks and lost drones as used capacity (no charge for either). All else is as before: the true state is seen, and the real limits on trucks and
drones hold. Two versions: ties left to chance, and the safe tie-break (0.02 times the true chance that the truck is cut off).
*Correction, added after the run:* "the true state is seen" was worded wrongly. These policies see the same information as all the others (Section 3: headcounts, stocks and roads are hidden except for the news received) and plan with the correct chances that roads change. Only the charges are left out.

**Cases and paths.** The same 118 cases with exact prices; 1,000 paths in the 96 new-mix cases and 2,000 in the other 22; new paths, seed SEED + 10. In all cases: safe, mixed and proportional. In the 22 also: plain, and the two versions
without a price for loss. The output also gives the lower bound of each case, how many villages are in states that the mixture never reaches, and how often the program follows the named action.

**Tests** (average relative savings over the cases named).
5. *Safe against proportional:* over the 96 cases, over those with a tie in period 0, and over the four data cases with n = 20. Three tests: clear means beyond 2.4 standard errors (Bonferroni, two-sided 5%), either way; otherwise no difference is shown.
6. *Pricing vehicle loss still saves once ties are settled:* safe against the safe version without a price for loss, over the four data cases, for n = 10 with M = 2, 3, 5 and 7 and for n = 20. Five tests, 2.6 standard errors. Where it
   fails, no saving from pricing loss is claimed for that fleet size.

#### Results (`results/open_points.txt`; all price searches reached the tolerance)

Average relative savings, bootstrap standard errors in brackets.

| Test | Comparison | Result | Verdict |
|---|---|---|---|
| 5 | safe against proportional, 96 cases | 1.2% (0.3) | safe better |
| 5 | safe against proportional, 29 tie cases | 4.7% (0.7) | safe better |
| 5 | safe against proportional, n = 20, four data cases | 0.2% (0.8) | no difference shown |
| 6 | loss priced against not, both with safe tie-break, n = 10, M = 2 | 20.1% (1.4) | pricing saves |
| 6 | the same, M = 3 | 20.7% (1.4) | pricing saves |
| 6 | the same, M = 5 | 0.9% (0.3); from -5.1 to 4.5% over the four cases | pricing saves, little |
| 6 | the same, M = 7 | -0.1% (0.1) | no saving claimed |
| 6 | the same, n = 20 | 13.1% (0.8) | pricing saves |

**Reading.**
* *Pricing vehicle loss matters much with few trucks.* It saves on average about 20 percent with two and three trucks for 10 villages and 13 percent with seven for 20, also when ties are settled. The safe tie-break does not replace it: added to prices without
  loss it changes nothing (0.0%). With five trucks the average saving is under 1 percent, and in `slow` pricing the loss costs 5.1 percent more than not pricing it. With seven trucks for 10 villages it makes no difference.
* *The safe rule is better than both forms of mixing where there are ties and few trucks, not everywhere.* (The splits in this paragraph were made after the run.) By fleet size in the 96 cases, safe against proportional: 1.9% (0.3), 3.3% (0.7), 0.4% (0.4) and -0.8% (0.4) with 2, 3, 4 and 5 trucks. In
  the 67 cases without a tie in period 0 there is no difference on average (-0.3% (0.3)). In single cases the safe rule costs more, by up to 9.8 percent. Averaged over the four data cases with five trucks the safe rule costs 1.7% (0.7) more than the proportional and 1.9% (0.7) more than the mixed form (in `calm` it costs less than the proportional form);
  on the paths of the previous part the average difference to the mixed form was small there.
* *Proportional against mixed:* 0.4% (0.3) over the 96 cases (computed after the run), no difference shown.
* *Following the mixture:* where a village has a named action, the integer program follows it in about 75 percent of cases with both forms. In the mixed form about 6 percent of villages on average (up to 17 percent in a case, averaged over the periods)
  are in states that the mixture never reaches and have no named action.
* *Rule to keep:* prices that include vehicle loss, with ties broken toward safety, when trucks are scarce. With many trucks neither the loss price nor the way to break ties matters much, and the safe rule can cost a little.

*Limits.* As in the previous part. Trucks per village and the number of villages were not varied separately.

### Revision: further cases, separate charges and exact tie-breaks

Plan, deviations and a table of results are in `REVISION.md`. They limit what was said above. The saving from pricing vehicle loss comes almost entirely
from trucks. It is about 20 percent with few trucks and villages that start alike, 7.9 percent when villages start differently and 2.9 percent when the
parameters vary as well. Ties are frequent only when villages are alike. The exact optimum of 84 small instances replaces the earlier six: the safe price
policy is 6.3 percent above it on average and 43 percent in the worst instance, and the bound is 37 percent below it on average.

### Second round: villages that differ, weights, crossing closure chances

Plan and results are in `REVISION.md`, section "Second round". Against the simple rule, tuned for every case, safe prices save 2.5 percent with different starts and
4.4 percent where all is varied; prices without loss charges are 6.0 percent worse than the rule in the first group. The gain against proportional assignment is
below half a percent. Charging for loss shifts hunger to exposed villages; a weight of 1.25 on their hunger undoes most of the shift and keeps most of the saving.
Looking at joint losses instead of the average loss changes decisions noticeably only where closure chances cross, and its gain there is not clear.

## 7. Closest work found so far

* Van Steenbergen, Van Heeswijk and Mes (2025; read in full in the arXiv version): multi-period allocation of scarce relief with trucks and drones,
  uncertain supply and demand, and deprivation costs. Deliveries always arrive, vehicles are not limited, past demand and stocks are known, demand varies
  around a mean or a known curve. Disruption of the infrastructure is named as future work.
* Li, Song and Li (2026; read in full apart from the supplementary files): trucks and drones on a flooded road network known only as a belief, with a
  decision when a drone flight should inspect a road instead of delivering. Recovery is monotone (their equation 1): a road that has reopened stays open.
  Demand nodes have a fixed quantity and a release stage, and the model has no loss of vehicles. Non-monotone recovery and stochastic demand release are
  covered by robustness checks (their Section 6.7), whose details are in supplementary files that were not read.
* Neugebauer, Otto and Schmidt (2026; partly read): drones find which villages need supplies; roads are not damaged.
* Escribano Macias et al. (2020; abstract only): drones survey damaged roads, combined with vehicle routing.
* Castro, Bodur and Song (2026; model part read in the arXiv version): hurricane relief before landfall with a Markov storm state; demand, production cost and transport cost depend on the
  storm state. Roads do not close and vehicles are not lost.

No paper found combines a common water process for headcounts and roads that can flood again, old news, and vehicles
that are cut off or lost. This is a search result, not a proof of novelty. The papers above that were not read in full and
the scenario-based literature, where dependence can enter through the scenarios, must be read before any claim.

(Written before the revision runs; see the subsection on the revision above for the limits found there.)
**What can be claimed.** The method consists of known parts (Section 5). The candidates for a contribution are the model, the prices of the two kinds of vehicle loss, Proposition 1, and what the
experiments show about when these matter: in the four data cases tested pricing vehicle loss saves on average 13 to 21 percent (8 to 24 in single cases) when trucks are scarce (two or three for 10 villages, seven for 20), and under 1 percent (-5 to 5 in single cases) with five or seven trucks for 10 villages; when trucks are scarce, price ties should go to the side that keeps trucks. They rest on parameters that are partly assumed, six periods and at most 20 villages, and the distance to optimal is only
bounded (at most 12 to 36 percent). A referee can hold all of this against the work.

### References

* Adelman, D. and Mersereau, A. J. (2008). Relaxations of weakly coupled stochastic dynamic programs. *Operations Research* 56(3), 712-727.
* Bertsekas, D. P. and Castañon, D. A. (1999). Rollout algorithms for stochastic scheduling problems. *Journal of Heuristics* 5(1), 89 ff. doi:10.1023/A:1009634810396.
* Brown, D. B. and Smith, J. E. (2020). Index policies and performance bounds for dynamic selection problems. *Management Science* 66(7), 3029-3050. doi:10.1287/mnsc.2019.3342.
* Brown, D. B. and Zhang, J. (2022). Dynamic programs with shared resources and signals: dynamic fluid policies and asymptotic optimality. *Operations Research* 70(5), 3015-3033. doi:10.1287/opre.2021.2181.
* Castro, M. P., Bodur, M. and Song, Y. (2026). Markov chain-based policies for multistage stochastic integer linear programming with an application to disaster relief logistics. *Manufacturing & Service Operations Management* 28(3), 956-974. doi:10.1287/msom.2023.0658. arXiv:2207.14779.
* Chang, H. S., Givan, R. and Chong, E. K. P. (2004). Parallel rollout for online solution of partially observable Markov decision processes. *Discrete Event Dynamic Systems* 14(3), 309-341.
* Escribano Macias, J., Goldbeck, N., Hsu, P.-Y., Angeloudis, P. and Ochieng, W. (2020). Endogenous stochastic optimisation for relief distribution assisted with unmanned aerial vehicles. *OR Spectrum* 42(4), 1089-1125. doi:10.1007/s00291-020-00602-z.
* Esary, J. D., Proschan, F. and Walkup, D. W. (1967). Association of random variables, with applications. *Annals of Mathematical Statistics* 38(5), 1466-1474.
* Gast, N., Gaujal, B. and Yan, C. (2022). Reoptimization nearly solves weakly coupled Markov decision processes. arXiv:2211.01961.
* Hawkins, J. T. (2003). A Langrangian decomposition approach to weakly coupled dynamic optimization problems and its applications. PhD thesis, MIT. (The spelling is that of the title.)
* Li, H., Song, X. and Li, Y. (2026). Bayesian active verification of lifeline roads for risk aware emergency logistics with trucks and drones. *Discover Artificial Intelligence* 6, 962. doi:10.1007/s44163-026-02033-1.
* Neugebauer, A., Otto, A. and Schmidt, M. (2026). The relief distribution problem with trucks and drones under incomplete demand information. arXiv:2603.23135.
* Van Steenbergen, R. M., Van Heeswijk, W. J. A. and Mes, M. R. K. (2025). The stochastic dynamic postdisaster inventory allocation problem with trucks and UAVs. *Transportation Science* 59(2), 360-390. doi:10.1287/trsc.2023.0438. arXiv:2312.00140.

## 8. Not in the model yet

Unknown surge probabilities (the parameters are assumed known), a cap on total population, people leaving a village,
several food types, several stops per trip. Data on arrivals in the first days and on drone losses in storms were not found.
