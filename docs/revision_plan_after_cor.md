# Revision Plan after the COR Rejection (CAOR-D-26-04333)

## 1. What the editor said, and whether it holds

| Criticism | Assessment | Response |
| :--- | :--- | :--- |
| No clear research focus; too many components | Valid. The paper has three contributions, eleven policies and six experiments, and no single question. | Rebuild around one question (Section 3). |
| Connections among components insufficiently developed | Valid. The components were never separated experimentally. | New factorial audit (Section 2). |
| Too much terminology and too many acronyms | Valid. | Drop the PPERM names, "paradox", "pathology" and "double-buffering". |
| Two-regime behaviour follows from classical results | Valid. The paper itself cites Scarf (1958) and Natarajan et al. (2018) for it. Das, Dhara and Natarajan (arXiv:1806.05379) give a general zero-order threshold. | Use as cited background, not as a contribution. |
| Convergence analysis covers only an idealized algorithm | Valid. Theorem 2(iii) says so. Algorithm 1 uses fixed floors and at most three inner passes. | Remove the solver from this paper. |

Two closely related papers were not cited and must be:

- Chen and Chua, "An Algorithmic Approach to Managing Supply Chain Data Security: The Differentially Private Newsvendor", *Operations Research* 74(2), doi:10.1287/opre.2024.1213.
- Zhao, Zhou and Wang, "Private Optimal Inventory Policy Learning for Feature-Based Newsvendor with Unknown Demand", *Management Science* 71(7), 2025, arXiv:2404.15466.

## 2. A problem the editor did not raise

At epsilon = 0.5 the submitted method costs more than sharing no data ($166,782 against $156,828 per week). That comparison changed the data, robustness, supply buffer, equity weights and nutrition floor together. `src/experiments/run_information_value_audit.py` separates demand information from supply treatment, with the same objective and constraints in every cell except the original no-sharing baseline. It uses the same 40 clusters and reproduces the archived costs of both policies.

Mean weekly social cost ($):

| Demand information / supply treatment | eps 0.1 | 0.25 | 0.5 | 1.0 | 2.0 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Original no-sharing baseline | 156,828 | 156,828 | 156,828 | 156,828 | 156,828 |
| No live data, robust / mean supply | 150,031 | 150,031 | 150,031 | 150,031 | 150,031 |
| No live demand data, robust / filtered supply | 152,585 | 149,628 | 147,648 | 145,472 | 143,691 |
| Private, estimated moments / Cantelli buffer (submitted method) | 226,909 | 187,186 | 166,782 | 151,350 | 139,323 |
| Private, estimated moments / filtered supply | 182,869 | 158,110 | 146,764 | 138,075 | 131,269 |
| Private, calibrated moments / filtered supply | 152,427 | 148,414 | 143,713 | 136,993 | 130,850 |

Findings (95% cluster-bootstrap intervals for all contrasts are in `results/information_value_contrasts.csv`):

1. **The Cantelli buffer accounts for the loss to no-sharing.** At epsilon = 0.5 it adds $20,018 per week relative to filtered supply. It also cuts dockside rationing from 652 to 136 cases per week.
2. **The 11-31% savings depend on weak baselines.** With filtered supply, private demand data saves $884 [472, 1,298], or 0.6%, over a robust policy without live demand data at epsilon = 0.5. In Appalachia it costs $677 more.
3. **Estimating the moments from 16 noisy weeks can make private data harmful.** With filtered supply, using private demand data with estimated moments adds $8,482 at epsilon = 0.25 and $30,284 at epsilon = 0.1.
4. **With calibrated moments, private demand data lowered cost at every epsilon tested**: by $158 at 0.1, $3,935 at 0.5 and $12,841 at 2.0 (filtered supply).

Limits on these findings:

- The calibrated and static robust cells use the simulator's nominal variance, and the calibrated cell also uses its 68/32 signal split. They are benchmarks, not deployable methods. The submitted method also hard-codes that split (0.47).
- Realized demand variance is 15-18% below the nominal value.
- "Estimated" and "calibrated" differ in both the shrinkage weight (mean) and the ambiguity variance. The gap cannot be attributed to variance alone.
- Public baselines equal the simulator's centres, up to about 1%, which favours every policy that relies on them.
- Dockside rationing carries no cost in the simulator. This favours unbuffered supply, so finding 1 depends on the price of rationing (Section 4).

## 3. Proposed paper

**Question:** When does a privacy-protected demand signal improve a scarce-resource allocation over public data alone?

**Working title:** *When Is Private Demand Data Worth Using? Allocation under Differential Privacy*

**Candidate answer, to be proved and tested:** The noise itself is not the obstacle, since a correctly weighted signal can be discounted. The obstacle is learning the weight from few noisy periods. For a Gaussian signal with variance v, noise variance s and M periods, the relative standard error of the deconvolved variance is approximately sqrt(2/(M-1)) (1 + s/v), before truncation at the floor. It grows without bound as privacy tightens or tracts get smaller.

**Theory to develop** (status in Section 5; numerical evidence is in Section 4):

1. The cost of a plug-in policy relative to the correctly weighted policy, as a function of s/v and M.
2. A threshold on s/v and M beyond which the plug-in policy does worse than public data alone.
3. A deployable rule that shrinks the variance estimate toward a public or pooled value, with a guarantee relative to the public-data policy.

Item 3 is the main methodological contribution. If the deployable rule cannot be shown to beat both the plug-in policy and the public-data policy, the paper should be positioned as an empirical and managerial study instead. Novelty must be checked against Hsieh and Gan (arXiv:2509.01076), who treat DRO with a known noise model.

**Keep:** the allocation model, the four regions, the privacy accounting (as a cited building block) and the equity results, as an application outcome.

**Cut** (ITOR does not accept supplements): the national audit, the semismooth Newton solver and its scalability tests, the dual subsidy corollary, the Scarf relaxation and the clipping calibration.

**Target:** at most 30 pages, proofs included, two or three main results, five or six policies, three experiments.

## 4. Results of the first two steps

**Target journal:** *International Transactions in Operational Research* (Wiley / IFORS).

### Price of dockside rationing

At epsilon = 0.5 the Cantelli buffer pays for itself only if each rationed case costs more than $38.8 on top of the shortage already charged (20,018 / 515.5 cases). The perishable shortage penalty in the model is $28.

### Variance rule with data-based demand

`src/experiments/run_empirical_demand.py` replaces the original demand model. Weekly demand known before dispatch is either gamma or resampled from the observed pantry series, and demand after dispatch is gamma. Nine configurations cover history length, wrong public baselines, unequal volatility across tracts, and a demand level that drifts over time. Results: `results/empirical_demand_rule.csv` and `results/empirical_demand_contrasts.csv` (40 paired clusters per configuration, no failed solves). They supersede `results/pooled_variance_*.csv`, which used the earlier synthetic demand.

Difference in mean weekly cost ($, negative is cheaper). Ranges cover the nine configurations.

| eps | Adaptive rule vs public data, pantry data | Range | Adaptive vs plug-in, range | Direct release (25% of budget) vs adaptive, range |
| :--- | ---: | ---: | ---: | ---: |
| 0.1 | +894 | -2,654 to +1,617 | -39,317 to -24,206 | -2,700 to -285 |
| 0.25 | -1,992 | -7,866 to -1,992 | -13,174 to -5,160 | -2,185 to +614 |
| 0.5 | -6,009 | -16,301 to -6,009 | -5,199 to -394 | -973 to +1,627 |
| 1.0 | -11,826 | -26,875 to -11,826 | -2,762 to +179 | +198 to +1,859 |
| 2.0 | -17,052 | -34,993 to -17,052 | -1,251 to +108 | +569 to +1,229 |

- For epsilon of 0.25 and above, the adaptive rule beats public data in all nine configurations, and every 95% interval excludes zero. At 0.1 it loses in six, ties in two and wins in one.
- The direct release beats the adaptive rule at epsilon = 0.1 in all nine configurations. With unequal volatility it also does so at 0.25 and 0.5. Elsewhere it costs more, because it uses part of the weekly budget.
- Gamma and pantry-based demand lead to the same conclusions.

Limits to state in the paper:

- "Public data" is given the simulator's nominal variance, which is the true variance except when volatility is unequal. It is a strong benchmark, not a deployable one. The public mean is exact unless a configuration changes it.
- With unequal volatility, a public policy that knows each true variance beats both private rules at epsilon = 0.1 and 0.25 and loses from 0.5.
- In the drift configuration no policy updates the public mean. Part of the gain there comes from the signal tracking the level.
- Only the demand known before dispatch is resampled from data. With unequal volatility a floor on that demand binds in about 1% of draws and lowers its variance by about 9%.
- Weeks are independent in these nine configurations. Correlated weeks are tested below.
- The privacy guarantee is per weekly record, not per household over time.
- The shrinkage weight of the direct release uses a sampling variance for normal weeks that ignores the skewness of A. The error is at most 0.3% at the noise levels used here.
- Intervals are conditional on the four regions and are not adjusted for multiple comparisons.
- Shrinking variances is a standard statistical idea. The contribution has to be the decision-level result: when a private signal is worth using, and what guarantee the rule gives.

### Sensitivity to the variance split and to correlated weeks

Same script with `--suite sensitivity`; results in `results/demand_sensitivity_rule.csv` and `results/demand_sensitivity_contrasts.csv`. Eight further configurations with M = 16. The rules always assume that 68% of demand variance is known before dispatch (ratio 0.47).

Adaptive rule minus public data, mean weekly cost ($):

| Configuration | eps 0.1 | 0.25 | 0.5 | 1.0 | 2.0 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Base (true share 68%, independent weeks) | +804 | -2,226 | -6,467 | -12,491 | -17,837 |
| True share 40% | +937 | -847 | -2,827 | -6,142 | -9,573 |
| True share 55% | +884 | -1,540 | -4,702 | -9,467 | -13,959 |
| True share 85% | +802 | -3,273 | -9,172 | -16,967 | -23,416 |
| Weekly correlation 0.3 | +738 | -2,315 | -6,596 | -12,669 | -18,068 |
| Weekly correlation 0.6 | +617 | -2,354 | -6,564 | -12,591 | -17,971 |
| True share 40%, correlation 0.6 | +731 | -968 | -2,973 | -6,208 | -9,557 |
| Pantry data, correlation 0.3 | +847 | -2,014 | -6,071 | -11,958 | -17,205 |
| Unequal volatility, correlation 0.3 | +1,352 | -4,097 | -10,059 | -15,825 | -19,961 |

- The main conclusion holds in all eight new configurations: the adaptive rule loses at epsilon = 0.1 and beats public data from 0.25, and every 95% interval excludes zero.
- The true share matters mainly because it sets how much there is to learn before dispatch. At 40% the gain is about half of the base gain.
- Assuming the wrong share costs little by itself. Compared with the same rule using the true share, it adds $63-245 per week at a true share of 85%. At 40% and 55% the wrong value is even slightly cheaper, because it gives a smaller buffer. Realized average cost is not the guaranteed cost of the theory, so this does not contradict Corollary `cor:split`, which gives limits for staples at a share of 40%.
- The direct release (25% of budget) beats the adaptive rule at epsilon = 0.1 in all eight configurations. Against public data at 0.1 it wins in six and ties at true shares of 40% and 55%.
- Correlated weeks bias the direct release downward: the estimated variance is about 0.69 of the true value at a correlation of 0.3 and 0.40 at 0.6. At correlation 0.6 its extra cost over the adaptive rule at epsilon of 0.25 and above rises from $329-1,262 to $633-2,147. The adaptive rule is almost unaffected.
- No rule forecasts from past weeks, so with correlated weeks the comparison is only among rules that do not forecast.

### Attaching a variability figure to every pair of weeks

Policies `wshrunk_b25`, `wshrunk_b50` (adaptive) and `weekly_b25` (no shrinkage) in the same script, for all 17 configurations. A share of 25% or 50% of the budget pays for one noisy absolute change per pair of weeks. No failed solves.

Difference in mean weekly cost ($). "Pantry data" is the base configuration; ranges cover all 17.

| eps | 25% share vs adaptive rule, pantry data | Range | vs one release at the end, range | vs public data, range |
| :--- | ---: | ---: | ---: | ---: |
| 0.1 | +603 | -119 to +1,466 | +446 to +3,442 | -2,084 to +3,084 |
| 0.25 | +595 | +367 to +2,170 | +85 to +4,117 | -6,804 to -472 |
| 0.5 | +1,013 | +554 to +2,608 | +33 to +3,344 | -14,642 to -2,080 |
| 1.0 | +1,223 | +760 to +2,283 | -23 to +1,725 | -25,003 to -4,934 |
| 2.0 | +902 | +636 to +1,547 | -64 to +662 | -33,748 to -8,514 |

- With a 25% share it never beats the adaptive rule that uses reports alone. With a 50% share it does so only at epsilon = 0.1 with unequal volatility (2 of 17), and one release at the end is still better there.
- One release at the end is better at epsilon of 0.1 and 0.25 in all 17 configurations. From 1.0 the two are close unless volatility is unequal.
- Without shrinkage it loses to public data at epsilon = 0.1 and 0.25 in all 17.
- A likely reason, not tested: the adaptive rule already pools many tracts, so estimating the variance is no longer the bottleneck and the budget taken from the weekly reports is a net cost.
- Conclusion: this option closes a gap in the theory. It is not a rule to recommend.

## 5. Theory: what is proved

Draft: `manuscript_itor/theory_body.tex` (compile `theory_note.tex`). Numerical checks: `src/experiments/check_theory_section.py`. One location, no capacity limits. Let r be the ratio of noise variance to signal variance and M the number of past private reports.

1. An exact formula for the guaranteed cost of using a wrong variance. With the right variance, the private signal always helps, however strong the noise.
2. Against a public benchmark that knows the true variance, the plug-in rule needs history of order r^3, that is epsilon^-6. The limit constant is explicit.
3. Against a public benchmark that must use the same estimate, a history growing faster than r^2 (epsilon^-4) is sufficient.
4. If each location releases one private measure of its weekly changes, the history needed falls to order r (epsilon^-2). Weekly reports are worth their share of the budget only when the history is long enough; otherwise the location should release its variability alone.
   - Released every B weeks, the history needed is of order r + r^2/B for B up to order r. One figure per pair of weeks (B = 2) gives r^2, that is epsilon^-4 (`src/experiments/check_theory_release_frequency.py`). It beats reports alone in the numerical table at r of 30 and above, not at r of 10 and below.
   - With normal past demand, the r^3 of item 2 cannot be lowered uniformly near a given variance by any other estimator from the same reports. This is asymptotic. No lower bound is proved for the releases.
5. A wrong assumed split of the variance matters through the implied total variance. The signal helps up to a noise ratio with an explicit approximation (`src/experiments/check_theory_split.py`).
6. Pooling N similar locations divides the history needed per location by about N. An adaptive rule has an error bound no larger than local-only or pooled-only estimation. This assumes that the shrinkage weight is known and holds on average over locations.

None of these results assumes normal demand. Items 2 and 3 need independent weeks and finite sixth moments. Item 4 also needs one constant that describes the shape of demand. Independent checks found no error in the theorems.

**Demand data.** Three weekly pantry series and 67 monthly Virginia series were collected (`data/processed/pantry_demand/`, analysis in `src/data/fit_pantry_demand.py`). Gamma demand fits better than normal demand at all three weekly sites, but no single family fits best everywhere, and the tests against normality depend on how the level is modelled. Weekly variability is 28-43% at the two pantries and 14% at the large site. All series record people served, not need.

**Weak point of the direct release.** It is biased if the assumed shape is wrong or if consecutive weeks are correlated. For staples the signal then stops helping at r of about 18 at AUMC and 8 at Mesa (37 without two holiday weeks). The limits for perishables are about 120, 57 and 240.

Open points:

- No guarantee yet for the rule used in the experiments, which estimates its weight.
- The class of distributions allows noise that depends on demand. With independent noise the cubic rate appears to hold with about half the constant (numerical evidence only).
- The results assume that realized demand is never released without noise. If it were, far less history would be needed.
- The split between demand known before dispatch and demand after dispatch (0.68/0.32) cannot be identified from the data found.

## 6. ITOR requirements

- At most 30 pages, proofs included. Supplemental files for review are not accepted. ITOR LaTeX class.
- Abstract of at most 150 words, at most 10 keywords, ORCID, full author details on the title page.
- Single-blind review. Harvard references. No footnotes. Preprints allowed.
- The author page has no AI-use rule of its own, so Wiley's general policy applies ([current page](https://authors.aws.wiley.com/ethics-guidelines/index.html), checked December 2026):
  - Use of AI tools to substantially edit, develop or translate any part of a manuscript must be disclosed at submission and described in the manuscript. Spelling, grammar and general editing are exempt. Wiley may ask for a missing disclosure during review or after publication.
  - Authors should record each tool, its purpose, whether it affected key arguments or conclusions, and how they checked the output. An AI tool cannot be an author. The journal's editor decides what is permissible.
  - Wiley's [April 2025 version](https://the-hospitalist.org/wp-content/uploads/2025/04/Wiley-AI-Guidelines.pdf) names the Methods section, a disclosure or the Acknowledgements as the place. It also bars generative tools from creating, altering or manipulating original research data and results. That sentence was not found in the current text, which could not be read in full. Treat it as still in force.

## 7. Order of work

1. Done: price of dockside rationing, the variance rule, and the first theory draft.
2. Done: direct private release and data-based demand, in theory and in the simulation.
3. Done: sensitivity to the 0.47 ratio and to correlated weeks. Still open: a fallback to public data at very low epsilon.
4. Done: novelty check (Section 8).
5. Done: a variability figure with every pair of weeks, in theory and in the simulation.
6. Write the new manuscript from a blank outline, not by trimming the COR version.

## 8. Novelty check (December 2026)

**Method.** Searches of arXiv and the web on private inventory control, allocation under privacy, noisy-data optimization, private variance estimation and forecast combination. The arXiv papers below were read in the parts relevant to our claims. Chen and Chua, Smith and Wallis, and Claeskens et al. were read only as abstracts. arXiv coverage is good and journal coverage is limited, so this is not proof that no earlier result exists.

**Outcome.** No paper was found with our decision-level result. Two of our ingredients are already known and must not be claimed.

| Our claim | Closest work | Position to take |
| :--- | :--- | :--- |
| When a noisy private signal beats public data for an inventory decision, with the history needed (r^3 against a known variance; more than r^2 is enough when both rules estimate it) | None found | Main contribution |
| Choice between weekly reports and releasing variability alone under one budget | None found. Cai and Li (arXiv:2612.34285) study which statistic is best to release, for estimation error and not for a decision | Contribution, narrower |
| Estimating a variance from additive-noise reports is costly, and releasing a dedicated statistic removes the penalty | Issartel and Roueff (arXiv:2608.24847, Prop. 1): locally private reports of a threshold indicator estimate a Gaussian variance with effective sample size N eps^2 | **Known in statistics.** Claim only the consequence for the decision |
| A plug-in weight estimated from little data can lose to a simple rule | Smith and Wallis (2009); Claeskens et al. (2016); Qian et al. (arXiv:1505.00475) | **Known in forecasting.** Cite as the general mechanism. Ours adds the buffer, the privacy noise and explicit limits |
| Shrinkage of private outputs | Balle and Wang (2018), cited in Kim, Park and Jung (arXiv:2606.21107) | Known. Do not claim |

**Other papers to cite and distinguish**

- Chen and Chua (*Operations Research* 74(2)); Zhao, Zhou and Wang (arXiv:2404.15466): protect the historical data behind a learned order policy, with a trusted curator in the latter. The benchmark is the non-private policy, not public data.
- Jacobsen and Kohli (arXiv:2604.15596): private aid allocation, individual against unit-level targeting. The nearest in motivation. It has regret bounds and no demand uncertainty, buffer or variance learning.
- Hsieh and Gan (arXiv:2509.01076): known noise distribution, compared with treating noisy data as clean. No comparison with ignoring the data. Its title claim concerns the robust optimal value, so it does not contradict our results.
- Sen et al. (arXiv:2611.34495): fuses several sources, including private summary statistics, in robust optimization, with a newsvendor experiment on corrupted histories. No threshold for when a source should be ignored.
- Kovacevic et al. (arXiv:2610.02578): predicts when private external data improve a ridge regression. The closest question outside operations. It assumes population quantities estimated from non-private data, which is the step we study.
- Das and Drechsler (arXiv:2609.09516): treats variance components as known and names private variance estimation as the main open step. This supports our motivation.
- Rampazo et al. (*ITOR*, doi:10.1111/itor.70252): food bank allocation in the target journal.

**Consequences for the manuscript**

1. Lead with the decision threshold. Present the epsilon^-2 result as an application of a known estimation principle.
2. Done: the missing alternative, a private variability figure sent with the regular reports, is proved to need history of order r^2 and simulated (Sections 4 and 5).
3. State the limits of the r^3 result: it holds for rules that estimate the variance from noisy reports, and the lower bound is asymptotic and assumes normal past demand.
