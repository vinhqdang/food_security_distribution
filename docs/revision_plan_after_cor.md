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
- Dockside rationing carries no cost in the simulator. This favours unbuffered supply, so finding 1 may weaken or reverse once rationing is priced.

## 3. Proposed paper

**Question:** When does a privacy-protected demand signal improve a scarce-resource allocation over public data alone?

**Working title:** *When Is Private Demand Data Worth Using? Allocation under Differential Privacy*

**Candidate answer, to be proved and tested:** The noise itself is not the obstacle, since a correctly weighted signal can be discounted. The obstacle is learning the weight from few noisy periods. For a Gaussian signal with variance v, noise variance s and M periods, the relative standard error of the deconvolved variance is approximately sqrt(2/(M-1)) (1 + s/v), before truncation at the floor. It grows without bound as privacy tightens or tracts get smaller.

**Theory to develop** (none of this is proved yet):

1. The cost of a plug-in policy relative to the correctly weighted policy, as a function of s/v and M.
2. A threshold on s/v and M beyond which the plug-in policy does worse than public data alone.
3. A deployable rule that shrinks the variance estimate toward a public or pooled value, with a guarantee relative to the public-data policy.

Item 3 is the main methodological contribution. If it cannot be shown to beat both the plug-in policy and the public-data policy, the paper should be positioned as an empirical and managerial study instead. Novelty must be checked against Hsieh and Gan (arXiv:2509.01076), who treat DRO with a known noise model.

**Keep:** the allocation model, the four regions, the privacy accounting (as a cited building block) and the equity results, as an application outcome.

**Move to an appendix or cut:** the national audit, the semismooth Newton solver and its scalability tests, the dual subsidy corollary, the Scarf relaxation and the clipping calibration.

**Target:** about 25-30 pages, two or three main results, five or six policies, three experiments.

## 4. Order of work

1. Price dockside rationing and rerun the factorial.
2. Build and test the pooled-variance rule, varying M, epsilon and the bias of the public baseline.
3. Prove items 1-2 for the single-tract problem, then item 3.
4. Write the new manuscript from a blank outline, not by trimming the COR version.
