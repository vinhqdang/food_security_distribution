# Submission History

**Author:** Quang-Vinh Dang (British University Vietnam, `vinh.dq4@buv.edu.vn`, ORCID: `0000-0002-3877-8024`)  
**Repository:** https://github.com/vinhqdang/food_security_distribution

---

## Timeline Summary

| # | Journal | Manuscript ID | Date Submitted | Decision / Status | Git Reference |
| :-: | :--- | :--- | :---: | :--- | :--- |
| 1 | *International Journal of Physical Distribution & Logistics Management* (IJPDLM, Emerald) | `IJPDLM-11-2026-0892` | 2026-11-30 | Desk Rejected (scope/fit: primary contribution in mathematical optimization & computational simulations rather than empirical SCM theory) | `manuscript_ijpdlm/` |
| 2 | *INFORMS Journal on Computing* (IJOC) | `JOC-2026-12-OA-2947` | 2026-12-10 | Desk Rejected (Area Editor: Prof. Jim Luedtke; contributions/exposition not competitive for IJOC prior to algorithmic & nonnegative-support upgrade) | `manuscript_ijoc/` |
| 3 | *Computers & Operations Research* (COR, Elsevier) | `CAOR-D-26-04333` | 2026-12-20 | Rejected after initial editorial evaluation (Editor-in-Chief: Francisco Saldanha da Gama; unclear focus, limited methodological novelty, convergence analysis only for an idealized algorithm) | Tag [`COR-submission-v1.0`](https://github.com/vinhqdang/food_security_distribution/tree/COR-submission-v1.0) (`9317e33`) |

---

## Submission Details

### 3. *Computers & Operations Research* (COR) — 2026-12-20
- **Title:** *Nonnegative-Support Deconvolved DRO and a Constrained Semismooth Newton Augmented Lagrangian Algorithm for Privacy-Aware Food-Bank Allocation*
- **Manuscript ID:** `CAOR-D-26-04333`
- **Outcome:** Rejected without external review. Assessment and next steps: [`docs/revision_plan_after_cor.md`](docs/revision_plan_after_cor.md).
- **Package:** `manuscript_cor/COR_Manuscript.pdf` (50 pp., `elsarticle`, PDF-1.4 linearized), `manuscript_cor/COR_Cover_Letter.pdf`, `manuscript_cor/COR_Highlights.txt`, `manuscript_cor/COR_EditorialManager_Submission_Package.zip`
- **Release Tag / Commit:** `COR-submission-v1.0` (`9317e33`)
- **MSC Classifications Selected:**
  - `90C15` — Stochastic programming
  - `90C25` — Convex programming
  - `90C06` — Large-scale problems
  - `90B06` — Transportation, logistics
  - `90C90` — Applications of mathematical programming
- **Major Upgrades over Prior Submissions:**
  1. **Lifted Nonnegative-Support ($D \ge 0$) Moment-DRO & Two-Regime Privacy Pathology:** Analyzes both double-buffered over-allocation spoilage ($\Sigma < \frac{p_k}{h_k}\mu^2$) and discontinuous allocation collapse ($q^* = 0$ when $\Sigma > \frac{p_k}{h_k}\mu^2$), building on Scarf (1958) and Natarajan, Sim, & Uichanco (2018), with adaptive effective nutritional floor $\underline{\pi}_{P,t}^{\text{eff}} \in [0, 1)$.
  2. **Explicit Store-Level Clipped-Deviation Donor DP & Clipping Calibration:** Explicit 405-store $L_2$-clipped deviation mechanism ($C_{\text{dev}} = 15.0$, $\Delta_{\text{sup}} = 30.0$ cases) around public contractual baselines, paired with clipping-bias analysis (Remark 1) and calibration across $C_{\text{dev}} \in \{10, 15, 25, 40\}$.
  3. **Problem-Specific Second-Order Solver (`PPERM-SSNAL`):** Exact $H \times H$ dual-hub complementarity SSN reduction (Proposition 6) and $O(N)$ nonsymmetric arrowhead Schur-complement solve proved unconditionally nonsingular for every symmetric Clarke projection Jacobian $\mathbf{0}_2 \preceq \mathbf{J}_{\Pi,i} \preceq \mathbf{I}_2$ (Theorem 2), benchmarked up to $N = 8{,}000$ tracts (296,001 lifted variables) against `Clarabel` and `SCS` with 4-way ablation and matched-KKT traces.
  4. **Unified Replication & Transparent Trade-Off Reporting:** Single-source `compute_predictive_moments()` across all suites, 40 independent region-seed clusters (640 ecosystem-weeks, 11 policies), fixed-cohort Regime-II tracking, regional privacy-budget crossover breakdown (Table 8B), and archived adaptive-floor audit (`results/cor_round9_adaptive_floor_audit.csv`).

### 2. *INFORMS Journal on Computing* (IJOC) — 2026-12-10
- **Title:** *Deconvolved Distributionally Robust Optimization for Equitable Food-Bank Allocation under Differential Privacy*
- **Manuscript ID:** `JOC-2026-12-OA-2947`
- **Outcome:** Desk rejected (2026-12-11). Motivated the major algorithmic upgrade to constrained `PPERM-SSNAL`, exact $D \ge 0$ lifted SOCP, store-level donor DP, and full KKT/external-solver validation targeting COR.

### 1. *International Journal of Physical Distribution & Logistics Management* (IJPDLM) — 2026-11-30
- **Title:** *Converting Protected Visibility into Equitable Responsiveness: A Design Science Approach to Privacy-Preserving Food Security Distribution*
- **Manuscript ID:** `IJPDLM-11-2026-0892`
- **Outcome:** Desk rejected (scope/fit). Prompted repositioning from Design Science / SCM to Operations Research & Mathematical Optimization.
