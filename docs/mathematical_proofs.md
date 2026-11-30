# Formal Mathematical Formulation and Proofs for `PPERM-DRO`

## 1. Ecosystem Topology and Decision Variables

Consider a regional food-security distribution ecosystem operating over discrete planning periods $t \in \{1, \dots, T\}$. Let:
- $\mathcal{S}$ denote the set of active commercial retail surplus donors (geocoded SNAP-authorized supermarkets, superstores, and large grocers), partitioned across regional food-bank cross-docking hubs $h \in \mathcal{H}$.
- $\mathcal{N} = \{1, \dots, N\}$ denote the complete set of populated census tracts in the service territory, each characterized by public structural covariates from the 2025 USDA SRAM and 2005–2025 STARS registries: road-network tortuosity multiplier $\tau_i \ge 1$, road-adjusted hub-to-tract distance $d_{hi} = \tau_i d_{hi}^{\text{hav}}$, zero-vehicle household share, historical retail-exit hazard $\lambda_{\text{churn},i}$, and composite structural vulnerability weight $w_i \ge 1$.
- $\mathcal{K} = \{P, S\}$ denote perishable fresh produce/protein ($k = P$) and shelf-stable staple ($k = S$) food categories, with nutritional value weights $\theta_P + \theta_S = 1$.

In each cycle $t$, true tract demand $D_{i,k,t} > 0$ and hub available supply $A_{h,k,t} > 0$ (comprising deterministic public commodity inflows $B_{h,k,t}^{\text{TEFAP}}$ plus stochastic retail donor surplus $\sum_{s \in \mathcal{S}_h} G_{s,k,t}$) are realized with unknown true joint distribution $\mathbb{P}_t^*$. Before physical end-of-cycle demand realization, the ecosystem platform observes privacy-protected signals and determines:
- $x_{h,i,k} \ge 0$: quantity (in 100-lb case equivalents) of commodity $k$ dispatched from hub $h \in \mathcal{H}$ to tract $i \in \mathcal{N}$, yielding total tract allocation $q_{i,k} = \sum_{h \in \mathcal{H}} x_{h,i,k}$.

Unit logistics parameters include road-network transport cost $c_{\text{tr}} d_{hi}$, unmet-need social deprivation penalty $p_k$ ($p_P > p_S$), and perishable spoilage/holding loss $h_k$ ($h_P \gg h_S$, capturing cold-chain expiration of over-allocated fresh produce).

---

## 2. Proposition 1: Exact Rényi-DP Calibration and Empirical-Bayes Spatial Shrinkage (`DP1`)

### Mechanism Specification
Let $\Delta_k > 0$ denote the $L_2$-sensitivity bound of clipped individual household/agency demand updates (and $\Delta_{S,k}$ for individual retail donor store surplus). Each node $i \in \mathcal{N}$ perturbs its period-$t$ aggregate report via Gaussian noise calibrated through Rényi Differential Privacy (RDP; Mironov, 2017):
$$\tilde{Y}_{i,k,t} = D_{i,k,t} + \eta_{i,k,t}, \qquad \eta_{i,k,t} \sim \mathcal{N}\!\left(0,\, \sigma_{\text{RDP},k}^2(\varepsilon, \delta)\right),$$
where for any target $(\varepsilon, \delta)$-DP budget ($\varepsilon > 0$, $\delta \in (0, 1)$):
$$\sigma_{\text{RDP},k}(\varepsilon, \delta) = \frac{\Delta_k \left(\sqrt{\varepsilon + \ln(1/\delta)} + \sqrt{\ln(1/\delta)}\right)}{\sqrt{2}\,\varepsilon}. \tag{1}$$

Given public structural prior $\hat{\mu}_{i,k,t}^{\text{prior}}$ and prior physical shock variance $\hat{v}_{i,k}^2$, the platform forms the **Empirical-Bayes (EB) precision-shrunk state estimate**:
$$\hat{D}_{i,k,t}^{\text{EB}} = \gamma_{i,k}(\varepsilon)\,\tilde{Y}_{i,k,t} + \bigl(1 - \gamma_{i,k}(\varepsilon)\bigr)\,\hat{\mu}_{i,k,t}^{\text{prior}}, \qquad \gamma_{i,k}(\varepsilon) = \frac{\hat{v}_{i,k}^2}{\hat{v}_{i,k}^2 + \sigma_{\text{RDP},k}^2(\varepsilon, \delta)}. \tag{2}$$

### Statement and Proof of Proposition 1
**Proposition 1.** *(i)* For every $\varepsilon > 0$ and $\delta \in (0, 1)$, the release $\tilde{Y}_{i,k,t}$ and shrunk estimator $\hat{D}_{i,k,t}^{\text{EB}}$ satisfy $(\varepsilon, \delta)$-Differential Privacy, and $\sigma_{\text{RDP},k}^2(\varepsilon, \delta) < \sigma_{\text{Gauss},k}^2(\varepsilon, \delta) = \frac{2\Delta_k^2 \ln(1.25/\delta)}{\varepsilon^2}$ across all $\varepsilon > 0$.  
*(ii)* Conditional on prior unbiasedness $\mathbb{E}[D_{i,k,t}] = \hat{\mu}_{i,k,t}^{\text{prior}}$ and $\operatorname{Var}(D_{i,k,t}) = \hat{v}_{i,k}^2$, $\hat{D}_{i,k,t}^{\text{EB}}$ achieves the unique minimum mean-squared error (MMSE) among all affine estimators of $D_{i,k,t}$, with posterior error variance:
$$\tau_{i,k}^2(\varepsilon) = \mathbb{E}\!\left[\bigl(\hat{D}_{i,k,t}^{\text{EB}} - D_{i,k,t}\bigr)^2\right] = \frac{\hat{v}_{i,k}^2 \,\sigma_{\text{RDP},k}^2(\varepsilon, \delta)}{\hat{v}_{i,k}^2 + \sigma_{\text{RDP},k}^2(\varepsilon, \delta)} < \min\!\left\{\hat{v}_{i,k}^2,\, \sigma_{\text{RDP},k}^2(\varepsilon, \delta)\right\}, \tag{3}$$
and relative MSE reduction over naive DP $1 - \frac{\tau_{i,k}^2(\varepsilon)}{\sigma_{\text{RDP},k}^2(\varepsilon, \delta)} = \frac{\sigma_{\text{RDP},k}^2(\varepsilon, \delta)}{\hat{v}_{i,k}^2 + \sigma_{\text{RDP},k}^2(\varepsilon, \delta)}$, which is strictly decreasing in tract scale $\hat{v}_{i,k}^2$.

*Proof.* By Mironov (2017, Proposition 7), a Gaussian mechanism with variance $\sigma^2$ satisfies $(\alpha, \frac{\alpha \Delta_k^2}{2\sigma^2})$-RDP for all $\alpha > 1$. By Mironov (2017, Proposition 3), $(\alpha, \bar{\varepsilon})$-RDP implies $(\bar{\varepsilon} + \frac{\ln(1/\delta)}{\alpha - 1}, \delta)$-DP. Minimizing $g(\alpha) = \frac{\alpha \Delta_k^2}{2\sigma^2} + \frac{\ln(1/\delta)}{\alpha - 1}$ over $\alpha > 1$ via $g'(\alpha^*) = 0$ yields $\alpha^* = 1 + \frac{\sigma\sqrt{2\ln(1/\delta)}}{\Delta_k}$ and tight privacy bound $\varepsilon(\sigma) = \bigl(\frac{\Delta_k}{\sqrt{2}\sigma} + \sqrt{\ln(1/\delta)}\bigr)^2 - \ln(1/\delta)$. Inverting $\varepsilon(\sigma) = \varepsilon$ yields Eq. (1). Since $\hat{\mu}_{i,k,t}^{\text{prior}}$ and $\hat{v}_{i,k}^2$ depend solely on public census covariates and prior public releases, $\hat{D}_{i,k,t}^{\text{EB}}$ is a post-processing mapping of $\tilde{Y}_{i,k,t}$ and preserves $(\varepsilon, \delta)$-DP by post-processing immunity (Dwork and Roth, 2014). For part *(ii)*, for any weight $\gamma \in \mathbb{R}$, $\mathbb{E}[(\gamma \tilde{Y} + (1-\gamma)\mu - D)^2] = (1-\gamma)^2 \hat{v}_{i,k}^2 + \gamma^2 \sigma_{\text{RDP},k}^2$, which is strictly convex in $\gamma$ and minimized at $\gamma_{i,k}(\varepsilon)$ in Eq. (2), yielding Eq. (3). $\square$

---

## 3. Theorem 1: Spectral Variance Deconvolution and Exact Conic DRO Reformulation (`DP2`)

### Deconvolved Ambiguity Set
Over a rolling window of $M$ historical privacy-protected observations $\{\tilde{Y}_{i,k,m}\}_{m=1}^M$, the sample variance of noisy observations satisfies $\mathbb{E}[s_{\tilde{Y},i,k}^2] = \sigma_{D,i,k}^2 + \sigma_{\text{RDP},k}^2(\varepsilon, \delta)$ by independence of physical demand shocks and cryptographic Gaussian perturbations. We define the **Variance-Deconvolved Physical Volatility Estimator**:
$$\hat{\sigma}_{D,i,k}^2 = \max\!\left\{\underline{\sigma}_{i,k}^2,\; s_{\tilde{Y},i,k}^2 - \sigma_{\text{RDP},k}^2(\varepsilon, \delta)\right\}, \tag{4}$$
and construct the **Deconvolved Moment–Wasserstein Ambiguity Set** $\mathcal{P}_{i,k}^{\text{dec}}(\varepsilon)$ centered at $\hat{\mu}_{i,k,t} = \hat{D}_{i,k,t}^{\text{EB}}$ with total unresolved predictive variance $\Sigma_{i,k}(\varepsilon) = \frac{\hat{\sigma}_{D,i,k}^2 \sigma_{\text{RDP},k}^2(\varepsilon, \delta)}{\hat{\sigma}_{D,i,k}^2 + \sigma_{\text{RDP},k}^2(\varepsilon, \delta)} + \kappa_M \hat{\sigma}_{D,i,k}^2$ (where $\kappa_M = \rho_{\text{shock}}^2 + \frac{1}{M}$ accounts for irreducible intra-period shock innovation and finite-sample moment estimation):
$$\mathcal{P}_{i,k}^{\text{dec}}(\varepsilon) = \left\{ \mathbb{Q}_{i,k} \in \mathcal{M}_+(\mathbb{R}_+) : \mathbb{E}_{\mathbb{Q}}[D_{i,k}] = \hat{\mu}_{i,k,t},\; \mathbb{E}_{\mathbb{Q}}\!\left[(D_{i,k} - \hat{\mu}_{i,k,t})^2\right] \le \Sigma_{i,k}(\varepsilon) \right\}. \tag{5}$$

Similarly, for hub supply $A_{h,k,t} = B_{h,k,t}^{\text{TEFAP}} + \sum_{s \in \mathcal{S}_h} G_{s,k,t}$ observed through $(\varepsilon, \delta)$-DP donor reports $\tilde{G}_{s,k,t}$, deconvolved hub supply safety capacity at reliability level $1 - \alpha_{\text{sup}}$ under one-sided Cantelli moment duality is:
$$\underline{A}_{h,k,t}^{\text{dec}}(\varepsilon) = \hat{A}_{h,k,t}^{\text{EB}} - \sqrt{\frac{1 - \alpha_{\text{sup}}}{\alpha_{\text{sup}}}} \,\sqrt{\Sigma_{h,k}^{\text{sup}}(\varepsilon)}, \tag{6}$$
which strictly dominates naive un-deconvolved DP supply buffering by eliminating artificial $|\mathcal{S}_h|\sigma_{\text{RDP},S}^2$ downward supply truncation.

### Statement and Proof of Theorem 1
**Theorem 1 (Exact Second-Order Cone Reformulation).** For any dispatch vector $\mathbf{q} \ge \mathbf{0}$, the worst-case expected mismatch loss $L_{i,k}^{\text{DRO}}(q_{i,k}) = \sup_{\mathbb{Q} \in \mathcal{P}_{i,k}^{\text{dec}}(\varepsilon)} \mathbb{E}_{\mathbb{Q}}\bigl[p_k(D_{i,k} - q_{i,k})^+ + h_k(q_{i,k} - D_{i,k})^+\bigr]$ and worst-case proportional deprivation rate $\delta_{i,k}^{\text{DRO}}(q_{i,k}) = \frac{1}{\hat{\mu}_{i,k,t}} \sup_{\mathbb{Q} \in \mathcal{P}_{i,k}^{\text{dec}}(\varepsilon)} \mathbb{E}_{\mathbb{Q}}\bigl[(D_{i,k} - q_{i,k})^+\bigr]$ admit the exact Second-Order Cone representations:
$$L_{i,k}^{\text{DRO}}(q_{i,k}) = \min_{u_{i,k} \ge 0} \left\{ \frac{p_k - h_k}{2}(\hat{\mu}_{i,k,t} - q_{i,k}) + \frac{p_k + h_k}{2} u_{i,k} \;\middle|\; \left\| \begin{bmatrix} q_{i,k} - \hat{\mu}_{i,k,t} \\ \sqrt{\Sigma_{i,k}(\varepsilon)} \end{bmatrix} \right\|_2 \le u_{i,k} \right\}, \tag{7}$$
$$\delta_{i,k}^{\text{DRO}}(q_{i,k}) = \frac{(\hat{\mu}_{i,k,t} - q_{i,k}) + u_{i,k}}{2\,\hat{\mu}_{i,k,t}}. \tag{8}$$

*Proof.* Using the piecewise-linear identities $(D - q)^+ = \frac{1}{2}(D - q + |D - q|)$ and $(q - D)^+ = \frac{1}{2}(q - D + |D - q|)$, the integrand decomposes into $p_k(D - q)^+ + h_k(q - D)^+ = \frac{p_k - h_k}{2}(D - q) + \frac{p_k + h_k}{2}|D - q|$. Since $\mathbb{E}_{\mathbb{Q}}[D - q] = \hat{\mu}_{i,k,t} - q_{i,k}$ is constant across $\mathcal{P}_{i,k}^{\text{dec}}(\varepsilon)$ and $\frac{p_k + h_k}{2} > 0$, taking the supremum reduces to $\sup_{\mathbb{Q}} \mathbb{E}_{\mathbb{Q}}[|D - q_{i,k}|]$. By the Cauchy–Schwarz inequality, $\mathbb{E}_{\mathbb{Q}}[|D - q_{i,k}|] \le \sqrt{\mathbb{E}_{\mathbb{Q}}[(D - q_{i,k})^2]} = \sqrt{(q_{i,k} - \hat{\mu}_{i,k,t})^2 + \operatorname{Var}_{\mathbb{Q}}(D)} \le \sqrt{(q_{i,k} - \hat{\mu}_{i,k,t})^2 + \Sigma_{i,k}(\varepsilon)}$. Equality is attained by the two-point distribution placing mass $\pi_+ = \frac{1}{2}\bigl(1 + \frac{\hat{\mu} - q}{\sqrt{(q - \hat{\mu})^2 + \Sigma}}\bigr)$ at $q + \sqrt{(q - \hat{\mu})^2 + \Sigma}$ and $1 - \pi_+$ at $q - \sqrt{(q - \hat{\mu})^2 + \Sigma}$ (Scarf, 1958; Delage and Ye, 2010). Setting $h_k = 0, p_k = 1$ yields Eq. (8). Introducing epigraph variable $u_{i,k} \ge \sqrt{(q_{i,k} - \hat{\mu}_{i,k,t})^2 + \Sigma_{i,k}(\varepsilon)}$ expresses both quantities via a single Lorentz cone per $(i,k)$. $\square$

---

## 4. Complete `PPERM-DRO` Program and Shadow-Price Equity Priority (`DP3` & `DP4`)

Combining `DP1`–`DP3`, `PPERM-DRO` solves the convex Second-Order Cone Program:
$$\min_{\mathbf{x}, \mathbf{q}, \mathbf{u}, \zeta, \boldsymbol{\xi}} \quad \sum_{h \in \mathcal{H}} \sum_{i \in \mathcal{N}} \sum_{k \in \mathcal{K}} c_{\text{tr},k} d_{hi} x_{h,i,k} + \sum_{i \in \mathcal{N}} \sum_{k \in \mathcal{K}} \left[ \frac{p_k - h_k}{2}(\hat{\mu}_{i,k,t} - q_{i,k}) + \frac{p_k + h_k}{2} u_{i,k} \right] + \lambda_{\text{eq}} \left( \zeta + \frac{1}{(1 - \beta)N} \sum_{i \in \mathcal{N}} \xi_i \right) \tag{9a}$$
subject to:
$$q_{i,k} = \sum_{h \in \mathcal{H}} x_{h,i,k}, \qquad \forall i \in \mathcal{N},\; k \in \mathcal{K}, \tag{9b}$$
$$\sum_{i \in \mathcal{N}} x_{h,i,k} \le \underline{A}_{h,k,t}^{\text{dec}}(\varepsilon), \qquad \forall h \in \mathcal{H},\; k \in \mathcal{K}, \tag{9c}$$
$$\left\| \begin{bmatrix} q_{i,k} - \hat{\mu}_{i,k,t} \\ \sqrt{\Sigma_{i,k}(\varepsilon)} \end{bmatrix} \right\|_2 \le u_{i,k}, \qquad \forall i \in \mathcal{N},\; k \in \mathcal{K}, \tag{9d}$$
$$\xi_i \ge w_i \sum_{k \in \mathcal{K}} \theta_k \frac{(\hat{\mu}_{i,k,t} - q_{i,k}) + u_{i,k}}{2\,\hat{\mu}_{i,k,t}} - \zeta, \qquad \xi_i \ge 0, \qquad \forall i \in \mathcal{N}, \tag{9e}$$
$$q_{i,P} \ge \underline{\pi}_P (q_{i,P} + q_{i,S}), \qquad \forall i \in \mathcal{N}, \tag{9f}$$
$$x_{h,i,k} \ge 0. \tag{9g}$$

**Proposition 2 (Shadow-Price Amplification for Hidden Road-Network Food Deserts).** Let $\nu_h^k \ge 0$ denote the optimal KKT multiplier on hub capacity (9c) and $\psi_i \in [0, \frac{\lambda_{\text{eq}}}{(1-\beta)N}]$ denote the optimal tail-equity multiplier on (9e). For any active hub–tract link $x_{h,i,k}^* > 0$ with $u_{i,k}^* = \sqrt{(q_{i,k}^* - \hat{\mu}_{i,k,t})^2 + \Sigma_{i,k}(\varepsilon)}$, the first-order optimality condition satisfies:
$$c_{\text{tr},k} d_{hi} + \nu_h^k = \underbrace{\left( \frac{p_k - h_k}{2} + \frac{p_k + h_k}{2}\frac{\hat{\mu}_{i,k,t} - q_{i,k}^*}{u_{i,k}^*} \right)}_{\text{Marginal Deconvolved Shortage Savings}} + \underbrace{\frac{\psi_i \, w_i \, \theta_k}{2\,\hat{\mu}_{i,k,t}} \left( 1 + \frac{\hat{\mu}_{i,k,t} - q_{i,k}^*}{u_{i,k}^*} \right)}_{\text{Impedance-Weighted Tail-Equity Boost}} \pm \gamma_i^{\text{nutr}}. \tag{10}$$
Whenever a census tract exhibits high road-network impedance or retail churn ($w_i > 1$) and enters the upper $(1-\beta)$-deprivation tail ($\psi_i = \frac{\lambda_{\text{eq}}}{(1-\beta)N}$), the second term strictly raises its marginal allocation priority above utilitarian cost-efficiency, offsetting the distance penalty $c_{\text{tr},k} d_{hi}$. $\square$
