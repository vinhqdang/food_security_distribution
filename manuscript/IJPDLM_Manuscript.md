# Converting Protected Visibility into Equitable Responsiveness: A Design Science Approach to Privacy-Preserving Food Security Distribution

## Structured Abstract

**Purpose** – Digital platforms link grocers, public nutrition programs, and food banks to reallocate surplus food, yet granular sharing exposes retail shrinkage, stigmatizes vulnerable neighborhoods, and—under standard differential privacy (DP)—injects asymmetric noise starving small isolated communities. Grounded in the Responsiveness View, this study conceptualizes this **Visibility–Vulnerability–Equity (VVE) Trilemma** and designs an artifact resolving it.

**Design/methodology/approach** – Using Design Science Research and CIMO logic, we merge all 84,119 US Census tracts from the 2025 USDA `SRAM` atlas with 703,441 historical SNAP retailers (2005–2025), formulating and proving deconvolved distributionally robust allocation (`PPERM-DRO`) and solver `PPERM-ADMM` across four regional ecosystems (730 tracts; 192 weeks).

**Findings** – Road driving distances nearly triple `LILA 1&10` food deserts versus Euclidean radii (+167.4%; 49.67M low-income residents) alongside 64.59% 20-year retailer churn. At strict privacy ($\varepsilon = 0.5$), naive DP performs worse than non-sharing, whereas `PPERM-DRO` cuts social cost by 11.6% versus siloed dispatch and 14.4%–26.9% versus naive DP ($p < 10^{-30}$), reduces perishable waste by 43.0%–48.5%, and raises smallest-quartile fill rates by +12.9 percentage points.

**Practical implications** – Delivers a license-free solver scaling to 2,000 tracts under one second.

**Social implications** – Protects underserved communities from surveillance stigma and algorithmic rationing.

**Originality** – Shows how cryptographic variance deconvolution and road-impedance tail-equity governance convert protected visibility into equitable distribution.

**Keywords:** Food security logistics, Supply chain visibility, Differential privacy, Distributionally robust optimization, Distributive equity, Design science research

**Paper type:** Research paper

---

## 1. Introduction

Broken food distribution networks are no longer viewed solely as downstream humanitarian symptoms of poverty; recent logistics scholarship demonstrates that food insecurity acts as an endogenous source of supply chain risk capable of destabilizing labor markets, consumer purchasing behavior, and regional network viability (Grover *et al.*, 2026; Marzolf *et al.*, 2026). Across advanced and emerging economies alike, households navigating price inflation, extreme weather, and retail closures rely on hybrid public–private safety nets linking commercial grocers, government voucher programs such as the US Supplemental Nutrition Assistance Program (SNAP), regional food banks, and neighborhood pantries (Chenarides *et al.*, 2021; Sengul Orgut and Lodree, 2023). Getting nutritious perishable and shelf-stable food to vulnerable populations under institutional constraints exemplifies the core mission of physical distribution research (Russo and Rao, 2025; Rao and Russo, 2026).

To accelerate cross-boundary coordination, food-security ecosystems are rapidly digitalizing, linking store-level grocery surplus feeds with localized SNAP and pantry demand trackers so regional hubs can dynamically route perishable rescue loads and public commodities (Richey *et al.*, 2022; Condé *et al.*, 2026). Yet granular data sharing triggers an acute managerial paradox. Upstream commercial grocers hesitate to stream store-level shrinkage, markdown, and excess-inventory logs to external platforms because doing so exposes proprietary sales velocity, cold-chain lapses, and margin distress (Barratt and Oke, 2007; Kembro and Näslund, 2014). Downstream, community pantries and public agencies face legal and ethical barriers against centralizing household assistance records, which risk re-identifying vulnerable families and amplifying neighborhood stigma (Abowd, 2018; Pujol *et al.*, 2020).

Cryptographic **Differential Privacy (DP)** bounds individual disclosure by perturbing shared records with calibrated random noise (Dwork and Roth, 2014; Mironov, 2017). However, embedding DP into distribution optimization uncovers a severe operational pathology: because privacy noise is governed by worst-case individual sensitivity rather than population size, its relative signal-to-noise distortion scales inversely with node volume (Tran *et al.*, 2021; USDA ERS, 2026). Fed into standard deterministic or robust optimizers, privacy noise induces erratic misestimation, stockouts in small rural and marginalized urban tracts, and "double-buffered" perishable waste. Simultaneously, conventional models measure access via Euclidean radii and optimize utilitarian cost or aggregate fill rates (Lotspeich *et al.*, 2025), penalizing communities isolated by waterways, highways, steep terrain, and store closures.

We conceptualize this tension among transparency, stakeholder protection, and spatial fairness as the **Visibility–Vulnerability–Equity (VVE) Trilemma**. Grounded in the **Responsiveness View** (Richey *et al.*, 2022) and **Design Science Research (DSR)** using **Context–Intervention–Mechanism–Outcome (CIMO)** logic (Denyer *et al.*, 2008; Holmström *et al.*, 2009; Gupta *et al.*, 2024), we address two research questions:

- **RQ1:** *How do road-network travel barriers, longitudinal retail churn, and differential-privacy noise interact to distort food-access measurement and operational allocation across urban and rural communities?*
- **RQ2:** *How can a digital food-security ecosystem convert privacy-protected supply and demand signals into responsive, low-waste, and spatially equitable multi-echelon food distribution without centralizing raw sensitive records?*

Merging all 84,119 US 2020 Census tracts from the 2025 USDA SNAP-authorized Retailer Access Map (`SRAM`) (USDA ERS, 2026) with 703,441 longitudinal SNAP retailer records (2005–2025) (USDA FNA, 2026), we first document that road-network driving distances nearly triple low-income, low-access (`LILA 1&10`) food deserts (+167.4%) alongside a 64.59% 20-year retailer exit rate. We then formulate, prove, and empirically evaluate the **Privacy-Preserving Equitable Responsiveness Mechanism via Deconvolved Distributionally Robust Optimization (`PPERM-DRO`)** and a license-free solver (`PPERM-ADMM`) across four complete-territory US regional ecosystems, demonstrating how protected visibility is converted into equitable physical distribution.

---

## 2. Theoretical Foundation and Literature Synthesis

### 2.1 The Responsiveness View and Visibility–Vulnerability Tensions in Digital Ecosystems

The Responsiveness View posits that superior supply chain performance stems from dynamic adjustment capabilities—adaptability, flexibility, agility, and improvisation—through which networked actors alter operational routines and resource allocations in response to environmental turbulence (Richey *et al.*, 2022; Lee, 2004). Historically, supply chain visibility has been treated as an unambiguous antecedent of responsiveness and risk mitigation: timely upstream and downstream information sharing dampens order amplification (Lee *et al.*, 1997), builds interorganizational confidence (Christopher and Lee, 2004), and strengthens resilience against disruptions (Pettit *et al.*, 2013; Williams *et al.*, 2013; Hohenstein *et al.*, 2015).

Yet empirical scrutiny increasingly reveals a darker, tension-laden reality when visibility crosses heterogeneous ecosystem boundaries. Kembro and Näslund (2014) demonstrate that multi-tier information sharing frequently stalls in practice due to asymmetric power, fear of opportunistic margin extraction, and data-governance liabilities. Even where digital traceability infrastructures exist, visibility does not automatically translate into coordinated adjustment unless embedded within aligned governance routines (Barratt and Oke, 2007; Somapa *et al.*, 2018; Kalaiarasan *et al.*, 2023). As supply chains evolve from linear dyads into digitally intertwined ecosystems (Ivanov and Dolgui, 2020; Wieland, 2021; Wieland and Durach, 2021; Condé *et al.*, 2026), openness creates strategic exposure. In hybrid food-security ecosystems, commercial grocers donating short-shelf-life proteins and produce fear reputational and competitive harm if store-specific spoilage rates leak, whereas community pantries and public agencies must shield aid recipients from surveillance and neighborhood stigmatization. Existing responsiveness theory has yet to explain how ecosystem participants can achieve *protected responsiveness*—extracting actionable coordination value from live operational signals while mathematically bounding stakeholder vulnerability.

### 2.2 Food-Security Physical Distribution, Perishability, and Distributive Justice

Humanitarian and nonprofit logistics research has long recognized that commercial efficiency metrics fail when scarcity, vulnerability, and perishability intersect (Kovács and Spens, 2007, 2009; Balcik *et al.*, 2010; Akkerman *et al.*, 2010). In regional food-bank networks, supply is heavily reliant on stochastic in-kind retail donations and periodic public commodity inflows, while partner agencies face volatile local need and cold-storage bottlenecks (Davis *et al.*, 2014; Sengul Orgut *et al.*, 2016). Pioneering optimization studies have modeled equitable food-bank allocation by bounding maximum pairwise deviations in fill rates or sequential deprivation across counties under deterministic, stochastic, and robust capacity constraints (Lien *et al.*, 2014; Balcik *et al.*, 2014; Orgut *et al.*, 2016; Sengul Orgut *et al.*, 2017, 2018). More recently, Sengul Orgut and Lodree (2023) incorporated perishability and spoilage trade-offs into equitable food-bank distribution, while broader operations scholarship has formalized welfare-economic inequality axioms—including the price of fairness (Bertsimas *et al.*, 2011), Atkinson inequality (Atkinson, 1970), and context-aware distributive justice (Rea *et al.*, 2021).

Despite these advances, two critical blind spots persist at the intersection of retail food access and nonprofit distribution. First, empirical economics and spatial epidemiology show that neighborhood nutritional deprivation depends jointly on retail market structure, store entry/exit dynamics, and actual road-network travel barriers rather than static straight-line proximity (Allcott *et al.*, 2019; Rhone *et al.*, 2022; Lotspeich *et al.*, 2025). When low-income neighborhoods lack personal vehicles or lose full-line supermarkets to convenience-store substitution, straight-line store counts mask severe travel impedance. Second, all extant equitable food-bank optimization models assume a benevolent central planner with *exact, unperturbed visibility* into every donor's surplus and every community's demand—ignoring the privacy and governance barriers of multi-actor digital platforms.

### 2.3 Differential Privacy Distortion and Design Science Research in Operations

Differential privacy guarantees that the presence or absence of any single household or store shipment alters the probability of any released platform output by at most a multiplicative factor $e^\varepsilon$ plus slack $\delta$ (Dwork and Roth, 2014; Mironov, 2017). Following its landmark deployment in the 2020 US Decennial Census (Abowd, 2018), researchers discovered a troubling conflict between cryptographic privacy and distributive fairness: additive privacy noise degrades small-population jurisdictions far more severely than large metropolitan units, biasing statutory funding formulas and resource allocations (Pujol *et al.*, 2020; Tran *et al.*, 2021). In operations research, Distributionally Robust Optimization (DRO) over moment and Wasserstein ambiguity sets provides tractable conic reformulations with strong out-of-sample guarantees under distributional uncertainty (Delage and Ye, 2010; Mohajerin Esfahani and Kuhn, 2018; Rockafellar and Uryasev, 2000). However, naively applying DRO to differentially private data conflates *known exogenous cryptographic noise* with *unknown physical demand volatility*, triggering excessive safety buffering and perishable spoilage.

To bridge SCM theory, mathematical modeling, and real-world operational governance, we adopt **Design Science Research (DSR)** (van Aken, 2004; Hevner *et al.*, 2004; Peffers *et al.*, 2007; Holmström *et al.*, 2009; van Aken *et al.*, 2016). Rather than treating an optimization model as an isolated mathematical exercise, DSR develops field-grounded artifacts structured via **CIMO logic**—specifying how an *Intervention (I)* deployed in a problematic *Context (C)* activates generative *Mechanisms (M)* to produce intended *Outcomes (O)* (Denyer *et al.*, 2008; Kalaiarasan *et al.*, 2023; Gupta *et al.*, 2024).

---

## 3. Design Science Methodology and Nationwide Empirical Problem Diagnosis

### 3.1 Problem-Driven DSR Process and CIMO Design Logic

Following Holmström *et al.*'s (2009) solution-incubation and evaluation phases and Denyer *et al.*'s (2008) CIMO synthesis, our research proceeds in three stages: (1) macro-empirical diagnosis of real federal food-access and longitudinal retail registries to ground the problem context; (2) mathematical design and theoretical verification of four coupled CIMO propositions (`DP1`–`DP4`) instantiated in `PPERM-DRO`; and (3) multi-region empirical stress-testing and ablation across four contrasting US logistics territories. **Table I** formalizes the four CIMO design propositions, and **Figure 1** illustrates the end-to-end socio-technical architecture resolving the VVE Trilemma.

**Table I.** Context–Intervention–Mechanism–Outcome (CIMO) design propositions instantiated in `PPERM-DRO`.

| Proposition | Problematic Context (C) | Designed Intervention (I) | Generative Mechanism (M) | Intended Outcome (O) |
| :--- | :--- | :--- | :--- | :--- |
| **DP1: Precision-Weighted Rényi-DP Sensing** | Multi-actor food-aid platforms where grocers guard store shrinkage and agencies protect recipient privacy across heterogeneous tract scales. | Joint $L_2$ Rényi-DP $(\alpha, \bar{\varepsilon})$ perturbation paired with Empirical-Bayes (James–Stein) spatial shrinkage toward public SRAM priors. | Bounds $(\varepsilon, \delta)$-DP disclosure while borrowing statistical strength from road-network priors under post-processing immunity, curbing small-tract variance blow-up. | Zero raw data centralization; eliminates severe small-tract estimation erraticism under tight privacy ($\varepsilon \le 0.5$). |
| **DP2: Variance-Deconvolved Conic DRO** | Tactical dispatch of perishable and staple food under compound physical shocks plus cryptographic DP noise $\sigma_{\text{RDP}}^2(\varepsilon)$. | Spectral variance deconvolution subtracting known $\sigma_{\text{RDP}}^2(\varepsilon)$ from historical noisy residuals inside an exact Lorentz Second-Order Cone Program (SOCP). | Separates artificial privacy noise from true physical demand/donor volatility, preventing both certainty-equivalent stockouts and double-buffered spoilage. | Cuts perishable waste by 43%–49% and total social cost by 14%–27% relative to naive DP optimization. |
| **DP3: Road-Impedance Tail-Equity Governance** | Service territories spanning dense urban hubs and hidden road-network food deserts (`DD_SRAM = 1, SD_SRAM = 0`) with high retail churn. | Impedance- and churn-weighted Conditional Value-at-Risk ($\text{CVaR}_{0.90}$) tail-deprivation penalty coupled with a perishable nutrition floor ($\underline{\pi}_P$). | Elevates KKT dual shadow prices for high-tortuosity, high-churn tracts in the upper deprivation tail while preventing canned-good "nutritional dumping." | Reduces weighted tail deprivation by 21.7% and Atkinson inequality by 72.5% vs. utilitarian deconvolved DRO at <0.1% social cost increase. |
| **DP4: Operator-Splitting Conic Solver** | Resource-constrained food banks executing multi-hub dispatch across hundreds or thousands of tracts without commercial solver licenses. | Consensus Primal-Dual Operator-Splitting (`PPERM-ADMM`) combining row-simplex hub projections with closed-form Newton–Lorentz tract updates. | Exploits tract-level conic separability to achieve near-linear iteration scaling in pure vector operations. | Solves $N = 2,000$-tract state-wide networks in 0.96s (2.9× faster than interior-point SOCP) within 1.43% realized cost. |

*Source(s):* Authors' own work.

![Figure 1. Resolving the Visibility–Vulnerability–Equity (VVE) Trilemma via CIMO design logic in the PPERM-DRO architecture. Source(s): Authors' own work.](figures/fig1_cimo_architecture.png)

### 3.2 Nationwide Macro-Empirical Diagnosis: Hidden Deserts, Retail Churn, and Small-Area DP Distortion

To answer **RQ1** empirically, we merged four authoritative federal datasets covering the entire United States: (1) the July 2026 release of the USDA ERS 2025 SNAP-authorized Retailer Access Map (`SRAM`), which models 90-meter gridded LandScan population proximity to SNAP retailers via both geodesic straight-line (`SD_SRAM`) and ArcGIS StreetMap road-network driving distances (`DD_SRAM`) alongside 2020–2024 American Community Survey socioeconomic counts (USDA ERS, 2026); (2) the US Census Bureau 2020 National Tract Gazetteer; and (3) the USDA Food and Nutrition Administration Historical SNAP Retailer Locator registry (`STARS`), tracking exact coordinates, store formats, authorization dates, and exit dates for **703,441 SNAP-authorized retailers from 2005 through December 2025** (USDA FNA, 2026).

Our nationwide audit across all **84,119 US 2020 Census tracts** (331.45 million residents; 15.57 million SNAP-receiving households; 10.79 million zero-vehicle households) uncovers three structural regularities (**Figure 2**):

1. **The Hidden Road-Network Food Desert Surge:** Under conventional straight-line proximity (`SD_SRAM`), only 2,356 tracts qualify as low-income and low-access at 1 mile urban / 10 miles rural (`LILA 1&10`), encompassing 23.32 million low-income residents. When evaluated via actual road-network driving paths (`DD_SRAM`), `LILA 1&10` food deserts **nearly triple (+167.44%) to 6,301 tracts**, and the affected low-income population **more than doubles (+112.94%) to 49.67 million Americans** (vehicle-adjusted `LILA_Vehicle` tracts similarly double from 2,194 to 4,642). Exactly **3,945 low-income US census tracts** are *hidden road-network food deserts*—appearing accessible on straight-line maps yet severed from food retailers by rivers, rail yards, highway interchanges, or mountainous road detours.
2. **Chronic Retail Ecosystem Churn and Format Hollowing:** Across 703,441 historical SNAP retailers (2005–2025), **454,378 stores (64.59%) exited**, leaving 249,063 active stores in 2025. Crucially, active full-line fresh grocers (supermarkets, superstores, and large groceries) number only **44,143 (17.7%)**, whereas limited-assortment convenience, combination/dollar, and small grocery formats account for **183,580 (73.7%)**. Communities experiencing high historical store-exit churn simultaneously face diminished commercial fresh-food availability and heightened reliance on food-bank supplementation.
3. **Scale-Asymmetric Differential Privacy Distortion:** Partitioning all 83,487 populated tracts (>100 residents) into population quartiles reveals why standard DP threatens spatial equity (**Figure 2b**). Under a standard $(\varepsilon = 0.5)$ privacy budget, the 90th-percentile DP noise-to-signal coefficient of variation reaches **187.5% in Q1 smallest rural tracts** and **300.0% in Q1 smallest urban tracts**, compared with 85.7%–103.4% in Q4 largest tracts. Unfiltered privacy noise thus systematically destabilizes precisely those small, isolated tracts where road-network food deserts concentrate.

![Figure 2. Nationwide empirical audit across 83,487 populated US 2020 Census tracts and 703,441 historical SNAP retailers: (a) straight-line versus road-network LILA prevalence; (b) scale-asymmetric differential privacy noise distortion. Source(s): Authors' own work.](figures/fig2_national_usda_audit.png)

---

## 4. Artifact Design: The `PPERM-DRO` Mechanism and Algorithmic Architecture

### 4.1 Ecosystem State Space and `DP1`: Vector Rényi-DP with Empirical-Bayes Precision Shrinkage

Consider a regional food-security ecosystem operating over weekly dispatch cycles $t \in \{1, \dots, T\}$. Upstream commercial retail donors $s \in \mathcal{S}$ (active full-line supermarkets, superstores, and large grocers) and public commodity streams (e.g., USDA TEFAP) supply regional cross-docking hubs $h \in \mathcal{H}$, which dispatch commodity classes $k \in \mathcal{K} = \{P, S\}$ (perishable $P$ and shelf-stable $S$) across populated census tracts $i \in \mathcal{N} = \{1, \dots, N\}$. Each link $(h, i)$ incurs road-adjusted distance $d_{hi} = \tau_i d_{hi}^{\text{hav}}$, where $\tau_i \ge 1$ is tract $i$'s empirical road-to-Euclidean tortuosity factor derived from its `DD_SRAM` versus `SD_SRAM` access gap. Let $x_{h,i,k} \ge 0$ denote cases of commodity $k$ dispatched from hub $h$ to tract $i$, with total tract receipt $q_{i,k} = \sum_{h \in \mathcal{H}} x_{h,i,k}$.

Before dispatch in cycle $t$, local community channels observe pre-dispatch demand signal $\mathbf{D}_{i,t}^{\text{sig}} = (D_{i,P,t}^{\text{sig}}, D_{i,S,t}^{\text{sig}})$ across $m$ sub-weekly updates, while realized end-of-week demand $D_{i,k,t} = D_{i,k,t}^{\text{sig}} + \xi_{i,k,t}^{\text{intra}}$ incorporates post-dispatch intra-week shock $\xi_{i,k,t}^{\text{intra}}$. Rather than splitting the cycle privacy budget $\varepsilon$ sequentially across $2m$ scalar Laplace queries—which inflates noise scale linearly in query count—`DP1` applies **joint vector Rényi Differential Privacy (RDP)** (Mironov, 2017) with $L_2$ sensitivity $\Delta_{D} = \sqrt{\Delta_P^2 + \Delta_S^2}$, releasing cycle average $\tilde{Y}_{i,k,t} = D_{i,k,t}^{\text{sig}} + \eta_{i,k,t}$ where $\eta_{i,k,t} \sim \mathcal{N}(0, \sigma_{\text{RDP}}^2(\varepsilon, \delta) / m)$ and:

$$\sigma_{\text{RDP}}(\varepsilon, \delta) = \frac{\Delta_D \left(\sqrt{\varepsilon + \ln(1/\delta)} + \sqrt{\ln(1/\delta)}\right)}{\sqrt{2}\,\varepsilon} \tag{1}$$

Leveraging public SRAM baseline prior $\hat{\mu}_{i,k}^{\text{prior}}$ and physical signal variance estimate $\hat{v}_{i,k}^2$, the platform applies **Empirical-Bayes (James–Stein) spatial precision shrinkage**:

$$\hat{\mu}_{i,k,t}^{\text{EB}} = \gamma_{i,k}(\varepsilon)\,\tilde{Y}_{i,k,t} + \bigl(1 - \gamma_{i,k}(\varepsilon)\bigr)\,\hat{\mu}_{i,k}^{\text{prior}}, \qquad \gamma_{i,k}(\varepsilon) = \frac{\hat{v}_{i,k}^2}{\hat{v}_{i,k}^2 + \sigma_{\text{RDP}}^2(\varepsilon, \delta)/m} \tag{2}$$

**Proposition 1 (Tight Rényi-DP Guarantee and Scale-Adaptive Variance Reduction).** *For all $\varepsilon > 0$ and $\delta \in (0, 1)$, releasing $\tilde{\mathbf{Y}}_{i,t}$ and computing $\hat{\boldsymbol{\mu}}_{i,t}^{\text{EB}}$ satisfies $(\varepsilon, \delta)$-DP. Minimizing Rényi order $\alpha^* = 1 + \frac{\sigma\sqrt{2\ln(1/\delta)}}{\Delta_D}$ over $(\alpha, \frac{\alpha \Delta_D^2}{2\sigma^2})$-RDP yields Eq. (1), which holds for all $\varepsilon > 0$ and achieves strictly smaller variance than sequential Laplace budget splitting. By post-processing immunity, $\hat{\mu}_{i,k,t}^{\text{EB}}$ incurs zero extra privacy cost and minimizes mean-squared estimation error among affine estimators, reducing posterior signal error variance to $\tau_{i,k}^2(\varepsilon) = \frac{\hat{v}_{i,k}^2 (\sigma_{\text{RDP}}^2/m)}{\hat{v}_{i,k}^2 + \sigma_{\text{RDP}}^2/m} < \min\{\hat{v}_{i,k}^2, \sigma_{\text{RDP}}^2/m\}$, with relative variance reduction $\frac{\sigma_{\text{RDP}}^2/m}{\hat{v}_{i,k}^2 + \sigma_{\text{RDP}}^2/m}$ strictly largest in small-scale tracts.*

### 4.2 `DP2`: Spectral Cryptographic-Noise Variance Deconvolution and Exact Conic DRO

Over a rolling window of $M$ historical privacy-protected cycles, observed noisy variance $s_{\tilde{Y},i,k}^2$ sums true physical demand volatility and known cryptographic perturbation variance: $\mathbb{E}[s_{\tilde{Y},i,k}^2] = \sigma_{\text{sig},i,k}^2 + \sigma_{\text{RDP}}^2(\varepsilon, \delta)/m$. Standard robust or DRO models calibrated directly to $s_{\tilde{Y},i,k}^2$ commit a *double-buffering error*, mistaking artificial privacy noise for physical demand surges and over-dispatching perishable produce that spoils. Conversely, `DP2` computes the **spectral variance-deconvolved estimator** $\hat{v}_{i,k}^2 = \max\{\underline{\sigma}_{i,k}^2,\, s_{\tilde{Y},i,k}^2 - \sigma_{\text{RDP}}^2(\varepsilon, \delta)/m\}$ and forms the deconvolved predictive ambiguity variance $\Sigma_{i,k}(\varepsilon) = \tau_{i,k}^2(\varepsilon) + \kappa_M \hat{v}_{i,k}^2$ (capturing filtered signal uncertainty plus intra-week shock innovation). Upstream retail donor reports $\tilde{G}_{s,k,t}$ at hub $h$ undergo analogous Rényi-DP Empirical-Bayes filtering and variance deconvolution to yield reliable hub supply capacity $\underline{A}_{h,k,t}^{\text{dec}}(\varepsilon)$ via one-sided Cantelli moment bounds.

Define the deconvolved moment ambiguity set $\mathcal{P}_{i,k}^{\text{dec}}(\varepsilon) = \{\mathbb{Q} \in \mathcal{M}_+(\mathbb{R}_+) : \mathbb{E}_{\mathbb{Q}}[D_{i,k}] = \hat{\mu}_{i,k,t}^{\text{EB}},\, \operatorname{Var}_{\mathbb{Q}}(D_{i,k}) \le \Sigma_{i,k}(\varepsilon)\}$. Let $p_k$ and $h_k$ denote unit unmet-demand deprivation and excess spoilage/holding costs ($p_P > p_S$, $h_P \gg h_S$).

**Theorem 1 (Exact Second-Order Cone Reformulation of Deconvolved DRO).** *For any allocation $q_{i,k} \ge 0$, the worst-case expected mismatch loss $L_{i,k}^{\text{DRO}}(q_{i,k}) = \sup_{\mathbb{Q} \in \mathcal{P}_{i,k}^{\text{dec}}(\varepsilon)} \mathbb{E}_{\mathbb{Q}}[p_k(D_{i,k} - q_{i,k})^+ + h_k(q_{i,k} - D_{i,k})^+]$ and worst-case proportional deprivation rate $\delta_{i,k}^{\text{DRO}}(q_{i,k}) = \frac{1}{\hat{\mu}_{i,k,t}^{\text{EB}}} \sup_{\mathbb{Q} \in \mathcal{P}_{i,k}^{\text{dec}}(\varepsilon)} \mathbb{E}_{\mathbb{Q}}[(D_{i,k} - q_{i,k})^+]$ are given exactly by the Lorentz Second-Order Cone system:*

$$L_{i,k}^{\text{DRO}}(q_{i,k}) = \frac{p_k - h_k}{2}\bigl(\hat{\mu}_{i,k,t}^{\text{EB}} - q_{i,k}\bigr) + \frac{p_k + h_k}{2} u_{i,k}, \qquad \delta_{i,k}^{\text{DRO}}(q_{i,k}) = \frac{\bigl(\hat{\mu}_{i,k,t}^{\text{EB}} - q_{i,k}\bigr) + u_{i,k}}{2\,\hat{\mu}_{i,k,t}^{\text{EB}}} \tag{3}$$

*subject to the 3-dimensional Lorentz cone constraint $\bigl\| [\,q_{i,k} - \hat{\mu}_{i,k,t}^{\text{EB}},\; \sqrt{\Sigma_{i,k}(\varepsilon)}\,]^\top \bigr\|_2 \le u_{i,k}$.*

*(Proof sketch; complete step-by-step proofs provided in Supplementary Appendix S1).* Substituting $(D - q)^+ = \frac{1}{2}(D - q + |D - q|)$ and $(q - D)^+ = \frac{1}{2}(q - D + |D - q|)$, Cauchy–Schwarz implies $\sup_{\mathbb{Q} \in \mathcal{P}_{i,k}^{\text{dec}}} \mathbb{E}_{\mathbb{Q}}[|D - q|] = \sqrt{(q - \hat{\mu}_{i,k,t}^{\text{EB}})^2 + \Sigma_{i,k}(\varepsilon)}$, which is tightly attained by Scarf's two-point extremal distribution (Delage and Ye, 2010), yielding exact conic equivalence via epigraph variable $u_{i,k}$ without scenario sampling error. $\square$

### 4.3 `DP3` and `DP4`: Road-Impedance Tail-Deprivation Governance and Operator-Splitting Solver

To counteract utilitarian distance bias (`DP3`), each tract receives an empirical vulnerability multiplier $w_i \ge 1$ integrating road-network LILA status, hidden road-desert indicator (`DD_SRAM = 1, SD_SRAM = 0`), zero-vehicle household share, and county 20-year SNAP retailer exit rate. Let $\theta_P, \theta_S$ ($\theta_P + \theta_S = 1$) weight nutritional categories. Using Rockafellar and Uryasev's (2000) variational representation of Conditional Value-at-Risk at tail quantile $\beta = 0.90$, `PPERM-DRO` solves:

$$\min_{\mathbf{x}, \mathbf{q}, \mathbf{u}, \zeta, \boldsymbol{\xi} \ge \mathbf{0}} \sum_{h,i,k} c_{\text{tr},k} d_{hi} x_{h,i,k} + \sum_{i,k} L_{i,k}^{\text{DRO}}(q_{i,k}) + \lambda_{\text{eq}} \left( \zeta + \frac{1}{(1 - \beta)N} \sum_{i=1}^N \xi_i \right) \tag{4}$$

subject to flow balance $q_{i,k} = \sum_{h \in \mathcal{H}} x_{h,i,k}$, deconvolved hub capacity $\sum_{i \in \mathcal{N}} x_{h,i,k} \le \underline{A}_{h,k,t}^{\text{dec}}(\varepsilon)$, Lorentz cones $\|[q_{i,k} - \hat{\mu}_{i,k,t}^{\text{EB}}, \sqrt{\Sigma_{i,k}(\varepsilon)}]^\top\|_2 \le u_{i,k}$, tail-deprivation epigraphs $\xi_i \ge w_i \sum_{k \in \mathcal{K}} \theta_k \delta_{i,k}^{\text{DRO}}(q_{i,k}) - \zeta$, and perishable nutritional floor $q_{i,P} \ge \underline{\pi}_P (q_{i,P} + q_{i,S})$ preventing rural "nutritional dumping" of shelf-stable goods alone.

**Proposition 2 (Shadow-Price Amplification in Hidden Road Deserts).** *At KKT optimality, any active link $x_{h,i,k}^* > 0$ satisfies $c_{\text{tr},k} d_{hi} + \nu_h^k = \frac{p_k - h_k}{2} + \frac{p_k + h_k}{2}\frac{\hat{\mu}_{i,k,t}^{\text{EB}} - q_{i,k}^*}{u_{i,k}^*} + \frac{\psi_i w_i \theta_k}{2\hat{\mu}_{i,k,t}^{\text{EB}}}\bigl(1 + \frac{\hat{\mu}_{i,k,t}^{\text{EB}} - q_{i,k}^*}{u_{i,k}^*}\bigr) \pm \gamma_i^{\text{nutr}}$. Whenever a high-impedance tract ($w_i > 1$) enters the worst $(1-\beta)$ deprivation tail, $\psi_i = \frac{\lambda_{\text{eq}}}{(1-\beta)N} > 0$ strictly amplifies its marginal allocation shadow price to overcome long road-haul cost $c_{\text{tr},k} d_{hi}$.*

Finally, to enable deployment at regional food banks without expensive commercial solver licenses (`DP4`), we develop **`PPERM-ADMM`**, a consensus operator-splitting algorithm (Boyd *et al.*, 2011) decoupling hub flows $\mathbf{X}$ from tract allocations $\mathbf{Q}$ via $\sum_h X_{h,i,k} = Q_{i,k}$. Each iteration executes (i) $O(N \log N)$ row-wise Euclidean projections onto hub capacity simplices, (ii) closed-form diagonal Newton–Lorentz updates on smooth conic objectives with exact $\text{CVaR}_\beta$ tail thresholding, and (iii) analytic 2D halfspace projections onto the perishable nutrition floor.

---

## 5. Empirical Evaluation Across Four Regional Food-Security Ecosystems

### 5.1 Four Complete-Territory Regional Benchmarks and Experimental Protocol

To avoid cherry-picking or synthetic toy topologies, we extracted **100% of populated 2020 Census tracts** ($N = 730$ tracts, 2.40 million residents) and **all 405 active geocoded full-line SNAP supermarkets, superstores, and large grocers** across four contrasting US county-defined service territories (**Table II**):
1. **`Baltimore_Urban_MD`** (Baltimore City, MD; 198 tracts): Dense, transit-dependent urban core with 68,130 zero-vehicle households, an 82.2% historical SNAP store exit rate, and a 3.3× surge from straight-line (10) to road-network (33) `LILA 0.5&10` tracts.
2. **`SE_Texas_Gulf_TX`** (Galveston, Brazoria, Jefferson, Orange, and Chambers Counties, TX; 283 tracts): Sprawling, flood- and hurricane-prone Sunbelt coastal corridor segmented by waterways and industrial arteries (`LILA 0.5&10` rises from 37 to 54).
3. **`Mississippi_Delta_MS`** (18 contiguous Delta counties, MS; 117 tracts): Persistent-poverty agricultural rural territory where `LILA 1&10` deserts jump 4.5× under road distances (4 to 18) with 75.8% retail churn.
4. **`Appalachia_Coalfield_KY`** (14 contiguous Eastern Kentucky coalfield counties, KY; 132 tracts): Mountainous rural terrain (only 7.6% urban tracts) with steep road tortuosity (`LILA 1&10` jumps 5.0× from 1 to 5) and small tracts acutely exposed to DP noise.

**Table II.** Complete-territory regional food-security ecosystem benchmarks derived from 2025 USDA SRAM and 2005–2025 STARS.

| Region ID (Complete County Coverage) | Logistics Archetype | Populated Tracts ($N$) | 2020 Pop. | SNAP HH | Zero-Vehicle HH | LILA (0.5&10) SL $\to$ Road | Active Full-Line Donors | 20-Yr Retail Exit Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baltimore_Urban_MD` (1 city-county) | Dense Transit-Dependent Urban | 198 | 585,685 | 59,197 | 68,130 | 10 $\to$ 33 | 166 | 82.2% |
| `SE_Texas_Gulf_TX` (5 Gulf counties) | Sprawling Flood-Prone Sunbelt | 283 | 1,110,613 | 47,005 | 21,606 | 37 $\to$ 54 | 119 | 60.2% |
| `Mississippi_Delta_MS` (18 counties) | Persistent-Poverty Rural Delta | 117 | 356,319 | 28,843 | 13,987 | 19 $\to$ 30 | 46 | 75.8% |
| `Appalachia_Coalfield_KY` (14 counties) | Mountainous High-Tortuosity Rural | 132 | 344,216 | 35,491 | 12,950 | 5 $\to$ 8 | 74 | 70.4% |

*Source(s):* Authors' own work.

Following Feeding America scarce-supply regimes (Orgut *et al.*, 2016; Sengul Orgut and Lodree, 2023), mean total ecosystem supply (regional TEFAP inflows plus stochastic store-level surplus) covers 86% of baseline supplemental need. Across 16 rolling initialization weeks and 16 out-of-sample evaluation weeks replicated over 3 Monte Carlo seeds per region ($n = 192$ paired ecosystem-weeks), spatially correlated lognormal-gamma local surges and Student-$t$ intra-week shocks confront nine policies: (1) `No_Share_Siloed` ($\varepsilon = 0$, static priors); (2) `Full_Vis_Utilitarian_LP` ($\varepsilon = \infty$, raw data exposed, no equity); (3) `Full_Vis_Equity_LP` ($\varepsilon = \infty$, deterministic CVaR equity); (4) `Naive_DP_Equity_LP` (sequential Laplace $\varepsilon$-DP + deterministic CVaR LP); (5) `Naive_DP_DRO` (sequential Laplace $\varepsilon$-DP + un-deconvolved DRO); (6) `EB_DP_NoDeconv_DRO` (ablating `DP2`: Rényi-DP + Empirical-Bayes shrinkage + `DP3`, without deconvolution); (7) `Deconvolved_Utilitarian_DRO` (ablating `DP3`: `DP1` + `DP2`, without road-impedance CVaR or fresh floor); (8) **`PPERM_DRO`** (full artifact); and (9) `Oracle_Equity_DRO` ($\varepsilon = \infty$ DRO upper bound). Whenever noisy donor estimates over-commit hub supply, dockside shipments are rationed proportionally upon physical supply realization.

### 5.2 Multi-Region Comparative Performance, Statistical Significance, and CIMO Ablations

**Table III** reports pooled out-of-sample performance across all 192 paired ecosystem-weeks at strict privacy ($\varepsilon = 0.5, \delta = 10^{-5}$) with Holm–Bonferroni adjusted Wilcoxon signed-rank tests, and **Figure 4** presents regional food-desert service and stepwise CIMO ablations.

| Policy (Privacy Status at $\varepsilon = 0.5$) | Mean Weekly Social Cost (\$) | Aggregate Fill Rate (%) | Perishable Waste (%) | Weighted Tail $\text{CVaR}_{0.90}$ | Road-Desert Fill Rate (%) | Q1 Small-Tract Fill Rate (%) | Atkinson Inequality ($A_{1.5}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `No_Share_Siloed` (Protected, $\varepsilon=0$) | 162,493*** | 75.52*** | 7.02*** | 0.576*** | 78.54*** | 79.28*** | 0.0194*** |
| `Full_Vis_Utilitarian_LP` (Exposed, $\varepsilon=\infty$) | 142,356 (ns) | 79.29** | 6.80*** | 1.149*** | 75.44*** | 80.68* | 0.6746*** |
| `Full_Vis_Equity_LP` (Exposed, $\varepsilon=\infty$) | 134,887*** | 80.59*** | 4.92** | 0.459*** | 82.80** | 82.63** | 0.0153*** |
| `Naive_DP_Equity_LP` (Protected, $\varepsilon=0.5$) | 167,714*** | 74.81*** | 10.15*** | 0.922*** | 76.98*** | 69.17*** | 0.1070*** |
| `Naive_DP_DRO` (Protected, $\varepsilon=0.5$) | 196,565*** | 68.54*** | 11.24*** | 0.966*** | 71.43*** | 70.56*** | 0.1804*** |
| `EB_DP_NoDeconv_DRO` (Ablate `DP2`, $\varepsilon=0.5$) | 168,652*** | 73.85*** | 5.28*** | 0.617*** | 79.30*** | 78.75*** | 0.0241*** |
| `Deconvolved_Utilitarian_DRO` (Ablate `DP3`, $\varepsilon=0.5$) | 143,528 (ns) | 78.77 (ns) | 5.87** | 0.656*** | 80.37*** | 76.95*** | 0.0503*** |
| **`PPERM_DRO` (Proposed Artifact, $\varepsilon=0.5$)** | **143,609** | **78.78** | **5.79** | **0.513** | **83.51** | **82.08** | **0.0139** |
| `Oracle_Equity_DRO` (Exposed Upper Bound, $\varepsilon=\infty$) | 125,399*** | 82.20*** | 3.94*** | 0.421*** | 86.71*** | 83.30*** | 0.0080*** |

*Note:* Holm–Bonferroni adjusted paired Wilcoxon tests vs. `PPERM_DRO` ($n = 192$): `***` $p < 0.001$, `**` $p < 0.01$, `*` $p < 0.05$, `ns` $p \ge 0.05$. *Source(s):* Authors' own work.

Four empirical findings emerge:

1. **The Naive-DP Value-Destruction Paradox:** Deploying standard DP without shrinkage or deconvolution *performs worse than sharing no live data at all*. At $\varepsilon = 0.5$, `Naive_DP_Equity_LP` raises weekly social cost above `No_Share_Siloed` (\$167,714 vs. \$162,493), inflates perishable spoilage from 7.02% to 10.15%, and depresses Q1 small-tract fill rates by **10.11 percentage points** (79.28% to 69.17%). Un-deconvolved `Naive_DP_DRO` further inflates social cost to \$196,565 and perishable spoilage to 11.24% (14.49% in Appalachia; 14.86% in the Delta), confirming double-buffering waste.
2. **Superior Protected Responsiveness under `PPERM-DRO`:** Under the identical $(\varepsilon = 0.5, \delta = 10^{-5})$ guarantee and zero raw data centralization, `PPERM-DRO` lowers weekly social cost to **\$143,609**—cutting cost by **-11.62% versus `No_Share_Siloed`** ($t = -15.95, p = 1.7 \times 10^{-31}$), **-14.37% versus `Naive_DP_Equity_LP`** ($t = -24.04, p = 2.4 \times 10^{-32}$), and **-26.94% versus `Naive_DP_DRO`** ($t = -39.38, p = 2.4 \times 10^{-32}$), while cutting perishable waste by **43.02%–48.50%** versus naive DP and closing **50.9% of the Siloed-to-Oracle cost gap**.
3. **Equity in Road-Network Food Deserts and Small Tracts:** `PPERM-DRO` attains an **83.51% road-desert fill rate**, outperforming `No_Share_Siloed` (78.54%), `Naive_DP_Equity_LP` (76.98%), exposed `Full_Vis_Utilitarian_LP` (75.44%; 59.09% vs. 82.51% in Baltimore City), and deterministic `Full_Vis_Equity_LP` (82.80%, $p = 0.0024$). In Q1 small tracts, `PPERM-DRO` lifts fill rates by **+12.91 percentage points** over `Naive_DP_Equity_LP` (82.08% vs. 69.17%), within 1.22 percentage points of `Oracle_Equity_DRO` (83.30%).
4. **Verification of Individual CIMO Propositions (`Figure 4b`):** Moving from `Naive_DP_DRO` (\$196,565) to `EB_DP_NoDeconv_DRO` (\$168,652) isolates `DP1` (-14.2% cost). Adding `DP2` variance deconvolution (`Deconvolved_Utilitarian_DRO`) cuts cost by another **-14.9% to \$143,528** ($p = 2.4 \times 10^{-32}$). Adding `DP3` (`PPERM-DRO`) reduces weighted tail deprivation by **-21.71%** (0.656 to 0.513) and Atkinson inequality by **-72.47%** (0.0503 to 0.0139) at negligible social cost change (+0.06%, $p = 0.24$).

![Figure 4. Multi-region evaluation and CIMO ablation at $\varepsilon = 0.5$: (a) road-network food desert fill rates across four US regional archetypes; (b) stepwise CIMO proposition ablation across 192 paired ecosystem-weeks. Source(s): Authors' own work.](figures/fig4_regional_ablation_and_equity.png)

### 5.3 The Privacy–Utility–Equity Frontier and Critical Breakdown Threshold

Sweeping $\varepsilon \in \{0.15, 0.25, 0.50, 1.0, 2.0, 5.0\}$ (**Figure 3**) reveals a critical operational crossover. `Naive_DP_Equity_LP` incurs higher social cost than `No_Share_Siloed` (\$155,858) across all $\varepsilon \le 0.50$ (\$205,982 at $\varepsilon = 0.25$; \$257,049 and 27.0% perishable waste at $\varepsilon = 0.15$), while `Naive_DP_DRO` underperforms Siloed even at $\varepsilon = 1.0$. Conversely, `PPERM-DRO` **beats `No_Share_Siloed` down to $\varepsilon = 0.25$** (\$149,801; Q1 fill rate 82.24% vs. 80.19%) and closes **75.6% of the Siloed-to-Oracle cost gap at $\varepsilon = 1.0$** (\$127,380 vs. \$118,163).

![Figure 3. Privacy–utility–equity frontier across $\varepsilon \in [0.15, 5.0]$: (a) mean weekly ecosystem social cost; (b) perishable food spoilage rate; (c) Q1 smallest-population tract fill rate. Source(s): Authors' own work.](figures/fig3_privacy_utility_equity_frontier.png)

### 5.4 Compound Disruption Stress Tests, Price of Fairness, and State-Wide Scalability

Under escalating disruption multipliers ($\sigma_{\text{shock}} \in \{0.75, 1.00, 1.35, 1.75\}$; **Figure 5a**), `No_Share_Siloed` tail deprivation $\text{CVaR}_{0.90}$ worsens by +42.7% (0.504 to 0.719), whereas `PPERM-DRO` ($\varepsilon = 0.5$) contains tail deprivation to 0.598 at $1.75\times$ shock severity—beating even exposed deterministic `Full_Vis_Equity_LP` (0.609). Sweeping $\lambda_{\text{eq}} \in [0, 60,000]$ (**Figure 5b**) shows that raising $\lambda_{\text{eq}}$ from $0$ to $18,000$ cuts tail deprivation by **-19.5%** and Atkinson inequality by **-88.1%** for just **+0.53%** in transport cost (\$14,062 to \$14,136; Bertsimas *et al.*, 2011). Finally, scaling from $N = 250$ to $N = 2,000$ real multi-state tracts (**Table IV**, **Figure 5c**) confirms that license-free `PPERM-ADMM` (`DP4`) overtakes interior-point `Clarabel` at $N = 1,000$ (0.615s vs. 0.747s) and achieves a **2.88× speedup at $N = 2,000$ (0.956s vs. 2.753s; 46,001 variables)** within a 1.43% realized cost gap.

**Table IV.** State-wide algorithmic scalability comparing interior-point conic optimization (`Clarabel`) against `PPERM-ADMM`.

| Census Tracts ($N$) | Regional Hubs ($H$) | Conic Decision Variables | Interior-Point `Clarabel` (s) | Proposed `PPERM-ADMM` (s) | Speedup Ratio | Realized Social Cost Gap (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 250 | 3 | 2,251 | 0.082 | 0.357 | 0.23× | 3.21% |
| 500 | 4 | 5,501 | 0.179 | 0.385 | 0.46× | 1.28% |
| 1,000 | 8 | 19,001 | 0.747 | 0.615 | **1.21×** | 1.13% |
| 2,000 | 10 | 46,001 | 2.753 | 0.956 | **2.88×** | 1.43% |

*Source(s):* Authors' own work.

![Figure 5. Stress-testing, distributive trade-offs, and scalability: (a) tail deprivation under escalating compound shocks; (b) transport efficiency versus tail-deprivation Pareto frontier; (c) state-wide runtime scaling of Clarabel SOCP versus PPERM-ADMM. Source(s): Authors' own work.](figures/fig5_shock_pareto_and_scalability.png)

---

## 6. Discussion and Implications

### 6.1 Theoretical Implications for the Responsiveness View and Supply Chain Design Science

This research advances supply chain theory in three ways. First, we extend the **Responsiveness View** (Richey *et al.*, 2022; Williams *et al.*, 2013) to privacy-constrained digital ecosystems. Prior literature largely equates greater visibility with superior adjustment capability, framing non-sharing as a relational trust failure (Christopher and Lee, 2004; Kembro and Näslund, 2014). Formalizing the **VVE Trilemma**, we show that when granular visibility creates donor margin exposure and recipient stigma, uncalibrated cryptographic privacy acts as an *endogenous information distortion*—a privacy-induced counterpart to the bullwhip effect (Lee *et al.*, 1997)—that disproportionately harms small peripheral communities. *Protected responsiveness* emerges only when precision shrinkage (`DP1`) and variance deconvolution (`DP2`) filter privacy noise before optimization.

Second, we advance transformative food-security logistics (Wieland, 2021; Grover *et al.*, 2026; Sengul Orgut and Lodree, 2023) by linking spatial food-environment structure to multi-echelon allocation. Showing across 84,119 US tracts that road-network travel barriers nearly triple `LILA 1&10` deserts (+167.4%) alongside 64.59% SNAP store churn explains why Euclidean proximity metrics starve isolated neighborhoods, and demonstrates how road-impedance $\text{CVaR}_\beta$ governance (`DP3`) enforces distributive justice (Atkinson, 1970; Rea *et al.*, 2021) at +0.53% transport cost. Third, our CIMO-based DSR architecture (Denyer *et al.*, 2008; Holmström *et al.*, 2009; van Aken *et al.*, 2016; Gupta *et al.*, 2024) exemplifies mechanism-driven, empirically grounded modeling in logistics research (Russo and Rao, 2025; Rao and Russo, 2026).

### 6.2 Managerial and Public Policy Implications

For **food-bank operations directors and retail donor consortia**, our findings provide an actionable rule: *never feed raw differentially private demand or store-surplus streams directly into deterministic or standard robust ERP optimizers*. Below $\varepsilon \le 0.5$, naive DP triggers dockside rationing, +43%–49% higher perishable waste, and severe under-service in small rural pantries. Deploying `PPERM-DRO` and license-free `PPERM-ADMM` lets food banks grant grocers mathematical $(\varepsilon, \delta)$-DP guarantees—unlocking perishable donations—while protecting rural fresh-food shares. For **USDA and public policymakers**, federal grant and TEFAP formulas should replace Euclidean radii with road-network `DD_SRAM` classifications (`3,945` hidden food-desert tracts) and historical SNAP store-exit hazard (`64.59%` churn) (USDA ERS, 2026).

### 6.3 Limitations and Future Research Directions

While our spatial networks, socio-demographics, road-tortuosity multipliers, and active donor stores come directly from nationwide federal registries, weekly demand and surplus shocks are evaluated via calibrated structural simulations; conducting a live field action-research pilot with a regional food bank and grocery partner represents an important next step (Holmström *et al.*, 2009). Extending `PPERM-DRO` to multi-stop cold-chain vehicle routing (Davis *et al.*, 2014; Balcik *et al.*, 2014), consumer stockpiling surges (Marzolf *et al.*, 2026), and Global South public distribution corridors (Russo and Rao, 2025) also offers fruitful directions.

### 6.4 Research Ethics and Data Availability

This study involves no human participants, animal subjects, or primary personally identifiable records, and therefore required no institutional review board human-subjects intervention approval. All empirical analyses rely exclusively on publicly available, de-identified aggregate federal datasets published by the US Department of Agriculture and the US Census Bureau (USDA ERS, 2026; USDA FNA, 2026). Complete mathematical proofs are provided in Supplementary Appendix S1, and full replication scripts and processed benchmark datasets accompany the submission in accordance with Emerald's Transparency and Openness Promotion (TOP) guidelines.

---

## 7. Conclusion

Digital supply chain ecosystems hold immense promise for alleviating food insecurity, yet converting digital visibility into coordinated physical distribution without turning visibility into stakeholder vulnerability remains a defining challenge. Combining a nationwide empirical audit of 84,119 US Census tracts and 703,441 longitudinal SNAP retailers with CIMO-grounded Design Science Research, this paper developed and validated `PPERM-DRO`. By uniting vector Rényi differential privacy, Empirical-Bayes spatial shrinkage, spectral cryptographic variance deconvolution, and road-impedance tail-equity governance, `PPERM-DRO` enables food-security ecosystems to protect sensitive commercial and household records while delivering responsive, low-waste, and spatially just nourishment to the communities that need it most.

---

## References

Abowd, J.M. (2018), "The U.S. Census Bureau adopts differential privacy", *Proceedings of the 24th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, pp. 2867–2867, doi: 10.1145/3219819.3226070.

Akkerman, R., Farahani, P. and Grunow, M. (2010), "Quality, safety and sustainability in food distribution: a review of quantitative operations management approaches and challenges", *OR Spectrum*, Vol. 32 No. 4, pp. 863–904, doi: 10.1007/s00291-010-0223-2.

Allcott, H., Diamond, R., Dubé, J.P., Handbury, J., Rahkovsky, I. and Schnell, M. (2019), "Food deserts and the causes of nutritional inequality", *The Quarterly Journal of Economics*, Vol. 134 No. 4, pp. 1793–1844, doi: 10.1093/qje/qjz015.

Atkinson, A.B. (1970), "On the measurement of inequality", *Journal of Economic Theory*, Vol. 2 No. 3, pp. 244–263, doi: 10.1016/0022-0531(70)90039-6.

Balcik, B., Beamon, B.M., Krejci, C.C., Muramatsu, K.M. and Ramirez, M. (2010), "Coordination in humanitarian relief chains: practices, challenges and opportunities", *International Journal of Production Economics*, Vol. 126 No. 1, pp. 22–34, doi: 10.1016/j.ijpe.2009.09.008.

Balcik, B., Iravani, S. and Smilowitz, K. (2014), "Multi-vehicle sequential resource allocation for a nonprofit distribution system", *IIE Transactions*, Vol. 46 No. 12, pp. 1279–1297, doi: 10.1080/0740817x.2013.876240.

Barratt, M. and Oke, A. (2007), "Antecedents of supply chain visibility in retail supply chains: a resource-based theory perspective", *Journal of Operations Management*, Vol. 25 No. 6, pp. 1217–1233, doi: 10.1016/j.jom.2007.01.003.

Bertsimas, D., Farias, V.F. and Trichakis, N. (2011), "The price of fairness", *Operations Research*, Vol. 59 No. 1, pp. 17–31, doi: 10.1287/opre.1100.0865.

Boyd, S., Parikh, N., Chu, E., Peleato, B. and Eckstein, J. (2011), "Distributed optimization and statistical learning via the alternating direction method of multipliers", *Foundations and Trends in Machine Learning*, Vol. 3 No. 1, pp. 1–122, doi: 10.1561/2200000016.

Chenarides, L., Grebitus, C., Lusk, J.L. and Printezis, I. (2021), "Food consumption behavior during the COVID-19 pandemic", *Agribusiness*, Vol. 37 No. 1, pp. 44–81, doi: 10.1002/agr.21679.

Christopher, M. and Lee, H. (2004), "Mitigating supply chain risk through improved confidence", *International Journal of Physical Distribution & Logistics Management*, Vol. 34 No. 5, pp. 388–396, doi: 10.1108/09600030410545436.

Condé, L., Voß, S., Küffner, C. and Hartmann, E. (2026), "Back to the future: orchestrating dynamic capabilities for AI-enabled supply chain design", *International Journal of Physical Distribution & Logistics Management*, pp. 1–41, doi: 10.1108/ijpdlm-01-2026-0022.

Davis, L.B., Sengul, I., Ivy, J.S., Brock, L.G. and Miles, L. (2014), "Scheduling food bank collections and deliveries to ensure food safety and improve access", *Socio-Economic Planning Sciences*, Vol. 48 No. 3, pp. 175–188, doi: 10.1016/j.seps.2014.04.001.

Delage, E. and Ye, Y. (2010), "Distributionally robust optimization under moment uncertainty with application to data-driven problems", *Operations Research*, Vol. 58 No. 3, pp. 595–612, doi: 10.1287/opre.1090.0741.

Denyer, D., Tranfield, D. and van Aken, J.E. (2008), "Developing design propositions through research synthesis", *Organization Studies*, Vol. 29 No. 3, pp. 393–413, doi: 10.1177/0170840607088020.

Dwork, C. and Roth, A. (2014), "The algorithmic foundations of differential privacy", *Foundations and Trends in Theoretical Computer Science*, Vol. 9 No. 3–4, pp. 211–487, doi: 10.1561/0400000042.

Grover, A.K., Herron, C.B., Fleitman, D. and Goldsby, T.J. (2026), "Food insecurity as a source of supply chain risk? An alternate perspective on a vicious cycle", *International Journal of Physical Distribution & Logistics Management*, Vol. 56 No. 11, pp. 529–547, doi: 10.1108/ijpdlm-06-2026-0347.

Gupta, M., Lowalekar, H., Chaudhari, C.V. and Groop, J. (2024), "A design science approach to manage spare parts distribution: combining design logic and Goldratt's thinking processes", *International Journal of Physical Distribution & Logistics Management*, Vol. 54 No. 7/8, pp. 775–801, doi: 10.1108/ijpdlm-08-2023-0288.

Hevner, A.R., March, S.T., Park, J. and Ram, S. (2004), "Design science in information systems research", *MIS Quarterly*, Vol. 28 No. 1, pp. 75–106, doi: 10.2307/25148625.

Hohenstein, N.O., Feisel, E., Hartmann, E. and Giunipero, L. (2015), "Research on the phenomenon of supply chain resilience", *International Journal of Physical Distribution & Logistics Management*, Vol. 45 No. 1/2, pp. 90–117, doi: 10.1108/ijpdlm-05-2013-0128.

Holmström, J., Ketokivi, M. and Hameri, A. (2009), "Bridging practice and theory: a design science approach", *Decision Sciences*, Vol. 40 No. 1, pp. 65–87, doi: 10.1111/j.1540-5915.2008.00221.x.

Ivanov, D. and Dolgui, A. (2020), "Viability of intertwined supply networks: extending the supply chain resilience angles towards survivability. A position paper motivated by COVID-19 outbreak", *International Journal of Production Research*, Vol. 58 No. 10, pp. 2904–2915, doi: 10.1080/00207543.2020.1750727.

Kalaiarasan, R., Agrawal, T.K., Olhager, J., Wiktorsson, M. and Hauge, J.B. (2023), "Supply chain visibility for improving inbound logistics: a design science approach", *International Journal of Production Research*, Vol. 61 No. 15, pp. 5228–5243, doi: 10.1080/00207543.2022.2099321.

Kembro, J. and Näslund, D. (2014), "Information sharing in supply chains, myth or reality? A critical analysis of empirical literature", *International Journal of Physical Distribution & Logistics Management*, Vol. 44 No. 3, pp. 179–200, doi: 10.1108/ijpdlm-09-2012-0287.

Kovács, G. and Spens, K.M. (2007), "Humanitarian logistics in disaster relief operations", *International Journal of Physical Distribution & Logistics Management*, Vol. 37 No. 2, pp. 99–114, doi: 10.1108/09600030710734820.

Kovács, G. and Spens, K. (2009), "Identifying challenges in humanitarian logistics", *International Journal of Physical Distribution & Logistics Management*, Vol. 39 No. 6, pp. 506–528, doi: 10.1108/09600030910985848.

Lee, H.L. (2004), "The triple-A supply chain", *Harvard Business Review*, Vol. 82 No. 10, pp. 102–112.

Lee, H.L., Padmanabhan, V. and Whang, S. (1997), "Information distortion in a supply chain: the bullwhip effect", *Management Science*, Vol. 43 No. 4, pp. 546–558, doi: 10.1287/mnsc.43.4.546.

Lien, R.W., Iravani, S.M.R. and Smilowitz, K.R. (2014), "Sequential resource allocation for nonprofit operations", *Operations Research*, Vol. 62 No. 2, pp. 301–317, doi: 10.1287/opre.2013.1244.

Lotspeich, S.C., Mullan, A.E., McGowan, L.D. and Hepler, S.A. (2025), "Combining straight-line and map-based distances to investigate the connection between proximity to healthy foods and disease", *Statistics in Medicine*, Vol. 44 No. 7, doi: 10.1002/sim.70054.

Marzolf, M.J., Miller, J.W. and Peinkofer, S.T. (2026), "Where's the beef? Consumer stockpiling of fresh meat during and following a disruption", *International Journal of Physical Distribution & Logistics Management*, Vol. 56 No. 11, pp. 417–434, doi: 10.1108/ijpdlm-05-2025-0261.

Mironov, I. (2017), "Rényi differential privacy", *2017 IEEE 30th Computer Security Foundations Symposium (CSF)*, pp. 263–275, doi: 10.1109/csf.2017.11.

Mohajerin Esfahani, P. and Kuhn, D. (2018), "Data-driven distributionally robust optimization using the Wasserstein metric: performance guarantees and tractable reformulations", *Mathematical Programming*, Vol. 171 No. 1–2, pp. 115–166, doi: 10.1007/s10107-017-1172-1.

Orgut, I.S., Ivy, J., Uzsoy, R. and Wilson, J.R. (2016), "Modeling for the equitable and effective distribution of donated food under capacity constraints", *IIE Transactions*, Vol. 48 No. 3, pp. 252–266, doi: 10.1080/0740817x.2015.1063792.

Peffers, K., Tuunanen, T., Rothenberger, M.A. and Chatterjee, S. (2007), "A design science research methodology for information systems research", *Journal of Management Information Systems*, Vol. 24 No. 3, pp. 45–77, doi: 10.2753/mis0742-1222240302.

Pettit, T.J., Croxton, K.L. and Fiksel, J. (2013), "Ensuring supply chain resilience: development and implementation of an assessment tool", *Journal of Business Logistics*, Vol. 34 No. 1, pp. 46–76, doi: 10.1111/jbl.12009.

Pujol, D., McKenna, R., Kuppam, S., Hay, M., Machanavajjhala, A. and Miklau, G. (2020), "Fair decision making using privacy-protected data", *Proceedings of the 2020 Conference on Fairness, Accountability, and Transparency*, pp. 189–199, doi: 10.1145/3351095.3372872.

Rao, S. and Russo, I. (2026), "Editorial: on the stewardship of IJPDLM in 2026 – from polestars to practice", *International Journal of Physical Distribution & Logistics Management*, Vol. 56 No. 1, pp. 1–8, doi: 10.1108/ijpdlm-02-2026-562.

Rea, D., Froehle, C., Masterson, S., Stettler, B., Fermann, G. and Pancioli, A. (2021), "Unequal but fair: incorporating distributive justice in operational allocation models", *Production and Operations Management*, Vol. 30 No. 7, pp. 2304–2320, doi: 10.1111/poms.13369.

Rhone, A., Williams, R. and Dicken, C. (2022), *Low-Income and Low-Foodstore-Access Census Tracts, 2015–19*, Economic Information Bulletin No. EIB-236, U.S. Department of Agriculture, Economic Research Service, Washington, DC.

Richey, R.G., Roath, A.S., Adams, F.G. and Wieland, A. (2022), "A responsiveness view of logistics and supply chain management", *Journal of Business Logistics*, Vol. 43 No. 1, pp. 62–91, doi: 10.1111/jbl.12290.

Rockafellar, R.T. and Uryasev, S. (2000), "Optimization of conditional value-at-risk", *The Journal of Risk*, Vol. 2 No. 3, pp. 21–41, doi: 10.21314/jor.2000.038.

Russo, I. and Rao, S. (2025), "Editorial: our polestars: articulating the vision and future of IJPDLM", *International Journal of Physical Distribution & Logistics Management*, Vol. 55 No. 2, pp. 121–129, doi: 10.1108/ijpdlm-03-2025-558.

Sengul Orgut, I., Brock III, L.G., Davis, L.B., Ivy, J.S., Jiang, S., Morgan, S.D., Uzsoy, R., Hale, C. and Middleton, E. (2016), "Achieving equity, effectiveness, and efficiency in food bank operations: strategies for Feeding America with implications for global hunger relief", *Advances in Managing Humanitarian Operations*, Springer, Cham, pp. 229–256, doi: 10.1007/978-3-319-24418-1_11.

Sengul Orgut, I., Ivy, J. and Uzsoy, R. (2017), "Modeling for the equitable and effective distribution of food donations under stochastic receiving capacities", *IISE Transactions*, Vol. 49 No. 6, pp. 567–578, doi: 10.1080/24725854.2017.1300358.

Sengul Orgut, I., Ivy, J.S., Uzsoy, R. and Hale, C. (2018), "Robust optimization approaches for the equitable and effective distribution of donated food", *European Journal of Operational Research*, Vol. 269 No. 2, pp. 516–531, doi: 10.1016/j.ejor.2018.02.017.

Sengul Orgut, I. and Lodree, E.J. (2023), "Equitable distribution of perishable items in a food bank supply chain", *Production and Operations Management*, Vol. 32 No. 10, pp. 3002–3021, doi: 10.1111/poms.14019.

Somapa, S., Cools, M. and Dullaert, W. (2018), "Characterizing supply chain visibility – a literature review", *The International Journal of Logistics Management*, Vol. 29 No. 1, pp. 308–339, doi: 10.1108/ijlm-06-2016-0150.

Tran, C., Fioretto, F., Van Hentenryck, P. and Yao, Z. (2021), "Decision making with differential privacy under a fairness lens", *Proceedings of the Thirtieth International Joint Conference on Artificial Intelligence (IJCAI-21)*, pp. 560–566, doi: 10.24963/ijcai.2021/78.

U.S. Department of Agriculture, Economic Research Service (USDA ERS) (2026), *Food Access Research Atlas: SNAP-authorized Retailer Access Map (SRAM) Data and Technical Documentation*, U.S. Department of Agriculture, Washington, DC, available at: https://www.ers.usda.gov/data-products/food-access-research-atlas (accessed 29 November 2026).

U.S. Department of Agriculture, Food and Nutrition Administration (USDA FNA) (2026), *Historical SNAP Retailer Locator Data (2005–2025), Store Tracking and Redemption System (STARS)*, U.S. Department of Agriculture, Alexandria, VA, available at: https://www.fna.usda.gov/snap/retailer-locator/data (accessed 29 November 2026).

van Aken, J.E. (2004), "Management research based on the paradigm of the design sciences: the quest for field-tested and grounded technological rules", *Journal of Management Studies*, Vol. 41 No. 2, pp. 219–246, doi: 10.1111/j.1467-6486.2004.00430.x.

van Aken, J., Chandrasekaran, A. and Halman, J. (2016), "Conducting and publishing design science research", *Journal of Operations Management*, Vol. 47–48 No. 1, pp. 1–8, doi: 10.1016/j.jom.2016.06.004.

Wieland, A. (2021), "Dancing the supply chain: toward transformative supply chain management", *Journal of Supply Chain Management*, Vol. 57 No. 1, pp. 58–73, doi: 10.1111/jscm.12248.

Wieland, A. and Durach, C.F. (2021), "Two perspectives on supply chain resilience", *Journal of Business Logistics*, Vol. 42 No. 3, pp. 315–322, doi: 10.1111/jbl.12271.

Williams, B.D., Roh, J., Tokar, T. and Swink, M. (2013), "Leveraging supply chain visibility for responsiveness: the moderating role of internal integration", *Journal of Operations Management*, Vol. 31 No. 7–8, pp. 543–554, doi: 10.1016/j.jom.2013.09.003.
