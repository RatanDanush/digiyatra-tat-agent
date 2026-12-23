# Literature Review & Research Gap Positioning (Expanded 40-Paper Corpus)

**Project:** Queueing Models and Simulation-Based Capacity Planning for DigiYatra and Manual Airport Entry Systems  
**Institution:** Indian Institute of Management Ahmedabad (Operations and Decision Sciences)

---

## 1. Overview of Research Streams

The capacity allocation and outage contingency problem for parallel biometric (DigiYatra) and manual airport entry channels synthesizes **40 peer-reviewed Operations Research, Management Science, and Aviation Studies** (plus Indian regulatory benchmarks) across three core methodological streams:

1. **Stream 1 — Airport Biometric E-Gates, Self-Service Kiosks & Adoption Segmentation:** Empirical false rejection rates (FRRs), parallel automated vs. manual queue design, willingness-to-pay/adoption heterogeneity, and terminal digitization.
2. **Stream 2 — Non-Stationary Queueing Approximations & Airport Checkpoint Simulation–Optimization:** Two-moment $GI/G/m$ models, SIPP/PSA vs. backlog-carryover, flight-wave show-up curves, and DES + optimization for dynamic lane staffing.
3. **Stream 3 — Cross-Trained Servers, Hysteretic Switching Control & Failure-Prone Backup Staffing:** Monotone hysteretic policies under switching lags/setups, standby surge staffing, resource pooling under server failures, and disruption switching curves.

---

## 2. Stream-by-Stream Synthesis

### Stream 1: Biometric E-Gates, Self-Service & Adoption Segmentation
- **Empirical Biometric Friction:** Sánchez del Río et al. (2016) document real-world facial-recognition FRRs of **6.32%–11.99%** in European automated border control (ABC) e-gates alongside multi-minute user-confusion outliers requiring manual fallback, directly validating our sensitivity bounds (1%–9% FRR + retry tails). Huang et al. (2016) model parallel E-GATE and manual immigration lanes via DES at Taoyuan T2, demonstrating that prioritizing automated gates mitigates officer shortages.
- **Adoption Heterogeneity & Parallel Lane Welfare:** Kuo & Jou (2018) and Halpern et al. (2021) establish persistent passenger heterogeneity across trip length, privacy sensitivity, and manual-counter preferences. Wu & Yang (2021) optimize cost–wait trade-offs in semi-attended self-service queues, while Roet-Green & Shetty (2022) prove that well-designed parallel expedited lanes can improve both aggregate and individual welfare—especially when expedited-lane efficiency is improved.
- **Indian Terminal Context:** Kashefi et al. (2025) evaluate e-gates and self-service kiosks at Mumbai International Airport via hybrid BPMN + Simul8 simulation, finding 58% overall sojourn reductions under fixed resources—though without disclosing arrival/service parameters or modeling DigiYatra outages.

### Stream 2: Non-Stationary Queueing & Airport Simulation–Optimization
- **Analytical Foundations & Accuracy Audits:** Allen (1990) and Whitt (1993) provide two-moment $GI/G/m$ mean and tail approximations, while Green & Kolesar (1991) and Green, Kolesar & Soares (2001) formalize PSA and SIPP staffing—proving independent-period models underestimate carryover congestion during cyclic peaks. Stolletz (2008) introduces Stationary Backlog-Carryover (SBC) for $\rho(t) \ge 1$ periods, Feldman et al. (2008) prove convergence of simulation-based Iterative Staffing (ISA), and Heemskerk et al. (2022) address overdispersed arrivals. In automated container and robotic fulfillment terminals, Lamballais, Roy & de Koster (2017) and Roy, de Koster & Bekker (2020) establish the methodological standard of auditing analytical approximations against DES using % relative error across utilization regimes.
- **Show-Up Profiles & Checkpoint Staffing:** Joustra & van Dijk (2001), van Dijk & van der Sluis (2006), Bruno & Genovese (2010), and Manataki & Zografos (2010) pioneered airport check-in DES, IP staffing, and macro terminal dynamics. Recent advances integrate flight-wave show-up estimation and optimization: Hanumantha et al. (2020), Pérez et al. (2021), Brun et al. (2025), Sang et al. (2026), and Bernstein et al. (2026) optimize security checkpoint lane openings under waiting-time SLAs using ML/structural show-up curves, simulated annealing, MILP, and agent-based simulation.

### Stream 3: Flexible Servers, Switching-Curve Control & Disruption Backup
- **Hysteretic Switching Under Lags & Setups:** Lu & Serfozo (1984) prove that dynamic capacity control under switching costs follows a monotone **hysteretic (dual-threshold)** policy preventing rapid oscillation. Chan, Armony & Bambos (2016) show that myopic switching collapses under setup delays without hysteresis (`MWM-H`). In airport checkpoints specifically, Martonosi (2011) proves that switching lags invalidate myopic rules (`modified cμ`) and can underperform static plans without lookahead.
- **Cross-Training, Surge Reserves & Server Failures:** Wallace & Whitt (2005) and Akşin et al. (2007) establish limited-flexibility pooling gains; Chan, Huang & Sarhangian (2021) derive shift-constrained reassignment policies; Işık et al. (2022) analyze costly non-collaborative switching; Wu et al. (2023) optimize mobile server routing across distributed airport queues; Chen, Dong & Shi (2025) derive surge look-ahead index routing; and Hu, Chan & Dong (2025) optimize two-stage base + standby reserve staffing (saving 10%–16% vs. single-stage plans).
- **Failure-Prone Pooling & Disruption Switching Curves:** Crucially, Andradóttir, Ayhan & Down (2017) prove that classical pooling insights break down when servers fail, while Ahmadi-Javid & Hoseinpour (2019) co-optimize primary and backup rerouting under interruptions. Synthesizing automation trade-offs (Roy & de Koster, 2018; Azadeh, de Koster & Roy, 2019; Roy et al., 2022) and warehouse disruption switching curves (Kumawat & Roy, 2024), this project models flexible airport gates as a state-dependent hysteretic switching-curve policy under correlated DigiYatra outages.

---

## 3. Expanded Comparative Literature Matrix

| Study (Author, Year) | Venue | Stream | Arrival & Service Model | Method | Objective & Constraints | Key Finding |
|---|---|---|---|---|---|---|
| **Huang et al. (2016)** | *JATM* | S1 | APIS waves; 25–45s manual vs. E-GATE | DES (Arena) + Delphi | Min shift hrs s.t. ≤10m wait SLA | E-GATE prioritization cuts work hrs >54.7% |
| **Sánchez del Río et al. (2016)** | *Comput. Secur.* | S1 | Empirical 10s ABC e-gate; 6.32–11.99% FRR | Field audit + lighting ROC | Assess FAR/FRR/throughput | Confusion outliers hit 5m; FRR drops w/ multimodal |
| **Kuo & Jou (2018)** | *Transp. Res. A* | S1 | Stated preference across haul lengths | Spike-model WTP | Quantify manual counter WTP | Long-haul flyers retain strong manual preference |
| **Halpern et al. (2021)** | *JATM* | S1 | 6,082 pax digital segmentation | TwoStep Cluster + ANOVA | Identify biometric segments | Manual segment persists due to privacy/dignity |
| **Wu & Yang (2021)** | *Comput. OR* | S1 | $M/M/(1+c)$ two-phase self-service | Matrix-geometric QBD + CPSO | Min cost & wait bi-objective | Exact stability & cost-wait frontier |
| **Roet-Green & Shetty (2022)** | *MSOM* | S1 | Strategic enrollment into PreCheck vs std | Game eq. + resource split | Max social & individual welfare | Improving fast-lane speed raises fairness |
| **Kashefi et al. (2025)** | *WSC* | S1 | ~95k pax Mumbai departure terminal | BPMN + DES (Simul8) | Min sojourn s.t. 42 resources | E-gates cut terminal time 58%, throughput +18% |
| **Allen (1990); Whitt (1993)** | *Academic / POM* | S2 | Renewal $GI/G/m$ ($C_a^2, C_s^2$) | Two-moment approx. | Mean & tail wait estimation | Standard engineering $M/G/c$ baseline |
| **Green & Kolesar (1991, 2001)** | *MS / OR* | S2 | Cyclic NHPP $\lambda(t)$ | PSA, SIPP, Lag-SIPP | Min staffing s.t. delay SLA | Naive SIPP understaffs cyclic peaks |
| **Stolletz (2008)** | *EJOR* | S2 | $M(t)/M(t)/c(t)$ incl. $\rho(t) \ge 1$ | Stationary Backlog-Carryover | Track transient backlogs | Outperforms SIPP during overload bursts |
| **Feldman et al. (2008)** | *Manag. Sci.* | S2 | $M_t/M/s_t + M$ w/ abandonment | Iterative Staffing (ISA) | Stabilize time-varying delay | ISA/MOL stabilize wait across demand swings |
| **Joustra & van Dijk (2001); van Dijk & van der Sluis (2006)** | *WSC / EJOR* | S2 | Flight-wave non-stationary check-in | DES + Integer Programming | Min desk-hrs s.t. wait SLA | Simultaneous drop in wait & desk-hours |
| **Bruno & Genovese (2010); Manataki & Zografos (2010)** | *ENDM / JATM* | S2 | Airport counter & macro terminal flows | Math opt. / System Dynamics | IATA LoS vs. staffing cost | Validated at Naples & Athens airports |
| **Lamballais et al. (2017); Roy et al. (2020)** | *EJOR / OR* | S2 | Automated terminal/warehouse networks | SOQN + DES validation | Throughput/cost optimization | % relative-error audit across utilizations |
| **Hanumantha et al. (2020); Pérez et al. (2021)** | *IISE / WSC* | S2 | Forecasted Phoenix/PreCheck SSCP waves | ML + OptQuest / Simio | Dynamic lane staffing s.t. TSO caps | Dynamic TSO shifts cut cycle time 31.4% |
| **Heemskerk et al. (2022)** | *EJOR* | S2 | Overdispersed Cox arrivals | Heavy-traffic staffing rule | Stabilize slot performance | Modest server shifts absorb overdispersion |
| **Brun et al. (2025); Sang et al. (2026)** | *JATM* | S2 | Dynamic/LiDAR checkpoint inflows | GSA + ILP / Stoch. Opt + ABS | Min lines/wait w/ labor rules | Cuts wait 6.4–10.3% w/ zero added headcount |
| **Bernstein et al. (2026)** | *MSOM* | S2 | Flight show-up profiles + IR sensors | Structural MLE + ML | Short-term inflow forecasting | Hybrid show-up + ML improves surge prediction |
| **Simaiakis & Balakrishnan (2014/2016)** | *Transp. Sci.* | S2 | Scheduled pushbacks + 15-min arrival throughput $A(t)$ | Two-module $\tau_0 + \alpha R(t)$ + transient $D(t)/E_k(t)/1$ Markov chain | Predict queue carryover, taxi-out delay & variance | Eliminates static SIPP blindness; enables live control |
| **Simaiakis et al. (2014)** | *IEEE T-ITS* | S2/S3 | Field-tested BOS departure control | Pushback rate control (PRC) | Curb excessive queue buildup | Real-time departure gating cuts surface delay & fuel |
| **Lu & Serfozo (1984); Chan et al. (2016)** | *OR / Queueing Syst.* | S3 | Parallel queues w/ switching setups | MDP / Fluid drift (`MWM-H`) | Min switching + wait; stability | Hysteresis prevents thrashing & collapse |
| **Wallace & Whitt (2005); Akşin et al. (2007)** | *MSOM / POM* | S3 | Multi-skill service pools | Resource-pooling + DES | Min staffing s.t. class SLAs | Limited flexibility captures full pooling |
| **Martonosi (2011)** | *IIE Trans.* | S3 | Two Boston security queues + lag $\theta$ | Fluid ADP lookahead | Min wait w/ switching lag | Myopic rules fail; switching is anticipatory |
| **Andradóttir et al. (2017); Ahmadi-Javid & Hoseinpour (2019)** | *EJOR* | S3 | Failure-prone pools / interruptions | Stoch. queueing / MINLP | Mean vs. variance; backup routing | Reliable pooling rules fail under breakdowns |
| **Chan et al. (2021); Işık et al. (2022)** | *OR / POM* | S3 | Shift/buffer-constrained cross-trained pools | Fluid DP / Stoch. control | Min transient wait / max profit | Shift flexibility saves 10–50% wait cost |
| **Wu et al. (2023); Chen et al. (2025)** | *Transp. Sci. / OR* | S3 | Distributed airport / surge N-model | Branch-price-cut / Fluid index | Mobile routing & overflow routing | Dynamic lookahead beats static schedules |
| **Hu et al. (2025)** | *Manag. Sci.* | S3 | Doubly stochastic arrivals + base/surge | Two-stage fluid/diffusion opt. | Min base + premium surge staff | Saves 10–16% vs. single-stage planning |
| **Kumawat & Roy (2024)** | *IISE Trans.* | S3 | Multi-class orders w/ disruption risk | Stochastic DP + heuristics | Min shipping + delay under risk | Optimal switching-curve thresholds under risk |
| **This Study (2026)** | *IIMA ODS* | **S1+S2+S3** | **AMD/BLR schedules + TSA show-up + 5s/15s + FRR** | **$M/G/c$, SIPP + `SimPy` DES + CRN Opt.** | **Min cost s.t. AERA P95 & outage SLAs** | **Analytical audit + 3-policy dominance playbook** |

---

## 4. Research Gap & Novelty Mapped to RQ1–RQ3

1. **Gap 1 (RQ1 — Biometric Retry Tails & Non-Stationary Bursts):** Stream 1 documents 6%–12% real-world biometric FRRs (Sánchez del Río et al., 2016) and persistent manual demand (Halpern et al., 2021), while Stream 2 shows SIPP breaks under bursts (Stolletz, 2008). Yet no study quantifies how FRR retry tails and Indian flight-wave bursts jointly distort DigiYatra vs. manual waits relative to stationary queueing bounds.
2. **Gap 2 (RQ2 — Differentiated AERA SLAs & BCAS Staffing Economics):** Under AERA CP No. 03/2025-26 (`P95 < 5 min` DigiYatra vs. `P95 < 10 min` Manual) and BCAS's Oct 2026 staffing order (1 CISF ASI / 6 e-gates + private PSA), automated and manual channels have sharply asymmetric speeds (`5s vs. 15s`) and staffing costs—requiring joint cost-minimizing and fixed-budget Pareto optimization.
3. **Gap 3 (RQ3 — Correlated Outage Rerouting & Dominance Boundaries):** Stream 3 proves hysteretic switching curves handle switching lags and disruptions (Lu & Serfozo, 1984; Martonosi, 2011; Kumawat & Roy, 2024; Hu et al., 2025), while empirical 2026 Indian outages (Kolkata Feb 2026, Mumbai Oct 2026) reveal correlated common-cause failures. This study bridges both by deriving explicit **2D regime-dominance rules** separating Fixed Dedicated, Standby Manual Backup, and Hybrid/Flexible switching gates.
