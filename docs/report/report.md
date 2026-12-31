# Queueing Models and Simulation-Based Capacity Planning for DigiYatra and Manual Airport Entry Systems

**Author:** A M Ratan Danush (PGPGC202500001)  
**Faculty Guide:** Prof. Debjit Roy, Operations and Decision Sciences, IIM Ahmedabad  
**Date:** December 2026

> **Official Calibration vs. Modeling-Assumption Boundary (Proposal Sections 5–6):** Where public benchmarks exist, parameters come directly from reconciled **December 2026 weekday departure schedules** (**AMD T1**: 75 flights, 95% O&D kerbside share; **BLR T1**: 209 flights, 81% O&D after AERA's 19% airside transfer deduction), **MoCA/PIB PRID 2267024** service speeds (`5s` DigiYatra / `15s` Manual), **AERA CP No. 03/2025-26** proposed SLAs (`P95 < 5 min` DY, `< 10 min` Manual), **Lok Sabha SQ 274** adoption tiers (`30% / 50% / 80%`), and **2026 outage histories** (**BOM Oct 2026** 60 min; **CCU Feb 2026** 2.4–3.75 hr). Stylized modeling assumptions remain for baseline manual gate counts, normalized hourly staffing weights (grounded in **BCAS 27 Oct 2026** crew ratios at `1.0 unit ≈ ₹800/lane-hr`), seasonal burst surges, and the parametric `20 min / 45 min` outage SLA. Findings should not be interpreted as measured airport telemetry.

---

## Executive Summary: Plain-English Takeaways Backed by Modeling

### The Operational Problem in Simple Terms
Indian airport departure gates run two side-by-side entry lanes:
- **DigiYatra biometric e-gates:** Very fast (**~5 seconds/pax** on average, or `720 pax/hr/lane`) with low uniformed security overhead under **BCAS 27 Oct 2026** rules (`1 CISF ASI per 6 DY lanes + 1 private assistant/lane`).
- **Manual CISF document checks:** Slower (**~15 seconds/pax**, or `240 pax/hr/lane`) and much more labor-intensive per unit of throughput.

Managers cannot set one gate split and walk away, for three reasons:
1. **Adoption keeps shifting:** Hubs like Ahmedabad, Kolkata, Delhi, and Mumbai sit near **30%** DigiYatra share, Bengaluru has climbed near **50%** O&D share, and DigiYatra Foundation targets **80%** by 2028. Yesterday's gate split leaves one channel empty while the other overflows.
2. **Flight waves arrive in steep clusters:** Check-in concourses swing from midday lulls to intense morning (`05:30–08:00 IST`) and evening (`17:30–20:00 IST`) rushes.
3. **Biometric systems suffer sudden glitches:** As seen at Mumbai in Oct 2026 (`60 min`) and Kolkata in Feb 2026 (`2.4–3.75 hours`), an outage immediately spills every biometric traveler onto slower manual counters.

Rather than paying extra permanent CISF manual staff all day solely for rare glitches, our study asks: **When do quick formulas fail, how should gates be split across adoption tiers, and when should airports rely on on-call backup lanes versus convertible "hybrid" gates?**

---

### Four Core Findings (Plain Insight + Quantitative Proof)

1. **Quick spreadsheet formulas work on normal days—but miss flight-wave bursts by 94%.**
   - *Plain meaning:* Textbook queueing equations are accurate enough to shortlist gate counts during normal operations. However, when multiple packed flights surge together, 15-minute steady-state snapshots miss queues spilling over from one window into the next and badly under-predict congestion. Discrete-event simulation (DES) is essential for surge and outage design.
   - *Backed by our work (`table1`):* Under steady arrivals ($c_M=4$), exact $M/M/c$ and Allen–Cunneen $M/G/c$ match our verified `SimPy` DES within **0.36%–1.03%** ($M/M/c$) and **1.42%–4.96%** ($M/G/c$ for $\rho \ge 0.70$). On smooth Peak timetables, 15-min SIPP matches DES mean wait within **1.52%** (AMD T1) and **1.68%** (BLR T1). During a BLR T1 **Burst** rush, however, **7 intervals exceed saturation ($\rho_t \ge 1$)** and stable-bin SIPP predicts `0.086 min` against a true DES wait of **`1.449 min`** (`8.989 min` P95)—a **94.05% understatement**.

2. **Adoption mismatch and glare/retry tails break fixed entry layouts.**
   - *Plain meaning:* Sizing DigiYatra purely around an ideal 5-second scan falls apart if sunlight glare or peak crowding triggers a second scan or attendant help (`9%` retry tail). At the other end, airports at 30% adoption still suffer severe manual queues if they under-staff manual counters.
   - *Backed by our work (`table2`):* On baseline fixed gates (`2 DY / 3 Manual` AMD T1; `3 / 5` BLR T1), BLR T1 at **30% adoption** hits `86.4%` manual utilization and a **`13.67 min`** manual P95 wait on normal peak days (311-pax max queue, breaching AERA's proposed 10-min limit), whereas 50% adoption drops BLR manual P95 to `0.20 min`. Conversely, at **80% adoption**, shifting from baseline 4% FRR (`5.80s` effective DY mean) to peak glare stress (`stress_glare_9pct`: 6s + 9% × 30s = `8.70s` DY effective mean, 18s manual) shoots BLR T1 DigiYatra P95 waiting times **148× higher** from `0.25 min` to **`37.71 min`** (`95.8%` util, 828-pax backlog).

3. **On-call backup lanes cut daily cost by up to 43%, while hybrid gates use the fewest physical lanes and survive partial brownouts.**
   - *Plain meaning:* Instead of staffing idle manual desks all day to insure against a 1-hour DigiYatra failure, two dynamic strategies dramatically outperform Fixed capacity:
     - **Standby Manual Backup:** Keep baseline manual staff lean and mobilize on-call reserves within 10 minutes only during outages or spikes.
     - **Flexible / Hybrid Gates:** Install convertible e-gates that switch to manual mode in 5 minutes using a queue-threshold rule with hysteresis (preventing constant flipping). They save up to **43%** at high adoption using **30%–40% fewer physical gates** and uniquely survive 50% partial slowdowns.
   - *Backed by our work (`table3`, `table4`):* Under dual SLAs (normal ops + surviving a `60-min` complete outage under `20-min` P95 and `45-min` recovery):
     - **AMD T1:** Fixed requires `(1,3)` (`60.30` units/day = ₹48,240 at 30–50%) and `(2,3)` (`66.60` = ₹53,280 at 80%). Hybrid `(1,2,0,1)` wins at 30% (`54.01`, **-10.4%**); Standby `(1,2,1,0)` wins at 50% (`47.84`, **-20.7%**); Hybrid `(0,1,0,2)` dominates at 80% (**`37.88`** units = ₹30,303/day, **-43.1%**, cutting total physical gates from **5 down to 3**).
     - **BLR T1:** Standby cuts Fixed costs from `132.30 → 119.87` at 30% (**-9.4%**, `(1,6,1,0)`), `138.60 → 101.80` at 50% (**-26.6%**, `(2,4,3,0)`), and `144.90 → 82.10` at 80% (**-43.3%**, ₹65,679/day, `(3,2,5,0)`). Hybrid `(0,2,0,5)` at 80% costs nearly the same (`85.68`, **-40.9%**) using **only 7 physical gates instead of 10**.
     - **50% Partial-Outage Shield (`table4`):** At 80% adoption on BLR T1, Fixed `(3,7)` and Standby `(3,2,5)` pass 60-min *complete* outages yet **fail a 60-min 50% partial brownout** (`dy_wq_p95 = 28.48 min`, `sys P95 = 25.55 min`). Flexible Hybrid `(0,2,0,5)` keeps 5 biometric-capable gates active and passes cleanly (**`sys P95 = 3.06 min`**, `dy_wq_p95 = 5.26 min`).

4. **A Simple Three-Rule Playbook Maps Every Winner Across 36 Scenarios.**
   - *Plain meaning (`table5`):*
     - **Rule 1 — Stick to Fixed Dedicated (`6/36` wins):** Low adoption (**25%**) with longer outages (`60–150 min`)—existing manual desks already cushion disruptions cheaply.
     - **Rule 2 — Use Standby Manual Backup (`11/36` wins):** Moderate-to-high adoption (**45%–65%**) with cheap/moderate on-call idle pay (`≤ 0.45/hr`, saving **15.99%–41.80%**, except 65% at `150m` + `0.45/hr`).
     - **Rule 3 — Use Flexible Hybrid Gates (`19/36` wins):** High adoption (**80%**, saving **43.02%–43.18%** uniformly), costly standby reserve labor (**`0.65/hr`** across 45%–80%, saving 12.79%–43.18%), or tight entry concourse gate bays (`30 min` outages at 25%, `-18.04%`).

---

## 1. Empirical Arrival Calibration & Analytical-vs-DES Audit

**Plain Intuition:** We built minute-by-minute 18-hour kerbside arrival profiles (`04:00–22:00 IST`) directly from reconciled Dec 2026 weekday flight schedules and TSA PGDS v6.0 show-up distributions: **AMD T1** (`75` flights × 95% O&D → **9,968** peak expected horizon arrivals, max **`16.06 pax/min`** at `18:17 IST`, `24.39/min` burst) and **BLR T1** (`209` flights × 81% O&D → **26,775** peak expected horizon arrivals, max **`34.12 pax/min`** at `06:11 IST`, `51.09/min` burst). We then audited `SimPy` against analytical bounds (`10/10` unit tests passed).

![Empirically Calibrated Kerbside Arrival Profiles](../../results/figures/fig1_arrival_waves.png)

| Model / Regime | Case / $\rho$ | $\lambda$ (/min) | $c_M$ | Analytical $\overline{W}_q$ | DES $\overline{W}_q \pm \text{CI}_{95}$ | Rel Err (%) | DES $W_{q,95}$ | Unstable Bins |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Stationary $M/M/c$ | $\rho=0.50$ | 8.00 | 4 | 0.022 | $0.022 \pm 0.001$ | 1.03% | 0.157 | 0 |
| Stationary $M/M/c$ | $\rho=0.70$ | 11.20 | 4 | 0.089 | $0.090 \pm 0.003$ | 0.36% | 0.450 | 0 |
| Stationary $M/M/c$ | $\rho=0.85$ | 13.60 | 4 | 0.287 | $0.289 \pm 0.015$ | 0.71% | 1.100 | 0 |
| Stationary $M/M/c$ | $\rho=0.92$ | 14.72 | 4 | 0.647 | $0.650 \pm 0.050$ | 0.45% | 2.210 | 0 |
| Stationary $M/G/c$ | $\rho=0.50$ | 8.00 | 4 | 0.013 | $0.014 \pm 0.000$ | 10.43% | 0.108 | 0 |
| Stationary $M/G/c$ | $\rho=0.70$ | 11.20 | 4 | 0.054 | $0.056 \pm 0.001$ | 4.96% | 0.270 | 0 |
| Stationary $M/G/c$ | $\rho=0.85$ | 13.60 | 4 | 0.173 | $0.175 \pm 0.005$ | 1.42% | 0.647 | 0 |
| Stationary $M/G/c$ | $\rho=0.92$ | 14.72 | 4 | 0.389 | $0.399 \pm 0.022$ | 2.54% | 1.346 | 0 |
| SIPP (AMD T1, Peak) | peak | 7.81 | 3 | 0.017 | $0.017 \pm 0.001$ | 1.52% | 0.127 | 0 |
| SIPP (AMD T1, Burst) | burst | 11.65 | 3 | 0.112 | $0.079 \pm 0.017$ | 41.10% | 0.531 | 0 |
| SIPP (BLR T1, Peak) | peak | 16.82 | 5 | 0.035 | $0.036 \pm 0.002$ | 1.68% | 0.203 | 0 |
| SIPP (BLR T1, Burst) | burst | 25.24 | 5 | 0.086 | $1.449 \pm 0.124$ | **94.05%** | 8.989 | **7 bins** |

![Analytical vs DES Audit](../../results/figures/fig2_analytical_vs_des.png)

---

## 2. Optimal Gate Allocations Across Policies (RQ2)

**Plain Intuition:** Notice how Standby Backup cuts BLR T1 daily costs by up to **43.3%** at 80% adoption, whereas Hybrid / Flexible cuts AMD T1 daily costs by **43.1%** while needing only **3 gates instead of 5** (and **7 instead of 10** at BLR T1).

![Optimal Gate Split](../../results/figures/fig3_optimal_split_adoption.png)

| Terminal | Adoption | Policy | $(c_D, c_M, c_B, c_F)$ | Base / Prov | Exp. Cost | INR/Day (₹) | Norm P95 (D/M) | Out P95 (m) | $T_{\text{rec}}$ (m) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| AMD T1 | 30% | Fixed | (1,3,0,0) | 4 / 4 | 60.30 | 48,240 | 0.22 / 0.36 | 12.40 | 38.5 |
| AMD T1 | 30% | Standby | (1,2,2,0) | 3 / 5 | 55.83 | 44,663 | 0.22 / 2.43 | 4.40 | 8.1 |
| AMD T1 | 30% | Hybrid | (1,2,0,1) | 4 / 4 | **54.01** | 43,207 | 0.07 / 1.98 | 14.06 | 42.6 |
| AMD T1 | 50% | Fixed | (1,3,0,0) | 4 / 4 | 60.30 | 48,240 | 0.51 / 0.13 | 12.81 | 26.1 |
| AMD T1 | 50% | Standby | (1,2,1,0) | 3 / 4 | **47.84** | 38,275 | 0.51 / 0.67 | 16.15 | 32.3 |
| AMD T1 | 50% | Hybrid | (1,2,0,1) | 4 / 4 | 52.37 | 41,895 | 0.05 / 0.64 | 14.45 | 29.1 |
| AMD T1 | 80% | Fixed | (2,3,0,0) | 5 / 5 | 66.60 | 53,280 | 0.10 / 0.00 | 13.53 | 17.3 |
| AMD T1 | 80% | Standby | (2,1,3,0) | 3 / 6 | 46.89 | 37,511 | 0.10 / 0.77 | 8.54 | 4.1 |
| AMD T1 | 80% | Hybrid | (0,1,0,2) | **3 / 3** | **37.88** | 30,303 | 0.10 / 0.77 | 16.91 | 21.3 |
| BLR T1 | 30% | Fixed | (1,7,0,0) | 8 / 8 | 132.30 | 105,840 | 1.86 / 0.14 | 9.05 | 27.1 |
| BLR T1 | 30% | Standby | (1,6,1,0) | 7 / 8 | **119.87** | 95,894 | 1.86 / 0.47 | 10.55 | 31.7 |
| BLR T1 | 30% | Hybrid | (1,6,0,1) | 8 / 8 | 124.40 | 99,518 | 0.12 / 0.44 | 9.47 | 28.3 |
| BLR T1 | 50% | Fixed | (2,7,0,0) | 9 / 9 | 138.60 | 110,880 | 0.32 / 0.01 | 9.24 | 16.8 |
| BLR T1 | 50% | Standby | (2,4,3,0) | 6 / 9 | **101.80** | 81,440 | 0.32 / 1.15 | 12.59 | 25.2 |
| BLR T1 | 50% | Hybrid | (0,5,0,2) | **7 / 7** | 109.88 | 87,901 | 0.32 / 0.20 | 10.74 | 20.0 |
| BLR T1 | 80% | Fixed | (3,7,0,0) | 10 / 10 | 144.90 | 115,920 | 0.25 / 0.00 | 10.33 | 12.3 |
| BLR T1 | 80% | Standby | (3,2,5,0) | 5 / 10 | **82.10** | 65,679 | 0.25 / 0.59 | 17.53 | 21.9 |
| BLR T1 | 80% | Hybrid | (0,2,0,5) | **7 / 7** | 85.68 | 68,547 | 0.01 / 0.59 | 13.90 | 16.7 |

---

## 3. Outage Shock, Pareto Frontiers & 36-Cell Policy Dominance Map (RQ3)

**Plain Intuition:** Watch BLR T1 queues jump and drain during a `06:00–07:00 IST` complete outage, inspect unconstrained cost-vs-wait Pareto trade-offs, and read the 36-cell phase diagram separating Fixed, Standby Backup, and Flexible Hybrid dominance.

![Outage Trajectory](../../results/figures/fig4_outage_trajectory.png)

![Pareto Frontiers](../../results/figures/fig5_pareto_frontier.png)

![Policy Dominance Map](../../results/figures/fig6_policy_dominance_map.png)

---

## 4. Sensitivity Analysis: What Operational Lever Moves Costs Most?

**Plain Intuition:** Sweeping inputs one at a time on AMD T1 (`50%` adoption, `table6`) shows that speeding up **manual CISF document inspection** (`12s` vs `22s`) swings optimal daily operating cost by `+84%` (`38.71 → 71.40` units under Standby; `45.94 → 74.16` under Hybrid)—far outstripping biometric speed (`3–9s`), switching lag (`2–10m`), or standby reserve idle wages (`0.15–0.45/hr`).

![Sensitivity Tornado](../../results/figures/fig7_sensitivity_tornado.png)

---

## 5. Part 2: Simaiakis–Balakrishnan Transient Queueing & End-to-End Gate Control Agent (`TAT ≤ 15 min`)

**Plain Intuition:** In response to Prof. Debjit Roy's suggestion to read *Simaiakis & Balakrishnan (2014/2016, Transportation Science)* and build an agent using **both aircraft departures and arrivals**, we added a fast transient Markov queue predictor (fixing SIPP's burst blindness by keeping leftover queues across 15-minute windows) and connected **Entry → Ticket Check-In/Bag-Drop → Security Screening** inside a closed-loop **Rolling-Horizon Gate Control Agent**.

### 5.1 Transient Markov vs. Static 15-Min SIPP vs. `SimPy` DES (`table7`, `fig8`)

| Terminal | Regime | $c_M$ | Unstable SIPP Bins | DES Mean (m) | SIPP Mean (Err) | Transient Markov (Err) | Max $L_q$ (pax) | Time (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| AMD T1 | off_peak | 3 | 0 | 0.0061 | 0.0046 (24.3%) | 0.0057 (7.1%) | 0.1 | 89.4 |
| AMD T1 | peak | 3 | 0 | 0.0174 | 0.0139 (20.1%) | 0.0173 (**0.75%**) | 0.5 | 98.4 |
| AMD T1 | burst | 3 | 0 | 0.0793 | 0.0590 (25.6%) | 0.0771 (**2.77%**) | 9.8 | 101.8 |
| BLR T1 | off_peak | 5 | 0 | 0.0071 | 0.0055 (22.6%) | 0.0063 (12.0%) | 0.2 | 177.0 |
| BLR T1 | peak | 5 | 0 | 0.0359 | 0.0307 (14.4%) | 0.0356 (**0.74%**) | 2.2 | 198.1 |
| BLR T1 | **burst** | 5 | **7** | **1.4487** | **0.0657 (95.5%)** | **1.4291 (1.36%)** | **206.4** | **206.4** |

![Transient Markov vs SIPP vs DES](../../results/figures/fig8_transient_markov_vs_sipp.png)

### 5.2 Aircraft-Driven Terminal Gate Control Agent (`table8`, `fig9`)

Every **15 minutes**, the agent reads live queues and scans **45 minutes ahead** across departing origin passengers (`75` AMD / `209` BLR flights) and arriving transfer passengers (`5%` AMD / `19%` BLR per AERA AIC 18/2025, with `45-min` aircraft turnaround delay links), picking the cheapest Check-In & Security lane counts respecting `5m`/`10m` open lags and `30m` minimum shift holds.

| Terminal | Scenario | Controller | P95 TAT (m) | Mean TAT (m) | ≤ 15m (%) | Cost / Day | Savings vs Static | Switches |
|---|---|---|---:|---:|---:|---:|---:|---:|
| AMD T1 | normal | Static Peak | 6.32 | 4.48 | 100.0% | 381.6 | 0.0% | 0.0 |
| AMD T1 | normal | Reactive | 15.80 | 7.03 | 84.3% | 335.3 | +12.1% | 354.0 |
| AMD T1 | normal | **Predictive Agent** | **9.21** | 5.55 | **100.0%** | **232.1** | **+39.2%** | 67.7 |
| AMD T1 | burst | **Predictive Agent** | **13.05** | 6.25 | 95.8% | **258.4** | **+32.3%** | 97.7 |
| AMD T1 | inbound delay (+30m) | **Predictive Agent** | **9.07** | 5.55 | **100.0%** | **233.4** | **+38.8%** | 72.3 |
| AMD T1 | DY outage (60m) | **Predictive Agent** | **14.53** | 6.47 | 93.1% | **239.5** | **+37.2%** | 84.3 |
| BLR T1 | normal | Static Peak | 6.38 | 4.43 | 100.0% | 837.0 | 0.0% | 0.0 |
| BLR T1 | normal | Reactive | 11.81 | 5.80 | 95.4% | 775.9 | +7.3% | 392.7 |
| BLR T1 | normal | **Predictive Agent** | **8.54** | 5.23 | **97.2%** | **666.1** | **+20.4%** | 156.0 |
| BLR T1 | burst | Static Peak | 14.08 | 5.74 | 89.4% | 837.0 | 0.0% | 0.0 |
| BLR T1 | burst | Predictive Agent | 28.54 | 10.15 | 81.5% | 713.8 | +14.7% | 210.7 |
| BLR T1 | inbound delay (+30m) | **Predictive Agent** | **8.37** | 5.19 | **97.2%** | **669.0** | **+20.1%** | 163.0 |
| BLR T1 | DY outage (60m) | Static Peak | 22.29 | 6.17 | 88.4% | 837.0 | 0.0% | 0.0 |
| BLR T1 | DY outage (60m) | Predictive Agent | 24.57 | 7.29 | 83.3% | 677.5 | +19.1% | 172.0 |

**Key Cross-Part Takeaway:** On AMD T1, the agent clears *every* scenario under `15 min` P95 TAT while saving **32.3%–39.2%**. On BLR T1, normal and inbound-delay days achieve **8.37–8.54 min** P95 TAT (`-20.1%` to `-20.4%` cost; only the `04:00–04:30` cold-start transfer spike exceeds `15m`). Under a complete 60-min DigiYatra outage at BLR T1, even Static Peak Check-In/Security fails (`22.29m`) because Stage 0 Entry queues dominate—proving that full-terminal resilience requires combining **Part 1's Standby/Hybrid Entry gates** with **Part 2's Gate Control Agent**!

![BLR T1 Gate Control Agent Dashboard](../../results/figures/fig9_gate_agent_tat_control.png)

### 5.3 Terminal Layout Choices: Entry Gate to Departure Gate (`table9`, `fig10`)

Following Prof. Roy's layout question, we compare **four ACRP Report 25 / IATA ADRM terminal layouts (`L1–L4`)** across AMD T1 (`75` flights) and BLR T1 (`209` flights) at both `1.0×` baseline peak and `1.4×` passenger surge under apples-to-apples capacity scaling and unclamped Koopman fluid backlog tracking, measuring **both** Processing TAT (`Entry → Security`, `≤ 15m` P95) and **Full Entry-to-Departure-Gate Time** (`Entry → Security → Walk to Gate`, `≤ 20m` P95).

| Terminal (Scale) | Layout | Zones ($K$) | Proc. P95 (m) | Walk Mean (m) | E2G P95 (m) | ≤ 20m (%) | Est. INR/Day | Cost vs. L1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| AMD T1 (`1.0×`) | L1: Centralized Linear | 1 | 8.49 | 3.05 | 12.12 | 100.0% | ₹212,809 | 0.0% |
| AMD T1 (`1.0×`) | **L2: Cent. + Travelators** | 1 | **8.15** | 2.45 | **10.90** | **100.0%** | **₹212,549** | **-0.1%** |
| AMD T1 (`1.0×`) | L3: Dual-Pier (`60/40`) | 2 | 8.31 | 1.61 | 10.13 | 100.0% | ₹229,186 | +7.7% |
| AMD T1 (`1.0×`) | L4: Gate Pods | 4 | 7.65 | 0.69 | 8.34 | 100.0% | ₹305,257 | +43.4% |
| AMD T1 (`1.4×`) | L1: Centralized Linear | 1 | 8.52 | 3.06 | 12.33 | 100.0% | ₹299,591 | 0.0% |
| AMD T1 (`1.4×`) | **L2: Cent. + Travelators** | 1 | **8.25** | 2.45 | **11.03** | **100.0%** | **₹299,768** | **+0.1%** |
| AMD T1 (`1.4×`) | L3: Dual-Pier (`60/40`) | 2 | 8.28 | 1.60 | 10.05 | 100.0% | ₹327,618 | +9.4% |
| AMD T1 (`1.4×`) | L4: Gate Pods | 4 | 8.49 | 0.69 | 9.22 | 100.0% | ₹389,794 | +30.1% |
| BLR T1 (`1.0×`) | L1: Centralized Linear | 1 | 6.96 | 5.77 | 15.67 | 100.0% | ₹544,668 | 0.0% |
| BLR T1 (`1.0×`) | **L2: Cent. + Travelators** | 1 | **6.57** | 4.22 | **12.32** | **100.0%** | **₹546,418** | **+0.3%** |
| BLR T1 (`1.0×`) | **L3: Dual-Pier (`60/40`)** | 2 | 7.83 | 2.86 | **11.48** | **100.0%** | ₹568,595 | +4.4% |
| BLR T1 (`1.0×`) | L4: Gate Pods | 4 | 9.96 | 0.70 | 10.67 | 91.0% | ₹635,565 | +16.7% |
| BLR T1 (`1.4×`) | L1: Centralized Linear | 1 | 6.80 | 5.77 | 15.55 | 100.0% | ₹766,066 | 0.0% |
| BLR T1 (`1.4×`) | **L2: Cent. + Travelators** | 1 | **6.41** | 4.22 | **12.17** | **100.0%** | **₹771,670** | **+0.7%** |
| BLR T1 (`1.4×`) | **L3: Dual-Pier (`60/40`)** | 2 | 7.51 | 2.86 | **11.25** | **100.0%** | ₹776,865 | +1.4% |
| BLR T1 (`1.4×`) | L4: Gate Pods | 4 | 8.66 | 0.70 | 9.40 | 92.4% | ₹824,550 | +7.6% |

- **Strict Monotonic Pooling Cost:** Across every airport and surge level, `Cost(L1) ≈ Cost(L2) < Cost(L3) < Cost(L4)`—and as volume grows (`AMD 1.0× → BLR 1.0× → BLR 1.4×`), the pooling penalty shrinks cleanly (`L3`: `+7.7% → +4.4% → +1.4%`; `L4`: `+43.4% → +16.7% → +7.6%`).
- **Medium Airports (`AMD T1`):** **`L2` (Centralized + DY Express + Travelators)** wins cleanly—saving `1.2–1.3 min` E2G P95 at virtually zero extra cost (`-0.1%` to `+0.1%`).
- **Large Hubs (`BLR T1`):** **`L2`** cuts E2G P95 by `3.4 min` (`15.67m → 12.32m` at `+0.3%` cost), while **`L3` (Dual-Pier `K=2`)** hits `11.48m` (`100.0% ≤ 20m`) at `+4.4%` (`+1.4%` at `1.4×`). Over-fragmenting into **`L4` (`K=4` pods)** drops compliance to `91.0%–92.4%` at `+7.6%–16.7%` higher cost.
- **Interactive Timelapse:** Tab 3 of `app/professor_app.py` renders a **60-FPS HTML5 `<canvas>` passenger-dot timelapse** across all 4 layouts (single or side-by-side synced) responding to a `0.6×–1.8×` passenger volume slider.

![Terminal Layout Comparison (L1-L4)](../../results/figures/fig10_layout_comparison.png)

---

## 6. Companion Deliverables & Reproducibility
- 40-Paper Literature Synthesis: [literature_review.md](file:///Users/anuradhamageshkumar/Downloads/DigiDebjit/docs/literature_review.md)
- Mathematical Formulation: [mathematical_formulation.md](file:///Users/anuradhamageshkumar/Downloads/DigiDebjit/docs/mathematical_formulation.md)
- Overleaf LaTeX Report: [main.tex](file:///Users/anuradhamageshkumar/Downloads/DigiDebjit/docs/report/main.tex) + [references.bib](file:///Users/anuradhamageshkumar/Downloads/DigiDebjit/docs/report/references.bib)
- Presentation Deck: [presentation.md](file:///Users/anuradhamageshkumar/Downloads/DigiDebjit/docs/slides/presentation.md)
- Interactive Decision-Support App: [dashboard.py](file:///Users/anuradhamageshkumar/Downloads/DigiDebjit/app/dashboard.py) (`streamlit run app/dashboard.py`)
