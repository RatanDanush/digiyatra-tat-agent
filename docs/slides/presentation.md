# Presentation Deck: Queueing Models and Simulation-Based Capacity Planning for DigiYatra and Manual Airport Entry Systems

**Student:** A M Ratan Danush (PGPGC202500001)  
**Faculty Guide:** Prof. Debjit Roy | Operations & Decision Sciences, IIM Ahmedabad  
**Date:** December 2026

---

## Slide 1: The Operational Challenge at Indian Airport Entry
- **Two Parallel Channels (MoCA / PIB PRID 2267024):** Fast automated DigiYatra facial-recognition e-gates (**~5s/pax**, `720 pax/hr/lane`) run alongside slower manual CISF document checks (**~15s/pax**, `240 pax/hr/lane`).
- **Why Static Gate Plans Fail Today:**
  1. **Divergent Adoption (Lok Sabha SQ 274):** Hubs like AMD, CCU, DEL, BOM sit near **30%**, Bengaluru reaches **~50%**, and DigiYatra Foundation targets **80% by 2028**.
  2. **Differentiated Proposed SLAs (AERA CP 03/2025-26):** P95 waits `< 5 min` (DigiYatra) vs. `< 10 min` (Manual) *(proposed, not yet notified)*.
  3. **Real Outage Shocks:** Mumbai experienced a **60-min** DigiYatra outage in Oct 2026 and Kolkata suffered a **2.4–3.75 hr** outage in Feb 2026—instantly dumping biometric flyers onto manual lanes.
- **Project Goal:** Build an audited analytical + DES + optimization tool showing airports how to right-size gates and choose between on-call backup vs. hybrid gates.

---

## Slide 2: Three Core Research Questions
- **Why Spreadsheets Alone Aren't Enough:** Flight departure banks bunch arrivals together, glare-induced failed scans add long tails, and digital outages tightly couple both channels.
- **RQ1 (System Dynamics):** How do flight bursts, `30% → 80%` adoption growth, and `1%–9%` FRR glare/retry tails drive waits and bottlenecks?
- **RQ2 (Right-Sizing Dual-SLA Gate Splits):** What is the cheapest mix of DigiYatra, manual, standby, and hybrid gates meeting normal AERA SLAs *and* surviving a 60-min outage?
- **RQ3 (Backup Playbook):** Where does Standby Manual Backup beat Fixed Dedicated and Convertible Hybrid gates across adoption, outage length (`30–150m`), and staffing cost?

---

## Slide 3: Positioning in Peer-Reviewed OR Literature (40 Papers)
- **Stream 1 — Biometric E-Gates & Channel Choice:** Multi-stage security retry loops & heterogeneous passenger choice (*Huang et al. 2016; Sanchez del Rio et al. 2016; Kuo et al. 2018; Halpern & Mwesiumo 2021; Roet-Green & Yuan 2022; Kashefi et al. 2025*).
- **Stream 2 — Non-Stationary Airport Queueing & DES Audits:** Exact $M/G/c$ & SIPP/SBC bounds (*Allen 1990; Whitt 1993; Green & Kolesar 1991, 2001; Stolletz 2008; Feldman et al. 2008*) and DES accuracy audits (*Lamballais, Roy & de Koster 2017; Roy et al. 2020, 2022; Brun et al. 2025*).
- **Stream 3 — Cross-Trained Flexibility & Hysteretic Control:** Limited flexibility & switching curves under disruption risk (*Wallace & Whitt 2005; Aksin et al. 2007; Kumawat & Roy IISE Trans.; Chan et al. 2016; Isik et al. 2022*).
- **Our Contribution:** First empirically calibrated airport entry study coupling FRR retry tails, AERA differentiated SLAs, partial brownouts, and a 2D Fixed/Standby/Hybrid phase diagram.

---

## Slide 4: Empirical Calibration & Scope Boundaries
*(Reconciled Dec 2026 schedules + official MoCA/AERA/BCAS inputs; stylized assumptions flagged explicitly)*
- **AMD T1 (Medium Domestic):** `75` weekday flights (`04:00–22:00 IST`) × **95% O&D** → **9,968** peak expected horizon pax (`16.06/min` evening peak at `18:17 IST`, `24.39/min` burst). Gate bank `C ∈ [5, 14]`; switching `(15, 5)`.
- **BLR T1 (Large Metro Hub):** `209` weekday flights × **81% O&D** (19% AERA AIC 18/2025 transfer deduction) → **26,775** peak expected horizon pax (`34.12/min` morning peak at `06:11 IST`, `51.09/min` burst). Gate bank `C ∈ [10, 24]`; switching `(30, 10)`.
- **MoCA Speeds & BCAS Crew Costs:** DY `5.0s` (baseline `4%` FRR × `+20s` retry = `5.80s` eff.), Manual `15.0s` Lognormal (`CV=0.45`). Cost weights reflect BCAS 27 Oct 2026 ratios (`w_D=0.35`, `w_M=1.00`, `w_B_idle=0.30`, `w_F_D=0.55`, `w_F_M=1.15`, `1 unit ≈ ₹800/hr`).
- **Operational Lags:** `3 min` outage detection/reroute, `10 min` standby mobilization, `5 min` hybrid conversion. *(Baseline gate counts, normalized weights, burst factors, & 20m/45m outage SLA remain stylized modeling assumptions).*

---

## Slide 5: Three Policy Architectures Under Dual SLAs
1. **Policy 1 — Fixed Dedicated `(c_D, c_M)`:** Static gates all day; forces heavy permanent manual staffing just in case DY shuts down.
2. **Policy 2 — Standby Manual Backup `(c_D, c_M, c_B)`:** Lean core lanes + cross-trained reserve counters held at low idle cost (`0.30/hr`), mobilized in `10 min` when outages or manual spikes hit.
3. **Policy 3 — Flexible Hybrid `(c_D, c_M, c_F)`:** Convertible lanes run DigiYatra (`0.55/hr`) and switch to Manual (`1.15/hr`) in `5 min` via hysteretic thresholds `(Q_on, Q_off)` with a 10-min minimum hold.
- **Objective:** Minimize expected daily cost (`5%` outage probability) while passing Normal SLAs (`DY P95 ≤ 5m`, `Manual P95 ≤ 10m`) **and** Outage SLAs (`Manual P95 ≤ 20m`, `Recovery ≤ 45m`).

---

## Slide 6: Plain Takeaway — Fast Formulas Fail on Flight Bursts
- **Simulator Verification (`10/10` pytest checks passed):** Exact Erlang-C, Little's Law conservation, bit-deterministic CRN, zero dropped flyers, exact lag timing.
- **Where Formulas Work (`table1`):** Stationary $M/M/c$ matches DES within **0.36%–1.03%**, $M/G/c$ within **1.42%–4.96%** ($\rho \ge 0.70$), and 15-min SIPP matches smooth Peak schedules within **1.52%** (AMD T1) and **1.68%** (BLR T1).
- **Where SIPP Breaks:** Under BLR T1 `burst` surges, **7 intervals exceed saturation ($\rho_t \ge 1$)** and stable-bin SIPP predicts `0.086 min` vs. **`1.449 min`** true DES wait (`8.989 min` P95)—missing **94.05%** of actual delay!
- **Rule of Thumb:** Screen gate bounds analytically, then finalize surge/outage plans using DES.

---

## Slide 7: RQ1 — Adoption Mismatch & Glare-Retry Stress (`table2`)
- **Early-Adoption Bottleneck (`30%`):** On BLR T1 baseline `(3,5)`, normal peak pushes Manual lanes to `86.4%` utilization and **`13.67 min`** P95 wait (311 pax queue—fails AERA 10-min SLA). Moving to `50%` drops Manual P95 cleanly to `0.20 min`.
- **Winter Burst Risk:** At `30%` burst on AMD T1 `(2,3)`, Manual P95 jumps from `0.36 → 11.74 min` (`171` pax queue, SLA breach).
- **Glare & Congestion Tail Collapse (`stress_glare_9pct`):** Raising DY retry stress to `9%` (`+30s`, `6s` base = `8.70s` effective DY mean; `18s` manual) sends BLR T1 `80%` DigiYatra P95 waits **148× higher** (`0.25 → 37.71 min`, `95.8%` util, 828-pax backlog).
- **Takeaway:** Size e-gates around tail/retry stress (`9%`), never optimistic 5-second nominal speed.

---

## Slide 8: RQ2 — Fixed-Budget Splits & Normal-Day Scaling (`table3b`)
- **Minimum Normal-Only Budgets (`C`):** Across `(30%, 50%, 80%)` adoption, normal-day AERA SLAs are met at the lower search limits `C=4` (AMD T1) and `C=8` (BLR T1).
- **Monotonic Rebalancing:** As adoption rises `30% → 50% → 80%`, optimal DigiYatra lane share expands from:
  - **AMD T1 (`C=4`):** `25% (1/4) → 25% (1/4) → 50% (2/4)` (at `C=6`: `33% → 33% → 67%`).
  - **BLR T1 (`C=8`):** `25% (2/8) → 37.5% (3/8) → 62.5% (5/8)`.
- **Wait Compression:** Adding just 2 extra gates above minimum drops system P95 delays below **0.07 min** across both hubs on normal days.

---

## Slide 9: RQ2 — Cutting Outage-Insurance Costs by Up to 43% (`table3`)
- **The High Price of Fixed Resilience (80% Adoption):** Fixed Dedicated needs permanent manual insurance lanes—`(2,3)` on AMD T1 (`66.60` units = ₹53,280/d) and `(3,7)` on BLR T1 (`144.90` units = ₹115,920/d).
- **AMD T1 Dual-SLA Winners:**
  - `30%`: **Flexible Hybrid `(1,2,0,1)`** wins (`54.01` units, **-10.4%** vs. Fixed `60.30`).
  - `50%`: **Standby Backup `(1,2,1,0)`** wins (`47.84` units, **-20.7%** vs. Fixed `60.30`).
  - `80%`: **Flexible Hybrid `(0,1,0,2)`** dominates (**`37.88` units = ₹30,303/d, -43.1%** vs. Fixed) using **only 3 physical gates instead of 5**.
- **BLR T1 Dual-SLA Winners:**
  - `30% / 50% / 80%`: **Standby Backup** wins cost (`-9.4%` at 30%, `-26.6%` at 50%, **`-43.3%`** at 80% → `82.10` units = ₹65,679/d with `(3,2,5,0)`).
  - `80% Space-Saver`: **Hybrid `(0,2,0,5)`** (`85.68` units, **-40.9%**) runs on **7 gates instead of 10**!

---

## Slide 10: RQ3 — The 50% Partial-Brownout Vulnerability (`table4`)
- **Surprising Stress-Test Finding (BLR T1, 80% Adoption):**
  - Fixed `(3,7)` and Standby `(3,2,5)` both pass normal days **and** `60-min` / `150-min` *complete* blackouts (outage P95 `10.3–17.6 min`).
  - Yet **both FAIL a 60-min 50% partial degradation**: cutting 3 dedicated e-gates in half causes severe DigiYatra queueing (**`dy_wq_p95 = 28.48 min`**, `sys P95 = 25.55 min`)!
- **Why Hybrid `(0,2,0,5)` Passes Every Stress Test:** By staffing 5 dual-capable e-gates in normal hours, a 50% brownout retains higher total lane headroom (**`sys P95 = 3.06 min`**, `dy_wq_p95 = 5.26 min` — PASSES), while converting seamlessly for `30–150 min` complete outages (`manual P95 ≤ 13.98 min`).

---

## Slide 11: RQ3 — Simple Three-Rule Manager Playbook (`table5`)
*(Mapped over 36 scenarios: adoption `25%–80%`, complete outage `30–150m`, standby idle cost `0.25–0.65/hr` on AMD T1)*
1. **Low Adoption (`25%`) + Longer Outages (`60–150m`) → Fixed Dedicated (`6/36` wins):** Existing manual lanes already cover failover without reserve overhead.
2. **Moderate Adoption (`45%–65%`) + Low/Moderate Idle Cost (`0.25–0.45/hr`) → Standby Backup (`11/36` wins):** Saves **15.99%–41.80%** over Fixed *(except `65%` at `150m` + `0.45/hr`, where Hybrid overtakes)*.
3. **High Adoption (`80%`), High Idle Cost (`0.65/hr`), or Short Outages → Flexible Hybrid (`19/36` wins):** Saves **12.79%–43.18%** cleanly—and dominates **all 80% adoption futures (-43.0% to -43.2%)** regardless of outage duration or reserve wages.

---

## Slide 12: Sensitivity Analysis — What Matters Most? (`table6`)
- **#1 Cost Driver — Manual CISF Speed (`12s–22s`):** Swings AMD T1 optimal cost from `38.71 → 71.40` (Standby) and `45.94 → 74.16` (Hybrid). Training and pre-screening manual flyers pays off regardless of architecture.
- **#2 DigiYatra Scan Time (`3s–9s`):** Moves optimal Standby cost `47.86 → 54.16` units (`+6.30`).
- **#3 Hybrid Switch Lag (`2–10m`) & Standby Idle Cost (`0.15–0.45/hr`):** Faster changeover cuts Hybrid outage P95 from `16.14 → 13.52 min` (`46.06–52.44` cost); Standby idle wage shifts Standby cost linearly (`45.19–50.52`).

---

## Slide 13: Interactive Decision-Support App (`app/dashboard.py`)
- **Verified Zero-Error 4-Tab Streamlit App (`AppTest` + HTTP 200 verified):**
  - **Tab 1 — Live Scenario Simulator:** Pre-loaded with `5s / 15s` MoCA speeds & AMD T1 / BLR T1 timetables; live sliders for adoption, FRR retries, thresholds, and outages.
  - **Tab 2 — Optimal Capacity Planner:** Explore dual-SLA optimal tables, fixed-budget curves, Cost-vs-Wait Pareto curves, and custom optimizer runs.
  - **Tab 3 — Outage Stress Tester:** Side-by-side policy comparison across `30 / 60 / 150 min` outages and downloadable scenario CSVs.
  - **Tab 4 — TAT Gate Control Agent (`TAT ≤ 15 min`):** Upload custom departure/arrival CSVs, inject delays/lane outages, view dynamic 3-panel Plotly charts & 15-min decision logs, and query the offline (or optional Gemini API) **Duty Agent**.

---

## Slide 14: Part 2 — Simaiakis & Balakrishnan (2014/2016) Transient Queueing
- **Paper Bridge (*Transportation Science*, 2014/2016):** Two-module tandem structure ($\tau_{\text{travel}} = \tau_{\text{unimped}} + \alpha R(t)$ + transient Erlang-$k$ Markov chain $D(t)/E_k(t)/1$) tracking **queue carryover** across 15-min windows using scheduled departures + arrival throughput $A(t)$.
- **Accuracy Breakthrough (`table7`, `fig8`):**
  - On **BLR T1 Burst**, unweighted 15-min SIPP misses **95.5%** of delay (`0.066` vs `1.449 min`, `7` saturated bins).
  - Our transient Markov propagator hits **`1.36%` error (`1.429 min`) in `206 ms`**—and **`0.74%–0.75%`** error on Peak schedules!

---

## Slide 15: Part 2 — Aircraft-Driven Gate Control Agent (`TAT ≤ 15 min`)
- **How It Works (`table8`, `fig9`):** Every 15 min, observes live queues + looks 45 min ahead across **departing + arriving flights** (`5%` AMD / `19%` BLR transfers + `45m` turnaround links) to open minimum-cost Check-In & Security lanes (honoring `5m`/`10m` open lags & `30m` holds).
- **Verified Benchmarks:**
  - **AMD T1:** Normal P95 TAT **`9.21 min`** (`100%` ≤ 15m, **`-39.2%` cost vs Static**); survives burst (`13.05m`, `-32.3%`), inbound delays (`9.07m`, `-38.8%`), and 60m DY outage (`14.53m`, `-37.2%`).
  - **BLR T1:** Normal **`8.54 min`** (`97.2%` ≤ 15m, **`-20.4%` cost**) & inbound delays **`8.37 min`** (`-20.1%`). Complete 60m DY outage pushes even Static Peak to `22.29m`—confirming Part 1 (Standby/Hybrid Entry) + Part 2 (TAT Agent) work together!

---

## Slide 16: Part 3 — Terminal Layout Choices & Entry-to-Gate Times (`table9`, `fig10`)
- **4 ACRP Report 25 / IATA ADRM Topologies:** `L1` Centralized Linear, `L2` Centralized + DY Express & Travelators, `L3` Dual-Pier Modular (`K=2`, `60/40`), `L4` Gate-Hold Micro-Pods (`K=4`).
- **Scale-Dependent Design Verdict:**
  - **AMD T1 (`1.0×`):** **`L2`** wins (`11.33m` E2G P95, `-1.29m` vs L1 at `-0.2%` cost); splitting to `L3`/`L4` costs **`+15.1%` / `+48.7%`**.
  - **BLR T1 (`1.0×`):** **`L3`** cuts E2G P95 to **`13.46m`** (`97.9% ≤ 20m`, only `+1.8%` cost); **`L2`** hits `13.77m` (`-0.1%` cost). Over-fragmenting to `L4` worsens Processing TAT (`8.53m → 12.27m`, `+7.9%` cost).
  - **BLR T1 Surge (`1.4×`):** Centralized hall hits corridor congestion (`52.89m` P95), whereas modular wings with wall-space headroom contain surges (`L4`: `13.02m`).
- **Visual Deliverable:** Hosted Streamlit **Tab 3** provides a **60-FPS passenger-dot timelapse** (Single or Side-by-Side Synced) with dynamic open lanes, travelator chevrons, red SLA halos, and a `0.6×–1.8×` passenger volume slider.

---

## Slide 17: Limitations & Next Steps for Live Airport Deployment
- **Transparent Scope Boundary:** Public flight schedules, AERA consultation thresholds, and MoCA scan means are official/reconciled; baseline manual gate banks, BCAS-grounded relative cost weights, burst waves, and parametric outage SLAs remain modeling assumptions.
- **Three Field-Validation Steps with Airport Operators (BIAL / Adani AMD):**
  1. Ingest anonymized 15-minute entry lane counts, CISF shift rosters, and historical DigiYatra outage logs.
  2. Time-motion sample biometric glare/retry clusters and manual inspection variance during winter morning/evening waves.
  3. Quantify passenger balking/rerouting behavior during partial slowdowns.

---

## Slide 15: Executive Summary in Three Sentences
1. **Don't size flight peaks from 15-minute spreadsheets:** BLR T1 arrival bursts overload 7 intervals and make static formulas understate true waiting times by **94.05%**.
2. **Replace permanent manual insurance staffing with dynamic reserves:** Standby Backup cuts outage-resilient daily operating costs by **20.7%–43.3%** across `50%–80%` adoption while clearing 60-minute blackouts.
3. **Transition to Convertible Hybrid gates as DigiYatra heads toward 80%:** Hybrid switching-curve gates cut costs **40.9%–43.1%**, reduce physical gate bays by **30%–40%**, and eliminate the **50% partial-outage failure trap**.
