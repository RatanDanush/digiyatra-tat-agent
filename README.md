# DigiYatra Queueing Study & Airport TAT Gate Control Agent

**Author:** A M Ratan Danush (PGPGC202500001)  
**Faculty Guide:** Prof. Debjit Roy, Operations and Decision Sciences, IIM Ahmedabad

Two-part Operations Research & discrete-event simulation (`SimPy`) toolkit for Indian domestic airport terminal planning (calibrated to **AMD T1** and **BLR T1** Dec 2026 weekday schedules, MoCA 5s/15s entry speeds, AERA proposed SLAs, and BCAS staffing ratios):

1. **Part 1 — DigiYatra vs. Manual Entry Capacity & Outage Resilience (`app/dashboard.py`):** Compares Fixed Dedicated, Standby Manual Backup, and Flexible Hybrid (hysteretic switching-curve) policies under normal peaks, FRR retry tails, 50% partial brownouts, and complete 60–150 min outages.
2. **Part 2 — Simaiakis–Balakrishnan Transient Queueing & Rolling-Horizon TAT Gate Control Agent (`app/professor_app.py`):** Adapts Simaiakis & Balakrishnan (2014/2016, *Transportation Science*) into a fast transient Markov predictor (cutting BLR T1 burst error from **95.5%** under static SIPP down to **1.4%** in `< 210 ms`) powering a 15-minute rolling-horizon agent that uses **both departing and arriving aircraft schedules** to open Check-In and Security lanes while keeping end-to-end **P95 TAT ≤ 15 minutes**.

## Interactive Apps

- **Professor-Facing App (Recommended for Hosting):** `app/professor_app.py`  
  Clean 2-tab view featuring the **Baseline → Method → Superimposed Savings** storytelling flow, live 15-minute staffing schedule, CSV upload, and offline/optional-Gemini Duty Advisor.
- **Full Research Sandbox:** `app/dashboard.py`  
  4-tab interactive explorer covering live entry simulation, dual-SLA optimization, outage stress tests, and the Gate Control Agent.

## Run Locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app/professor_app.py
```

## Run Tests

```bash
pytest -v tests/
```

## Deploy on Streamlit Community Cloud

- **Entry point:** `app/professor_app.py`
- **Dependencies:** `requirements.txt`
- **Theme:** `.streamlit/config.toml`

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=RatanDanush/digiyatra-tat-agent&branch=main&mainModule=app/professor_app.py)
