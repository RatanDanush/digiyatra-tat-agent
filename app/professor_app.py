"""Simplified Professor-Facing Interactive Deliverable: Airport TAT Gate Control Agent.

Streamlined 2-view UI designed for hosting on Streamlit Community Cloud:
- View 1: Live Gate Control Agent (plain-English briefing, 4 KPIs, 2 crisp charts, collapsible log/advisor)
- View 2: Model Validation & DigiYatra Insights (Simaiakis-Balakrishnan audit + Part 1 summary)
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import streamlit.components.v1 as components

# Ensure `digiyatra` package resolves on Streamlit Community Cloud without editable install
_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from digiyatra.gate_agent import (
    DutyAgentAdvisor,
    ReactiveThresholdController,
    StaticPeakController,
    TerminalGateControlAgent,
)
from digiyatra.layout_viz import build_timelapse_payload, render_layout_timelapse_html
from digiyatra.layouts import LayoutTerminalSimulator, list_layout_ids, load_layout_config
from digiyatra.params import OutageConfig, load_archetype, load_sla_costs
from digiyatra.schedules import (
    apply_schedule_disruption,
    build_empirical_schedule,
    load_schedule_from_df,
    load_tandem_config,
    schedule_to_df,
)
from digiyatra.tandem_sim import SecurityOutageConfig, TandemTerminalSimulator

TABLES_DIR = _ROOT / "results" / "tables"

st.set_page_config(
    page_title="Airport TAT Gate Control Agent — IIMA ODS",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle academic polish
st.markdown(
    """
    <style>
    .summary-card {
        background-color: #F4F6F9;
        border-left: 4px solid #1B365D;
        padding: 1rem 1.25rem;
        border-radius: 0.4rem;
        margin-bottom: 1rem;
        color: #1F2937;
        font-size: 0.98rem;
        line-height: 1.55;
    }
    .chart-note {
        color: #4B5563;
        font-size: 0.88rem;
        margin-top: -0.5rem;
        margin-bottom: 1.1rem;
        line-height: 1.45;
    }
    .method-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-top: 3px solid #1B365D;
        border-radius: 0.35rem;
        padding: 0.85rem 0.95rem;
        min-height: 145px;
        color: #1F2937;
        font-size: 0.88rem;
        line-height: 1.45;
    }
    .method-step-num {
        color: #1B365D;
        font-weight: 700;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.25rem;
    }
    .method-title {
        font-weight: 700;
        font-size: 0.96rem;
        margin-bottom: 0.35rem;
        color: #111827;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

AIRPORT_LABELS = {
    "medium_amd_ccu": "Ahmedabad T1 (75 flights/day)",
    "large_blr_del": "Bengaluru T1 (209 flights/day)",
}

PRESET_OPTIONS = [
    "Normal Weekday",
    "Inbound Arrival Delays (+30m)",
    "Morning Peak Surge (+2 Flights)",
    "Security X-Ray Closure (2 Lanes)",
    "Custom / Upload CSV",
]


@st.cache_data(show_spinner=False)
def _load_static_table(filename: str) -> Optional[pd.DataFrame]:
    path = TABLES_DIR / filename
    return pd.read_csv(path) if path.exists() else None


@st.cache_data(show_spinner=False)
def _run_scenario_cached(
    arch_name: str,
    preset: str,
    adoption_pct: int,
    tat_target: float,
    arr_delay_min: int,
    extra_flights: int,
    sec_lanes_down: int,
    dy_outage_sev: float,
    csv_bytes: Optional[bytes],
    csv_hash: str,
) -> Dict[str, Any]:
    """Run Agent, Reactive, and Static Peak inside SimPy tandem DES and return compact arrays."""
    arch = load_archetype(arch_name)
    tcfg = load_tandem_config(arch_name)
    svc_d, svc_m, _, _, _, _, _ = load_sla_costs()

    base_sched = build_empirical_schedule(arch_name, demand_regime="peak")
    csv_error: Optional[str] = None
    if csv_bytes is not None:
        try:
            up_df = pd.read_csv(io.BytesIO(csv_bytes))
            active_sched = load_schedule_from_df(
                up_df,
                archetype_name=arch_name,
                start_hour=arch.start_hour,
                horizon_minutes=arch.horizon_minutes,
            )
        except Exception as exc:
            csv_error = str(exc)
            active_sched = base_sched
    else:
        active_sched = base_sched

    # Apply preset or custom disruptions
    delay_win = (60.0, 240.0) if arr_delay_min > 0 else None
    extras = [(180.0 + i * 5.0, 175) for i in range(extra_flights)] if extra_flights > 0 else None
    disr_sched = apply_schedule_disruption(
        active_sched,
        delay_window=delay_win,
        delay_min=float(arr_delay_min),
        movement_filter="arrival",
        extra_departures=extras,
        propagate=True,
    )
    dy_out = OutageConfig(
        severity=float(dy_outage_sev),
        start_min=arch.default_outage_start_min,
        duration_min=60.0 if dy_outage_sev > 0 else 0.0,
    )
    sec_out = SecurityOutageConfig(
        lanes_down=int(sec_lanes_down),
        start_min=120.0,
        duration_min=60.0 if sec_lanes_down > 0 else 0.0,
    )

    sim = TandemTerminalSimulator(
        disr_sched,
        arch,
        tcfg,
        svc_d,
        svc_m,
        adoption_share=adoption_pct / 100.0,
        demand_regime="peak",
        dy_outage=dy_out,
        sec_outage=sec_out,
        base_seed=20261220,
    )
    agent_ctrl = TerminalGateControlAgent(
        disr_sched, arch, tcfg, demand_regime="peak", target_tat_p95_min=tat_target
    )
    res_ag = sim.run(agent_ctrl, n_reps=1, target_tat_p95=tat_target)[0]
    res_st = sim.run(
        StaticPeakController(tcfg.static_peak_checkin, tcfg.static_peak_security),
        n_reps=1,
        target_tat_p95=tat_target,
    )[0]
    res_rx = sim.run(
        ReactiveThresholdController(tcfg),
        n_reps=1,
        target_tat_p95=tat_target,
    )[0]

    dec_rows = [
        {
            "Time (IST)": r.time_str,
            "Next 45m Dep": r.upcoming_dep_flights,
            "Next 45m Arr": r.upcoming_arr_flights,
            "Inbound Transfers": r.upcoming_transfer_pax,
            "Check-In Open": r.target_c_ck,
            "Security Open": r.target_c_sec,
            "TAT Without Action (m)": round(r.pred_tat_p95_no_action, 1),
            "TAT With Agent (m)": round(r.pred_tat_p95_after_action, 1),
            "Decision Reason": r.reason,
        }
        for r in res_ag.decision_log
    ]

    return {
        "arch_name": arch_name,
        "arch_label": AIRPORT_LABELS[arch_name],
        "preset": preset,
        "adoption_pct": adoption_pct,
        "tat_target": tat_target,
        "arr_delay_min": arr_delay_min,
        "extra_flights": extra_flights,
        "sec_lanes_down": sec_lanes_down,
        "dy_outage_sev": dy_outage_sev,
        "csv_error": csv_error,
        "n_dep": len(disr_sched.departures),
        "n_arr": len(disr_sched.arrivals),
        "propagated_deps": disr_sched.propagated_departures_count,
        "static_ck": tcfg.static_peak_checkin,
        "static_sec": tcfg.static_peak_security,
        "inr_per_unit": tcfg.inr_per_cost_unit,
        "ag_p95": res_ag.tat_p95_min,
        "ag_mean": res_ag.tat_mean_min,
        "ag_cost": res_ag.total_staffing_cost,
        "ag_ck_hrs": res_ag.checkin_lane_hours,
        "ag_sec_hrs": res_ag.security_lane_hours,
        "ag_pct_ok": res_ag.pct_windows_under_15m,
        "ag_switches": res_ag.total_switch_events,
        "st_p95": res_st.tat_p95_min,
        "st_mean": res_st.tat_mean_min,
        "st_cost": res_st.total_staffing_cost,
        "st_ck_hrs": res_st.checkin_lane_hours,
        "st_sec_hrs": res_st.security_lane_hours,
        "st_pct_ok": res_st.pct_windows_under_15m,
        "rx_p95": res_rx.tat_p95_min,
        "rx_cost": res_rx.total_staffing_cost,
        "rx_pct_ok": res_rx.pct_windows_under_15m,
        "rx_switches": res_rx.total_switch_events,
        "lam_origin": sim.curves["lam_entry"].tolist(),
        "lam_transfer": (sim.curves["lam_arr_transfer_sec"] + sim.curves["lam_arr_transfer_checkin"]).tolist(),
        "open_ck": res_ag.open_ck_series.tolist(),
        "open_sec": res_ag.open_sec_series.tolist(),
        "ag_roll_tat": res_ag.rolling_tat_p95_15m.tolist(),
        "rx_roll_tat": res_rx.rolling_tat_p95_15m.tolist(),
        "st_roll_tat": res_st.rolling_tat_p95_15m.tolist(),
        "decision_df": pd.DataFrame(dec_rows),
        "schedule_df": schedule_to_df(disr_sched),
    }


def _preset_to_disruptions(preset: str) -> Tuple[int, int, int, float]:
    if preset == "Inbound Arrival Delays (+30m)":
        return 30, 0, 0, 0.0
    if preset == "Morning Peak Surge (+2 Flights)":
        return 0, 2, 0, 0.0
    if preset == "Security X-Ray Closure (2 Lanes)":
        return 0, 0, 2, 0.0
    return 0, 0, 0, 0.0


def _build_narrative(data: Dict[str, Any]) -> str:
    """Build a crisp 3-sentence plain-English executive summary of the active run."""
    disr_parts: List[str] = []
    if data["arr_delay_min"] > 0:
        msg = f"+{data['arr_delay_min']} min morning inbound arrival delays"
        if data["propagated_deps"] > 0:
            msg += f" (shifting {data['propagated_deps']} linked outbound departures)"
        disr_parts.append(msg)
    if data["extra_flights"] > 0:
        disr_parts.append(f"+{data['extra_flights']} extra peak departure flights at 07:00 IST")
    if data["sec_lanes_down"] > 0:
        disr_parts.append(f"{data['sec_lanes_down']} security X-ray lane(s) closed (06:00–07:00 IST)")
    if data["dy_outage_sev"] > 0:
        disr_parts.append(f"a {int(data['dy_outage_sev']*100)}% DigiYatra entry outage (60 min)")

    scenario_desc = (
        f"<strong>{data['arch_label']}</strong> ({data['n_dep']} departures + {data['n_arr']} arrivals, "
        f"{data['adoption_pct']}% DigiYatra share)"
    )
    if disr_parts:
        scenario_desc += " with " + " and ".join(disr_parts)
    else:
        scenario_desc += " on a normal peak weekday"

    ck_min, ck_max = int(min(data["open_ck"])), int(max(data["open_ck"]))
    sec_min, sec_max = int(min(data["open_sec"])), int(max(data["open_sec"]))

    sav_pct = (data["st_cost"] - data["ag_cost"]) / max(1e-9, data["st_cost"]) * 100.0
    sav_inr = (data["st_cost"] - data["ag_cost"]) * data["inr_per_unit"]
    tat_verdict = (
        f"kept <strong>95th-percentile TAT at {data['ag_p95']:.2f} min</strong> "
        f"({data['ag_pct_ok']:.1f}% of 15-min windows ≤ {data['tat_target']:.1f} min)"
        if data["ag_p95"] <= data["tat_target"]
        else f"held <strong>95th-percentile TAT to {data['ag_p95']:.2f} min</strong> "
             f"({data['ag_pct_ok']:.1f}% of windows ≤ {data['tat_target']:.1f} min; capacity-constrained during shock)"
    )

    return (
        f"<strong>Current Scenario:</strong> {scenario_desc}.<br>"
        f"<strong>What the Agent Did:</strong> Using a 45-minute lookahead transient Markov model "
        f"(inspired by Simaiakis &amp; Balakrishnan, 2014/2016), the agent dynamically adjusted "
        f"Check-In (<strong>{ck_min}–{ck_max}</strong> counters) and Security (<strong>{sec_min}–{sec_max}</strong> lanes) "
        f"every 15 minutes—and {tat_verdict}.<br>"
        f"<strong>What Our Model Saved:</strong> Daily staffing cost fell by "
        f"<strong>{sav_pct:.1f}%</strong> (≈ ₹{sav_inr:,.0f}/day saved vs. keeping "
        f"{data['static_ck']} Check-In and {data['static_sec']} Security lanes open all day), "
        f"while outperforming a queue-reactive manager ({data['rx_pct_ok']:.1f}% SLA compliance, "
        f"{data['rx_switches']} lane switches vs. {data['ag_switches']} switches)."
    )


def _build_adjustment_highlights(data: Dict[str, Any]) -> str:
    """Extract concrete timestamped dynamic-adjustment examples from the active run."""
    open_ck = np.asarray(data["open_ck"], dtype=float)
    open_sec = np.asarray(data["open_sec"], dtype=float)

    def _clk(idx: int) -> str:
        tot = 4 * 60 + idx
        return f"{(tot // 60) % 24:02d}:{tot % 60:02d}"

    # Morning peak (04:00-10:00), midday lull (10:00-15:00), evening peak (15:00-21:00)
    m_ck_i = int(np.argmax(open_ck[:360]))
    l_ck_i = 360 + int(np.argmin(open_ck[360:660]))
    e_ck_i = 660 + int(np.argmax(open_ck[660:1020]))

    bullets = [
        f"- **Morning Peak Ramp-Up (`{_clk(m_ck_i)} IST`):** Opened up to **{int(open_ck[m_ck_i])} Check-In** and **{int(open_sec[m_ck_i])} Security** lanes *ahead* of departing + transfer waves.",
        f"- **Midday Lull Step-Down (`{_clk(l_ck_i)} IST`):** Scaled down to **{int(open_ck[l_ck_i])} Check-In** and **{int(open_sec[l_ck_i])} Security** lanes after the 30-min shift hold cleared—saving idle labor.",
        f"- **Evening Wave Recovery (`{_clk(e_ck_i)} IST`):** Proactively ramped back up to **{int(open_ck[e_ck_i])} Check-In** and **{int(open_sec[e_ck_i])} Security** lanes before queues spiked.",
        f"- **Fewer Disruptive Switches:** Only **{data['ag_switches']}** lane adjustments all day vs. **{data['rx_switches']}** frantic switches under manual reactive control.",
    ]
    return "\n".join(bullets)


def _make_baseline_tat_chart(data: Dict[str, Any]) -> go.Figure:
    """Step 1: Current Operations Baseline TAT (Manual Reactive Standby vs. Static Peak)."""
    hrs_15m = 4.0 + (np.arange(len(data["rx_roll_tat"])) + 0.5) * 15.0 / 60.0
    rx_y = np.asarray(data["rx_roll_tat"], dtype=float)
    st_y = np.asarray(data["st_roll_tat"], dtype=float)
    tgt = float(data["tat_target"])

    y_max = max(tgt + 4.5, float(max(rx_y.max(), st_y.max())) + 2.5)
    fig = go.Figure()

    # Soft breach band above the SLA target line
    fig.add_hrect(
        y0=tgt, y1=y_max, fillcolor="rgba(198, 40, 40, 0.08)", line_width=0,
        annotation_text="SLA Breach Zone", annotation_position="top left",
        annotation_font=dict(size=10, color="#991B1B"),
    )
    fig.add_trace(
        go.Scatter(
            x=hrs_15m,
            y=rx_y,
            name="Current Manual Standby (Reactive)",
            mode="lines+markers",
            marker=dict(size=4.5, color="#E65100"),
            line=dict(color="#E65100", width=2.2),
        )
    )
    breach_mask = rx_y > tgt
    if np.any(breach_mask):
        fig.add_trace(
            go.Scatter(
                x=hrs_15m[breach_mask],
                y=rx_y[breach_mask],
                name="Breached Target (> SLA)",
                mode="markers",
                marker=dict(size=8, color="#C62828", symbol="diamond"),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=hrs_15m,
            y=st_y,
            name=f"Static Peak All-Day ({data['static_ck']} CK / {data['static_sec']} SEC)",
            mode="lines",
            line=dict(color="#6B7280", width=1.8, dash="dash"),
        )
    )
    fig.add_hline(
        y=tgt,
        line_dash="dash",
        line_color="#C62828",
        line_width=1.8,
        annotation_text=f"Target: {tgt:.1f} min",
        annotation_position="bottom right",
    )
    fig.update_layout(
        template="plotly_white",
        title=dict(text="Baseline End-to-End 95th-Percentile TAT (Without Our Predictive Agent)", x=0.0, font=dict(size=15)),
        xaxis=dict(title="Time of Day (Hours IST)", dtick=2, range=[4, 22]),
        yaxis=dict(title="P95 Transit Time (min)", range=[0, y_max]),
        height=355,
        margin=dict(l=55, r=25, t=52, b=78),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5, font=dict(size=11)),
        hovermode="x unified",
    )
    return fig


def _make_superimposed_tat_chart(data: Dict[str, Any]) -> go.Figure:
    """Step 3A: Our Predictive Agent TAT superimposed directly onto Step 1 baseline curves."""
    hrs_15m = 4.0 + (np.arange(len(data["ag_roll_tat"])) + 0.5) * 15.0 / 60.0
    tgt = float(data["tat_target"])
    y_max = max(
        tgt + 4.5,
        float(max(max(data["ag_roll_tat"]), max(data["rx_roll_tat"]), max(data["st_roll_tat"]))) + 2.5,
    )
    fig = go.Figure()
    fig.add_hrect(y0=tgt, y1=y_max, fillcolor="rgba(198, 40, 40, 0.06)", line_width=0)
    fig.add_trace(
        go.Scatter(
            x=hrs_15m,
            y=data["rx_roll_tat"],
            name="Earlier: Manual Standby (Reactive)",
            mode="lines",
            line=dict(color="rgba(230, 81, 0, 0.55)", width=1.8, dash="dot"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hrs_15m,
            y=data["st_roll_tat"],
            name="Earlier: Static Peak All-Day",
            mode="lines",
            line=dict(color="rgba(107, 114, 128, 0.65)", width=1.6, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=hrs_15m,
            y=data["ag_roll_tat"],
            name="Ours: Predictive Gate Agent",
            mode="lines+markers",
            marker=dict(size=5, color="#1B365D"),
            line=dict(color="#1B365D", width=2.8),
        )
    )
    fig.add_hline(
        y=tgt,
        line_dash="dash",
        line_color="#C62828",
        line_width=1.8,
        annotation_text=f"Target: {tgt:.1f} min",
        annotation_position="bottom right",
    )
    fig.update_layout(
        template="plotly_white",
        title=dict(text="Superimposed TAT: Predictive Gate Agent vs. Earlier Baseline Curves", x=0.0, font=dict(size=15)),
        xaxis=dict(title="Time of Day (Hours IST)", dtick=2, range=[4, 22]),
        yaxis=dict(title="P95 Transit Time (min)", range=[0, y_max]),
        height=370,
        margin=dict(l=55, r=25, t=52, b=78),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5, font=dict(size=11)),
        hovermode="x unified",
    )
    return fig


def _make_savings_superimposed_chart(data: Dict[str, Any]) -> go.Figure:
    """Step 3B: Flight demand waves + Agent lanes superimposed under Static Peak with shaded savings."""
    hrs = 4.0 + np.arange(len(data["open_ck"])) / 60.0
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        row_heights=[0.36, 0.64],
        subplot_titles=(
            "Incoming Demand (Origin Departures + Inbound Transfers)",
            "Superimposed Staffing Plan — Shaded Area Shows Lane-Hours Saved vs. Static Peak",
        ),
    )

    fig.add_trace(
        go.Scatter(
            x=hrs,
            y=data["lam_origin"],
            name="Origin Departing Pax/min",
            mode="lines",
            line=dict(color="#1B365D", width=1.6),
            fill="tozeroy",
            fillcolor="rgba(27, 54, 93, 0.20)",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=hrs,
            y=data["lam_transfer"],
            name="Inbound Transfer Pax/min",
            mode="lines",
            line=dict(color="#E65100", width=1.4),
            fill="tozeroy",
            fillcolor="rgba(230, 81, 0, 0.28)",
        ),
        row=1,
        col=1,
    )

    # Check-In shaded savings between Agent (solid) and Static Peak (dashed)
    fig.add_trace(
        go.Scatter(
            x=hrs,
            y=data["open_ck"],
            name="Agent Check-In (Dynamic)",
            mode="lines",
            line=dict(color="#2E7D32", width=2.4, shape="hv"),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=hrs,
            y=[data["static_ck"]] * len(hrs),
            name=f"Static Peak Check-In ({data['static_ck']})",
            mode="lines",
            line=dict(color="#2E7D32", width=1.5, dash="dash"),
            fill="tonexty",
            fillcolor="rgba(46, 125, 50, 0.14)",
        ),
        row=2,
        col=1,
    )

    # Security shaded savings between Agent (solid) and Static Peak (dashed)
    fig.add_trace(
        go.Scatter(
            x=hrs,
            y=data["open_sec"],
            name="Agent Security (Dynamic)",
            mode="lines",
            line=dict(color="#6A1B9A", width=2.4, shape="hv"),
        ),
        row=2,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=hrs,
            y=[data["static_sec"]] * len(hrs),
            name=f"Static Peak Security ({data['static_sec']})",
            mode="lines",
            line=dict(color="#6A1B9A", width=1.5, dash="dash"),
            fill="tonexty",
            fillcolor="rgba(106, 27, 154, 0.14)",
        ),
        row=2,
        col=1,
    )

    fig.update_yaxes(title_text="Pax / min", row=1, col=1)
    fig.update_yaxes(title_text="Open Lanes", row=2, col=1)
    fig.update_xaxes(title_text="Time of Day (Hours IST)", dtick=2, range=[4, 22], row=2, col=1)
    fig.update_layout(
        template="plotly_white",
        height=490,
        margin=dict(l=55, r=25, t=55, b=88),
        legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5, font=dict(size=11)),
        hovermode="x unified",
    )
    return fig


def _make_transient_audit_chart(t7: pd.DataFrame) -> go.Figure:
    sub = t7[t7["regime"].isin(["peak", "burst"])].copy()
    labels = [
        f"{'AMD T1' if r['archetype'] == 'medium_amd_ccu' else 'BLR T1'} — {str(r['regime']).capitalize()}"
        for _, r in sub.iterrows()
    ]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=sub["sipp_rel_err_pct"],
            name="15-Min Static SIPP Error (%)",
            marker_color="#C62828",
            text=[f"{v:.1f}%" for v in sub["sipp_rel_err_pct"]],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=sub["transient_rel_err_pct"],
            name="Transient Markov Error (%)",
            marker_color="#2E7D32",
            text=[f"{v:.1f}%" for v in sub["transient_rel_err_pct"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        template="plotly_white",
        title=dict(text="Queue Prediction Error vs. SimPy DES: Static SIPP vs. Transient Markov", x=0.0, font=dict(size=15)),
        barmode="group",
        yaxis=dict(title="Absolute Relative Error (%)", range=[0, 112]),
        height=370,
        margin=dict(l=55, r=25, t=50, b=75),
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
    )
    return fig


@st.cache_resource(show_spinner=False)
def _load_layout_timelapse_cache() -> Dict[str, Any]:
    path = TABLES_DIR / "layout_timelapse_cache.json.gz"
    if not path.exists():
        return {}
    with gzip.open(path, "rt", encoding="utf-8") as gz:
        return json.load(gz)


@st.cache_data(show_spinner=False)
def _run_layout_suite_cached(
    arch_name: str,
    adoption_pct: int,
    demand_scale: float,
    tat_target: float,
) -> Dict[str, Any]:
    """Return all 4 terminal layouts (L1-L4) instantaneously from precomputed SimPy cache, or run live."""
    cache = _load_layout_timelapse_cache()
    key = f"{arch_name}|{int(adoption_pct)}|{demand_scale:.1f}|{tat_target:.1f}"
    if key in cache:
        entry = cache[key]
        return {
            **entry,
            "summary_df": pd.DataFrame(entry["summaries"]),
            "from_cache": True,
        }

    arch = load_archetype(arch_name)
    tcfg = load_tandem_config(arch_name)
    svc_d, svc_m, _, _, _, _, _ = load_sla_costs()
    base_sched = build_empirical_schedule(arch_name, demand_regime="peak")

    layout_ids = list_layout_ids()
    summaries: List[Dict[str, Any]] = []
    payloads: Dict[str, Dict[str, Any]] = {}
    meta_by_id: Dict[str, Dict[str, str]] = {}

    l1_cost_ref = None
    l1_e2g_ref = None
    total_daily_pax = 0

    for lid in layout_ids:
        layout = load_layout_config(lid, arch_name)
        sim = LayoutTerminalSimulator(
            base_sched, arch, tcfg, layout, svc_d, svc_m,
            adoption_share=adoption_pct / 100.0,
            demand_regime="peak",
            demand_scale=float(demand_scale),
            target_tat_p95_min=float(tat_target),
            base_seed=20261220,
        )
        res = sim.run(n_reps=1, capture_traces=True)[0]
        if lid == "L1_centralized_linear":
            l1_cost_ref = res.total_staffing_cost
            l1_e2g_ref = res.entry_to_gate_p95_min
            total_daily_pax = res.total_origin_arrivals + res.total_transfer_arrivals

        cost_vs_l1 = (res.total_staffing_cost - l1_cost_ref) / max(1e-9, l1_cost_ref) * 100.0 if l1_cost_ref else 0.0
        e2g_vs_l1 = (res.entry_to_gate_p95_min - l1_e2g_ref) if l1_e2g_ref is not None else 0.0

        summaries.append({
            "layout_id": lid,
            "short_label": layout.short_label,
            "name": layout.name,
            "n_zones": layout.n_zones,
            "total_served": res.total_served,
            "processing_tat_mean": res.processing_tat_mean_min,
            "processing_tat_p95": res.processing_tat_p95_min,
            "post_sec_walk_mean": res.post_sec_walk_mean_min,
            "post_sec_walk_p95": res.post_sec_walk_p95_min,
            "entry_to_gate_mean": res.entry_to_gate_mean_min,
            "entry_to_gate_p95": res.entry_to_gate_p95_min,
            "entry_wq_mean": res.entry_wq_mean_min,
            "pre_sec_walk_mean": res.pre_sec_walk_mean_min,
            "ck_wq_mean": res.ck_wq_mean_min,
            "sec_wq_mean": res.sec_wq_mean_min,
            "service_mean": res.service_mean_min,
            "pct_proc_ok": res.pct_windows_proc_under_15m,
            "pct_e2g_ok": res.pct_windows_e2g_under_20m,
            "ck_hrs": res.checkin_lane_hours,
            "sec_hrs": res.security_lane_hours,
            "cost_units": res.total_staffing_cost,
            "inr_cost_day": res.inr_cost_day,
            "cost_vs_l1_pct": cost_vs_l1,
            "e2g_vs_l1_min": e2g_vs_l1,
        })
        payloads[lid] = build_timelapse_payload(res, layout, window_start_min=90.0, window_end_min=210.0)
        meta_by_id[lid] = {
            "short_label": layout.short_label,
            "name": layout.name,
            "summary": layout.summary,
            "pros": layout.pros,
            "cons": layout.cons,
        }

    return {
        "arch_name": arch_name,
        "arch_label": AIRPORT_LABELS[arch_name],
        "demand_scale": float(demand_scale),
        "total_daily_pax": int(total_daily_pax),
        "summaries": summaries,
        "summary_df": pd.DataFrame(summaries),
        "payloads": payloads,
        "meta_by_id": meta_by_id,
        "from_cache": False,
    }


def _build_layout_narrative(suite: Dict[str, Any]) -> str:
    df = suite["summary_df"]
    l1 = df[df["layout_id"] == "L1_centralized_linear"].iloc[0]
    l2 = df[df["layout_id"] == "L2_centralized_travelator"].iloc[0]
    l3 = df[df["layout_id"] == "L3_decentralized_dual_pier"].iloc[0]
    l4 = df[df["layout_id"] == "L4_distributed_gate_clusters"].iloc[0]
    fastest = df.sort_values("entry_to_gate_p95").iloc[0]
    cheapest = df.sort_values("cost_units").iloc[0]
    l2_gain = float(l1["entry_to_gate_p95"] - l2["entry_to_gate_p95"])
    if l2_gain >= 0.05:
        l2_phrase = f"cuts Entry-to-Gate P95 by <strong>{l2_gain:.1f} min</strong>"
    elif l2_gain <= -0.05:
        l2_phrase = f"tracks within <strong>{abs(l2_gain):.1f} min</strong> of baseline L1 ({l2['entry_to_gate_p95']:.1f} min)"
    else:
        l2_phrase = f"holds Entry-to-Gate P95 nearly identical ({l2['entry_to_gate_p95']:.1f} min)"
    ch_note = ""
    if cheapest["layout_id"] == "L3_decentralized_dual_pier" and abs(float(cheapest["cost_vs_l1_pct"])) <= 3.0:
        ch_note = " (essentially tied with centralized L1/L2 within single-run variance at high scale)"
    return (
        f"<strong>Scenario:</strong> <strong>{suite['arch_label']}</strong> at "
        f"<strong>{suite['demand_scale']:.1f}&times; passenger volume</strong> "
        f"({suite['total_daily_pax']:,} passengers/day).<br>"
        f"<strong>Fastest Entry-to-Gate Layout:</strong> <strong>{fastest['short_label']}</strong> reaches "
        f"boarding gates in <strong>{fastest['entry_to_gate_p95']:.1f} min (P95)</strong> "
        f"(vs. {l1['entry_to_gate_p95']:.1f} min in baseline L1). Upgrading L1 with DigiYatra Express + "
        f"travelators (<strong>L2</strong>) {l2_phrase} with almost zero extra staffing.<br>"
        f"<strong>Pooling-Loss Trade-Off:</strong> Lowest staffing cost is <strong>{cheapest['short_label']}</strong> "
        f"(₹{cheapest['inr_cost_day']:,.0f}/day){ch_note}. Splitting queues changes staffing cost by "
        f"<strong>{l3['cost_vs_l1_pct']:+.1f}%</strong> in Dual-Pier (<strong>L3</strong>) and "
        f"<strong>{l4['cost_vs_l1_pct']:+.1f}%</strong> in 4 gate-hold pods (<strong>L4</strong>, "
        f"post-security walk <strong>{l4['post_sec_walk_mean']:.1f} min</strong>)."
    )


def _make_layout_breakdown_chart(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    labels = df["short_label"].tolist()
    q_wait = df["entry_wq_mean"] + df["ck_wq_mean"] + df["sec_wq_mean"]
    fig.add_trace(go.Bar(y=labels, x=q_wait, name="Queue Waits (Entry + CK + Sec)", orientation="h", marker_color="#F59E0B"))
    fig.add_trace(go.Bar(y=labels, x=df["service_mean"], name="Service Time", orientation="h", marker_color="#64748B"))
    fig.add_trace(go.Bar(y=labels, x=df["pre_sec_walk_mean"], name="Pre-Security Walk", orientation="h", marker_color="#93C5FD"))
    fig.add_trace(go.Bar(y=labels, x=df["post_sec_walk_mean"], name="Post-Security Gate Walk", orientation="h", marker_color="#1B365D"))
    fig.add_trace(
        go.Scatter(
            y=labels,
            x=df["entry_to_gate_p95"],
            name="P95 Entry-to-Gate",
            mode="markers+text",
            marker=dict(symbol="diamond", size=11, color="#C62828"),
            text=[f"{v:.1f}m" for v in df["entry_to_gate_p95"]],
            textposition="middle right",
            textfont=dict(size=10.5, color="#991B1B"),
        )
    )
    fig.add_vline(x=20.0, line_dash="dash", line_color="#C62828", line_width=1.6, annotation_text="20m SLA", annotation_position="top right")
    x_max = max(24.0, float(df["entry_to_gate_p95"].max()) + 4.5)
    fig.update_layout(
        template="plotly_white",
        barmode="stack",
        title=dict(text="Where Does Entry-to-Gate Time Go? (Mean Stack + P95 Marker)", x=0.0, font=dict(size=14)),
        xaxis=dict(title="Minutes (Entry Gate → Departure Gate)", range=[0, x_max]),
        yaxis=dict(autorange="reversed"),
        height=355,
        margin=dict(l=175, r=35, t=48, b=72),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5, font=dict(size=10.5)),
    )
    return fig


def _make_layout_pareto_chart(df: pd.DataFrame) -> go.Figure:
    colors = {
        "L1_centralized_linear": "#475569",
        "L2_centralized_travelator": "#2563EB",
        "L3_decentralized_dual_pier": "#D97706",
        "L4_distributed_gate_clusters": "#DC2626",
    }
    fig = go.Figure()
    for _, r in df.iterrows():
        lid = r["layout_id"]
        fig.add_trace(
            go.Scatter(
                x=[r["entry_to_gate_p95"]],
                y=[r["inr_cost_day"] / 1000.0],
                name=r["short_label"],
                mode="markers+text",
                marker=dict(size=16, color=colors.get(lid, "#1B365D"), line=dict(width=1.5, color="#FFFFFF")),
                text=[lid.split("_")[0]],
                textposition="top center",
                textfont=dict(size=11, color=colors.get(lid, "#1B365D")),
                hovertemplate=(
                    f"<b>{r['name']}</b><br>"
                    f"Entry-to-Gate P95: {r['entry_to_gate_p95']:.2f} min<br>"
                    f"Processing TAT P95: {r['processing_tat_p95']:.2f} min<br>"
                    f"Daily Staffing: ₹{r['inr_cost_day']:,.0f}/day ({r['cost_vs_l1_pct']:+.1f}% vs L1)<extra></extra>"
                ),
            )
        )
    fig.add_vline(x=20.0, line_dash="dash", line_color="#C62828", line_width=1.5, annotation_text="20m SLA", annotation_position="top right")
    fig.update_layout(
        template="plotly_white",
        title=dict(text="Staffing Cost vs. Entry-to-Gate P95 Time (Lower-Left Is Best)", x=0.0, font=dict(size=14)),
        xaxis=dict(title="P95 Entry-to-Departure-Gate Time (min)"),
        yaxis=dict(title="Daily Staffing Cost (₹ '000 / day)"),
        height=355,
        margin=dict(l=60, r=25, t=48, b=72),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5, font=dict(size=10.5)),
    )
    return fig


def main() -> None:
    st.title("Airport Terminal Gate Control Agent")
    st.caption(
        "Operations & Decision Sciences, IIM Ahmedabad  |  Faculty Guide: Prof. Debjit Roy  |  "
        "Transient queueing (Simaiakis & Balakrishnan, 2014/2016) + DigiYatra capacity study"
    )

    # -------------------------------------------------------------------------
    # CLEAN 5-CONTROL SIDEBAR
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.header("Scenario Controls")
        sel_arch = st.selectbox(
            "1. Airport",
            ["medium_amd_ccu", "large_blr_del"],
            format_func=lambda k: AIRPORT_LABELS[k],
        )
        sel_preset = st.selectbox("2. Scenario Preset", PRESET_OPTIONS, index=0)
        sel_tat = st.slider("3. Target P95 TAT (min)", 10.0, 20.0, 15.0, 0.5)
        default_ad_idx = 0 if sel_arch == "medium_amd_ccu" else 1
        sel_ad = st.radio("4. DigiYatra Adoption", [30, 50, 80], index=default_ad_idx, horizontal=True, format_func=lambda v: f"{v}%")

        csv_bytes: Optional[bytes] = None
        arr_delay_min, extra_flights, sec_lanes_down, dy_outage_sev = _preset_to_disruptions(sel_preset)

        if sel_preset == "Custom / Upload CSV":
            st.markdown("---")
            st.caption("Custom Disruptions & Schedule")
            arr_delay_min = st.slider("Inbound Arrival Delay (min)", 0, 60, 0, 15)
            extra_flights = st.slider("Extra 07:00 Departures", 0, 5, 0, 1)
            sec_lanes_down = st.slider("Security Lanes Closed (1 hr)", 0, 6, 0, 1)
            dy_lbl = st.selectbox("DigiYatra Entry Outage (1 hr)", ["None", "Partial (50%)", "Complete (100%)"])
            dy_outage_sev = {"None": 0.0, "Partial (50%)": 0.5, "Complete (100%)": 1.0}[dy_lbl]

            tmpl_sched = build_empirical_schedule(sel_arch, demand_regime="peak")
            st.download_button(
                "Download CSV Template",
                schedule_to_df(tmpl_sched).to_csv(index=False).encode("utf-8"),
                file_name=f"schedule_template_{sel_arch}.csv",
                mime="text/csv",
                use_container_width=True,
            )
            uploaded = st.file_uploader("Upload Flight Schedule CSV", type=["csv"])
            if uploaded is not None:
                csv_bytes = uploaded.getvalue()

        st.markdown("")
        run_clicked = st.button("5. Run Scenario", type="primary", use_container_width=True)
        st.caption(
            "Defaults auto-load **Ahmedabad T1 — Normal Weekday**. "
            "Switch airports or presets and click **Run Scenario**."
        )

    csv_hash = hashlib.md5(csv_bytes).hexdigest() if csv_bytes is not None else "none"
    current_params = {
        "arch_name": sel_arch,
        "preset": sel_preset,
        "adoption_pct": sel_ad,
        "tat_target": sel_tat,
        "arr_delay_min": arr_delay_min,
        "extra_flights": extra_flights,
        "sec_lanes_down": sec_lanes_down,
        "dy_outage_sev": dy_outage_sev,
        "csv_bytes": csv_bytes,
        "csv_hash": csv_hash,
    }

    if "active_params" not in st.session_state or run_clicked:
        st.session_state["active_params"] = current_params

    active = st.session_state["active_params"]

    with st.spinner("Running transient Markov control agent & SimPy verification..."):
        data = _run_scenario_cached(**active)

    if data["csv_error"]:
        st.warning(f"Could not parse uploaded CSV ({data['csv_error']}). Using empirical weekday schedule.")

    tab_main, tab_val, tab_layout = st.tabs([
        "Live Gate Control Agent",
        "Model Validation & DigiYatra Insights",
        "Terminal Layouts & Timelapse",
    ])

    # =========================================================================
    # TAB 1: LIVE GATE CONTROL AGENT (CLEAN EXECUTIVE VIEW)
    # =========================================================================
    with tab_main:
        st.markdown(f'<div class="summary-card">{_build_narrative(data)}</div>', unsafe_allow_html=True)

        sav_pct = (data["st_cost"] - data["ag_cost"]) / max(1e-9, data["st_cost"]) * 100.0
        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            "End-to-End P95 TAT",
            f"{data['ag_p95']:.2f} min",
            delta=f"Target ≤ {data['tat_target']:.1f} min",
            delta_color="normal" if data["ag_p95"] <= data["tat_target"] else "inverse",
        )
        k2.metric(
            "Mean Passenger TAT",
            f"{data['ag_mean']:.2f} min",
            delta=f"Static Peak: {data['st_mean']:.2f} min",
            delta_color="off",
        )
        k3.metric(
            "Daily Cost Saved vs. Static",
            f"{sav_pct:+.1f}%",
            delta=f"{data['ag_cost']:.0f} vs. {data['st_cost']:.0f} units",
            delta_color="normal" if sav_pct >= 0 else "inverse",
        )
        k4.metric(
            f"15-Min Windows ≤ {data['tat_target']:.0f}m",
            f"{data['ag_pct_ok']:.1f}%",
            delta=f"Reactive: {data['rx_pct_ok']:.1f}%",
            delta_color="normal" if data["ag_pct_ok"] >= data["rx_pct_ok"] else "inverse",
        )

        # STEP 1: CURRENT BASELINE TAT (MANUAL STANDBY REACTIVE VS STATIC)
        st.divider()
        st.subheader("Step 1: Current Operations — Baseline TAT & Trade-Off")
        st.plotly_chart(_make_baseline_tat_chart(data), use_container_width=True)
        n_rx_breach = int(sum(1 for v in data["rx_roll_tat"] if v > data["tat_target"]))
        st.markdown(
            f'<p class="chart-note"><strong>The Baseline Dilemma:</strong> Under a <strong>manual reactive standby</strong> '
            f'approach (opening extra counters only <em>after</em> queues pile up), transit time breaches the '
            f'{data["tat_target"]:.1f}-min SLA in <strong>{n_rx_breach}</strong> 15-minute window(s) '
            f'({data["rx_pct_ok"]:.1f}% compliant, {data["rx_switches"]} frantic lane switches, cost {data["rx_cost"]:.0f} units/day). '
            f'Keeping <strong>static peak staffing</strong> all 18 hours ({data["static_ck"]} Check-In / {data["static_sec"]} Security) '
            f'keeps TAT low but wastes labor paying for idle counters during lulls ({data["st_cost"]:.0f} units/day).</p>',
            unsafe_allow_html=True,
        )

        # STEP 2: HOW OUR MODEL DYNAMICALLY ADJUSTS GATES
        st.divider()
        st.subheader("Step 2: How Our Predictive Agent Dynamically Adjusts Gates")
        m1, m2, m3, m4 = st.columns(4)
        xfer_pct = 5 if data["arch_name"] == "medium_amd_ccu" else 19
        m1.markdown(
            f'<div class="method-card"><div class="method-step-num">1. Observe (45m Ahead)</div>'
            f'<div class="method-title">Departures + Arrivals</div>'
            f'Reads upcoming departing flights (kerbside show-ups), arriving transfer flows '
            f'({xfer_pct}% at this hub), live queues, and linked turnaround delays.</div>',
            unsafe_allow_html=True,
        )
        m2.markdown(
            '<div class="method-card"><div class="method-step-num">2. Predict (&lt; 200 ms)</div>'
            '<div class="method-title">Transient Queue Carryover</div>'
            'Runs a Simaiakis &amp; Balakrishnan (2014/2016) transient Markov chain across '
            'Entry → Check-In → Walk → Security so leftover backlogs carry forward accurately.</div>',
            unsafe_allow_html=True,
        )
        m3.markdown(
            f'<div class="method-card"><div class="method-step-num">3. Optimize Every 15m</div>'
            f'<div class="method-title">Minimum-Cost Proactive Plan</div>'
            f'Picks the fewest Check-In &amp; Security lanes keeping predicted P95 TAT under a '
            f'3-min safety buffer ({max(6.0, data["tat_target"]-3.0):.1f}m for the {data["tat_target"]:.1f}m target).</div>',
            unsafe_allow_html=True,
        )
        m4.markdown(
            '<div class="method-card"><div class="method-step-num">4. Real Staffing Rules</div>'
            '<div class="method-title">Lags &amp; Anti-Chattering</div>'
            'Models opening lags (5m Check-In, 10m Security) and enforces a <strong>30-min '
            'minimum shift hold</strong> so staff are never ping-ponged every 15 minutes.</div>',
            unsafe_allow_html=True,
        )
        st.markdown("**What the Agent Actually Did in This Scenario:**")
        st.markdown(_build_adjustment_highlights(data))

        # STEP 3: SUPERIMPOSED BEFORE-VS-AFTER SAVINGS
        st.divider()
        st.subheader("Step 3: Before vs. After — Superimposed TAT & Staffing Savings")
        st.plotly_chart(_make_superimposed_tat_chart(data), use_container_width=True)
        st.markdown(
            f'<p class="chart-note"><strong>TAT Improvement (Superimposed):</strong> Our Predictive Agent '
            f'(solid navy) overlays the exact baseline curves from Step 1—flattening reactive spikes so '
            f'<strong>{data["ag_pct_ok"]:.1f}%</strong> of 15-minute windows finish within {data["tat_target"]:.1f} min '
            f'(overall P95 TAT: <strong>{data["ag_p95"]:.2f} min</strong>).</p>',
            unsafe_allow_html=True,
        )

        ck_saved = data["st_ck_hrs"] - data["ag_ck_hrs"]
        sec_saved = data["st_sec_hrs"] - data["ag_sec_hrs"]
        sav_inr = (data["st_cost"] - data["ag_cost"]) * data["inr_per_unit"]
        st.plotly_chart(_make_savings_superimposed_chart(data), use_container_width=True)
        st.markdown(
            f'<p class="chart-note"><strong>Where the Savings Come From (Shaded Bands):</strong> '
            f'Comparing our dynamic agent lines (solid) against Static Peak staffing (dashed) reveals '
            f'<strong>{ck_saved:.1f} Check-In counter-hours</strong> and <strong>{sec_saved:.1f} Security lane-hours</strong> '
            f'saved in one day—cutting total staffing cost by <strong>{sav_pct:.1f}%</strong> (≈ ₹{sav_inr:,.0f}/day).</p>',
            unsafe_allow_html=True,
        )

        with st.expander("View 15-Minute Gate Opening Schedule & Plain-English Decision Log"):
            dec_df = data["decision_df"]
            st.dataframe(dec_df, use_container_width=True, height=300)
            st.download_button(
                "Download Schedule CSV",
                dec_df.to_csv(index=False).encode("utf-8"),
                file_name=f"gate_plan_{data['arch_name']}.csv",
                mime="text/csv",
            )

        with st.expander("Ask a What-If Question (Duty Agent)"):
            st.caption("Runs 100% offline using our grounded OR simulator. Optionally enter a Gemini API key for natural-language phrasing.")
            gem_key = st.text_input("Optional GEMINI_API_KEY", type="password", key="prof_gem_key")
            duty_q = st.text_input(
                "What-if question",
                placeholder="e.g., Delay arrivals by 30 min at 06:00 and close 2 security lanes for 60 min",
                key="prof_duty_q",
            )
            if st.button("Analyze What-If", key="prof_ask_btn") and duty_q.strip():
                arch_obj = load_archetype(data["arch_name"])
                tcfg_obj = load_tandem_config(data["arch_name"])
                svc_d, svc_m, _, _, _, _, _ = load_sla_costs()
                sched_obj = build_empirical_schedule(data["arch_name"], demand_regime="peak")
                with st.spinner("Running what-if scenario..."):
                    advisor = DutyAgentAdvisor(
                        sched_obj, arch_obj, tcfg_obj, svc_d, svc_m, adoption_share=data["adoption_pct"] / 100.0
                    )
                    ans = advisor.answer_query(duty_q.strip(), gemini_api_key=gem_key or None, n_reps=1)
                st.markdown(ans["briefing"])

    # =========================================================================
    # TAB 2: MODEL VALIDATION & DIGIYATRA INSIGHTS
    # =========================================================================
    with tab_val:
        st.subheader("1. Why Transient Queueing Matters (Simaiakis & Balakrishnan, 2014/2016)")
        st.markdown(
            "Static 15-minute queueing formulas (SIPP) assume each window starts empty. During sharp flight "
            "bursts when demand exceeds lane capacity (ρ ≥ 1), leftover queues spill across windows—causing "
            "SIPP to miss **95.5%** of actual waiting time on BLR T1 bursts. Our Simaiakis–Balakrishnan-inspired "
            "transient Markov propagator carries queue mass forward in **98–206 ms**, cutting burst error down to **1.4%**."
        )
        t7 = _load_static_table("table7_transient_markov_vs_sipp_des.csv")
        if t7 is not None:
            st.plotly_chart(_make_transient_audit_chart(t7), use_container_width=True)
            t7_show = t7[[
                "archetype", "regime", "sipp_unstable_bins", "des_wq_mean_min",
                "sipp_wq_mean_min", "sipp_rel_err_pct", "transient_wq_mean_min",
                "transient_rel_err_pct", "transient_compute_ms",
            ]].copy()
            t7_show.columns = [
                "Airport", "Regime", "SIPP Saturated Bins", "SimPy DES Mean (m)",
                "SIPP Mean (m)", "SIPP Err (%)", "Transient Mean (m)",
                "Transient Err (%)", "Compute (ms)",
            ]
            t7_show["Airport"] = t7_show["Airport"].map(
                {"medium_amd_ccu": "AMD T1", "large_blr_del": "BLR T1"}
            )
            st.dataframe(t7_show, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("2. Companion Entry Study: DigiYatra vs. Manual Outage Resilience")
        st.markdown(
            "- **Fixed Dedicated:** Must over-staff permanent manual lanes all day solely to survive a 1-hour DigiYatra outage.\n"
            "- **Standby Manual Backup:** Keeps core manual staff lean and mobilizes reserves in 10 min—cutting cost **20.7%–43.3%** at 50%–80% adoption.\n"
            "- **Flexible Hybrid Gates:** Dual-capable lanes switch to manual in 5 min via a two-threshold rule (Q_on, Q_off)—saving **43.1%** on AMD T1 (80% adoption) with **3 gates instead of 5**, and uniquely passing **50% partial DigiYatra slowdowns** on BLR T1."
        )
        t3 = _load_static_table("table3_rq2_optimal_allocations.csv")
        if t3 is not None:
            t3_show = t3[[
                "archetype", "adoption_share", "policy_type", "c_digiyatra", "c_manual",
                "c_standby", "c_hybrid", "total_base_gates", "expected_cost",
                "inr_expected_cost_day", "out_m_wq_p95",
            ]].copy()
            t3_show.columns = [
                "Airport", "Adoption", "Policy", "DY Gates", "Manual",
                "Standby", "Hybrid", "Base Gates", "Cost (units/d)",
                "Est. INR/Day", "Outage P95 (m)",
            ]
            t3_show["Airport"] = t3_show["Airport"].map(
                {"medium_amd_ccu": "AMD T1", "large_blr_del": "BLR T1"}
            )
            t3_show["Adoption"] = t3_show["Adoption"].map(lambda v: f"{int(round(v*100))}%")
            t3_show["Policy"] = t3_show["Policy"].map(
                {"fixed": "Fixed", "standby_backup": "Standby Backup", "flexible_hybrid": "Flexible Hybrid"}
            )
            st.dataframe(t3_show, use_container_width=True, hide_index=True)

        st.caption(
            "Note: Demand schedules reflect Dec 2026 weekday timetables (AMD T1: 95% O&D; BLR T1: 81% O&D), "
            "MoCA 5s/15s entry speeds, AERA proposed SLAs, and BCAS staffing ratios. Check-in/security service times "
            "and normalized hourly cost weights (1 unit ≈ ₹800/lane-hr) are calibrated planning assumptions."
        )

    # =========================================================================
    # TAB 3: TERMINAL LAYOUTS & 60-FPS PASSENGER-DOT TIMELAPSE
    # =========================================================================
    with tab_layout:
        st.subheader("How Terminal Layout Choices Affect Entry-to-Departure-Gate Times")
        st.caption(
            "Grounded in TRB ACRP Report 25 & IATA ADRM. Tracks BOTH Processing TAT (Entry → Security, ≤ 15m P95) "
            "and Full Entry-to-Departure-Gate Time (Entry → Security → Walk to Gate, ≤ 20m P95). "
            "Adjust passenger volume below to watch real SimPy passenger trajectories animate across every layout."
        )

        c_vol, c_mode, c_la, c_lb = st.columns([1.45, 1.35, 1.15, 1.15])
        with c_vol:
            vol_scale = st.slider(
                "Passenger Count / Volume Multiplier",
                min_value=0.6,
                max_value=1.8,
                value=1.0,
                step=0.2,
                format="%.1f×",
                help="Scales every flight's departing and arriving transfer passenger load across all 4 layouts.",
            )
        with c_mode:
            view_mode = st.radio(
                "Timelapse View",
                ["Single Layout (Large)", "Side-by-Side Synced"],
                horizontal=True,
            )

        l_ids = list_layout_ids()
        l_labels = {lid: load_layout_config(lid, active["arch_name"]).short_label for lid in l_ids}
        with c_la:
            sel_la = st.selectbox("Primary Layout", l_ids, index=0, format_func=lambda k: l_labels[k], key="layout_sel_a")
        with c_lb:
            if view_mode == "Side-by-Side Synced":
                sel_lb = st.selectbox("Compare Against", l_ids, index=2, format_func=lambda k: l_labels[k], key="layout_sel_b")
            else:
                sel_lb = None
                st.caption("Switch to **Side-by-Side Synced** to compare two layouts on one clock.")

        with st.spinner("Simulating 4 terminal layouts (L1–L4) & generating timelapse trajectories..."):
            suite = _run_layout_suite_cached(
                active["arch_name"],
                active["adoption_pct"],
                float(vol_scale),
                float(active["tat_target"]),
            )

        st.markdown(f'<div class="summary-card">{_build_layout_narrative(suite)}</div>', unsafe_allow_html=True)
        src_note = (
            "Loaded instantaneously from precomputed full-day SimPy trajectories."
            if suite.get("from_cache")
            else "Simulated live using SimPy DES + transient Markov Gate Control Agent."
        )
        st.caption(
            f"{src_note} Default adoption (AMD 30%, BLR 50%) and 15.0m SLA target are precomputed across "
            "0.6×–1.8×; custom adoption or target values simulate live."
        )

        # Render 60-FPS HTML5 <canvas> passenger-dot timelapse player
        active_payloads = [suite["payloads"][sel_la]]
        if sel_lb is not None:
            active_payloads.append(suite["payloads"][sel_lb])
        tl_html = render_layout_timelapse_html(
            active_payloads,
            height=540 if sel_lb is None else 520,
            tat_sla_min=float(active["tat_target"]),
            e2g_sla_min=20.0,
        )
        components.html(tl_html, height=555 if sel_lb is None else 535, scrolling=False)

        # Selected layout KPI strip
        s_row = suite["summary_df"][suite["summary_df"]["layout_id"] == sel_la].iloc[0]
        m_info = suite["meta_by_id"][sel_la]
        lk1, lk2, lk3, lk4 = st.columns(4)
        lk1.metric(
            "Processing TAT (P95)",
            f"{s_row['processing_tat_p95']:.2f} min",
            delta=f"Entry → Sec (Target ≤ {active['tat_target']:.0f}m)",
            delta_color="normal" if s_row["processing_tat_p95"] <= active["tat_target"] else "inverse",
        )
        lk2.metric(
            "Post-Security Walk (P95)",
            f"{s_row['post_sec_walk_p95']:.2f} min",
            delta=f"Mean: {s_row['post_sec_walk_mean']:.2f} min",
            delta_color="off",
        )
        lk3.metric(
            "Entry-to-Gate (P95)",
            f"{s_row['entry_to_gate_p95']:.2f} min",
            delta=f"{s_row['e2g_vs_l1_min']:+.1f}m vs. L1 Baseline",
            delta_color="inverse" if s_row["e2g_vs_l1_min"] > 0.1 else "normal",
        )
        lk4.metric(
            "Daily Staffing Cost",
            f"₹{s_row['inr_cost_day']:,.0f}",
            delta=f"{s_row['cost_vs_l1_pct']:+.1f}% vs. L1 Baseline",
            delta_color="inverse" if s_row["cost_vs_l1_pct"] > 0.5 else "normal",
        )
        st.markdown(
            f'<p class="chart-note"><strong>{m_info["name"]}:</strong> {m_info["summary"]} '
            f'<em>Pro:</em> {m_info["pros"]} <em>Trade-off:</em> {m_info["cons"]}</p>',
            unsafe_allow_html=True,
        )

        # Charts side by side
        st.divider()
        ch1, ch2 = st.columns(2)
        with ch1:
            st.plotly_chart(_make_layout_breakdown_chart(suite["summary_df"]), use_container_width=True)
        with ch2:
            st.plotly_chart(_make_layout_pareto_chart(suite["summary_df"]), use_container_width=True)

        # Full comparison table
        st.markdown("**Side-by-Side Layout Summary Table**")
        t_df = suite["summary_df"][[
            "short_label", "n_zones", "processing_tat_p95", "post_sec_walk_mean",
            "post_sec_walk_p95", "entry_to_gate_p95", "pct_e2g_ok",
            "inr_cost_day", "cost_vs_l1_pct",
        ]].copy()
        t_df.columns = [
            "Layout", "Zones (K)", "Proc. TAT P95 (m)", "Walk Mean (m)",
            "Walk P95 (m)", "Entry→Gate P95 (m)", "Windows ≤20m (%)",
            "Est. INR/Day", "Cost vs. L1 (%)",
        ]
        st.dataframe(
            t_df.style.format({
                "Proc. TAT P95 (m)": "{:.2f}",
                "Walk Mean (m)": "{:.2f}",
                "Walk P95 (m)": "{:.2f}",
                "Entry→Gate P95 (m)": "{:.2f}",
                "Windows ≤20m (%)": "{:.1f}%",
                "Est. INR/Day": "₹{:,.0f}",
                "Cost vs. L1 (%)": "{:+.1f}%",
            }),
            use_container_width=True,
            hide_index=True,
        )


if __name__ == "__main__":
    main()
