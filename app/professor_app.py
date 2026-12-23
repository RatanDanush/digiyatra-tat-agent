"""Simplified Professor-Facing Interactive Deliverable: Airport TAT Gate Control Agent.

Streamlined 2-view UI designed for hosting on Streamlit Community Cloud:
- View 1: Live Gate Control Agent (plain-English briefing, 4 KPIs, 2 crisp charts, collapsible log/advisor)
- View 2: Model Validation & DigiYatra Insights (Simaiakis-Balakrishnan audit + Part 1 summary)
"""
from __future__ import annotations

import hashlib
import io
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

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

    tab_main, tab_val = st.tabs([
        "Live Gate Control Agent",
        "Model Validation & DigiYatra Insights",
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


if __name__ == "__main__":
    main()
