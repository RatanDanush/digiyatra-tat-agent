"""Interactive Streamlit Decision-Support Tool for DigiYatra & Manual Airport Entry Capacity Planning."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from digiyatra.arrivals import build_arrival_rate_curve
from digiyatra.optimization import optimize_policy
from digiyatra.params import (
    OutageConfig,
    PolicyConfig,
    PROJECT_ROOT,
    SLAConfig,
    ScenarioConfig,
    ServiceDistConfig,
    SwitchingCurveConfig,
    load_archetype,
    load_sla_costs,
)
from digiyatra.simulation import AirportEntrySimulator


TABLES_DIR = PROJECT_ROOT / "results" / "tables"

st.set_page_config(
    page_title="DigiYatra Entry Capacity Planner (IIMA ODS)",
    page_icon="✈️",
    layout="wide",
)


@st.cache_data
def _load_defaults():
    svc_d, svc_m, adoptions, sla, costs, lags, curves = load_sla_costs()
    arch_med = load_archetype("medium_amd_ccu")
    arch_lrg = load_archetype("large_blr_del")
    return svc_d, svc_m, adoptions, sla, costs, lags, curves, {"medium_amd_ccu": arch_med, "large_blr_del": arch_lrg}


def _load_table(name: str) -> pd.DataFrame | None:
    path = TABLES_DIR / name
    if path.exists():
        return pd.read_csv(path)
    return None


def main() -> None:
    svc_d_0, svc_m_0, adoptions, sla_0, costs_0, lags_0, curves_0, archetypes = _load_defaults()

    st.title("✈️ DigiYatra & Manual Airport Entry Capacity Planner")
    st.caption(
        "Queueing Models, Discrete-Event Simulation, and Contingency Optimization | "
        "IIMA Operations & Decision Sciences (Synthetic Calibration & Sensitivity Sandbox)"
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "1. Live Scenario Simulator",
        "2. Optimal Capacity Planner",
        "3. Outage Stress Tester & Dominance Playbook",
        "4. TAT Gate Control Agent (Departures + Arrivals)",
    ])

    # =========================================================================
    # TAB 1: LIVE SCENARIO SIMULATOR
    # =========================================================================
    with tab1:
        col_ctrl, col_out = st.columns([1.05, 2.25], gap="large")
        with col_ctrl:
            st.subheader("Scenario Parameters")
            arch_name = st.selectbox(
                "Terminal Archetype",
                ["medium_amd_ccu", "large_blr_del"],
                format_func=lambda k: archetypes[k].label,
            )
            arch = archetypes[arch_name]
            demand_regime = st.selectbox("Demand Regime", ["off_peak", "peak", "burst"], index=1)
            adoption_pct = st.slider("DigiYatra Adoption Share (%)", 15, 85, 50, step=5)
            adoption_share = adoption_pct / 100.0

            st.markdown("**Service Times (MoCA/PIB Empirical Defaults: 5s / 15s)**")
            dy_mean_sec = st.slider("DigiYatra Mean Service Time (sec)", 2.0, 12.0, float(svc_d_0.mean_sec), 0.5)
            m_mean_sec = st.slider("Manual CISF Mean Service Time (sec)", 10.0, 30.0, float(svc_m_0.mean_sec), 1.0)

            st.markdown("**Capacity & Contingency Policy**")
            policy_type = st.selectbox(
                "Policy Type",
                ["fixed", "standby_backup", "flexible_hybrid"],
                format_func=lambda x: {
                    "fixed": "Fixed Dedicated Gates",
                    "standby_backup": "Dedicated + Standby Manual Backup",
                    "flexible_hybrid": "Hybrid / Flexible Switching Gates",
                }[x],
            )
            default_cd = 2 if arch_name == "medium_amd_ccu" else 3
            default_cm = 3 if arch_name == "medium_amd_ccu" else 5
            c_d = st.number_input("Dedicated DigiYatra Gates (c_D)", 0, 20, default_cd)
            c_m = st.number_input("Core Manual Lanes (c_M)", 1, 30, default_cm)
            c_b = 0
            c_f = 0
            if policy_type == "standby_backup":
                c_b = st.number_input("Standby Manual Reserve Lanes (c_B)", 0, 15, 3 if arch_name == "medium_amd_ccu" else 5)
            elif policy_type == "flexible_hybrid":
                c_f = st.number_input("Hybrid Dual-Capable Gates (c_F)", 0, 15, 2 if arch_name == "medium_amd_ccu" else 4)

            sw_cfg = curves_0[arch_name]
            q_on = st.slider("Switching Threshold Q_on (Manual Queue)", 8, 60, int(sw_cfg.q_on))
            q_off = st.slider("Deactivation Threshold Q_off", 2, max(3, q_on - 2), min(int(sw_cfg.q_off), q_on - 2))

            st.markdown("**Biometric Outage Injection**")
            outage_mode = st.selectbox("Outage Severity", ["None (Normal Ops)", "Partial (50% Down)", "Complete (100% Down)"], index=2)
            sev_map = {"None (Normal Ops)": 0.0, "Partial (50% Down)": 0.5, "Complete (100% Down)": 1.0}
            sev = sev_map[outage_mode]
            out_dur = st.slider("Outage Duration (min)", 0, 180, 60 if sev > 0 else 0, step=15)
            out_start = st.slider("Outage Start Time (min since 04:00)", 30, 900, int(arch.default_outage_start_min), step=15)
            n_reps = st.slider("CRN Replications", 3, 25, 8)

            run_btn = st.button("Run SimPy DES Simulation", type="primary", use_container_width=True)

        with col_out:
            if run_btn or "tab1_summary" not in st.session_state:
                svc_d = replace(svc_d_0, mean_sec=dy_mean_sec)
                svc_m = replace(svc_m_0, mean_sec=m_mean_sec)
                pol = PolicyConfig(
                    policy_type=policy_type,
                    c_digiyatra=int(c_d),
                    c_manual=int(c_m),
                    c_standby=int(c_b),
                    c_hybrid=int(c_f),
                    mobilization_lag_min=lags_0["standby_mobilization_min"],
                    switching_lag_min=lags_0["hybrid_switch_min"],
                    switching_curve=SwitchingCurveConfig(q_on=int(q_on), q_off=int(q_off), min_hold_min=10.0),
                )
                out = OutageConfig(
                    severity=sev,
                    start_min=float(out_start),
                    duration_min=float(out_dur),
                    detection_lag_min=lags_0["reroute_detection_min"],
                )
                sc = ScenarioConfig(
                    archetype=arch,
                    demand_regime=demand_regime,
                    adoption_share=adoption_share,
                    service_digiyatra=svc_d,
                    service_manual=svc_m,
                    policy=pol,
                    outage=out,
                    sla=sla_0,
                    costs=costs_0,
                )
                with st.spinner("Running SimPy Discrete-Event Simulation..."):
                    summary = AirportEntrySimulator(sc).run(n_reps=int(n_reps))
                st.session_state["tab1_summary"] = summary
                st.session_state["tab1_arch"] = arch
                st.session_state["tab1_regime"] = demand_regime
                st.session_state["tab1_outage"] = out

            summary = st.session_state["tab1_summary"]
            s_arch = st.session_state["tab1_arch"]
            s_reg = st.session_state["tab1_regime"]
            s_out = st.session_state["tab1_outage"]

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Daily Operating Cost", f"{summary.get('total_cost'):.1f} units", f"₹{summary.get('total_cost') * costs_0.inr_per_cost_unit:,.0f}/day")
            m2.metric("DigiYatra Mean / P95 Wait", f"{summary.get('dy_wq_mean'):.2f} / {summary.get('dy_wq_p95'):.2f} min", f"Normal SLA ≤ 2 / 5m")
            m3.metric("Manual Mean / P95 Wait", f"{summary.get('manual_wq_mean'):.2f} / {summary.get('manual_wq_p95'):.2f} min", f"Normal SLA ≤ 5 / 10m")
            if s_out.severity > 0 and s_out.duration_min > 0:
                m4.metric(
                    "Outage Manual P95 / Recov",
                    f"{summary.get('outage_manual_wq_p95'):.1f}m / {summary.get('recovery_time_min'):.0f}m",
                    "PASS" if summary.sla_outage_pass else "BREACH (>20m / >45m)",
                    delta_color="normal" if summary.sla_outage_pass else "inverse",
                )
            else:
                m4.metric("Normal SLA Status", "PASS" if summary.sla_normal_pass else "FAIL", f"Rerouted: {summary.get('rerouted_count'):.0f}")

            hours = s_arch.start_hour + np.arange(int(s_arch.horizon_minutes)) / 60.0
            rate_curve = build_arrival_rate_curve(s_arch, s_reg)

            fig_q = go.Figure()
            fig_q.add_trace(go.Scatter(x=hours, y=summary.mean_q_dy_series, name="DigiYatra Queue", line=dict(color="#2CA02C", width=2)))
            fig_q.add_trace(go.Scatter(x=hours, y=summary.mean_q_manual_series, name="Manual Queue", line=dict(color="#1F77B4", width=2.2)))
            if s_out.severity > 0 and s_out.duration_min > 0:
                x0 = s_arch.start_hour + s_out.start_min / 60.0
                x1 = x0 + s_out.duration_min / 60.0
                fig_q.add_vrect(x0=x0, x1=x1, fillcolor="orange", opacity=0.18, line_width=0, annotation_text="Outage")
            fig_q.update_layout(title="Mean Queue Lengths Over Operating Day", xaxis_title="Time of Day (Hours)", yaxis_title="Passengers Waiting", height=320, margin=dict(t=40, b=30))
            st.plotly_chart(fig_q, use_container_width=True)

            fig_cap = go.Figure()
            fig_cap.add_trace(go.Scatter(x=hours, y=summary.mean_active_dy_series, name="Active DigiYatra Gates", line=dict(color="#2CA02C", shape="hv")))
            fig_cap.add_trace(go.Scatter(x=hours, y=summary.mean_active_manual_series, name="Active Manual Lanes", line=dict(color="#D62728", shape="hv")))
            fig_cap.add_trace(go.Scatter(x=hours, y=rate_curve, name="Arrival Rate (pax/min)", line=dict(color="gray", dash="dot"), yaxis="y2"))
            fig_cap.update_layout(
                title="Operational Gate Allocation vs. Arrival Rate",
                xaxis_title="Time of Day (Hours)",
                yaxis_title="Active Gates / Lanes",
                yaxis2=dict(title="Arrival Rate (pax/min)", overlaying="y", side="right"),
                height=300,
                margin=dict(t=40, b=30),
            )
            st.plotly_chart(fig_cap, use_container_width=True)

    # =========================================================================
    # TAB 2: OPTIMAL CAPACITY PLANNER
    # =========================================================================
    with tab2:
        st.subheader("Dual-SLA Optimal Gate Configurations & Cost–Wait Pareto Frontiers")
        t3_opt = _load_table("table3_rq2_optimal_allocations.csv")
        t3_bud = _load_table("table3b_fixed_budget_splits.csv")
        t4_par = _load_table("table4b_pareto_frontier.csv")

        if t3_opt is None:
            st.warning("Precomputed tables not found yet. Run `python -m digiyatra.experiments` first, or use the custom optimizer below.")
        else:
            sel_arch = st.selectbox("Filter Archetype", ["medium_amd_ccu", "large_blr_del"], key="tab2_arch")
            sub_opt = t3_opt[t3_opt["archetype"] == sel_arch]
            st.markdown("**Dual-SLA Optimal Allocations (Normal Ops + 60-Min Complete Outage Survival)**")
            show_cols = [
                "adoption_label", "adoption_share", "policy_type",
                "c_digiyatra", "c_manual", "c_standby", "c_hybrid",
                "expected_cost", "inr_expected_cost_day",
                "norm_dy_wq_p95", "norm_m_wq_p95", "out_m_wq_p95", "out_recovery_min", "dual_sla_pass",
            ]
            st.dataframe(sub_opt[show_cols], use_container_width=True)

            c1, c2 = st.columns(2)
            with c1:
                if t4_par is not None:
                    ad_f = st.selectbox("Pareto Adoption Share", sorted(t4_par["adoption_share"].unique()), key="tab2_par_ad")
                    p_sub = t4_par[(t4_par["archetype"] == sel_arch) & (np.isclose(t4_par["adoption_share"], ad_f))]
                    fig_par = px.line(
                        p_sub.sort_values("expected_cost"),
                        x="expected_cost",
                        y="out_m_wq_p95",
                        color="policy_type",
                        markers=True,
                        hover_data=["c_digiyatra", "c_manual", "c_standby", "c_hybrid", "dual_sla_pass"],
                        title=f"Pareto Frontier: Expected Cost vs. Outage P95 Wait ({sel_arch}, p_D={ad_f:.0%})",
                    )
                    fig_par.add_hline(y=20.0, line_dash="dash", line_color="gray", annotation_text="20m Outage SLA")
                    st.plotly_chart(fig_par, use_container_width=True)

            with c2:
                if t3_bud is not None:
                    b_sub = t3_bud[t3_bud["archetype"] == sel_arch]
                    fig_bud = px.line(
                        b_sub,
                        x="total_gates_C",
                        y="sys_wq_p95",
                        color="adoption_label",
                        markers=True,
                        hover_data=["c_digiyatra", "c_manual", "sla_normal_pass"],
                        title=f"Fixed-Budget Optimal Splits: Total Gates C vs. System P95 Wait ({sel_arch})",
                    )
                    st.plotly_chart(fig_bud, use_container_width=True)

        with st.expander("Run Custom Quick Optimization (Interactive)"):
            ca, cb, cc = st.columns(3)
            cust_arch = ca.selectbox("Archetype", ["medium_amd_ccu", "large_blr_del"], key="cust_arch")
            cust_pol = cb.selectbox("Policy", ["standby_backup", "flexible_hybrid", "fixed"], key="cust_pol")
            cust_ad = cc.slider("Adoption Share", 0.20, 0.80, 0.50, 0.05, key="cust_ad")
            if st.button("Optimize Custom Scenario"):
                a_obj = archetypes[cust_arch]
                with st.spinner("Running 2-stage CRN optimization..."):
                    best_c, df_c = optimize_policy(
                        a_obj, cust_ad, cust_pol, svc_d_0, svc_m_0, sla_0, costs_0, curves_0[cust_arch],
                        bench_outage=OutageConfig(severity=1.0, start_min=a_obj.default_outage_start_min, duration_min=60.0),
                        n_reps_stage1=4, n_reps_stage2=8, top_k_stage2=4, max_workers=1,
                    )
                if best_c:
                    st.success(
                        f"Optimal {cust_pol}: c_D={best_c.c_digiyatra}, c_M={best_c.c_manual}, "
                        f"c_B={best_c.c_standby}, c_F={best_c.c_hybrid} | Expected Cost={best_c.expected_cost:.2f} | "
                        f"Outage P95={best_c.out_m_wq_p95:.2f} min"
                    )
                else:
                    st.warning("No dual-feasible configuration found in grid.")
                st.dataframe(df_c.head(10), use_container_width=True)

    # =========================================================================
    # TAB 3: OUTAGE STRESS TESTER & DOMINANCE PLAYBOOK
    # =========================================================================
    with tab3:
        st.subheader("Outage Contingency Comparison & Policy Regime-Dominance Playbook")
        t4_out = _load_table("table4_rq3_outage_policies.csv")
        t5_dom = _load_table("table5_policy_dominance_grid.csv")

        if t4_out is not None:
            col_a, col_b = st.columns(2)
            a_sel = col_a.selectbox("Archetype", sorted(t4_out["archetype"].unique()), key="t3_arch")
            ad_sel = col_b.selectbox("Adoption Share", sorted(t4_out["adoption_share"].unique()), key="t3_ad")
            sub4 = t4_out[(t4_out["archetype"] == a_sel) & (np.isclose(t4_out["adoption_share"], ad_sel))]

            fig_out = px.bar(
                sub4,
                x="outage_scenario",
                y="outage_manual_wq_p95_min",
                color="policy_type",
                barmode="group",
                hover_data=["recovery_time_min", "total_cost", "sla_overall_pass"],
                title="Outage-Window Manual 95th-Percentile Wait Across Disruption Scenarios",
            )
            fig_out.add_hline(y=20.0, line_dash="dash", line_color="red", annotation_text="20m Outage SLA")
            st.plotly_chart(fig_out, use_container_width=True)

            st.download_button(
                "Download Outage Stress-Test CSV",
                sub4.to_csv(index=False).encode("utf-8"),
                file_name=f"outage_stress_{a_sel}_{int(ad_sel*100)}.csv",
                mime="text/csv",
            )
        else:
            st.info("Outage stress-test table (`table4_rq3_outage_policies.csv`) will appear after experiments finish.")

        if t5_dom is not None:
            st.markdown("**2D Regime-Dominance Map (Minimum-Cost Policy Meeting Dual SLAs)**")
            col_facet = "standby_idle_cost_per_hr" if "standby_idle_cost_per_hr" in t5_dom.columns else "hybrid_manual_cost_per_hr"
            lbl = "Standby Idle Reserve Cost (units/hr)" if col_facet == "standby_idle_cost_per_hr" else "Hybrid Manual-Mode Cost (units/hr)"
            prem = st.selectbox(lbl, sorted(t5_dom[col_facet].unique()))
            sub5 = t5_dom[np.isclose(t5_dom[col_facet], prem)]
            st.dataframe(sub5, use_container_width=True)

    # =========================================================================
    # TAB 4: TAT GATE CONTROL AGENT (DEPARTURES + ARRIVALS)
    # =========================================================================
    with tab4:
        from plotly.subplots import make_subplots
        from digiyatra.gate_agent import (
            DutyAgentAdvisor,
            ReactiveThresholdController,
            StaticPeakController,
            TerminalGateControlAgent,
        )
        from digiyatra.schedules import (
            apply_schedule_disruption,
            build_empirical_schedule,
            load_schedule_from_df,
            load_tandem_config,
            schedule_to_df,
        )
        from digiyatra.tandem_sim import SecurityOutageConfig, TandemTerminalSimulator

        st.subheader("End-to-End Terminal Gate Control Agent (Entry → Check-In → Security, TAT ≤ 15 min)")
        st.caption(
            "Inspired by Simaiakis & Balakrishnan (2014/2016): rolling-horizon transient Markov control "
            "using both aircraft DEPARTURES (origin kerbside flow) and ARRIVALS (inbound transfers & turnaround delays)."
        )

        col_ag_l, col_ag_r = st.columns([1.05, 2.25], gap="large")
        with col_ag_l:
            ag_arch_name = st.selectbox(
                "Terminal",
                ["medium_amd_ccu", "large_blr_del"],
                format_func=lambda k: archetypes[k].label,
                key="ag_arch",
            )
            ag_arch = archetypes[ag_arch_name]
            ag_tcfg = load_tandem_config(ag_arch_name)
            ag_regime = st.selectbox("Demand Regime", ["peak", "burst"], index=0, key="ag_reg")
            ag_ad_pct = st.slider("DigiYatra Adoption (%)", 20, 80, 30 if ag_arch_name == "medium_amd_ccu" else 50, 5, key="ag_ad")
            ag_tat_tgt = st.slider("Target End-to-End P95 TAT (min)", 10.0, 20.0, float(ag_tcfg.tat_p95_max_min), 0.5, key="ag_tat")

            st.markdown("**Flight Schedule Input (Departures + Arrivals)**")
            base_sched = build_empirical_schedule(ag_arch_name, demand_regime="peak")
            st.download_button(
                "Download Schedule CSV Template",
                schedule_to_df(base_sched).to_csv(index=False).encode("utf-8"),
                file_name=f"flight_schedule_{ag_arch_name}.csv",
                mime="text/csv",
                key="ag_tmpl_dl",
            )
            uploaded_csv = st.file_uploader("Upload Custom Departures/Arrivals CSV (optional)", type=["csv"], key="ag_csv")
            if uploaded_csv is not None:
                try:
                    up_df = pd.read_csv(uploaded_csv)
                    active_sched = load_schedule_from_df(up_df, archetype_name=ag_arch_name, start_hour=ag_arch.start_hour, horizon_minutes=ag_arch.horizon_minutes)
                    st.success(f"Loaded {len(active_sched.departures)} departures & {len(active_sched.arrivals)} arrivals.")
                except Exception as exc:
                    st.error(f"CSV parse error: {exc} — falling back to default empirical schedule.")
                    active_sched = base_sched
            else:
                active_sched = base_sched

            st.markdown("**Inject Live Disruptions**")
            ag_arr_delay = st.slider("Inbound Arrival Delay Shock (min, 05:00–08:00)", 0, 60, 0, 15, key="ag_del")
            ag_extra_fl = st.slider("Add Extra Peak Departure Flights (07:00)", 0, 5, 0, 1, key="ag_xtr")
            ag_sec_down = st.slider("Security X-Ray Lanes Closed (06:00–07:00)", 0, 6, 0, 1, key="ag_secd")
            ag_dy_sev_lbl = st.selectbox("DigiYatra Entry Outage (06:00–07:00)", ["None", "Partial (50%)", "Complete (100%)"], key="ag_dyo")
            ag_dy_sev = {"None": 0.0, "Partial (50%)": 0.5, "Complete (100%)": 1.0}[ag_dy_sev_lbl]

            run_ag_btn = st.button("Run Gate Control Agent Simulation", type="primary", key="ag_run")

        with col_ag_r:
            if run_ag_btn:
                disr_sched = apply_schedule_disruption(
                    active_sched,
                    delay_window=(60.0, 240.0) if ag_arr_delay > 0 else None,
                    delay_min=float(ag_arr_delay),
                    movement_filter="arrival",
                    extra_departures=[(180.0 + i * 5.0, 175) for i in range(ag_extra_fl)] if ag_extra_fl > 0 else None,
                    propagate=True,
                )
                dy_out_cfg = OutageConfig(severity=ag_dy_sev, start_min=ag_arch.default_outage_start_min, duration_min=60.0 if ag_dy_sev > 0 else 0.0)
                sec_out_cfg = SecurityOutageConfig(lanes_down=ag_sec_down, start_min=120.0, duration_min=60.0 if ag_sec_down > 0 else 0.0)

                with st.spinner("Running Simaiakis–Balakrishnan predictive agent inside SimPy tandem DES..."):
                    sim_ag = TandemTerminalSimulator(
                        disr_sched, ag_arch, ag_tcfg, svc_d_0, svc_m_0,
                        adoption_share=ag_ad_pct / 100.0,
                        demand_regime=ag_regime,
                        dy_outage=dy_out_cfg,
                        sec_outage=sec_out_cfg,
                    )
                    agent_ctrl = TerminalGateControlAgent(disr_sched, ag_arch, ag_tcfg, demand_regime=ag_regime, target_tat_p95_min=ag_tat_tgt)
                    res_ag = sim_ag.run(agent_ctrl, n_reps=1, target_tat_p95=ag_tat_tgt)[0]
                    res_st = sim_ag.run(StaticPeakController(ag_tcfg.static_peak_checkin, ag_tcfg.static_peak_security), n_reps=1, target_tat_p95=ag_tat_tgt)[0]
                    res_rx = sim_ag.run(ReactiveThresholdController(ag_tcfg), n_reps=1, target_tat_p95=ag_tat_tgt)[0]

                sav_pct = (res_st.total_staffing_cost - res_ag.total_staffing_cost) / max(1e-9, res_st.total_staffing_cost) * 100.0
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Agent P95 TAT", f"{res_ag.tat_p95_min:.2f} min", delta=f"Target ≤ {ag_tat_tgt:.1f}m", delta_color="normal" if res_ag.tat_p95_min <= ag_tat_tgt else "inverse")
                k2.metric("Mean TAT", f"{res_ag.tat_mean_min:.2f} min", f"Static: {res_st.tat_mean_min:.2f}m")
                k3.metric("Staffing Savings vs. Static", f"{sav_pct:+.1f}%", f"{res_ag.total_staffing_cost:.1f} vs {res_st.total_staffing_cost:.1f}")
                k4.metric("15-min Windows ≤ Target", f"{res_ag.pct_windows_under_15m:.1f}%", f"Reactive: {res_rx.pct_windows_under_15m:.1f}%")

                if disr_sched.propagated_departures_count > 0:
                    st.info(f"Turnaround delay propagation shifted **{disr_sched.propagated_departures_count}** linked outbound departure(s).")

                hrs_1m = 4.0 + np.arange(len(res_ag.open_ck_series)) / 60.0
                hrs_15m = 4.0 + (np.arange(len(res_ag.rolling_tat_p95_15m)) + 0.5) * 15.0 / 60.0
                fig3 = make_subplots(
                    rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                    subplot_titles=(
                        "Departing Origin + Arriving Transfer Passenger Waves",
                        "Open Check-In & Security Lanes (Agent vs. Static Peak)",
                        "End-to-End 15-min Rolling P95 TAT vs. Target",
                    ),
                )
                fig3.add_trace(go.Scatter(x=hrs_1m, y=sim_ag.curves["lam_entry"], name="Origin Pax/min", fill="tozeroy", line=dict(color="#1f77b4")), row=1, col=1)
                fig3.add_trace(go.Scatter(x=hrs_1m, y=sim_ag.curves["lam_arr_transfer_sec"] + sim_ag.curves["lam_arr_transfer_checkin"], name="Transfer Pax/min", fill="tozeroy", line=dict(color="#ff7f0e")), row=1, col=1)
                fig3.add_trace(go.Scatter(x=hrs_1m, y=res_ag.open_ck_series, name="Agent Check-In", line=dict(color="#2ca02c", shape="hv")), row=2, col=1)
                fig3.add_trace(go.Scatter(x=hrs_1m, y=np.full_like(hrs_1m, ag_tcfg.static_peak_checkin), name="Static Check-In", line=dict(color="#2ca02c", dash="dash")), row=2, col=1)
                fig3.add_trace(go.Scatter(x=hrs_1m, y=res_ag.open_sec_series, name="Agent Security", line=dict(color="#9467bd", shape="hv")), row=2, col=1)
                fig3.add_trace(go.Scatter(x=hrs_1m, y=np.full_like(hrs_1m, ag_tcfg.static_peak_security), name="Static Security", line=dict(color="#9467bd", dash="dash")), row=2, col=1)
                fig3.add_trace(go.Scatter(x=hrs_15m, y=res_ag.rolling_tat_p95_15m, name="Agent P95 TAT", mode="lines+markers", line=dict(color="#1f77b4")), row=3, col=1)
                fig3.add_hline(y=ag_tat_tgt, line_dash="dash", line_color="red", annotation_text=f"{ag_tat_tgt:.1f}m SLA", row=3, col=1)
                fig3.update_layout(height=680, margin=dict(l=20, r=20, t=40, b=20), legend=dict(orientation="h", y=-0.08))
                st.plotly_chart(fig3, use_container_width=True)

                dec_df = pd.DataFrame([r.__dict__ for r in res_ag.decision_log])
                st.markdown("**Explainable 15-Minute Gate Opening Schedule & Decision Log**")
                st.dataframe(dec_df[["time_str", "upcoming_dep_flights", "upcoming_arr_flights", "upcoming_transfer_pax", "target_c_ck", "target_c_sec", "pred_tat_p95_no_action", "pred_tat_p95_after_action", "reason"]], use_container_width=True, height=260)
                st.download_button(
                    "Download Gate Control Schedule CSV",
                    dec_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"gate_agent_schedule_{ag_arch_name}_{ag_regime}.csv",
                    mime="text/csv",
                    key="ag_sched_dl",
                )
            else:
                st.info("Click **Run Gate Control Agent Simulation** to run live closed-loop control. Pre-computed benchmark tables appear below.")
                t7_df = _load_table("table7_transient_markov_vs_sipp_des.csv")
                t8_df = _load_table("table8_gate_agent_benchmarks.csv")
                if t8_df is not None:
                    st.markdown("**Pre-Computed Gate Control Agent Benchmarks (`table8_gate_agent_benchmarks.csv`)**")
                    st.dataframe(t8_df, use_container_width=True)
                if t7_df is not None:
                    st.markdown("**Simaiakis–Balakrishnan Transient Markov vs. 15-min SIPP vs. DES (`table7`)**")
                    st.dataframe(t7_df, use_container_width=True)

        st.divider()
        st.markdown("### Ask the Duty Agent (Offline-First + Optional Gemini API)")
        with st.expander("Optional: Add Gemini API Key for Natural-Language Synthesis"):
            gem_key = st.text_input("GEMINI_API_KEY (leave blank for 100% offline deterministic briefings)", type="password", key="ag_gem_key")
        preset_q = st.selectbox(
            "Quick Preset Scenarios",
            [
                "Custom query below",
                "Delay arrivals by 30 min at 06:00 and close 2 security lanes for 60 min",
                "Add 3 extra flights at 18:00 and keep TAT under 14 min",
                "50% DigiYatra outage at 06:00 for 60 min",
            ],
            key="ag_preset",
        )
        default_q = "" if preset_q == "Custom query below" else preset_q
        duty_q = st.text_input("Ask a what-if question (e.g., 'delay arrivals by 30 min at 06:00'):", value=default_q, key="ag_q_text")
        if st.button("Ask Duty Agent", key="ag_ask_btn") and duty_q.strip():
            with st.spinner("Simulating scenario and preparing grounded briefing..."):
                advisor = DutyAgentAdvisor(active_sched, ag_arch, ag_tcfg, svc_d_0, svc_m_0, adoption_share=ag_ad_pct / 100.0)
                ans = advisor.answer_query(duty_q.strip(), gemini_api_key=gem_key or None, n_reps=1)
            src_lbl = "Gemini API (grounded in verified OR outputs)" if ans["used_gemini"] else "Offline Deterministic OR Briefing"
            st.success(f"Response source: **{src_lbl}**")
            st.markdown(ans["briefing"])


if __name__ == "__main__":
    main()
