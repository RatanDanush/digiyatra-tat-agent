"""Unit & integration tests for FlightSchedule, TandemTerminalSimulator, and Gate Control Agent."""
from __future__ import annotations

from digiyatra.gate_agent import (
    DutyAgentAdvisor,
    StaticPeakController,
    TerminalGateControlAgent,
    parse_duty_query,
)
from digiyatra.params import load_archetype, load_sla_costs
from digiyatra.schedules import (
    apply_schedule_disruption,
    build_empirical_schedule,
    load_schedule_from_df,
    load_tandem_config,
    schedule_to_df,
)
from digiyatra.tandem_sim import TandemTerminalSimulator


def test_flight_schedule_turnaround_propagation_and_csv_roundtrip() -> None:
    sched = build_empirical_schedule("medium_amd_ccu", demand_regime="peak")
    assert len(sched.departures) == 75
    assert len(sched.arrivals) == 75

    # Inject +60 min arrival delay in morning window -> linked outbound departures must shift
    disrupted = apply_schedule_disruption(
        sched,
        delay_window=(0.0, 240.0),
        delay_min=60.0,
        movement_filter="arrival",
        propagate=True,
    )
    assert disrupted.propagated_departures_count > 0

    df = schedule_to_df(disrupted)
    reloaded = load_schedule_from_df(df, archetype_name="medium_amd_ccu")
    assert len(reloaded.departures) == 75
    assert len(reloaded.arrivals) == 75


def test_tandem_sim_conservation_and_agent_tat_compliance_amd() -> None:
    arch = load_archetype("medium_amd_ccu")
    tcfg = load_tandem_config("medium_amd_ccu")
    svc_d, svc_m, _, _, _, _, _ = load_sla_costs()
    sched = build_empirical_schedule("medium_amd_ccu", demand_regime="peak")

    sim = TandemTerminalSimulator(sched, arch, tcfg, svc_d, svc_m, adoption_share=0.30, base_seed=42)
    agent = TerminalGateControlAgent(sched, arch, tcfg, demand_regime="peak", target_tat_p95_min=15.0)
    res_agent = sim.run(agent, n_reps=1, target_tat_p95=15.0)[0]

    # Exact mass conservation
    assert res_agent.total_served + res_agent.in_system_at_end == res_agent.total_origin_arrivals + res_agent.total_transfer_arrivals
    # End-to-end P95 TAT <= 15 min SLA!
    assert res_agent.tat_p95_min <= 15.0, f"AMD Agent P95 TAT {res_agent.tat_p95_min:.2f} exceeded 15.0 min"
    assert len(res_agent.decision_log) > 20

    # Compare vs StaticPeakController: agent must save staffing cost while keeping SLA
    static_ctrl = StaticPeakController(tcfg.static_peak_checkin, tcfg.static_peak_security)
    res_static = sim.run(static_ctrl, n_reps=1, target_tat_p95=15.0)[0]
    assert res_agent.total_staffing_cost < res_static.total_staffing_cost


def test_tandem_sim_agent_tat_compliance_blr() -> None:
    arch = load_archetype("large_blr_del")
    tcfg = load_tandem_config("large_blr_del")
    svc_d, svc_m, _, _, _, _, _ = load_sla_costs()
    sched = build_empirical_schedule("large_blr_del", demand_regime="peak")

    sim = TandemTerminalSimulator(sched, arch, tcfg, svc_d, svc_m, adoption_share=0.50, base_seed=42)
    agent = TerminalGateControlAgent(sched, arch, tcfg, demand_regime="peak", target_tat_p95_min=15.0)
    res_agent = sim.run(agent, n_reps=1, target_tat_p95=15.0)[0]

    assert res_agent.total_served + res_agent.in_system_at_end == res_agent.total_origin_arrivals + res_agent.total_transfer_arrivals
    assert res_agent.tat_p95_min <= 15.0, f"BLR Agent P95 TAT {res_agent.tat_p95_min:.2f} exceeded 15.0 min"

    static_ctrl = StaticPeakController(tcfg.static_peak_checkin, tcfg.static_peak_security)
    res_static = sim.run(static_ctrl, n_reps=1, target_tat_p95=15.0)[0]
    assert res_agent.total_staffing_cost < res_static.total_staffing_cost


def test_duty_agent_advisor_offline_parser_and_briefing() -> None:
    tcfg = load_tandem_config("medium_amd_ccu")
    parsed = parse_duty_query("Delay arrivals by 30 min at 06:00 and close 2 security lanes for 45 min with TAT under 14 min", tcfg, start_hour=4)
    assert parsed["delay_min"] == 30.0
    assert parsed["movement_filter"] == "arrival"
    assert parsed["sec_outage"].lanes_down == 2
    assert parsed["sec_outage"].duration_min == 45.0
    assert parsed["tat_target_min"] == 14.0

    arch = load_archetype("medium_amd_ccu")
    svc_d, svc_m, _, _, _, _, _ = load_sla_costs()
    sched = build_empirical_schedule("medium_amd_ccu", demand_regime="peak")
    advisor = DutyAgentAdvisor(sched, arch, tcfg, svc_d, svc_m, adoption_share=0.30)
    out = advisor.answer_query("Add 2 extra flights at 18:00", gemini_api_key=None, n_reps=1)
    assert out["used_gemini"] is False
    assert "Agent End-to-End P95 TAT" in out["briefing"]
    assert len(out["decision_df"]) > 20
