"""Verification and validation tests for the SimPy discrete-event simulation engine."""
from __future__ import annotations

import numpy as np

from digiyatra.analytical import mgc_metrics, mmc_metrics
from digiyatra.arrivals import build_arrival_rate_curve
from digiyatra.params import (
    OutageConfig,
    PolicyConfig,
    ScenarioConfig,
    ServiceDistConfig,
    SwitchingCurveConfig,
    load_archetype,
)
from digiyatra.simulation import AirportEntrySimulator


def test_stationary_des_matches_erlang_c_and_littles_law() -> None:
    arch = load_archetype("medium_amd_ccu")
    lam_total = 16.0  # pax/min
    p_d = 0.50       # 8.0 pax/min each
    c_d, c_m = 2, 5  # mu_d=6 -> cap=12 (rho=0.667), mu_m=2 -> cap=10 (rho=0.80)

    sc = ScenarioConfig(
        archetype=arch,
        demand_regime="peak",
        adoption_share=p_d,
        service_digiyatra=ServiceDistConfig("exponential", mean_sec=10.0, cv=1.0),
        service_manual=ServiceDistConfig("exponential", mean_sec=30.0, cv=1.0),
        policy=PolicyConfig(policy_type="fixed", c_digiyatra=c_d, c_manual=c_m),
        outage=OutageConfig(severity=0.0),
        base_seed=12345,
    )
    sim = AirportEntrySimulator(sc)
    # Long stationary run (4000 min, 15 reps) for tight steady-state agreement
    summary = sim.run(n_reps=15, stationary_rate=lam_total, horizon_override=4000.0)

    ana_d = mmc_metrics(lam=lam_total * p_d, mu=6.0, c=c_d)
    ana_m = mmc_metrics(lam=lam_total * (1.0 - p_d), mu=2.0, c=c_m)

    sim_wq_d = summary.get("dy_wq_mean")
    sim_wq_m = summary.get("manual_wq_mean")
    rel_err_d = abs(sim_wq_d - ana_d.wq_mean) / ana_d.wq_mean
    rel_err_m = abs(sim_wq_m - ana_m.wq_mean) / ana_m.wq_mean
    assert rel_err_d < 0.06, f"DY Wq rel err {rel_err_d:.3f} (sim={sim_wq_d:.4f}, ana={ana_d.wq_mean:.4f})"
    assert rel_err_m < 0.06, f"Manual Wq rel err {rel_err_m:.3f} (sim={sim_wq_m:.4f}, ana={ana_m.wq_mean:.4f})"

    # Little's Law check: L_q = lam * W_q
    sim_lq_m = summary.get("manual_lq_mean")
    littles_ratio = sim_lq_m / (lam_total * (1.0 - p_d) * sim_wq_m)
    assert 0.96 < littles_ratio < 1.04, f"Little's law ratio={littles_ratio:.4f}"


def test_stationary_des_matches_mgc_allen_cunneen() -> None:
    arch = load_archetype("medium_amd_ccu")
    lam_total = 15.0
    p_d = 0.40  # lam_d=6.0, lam_m=9.0
    c_d, c_m = 2, 6  # rho_d=0.50, rho_m=0.75

    sc = ScenarioConfig(
        archetype=arch,
        demand_regime="peak",
        adoption_share=p_d,
        service_digiyatra=ServiceDistConfig("lognormal", mean_sec=10.0, cv=0.50),
        service_manual=ServiceDistConfig("lognormal", mean_sec=30.0, cv=0.45),
        policy=PolicyConfig(policy_type="fixed", c_digiyatra=c_d, c_manual=c_m),
        outage=OutageConfig(severity=0.0),
        base_seed=9988,
    )
    sim = AirportEntrySimulator(sc)
    summary = sim.run(n_reps=15, stationary_rate=lam_total, horizon_override=4000.0)

    ana_m = mgc_metrics(lam=lam_total * (1.0 - p_d), mu=2.0, cv2=0.45 ** 2, c=c_m)
    sim_wq_m = summary.get("manual_wq_mean")
    rel_err_m = abs(sim_wq_m - ana_m.wq_mean) / ana_m.wq_mean
    assert rel_err_m < 0.08, f"M/G/c rel err {rel_err_m:.3f} (sim={sim_wq_m:.4f}, ana={ana_m.wq_mean:.4f})"


def test_nhpp_thinning_expected_arrivals_and_crn_determinism() -> None:
    arch = load_archetype("medium_amd_ccu")
    expected_total = float(np.sum(build_arrival_rate_curve(arch, "peak")))

    sc = ScenarioConfig(
        archetype=arch,
        demand_regime="peak",
        adoption_share=0.45,
        policy=PolicyConfig(policy_type="fixed", c_digiyatra=3, c_manual=8),
        outage=OutageConfig(severity=0.0),
        base_seed=54321,
    )
    sim1 = AirportEntrySimulator(sc)
    sum1 = sim1.run(n_reps=12)

    emp_total = sum1.get("total_arrivals")
    assert abs(emp_total - expected_total) / expected_total < 0.015

    # CRN determinism check
    sim2 = AirportEntrySimulator(sc)
    sum2 = sim2.run(n_reps=12)
    assert sum1.get("sys_wq_mean") == sum2.get("sys_wq_mean")
    assert sum1.get("total_cost") == sum2.get("total_cost")
    assert sum1.get("manual_wq_p95") == sum2.get("manual_wq_p95")


def test_complete_outage_conservation_and_policy_activation() -> None:
    arch = load_archetype("medium_amd_ccu")
    outage = OutageConfig(severity=1.0, start_min=90.0, duration_min=60.0, detection_lag_min=3.0)

    # Policy 2: Standby backup (high q_on isolates pure outage-triggered mobilization lag)
    sc_sb = ScenarioConfig(
        archetype=arch,
        demand_regime="peak",
        adoption_share=0.45,
        policy=PolicyConfig(
            policy_type="standby_backup",
            c_digiyatra=3,
            c_manual=8,
            c_standby=4,
            mobilization_lag_min=10.0,
            switching_curve=SwitchingCurveConfig(q_on=80, q_off=10, min_hold_min=10.0),
        ),
        outage=outage,
        base_seed=777,
    )
    res_sb = AirportEntrySimulator(sc_sb).run_replication(0)
    assert res_sb.total_served + res_sb.in_system_at_end == res_sb.total_arrivals
    assert res_sb.rerouted_count > 100
    assert res_sb.switch_events >= 1
    # Outage starts t=90, detected t=93, standby mobilized at t=93+10=103
    assert res_sb.active_manual_series[95] == 8
    assert res_sb.active_manual_series[102] == 8
    assert res_sb.active_manual_series[105] == 12
    # Must demobilize later in the day when queue clears
    assert res_sb.active_manual_series[500] == 8

    # Policy 3: Hybrid flexible
    sc_fl = ScenarioConfig(
        archetype=arch,
        demand_regime="peak",
        adoption_share=0.45,
        policy=PolicyConfig(
            policy_type="flexible_hybrid",
            c_digiyatra=2,
            c_manual=8,
            c_hybrid=3,
            switching_lag_min=5.0,
            switching_curve=SwitchingCurveConfig(q_on=80, q_off=10, min_hold_min=10.0),
        ),
        outage=outage,
        base_seed=777,
    )
    res_fl = AirportEntrySimulator(sc_fl).run_replication(0)
    assert res_fl.total_served + res_fl.in_system_at_end == res_fl.total_arrivals
    assert res_fl.rerouted_count > 100
    # After switch lag (t=90+3+5=98), active manual increases from 8 to 11
    assert res_fl.active_manual_series[95] == 8
    assert res_fl.active_manual_series[100] == 11
    # Restores back after outage clears
    assert res_fl.active_manual_series[500] == 8
    assert res_fl.active_dy_series[500] == 5

    # Queue-threshold surge mobilization test without outage
    sc_surge = ScenarioConfig(
        archetype=arch,
        demand_regime="peak",
        adoption_share=0.45,
        policy=PolicyConfig(
            policy_type="standby_backup",
            c_digiyatra=2,
            c_manual=4,
            c_standby=3,
            mobilization_lag_min=10.0,
            switching_curve=SwitchingCurveConfig(q_on=12, q_off=4, min_hold_min=10.0),
        ),
        outage=OutageConfig(severity=0.0),
        base_seed=777,
    )
    res_surge = AirportEntrySimulator(sc_surge).run_replication(0)
    assert np.max(res_surge.active_manual_series) == 7
    assert res_surge.active_manual_series[500] == 4
