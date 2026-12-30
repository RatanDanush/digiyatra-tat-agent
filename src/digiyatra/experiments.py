"""Reproducible experiment suite generating Tables 1-6 under empirical AMD T1 & BLR T1 calibration."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import os
import time
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from digiyatra.analytical import mgc_metrics, mmc_metrics, sipp_profile
from digiyatra.arrivals import aggregate_rate_bins, build_arrival_rate_curve
from digiyatra.optimization import extract_pareto_frontier, fixed_budget_optimal_splits, optimize_policy
from digiyatra.params import (
    OutageConfig,
    PolicyConfig,
    PROJECT_ROOT,
    ScenarioConfig,
    ServiceDistConfig,
    load_archetype,
    load_experiments_config,
    load_sla_costs,
)
from digiyatra.simulation import AirportEntrySimulator


TABLES_DIR = PROJECT_ROOT / "results" / "tables"


def run_table1_analytical_vs_des(
    n_reps_stat: int = 15,
    n_reps_sipp: int = 15,
    base_seed: int = 20261001,
) -> pd.DataFrame:
    """Table 1: Analytical-vs-DES accuracy audit (stationary M/M/c, M/G/c + non-stationary SIPP)."""
    arch = load_archetype("medium_amd_ccu")
    svc_d, svc_m, _, sla, costs, _, _ = load_sla_costs()

    rows: List[dict] = []

    # Part A: Stationary audit across rho in {0.50, 0.70, 0.85, 0.92} on Manual c=4 (mean=15s -> cap=16 pax/min)
    c_m = 4
    mu_m = svc_m.effective_rate_per_min  # 4.0 pax/min
    for model_label, dist_name, cv_val in [
        ("Stationary_M/M/c", "exponential", 1.0),
        ("Stationary_M/G/c_Lognormal", "lognormal", 0.45),
    ]:
        svc_test_m = ServiceDistConfig(dist=dist_name, mean_sec=svc_m.mean_sec, cv=cv_val)
        for rho_target in [0.50, 0.70, 0.85, 0.92]:
            lam_m = rho_target * c_m * mu_m
            sc = ScenarioConfig(
                archetype=arch,
                demand_regime="peak",
                adoption_share=0.0,
                service_digiyatra=svc_d,
                service_manual=svc_test_m,
                policy=PolicyConfig("fixed", c_digiyatra=1, c_manual=c_m),
                outage=OutageConfig(severity=0.0),
                sla=sla,
                costs=costs,
                base_seed=base_seed,
            )
            summary = AirportEntrySimulator(sc).run(
                n_reps=n_reps_stat, stationary_rate=lam_m, horizon_override=2500.0
            )
            ana = mmc_metrics(lam_m, mu_m, c_m) if cv_val == 1.0 else mgc_metrics(lam_m, mu_m, cv_val ** 2, c_m)
            des_wq = summary.get("manual_wq_mean")
            des_wq_ci = summary.metrics["manual_wq_mean"][2]
            des_p95 = summary.get("manual_wq_p95")
            rel_err_mean = 100.0 * abs(des_wq - ana.wq_mean) / max(ana.wq_mean, 1e-6)
            rel_err_p95 = (
                100.0 * abs(des_p95 - ana.wq_p95) / ana.wq_p95 if ana.wq_p95 >= 0.05 else float("nan")
            )

            rows.append({
                "audit_part": model_label,
                "archetype": "stationary_c4",
                "regime_or_rho": f"rho={rho_target:.2f}",
                "lam_per_min": lam_m,
                "c_manual": c_m,
                "ana_wq_mean_min": ana.wq_mean,
                "des_wq_mean_min": des_wq,
                "des_wq_mean_ci95": des_wq_ci,
                "rel_err_mean_pct": rel_err_mean,
                "ana_wq_p95_min": ana.wq_p95,
                "des_wq_p95_min": des_p95,
                "rel_err_p95_pct": rel_err_p95,
                "sipp_unstable_intervals": 0,
            })

    # Part B: Non-stationary 15-min SIPP vs DES across Off-peak, Peak, Burst (at 50% adoption)
    for arch_name, c_d_ref, c_m_ref in [
        ("medium_amd_ccu", 2, 3),
        ("large_blr_del", 3, 5),
    ]:
        arch_obj = load_archetype(arch_name)
        p_d = 0.50
        for regime in ["off_peak", "peak", "burst"]:
            rate_1m = build_arrival_rate_curve(arch_obj, regime)
            bins_15m = aggregate_rate_bins(rate_1m, bin_minutes=15) * (1.0 - p_d)
            prof = sipp_profile(bins_15m, mu=svc_m.effective_rate_per_min, cv2=svc_m.effective_cv2, c=c_m_ref)
            n_unstable = int(np.sum(prof["unstable"]))
            lam_stable = prof["lam"][~prof["unstable"]]
            wq_stable = prof["wq_mean"][~prof["unstable"]]
            p95_stable = prof["wq_p95"][~prof["unstable"]]
            ana_mean = float(np.sum(lam_stable * wq_stable) / np.sum(lam_stable)) if np.sum(lam_stable) > 0 else float("inf")
            ana_p95_weighted = (
                float(np.sum(lam_stable * p95_stable) / np.sum(lam_stable)) if n_unstable == 0 else float("inf")
            )

            sc = ScenarioConfig(
                archetype=arch_obj,
                demand_regime=regime,
                adoption_share=p_d,
                service_digiyatra=svc_d,
                service_manual=svc_m,
                policy=PolicyConfig("fixed", c_digiyatra=c_d_ref, c_manual=c_m_ref),
                outage=OutageConfig(severity=0.0),
                sla=sla,
                costs=costs,
                base_seed=base_seed,
            )
            summary = AirportEntrySimulator(sc).run(n_reps=n_reps_sipp)
            des_wq = summary.get("manual_wq_mean")
            des_p95 = summary.get("manual_wq_p95")
            rel_err_mean = 100.0 * abs(des_wq - ana_mean) / des_wq if (np.isfinite(ana_mean) and des_wq >= 0.01) else float("nan")
            rel_err_p95 = (
                100.0 * abs(des_p95 - ana_p95_weighted) / des_p95
                if (np.isfinite(ana_p95_weighted) and des_p95 >= 0.05)
                else float("nan")
            )

            rows.append({
                "audit_part": "NonStationary_SIPP_vs_DES",
                "archetype": arch_name,
                "regime_or_rho": regime,
                "lam_per_min": float(np.max(bins_15m)),
                "c_manual": c_m_ref,
                "ana_wq_mean_min": ana_mean,
                "des_wq_mean_min": des_wq,
                "des_wq_mean_ci95": summary.metrics["manual_wq_mean"][2],
                "rel_err_mean_pct": rel_err_mean,
                "ana_wq_p95_min": ana_p95_weighted,
                "des_wq_p95_min": des_p95,
                "rel_err_p95_pct": rel_err_p95,
                "sipp_unstable_intervals": n_unstable,
            })

    return pd.DataFrame(rows)


def run_table2_rq1_dynamics(n_reps: int = 15, base_seed: int = 20261001) -> pd.DataFrame:
    """Table 2 (RQ1): Effects of demand regime, adoption tier (30/50/80%), and FRR retry bounds (1/4/9%)."""
    svc_d_base, svc_m_base, adoptions, sla, costs, _, _ = load_sla_costs()

    svc_variants = {
        "low_frr_1pct": (
            ServiceDistConfig("biometric_retry", mean_sec=5.0, cv=0.35, retry_prob=0.01, retry_extra_sec=15.0),
            ServiceDistConfig("lognormal", mean_sec=15.0, cv=0.35),
        ),
        "baseline_4pct": (svc_d_base, svc_m_base),
        "stress_glare_9pct": (
            ServiceDistConfig("biometric_retry", mean_sec=6.0, cv=0.55, retry_prob=0.09, retry_extra_sec=30.0),
            ServiceDistConfig("lognormal", mean_sec=18.0, cv=0.55),
        ),
    }

    ref_gates = {
        "medium_amd_ccu": (2, 3),
        "large_blr_del": (3, 5),
    }

    rows: List[dict] = []
    for arch_name, (c_d, c_m) in ref_gates.items():
        arch = load_archetype(arch_name)
        for regime in ["off_peak", "peak", "burst"]:
            for ad_label, p_d in adoptions.items():
                for svc_label, (sd, sm) in svc_variants.items():
                    if regime != "peak" and svc_label != "baseline_4pct":
                        continue
                    sc = ScenarioConfig(
                        archetype=arch,
                        demand_regime=regime,
                        adoption_share=p_d,
                        service_digiyatra=sd,
                        service_manual=sm,
                        policy=PolicyConfig("fixed", c_digiyatra=c_d, c_manual=c_m),
                        outage=OutageConfig(severity=0.0),
                        sla=sla,
                        costs=costs,
                        base_seed=base_seed,
                    )
                    s = AirportEntrySimulator(sc).run(n_reps=n_reps)
                    rows.append({
                        "archetype": arch_name,
                        "demand_regime": regime,
                        "adoption_label": ad_label,
                        "adoption_share": p_d,
                        "service_profile": svc_label,
                        "c_digiyatra": c_d,
                        "c_manual": c_m,
                        "total_arrivals": s.get("total_arrivals"),
                        "total_served": s.get("total_served"),
                        "sys_wq_mean_min": s.get("sys_wq_mean"),
                        "sys_wq_p95_min": s.get("sys_wq_p95"),
                        "dy_wq_mean_min": s.get("dy_wq_mean"),
                        "dy_wq_p95_min": s.get("dy_wq_p95"),
                        "manual_wq_mean_min": s.get("manual_wq_mean"),
                        "manual_wq_p95_min": s.get("manual_wq_p95"),
                        "dy_lq_max": s.get("dy_lq_max"),
                        "manual_lq_max": s.get("manual_lq_max"),
                        "dy_util": s.get("dy_util"),
                        "manual_util": s.get("manual_util"),
                        "total_cost": s.get("total_cost"),
                        "sla_normal_pass": s.sla_normal_pass,
                    })
    return pd.DataFrame(rows)


def run_table3_rq2_optimal(
    n_reps_s1: int = 5,
    n_reps_s2: int = 15,
    n_reps_budget: int = 10,
    base_seed: int = 20261001,
    pool: Optional[ProcessPoolExecutor] = None,
) -> tuple[pd.DataFrame, pd.DataFrame, Dict[tuple[str, float, str], pd.DataFrame]]:
    """Table 3 (RQ2): Dual-SLA optimal allocations across policies + fixed-budget splits."""
    svc_d, svc_m, adoptions, sla, costs, lags, curves = load_sla_costs()

    opt_rows: List[dict] = []
    budget_frames: List[pd.DataFrame] = []
    all_eval_tables: Dict[tuple[str, float, str], pd.DataFrame] = {}

    for arch_name in ["medium_amd_ccu", "large_blr_del"]:
        arch = load_archetype(arch_name)
        sw_curve = curves[arch_name]
        bench_outage = OutageConfig(
            severity=1.0,
            start_min=arch.default_outage_start_min,
            duration_min=60.0,
            detection_lag_min=lags["reroute_detection_min"],
        )

        budgets = [4, 5, 6, 7, 8, 9, 10] if arch_name == "medium_amd_ccu" else [8, 10, 12, 14, 16, 18]

        for ad_label, p_d in adoptions.items():
            print(f"   -> {arch_name} | adoption={ad_label} ({p_d:.0%})")
            bf = fixed_budget_optimal_splits(
                archetype=arch,
                adoption_share=p_d,
                gate_budgets=budgets,
                svc_d=svc_d,
                svc_m=svc_m,
                sla=sla,
                costs=costs,
                n_reps=n_reps_budget,
                base_seed=base_seed,
                pool=pool,
            )
            bf["adoption_label"] = ad_label
            budget_frames.append(bf)

            for pol_type in ["fixed", "standby_backup", "flexible_hybrid"]:
                best, df_all = optimize_policy(
                    archetype=arch,
                    adoption_share=p_d,
                    policy_type=pol_type,
                    svc_d=svc_d,
                    svc_m=svc_m,
                    sla=sla,
                    costs=costs,
                    switching_curve=sw_curve,
                    bench_outage=bench_outage,
                    demand_regime="peak",
                    mob_lag=lags["standby_mobilization_min"],
                    sw_lag=lags["hybrid_switch_min"],
                    n_reps_stage1=n_reps_s1,
                    n_reps_stage2=n_reps_s2,
                    top_k_stage2=5,
                    base_seed=base_seed,
                    pool=pool,
                )
                all_eval_tables[(arch_name, p_d, pol_type)] = df_all
                if best is not None:
                    row = best.__dict__.copy()
                    row["archetype"] = arch_name
                    row["adoption_label"] = ad_label
                    row["adoption_share"] = p_d
                    row["inr_expected_cost_day"] = best.expected_cost * costs.inr_per_cost_unit
                    opt_rows.append(row)
                else:
                    top = df_all.iloc[0].to_dict()
                    top["archetype"] = arch_name
                    top["adoption_label"] = ad_label
                    top["adoption_share"] = p_d
                    top["inr_expected_cost_day"] = top["expected_cost"] * costs.inr_per_cost_unit
                    opt_rows.append(top)

    return pd.DataFrame(opt_rows), pd.concat(budget_frames, ignore_index=True), all_eval_tables


def run_table4_rq3_outages_and_pareto(
    opt_df: pd.DataFrame,
    all_eval_tables: Dict[tuple[str, float, str], pd.DataFrame],
    n_reps: int = 15,
    base_seed: int = 20261001,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Table 4 (RQ3): Stress-test optimal policies across partial, BOM-60m, and CCU-150m crashes + Pareto."""
    svc_d, svc_m, adoptions, sla, costs, lags, curves = load_sla_costs()

    outage_grid = [
        ("normal", 0.0, 0.0),
        ("partial_60", 0.50, 60.0),
        ("complete_30", 1.00, 30.0),
        ("complete_60", 1.00, 60.0),    # BOM Oct 2026 1-hr network shutdown
        ("complete_150", 1.00, 150.0),  # CCU Feb 2026 2.5-hr central-server crash
    ]

    stress_adoptions = [adoptions["high"], adoptions["target_2028"]]  # 0.50 and 0.80
    rows: List[dict] = []
    for arch_name in ["medium_amd_ccu", "large_blr_del"]:
        arch = load_archetype(arch_name)
        sw_curve = curves[arch_name]
        for p_d in stress_adoptions:
            sub_opt = opt_df[(opt_df["archetype"] == arch_name) & (np.isclose(opt_df["adoption_share"], p_d))]
            for _, opt_row in sub_opt.iterrows():
                pol = PolicyConfig(
                    policy_type=str(opt_row["policy_type"]),
                    c_digiyatra=int(opt_row["c_digiyatra"]),
                    c_manual=int(opt_row["c_manual"]),
                    c_standby=int(opt_row["c_standby"]),
                    c_hybrid=int(opt_row["c_hybrid"]),
                    mobilization_lag_min=lags["standby_mobilization_min"],
                    switching_lag_min=lags["hybrid_switch_min"],
                    switching_curve=sw_curve,
                )
                for out_name, sev, dur in outage_grid:
                    out = OutageConfig(
                        severity=sev,
                        start_min=arch.default_outage_start_min,
                        duration_min=dur,
                        detection_lag_min=lags["reroute_detection_min"],
                    )
                    sc = ScenarioConfig(
                        archetype=arch,
                        demand_regime="peak",
                        adoption_share=p_d,
                        service_digiyatra=svc_d,
                        service_manual=svc_m,
                        policy=pol,
                        outage=out,
                        sla=sla,
                        costs=costs,
                        base_seed=base_seed,
                    )
                    s = AirportEntrySimulator(sc).run(n_reps=n_reps)
                    rows.append({
                        "archetype": arch_name,
                        "adoption_share": p_d,
                        "policy_type": pol.policy_type,
                        "c_digiyatra": pol.c_digiyatra,
                        "c_manual": pol.c_manual,
                        "c_standby": pol.c_standby,
                        "c_hybrid": pol.c_hybrid,
                        "outage_scenario": out_name,
                        "severity": sev,
                        "duration_min": dur,
                        "sys_wq_mean_min": s.get("sys_wq_mean"),
                        "sys_wq_p95_min": s.get("sys_wq_p95"),
                        "dy_wq_p95_min": s.get("dy_wq_p95"),
                        "manual_wq_p95_min": s.get("manual_wq_p95"),
                        "outage_manual_wq_mean_min": s.get("outage_manual_wq_mean"),
                        "outage_manual_wq_p95_min": s.get("outage_manual_wq_p95"),
                        "outage_manual_wq_p95_ci95": s.metrics["outage_manual_wq_p95"][2],
                        "recovery_time_min": s.get("recovery_time_min"),
                        "manual_lq_max": s.get("manual_lq_max"),
                        "rerouted_count": s.get("rerouted_count"),
                        "total_cost": s.get("total_cost"),
                        "sla_overall_pass": s.sla_overall_pass,
                    })

    pareto_frames: List[pd.DataFrame] = []
    for (arch_name, p_d, pol_type), df_all in all_eval_tables.items():
        if not any(np.isclose(p_d, sa) for sa in stress_adoptions):
            continue
        pf = extract_pareto_frontier(df_all, cost_col="expected_cost", wait_col="out_m_wq_p95")
        pf["archetype"] = arch_name
        pf["adoption_share"] = p_d
        pareto_frames.append(pf)

    return pd.DataFrame(rows), pd.concat(pareto_frames, ignore_index=True)


def run_table5_dominance_map(
    n_reps_s1: int = 4,
    n_reps_s2: int = 12,
    base_seed: int = 20261001,
    pool: Optional[ProcessPoolExecutor] = None,
) -> pd.DataFrame:
    """Table 5: 2D regime-dominance phase diagram across adoption, outage duration, and standby idle cost."""
    arch = load_archetype("medium_amd_ccu")
    svc_d, svc_m, _, sla, costs, lags, curves = load_sla_costs()
    sw_curve = curves["medium_amd_ccu"]

    adoptions = [0.25, 0.45, 0.65, 0.80]
    durations = [30.0, 60.0, 150.0]
    standby_idle_costs = [0.25, 0.45, 0.65]

    rows: List[dict] = []
    for p_d in adoptions:
        for dur in durations:
            bench_outage = OutageConfig(
                severity=1.0,
                start_min=arch.default_outage_start_min,
                duration_min=dur,
                detection_lag_min=lags["reroute_detection_min"],
            )
            best_fixed, _ = optimize_policy(
                arch, p_d, "fixed", svc_d, svc_m, sla, costs, sw_curve,
                bench_outage=bench_outage, mob_lag=lags["standby_mobilization_min"],
                sw_lag=lags["hybrid_switch_min"], n_reps_stage1=n_reps_s1,
                n_reps_stage2=n_reps_s2, top_k_stage2=5, base_seed=base_seed, pool=pool,
            )
            _, df_sb = optimize_policy(
                arch, p_d, "standby_backup", svc_d, svc_m, sla, costs, sw_curve,
                bench_outage=bench_outage, mob_lag=lags["standby_mobilization_min"],
                sw_lag=lags["hybrid_switch_min"], n_reps_stage1=n_reps_s1,
                n_reps_stage2=n_reps_s2, top_k_stage2=5, base_seed=base_seed, pool=pool,
            )
            best_flex, _ = optimize_policy(
                arch, p_d, "flexible_hybrid", svc_d, svc_m, sla, costs, sw_curve,
                bench_outage=bench_outage, mob_lag=lags["standby_mobilization_min"],
                sw_lag=lags["hybrid_switch_min"], n_reps_stage1=n_reps_s1,
                n_reps_stage2=n_reps_s2, top_k_stage2=5, base_seed=base_seed, pool=pool,
            )
            feas_sb = df_sb[df_sb["dual_sla_pass"] == True].copy()
            c_fix = best_fixed.expected_cost if best_fixed else float("inf")
            c_fl = best_flex.expected_cost if best_flex else float("inf")
            flex_cfg = f"({best_flex.c_digiyatra},{best_flex.c_manual},{best_flex.c_hybrid})" if best_flex else "infeasible"

            for sb_idle_cost in standby_idle_costs:
                d_sb = sb_idle_cost - costs.standby_idle_per_hr
                if not feas_sb.empty:
                    re_norm = feas_sb["norm_cost"] + d_sb * feas_sb["norm_sb_idle_hr"]
                    re_out = feas_sb["out_cost"] + d_sb * feas_sb["out_sb_idle_hr"]
                    re_exp = (1.0 - 0.05) * re_norm + 0.05 * re_out
                    best_idx = re_exp.idxmin()
                    c_sb = float(re_exp.loc[best_idx])
                    r_sb = feas_sb.loc[best_idx]
                    sb_cfg = f"({int(r_sb['c_digiyatra'])},{int(r_sb['c_manual'])},{int(r_sb['c_standby'])})"
                else:
                    c_sb = float("inf")
                    sb_cfg = "infeasible"

                pool_map = {"fixed": c_fix, "standby_backup": c_sb, "flexible_hybrid": c_fl}
                winner = min(pool_map, key=pool_map.get)
                rows.append({
                    "adoption_share": p_d,
                    "outage_duration_min": dur,
                    "standby_idle_cost_per_hr": sb_idle_cost,
                    "hybrid_manual_cost_per_hr": costs.hybrid_manual_mode_per_hr,
                    "fixed_expected_cost": c_fix,
                    "standby_expected_cost": c_sb,
                    "flexible_expected_cost": c_fl,
                    "winning_policy": winner,
                    "winner_cost": pool_map[winner],
                    "savings_vs_fixed_pct": 100.0 * (c_fix - pool_map[winner]) / c_fix if np.isfinite(c_fix) else 0.0,
                    "standby_cfg": sb_cfg,
                    "flexible_cfg": flex_cfg,
                })
    return pd.DataFrame(rows)


def run_table6_sensitivity(
    n_reps_s1: int = 4,
    n_reps_s2: int = 12,
    base_seed: int = 20261001,
    pool: Optional[ProcessPoolExecutor] = None,
) -> pd.DataFrame:
    """Table 6: One-way tornado sensitivity around AMD T1, p_D=0.50, 60-min complete outage."""
    arch = load_archetype("medium_amd_ccu")
    svc_d_0, svc_m_0, _, sla, costs_0, lags_0, curves = load_sla_costs()
    sw_curve = curves["medium_amd_ccu"]
    p_d = 0.50
    bench_outage = OutageConfig(
        severity=1.0,
        start_min=arch.default_outage_start_min,
        duration_min=60.0,
        detection_lag_min=lags_0["reroute_detection_min"],
    )

    sweeps = [
        ("digiyatra_mean_sec", [3.0, 5.0, 9.0]),
        ("manual_mean_sec", [12.0, 15.0, 22.0]),
        ("standby_mob_min", [5.0, 10.0, 15.0]),
        ("hybrid_switch_min", [2.0, 5.0, 10.0]),
        ("standby_idle_cost", [0.15, 0.30, 0.45]),
        ("hybrid_manual_cost", [1.05, 1.15, 1.40]),
    ]

    rows: List[dict] = []
    for param_name, values in sweeps:
        for val in values:
            svc_d = svc_d_0
            svc_m = svc_m_0
            costs = costs_0
            mob_lag = lags_0["standby_mobilization_min"]
            sw_lag = lags_0["hybrid_switch_min"]

            if param_name == "digiyatra_mean_sec":
                svc_d = replace(svc_d_0, mean_sec=val)
            elif param_name == "manual_mean_sec":
                svc_m = replace(svc_m_0, mean_sec=val)
            elif param_name == "standby_mob_min":
                mob_lag = val
            elif param_name == "hybrid_switch_min":
                sw_lag = val
            elif param_name == "standby_idle_cost":
                costs = replace(costs_0, standby_idle_per_hr=val)
            elif param_name == "hybrid_manual_cost":
                costs = replace(costs_0, hybrid_manual_mode_per_hr=val)

            best_sb, _ = optimize_policy(
                arch, p_d, "standby_backup", svc_d, svc_m, sla, costs, sw_curve,
                bench_outage=bench_outage, mob_lag=mob_lag, sw_lag=sw_lag,
                n_reps_stage1=n_reps_s1, n_reps_stage2=n_reps_s2, top_k_stage2=5,
                base_seed=base_seed, pool=pool,
            )
            best_fl, _ = optimize_policy(
                arch, p_d, "flexible_hybrid", svc_d, svc_m, sla, costs, sw_curve,
                bench_outage=bench_outage, mob_lag=mob_lag, sw_lag=sw_lag,
                n_reps_stage1=n_reps_s1, n_reps_stage2=n_reps_s2, top_k_stage2=5,
                base_seed=base_seed, pool=pool,
            )

            rows.append({
                "parameter": param_name,
                "value": val,
                "standby_opt_cost": best_sb.expected_cost if best_sb else float("nan"),
                "standby_c_manual_plus_backup": (best_sb.c_manual + best_sb.c_standby) if best_sb else float("nan"),
                "standby_c_standby": best_sb.c_standby if best_sb else float("nan"),
                "standby_out_p95": best_sb.out_m_wq_p95 if best_sb else float("nan"),
                "flexible_opt_cost": best_fl.expected_cost if best_fl else float("nan"),
                "flexible_c_hybrid": best_fl.c_hybrid if best_fl else float("nan"),
                "flexible_out_p95": best_fl.out_m_wq_p95 if best_fl else float("nan"),
            })
    return pd.DataFrame(rows)


def run_table7_transient_audit(base_seed: int = 20261220) -> pd.DataFrame:
    """Table 7: 15-min SIPP vs. Simaiakis-Balakrishnan Transient Markov vs. SimPy DES."""
    from digiyatra.transient import TransientErlangStation

    _, svc_m, _, _, _, _, _ = load_sla_costs()
    t1_path = TABLES_DIR / "table1_analytical_vs_des_audit.csv"
    t1_df = pd.read_csv(t1_path) if t1_path.exists() else None

    rows: List[dict] = []
    for arch_name, c_m, c_cap in [("medium_amd_ccu", 3, 120), ("large_blr_del", 5, 260)]:
        arch = load_archetype(arch_name)
        for regime in ["off_peak", "peak", "burst"]:
            lam = build_arrival_rate_curve(arch, regime) * 0.50
            bins = aggregate_rate_bins(lam, 15)

            # 15-min SIPP baseline
            t0 = time.perf_counter()
            sipp = sipp_profile(bins, svc_m.effective_rate_per_min, svc_m.effective_cv2, c_m)
            sipp_ms = (time.perf_counter() - t0) * 1000.0
            sipp_stable_mean = float(np.nanmean(sipp["wq_mean"])) if not np.all(np.isnan(sipp["wq_mean"])) else float("nan")
            n_unstable = int(np.sum(sipp["unstable"]))

            # Simaiakis-Balakrishnan inspired Transient Markov
            st = TransientErlangStation(
                mu_per_min=svc_m.effective_rate_per_min,
                erlang_k=5,
                c_cap_pax=c_cap,
                cv2=svc_m.effective_cv2,
            )
            t0 = time.perf_counter()
            tr_res = st.propagate(lam, np.full(len(lam), c_m))
            tr_ms = (time.perf_counter() - t0) * 1000.0
            tr_mean = float(np.dot(lam, tr_res.wq_mean) / max(1e-9, lam.sum()))
            tr_max_lq = float(np.max(tr_res.lq_mean))
            tr_peak_p95 = float(np.max(tr_res.wq_p95))

            # Lookup exact DES mean from Table 1 (identical parameters!)
            des_mean = float("nan")
            des_p95 = float("nan")
            if t1_df is not None:
                sub = t1_df[
                    (t1_df["audit_part"] == "NonStationary_SIPP_vs_DES")
                    & (t1_df["archetype"] == arch_name)
                    & (t1_df["regime_or_rho"] == regime)
                ]
                if not sub.empty:
                    des_mean = float(sub["des_wq_mean_min"].iloc[0])
                    des_p95 = float(sub["des_wq_p95_min"].iloc[0])

            sipp_err = abs(sipp_stable_mean - des_mean) / des_mean * 100.0 if (not np.isnan(des_mean) and des_mean > 0) else float("nan")
            tr_err = abs(tr_mean - des_mean) / des_mean * 100.0 if (not np.isnan(des_mean) and des_mean > 0) else float("nan")

            rows.append({
                "archetype": arch_name,
                "regime": regime,
                "c_manual": c_m,
                "sipp_unstable_bins": n_unstable,
                "des_wq_mean_min": des_mean,
                "des_wq_p95_min": des_p95,
                "sipp_wq_mean_min": sipp_stable_mean,
                "sipp_rel_err_pct": sipp_err,
                "sipp_compute_ms": sipp_ms,
                "transient_wq_mean_min": tr_mean,
                "transient_rel_err_pct": tr_err,
                "transient_max_lq_pax": tr_max_lq,
                "transient_peak_p95_min": tr_peak_p95,
                "transient_compute_ms": tr_ms,
            })
    return pd.DataFrame(rows)


def run_table8_gate_agent_benchmarks(n_reps: int = 3, base_seed: int = 20261220) -> pd.DataFrame:
    """Table 8: Static Peak vs. Reactive Threshold vs. Predictive Gate Control Agent (TAT <= 15m)."""
    from digiyatra.gate_agent import ReactiveThresholdController, StaticPeakController, TerminalGateControlAgent
    from digiyatra.schedules import apply_schedule_disruption, build_empirical_schedule, load_tandem_config
    from digiyatra.tandem_sim import TandemTerminalSimulator

    svc_d, svc_m, _, _, _, _, _ = load_sla_costs()
    rows: List[dict] = []
    saved_blr_traj = False

    scenario_defs = [
        ("normal", "peak", None, 0.0, OutageConfig(severity=0.0, start_min=120.0, duration_min=0.0)),
        ("burst", "burst", None, 0.0, OutageConfig(severity=0.0, start_min=120.0, duration_min=0.0)),
        ("inbound_delay_30m", "peak", (60.0, 240.0), 30.0, OutageConfig(severity=0.0, start_min=120.0, duration_min=0.0)),
        ("digiyatra_outage_60m", "peak", None, 0.0, OutageConfig(severity=1.0, start_min=120.0, duration_min=60.0)),
    ]

    for arch_name, adoption in [("medium_amd_ccu", 0.30), ("large_blr_del", 0.50)]:
        arch = load_archetype(arch_name)
        tcfg = load_tandem_config(arch_name)
        base_sched = build_empirical_schedule(arch_name, demand_regime="peak", seed=base_seed)

        for scen_name, regime, d_win, d_min, dy_out in scenario_defs:
            dy_out_use = replace(dy_out, start_min=arch.default_outage_start_min)
            if d_win is not None and d_min > 0.0:
                sched = apply_schedule_disruption(
                    base_sched, delay_window=d_win, delay_min=d_min, movement_filter="arrival", propagate=True
                )
            else:
                sched = base_sched

            sim = TandemTerminalSimulator(
                sched, arch, tcfg, svc_d, svc_m,
                adoption_share=adoption,
                demand_regime=regime,
                dy_outage=dy_out_use,
                base_seed=base_seed,
            )

            static_cost_ref = None
            for ctrl_name in ["static_peak", "reactive_threshold", "predictive_agent"]:
                if ctrl_name == "static_peak":
                    ctrl = StaticPeakController(tcfg.static_peak_checkin, tcfg.static_peak_security, start_hour=arch.start_hour)
                elif ctrl_name == "reactive_threshold":
                    ctrl = ReactiveThresholdController(tcfg, start_hour=arch.start_hour)
                else:
                    ctrl = TerminalGateControlAgent(sched, arch, tcfg, demand_regime=regime, target_tat_p95_min=tcfg.tat_p95_max_min)

                res_list = sim.run(ctrl, n_reps=n_reps, target_tat_p95=tcfg.tat_p95_max_min)
                tat_m = float(np.mean([r.tat_mean_min for r in res_list]))
                tat_p95 = float(np.mean([r.tat_p95_min for r in res_list]))
                org_p95 = float(np.mean([r.origin_tat_p95_min for r in res_list]))
                tr_p95 = float(np.mean([r.transfer_tat_p95_min for r in res_list]))
                pct_ok = float(np.mean([r.pct_windows_under_15m for r in res_list]))
                ck_hrs = float(np.mean([r.checkin_lane_hours for r in res_list]))
                sec_hrs = float(np.mean([r.security_lane_hours for r in res_list]))
                cost = float(np.mean([r.total_staffing_cost for r in res_list]))
                sw = float(np.mean([r.total_switch_events for r in res_list]))

                if ctrl_name == "static_peak":
                    static_cost_ref = cost
                sav_pct = (static_cost_ref - cost) / max(1e-9, static_cost_ref) * 100.0 if static_cost_ref else 0.0

                rows.append({
                    "archetype": arch_name,
                    "adoption_share": adoption,
                    "scenario": scen_name,
                    "controller": ctrl_name,
                    "propagated_deps": sched.propagated_departures_count,
                    "tat_mean_min": tat_m,
                    "tat_p95_min": tat_p95,
                    "origin_tat_p95_min": org_p95,
                    "transfer_tat_p95_min": tr_p95,
                    "pct_windows_under_15m": pct_ok,
                    "ck_lane_hours": ck_hrs,
                    "sec_lane_hours": sec_hrs,
                    "total_staffing_cost": cost,
                    "inr_cost_day": cost * tcfg.inr_per_cost_unit,
                    "cost_savings_vs_static_pct": sav_pct,
                    "switch_events": sw,
                })

                # Save representative BLR T1 normal trajectory for Figure 9
                if arch_name == "large_blr_del" and scen_name == "normal" and ctrl_name == "predictive_agent" and not saved_blr_traj:
                    r0 = res_list[0]
                    np.savez(
                        TABLES_DIR / "fig9_blr_agent_trajectory.npz",
                        open_ck=r0.open_ck_series,
                        open_sec=r0.open_sec_series,
                        q_ck=r0.q_ck_series,
                        q_sec=r0.q_sec_series,
                        rolling_tat_p95_15m=r0.rolling_tat_p95_15m,
                        static_ck=np.full_like(r0.open_ck_series, tcfg.static_peak_checkin),
                        static_sec=np.full_like(r0.open_sec_series, tcfg.static_peak_security),
                        lam_origin=sim.curves["lam_entry"],
                        lam_transfer=sim.curves["lam_arr_transfer_sec"] + sim.curves["lam_arr_transfer_checkin"],
                    )
                    saved_blr_traj = True
    return pd.DataFrame(rows)


def _eval_layout_table9_cell(args: Tuple[str, float, float, str, int, int]) -> dict:
    """Module-level worker for parallel Table 9 evaluation."""
    from digiyatra.layouts import LayoutTerminalSimulator, load_layout_config
    from digiyatra.schedules import build_empirical_schedule, load_tandem_config

    arch_name, adoption, scale, lid, n_reps, base_seed = args
    svc_d, svc_m, _, _, _, _, _ = load_sla_costs()
    arch = load_archetype(arch_name)
    tcfg = load_tandem_config(arch_name)
    base_sched = build_empirical_schedule(arch_name, demand_regime="peak", seed=base_seed)
    layout = load_layout_config(lid, arch_name)
    sim = LayoutTerminalSimulator(
        base_sched, arch, tcfg, layout, svc_d, svc_m,
        adoption_share=adoption,
        demand_regime="peak",
        demand_scale=scale,
        base_seed=base_seed,
    )
    res_list = sim.run(n_reps=n_reps, capture_traces=False)
    return {
        "archetype": arch_name,
        "adoption_share": adoption,
        "demand_scale": scale,
        "layout_id": lid,
        "layout_name": layout.name,
        "short_label": layout.short_label,
        "n_zones": layout.n_zones,
        "total_served": float(np.mean([r.total_served for r in res_list])),
        "processing_tat_mean_min": float(np.mean([r.processing_tat_mean_min for r in res_list])),
        "processing_tat_p95_min": float(np.mean([r.processing_tat_p95_min for r in res_list])),
        "post_sec_walk_mean_min": float(np.mean([r.post_sec_walk_mean_min for r in res_list])),
        "post_sec_walk_p95_min": float(np.mean([r.post_sec_walk_p95_min for r in res_list])),
        "entry_to_gate_mean_min": float(np.mean([r.entry_to_gate_mean_min for r in res_list])),
        "entry_to_gate_p95_min": float(np.mean([r.entry_to_gate_p95_min for r in res_list])),
        "entry_wq_mean_min": float(np.mean([r.entry_wq_mean_min for r in res_list])),
        "pre_sec_walk_mean_min": float(np.mean([r.pre_sec_walk_mean_min for r in res_list])),
        "ck_wq_mean_min": float(np.mean([r.ck_wq_mean_min for r in res_list])),
        "sec_wq_mean_min": float(np.mean([r.sec_wq_mean_min for r in res_list])),
        "service_mean_min": float(np.mean([r.service_mean_min for r in res_list])),
        "pct_windows_proc_under_15m": float(np.mean([r.pct_windows_proc_under_15m for r in res_list])),
        "pct_windows_e2g_under_20m": float(np.mean([r.pct_windows_e2g_under_20m for r in res_list])),
        "ck_lane_hours": float(np.mean([r.checkin_lane_hours for r in res_list])),
        "sec_lane_hours": float(np.mean([r.security_lane_hours for r in res_list])),
        "total_staffing_cost": float(np.mean([r.total_staffing_cost for r in res_list])),
        "inr_cost_day": float(np.mean([r.total_staffing_cost for r in res_list])) * tcfg.inr_per_cost_unit,
    }


def _eval_layout_cache_cell(args: Tuple[str, int, float, str, int]) -> Tuple[Tuple[str, int, float, str], Dict[str, Any]]:
    """Module-level worker capturing a single layout's metrics + compact timelapse payload."""
    from digiyatra.layout_viz import build_timelapse_payload
    from digiyatra.layouts import LayoutTerminalSimulator, load_layout_config
    from digiyatra.schedules import build_empirical_schedule, load_tandem_config

    arch_name, adoption_pct, scale, lid, base_seed = args
    svc_d, svc_m, _, _, _, _, _ = load_sla_costs()
    arch = load_archetype(arch_name)
    tcfg = load_tandem_config(arch_name)
    base_sched = build_empirical_schedule(arch_name, demand_regime="peak", seed=base_seed)
    layout = load_layout_config(lid, arch_name)
    sim = LayoutTerminalSimulator(
        base_sched, arch, tcfg, layout, svc_d, svc_m,
        adoption_share=adoption_pct / 100.0,
        demand_regime="peak",
        demand_scale=float(scale),
        target_tat_p95_min=15.0,
        base_seed=base_seed,
    )
    res = sim.run(n_reps=1, capture_traces=True)[0]
    payload = build_timelapse_payload(res, layout, window_start_min=90.0, window_end_min=210.0)
    summary = {
        "layout_id": lid,
        "short_label": layout.short_label,
        "name": layout.name,
        "n_zones": layout.n_zones,
        "total_origin_arrivals": res.total_origin_arrivals,
        "total_transfer_arrivals": res.total_transfer_arrivals,
        "total_served": res.total_served,
        "processing_tat_mean": round(res.processing_tat_mean_min, 3),
        "processing_tat_p95": round(res.processing_tat_p95_min, 3),
        "post_sec_walk_mean": round(res.post_sec_walk_mean_min, 3),
        "post_sec_walk_p95": round(res.post_sec_walk_p95_min, 3),
        "entry_to_gate_mean": round(res.entry_to_gate_mean_min, 3),
        "entry_to_gate_p95": round(res.entry_to_gate_p95_min, 3),
        "entry_wq_mean": round(res.entry_wq_mean_min, 3),
        "pre_sec_walk_mean": round(res.pre_sec_walk_mean_min, 3),
        "ck_wq_mean": round(res.ck_wq_mean_min, 3),
        "sec_wq_mean": round(res.sec_wq_mean_min, 3),
        "service_mean": round(res.service_mean_min, 3),
        "pct_proc_ok": round(res.pct_windows_proc_under_15m, 2),
        "pct_e2g_ok": round(res.pct_windows_e2g_under_20m, 2),
        "ck_hrs": round(res.checkin_lane_hours, 2),
        "sec_hrs": round(res.security_lane_hours, 2),
        "cost_units": round(res.total_staffing_cost, 3),
        "inr_cost_day": round(res.inr_cost_day, 1),
    }
    meta = {
        "short_label": layout.short_label,
        "name": layout.name,
        "summary": layout.summary,
        "pros": layout.pros,
        "cons": layout.cons,
    }
    return (arch_name, adoption_pct, scale, lid), {"summary": summary, "payload": payload, "meta": meta}


def run_table9_layout_comparison(n_reps: int = 2, base_seed: int = 20261220) -> pd.DataFrame:
    """Table 9: Parallel 4-layout comparison (L1-L4) x 2 airports x 2 volume scales (1.0x, 1.4x)."""
    from digiyatra.layouts import list_layout_ids

    layout_ids = list_layout_ids()
    jobs = [
        (arch_name, adoption, scale, lid, n_reps, base_seed)
        for arch_name, adoption in [("medium_amd_ccu", 0.30), ("large_blr_del", 0.50)]
        for scale in [1.0, 1.4]
        for lid in layout_ids
    ]
    workers = min(6, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_eval_layout_table9_cell, jobs))

    # Compute L1 baseline deltas deterministically
    l1_map = {
        (r["archetype"], r["demand_scale"]): (r["total_staffing_cost"], r["entry_to_gate_p95_min"])
        for r in rows
        if r["layout_id"] == "L1_centralized_linear"
    }
    for r in rows:
        ref_c, ref_t = l1_map[(r["archetype"], r["demand_scale"])]
        r["cost_vs_l1_pct"] = (r["total_staffing_cost"] - ref_c) / max(1e-9, ref_c) * 100.0
        r["e2g_p95_vs_l1_min"] = r["entry_to_gate_p95_min"] - ref_t
    return pd.DataFrame(rows)


def build_layout_timelapse_cache(
    output_path: Optional[Path] = None,
    base_seed: int = 20261220,
) -> Path:
    """Precompute gzipped Tab 3 timelapse bundles across 0.6x-1.8x passenger volumes."""
    import gzip
    import json
    from digiyatra.layouts import list_layout_ids

    out = output_path or (TABLES_DIR / "layout_timelapse_cache.json.gz")
    layout_ids = list_layout_ids()
    scales = [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8]
    arch_labels = {
        "medium_amd_ccu": "Ahmedabad T1 (75 flights/day)",
        "large_blr_del": "Bengaluru T1 (209 flights/day)",
    }
    jobs = [
        (arch_name, adoption_pct, scale, lid, base_seed)
        for arch_name, adoption_pct in [("medium_amd_ccu", 30), ("large_blr_del", 50)]
        for scale in scales
        for lid in layout_ids
    ]
    workers = min(6, os.cpu_count() or 4)
    print(f"Building layout timelapse cache ({len(jobs)} SimPy runs across {workers} workers)...")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = dict(pool.map(_eval_layout_cache_cell, jobs))

    bundle: Dict[str, Any] = {}
    for arch_name, adoption_pct in [("medium_amd_ccu", 30), ("large_blr_del", 50)]:
        for scale in scales:
            key = f"{arch_name}|{adoption_pct}|{scale:.1f}|15.0"
            summaries = []
            payloads = {}
            meta_by_id = {}
            l1_c = results[(arch_name, adoption_pct, scale, "L1_centralized_linear")]["summary"]["cost_units"]
            l1_t = results[(arch_name, adoption_pct, scale, "L1_centralized_linear")]["summary"]["entry_to_gate_p95"]
            l1_s = results[(arch_name, adoption_pct, scale, "L1_centralized_linear")]["summary"]
            tot_pax = int(l1_s["total_origin_arrivals"] + l1_s["total_transfer_arrivals"])
            for lid in layout_ids:
                item = results[(arch_name, adoption_pct, scale, lid)]
                s = dict(item["summary"])
                s["cost_vs_l1_pct"] = round((s["cost_units"] - l1_c) / max(1e-9, l1_c) * 100.0, 2)
                s["e2g_vs_l1_min"] = round(s["entry_to_gate_p95"] - l1_t, 2)
                s.pop("total_origin_arrivals", None)
                s.pop("total_transfer_arrivals", None)
                summaries.append(s)
                payloads[lid] = item["payload"]
                meta_by_id[lid] = item["meta"]
            bundle[key] = {
                "arch_name": arch_name,
                "arch_label": arch_labels[arch_name],
                "demand_scale": float(scale),
                "total_daily_pax": tot_pax,
                "summaries": summaries,
                "payloads": payloads,
                "meta_by_id": meta_by_id,
            }

    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt", encoding="utf-8") as gz:
        json.dump(bundle, gz, separators=(",", ":"))
    size_kb = out.stat().st_size / 1024.0
    print(f"Saved layout timelapse cache -> {out} ({size_kb:.1f} KB)")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DigiYatra capacity planning experiments")
    parser.add_argument("--quick", action="store_true", help="Run fast smoke configuration with fewer replications")
    parser.add_argument("--tables", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6], help="Tables to run (1..9)")
    parser.add_argument("--build-layout-cache", action="store_true", help="Build precomputed Tab 3 timelapse cache (.json.gz)")
    args = parser.parse_args()
    selected = set(args.tables)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_experiments_config()
    seed = int(cfg["base_seed"])
    reps = cfg["replications"]

    if args.quick:
        r_stat, r_sipp, r_rq1, r_s1, r_s2, r_bud, r_out, r_dom1, r_dom2, r_sens1, r_sens2 = (
            4, 4, 4, 3, 5, 4, 4, 3, 5, 3, 5
        )
        r_t8 = 1
        r_t9 = 1
    else:
        r_stat = int(reps["analytical_audit"])
        r_sipp = int(reps["analytical_audit"])
        r_rq1 = int(reps["rq1_dynamics"])
        r_s1 = int(reps["opt_stage1"])
        r_s2 = int(reps["opt_stage2"])
        r_bud = 10
        r_out = int(reps["rq1_dynamics"])
        r_dom1 = int(reps["dominance_stage1"])
        r_dom2 = int(reps["dominance_stage2"])
        r_sens1 = 4
        r_sens2 = int(reps["sensitivity"])
        r_t8 = 3
        r_t9 = 2

    t0 = time.time()
    workers = min(6, os.cpu_count() or 4)
    if selected & {1, 2, 3, 4, 5, 6}:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            print(f"Using shared ProcessPoolExecutor ({workers} workers)")
            t3_opt = None
            eval_tables = None

            if 1 in selected:
                print("[1/8] Running Table 1: Analytical-vs-DES Audit...")
                t1 = run_table1_analytical_vs_des(n_reps_stat=r_stat, n_reps_sipp=r_sipp, base_seed=seed)
                t1.to_csv(TABLES_DIR / "table1_analytical_vs_des_audit.csv", index=False)

            if 2 in selected:
                print("[2/8] Running Table 2: RQ1 System Dynamics...")
                t2 = run_table2_rq1_dynamics(n_reps=r_rq1, base_seed=seed)
                t2.to_csv(TABLES_DIR / "table2_rq1_dynamics.csv", index=False)

            if 3 in selected:
                print("[3/8] Running Table 3: RQ2 Dual-SLA Optimization & Fixed-Budget Splits...")
                t3_opt, t3_bud, eval_tables = run_table3_rq2_optimal(
                    n_reps_s1=r_s1, n_reps_s2=r_s2, n_reps_budget=r_bud, base_seed=seed, pool=pool
                )
                t3_opt.to_csv(TABLES_DIR / "table3_rq2_optimal_allocations.csv", index=False)
                t3_bud.to_csv(TABLES_DIR / "table3b_fixed_budget_splits.csv", index=False)

            if 4 in selected and t3_opt is not None and eval_tables is not None:
                print("[4/8] Running Table 4: RQ3 Outage Contingency & Pareto Frontiers...")
                t4_out, t4_par = run_table4_rq3_outages_and_pareto(t3_opt, eval_tables, n_reps=r_out, base_seed=seed)
                t4_out.to_csv(TABLES_DIR / "table4_rq3_outage_policies.csv", index=False)
                t4_par.to_csv(TABLES_DIR / "table4b_pareto_frontier.csv", index=False)

            if 5 in selected:
                print("[5/8] Running Table 5: Policy Regime-Dominance Map...")
                t5 = run_table5_dominance_map(n_reps_s1=r_dom1, n_reps_s2=r_dom2, base_seed=seed, pool=pool)
                t5.to_csv(TABLES_DIR / "table5_policy_dominance_grid.csv", index=False)

            if 6 in selected:
                print("[6/8] Running Table 6: Sensitivity Tornado...")
                t6 = run_table6_sensitivity(n_reps_s1=r_sens1, n_reps_s2=r_sens2, base_seed=seed, pool=pool)
                t6.to_csv(TABLES_DIR / "table6_sensitivity.csv", index=False)

    if 7 in selected:
        print("[7/8] Running Table 7: Simaiakis-Balakrishnan Transient Markov vs. SIPP vs. DES...")
        t7 = run_table7_transient_audit(base_seed=seed)
        t7.to_csv(TABLES_DIR / "table7_transient_markov_vs_sipp_des.csv", index=False)

    if 8 in selected:
        print("[8/9] Running Table 8: Gate Control Agent Benchmarks (TAT <= 15m)...")
        t8 = run_table8_gate_agent_benchmarks(n_reps=r_t8, base_seed=seed)
        t8.to_csv(TABLES_DIR / "table8_gate_agent_benchmarks.csv", index=False)

    if 9 in selected:
        print("[9/9] Running Table 9: Terminal Layout Comparison (L1-L4, Entry-to-Gate)...")
        t9 = run_table9_layout_comparison(n_reps=r_t9, base_seed=seed)
        t9.to_csv(TABLES_DIR / "table9_layout_comparison.csv", index=False)

    if args.build_layout_cache:
        build_layout_timelapse_cache(base_seed=seed)

    print(f"Selected experiments {sorted(selected)} complete in {time.time() - t0:.1f}s -> {TABLES_DIR}")


if __name__ == "__main__":
    main()
