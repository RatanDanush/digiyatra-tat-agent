"""Two-stage CRN simulation-optimization, fixed-budget splits, and Pareto frontier solver."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import os
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from digiyatra.analytical import analytical_min_gates
from digiyatra.arrivals import build_arrival_rate_curve
from digiyatra.params import (
    ArchetypeConfig,
    CostConfig,
    OutageConfig,
    PolicyConfig,
    SLAConfig,
    ScenarioConfig,
    ServiceDistConfig,
    SwitchingCurveConfig,
)
from digiyatra.simulation import AirportEntrySimulator


@dataclass
class EvaluatedCandidate:
    """Simulation-optimization evaluation record for one gate configuration."""

    policy_type: str
    c_digiyatra: int
    c_manual: int
    c_standby: int
    c_hybrid: int
    total_base_gates: int
    total_provisioned_lanes: int

    # Normal-ops metrics
    norm_cost: float
    norm_cost_ci: float
    norm_dy_wq_mean: float
    norm_dy_wq_p95: float
    norm_m_wq_mean: float
    norm_m_wq_p95: float
    norm_sys_wq_p95: float
    norm_sla_pass: bool

    # Outage-resilience metrics (if benchmark outage evaluated)
    out_cost: float
    out_m_wq_p95: float
    out_m_wq_p95_ci: float
    out_recovery_min: float
    out_sla_pass: bool
    dual_sla_pass: bool

    # Objective score (expected operating cost; equals norm_cost when outage_prob=0)
    expected_cost: float
    outage_prob: float = 0.05

    # Exact hybrid & standby gate-hours for analytical cost-premium reweighting
    norm_hy_dy_hr: float = 0.0
    norm_hy_m_hr: float = 0.0
    out_hy_dy_hr: float = 0.0
    out_hy_m_hr: float = 0.0
    norm_sb_idle_hr: float = 0.0
    out_sb_idle_hr: float = 0.0


def _generate_candidate_policies(
    archetype: ArchetypeConfig,
    policy_type: str,
    c_d_min: int,
    c_m_min: int,
    c_m_out_est: int,
    c_max_bank: int,
    mob_lag: float,
    sw_lag: float,
    switching_curve: SwitchingCurveConfig,
) -> List[PolicyConfig]:
    """Enumerate outage-aware Stage-1 candidate gate tuples bounded by analytical bounds."""
    candidates: List[PolicyConfig] = []

    if policy_type == "fixed":
        d_lo = max(1, c_d_min - 1)
        d_hi = min(c_max_bank - 1, c_d_min + 1)
        m_lo = max(1, c_m_min - 1)
        m_hi = max(c_m_min + 3, min(c_max_bank + archetype.default_standby_max, c_m_out_est + 3))
        for c_d in range(d_lo, d_hi + 1):
            for c_m in range(m_lo, m_hi + 1):
                if c_d + c_m <= c_max_bank + archetype.default_standby_max:
                    candidates.append(
                        PolicyConfig(
                            policy_type="fixed",
                            c_digiyatra=c_d,
                            c_manual=c_m,
                            switching_curve=switching_curve,
                        )
                    )

    elif policy_type == "standby_backup":
        d_lo = max(1, c_d_min - 1)
        d_hi = min(c_max_bank - 1, c_d_min + 1)
        m_lo = max(1, c_m_min - 1)
        m_hi = min(c_max_bank, c_m_min + 1)
        sb_max = max(archetype.default_standby_max + 2, c_m_out_est - m_lo + 2)
        sb_vals = list(range(1, sb_max + 1, 2 if sb_max > 6 else 1))
        if sb_max not in sb_vals:
            sb_vals.append(sb_max)
        for c_d in range(d_lo, d_hi + 1):
            for c_m in range(m_lo, m_hi + 1):
                if c_d + c_m > c_max_bank:
                    continue
                for c_b in sb_vals:
                    candidates.append(
                        PolicyConfig(
                            policy_type="standby_backup",
                            c_digiyatra=c_d,
                            c_manual=c_m,
                            c_standby=c_b,
                            mobilization_lag_min=mob_lag,
                            switching_curve=switching_curve,
                        )
                    )

    elif policy_type == "flexible_hybrid":
        m_lo = max(1, c_m_min - 1)
        m_hi = min(c_max_bank, c_m_min + 1)
        f_max = min(c_max_bank - m_lo, max(archetype.default_hybrid_max + 2, c_m_out_est - m_lo + 3))
        f_vals = list(range(1, f_max + 1, 2 if f_max > 6 else 1))
        if f_max not in f_vals:
            f_vals.append(f_max)
        for c_m in range(m_lo, m_hi + 1):
            for c_f in f_vals:
                d_lo = max(0, c_d_min - 1 - c_f)
                d_hi = max(0, c_d_min + 1 - c_f)
                for c_d in range(d_lo, d_hi + 1):
                    if c_d + c_f >= max(1, c_d_min - 1) and c_d + c_m + c_f <= c_max_bank + 2:
                        candidates.append(
                            PolicyConfig(
                                policy_type="flexible_hybrid",
                                c_digiyatra=c_d,
                                c_manual=c_m,
                                c_hybrid=c_f,
                                switching_lag_min=sw_lag,
                                switching_curve=switching_curve,
                            )
                        )
    else:
        raise ValueError(f"Unknown policy_type: {policy_type}")

    if not candidates:
        candidates.append(
            PolicyConfig(
                policy_type=policy_type,
                c_digiyatra=max(1, c_d_min),
                c_manual=max(1, c_m_min),
                c_standby=1 if policy_type == "standby_backup" else 0,
                c_hybrid=1 if policy_type == "flexible_hybrid" else 0,
                mobilization_lag_min=mob_lag,
                switching_lag_min=sw_lag,
                switching_curve=switching_curve,
            )
        )
    return candidates


def _norm_only_worker(task: Tuple[ScenarioConfig, PolicyConfig, int]) -> Tuple[Tuple[int, int, int, int], dict]:
    base_sc, pol, n_reps = task
    sc_norm = replace(base_sc, policy=pol, outage=OutageConfig(severity=0.0))
    sum_norm = AirportEntrySimulator(sc_norm).run(n_reps=n_reps)
    sla = base_sc.sla
    badly_failing = (
        sum_norm.get("dy_wq_p95") > 1.20 * sla.digiyatra_p95_max_min
        or sum_norm.get("manual_wq_p95") > 1.20 * sla.manual_p95_max_min
    )
    # Approximate normal hybrid & standby gate-hours using mean active manual/dy split across horizon
    horizon_hr = base_sc.archetype.horizon_minutes / 60.0
    extra_m_hr = float(np.mean(np.maximum(0.0, sum_norm.mean_active_manual_series - pol.c_manual))) * horizon_hr
    hy_m_hr = extra_m_hr if pol.c_hybrid > 0 else 0.0
    hy_dy_hr = max(0.0, pol.c_hybrid * horizon_hr - hy_m_hr) if pol.c_hybrid > 0 else 0.0
    sb_act_hr = extra_m_hr if pol.c_standby > 0 else 0.0
    sb_idle_hr = max(0.0, pol.c_standby * horizon_hr - sb_act_hr) if pol.c_standby > 0 else 0.0
    info = {
        "norm_cost": sum_norm.get("total_cost"),
        "norm_cost_ci": sum_norm.metrics["total_cost"][2],
        "norm_dy_wq_mean": sum_norm.get("dy_wq_mean"),
        "norm_dy_wq_p95": sum_norm.get("dy_wq_p95"),
        "norm_m_wq_mean": sum_norm.get("manual_wq_mean"),
        "norm_m_wq_p95": sum_norm.get("manual_wq_p95"),
        "norm_sys_wq_p95": sum_norm.get("sys_wq_p95"),
        "norm_sla_pass": sum_norm.sla_normal_pass,
        "badly_failing": badly_failing,
        "norm_hy_dy_hr": hy_dy_hr,
        "norm_hy_m_hr": hy_m_hr,
        "norm_sb_idle_hr": sb_idle_hr,
    }
    return (pol.c_digiyatra, pol.c_manual, pol.c_standby, pol.c_hybrid), info


def _evaluate_policy_once(
    base_scenario: ScenarioConfig,
    policy: PolicyConfig,
    bench_outage: Optional[OutageConfig],
    n_reps: int,
    outage_prob: float = 0.05,
    skip_outage_if_normal_fails: bool = True,
    precomputed_norm: Optional[dict] = None,
) -> EvaluatedCandidate:
    """Evaluate a candidate under normal operations and optional benchmark outage."""
    if precomputed_norm is None:
        _, norm_info = _norm_only_worker((base_scenario, policy, n_reps))
    else:
        norm_info = precomputed_norm

    norm_pass = bool(norm_info["norm_sla_pass"])
    badly_failing = bool(norm_info["badly_failing"])

    if bench_outage is not None and bench_outage.severity > 0.0 and not (
        skip_outage_if_normal_fails and badly_failing
    ):
        sc_out = replace(base_scenario, policy=policy, outage=bench_outage)
        sum_out = AirportEntrySimulator(sc_out).run(n_reps=n_reps)
        out_cost = sum_out.get("total_cost")
        out_m_p95 = sum_out.get("outage_manual_wq_p95")
        out_m_p95_ci = sum_out.metrics["outage_manual_wq_p95"][2]
        out_rec = sum_out.get("recovery_time_min")
        out_pass = sum_out.sla_outage_pass
        horizon_hr = base_scenario.archetype.horizon_minutes / 60.0
        extra_m_hr = float(np.mean(np.maximum(0.0, sum_out.mean_active_manual_series - policy.c_manual))) * horizon_hr
        out_hy_m_hr = extra_m_hr if policy.c_hybrid > 0 else 0.0
        out_hy_dy_hr = max(0.0, policy.c_hybrid * horizon_hr - out_hy_m_hr) if policy.c_hybrid > 0 else 0.0
        out_sb_act_hr = extra_m_hr if policy.c_standby > 0 else 0.0
        out_sb_idle_hr = max(0.0, policy.c_standby * horizon_hr - out_sb_act_hr) if policy.c_standby > 0 else 0.0
    elif bench_outage is None or bench_outage.severity == 0.0:
        out_cost = float(norm_info["norm_cost"])
        out_m_p95 = float(norm_info["norm_m_wq_p95"])
        out_m_p95_ci = 0.0
        out_rec = 0.0
        out_pass = True
        out_hy_dy_hr = float(norm_info["norm_hy_dy_hr"])
        out_hy_m_hr = float(norm_info["norm_hy_m_hr"])
        out_sb_idle_hr = float(norm_info["norm_sb_idle_hr"])
    else:
        out_cost = float("inf")
        out_m_p95 = float("inf")
        out_m_p95_ci = 0.0
        out_rec = float("inf")
        out_pass = False
        out_hy_dy_hr = 0.0
        out_hy_m_hr = 0.0
        out_sb_idle_hr = 0.0

    norm_cost = float(norm_info["norm_cost"])
    expected_cost = (1.0 - outage_prob) * norm_cost + outage_prob * out_cost

    return EvaluatedCandidate(
        policy_type=policy.policy_type,
        c_digiyatra=policy.c_digiyatra,
        c_manual=policy.c_manual,
        c_standby=policy.c_standby,
        c_hybrid=policy.c_hybrid,
        total_base_gates=policy.total_base_gates,
        total_provisioned_lanes=policy.total_base_gates + policy.c_standby,
        norm_cost=norm_cost,
        norm_cost_ci=float(norm_info["norm_cost_ci"]),
        norm_dy_wq_mean=float(norm_info["norm_dy_wq_mean"]),
        norm_dy_wq_p95=float(norm_info["norm_dy_wq_p95"]),
        norm_m_wq_mean=float(norm_info["norm_m_wq_mean"]),
        norm_m_wq_p95=float(norm_info["norm_m_wq_p95"]),
        norm_sys_wq_p95=float(norm_info["norm_sys_wq_p95"]),
        norm_sla_pass=norm_pass,
        out_cost=out_cost,
        out_m_wq_p95=out_m_p95,
        out_m_wq_p95_ci=out_m_p95_ci,
        out_recovery_min=out_rec,
        out_sla_pass=out_pass,
        dual_sla_pass=bool(norm_pass and out_pass),
        expected_cost=expected_cost,
        outage_prob=outage_prob if (bench_outage and bench_outage.severity > 0) else 0.0,
        norm_hy_dy_hr=float(norm_info["norm_hy_dy_hr"]),
        norm_hy_m_hr=float(norm_info["norm_hy_m_hr"]),
        out_hy_dy_hr=out_hy_dy_hr,
        out_hy_m_hr=out_hy_m_hr,
        norm_sb_idle_hr=float(norm_info["norm_sb_idle_hr"]),
        out_sb_idle_hr=out_sb_idle_hr,
    )


def _eval_worker(
    task: Tuple[ScenarioConfig, PolicyConfig, Optional[OutageConfig], int, float, bool, Optional[dict]]
) -> EvaluatedCandidate:
    base_sc, pol, bench_outage, n_reps, outage_prob, skip_flag, pre_norm = task
    return _evaluate_policy_once(base_sc, pol, bench_outage, n_reps, outage_prob, skip_flag, pre_norm)


def _run_pool_map(fn, tasks: list, max_workers: int, pool: Optional[ProcessPoolExecutor] = None) -> list:
    if pool is not None:
        return list(pool.map(fn, tasks))
    if max_workers <= 1 or len(tasks) <= 3:
        return [fn(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=max_workers) as own_pool:
        return list(own_pool.map(fn, tasks))


def optimize_policy(
    archetype: ArchetypeConfig,
    adoption_share: float,
    policy_type: str,
    svc_d: ServiceDistConfig,
    svc_m: ServiceDistConfig,
    sla: SLAConfig,
    costs: CostConfig,
    switching_curve: SwitchingCurveConfig,
    bench_outage: Optional[OutageConfig] = None,
    demand_regime: str = "peak",
    mob_lag: float = 10.0,
    sw_lag: float = 5.0,
    n_reps_stage1: int = 12,
    n_reps_stage2: int = 35,
    top_k_stage2: int = 10,
    outage_prob: float = 0.05,
    base_seed: int = 20261001,
    max_workers: Optional[int] = None,
    pool: Optional[ProcessPoolExecutor] = None,
) -> Tuple[Optional[EvaluatedCandidate], pd.DataFrame]:
    """Two-stage CRN discrete simulation-optimization with normal-ops pre-screen and +/-1 neighbor search."""
    workers = max_workers if max_workers is not None else min(6, os.cpu_count() or 4)
    rate_curve = build_arrival_rate_curve(archetype, demand_regime)
    lam_peak = float(np.max(rate_curve))
    c_d_min, c_m_min = analytical_min_gates(
        lam_peak=lam_peak,
        adoption_share=adoption_share,
        mu_d=svc_d.effective_rate_per_min,
        mu_m=svc_m.effective_rate_per_min,
        cv2_d=svc_d.effective_cv2,
        cv2_m=svc_m.effective_cv2,
        sla=sla,
        c_max=archetype.gate_capacity_max + archetype.default_standby_max + 4,
    )
    c_m_out_est = int(np.ceil(lam_peak / svc_m.effective_rate_per_min))

    candidates = _generate_candidate_policies(
        archetype=archetype,
        policy_type=policy_type,
        c_d_min=c_d_min,
        c_m_min=c_m_min,
        c_m_out_est=c_m_out_est,
        c_max_bank=archetype.gate_capacity_max,
        mob_lag=mob_lag,
        sw_lag=sw_lag,
        switching_curve=switching_curve,
    )

    base_sc = ScenarioConfig(
        archetype=archetype,
        demand_regime=demand_regime,
        adoption_share=adoption_share,
        service_digiyatra=svc_d,
        service_manual=svc_m,
        policy=candidates[0],
        outage=OutageConfig(severity=0.0),
        sla=sla,
        costs=costs,
        base_seed=base_seed,
    )

    # Pre-screen normal operations efficiently:
    # For standby_backup, evaluate normal ops once per unique (c_d, c_m) with representative c_b=1
    # (and add standby idle cost analytically for each c_b when skipping outage or checking normal pass!)
    # Only run exact normal + outage for surviving candidates!
    norm_cache: Dict[Tuple[int, int, int, int], dict] = {}
    if policy_type == "standby_backup":
        unique_dm = sorted({(p.c_digiyatra, p.c_manual) for p in candidates})
        rep_pols = [
            PolicyConfig(
                policy_type="standby_backup",
                c_digiyatra=cd,
                c_manual=cm,
                c_standby=1,
                mobilization_lag_min=mob_lag,
                switching_curve=switching_curve,
            )
            for cd, cm in unique_dm
        ]
        rep_res = _run_pool_map(_norm_only_worker, [(base_sc, p, n_reps_stage1) for p in rep_pols], workers, pool=pool)
        rep_by_dm = {(k[0], k[1]): info for k, info in rep_res}
        horizon_hr = archetype.horizon_minutes / 60.0
        for p in candidates:
            base_info = rep_by_dm[(p.c_digiyatra, p.c_manual)].copy()
            # Adjust cost for additional standby_idle hours over representative c_b=1
            extra_idle = (p.c_standby - 1) * horizon_hr
            base_info["norm_cost"] = base_info["norm_cost"] + extra_idle * costs.standby_idle_per_hr
            base_info["norm_sb_idle_hr"] = base_info["norm_sb_idle_hr"] + extra_idle
            norm_cache[(p.c_digiyatra, p.c_manual, p.c_standby, 0)] = base_info

    # Stage 1 screening (runs outage only on candidates passing normal screening)
    s1_tasks = [
        (
            base_sc,
            pol,
            bench_outage,
            n_reps_stage1,
            outage_prob,
            True,
            norm_cache.get((pol.c_digiyatra, pol.c_manual, pol.c_standby, pol.c_hybrid)),
        )
        for pol in candidates
    ]
    stage1_results: List[EvaluatedCandidate] = _run_pool_map(_eval_worker, s1_tasks, workers, pool=pool)

    def rank_key(ev: EvaluatedCandidate) -> Tuple[int, float, float]:
        if ev.dual_sla_pass:
            return (0, ev.expected_cost, ev.out_m_wq_p95)
        penalty = (
            max(0.0, ev.norm_dy_wq_p95 - sla.digiyatra_p95_max_min)
            + max(0.0, ev.norm_m_wq_p95 - sla.manual_p95_max_min)
            + max(0.0, (ev.out_m_wq_p95 if np.isfinite(ev.out_m_wq_p95) else 999.0) - sla.outage_manual_p95_max_min)
        )
        return (1, penalty, ev.norm_cost)

    stage1_sorted = sorted(stage1_results, key=rank_key)
    shortlist = stage1_sorted[: min(top_k_stage2, len(stage1_sorted))]

    # Add +/-1 integer neighbors for c_standby / c_hybrid around top 3 Stage-1 hits (keeping >= 1)
    s2_keys_seen = set()
    s2_policies: List[PolicyConfig] = []

    def add_pol(cd: int, cm: int, cb: int, cf: int) -> None:
        if policy_type == "standby_backup" and cb < 1:
            return
        if policy_type == "flexible_hybrid" and cf < 1:
            return
        key = (cd, cm, cb, cf)
        if key in s2_keys_seen or cd < 0 or cm < 1 or cb < 0 or cf < 0:
            return
        s2_keys_seen.add(key)
        s2_policies.append(
            PolicyConfig(
                policy_type=policy_type,
                c_digiyatra=cd,
                c_manual=cm,
                c_standby=cb,
                c_hybrid=cf,
                mobilization_lag_min=mob_lag,
                switching_lag_min=sw_lag,
                switching_curve=switching_curve,
            )
        )

    for idx, ev in enumerate(shortlist):
        add_pol(ev.c_digiyatra, ev.c_manual, ev.c_standby, ev.c_hybrid)
        if idx < 3:
            if policy_type == "standby_backup":
                add_pol(ev.c_digiyatra, ev.c_manual, ev.c_standby - 1, 0)
                add_pol(ev.c_digiyatra, ev.c_manual, ev.c_standby + 1, 0)
            elif policy_type == "flexible_hybrid":
                add_pol(ev.c_digiyatra, ev.c_manual, 0, ev.c_hybrid - 1)
                add_pol(ev.c_digiyatra, ev.c_manual, 0, ev.c_hybrid + 1)

    s2_tasks = [
        (base_sc, pol, bench_outage, n_reps_stage2, outage_prob, False, None)
        for pol in s2_policies
    ]
    stage2_results: List[EvaluatedCandidate] = _run_pool_map(_eval_worker, s2_tasks, workers, pool=pool)

    final_records: Dict[Tuple[int, int, int, int], EvaluatedCandidate] = {
        (e.c_digiyatra, e.c_manual, e.c_standby, e.c_hybrid): e for e in stage1_results
    }
    for refined in stage2_results:
        final_records[(refined.c_digiyatra, refined.c_manual, refined.c_standby, refined.c_hybrid)] = refined

    all_evals = list(final_records.values())
    feasible = [e for e in all_evals if e.dual_sla_pass]
    best = min(feasible, key=lambda e: (e.expected_cost, e.out_m_wq_p95)) if feasible else None

    df = pd.DataFrame([e.__dict__ for e in all_evals])
    df = df.sort_values(
        by=["dual_sla_pass", "expected_cost", "norm_sys_wq_p95"],
        ascending=[False, True, True],
    ).reset_index(drop=True)
    return best, df


def _budget_worker(task: Tuple[ScenarioConfig, int, int, int]) -> dict:
    sc, cap, c_d, n_reps = task
    c_m = cap - c_d
    pol = PolicyConfig(policy_type="fixed", c_digiyatra=c_d, c_manual=c_m)
    sc_run = replace(sc, policy=pol)
    summary = AirportEntrySimulator(sc_run).run(n_reps=n_reps)
    return {
        "archetype": sc.archetype.name,
        "adoption_share": sc.adoption_share,
        "total_gates_C": cap,
        "c_digiyatra": c_d,
        "c_manual": c_m,
        "dy_share_gates": c_d / cap,
        "sys_wq_mean": summary.get("sys_wq_mean"),
        "sys_wq_p95": summary.get("sys_wq_p95"),
        "dy_wq_p95": summary.get("dy_wq_p95"),
        "manual_wq_p95": summary.get("manual_wq_p95"),
        "dy_util": summary.get("dy_util"),
        "manual_util": summary.get("manual_util"),
        "total_cost": summary.get("total_cost"),
        "sla_normal_pass": summary.sla_normal_pass,
    }


def fixed_budget_optimal_splits(
    archetype: ArchetypeConfig,
    adoption_share: float,
    gate_budgets: List[int],
    svc_d: ServiceDistConfig,
    svc_m: ServiceDistConfig,
    sla: SLAConfig,
    costs: CostConfig,
    demand_regime: str = "peak",
    n_reps: int = 20,
    base_seed: int = 20261001,
    max_workers: Optional[int] = None,
    pool: Optional[ProcessPoolExecutor] = None,
) -> pd.DataFrame:
    """For each fixed total gate budget C, find the optimal (c_D, c_M) split minimizing system P95 wait."""
    workers = max_workers if max_workers is not None else min(6, os.cpu_count() or 4)
    rate_curve = build_arrival_rate_curve(archetype, demand_regime)
    lam_peak = float(np.max(rate_curve))
    c_d_min, c_m_min = analytical_min_gates(
        lam_peak=lam_peak,
        adoption_share=adoption_share,
        mu_d=svc_d.effective_rate_per_min,
        mu_m=svc_m.effective_rate_per_min,
        cv2_d=svc_d.effective_cv2,
        cv2_m=svc_m.effective_cv2,
        sla=sla,
        c_max=max(gate_budgets) + 4,
    )

    base_sc = ScenarioConfig(
        archetype=archetype,
        demand_regime=demand_regime,
        adoption_share=adoption_share,
        service_digiyatra=svc_d,
        service_manual=svc_m,
        policy=PolicyConfig("fixed", c_digiyatra=1, c_manual=1),
        outage=OutageConfig(severity=0.0),
        sla=sla,
        costs=costs,
        base_seed=base_seed,
    )

    ratio_d = c_d_min / max(1, c_d_min + c_m_min)
    tasks: List[Tuple[ScenarioConfig, int, int, int]] = []
    for cap in gate_budgets:
        center = max(1, min(cap - 1, round(cap * ratio_d)))
        d_lo = max(1, center - 2)
        d_hi = min(cap - 1, center + 3)
        for c_d in range(d_lo, d_hi + 1):
            tasks.append((base_sc, cap, c_d, n_reps))

    all_rows = _run_pool_map(_budget_worker, tasks, workers, pool=pool)

    best_by_cap: Dict[int, dict] = {}
    for row in all_rows:
        cap = int(row["total_gates_C"])
        prev = best_by_cap.get(cap)
        if prev is None or (row["sla_normal_pass"], -row["sys_wq_p95"], -row["total_cost"]) > (
            prev["sla_normal_pass"],
            -prev["sys_wq_p95"],
            -prev["total_cost"],
        ):
            best_by_cap[cap] = row

    return pd.DataFrame([best_by_cap[c] for c in sorted(best_by_cap.keys())])


def extract_pareto_frontier(
    df: pd.DataFrame,
    cost_col: str = "expected_cost",
    wait_col: str = "out_m_wq_p95",
) -> pd.DataFrame:
    """Filter non-dominated configurations in (cost, wait) space."""
    valid = df[np.isfinite(df[cost_col]) & np.isfinite(df[wait_col])].copy()
    valid = valid.sort_values(by=[cost_col, wait_col], ascending=[True, True])
    pareto_rows = []
    best_wait = float("inf")
    for _, row in valid.iterrows():
        if row[wait_col] < best_wait - 1e-9:
            pareto_rows.append(row)
            best_wait = float(row[wait_col])
    return pd.DataFrame(pareto_rows).reset_index(drop=True)
