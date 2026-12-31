"""Publication-quality figure generator for DigiYatra capacity planning (300 DPI PNG + PDF)."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from digiyatra.arrivals import build_arrival_rate_curve
from digiyatra.params import (
    OutageConfig,
    PolicyConfig,
    PROJECT_ROOT,
    ScenarioConfig,
    load_archetype,
    load_sla_costs,
)
from digiyatra.simulation import AirportEntrySimulator


TABLES_DIR = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"

POLICY_LABELS = {
    "fixed": "Fixed Dedicated",
    "standby_backup": "Standby Manual Backup",
    "flexible_hybrid": "Hybrid / Flexible",
}
POLICY_COLORS = {
    "fixed": "#D62728",
    "standby_backup": "#1F77B4",
    "flexible_hybrid": "#2CA02C",
}


def _configure_style() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.titlesize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })


def _save_fig(fig: plt.Figure, stem: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig1_arrival_waves() -> None:
    """Fig 1: Diurnal arrival rate curves across demand regimes for AMD T1 and BLR T1."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), sharey=False)
    for ax, arch_name, title in zip(
        axes,
        ["medium_amd_ccu", "large_blr_del"],
        ["Ahmedabad Terminal 1 — AMD T1 (95% O&D)", "Bengaluru Terminal 1 — BLR T1 (81% O&D)"],
    ):
        arch = load_archetype(arch_name)
        hours = arch.start_hour + np.arange(int(arch.horizon_minutes)) / 60.0
        for reg, col, ls in [
            ("off_peak", "#7F7F7F", ":"),
            ("peak", "#1F77B4", "-"),
            ("burst", "#D62728", "--"),
        ]:
            rate = build_arrival_rate_curve(arch, reg)
            ax.plot(hours, rate, label=reg.replace("_", "-").title(), color=col, linestyle=ls, linewidth=1.8)

        out_h0 = arch.start_hour + arch.default_outage_start_min / 60.0
        ax.axvspan(out_h0, out_h0 + 1.0, color="#FF7F0E", alpha=0.18, label="60-min Benchmark Outage")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Time of Day (Hours IST)")
        ax.set_ylabel("Kerbside Arrival Rate $\\lambda(t)$ (pax/min)")
        ax.set_xlim(4, 22)
        ax.set_xticks(range(4, 23, 2))
        ax.legend(frameon=True, facecolor="white", framealpha=0.9)

    fig.suptitle("Empirically Calibrated Kerbside Arrival Profiles (04:00–22:00 IST)", fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_fig(fig, "fig1_arrival_waves")


def plot_fig2_analytical_vs_des(t1: pd.DataFrame) -> None:
    """Fig 2: Analytical (M/M/c, M/G/c, SIPP) vs. DES accuracy audit."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))

    ax = axes[0]
    stat = t1[t1["audit_part"].str.startswith("Stationary_")].copy()
    stat["rho_num"] = stat["regime_or_rho"].str.replace("rho=", "").astype(float)
    for part, label, col, marker in [
        ("Stationary_M/M/c", "M/M/c (Exp, CV=1.0)", "#1F77B4", "o"),
        ("Stationary_M/G/c_Lognormal", "M/G/c (Lognormal, CV=0.45)", "#2CA02C", "s"),
    ]:
        sub = stat[stat["audit_part"] == part].sort_values("rho_num")
        ax.plot(sub["rho_num"], sub["ana_wq_mean_min"], linestyle="--", color=col, linewidth=1.6, label=f"{label} Analytical")
        ax.errorbar(
            sub["rho_num"], sub["des_wq_mean_min"], yerr=sub["des_wq_mean_ci95"],
            fmt=marker, color=col, markersize=6, capsize=4, label=f"{label} DES (95% CI)"
        )
    ax.set_title("Stationary Validation: Analytical vs. DES Mean Wait", fontweight="bold")
    ax.set_xlabel("Traffic Intensity ($\\rho$)")
    ax.set_ylabel("Mean Manual Queue Wait (min)")
    ax.legend(fontsize=8, frameon=True, facecolor="white")

    ax = axes[1]
    ns = t1[t1["audit_part"] == "NonStationary_SIPP_vs_DES"].copy()
    ns["label"] = ns["archetype"].map({"medium_amd_ccu": "AMD T1", "large_blr_del": "BLR T1"}) + "\n" + ns["regime_or_rho"].str.replace("_", "-")
    x = np.arange(len(ns))
    w = 0.36
    ana_vals = ns["ana_wq_mean_min"].fillna(0.0).values
    des_vals = ns["des_wq_mean_min"].values
    ax.bar(x - w / 2, ana_vals, width=w, color="#AEC7E8", edgecolor="#1F77B4", label="15-min SIPP (Stable Bins)")
    ax.bar(x + w / 2, des_vals, width=w, color="#FF9896", edgecolor="#D62728", label="SimPy DES (Full Transient)")
    for i, (_, row) in enumerate(ns.iterrows()):
        if row["sipp_unstable_intervals"] > 0:
            ax.text(
                i - w / 2, max(ana_vals[i], des_vals[i]) * 0.90 + 0.04,
                f"{int(row['sipp_unstable_intervals'])} bins\n$\\rho\\geq 1$",
                ha="center", va="bottom", fontsize=7.5, color="#B22222", fontweight="bold"
            )
    ax.set_xticks(x)
    ax.set_xticklabels(ns["label"])
    ax.set_title("Non-Stationary Breakdown: 15-min SIPP vs. DES", fontweight="bold")
    ax.set_ylabel("Mean Manual Wait (min)")
    ax.legend(frameon=True, facecolor="white")

    fig.tight_layout()
    _save_fig(fig, "fig2_analytical_vs_des")


def plot_fig3_optimal_split_adoption(t3_opt: pd.DataFrame, t3_bud: pd.DataFrame) -> None:
    """Fig 3: Optimal gate split across adoption shares and fixed-budget wait curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))

    ax = axes[0]
    sub = t3_opt[(t3_opt["archetype"] == "medium_amd_ccu") & (t3_opt["policy_type"] == "standby_backup")].sort_values("adoption_share")
    x = np.arange(len(sub))
    labels = [f"{int(round(p*100))}% Adoption" for p in sub["adoption_share"]]
    ax.bar(x, sub["c_digiyatra"], label="Dedicated DigiYatra ($c_D$)", color="#2CA02C")
    ax.bar(x, sub["c_manual"], bottom=sub["c_digiyatra"], label="Core Manual ($c_M$)", color="#1F77B4")
    ax.bar(x, sub["c_standby"], bottom=sub["c_digiyatra"] + sub["c_manual"], label="Standby Manual Reserve ($c_B$)", color="#FF7F0E", hatch="//", edgecolor="black", linewidth=0.5)
    for i, (_, r) in enumerate(sub.iterrows()):
        tot = int(r["c_digiyatra"] + r["c_manual"] + r["c_standby"])
        ax.text(i, tot + 0.20, f"({int(r['c_digiyatra'])},{int(r['c_manual'])},{int(r['c_standby'])})", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Number of Gates / Lanes")
    ax.set_title("AMD T1: Dual-SLA Optimal Gate Mix (Standby Policy)", fontweight="bold")
    ax.set_ylim(0, sub[["c_digiyatra", "c_manual", "c_standby"]].sum(axis=1).max() + 2.2)
    ax.legend(frameon=True, facecolor="white")

    ax = axes[1]
    bud_m = t3_bud[t3_bud["archetype"] == "medium_amd_ccu"]
    ad_vals = sorted(bud_m["adoption_share"].unique())
    palette = [("#D62728", "^"), ("#1F77B4", "o"), ("#2CA02C", "s")]
    for p_d, (col, marker) in zip(ad_vals, palette):
        sb = bud_m[np.isclose(bud_m["adoption_share"], p_d)].sort_values("total_gates_C")
        ax.plot(sb["total_gates_C"], sb["sys_wq_p95"], marker=marker, color=col, linewidth=1.8, label=f"Adoption {int(round(p_d*100))}%")
    ax.axhline(5.0, color="#555555", linestyle="--", linewidth=1.1, label="5-min P95 Reference")
    ax.set_title("AMD T1 Fixed-Budget Allocation: System P95 Wait (Normal Ops)", fontweight="bold")
    ax.set_xlabel("Total Fixed Gate Bank Budget ($C = c_D + c_M$)")
    ax.set_ylabel("Optimal System 95th-Pct Wait (min)")
    ax.legend(frameon=True, facecolor="white")

    fig.tight_layout()
    _save_fig(fig, "fig3_optimal_split_adoption")


def plot_fig4_outage_trajectory(t3_opt: pd.DataFrame) -> None:
    """Fig 4: Queue length & active manual capacity trajectory under 60-min complete outage."""
    arch = load_archetype("large_blr_del")
    svc_d, svc_m, adoptions, sla, costs, lags, curves = load_sla_costs()
    sw_curve = curves["large_blr_del"]
    p_target = adoptions["target_2028"]  # 0.80
    outage = OutageConfig(
        severity=1.0,
        start_min=arch.default_outage_start_min,
        duration_min=60.0,
        detection_lag_min=lags["reroute_detection_min"],
    )

    sub = t3_opt[(t3_opt["archetype"] == "large_blr_del") & (np.isclose(t3_opt["adoption_share"], p_target))]
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})

    t_grid = np.arange(int(arch.horizon_minutes))
    t_hours = arch.start_hour + t_grid / 60.0

    for pol_type in ["fixed", "standby_backup", "flexible_hybrid"]:
        row = sub[sub["policy_type"] == pol_type].iloc[0]
        pol = PolicyConfig(
            policy_type=pol_type,
            c_digiyatra=int(row["c_digiyatra"]),
            c_manual=int(row["c_manual"]),
            c_standby=int(row["c_standby"]),
            c_hybrid=int(row["c_hybrid"]),
            mobilization_lag_min=lags["standby_mobilization_min"],
            switching_lag_min=lags["hybrid_switch_min"],
            switching_curve=sw_curve,
        )
        sc = ScenarioConfig(
            archetype=arch,
            demand_regime="peak",
            adoption_share=p_target,
            service_digiyatra=svc_d,
            service_manual=svc_m,
            policy=pol,
            outage=outage,
            sla=sla,
            costs=costs,
            base_seed=20261001,
        )
        summary = AirportEntrySimulator(sc).run(n_reps=12)
        cfg_lbl = f"({pol.c_digiyatra},{pol.c_manual},{pol.c_standby if pol_type=='standby_backup' else pol.c_hybrid})"
        lbl = f"{POLICY_LABELS[pol_type]} {cfg_lbl} | Outage P95={summary.get('outage_manual_wq_p95'):.1f}m"
        axes[0].plot(t_hours, summary.mean_q_manual_series, color=POLICY_COLORS[pol_type], linewidth=1.9, label=lbl)
        axes[1].step(t_hours, summary.mean_active_manual_series, where="post", color=POLICY_COLORS[pol_type], linewidth=1.8, label=POLICY_LABELS[pol_type])

    out_h0 = arch.start_hour + outage.start_min / 60.0
    for ax in axes:
        ax.axvspan(out_h0, out_h0 + 1.0, color="#FF7F0E", alpha=0.16, label="Complete DigiYatra Outage (60 min)" if ax is axes[0] else None)
    axes[0].set_xlim(max(4.0, out_h0 - 1.0), min(22.0, out_h0 + 3.5))
    axes[0].set_ylabel("Manual Queue Length $Q_M(t)$ (pax)")
    axes[0].set_title(f"BLR T1 ({int(round(p_target*100))}% Adoption): Queue Shock & Capacity Response Under 60-Min Complete Outage", fontweight="bold")
    axes[0].legend(frameon=True, facecolor="white", loc="upper right")

    axes[1].set_ylabel("Active Manual Lanes")
    axes[1].set_xlabel("Time of Day (Hours IST)")
    axes[1].set_xlim(max(4.0, out_h0 - 1.0), min(22.0, out_h0 + 3.5))

    fig.tight_layout()
    _save_fig(fig, "fig4_outage_trajectory")


def plot_fig5_pareto_frontier(t4_par: pd.DataFrame) -> None:
    """Fig 5: Cost vs. Outage 95th-Percentile Wait Pareto frontiers."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    p_hi = float(t4_par["adoption_share"].max())
    panels = [
        ("medium_amd_ccu", p_hi, f"AMD T1 ({int(round(p_hi*100))}% Adoption)"),
        ("large_blr_del", p_hi, f"BLR T1 ({int(round(p_hi*100))}% Adoption)"),
    ]
    for ax, (arch_name, p_d, title) in zip(axes, panels):
        sub = t4_par[(t4_par["archetype"] == arch_name) & (np.isclose(t4_par["adoption_share"], p_d))]
        for pol_type in ["fixed", "standby_backup", "flexible_hybrid"]:
            p_sub = sub[sub["policy_type"] == pol_type].sort_values("expected_cost")
            if p_sub.empty:
                continue
            ax.plot(
                p_sub["expected_cost"], p_sub["out_m_wq_p95"],
                marker="o", linewidth=1.9, markersize=5,
                color=POLICY_COLORS[pol_type], label=POLICY_LABELS[pol_type],
            )
        ax.axhline(20.0, color="#555555", linestyle="--", linewidth=1.2, label="Outage SLA Cap (20 min)")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Expected Daily Operating Cost (Normalized Units)")
        ax.set_ylabel("Outage-Window Manual P95 Wait (min)")
        if not sub.empty:
            ax.set_ylim(0, min(60.0, max(35.0, float(sub["out_m_wq_p95"].quantile(0.9)) + 5)))
        ax.legend(frameon=True, facecolor="white")

    fig.suptitle("Cost vs. Outage-Resilience Pareto Frontiers Across Policies", fontweight="bold", y=1.02)
    fig.tight_layout()
    _save_fig(fig, "fig5_pareto_frontier")


def plot_fig6_dominance_map(t5: pd.DataFrame) -> None:
    """Fig 6: 2D regime-dominance phase diagram across adoption, outage duration & standby idle cost."""
    col_facet = "standby_idle_cost_per_hr" if "standby_idle_cost_per_hr" in t5.columns else "hybrid_manual_cost_per_hr"
    facet_vals = sorted(t5[col_facet].unique())
    fig, axes = plt.subplots(1, len(facet_vals), figsize=(4.5 * len(facet_vals), 4.3), sharey=True)
    if len(facet_vals) == 1:
        axes = [axes]

    code_map = {"fixed": 0, "standby_backup": 1, "flexible_hybrid": 2}
    cmap = matplotlib.colors.ListedColormap(["#F4A582", "#92C5DE", "#A6DBA0"])

    for ax, fval in zip(axes, facet_vals):
        sub = t5[np.isclose(t5[col_facet], fval)]
        piv_win = sub.pivot(index="outage_duration_min", columns="adoption_share", values="winning_policy")
        piv_sav = sub.pivot(index="outage_duration_min", columns="adoption_share", values="savings_vs_fixed_pct")
        grid = piv_win.apply(lambda col: col.map(code_map)).values.astype(float)

        ax.imshow(grid, cmap=cmap, vmin=0, vmax=2, aspect="auto", origin="lower")
        ad_vals = piv_win.columns.tolist()
        dur_vals = piv_win.index.tolist()
        ax.set_xticks(range(len(ad_vals)))
        ax.set_xticklabels([f"{int(round(a*100))}%" for a in ad_vals])
        ax.set_yticks(range(len(dur_vals)))
        ax.set_yticklabels([f"{int(d)}m" for d in dur_vals])
        ax.set_xlabel("DigiYatra Adoption Share ($p_D$)")
        if ax is axes[0]:
            ax.set_ylabel("Complete Outage Duration ($D$)")
        lbl_prefix = "Standby Idle Cost" if col_facet == "standby_idle_cost_per_hr" else "Hybrid Manual Cost"
        ax.set_title(f"{lbl_prefix} = {fval:.2f}/hr", fontweight="bold")

        short_lbl = {"fixed": "FIX", "standby_backup": "STBY", "flexible_hybrid": "FLEX"}
        for i in range(len(dur_vals)):
            for j in range(len(ad_vals)):
                w_pol = piv_win.iloc[i, j]
                sav = piv_sav.iloc[i, j]
                ax.text(j, i, f"{short_lbl[w_pol]}\n(-{sav:.1f}%)", ha="center", va="center", fontsize=8, fontweight="bold", color="#111111")
        ax.grid(False)

    fig.suptitle("AMD T1 Regime-Dominance Map: Minimum-Cost Policy Meeting Dual SLAs (% Savings vs. Fixed)", fontweight="bold", y=1.04)
    fig.tight_layout()
    _save_fig(fig, "fig6_policy_dominance_map")


def plot_fig7_sensitivity_tornado(t6: pd.DataFrame) -> None:
    """Fig 7: One-way tornado sensitivity of optimal operating cost."""
    param_labels = {
        "manual_mean_sec": "Manual CISF Time (12–22s)",
        "digiyatra_mean_sec": "DigiYatra Gate Time (3–9s)",
        "standby_idle_cost": "Standby Idle Cost (0.15–0.45/hr)",
        "hybrid_manual_cost": "Hybrid Manual Cost (1.05–1.40/hr)",
        "standby_mob_min": "Standby Mobilization Lag (5–15m)",
        "hybrid_switch_min": "Hybrid Switch Lag (2–10m)",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.4), sharey=False)
    for ax, col_name, title, bar_col in [
        (axes[0], "standby_opt_cost", "Standby Backup: Cost Sensitivity (AMD T1)", "#1F77B4"),
        (axes[1], "flexible_opt_cost", "Hybrid / Flexible: Cost Sensitivity (AMD T1)", "#2CA02C"),
    ]:
        records = []
        for p_key, p_lbl in param_labels.items():
            sub = t6[t6["parameter"] == p_key].sort_values("value")
            if len(sub) < 2:
                continue
            vals = sub[col_name].dropna()
            if vals.empty:
                continue
            mid = float(sub[col_name].iloc[len(sub) // 2])
            lo = float(vals.min())
            hi = float(vals.max())
            records.append({"label": p_lbl, "mid": mid, "lo": lo, "hi": hi, "span": hi - lo})

        rdf = pd.DataFrame(records).sort_values("span", ascending=True)
        y = np.arange(len(rdf))
        for i, (_, r) in enumerate(rdf.iterrows()):
            ax.barh(i, r["hi"] - r["lo"], left=r["lo"], height=0.55, color=bar_col, alpha=0.82, edgecolor="black", linewidth=0.6)
            ax.plot(r["mid"], i, "ko", markersize=4)
        ax.set_yticks(y)
        ax.set_yticklabels(rdf["label"])
        ax.set_xlim(float(rdf["lo"].min()) - 4.0, float(rdf["hi"].max()) + 4.0)
        ax.set_xlabel("Optimal Expected Daily Cost (Units)")
        ax.set_title(title, fontweight="bold")

    fig.tight_layout()
    _save_fig(fig, "fig7_sensitivity_tornado")


def plot_fig8_transient_markov_vs_sipp(t7: pd.DataFrame) -> None:
    """Fig 8: Simaiakis-Balakrishnan Transient Markov vs. 15-min SIPP vs. SimPy DES."""
    from digiyatra.transient import TransientErlangStation
    from digiyatra.analytical import sipp_profile
    from digiyatra.arrivals import aggregate_rate_bins, build_arrival_rate_curve
    from digiyatra.params import load_archetype, load_sla_costs

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Left panel: BLR T1 burst minute-by-minute wait trajectory (SIPP vs. Transient Markov)
    ax = axes[0]
    arch = load_archetype("large_blr_del")
    _, svc_m, _, _, _, _, _ = load_sla_costs()
    lam = build_arrival_rate_curve(arch, "burst") * 0.50
    bins = aggregate_rate_bins(lam, 15)
    sipp = sipp_profile(bins, svc_m.effective_rate_per_min, svc_m.effective_cv2, 5)
    st = TransientErlangStation(svc_m.effective_rate_per_min, erlang_k=5, c_cap_pax=260, cv2=svc_m.effective_cv2)
    tr = st.propagate(lam, np.full(len(lam), 5))

    hrs_1m = 4.0 + np.arange(len(lam)) / 60.0
    hrs_15m = 4.0 + (np.arange(len(bins)) + 0.5) * 15.0 / 60.0
    sipp_plot = np.where(sipp["unstable"], np.nan, sipp["wq_mean"])
    ax.plot(hrs_1m, tr.wq_mean, color="#1f77b4", linewidth=2.0, label="Transient Markov (Queue Carryover)")
    ax.step(hrs_15m, sipp_plot, where="mid", color="#d62728", linestyle="--", linewidth=1.6, label="15-min SIPP (Stable Bins Only)")
    for b_idx, is_un in enumerate(sipp["unstable"]):
        if is_un:
            ax.axvspan(4.0 + b_idx * 0.25, 4.0 + (b_idx + 1) * 0.25, color="#ff9896", alpha=0.35, label="SIPP Saturated (rho >= 1)" if b_idx == int(np.argmax(sipp["unstable"])) else "")
    ax.set_xlabel("Time of Day (Hours IST)")
    ax.set_ylabel("Expected Manual Queue Wait (min)")
    ax.set_title("BLR T1 Burst: Queue Carryover vs. SIPP Gaps", fontweight="bold")
    ax.set_xlim(4.0, 22.0)
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)

    # Right panel: Relative error (%) vs. SimPy DES across Peak & Burst
    ax = axes[1]
    sub = t7[t7["regime"].isin(["peak", "burst"])].copy()
    labels = [f"{'AMD T1' if r.archetype=='medium_amd_ccu' else 'BLR T1'}\n{r.regime.capitalize()}" for _, r in sub.iterrows()]
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, sub["sipp_rel_err_pct"], width=w, color="#d62728", alpha=0.82, edgecolor="black", linewidth=0.5, label="15-min SIPP Error (%)")
    ax.bar(x + w / 2, sub["transient_rel_err_pct"], width=w, color="#2ca02c", alpha=0.85, edgecolor="black", linewidth=0.5, label="Transient Markov Error (%)")
    for i, (_, r) in enumerate(sub.iterrows()):
        ax.text(i - w / 2, r["sipp_rel_err_pct"] + 2.0, f"{r['sipp_rel_err_pct']:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
        ax.text(i + w / 2, r["transient_rel_err_pct"] + 2.0, f"{r['transient_rel_err_pct']:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(105.0, float(sub["sipp_rel_err_pct"].max()) + 15.0))
    ax.set_ylabel("Absolute Relative Error vs. SimPy DES (%)")
    ax.set_title("Analytical Error Audit: SIPP vs. Transient Markov", fontweight="bold")
    ax.legend(loc="upper left", frameon=True, fontsize=8.5)

    fig.suptitle("Simaiakis–Balakrishnan Transient Queueing Fixes SIPP Burst Failure", fontweight="bold", fontsize=12, y=1.01)
    fig.tight_layout()
    _save_fig(fig, "fig8_transient_markov_vs_sipp")


def plot_fig9_gate_agent_tat_control() -> None:
    """Fig 9: 3-Panel BLR T1 Rolling-Horizon Gate Control Agent Dashboard (TAT <= 15m)."""
    traj_path = TABLES_DIR / "fig9_blr_agent_trajectory.npz"
    if not traj_path.exists():
        return
    d = np.load(traj_path)
    hrs_1m = 4.0 + np.arange(len(d["open_ck"])) / 60.0
    hrs_15m = 4.0 + (np.arange(len(d["rolling_tat_p95_15m"])) + 0.5) * 15.0 / 60.0

    fig, axes = plt.subplots(3, 1, figsize=(11.5, 8.2), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.15, 1.0]})

    # Panel 1: Origin + Inbound Transfer passenger arrivals
    ax = axes[0]
    ax.fill_between(hrs_1m, 0, d["lam_origin"], color="#1f77b4", alpha=0.45, label="Departing Origin Pax (Show-Up)")
    ax.fill_between(hrs_1m, d["lam_origin"], d["lam_origin"] + d["lam_transfer"], color="#ff7f0e", alpha=0.72, label="Arriving Transfer Pax (19% BLR T1)")
    ax.set_ylabel("Arrival Rate (pax/min)")
    ax.set_title("BLR T1 (Normal Day): Departing + Arriving Demand Waves", fontweight="bold")
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)

    # Panel 2: Dynamic lane openings vs. Static Peak
    ax = axes[1]
    ax.step(hrs_1m, d["open_ck"], where="post", color="#2ca02c", linewidth=1.9, label="Agent Check-In Counters")
    ax.step(hrs_1m, d["static_ck"], where="post", color="#2ca02c", linestyle="--", alpha=0.55, label="Static Peak Check-In")
    ax.step(hrs_1m, d["open_sec"], where="post", color="#9467bd", linewidth=1.9, label="Agent Security Lanes")
    ax.step(hrs_1m, d["static_sec"], where="post", color="#9467bd", linestyle="--", alpha=0.55, label="Static Peak Security")
    ax.set_ylabel("Open Counters / Lanes")
    ax.set_title("Dynamic Lane Openings (Predictive Agent vs. Static Peak)", fontweight="bold")
    ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=8.2)

    # Panel 3: End-to-End 15-min P95 TAT vs. 15-min SLA line
    ax = axes[2]
    ax.plot(hrs_15m, d["rolling_tat_p95_15m"], color="#1f77b4", marker="o", markersize=3.5, linewidth=1.8, label="End-to-End 15-min P95 TAT")
    ax.axhline(15.0, color="#d62728", linestyle="--", linewidth=1.5, label="15-min TAT Target")
    ax.set_ylabel("P95 TAT (min)")
    ax.set_xlabel("Time of Day (Hours IST)")
    ax.set_title("End-to-End Passenger Turnaround / Transit Time (Entry + Check-In + Walk + Security)", fontweight="bold")
    ax.set_ylim(0, max(18.0, float(np.max(d["rolling_tat_p95_15m"])) + 2.5))
    ax.set_xlim(4.0, 22.0)
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)

    fig.tight_layout()
    _save_fig(fig, "fig9_gate_agent_tat_control")


def plot_fig10_layout_comparison(t9: pd.DataFrame) -> None:
    """Fig 10: Executive-friendly 2x2 figure comparing L1-L4 terminal layouts on AMD T1 & BLR T1."""
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.0))
    fig.suptitle(
        "Terminal Layout Choices: Entry-Gate to Departure-Gate Time vs. Daily Staffing Cost",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    fig.text(
        0.5,
        0.946,
        "1.0x = Normal Peak Weekday (current timetable)    |    1.4x = +40% Passenger Volume Surge (holiday peak / future growth)",
        ha="center",
        fontsize=9.8,
        color="#334155",
    )

    layout_order = [
        "L1_centralized_linear",
        "L2_centralized_travelator",
        "L3_decentralized_dual_pier",
        "L4_distributed_gate_clusters",
    ]
    short_names = {
        "L1_centralized_linear": "L1: Centralized\nLinear",
        "L2_centralized_travelator": "L2: Centralized\n+ Travelators",
        "L3_decentralized_dual_pier": "L3: Dual-Pier\n(K=2, 60/40)",
        "L4_distributed_gate_clusters": "L4: Gate Pods\n(K=4)",
    }
    colors_l = {
        "L1_centralized_linear": "#475569",
        "L2_centralized_travelator": "#2563EB",
        "L3_decentralized_dual_pier": "#D97706",
        "L4_distributed_gate_clusters": "#DC2626",
    }

    for row_idx, (arch_name, left_title, right_title) in enumerate([
        (
            "medium_amd_ccu",
            "AMD T1 (Medium, ~10.5k pax/day): Where Time Goes (1.0x)",
            "AMD T1: Staffing Cost vs. Time (Normal 1.0x → +40% Surge 1.4x)",
        ),
        (
            "large_blr_del",
            "BLR T1 (Large Hub, ~33.6k pax/day): Where Time Goes (1.0x)",
            "BLR T1: Staffing Cost vs. Time (Normal 1.0x → +40% Surge 1.4x)",
        ),
    ]):
        sub1 = t9[(t9["archetype"] == arch_name) & (np.isclose(t9["demand_scale"], 1.0))].copy()
        sub1 = sub1.set_index("layout_id").reindex(layout_order).reset_index()
        x = np.arange(len(layout_order))
        labels = [short_names[lid] for lid in layout_order]

        # Left column: Stacked mean Entry-to-Gate breakdown + walk callouts + P95 markers
        ax = axes[row_idx, 0]
        queue_w = sub1["entry_wq_mean_min"] + sub1["ck_wq_mean_min"] + sub1["sec_wq_mean_min"]
        svc_t = sub1["service_mean_min"]
        pre_w = sub1["pre_sec_walk_mean_min"]
        post_w = sub1["post_sec_walk_mean_min"]

        ax.bar(x, queue_w, color="#F59E0B", label="Queue Waits (Entry+CK+Sec)")
        ax.bar(x, svc_t, bottom=queue_w, color="#64748B", label="Processing Service Time")
        ax.bar(x, pre_w, bottom=queue_w + svc_t, color="#93C5FD", label="Pre-Security Walk")
        ax.bar(x, post_w, bottom=queue_w + svc_t + pre_w, color="#1B365D", label="Post-Security Gate Walk")
        for xi, bot, pw in zip(x, queue_w + svc_t + pre_w, post_w):
            if pw >= 1.2:
                ax.text(xi, bot + pw / 2.0, f"{pw:.1f}m", ha="center", va="center", color="white", fontsize=7.8, fontweight="bold")
            else:
                ax.text(xi, bot + pw + 0.35, f"{pw:.1f}m walk", ha="center", va="bottom", color="#1B365D", fontsize=6.7, fontweight="bold")

        ax.plot(x, sub1["entry_to_gate_p95_min"], "D", color="#C62828", markersize=7.8, label="P95 Entry-to-Gate")
        ax.axhline(20.0, color="#C62828", linestyle="--", linewidth=1.3, label="20-min Entry-to-Gate SLA")
        for xi, p95v in zip(x, sub1["entry_to_gate_p95_min"]):
            ax.annotate(f"P95: {p95v:.1f}m", (xi, p95v), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7.8, fontweight="bold", color="#991B1B")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylabel("Minutes (Entry Gate → Departure Gate)")
        ax.set_ylim(0, max(25.0, float(sub1["entry_to_gate_p95_min"].max()) + 5.0))
        ax.set_title(left_title, fontweight="bold", fontsize=9.8)
        if row_idx == 0:
            ax.legend(loc="upper right", fontsize=7.1, frameon=True, ncol=2)

        # Right column: Cost vs Entry-to-Gate P95 shift (Normal 1.0x -> +40% Surge 1.4x)
        ax = axes[row_idx, 1]
        sub_s = t9[(t9["archetype"] == arch_name) & (np.isclose(t9["demand_scale"], 1.4))].copy()
        sub_s = sub_s.set_index("layout_id").reindex(layout_order).reset_index()

        # Crisp labels with cost-vs-L1 pooling penalties on L3 & L4
        if row_idx == 0:
            t1_labels = {
                "L1_centralized_linear": "L1",
                "L2_centralized_travelator": "L2",
                "L3_decentralized_dual_pier": f"L3 (+{sub1.loc[2, 'cost_vs_l1_pct']:.0f}%)",
                "L4_distributed_gate_clusters": f"L4 (+{sub1.loc[3, 'cost_vs_l1_pct']:.0f}%)",
            }
            t1_offsets = {
                "L1_centralized_linear": (7, -6),
                "L2_centralized_travelator": (-20, -4),
                "L3_decentralized_dual_pier": (-46, -12),
                "L4_distributed_gate_clusters": (-48, -10),
            }
            t2_offsets = {
                "L1_centralized_linear": (7, -3),
                "L2_centralized_travelator": (-16, 9),
                "L3_decentralized_dual_pier": (7, 4),
                "L4_distributed_gate_clusters": (7, -3),
            }
        else:
            t1_labels = {
                "L1_centralized_linear": "L1",
                "L2_centralized_travelator": "L2",
                "L3_decentralized_dual_pier": f"L3 (+{sub1.loc[2, 'cost_vs_l1_pct']:.0f}%)",
                "L4_distributed_gate_clusters": f"L4 (+{sub1.loc[3, 'cost_vs_l1_pct']:.0f}%)",
            }
            t1_offsets = {
                "L1_centralized_linear": (7, -4),
                "L2_centralized_travelator": (-20, 6),
                "L3_decentralized_dual_pier": (-46, -6),
                "L4_distributed_gate_clusters": (-54, -4),
            }
            t2_offsets = {
                "L1_centralized_linear": (7, -4),
                "L2_centralized_travelator": (7, 4),
                "L3_decentralized_dual_pier": (-44, 9),
                "L4_distributed_gate_clusters": (7, -3),
            }

        for i, lid in enumerate(layout_order):
            c1 = sub1.loc[i, "inr_cost_day"] / 1000.0
            t1 = sub1.loc[i, "entry_to_gate_p95_min"]
            c2 = sub_s.loc[i, "inr_cost_day"] / 1000.0
            t2 = sub_s.loc[i, "entry_to_gate_p95_min"]
            col = colors_l[lid]
            tag = lid.split("_")[0]
            ax.annotate("", xy=(t2, c2), xytext=(t1, c1), arrowprops=dict(arrowstyle="->", color=col, lw=1.6, alpha=0.72))
            ax.scatter([t1], [c1], s=84, color=col, edgecolor="white", linewidth=0.9, zorder=4)
            ax.scatter([t2], [c2], s=88, marker="^", color=col, edgecolor="#111827", linewidth=0.7, zorder=4)
            ax.annotate(t1_labels[lid], (t1, c1), xytext=t1_offsets[lid], textcoords="offset points", fontsize=8.0, fontweight="bold", color=col)
            ax.annotate(f"{tag} (1.4x)", (t2, c2), xytext=t2_offsets[lid], textcoords="offset points", fontsize=7.3, color=col)

        ax.axvline(20.0, color="#C62828", linestyle="--", linewidth=1.3, alpha=0.8)
        all_t = pd.concat([sub1["entry_to_gate_p95_min"], sub_s["entry_to_gate_p95_min"]])
        all_c = pd.concat([sub1["inr_cost_day"], sub_s["inr_cost_day"]]) / 1000.0
        ax.set_xlim(max(6.2, float(all_t.min()) - 1.9), float(all_t.max()) + (4.2 if row_idx == 0 else 6.0))
        ax.set_ylim(float(all_c.min()) - (26.0 if row_idx == 0 else 36.0), float(all_c.max()) + (18.0 if row_idx == 0 else 24.0))
        ax.set_xlabel("P95 Entry-to-Departure-Gate Time (min)")
        ax.set_ylabel("Daily Staffing Cost (INR '000/day)")
        ax.set_title(right_title, fontweight="bold", fontsize=9.8)

        # Clean directional helper badge
        ax.text(
            0.025,
            0.035,
            "↙ Faster & Cheaper (Best)",
            transform=ax.transAxes,
            fontsize=8.0,
            fontweight="bold",
            color="#065F46",
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#ECFDF5", edgecolor="#A7F3D0", linewidth=0.9),
        )

        if row_idx == 0:
            shape_handles = [
                Line2D([0], [0], marker="o", color="none", markerfacecolor="#334155", markeredgecolor="white", markersize=8.5, label="Normal Peak (1.0x)"),
                Line2D([0], [0], marker="^", color="none", markerfacecolor="#334155", markeredgecolor="#111827", markersize=8.5, label="+40% Pax Surge (1.4x)"),
                Line2D([0], [0], color="#C62828", linestyle="--", linewidth=1.3, label="20-min SLA"),
            ]
            ax.legend(handles=shape_handles, loc="upper right", fontsize=7.6, frameon=True)

    fig.text(
        0.5,
        0.022,
        "How to read the right panels: Each arrow shows one layout moving from Normal Peak (● 1.0x: ~10.5k AMD / ~33.6k BLR pax/day) to a +40% Surge (▲ 1.4x: ~14.7k AMD / ~46.9k BLR pax/day).\n"
        "The Gate Control Agent adds lanes to keep P95 time under 20 min (arrows climb upward in cost); BLR L4 tilts left because +40% volume unlocks a 2nd entry gate per pod & multi-server pooling.",
        ha="center",
        va="center",
        fontsize=8.4,
        color="#334155",
        linespacing=1.45,
    )

    fig.tight_layout(rect=[0.0, 0.055, 1.0, 0.925], w_pad=2.5, h_pad=2.3)
    _save_fig(fig, "fig10_layout_comparison")


def generate_all_figures() -> None:
    """Load generated CSV tables and render all publication figures (Fig 1-10)."""
    _configure_style()
    t1 = pd.read_csv(TABLES_DIR / "table1_analytical_vs_des_audit.csv")
    t3_opt = pd.read_csv(TABLES_DIR / "table3_rq2_optimal_allocations.csv")
    t3_bud = pd.read_csv(TABLES_DIR / "table3b_fixed_budget_splits.csv")
    t4_par = pd.read_csv(TABLES_DIR / "table4b_pareto_frontier.csv")
    t5 = pd.read_csv(TABLES_DIR / "table5_policy_dominance_grid.csv")
    t6 = pd.read_csv(TABLES_DIR / "table6_sensitivity.csv")

    print("Generating Fig 1: Arrival waves...")
    plot_fig1_arrival_waves()
    print("Generating Fig 2: Analytical vs DES...")
    plot_fig2_analytical_vs_des(t1)
    print("Generating Fig 3: Optimal split vs adoption...")
    plot_fig3_optimal_split_adoption(t3_opt, t3_bud)
    print("Generating Fig 4: Outage trajectories...")
    plot_fig4_outage_trajectory(t3_opt)
    print("Generating Fig 5: Pareto frontiers...")
    plot_fig5_pareto_frontier(t4_par)
    print("Generating Fig 6: Policy dominance map...")
    plot_fig6_dominance_map(t5)
    print("Generating Fig 7: Sensitivity tornado...")
    plot_fig7_sensitivity_tornado(t6)

    t7_path = TABLES_DIR / "table7_transient_markov_vs_sipp_des.csv"
    if t7_path.exists():
        print("Generating Fig 8: Transient Markov vs SIPP vs DES...")
        plot_fig8_transient_markov_vs_sipp(pd.read_csv(t7_path))
    if (TABLES_DIR / "fig9_blr_agent_trajectory.npz").exists():
        print("Generating Fig 9: Gate Control Agent TAT dashboard...")
        plot_fig9_gate_agent_tat_control()

    t9_path = TABLES_DIR / "table9_layout_comparison.csv"
    if t9_path.exists():
        print("Generating Fig 10: Terminal Layout Comparison (L1-L4)...")
        plot_fig10_layout_comparison(pd.read_csv(t9_path))

    print(f"All available figures saved to {FIGURES_DIR}")


if __name__ == "__main__":
    generate_all_figures()
