"""Unit tests for spatial terminal layouts (L1-L4) and HTML5 canvas timelapse player."""
from __future__ import annotations

from digiyatra.layout_viz import build_timelapse_payload, render_layout_timelapse_html
from digiyatra.layouts import (
    LayoutTerminalSimulator,
    compute_post_security_walk_min,
    list_layout_ids,
    load_layout_config,
)
from digiyatra.params import load_archetype, load_sla_costs
from digiyatra.schedules import build_empirical_schedule, load_tandem_config


def test_load_all_four_layouts() -> None:
    lids = list_layout_ids()
    assert lids == [
        "L1_centralized_linear",
        "L2_centralized_travelator",
        "L3_decentralized_dual_pier",
        "L4_distributed_gate_clusters",
    ]
    for arch in ("medium_amd_ccu", "large_blr_del"):
        for lid in lids:
            cfg = load_layout_config(lid, arch)
            assert abs(sum(cfg.zone_shares) - 1.0) < 1e-6
            assert cfg.post_sec_walk_max_m >= cfg.post_sec_walk_min_m > 0.0


def test_travelator_walk_reduction() -> None:
    l1 = load_layout_config("L1_centralized_linear", "large_blr_del")
    l2 = load_layout_config("L2_centralized_travelator", "large_blr_del")

    # Below 100 m threshold -> identical walking time
    assert abs(compute_post_security_walk_min(80.0, l1) - compute_post_security_walk_min(80.0, l2)) < 1e-9
    # Far gate 750 m -> travelator strictly faster
    w_l1 = compute_post_security_walk_min(750.0, l1)
    w_l2 = compute_post_security_walk_min(750.0, l2)
    assert w_l2 < w_l1 * 0.80


def test_layout_mass_conservation_and_dual_metrics() -> None:
    arch = load_archetype("medium_amd_ccu")
    tcfg = load_tandem_config("medium_amd_ccu")
    svc_d, svc_m, _, _, _, _, _ = load_sla_costs()
    sched = build_empirical_schedule("medium_amd_ccu", demand_regime="peak", seed=20261220)

    for lid in ("L1_centralized_linear", "L3_decentralized_dual_pier"):
        layout = load_layout_config(lid, "medium_amd_ccu")
        sim = LayoutTerminalSimulator(sched, arch, tcfg, layout, svc_d, svc_m, adoption_share=0.30)
        res = sim.run(n_reps=1, capture_traces=False)[0]
        assert res.total_served + res.in_system_at_end == res.total_origin_arrivals + res.total_transfer_arrivals
        assert res.entry_to_gate_p95_min >= res.processing_tat_p95_min > 0.0
        assert res.post_sec_walk_mean_min > 0.0


def test_demand_scale_monotonicity() -> None:
    arch = load_archetype("medium_amd_ccu")
    tcfg = load_tandem_config("medium_amd_ccu")
    svc_d, svc_m, _, _, _, _, _ = load_sla_costs()
    sched = build_empirical_schedule("medium_amd_ccu", demand_regime="peak", seed=20261220)
    layout = load_layout_config("L1_centralized_linear", "medium_amd_ccu")

    r_low = LayoutTerminalSimulator(sched, arch, tcfg, layout, svc_d, svc_m, adoption_share=0.30, demand_scale=0.6).run()[0]
    r_high = LayoutTerminalSimulator(sched, arch, tcfg, layout, svc_d, svc_m, adoption_share=0.30, demand_scale=1.4).run()[0]

    assert r_high.total_origin_arrivals > r_low.total_origin_arrivals * 1.9
    assert r_high.total_staffing_cost >= r_low.total_staffing_cost


def test_decentralized_pooling_penalty_and_shorter_walk() -> None:
    arch = load_archetype("large_blr_del")
    tcfg = load_tandem_config("large_blr_del")
    svc_d, svc_m, _, _, _, _, _ = load_sla_costs()
    sched = build_empirical_schedule("large_blr_del", demand_regime="peak", seed=20261220)

    l1 = load_layout_config("L1_centralized_linear", "large_blr_del")
    l4 = load_layout_config("L4_distributed_gate_clusters", "large_blr_del")

    r1 = LayoutTerminalSimulator(sched, arch, tcfg, l1, svc_d, svc_m, adoption_share=0.50).run()[0]
    r4 = LayoutTerminalSimulator(sched, arch, tcfg, l4, svc_d, svc_m, adoption_share=0.50).run()[0]

    assert r4.post_sec_walk_mean_min < r1.post_sec_walk_mean_min * 0.30
    assert r4.total_staffing_cost > r1.total_staffing_cost


def test_timelapse_html_generation_all_layouts() -> None:
    arch = load_archetype("medium_amd_ccu")
    tcfg = load_tandem_config("medium_amd_ccu")
    svc_d, svc_m, _, _, _, _, _ = load_sla_costs()
    sched = build_empirical_schedule("medium_amd_ccu", demand_regime="peak", seed=20261220)

    payloads = []
    for lid in list_layout_ids():
        layout = load_layout_config(lid, "medium_amd_ccu")
        res = LayoutTerminalSimulator(sched, arch, tcfg, layout, svc_d, svc_m, adoption_share=0.30).run(
            n_reps=1, capture_traces=True
        )[0]
        p = build_timelapse_payload(res, layout)
        assert len(p["dots"]) > 50
        payloads.append(p)
        html_single = render_layout_timelapse_html([p])
        assert "<canvas" in html_single
        assert "requestAnimationFrame" in html_single
        assert "content-visibility" in html_single

    html_dual = render_layout_timelapse_html([payloads[0], payloads[2]])
    assert "1fr 1fr" in html_dual
    assert "Pier A (60% Load)" in html_dual
    assert "1 dot" in html_dual


def test_high_volume_fair_scaling_and_pooling_order() -> None:
    arch = load_archetype("medium_amd_ccu")
    tcfg = load_tandem_config("medium_amd_ccu")
    svc_d, svc_m, _, _, _, _, _ = load_sla_costs()
    sched = build_empirical_schedule("medium_amd_ccu", demand_regime="peak", seed=20261220)

    res = {}
    for lid in list_layout_ids():
        layout = load_layout_config(lid, "medium_amd_ccu")
        res[lid] = LayoutTerminalSimulator(
            sched, arch, tcfg, layout, svc_d, svc_m, adoption_share=0.30, demand_scale=1.8
        ).run(n_reps=1)[0]

    r1 = res["L1_centralized_linear"]
    r2 = res["L2_centralized_travelator"]
    r3 = res["L3_decentralized_dual_pier"]
    r4 = res["L4_distributed_gate_clusters"]

    # Fair Entry scaling eliminates L1/L2 Entry starvation at 1.8x
    assert r1.entry_wq_mean_min < 1.5
    assert r2.entry_to_gate_p95_min < r1.entry_to_gate_p95_min
    # Pooling-loss staffing order holds cleanly at high volume
    assert r1.total_staffing_cost <= 1.02 * r3.total_staffing_cost
    assert r3.total_staffing_cost < r4.total_staffing_cost
