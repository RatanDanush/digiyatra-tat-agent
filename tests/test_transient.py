"""Unit & accuracy tests for Simaiakis & Balakrishnan (2014/2016) transient queueing models."""
from __future__ import annotations

import math
import numpy as np

from digiyatra.analytical import mgc_metrics, mmc_metrics
from digiyatra.arrivals import build_arrival_rate_curve
from digiyatra.params import load_archetype, load_sla_costs
from digiyatra.transient import (
    TransientErlangStation,
    build_simaiakis_transition_matrix,
    map_state_distribution,
    simaiakis_dt_ek_1_chain,
)


def test_simaiakis_transition_matrix_stochastic() -> None:
    for k, nu in [(1, 1.5), (2, 3.0), (4, 0.8), (3, 0.0)]:
        P = build_simaiakis_transition_matrix(k=k, nu=nu, c_cap=25)
        assert P.shape == (k * 25 + 1, k * 25 + 1)
        assert np.all(P >= -1e-15)
        col_sums = P.sum(axis=0)
        assert np.allclose(col_sums, 1.0, atol=1e-12)


def test_simaiakis_dynamic_shape_mapping_conservation() -> None:
    p_old = np.zeros(3 * 20 + 1)
    p_old[15] = 0.6  # 5 aircraft in k=3
    p_old[30] = 0.4  # 10 aircraft in k=3 -> expected = 7.0 aircraft
    p_new = map_state_distribution(p_old, k1=3, k2=5, c_cap=20)
    assert len(p_new) == 5 * 20 + 1
    assert math.isclose(float(p_new.sum()), 1.0, abs_tol=1e-12)
    exp_old = float(np.dot(np.arange(len(p_old)) / 3.0, p_old))
    exp_new = float(np.dot(np.arange(len(p_new)) / 5.0, p_new))
    assert math.isclose(exp_old, exp_new, abs_tol=0.05)


def test_simaiakis_chain_static_moments_and_dynamic_windows() -> None:
    # Deterministic arrivals spaced 0.5 min apart into single Erlang-2 server (mu=1.5/min < 2/min -> queue grows!)
    arr = [i * 0.5 for i in range(15)]
    res = simaiakis_dt_ek_1_chain(arr, window_params=[(2, 1.5)], window_duration_min=15.0, c_cap=40, z0=0)
    assert len(res.effective_queue) == 15
    assert math.isclose(res.effective_queue[0], 0.0, abs_tol=1e-12)
    assert math.isclose(res.static_sojourn_mean[0], 1.0 / 1.5, rel_tol=1e-9)
    # Effective queue should strictly grow under overload (2.0 arr/min > 1.5 srv/min)
    assert res.effective_queue[-1] > res.effective_queue[3] > 0.0
    assert np.all(res.delay_var_min2 >= 0.0)

    # Dynamic shape transition k=2 -> k=4 across window boundary
    arr_dyn = [1.0, 4.0, 14.0, 16.0, 18.0]
    res_dyn = simaiakis_dt_ek_1_chain(arr_dyn, window_params=[(2, 1.0), (4, 0.8)], window_duration_min=15.0, c_cap=25)
    assert math.isclose(float(res_dyn.final_state_pmf.sum()), 1.0, abs_tol=1e-12)
    assert np.all(res_dyn.effective_delay_min >= 0.0)


def test_transient_station_matches_stationary_and_burst_des() -> None:
    # 1. Stationary M/M/4 & M/G/4 at rho=0.85
    st_mm = TransientErlangStation(mu_per_min=4.0, erlang_k=1, c_cap_pax=60, cv2=1.0)
    r_mm = st_mm.propagate(np.full(180, 0.85 * 16.0), np.full(180, 4))
    ana_mm = mmc_metrics(0.85 * 16.0, 4.0, 4)
    assert abs(r_mm.wq_mean[-1] - ana_mm.wq_mean) / ana_mm.wq_mean < 0.03

    st_mg = TransientErlangStation(mu_per_min=4.0, erlang_k=5, c_cap_pax=60, cv2=0.45 ** 2)
    r_mg = st_mg.propagate(np.full(180, 0.85 * 16.0), np.full(180, 4))
    ana_mg = mgc_metrics(0.85 * 16.0, 4.0, 0.45 ** 2, 4)
    assert abs(r_mg.wq_mean[-1] - ana_mg.wq_mean) / ana_mg.wq_mean < 0.03

    # 2. BLR T1 Burst (Table 1 DES mean = 1.4487 min; SIPP = 0.0862 [94.05% error])
    arch = load_archetype("large_blr_del")
    _, svc_m, _, _, _, _, _ = load_sla_costs()
    lam = build_arrival_rate_curve(arch, "burst") * 0.50
    st_blr = TransientErlangStation(mu_per_min=svc_m.effective_rate_per_min, erlang_k=5, c_cap_pax=260, cv2=svc_m.effective_cv2)
    r_blr = st_blr.propagate(lam, np.full(len(lam), 5))
    tr_mean = float(np.dot(lam, r_blr.wq_mean) / lam.sum())
    assert abs(tr_mean - 1.4487) / 1.4487 < 0.12
    assert r_blr.lq_mean.max() > 150.0  # captures genuine backlog carryover
