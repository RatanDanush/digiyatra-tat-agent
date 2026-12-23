"""Unit tests for analytical M/M/c, M/G/c, and SIPP queueing models."""
from __future__ import annotations

import math
import numpy as np
import pytest

from digiyatra.analytical import analytical_min_gates, mgc_metrics, mmc_metrics, sipp_profile
from digiyatra.params import SLAConfig


def test_mm1_exact_identities() -> None:
    lam = 1.5
    mu = 2.0
    rho = lam / mu  # 0.75
    m = mmc_metrics(lam=lam, mu=mu, c=1)
    assert m.stable
    assert math.isclose(m.rho, rho, rel_tol=1e-9)
    assert math.isclose(m.p_wait, rho, rel_tol=1e-9)
    expected_wq = rho / (mu * (1.0 - rho))
    assert math.isclose(m.wq_mean, expected_wq, rel_tol=1e-9)
    assert math.isclose(m.lq_mean, lam * expected_wq, rel_tol=1e-9)


def test_mm3_textbook_benchmark() -> None:
    # Classic M/M/3 with a = lam/mu = 2.0, rho = 2/3
    # P0 = 1 / (1 + 2 + 2 + (8/6)/(1/3)) = 1 / (5 + 4) = 1/9
    # Pw = (4/3 / (1/3)) * 1/9 = 4/9
    # Wq = (4/9) / (3*2*(1/3)) = 2/9
    m = mmc_metrics(lam=4.0, mu=2.0, c=3)
    assert m.stable
    assert math.isclose(m.p_wait, 4.0 / 9.0, rel_tol=1e-9)
    assert math.isclose(m.wq_mean, 2.0 / 9.0, rel_tol=1e-9)
    assert math.isclose(m.lq_mean, 8.0 / 9.0, rel_tol=1e-9)
    expected_p95 = math.log((4.0 / 9.0) / 0.05) / 2.0
    assert math.isclose(m.wq_p95, expected_p95, rel_tol=1e-9)


def test_unstable_queue() -> None:
    m = mmc_metrics(lam=6.0, mu=2.0, c=3)
    assert not m.stable
    assert math.isinf(m.wq_mean)
    assert math.isinf(m.wq_p95)


def test_mgc_reduces_to_mmc_and_scales_with_cv2() -> None:
    m_exp = mmc_metrics(lam=10.0, mu=2.0, c=7)
    m_mgc_1 = mgc_metrics(lam=10.0, mu=2.0, cv2=1.0, c=7)
    assert math.isclose(m_exp.wq_mean, m_mgc_1.wq_mean, rel_tol=1e-9)
    assert math.isclose(m_exp.wq_p95, m_mgc_1.wq_p95, rel_tol=1e-9)

    m_det = mgc_metrics(lam=10.0, mu=2.0, cv2=0.0, c=7)
    assert math.isclose(m_det.wq_mean, 0.5 * m_exp.wq_mean, rel_tol=1e-9)

    m_high = mgc_metrics(lam=10.0, mu=2.0, cv2=2.0, c=7)
    assert math.isclose(m_high.wq_mean, 1.5 * m_exp.wq_mean, rel_tol=1e-9)
    assert m_high.wq_p95 > m_exp.wq_p95 > m_det.wq_p95


def test_sipp_flags_unstable_intervals() -> None:
    rates = np.array([2.0, 5.0, 7.0, 3.0])
    prof = sipp_profile(rates, mu=2.0, cv2=0.25, c=3)  # max capacity 6.0 pax/min
    assert list(prof["unstable"]) == [False, False, True, False]
    assert np.isnan(prof["wq_mean"][2])
    assert prof["wq_mean"][1] > prof["wq_mean"][0]


def test_analytical_min_gates_monotonic_in_adoption() -> None:
    sla = SLAConfig()
    d_low, m_low = analytical_min_gates(24.0, 0.20, 6.0, 2.0, 0.25, 0.20, sla)
    d_high, m_high = analytical_min_gates(24.0, 0.70, 6.0, 2.0, 0.25, 0.20, sla)
    assert d_high >= d_low
    assert m_low > m_high
