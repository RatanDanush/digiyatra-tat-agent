"""Analytical queueing approximations: exact M/M/c (Erlang-C), M/G/c (Allen-Cunneen/Whitt), and SIPP."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.stats import gamma as gamma_dist

from digiyatra.params import SLAConfig


@dataclass
class QueueMetrics:
    """Analytical queueing performance metrics for a single parallel-server station."""

    stable: bool
    c: int
    lam: float
    mu: float
    cv2: float
    rho: float
    p_wait: float
    wq_mean: float
    lq_mean: float
    wq_p95: float
    w_sys_mean: float


def mmc_metrics(lam: float, mu: float, c: int) -> QueueMetrics:
    """Compute exact stationary M/M/c (Erlang-C) performance metrics.

    Uses numerically stable Erlang-B recursion to avoid factorial overflow.
    """
    if c <= 0:
        raise ValueError("Number of servers c must be positive")
    if mu <= 0:
        raise ValueError("Service rate mu must be positive")
    if lam < 0:
        raise ValueError("Arrival rate lam must be non-negative")

    if lam == 0.0:
        return QueueMetrics(
            stable=True, c=c, lam=0.0, mu=mu, cv2=1.0, rho=0.0,
            p_wait=0.0, wq_mean=0.0, lq_mean=0.0, wq_p95=0.0, w_sys_mean=1.0 / mu,
        )

    a = lam / mu
    rho = a / c
    if rho >= 1.0:
        return QueueMetrics(
            stable=False, c=c, lam=lam, mu=mu, cv2=1.0, rho=rho,
            p_wait=1.0, wq_mean=math.inf, lq_mean=math.inf, wq_p95=math.inf, w_sys_mean=math.inf,
        )

    # Erlang-B recursion: B(k, a) = a*B(k-1, a) / (k + a*B(k-1, a))
    b = 1.0
    for k in range(1, c + 1):
        ab = a * b
        b = ab / (k + ab)

    p_wait = b / (1.0 - rho * (1.0 - b))
    denom = c * mu * (1.0 - rho)
    wq_mean = p_wait / denom
    lq_mean = lam * wq_mean
    wq_p95 = max(0.0, math.log(p_wait / 0.05) / denom) if p_wait > 0.05 else 0.0
    w_sys_mean = wq_mean + 1.0 / mu

    return QueueMetrics(
        stable=True, c=c, lam=lam, mu=mu, cv2=1.0, rho=rho,
        p_wait=p_wait, wq_mean=wq_mean, lq_mean=lq_mean, wq_p95=wq_p95, w_sys_mean=w_sys_mean,
    )


def mgc_metrics(lam: float, mu: float, cv2: float, c: int) -> QueueMetrics:
    """Compute two-moment M/G/c metrics using Allen-Cunneen mean and Whitt-style tail."""
    if cv2 < 0:
        raise ValueError("cv2 must be non-negative")
    if abs(cv2 - 1.0) < 1e-12:
        return mmc_metrics(lam, mu, c)

    base = mmc_metrics(lam, mu, c)
    if not base.stable or lam == 0.0:
        return QueueMetrics(
            stable=base.stable, c=c, lam=lam, mu=mu, cv2=cv2, rho=base.rho,
            p_wait=base.p_wait, wq_mean=base.wq_mean, lq_mean=base.lq_mean,
            wq_p95=base.wq_p95, w_sys_mean=base.w_sys_mean,
        )

    # Allen-Cunneen scaling for Poisson arrivals (Ca^2 = 1)
    scale = 0.5 * (1.0 + cv2)
    wq_mean = base.wq_mean * scale
    lq_mean = lam * wq_mean
    w_sys_mean = wq_mean + 1.0 / mu

    p_wait = base.p_wait
    if p_wait <= 0.05:
        wq_p95 = 0.0
    else:
        # Conditional wait D = (W_q | W_q > 0) fitted with Whitt-aligned Gamma two-moment match
        mean_d = wq_mean / p_wait
        rho = base.rho
        cd2 = max(0.05, 2.0 * rho - 1.0 + (4.0 * (1.0 - rho) * (1.0 + 2.0 * cv2)) / (3.0 * (1.0 + cv2)))
        shape = 1.0 / cd2
        scale_param = mean_d * cd2
        cond_q = (0.95 - (1.0 - p_wait)) / p_wait
        wq_p95 = float(gamma_dist.ppf(cond_q, a=shape, scale=scale_param))

    return QueueMetrics(
        stable=True, c=c, lam=lam, mu=mu, cv2=cv2, rho=base.rho,
        p_wait=p_wait, wq_mean=wq_mean, lq_mean=lq_mean, wq_p95=wq_p95, w_sys_mean=w_sys_mean,
    )


def sipp_profile(
    lam_bins: np.ndarray,
    mu: float,
    cv2: float,
    c: int,
) -> Dict[str, np.ndarray]:
    """Evaluate Stationary Independent Period-by-Period (SIPP) metrics over time buckets.

    Periods with rho >= 1.0 are marked unstable and clipped/flagged as NaN in finite averages.
    """
    n = len(lam_bins)
    rho = np.zeros(n, dtype=float)
    wq_mean = np.zeros(n, dtype=float)
    wq_p95 = np.zeros(n, dtype=float)
    lq_mean = np.zeros(n, dtype=float)
    unstable = np.zeros(n, dtype=bool)

    for i, lam_val in enumerate(lam_bins):
        m = mgc_metrics(float(lam_val), mu, cv2, c)
        rho[i] = m.rho
        if not m.stable:
            unstable[i] = True
            wq_mean[i] = math.nan
            wq_p95[i] = math.nan
            lq_mean[i] = math.nan
        else:
            wq_mean[i] = m.wq_mean
            wq_p95[i] = m.wq_p95
            lq_mean[i] = m.lq_mean

    return {
        "lam": lam_bins.copy(),
        "rho": rho,
        "wq_mean": wq_mean,
        "wq_p95": wq_p95,
        "lq_mean": lq_mean,
        "unstable": unstable,
    }


def analytical_min_gates(
    lam_peak: float,
    adoption_share: float,
    mu_d: float,
    mu_m: float,
    cv2_d: float,
    cv2_m: float,
    sla: SLAConfig,
    c_max: int = 50,
) -> Tuple[int, int]:
    """Compute fast analytical M/G/c lower-bound gate counts (c_D_min, c_M_min) at peak rate."""
    lam_d = lam_peak * adoption_share
    lam_m = lam_peak * (1.0 - adoption_share)

    c_d = 1
    while c_d < c_max:
        m_d = mgc_metrics(lam_d, mu_d, cv2_d, c_d)
        if m_d.stable and m_d.wq_mean <= sla.digiyatra_mean_max_min and m_d.wq_p95 <= sla.digiyatra_p95_max_min:
            break
        c_d += 1

    c_m = 1
    while c_m < c_max:
        m_m = mgc_metrics(lam_m, mu_m, cv2_m, c_m)
        if m_m.stable and m_m.wq_mean <= sla.manual_mean_max_min and m_m.wq_p95 <= sla.manual_p95_max_min:
            break
        c_m += 1

    return c_d, c_m
