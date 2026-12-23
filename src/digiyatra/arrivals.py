"""Flight-wave arrival rate construction and Lewis-Shedler NHPP thinning generator."""
from __future__ import annotations

from typing import Callable, Optional
import numpy as np
from scipy.stats import gamma

from digiyatra.params import ArchetypeConfig


def build_arrival_rate_curve(
    archetype: ArchetypeConfig,
    demand_regime: str = "peak",
    dt_min: float = 1.0,
) -> np.ndarray:
    """Construct minute-by-minute arrival rate lambda(t) in pax/min over [0, horizon].

    Convolves each flight's passenger count with a truncated shifted Gamma
    pre-departure show-up curve, then applies demand-regime scaling and burst surges.
    """
    if demand_regime not in archetype.demand_regimes:
        raise ValueError(f"Unknown demand_regime '{demand_regime}'")

    horizon = archetype.horizon_minutes
    n_bins = int(np.ceil(horizon / dt_min))
    t_mid = (np.arange(n_bins) + 0.5) * dt_min

    sc = archetype.showup_curve
    # Evaluate truncated Gamma density on lead times tau = departure_min - t_mid
    lo = sc.min_lead_min
    hi = sc.max_lead_min
    dist = gamma(a=sc.gamma_shape, scale=sc.gamma_scale)
    # Normalize over [0, hi - lo]
    norm_mass = float(dist.cdf(hi - lo))
    if norm_mass <= 0:
        raise ValueError("Show-up curve truncation mass must be positive")

    lam = np.zeros(n_bins, dtype=float)
    for wave in archetype.flight_waves:
        tau = wave.departure_min - t_mid
        mask = (tau >= lo) & (tau <= hi)
        if np.any(mask):
            pdf_vals = dist.pdf(tau[mask] - lo) / norm_mass
            lam[mask] += wave.passengers * pdf_vals

    regime = archetype.demand_regimes[demand_regime]
    lam *= regime.scale_factor

    if regime.burst_amplitude > 0.0 and regime.burst_windows:
        burst_mult = np.ones(n_bins, dtype=float)
        for bw in regime.burst_windows:
            burst_mult += regime.burst_amplitude * np.exp(
                -0.5 * ((t_mid - bw.center_min) / max(bw.width_min, 1e-6)) ** 2
            )
        lam *= burst_mult

    # Ensure strictly non-negative finite floor for numerical stability
    return np.maximum(lam, 0.0)


def aggregate_rate_bins(rate_1min: np.ndarray, bin_minutes: int = 15) -> np.ndarray:
    """Average 1-minute arrival rates into coarser intervals (e.g., 15-min SIPP bins)."""
    n_full = (len(rate_1min) // bin_minutes) * bin_minutes
    trimmed = rate_1min[:n_full].reshape(-1, bin_minutes)
    return trimmed.mean(axis=1)


def generate_nhpp_arrivals(
    rate_curve: np.ndarray,
    horizon_min: float,
    rng: np.random.Generator,
    dt_min: float = 1.0,
) -> np.ndarray:
    """Generate NHPP arrival timestamps via exact Lewis-Shedler thinning.

    For piecewise-constant rates on bins of width `dt_min`, thinning against
    `lam_max = max(rate_curve)` is exact and vectorized per candidate batch.
    """
    lam_max = float(np.max(rate_curve))
    if lam_max <= 0.0 or horizon_min <= 0.0:
        return np.empty(0, dtype=float)

    # Expected candidates ~ lam_max * horizon; generate in exact Poisson(lam_max * horizon)
    # and sort uniform times — equivalent to homogeneous Poisson arrival timestamps!
    n_cand = int(rng.poisson(lam_max * horizon_min))
    if n_cand == 0:
        return np.empty(0, dtype=float)

    cand_times = np.sort(rng.uniform(0.0, horizon_min, size=n_cand))
    bin_idx = np.clip((cand_times / dt_min).astype(int), 0, len(rate_curve) - 1)
    accept_probs = rate_curve[bin_idx] / lam_max
    u = rng.uniform(0.0, 1.0, size=n_cand)
    return cand_times[u <= accept_probs]


def generate_homogeneous_arrivals(
    rate_per_min: float,
    horizon_min: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate exact homogeneous Poisson process timestamps on [0, horizon_min)."""
    if rate_per_min <= 0.0 or horizon_min <= 0.0:
        return np.empty(0, dtype=float)
    n_arr = int(rng.poisson(rate_per_min * horizon_min))
    if n_arr == 0:
        return np.empty(0, dtype=float)
    return np.sort(rng.uniform(0.0, horizon_min, size=n_arr))


def make_rate_lookup(rate_curve: np.ndarray, dt_min: float = 1.0) -> Callable[[float], float]:
    """Return a fast callable lambda(t) from a discrete rate curve."""
    n = len(rate_curve)

    def _lookup(t: float) -> float:
        idx = int(t / dt_min)
        if idx < 0:
            idx = 0
        elif idx >= n:
            idx = n - 1
        return float(rate_curve[idx])

    return _lookup
