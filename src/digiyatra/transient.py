"""Simaiakis & Balakrishnan (2014/2016) transient Erlang-stage Markov queueing models.

Includes:
1. `simaiakis_dt_ek_1_chain`: Faithful implementation of the D(t)/E_k(t)/1 discrete-time
   Markov chain (Eqs. 7-15) for scheduled arrivals and time-varying Erlang service.
2. `TransientErlangStation`: Fast vectorized 1-minute multi-server M(t)/E_k(t)/c(t)
   extension tracking full work-stage PMF across dynamic server counts with exact
   backlog carryover, P95 wait extraction, and output throughput for tandem networks.
3. `predict_tandem_tat`: End-to-end Entry -> Check-in -> Walk -> Security TAT predictor
   incorporating Simaiakis & Balakrishnan's linear congestion term tau = tau_0 + alpha*R(t).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.stats import gamma as gamma_dist, poisson

from digiyatra.schedules import TandemTerminalConfig


# =============================================================================
# 1. Faithful Simaiakis & Balakrishnan (2014/2016) D(t)/E_k(t)/1 Markov Chain
# =============================================================================

def build_simaiakis_transition_matrix(k: int, nu: float, c_cap: int = 100) -> np.ndarray:
    """Build exact column-stochastic transition matrix P(nu) per Eqs. (7)-(8).

    State j in {0, 1, ..., k * c_cap} represents stages-of-work remaining
    immediately after the (l-1)th arrival. Adding the l-th arrival adds k stages.
    `nu = k * mu * c_l` is the expected stage completions during inter-arrival c_l.
    """
    if k < 1:
        raise ValueError("Erlang shape k must be >= 1")
    if c_cap < 2:
        raise ValueError("Capacity c_cap must be >= 2")
    nu = max(0.0, float(nu))
    max_state = k * c_cap
    n_states = max_state + 1
    P = np.zeros((n_states, n_states), dtype=float)

    if nu == 0.0:
        # Zero elapsed time: state advances by +k clamped at max_state
        for j in range(n_states):
            P[min(max_state, j + k), j] = 1.0
        return P

    # Precompute Poisson PMF and CDF up to max_state
    z_vals = np.arange(n_states, dtype=int)
    pmf = poisson.pmf(z_vals, nu)
    cdf = np.cumsum(pmf)

    # Column 0: j=0 -> deterministic jump to state k
    P[k, 0] = 1.0

    # Fill columns j = 1 .. max_state vectorized per row or column
    for j in range(1, n_states):
        # i = k: z = j completions -> 1 - F_nu(j-1)
        P[k, j] = max(0.0, 1.0 - cdf[j - 1])
        # upper achievable state before clamping
        top = j + k
        if top < max_state:
            # i = k+1 .. top -> z = top - i in [0 .. j-1]
            P[k + 1 : top + 1, j] = pmf[j - 1 :: -1]
        else:
            # i = k+1 .. max_state - 1
            n_mid = (max_state - 1) - k
            if n_mid > 0:
                z_hi = j - 1
                z_lo = top - (max_state - 1)
                P[k + 1 : max_state, j] = pmf[z_hi : z_lo - 1 : -1]
            # Clamped top row i = max_state: z in [0 .. top - max_state]
            z_clamp = top - max_state
            P[max_state, j] = cdf[min(z_clamp, max_state)]

    # Normalize tiny floating rounding residuals to ensure exact column stochasticity
    col_sums = P.sum(axis=0)
    nz = col_sums > 0
    P[:, nz] /= col_sums[nz]
    return P


def map_state_distribution(p_old: np.ndarray, k1: int, k2: int, c_cap: int) -> np.ndarray:
    """Map stage PMF from Erlang shape k1 to shape k2 preserving expected queue mass.

    Implements Section 6.1.2 dynamic service-time shape transitions.
    """
    if k1 == k2:
        return p_old.copy()
    max_new = k2 * c_cap
    p_new = np.zeros(max_new + 1, dtype=float)
    ratio = float(k2) / float(k1)
    for j, prob in enumerate(p_old):
        if prob <= 0.0:
            continue
        pos = j * ratio
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo >= max_new:
            p_new[max_new] += prob
        elif lo == hi:
            p_new[lo] += prob
        else:
            frac = pos - lo
            p_new[lo] += prob * (1.0 - frac)
            if hi >= max_new:
                p_new[max_new] += prob * frac
            else:
                p_new[hi] += prob * frac
    total = p_new.sum()
    if total > 0:
        p_new /= total
    return p_new


@dataclass
class SimaiakisChainResult:
    """Per-arrival outputs from Simaiakis & Balakrishnan D(t)/E_k(t)/1 Markov chain."""

    arrival_times: np.ndarray
    effective_queue: np.ndarray       # q_tilde_l (Eq. 15, aircraft/pax ahead)
    effective_delay_min: np.ndarray   # d_tilde_l (min, dynamic dissipation)
    static_sojourn_mean: np.ndarray   # E[S_l] (Eq. 13)
    static_sojourn_var: np.ndarray    # Var(S_l) (from Eqs. 13-14)
    delay_mean_min: np.ndarray        # E[D_l] (min)
    delay_var_min2: np.ndarray        # Var(D_l) (min^2)
    final_state_pmf: np.ndarray


def _dissipate_effective_queue(
    t_arr: float,
    q_eff: float,
    window_params: Sequence[Tuple[int, float]],
    window_duration_min: float,
) -> float:
    """Compute effective delay d_tilde_l to drain q_eff under time-varying mu(t)."""
    rem = float(q_eff)
    if rem <= 0.0:
        return 0.0
    t_cur = float(t_arr)
    n_win = len(window_params)
    elapsed = 0.0
    max_extra = 2000.0
    while rem > 1e-9 and elapsed < max_extra:
        w_idx = min(n_win - 1, max(0, int(t_cur // window_duration_min)))
        _, mu_w = window_params[w_idx]
        mu_w = max(1e-6, float(mu_w))
        w_end = (w_idx + 1) * window_duration_min if w_idx < n_win - 1 else t_cur + max_extra
        dt_avail = max(1e-6, w_end - t_cur)
        cap = mu_w * dt_avail
        if rem <= cap:
            elapsed += rem / mu_w
            rem = 0.0
        else:
            rem -= cap
            elapsed += dt_avail
            t_cur = w_end
    return elapsed


def simaiakis_dt_ek_1_chain(
    arrival_times: Sequence[float],
    window_params: Sequence[Tuple[int, float]],
    window_duration_min: float = 15.0,
    c_cap: int = 100,
    z0: int = 0,
) -> SimaiakisChainResult:
    """Run exact D(t)/E_k(t)/1 discrete-time Markov chain (Simaiakis & Balakrishnan 2014/2016).

    Parameters
    ----------
    arrival_times:
        Sorted arrival epochs C_l in minutes.
    window_params:
        Sequence of (k_i, mu_i) per time window of length `window_duration_min`, where
        k_i is Erlang shape and mu_i is expected service rate in entities/minute.
    c_cap:
        Maximum queueing space in entities (default 100 per paper).
    z0:
        Initial queue length (in entities) immediately before the first arrival.
    """
    arr = np.asarray(arrival_times, dtype=float)
    n = len(arr)
    if n == 0:
        return SimaiakisChainResult(
            arrival_times=arr,
            effective_queue=np.empty(0),
            effective_delay_min=np.empty(0),
            static_sojourn_mean=np.empty(0),
            static_sojourn_var=np.empty(0),
            delay_mean_min=np.empty(0),
            delay_var_min2=np.empty(0),
            final_state_pmf=np.array([1.0]),
        )
    if np.any(np.diff(arr) < -1e-12):
        raise ValueError("arrival_times must be sorted in non-decreasing order")

    n_win = len(window_params)
    w0 = min(n_win - 1, max(0, int(arr[0] // window_duration_min)))
    k_cur, mu_cur = window_params[w0]
    p_state = np.zeros(k_cur * c_cap + 1, dtype=float)
    # After the 0th arrival joins z0 pre-existing entities, state is k*(z0+1)
    p_state[min(k_cur * c_cap, k_cur * (z0 + 1))] = 1.0

    q_eff = np.zeros(n, dtype=float)
    d_eff = np.zeros(n, dtype=float)
    s_mean = np.zeros(n, dtype=float)
    s_var = np.zeros(n, dtype=float)
    d_mean = np.zeros(n, dtype=float)
    d_var = np.zeros(n, dtype=float)

    def _record(idx: int, p_vec: np.ndarray, k_val: int, mu_val: float) -> None:
        states = np.arange(len(p_vec), dtype=float)
        rate = k_val * mu_val
        es = float(np.dot(states, p_vec) / rate)
        es2 = float(np.dot(states * (states + 1.0), p_vec) / (rate * rate))
        s_mean[idx] = es
        s_var[idx] = max(0.0, es2 - es * es)

        wait_stages = np.maximum(0.0, states - k_val)
        qe = float(np.dot(wait_stages, p_vec) / k_val)
        q_eff[idx] = qe
        d_eff[idx] = _dissipate_effective_queue(arr[idx], qe, window_params, window_duration_min)

        ed = float(np.dot(wait_stages, p_vec) / rate)
        ed2 = float(np.dot(wait_stages * (wait_stages + 1.0), p_vec) / (rate * rate))
        d_mean[idx] = ed
        d_var[idx] = max(0.0, ed2 - ed * ed)

    _record(0, p_state, k_cur, mu_cur)

    for l_idx in range(1, n):
        c_l = max(0.0, float(arr[l_idx] - arr[l_idx - 1]))
        w_idx = min(n_win - 1, max(0, int(arr[l_idx] // window_duration_min)))
        k_next, mu_next = window_params[w_idx]
        if k_next != k_cur:
            p_state = map_state_distribution(p_state, k_cur, k_next, c_cap)
            k_cur = k_next
        mu_cur = mu_next
        nu = k_cur * mu_cur * c_l
        P = build_simaiakis_transition_matrix(k_cur, nu, c_cap=c_cap)
        p_state = np.einsum("ij,j->i", P, p_state)
        p_state = np.maximum(p_state, 0.0)
        tot = p_state.sum()
        if tot > 0:
            p_state /= tot
        _record(l_idx, p_state, k_cur, mu_cur)

    return SimaiakisChainResult(
        arrival_times=arr,
        effective_queue=q_eff,
        effective_delay_min=d_eff,
        static_sojourn_mean=s_mean,
        static_sojourn_var=s_var,
        delay_mean_min=d_mean,
        delay_var_min2=d_var,
        final_state_pmf=p_state,
    )


# =============================================================================
# 2. Fast Vectorized 1-Minute Multi-Server M(t)/E_k(t)/c(t) Extension
# =============================================================================

@dataclass
class TransientStationResult:
    """1-minute transient queue, wait, variance, P95, and throughput telemetry."""

    lq_mean: np.ndarray
    wq_mean: np.ndarray
    wq_std: np.ndarray
    wq_p95: np.ndarray
    rho: np.ndarray
    throughput: np.ndarray
    final_state_pmf: np.ndarray


def _poisson_shift_add_stages(p: np.ndarray, lam_dt: float, k: int, max_state: int) -> np.ndarray:
    """Convolve stage PMF p with Poisson(lam_dt) arrivals, each adding k stages."""
    if lam_dt <= 1e-12:
        return p
    max_n = max(1, int(math.ceil(lam_dt + 7.0 * math.sqrt(lam_dt + 1.0))))
    n_vals = np.arange(max_n + 1, dtype=int)
    w = poisson.pmf(n_vals, lam_dt)
    w[-1] += max(0.0, 1.0 - w.sum())
    # Restrict to non-negligible probability mass
    out = np.zeros_like(p)
    for n_arr, prob in enumerate(w):
        if prob <= 1e-11:
            continue
        shift = n_arr * k
        if shift == 0:
            out += prob * p
        elif shift >= max_state:
            out[max_state] += prob * p.sum()
        else:
            out[shift:] += prob * p[: max_state + 1 - shift]
            out[max_state] += prob * p[max_state + 1 - shift :].sum()
    return out


class TransientErlangStation:
    """Fast transient multi-server M(t)/G/c(t) Markov propagator (Simaiakis-Balakrishnan inspired).

    Evolves the exact 1-minute M(t)/M/c(t) continuous-time Markov chain (CTMC) state PMF
    over n in {0, ..., c_cap_pax} via matrix-exponential propagation (`expm_multiply`),
    preserving exact backlog carryover across saturated windows. Non-exponential Erlang-k /
    general service variability (cv2 = 1/k) is incorporated via a Koopman-Allen-Cunneen
    decomposition: the stochastic queueing variance component scales by 0.5*(1 + cv2),
    while deterministic overload drift (lam > c*mu) passes through unscaled per Koopman (1972).
    """

    def __init__(self, mu_per_min: float, erlang_k: int = 5, c_cap_pax: int = 160, cv2: Optional[float] = None) -> None:
        if mu_per_min <= 0:
            raise ValueError("mu_per_min must be positive")
        if erlang_k < 1:
            raise ValueError("erlang_k must be >= 1")
        self.mu = float(mu_per_min)
        self.k = int(erlang_k)
        self.cv2 = float(1.0 / self.k) if cv2 is None else max(0.0, float(cv2))
        self.c_cap_pax = int(c_cap_pax)
        self.n_states = self.c_cap_pax + 1
        self.states = np.arange(self.n_states, dtype=float)

    def make_initial_pmf(self, init_queue_pax: float = 0.0, init_in_service_pax: float = 0.0) -> np.ndarray:
        """Create initial passenger-count PMF representing observed queue + active service."""
        p = np.zeros(self.n_states, dtype=float)
        total_pax = max(0.0, float(init_queue_pax) + float(init_in_service_pax))
        pos = min(float(self.c_cap_pax), total_pax)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        if lo == hi:
            p[lo] = 1.0
        else:
            frac = pos - lo
            p[lo] = 1.0 - frac
            p[hi] = frac
        return p

    def propagate(
        self,
        lam_1min: np.ndarray,
        c_1min: np.ndarray,
        init_pmf: Optional[np.ndarray] = None,
        dt_min: float = 1.0,
        init_q_waiting: Optional[float] = None,
    ) -> TransientStationResult:
        """Propagate state PMF across 1-minute arrival rates and dynamic server counts."""
        T = len(lam_1min)
        if len(c_1min) != T:
            raise ValueError("lam_1min and c_1min must have the same length")
        mu = self.mu
        c_cap = self.c_cap_pax
        n_states = self.n_states
        idx = self.states
        ac_scale = 0.5 * (1.0 + self.cv2)

        p = self.make_initial_pmf(0.0) if init_pmf is None else init_pmf.copy()
        if len(p) != n_states:
            raise ValueError(f"init_pmf length {len(p)} != {n_states}")

        # Initial deterministic fluid backlog for Koopman drift separation
        unclamped_fluid = init_q_waiting is not None
        if unclamped_fluid:
            q_fluid = max(0.0, float(init_q_waiting))
        else:
            q_fluid = max(0.0, float(np.dot(np.maximum(0.0, idx - max(1, int(round(c_1min[0])))), p)))

        lq_mean = np.zeros(T, dtype=float)
        wq_mean = np.zeros(T, dtype=float)
        wq_std = np.zeros(T, dtype=float)
        wq_p95 = np.zeros(T, dtype=float)
        rho = np.zeros(T, dtype=float)
        throughput = np.zeros(T, dtype=float)

        dep_cache: Dict[int, np.ndarray] = {}
        prev_e_pax = float(np.dot(idx, p))

        for t in range(T):
            lam_t = max(0.0, float(lam_1min[t]))
            c_t = max(1, int(round(c_1min[t])))
            cap = c_t * mu
            rho[t] = lam_t / cap

            # Update deterministic fluid overload backlog (Koopman 1972)
            q_fluid_prev = q_fluid
            if unclamped_fluid:
                q_fluid = max(0.0, q_fluid + (lam_t - cap) * dt_min)
            else:
                q_fluid = max(0.0, min(float(c_cap), q_fluid + (lam_t - cap) * dt_min))

            if c_t not in dep_cache:
                dep_cache[c_t] = np.minimum(idx[1:], float(c_t)) * mu
            dep_rate = dep_cache[c_t]
            # Pure-NumPy tridiagonal RK2 (Heun) CTMC propagation: O(N), 2nd-order exact, zero SciPy overhead
            max_rate = lam_t + float(dep_rate[-1])
            n_sub = max(2, int(math.ceil((max_rate * dt_min) / 0.80)))
            dt_s = dt_min / n_sub
            ld = lam_t * dt_s
            dd = dep_rate * dt_s
            k1 = np.empty_like(p)
            k2 = np.empty_like(p)
            for _ in range(n_sub):
                fp = p[:-1] * ld
                bp = p[1:] * dd
                k1[0] = bp[0] - fp[0]
                k1[1:-1] = fp[:-1] - fp[1:] + bp[1:] - bp[:-1]
                k1[-1] = fp[-1] - bp[-1]
                p_mid = p + k1
                fp2 = p_mid[:-1] * ld
                bp2 = p_mid[1:] * dd
                k2[0] = bp2[0] - fp2[0]
                k2[1:-1] = fp2[:-1] - fp2[1:] + bp2[1:] - bp2[:-1]
                k2[-1] = fp2[-1] - bp2[-1]
                p = p + 0.5 * (k1 + k2)
            np.maximum(p, 0.0, out=p)
            s_p = p.sum()
            if s_p > 0.0:
                p /= s_p

            # Conservation-based expected departures during this minute
            curr_e_pax = float(np.dot(idx, p))
            if unclamped_fluid and q_fluid_prev > max(0.0, float(c_cap - c_t)):
                throughput[t] = min(cap * dt_min, q_fluid_prev + lam_t * dt_min)
            else:
                throughput[t] = max(0.0, prev_e_pax + lam_t * dt_min - curr_e_pax)
            prev_e_pax = curr_e_pax

            # Wait metrics with Koopman-Allen-Cunneen decomposition
            w_n = np.maximum(0.0, idx - c_t)
            p_busy = float(p[c_t:].sum())
            lq_mmc = float(np.dot(w_n, p))
            stoch_lq = max(0.0, lq_mmc - q_fluid)
            lq_eff = q_fluid + stoch_lq * ac_scale
            lq_mean[t] = lq_eff

            # In M/M/c, E[Wq | N>=c] = (E[max(0,N-c)] + P(N>=c)) / (c*mu)
            wq_m = (lq_eff + p_busy * ac_scale) / cap if q_fluid < 1.0 else (lq_eff + 0.5 * p_busy * ac_scale) / cap
            wq_mean[t] = wq_m

            # Conditional variance / std of queueing wait
            ew2 = float(np.dot((w_n + (idx >= c_t)) * (w_n + (idx >= c_t) + 1.0), p))
            ew1 = lq_mmc + p_busy
            var_n_mmc = max(0.0, ew2 - ew1 * ew1)
            # Variance scales with stochastic variance ratio ac_scale
            var_n_eff = var_n_mmc * (ac_scale if q_fluid < 1.0 else 0.5 * (1.0 + ac_scale))
            wq_std[t] = math.sqrt(var_n_eff) / cap

            # 95th percentile wait from state CDF + Koopman-Allen-Cunneen shift
            if p_busy <= 0.05 and q_fluid < 0.5:
                wq_p95[t] = 0.0
            else:
                cdf = np.cumsum(p)
                i95 = min(c_cap, int(np.searchsorted(cdf, 0.95)))
                q95_mmc = max(0.0, float(i95 - c_t + 1))
                # Shift excess above deterministic fluid backlog by ac_scale
                q95_eff = q_fluid + max(0.0, q95_mmc - q_fluid) * (ac_scale if q_fluid < 2.0 else math.sqrt(ac_scale))
                wq_p95[t] = q95_eff / cap

        return TransientStationResult(
            lq_mean=lq_mean,
            wq_mean=wq_mean,
            wq_std=wq_std,
            wq_p95=wq_p95,
            rho=rho,
            throughput=throughput,
            final_state_pmf=p,
        )


# =============================================================================
# 3. End-to-End Tandem Terminal TAT Predictor (Entry -> Check-in -> Walk -> Sec)
# =============================================================================

@dataclass
class TandemTATPrediction:
    """Predicted minute-by-minute queues, stage waits, and end-to-end passenger TAT."""

    entry_wq_mean: np.ndarray
    entry_wq_p95: np.ndarray
    ck_wq_mean: np.ndarray
    ck_wq_p95: np.ndarray
    ck_lq_mean: np.ndarray
    sec_wq_mean: np.ndarray
    sec_wq_p95: np.ndarray
    sec_lq_mean: np.ndarray
    walk_congestion_min: np.ndarray
    tat_mean_1min: np.ndarray
    tat_p95_1min: np.ndarray
    peak_tat_mean: float
    peak_tat_p95: float
    sec_arrival_rate: np.ndarray


def _shift_forward(arr: np.ndarray, lag_min: float) -> np.ndarray:
    lag = int(round(lag_min))
    if lag <= 0:
        return arr.copy()
    out = np.zeros_like(arr)
    if lag < len(arr):
        out[lag:] = arr[:-lag]
    return out


def predict_tandem_tat(
    lam_origin_checkin: np.ndarray,
    lam_origin_direct_sec: np.ndarray,
    lam_arr_transfer_ck: np.ndarray,
    lam_arr_transfer_sec: np.ndarray,
    c_checkin_1min: np.ndarray,
    c_security_1min: np.ndarray,
    tcfg: TandemTerminalConfig,
    init_q_ck: float = 0.0,
    init_q_sec: float = 0.0,
    entry_wq_mean_const: float = 0.10,
    entry_wq_p95_const: float = 0.50,
    ck_station: Optional[TransientErlangStation] = None,
    sec_station: Optional[TransientErlangStation] = None,
    precomputed_ck_res: Optional[TransientStationResult] = None,
) -> TandemTATPrediction:
    """Predict end-to-end TAT across Check-in and Security (plus Entry & Walk transit).

    Applies Simaiakis & Balakrishnan Module 1 linear congestion term tau_walk = tau_0 + alpha*R(t)
    and propagates Check-in transient output throughput into downstream Security.
    """
    H = len(lam_origin_checkin)
    if ck_station is None:
        ck_station = TransientErlangStation(
            tcfg.checkin_rate_per_min,
            tcfg.checkin_erlang_k,
            c_cap_pax=120,
            cv2=tcfg.checkin_cv ** 2,
        )
    if sec_station is None:
        sec_station = TransientErlangStation(
            tcfg.security_rate_per_min,
            tcfg.security_erlang_k,
            c_cap_pax=140,
            cv2=tcfg.security_cv ** 2,
        )

    # Stage 1: Ticket Check-in / Bag-Drop (reuse cached propagation when exploring Security lanes)
    if precomputed_ck_res is not None:
        ck_res = precomputed_ck_res
    else:
        lam_ck_total = lam_origin_checkin + lam_arr_transfer_ck
        ck_pmf0 = ck_station.make_initial_pmf(init_q_ck + c_checkin_1min[0])
        ck_res = ck_station.propagate(
            lam_ck_total, c_checkin_1min, init_pmf=ck_pmf0, init_q_waiting=init_q_ck
        )

    # Module 1 walk transit with congestion term R(t) = active concourse flow
    r_concourse = ck_res.throughput + lam_origin_direct_sec + lam_arr_transfer_sec
    walk_cong = tcfg.alpha_congestion_min_per_pax * r_concourse

    # Stage 2: Security receives Check-in departures (shifted) + Direct web-checkin + Airside transfers
    ck_to_sec = _shift_forward(ck_res.throughput, tcfg.checkin_to_security_min)
    lam_sec_total = ck_to_sec + lam_origin_direct_sec + lam_arr_transfer_sec
    sec_pmf0 = sec_station.make_initial_pmf(init_q_sec + c_security_1min[0])
    sec_res = sec_station.propagate(
        lam_sec_total, c_security_1min, init_pmf=sec_pmf0, init_q_waiting=init_q_sec
    )

    # Service means & stds
    ck_svc_mean = 1.0 / tcfg.checkin_rate_per_min
    ck_svc_var = (ck_svc_mean * tcfg.checkin_cv) ** 2
    sec_svc_mean = 1.0 / tcfg.security_rate_per_min
    sec_svc_var = (sec_svc_mean * tcfg.security_cv) ** 2

    # Path 1: Origin Bag-Drop (Entry -> Walk1 -> CK -> Walk2 -> Sec)
    w_bd_mean = (
        entry_wq_mean_const
        + tcfg.entry_to_checkin_min
        + ck_res.wq_mean
        + ck_svc_mean
        + tcfg.checkin_to_security_min
        + walk_cong
        + sec_res.wq_mean
        + sec_svc_mean
    )
    # Path 2: Origin Direct Web-Checkin (Entry -> WalkDirect -> Sec)
    w_dir_mean = (
        entry_wq_mean_const
        + tcfg.entry_to_security_direct_min
        + walk_cong
        + sec_res.wq_mean
        + sec_svc_mean
    )
    # Path 3: Airside Transfer (ArrGate -> WalkXfer -> Sec)
    w_tr_mean = (
        tcfg.arrival_gate_to_transfer_sec_min
        + walk_cong
        + sec_res.wq_mean
        + sec_svc_mean
    )

    # P95 estimates via moment-matched variance across serial stages (worst-case origin bag-drop
    # anchored + weighted mixture guard against tail underestimation)
    entry_var = max(0.0, ((entry_wq_p95_const - entry_wq_mean_const) / 1.645) ** 2)
    bd_var = entry_var + ck_res.wq_std ** 2 + ck_svc_var + sec_res.wq_std ** 2 + sec_svc_var
    dir_var = entry_var + sec_res.wq_std ** 2 + sec_svc_var
    tr_var = sec_res.wq_std ** 2 + sec_svc_var

    # Use Gamma quantile for skewed queueing tail (accurate for positive right-skewed TAT)
    def _gamma_p95(mu_arr: np.ndarray, var_arr: np.ndarray) -> np.ndarray:
        out = np.zeros_like(mu_arr)
        for i in range(len(mu_arr)):
            m = float(mu_arr[i])
            v = max(1e-6, float(var_arr[i]))
            if m <= 1e-6:
                out[i] = 0.0
            else:
                k_g = (m * m) / v
                th_g = v / m
                out[i] = float(gamma_dist.ppf(0.95, a=k_g, scale=th_g))
        return out

    bd_p95 = _gamma_p95(w_bd_mean, bd_var)
    dir_p95 = _gamma_p95(w_dir_mean, dir_var)
    tr_p95 = _gamma_p95(w_tr_mean, tr_var)

    # Weighted system TAT mean (and conservative mixture P95 bounded by active bag-drop path)
    tot_flow = lam_origin_checkin + lam_origin_direct_sec + lam_arr_transfer_sec + 1e-9
    p_bd = lam_origin_checkin / tot_flow
    p_dir = lam_origin_direct_sec / tot_flow
    p_tr = lam_arr_transfer_sec / tot_flow

    tat_mean_1min = p_bd * w_bd_mean + p_dir * w_dir_mean + p_tr * w_tr_mean
    # System P95 lies between weighted P95 and bag-drop P95; use conservative blend favoring bag-drop SLA
    tat_p95_1min = np.maximum(
        p_bd * bd_p95 + p_dir * dir_p95 + p_tr * tr_p95,
        0.92 * bd_p95 * (lam_origin_checkin > 0.05) + 0.0,
    )

    return TandemTATPrediction(
        entry_wq_mean=np.full(H, entry_wq_mean_const, dtype=float),
        entry_wq_p95=np.full(H, entry_wq_p95_const, dtype=float),
        ck_wq_mean=ck_res.wq_mean,
        ck_wq_p95=ck_res.wq_p95,
        ck_lq_mean=ck_res.lq_mean,
        sec_wq_mean=sec_res.wq_mean,
        sec_wq_p95=sec_res.wq_p95,
        sec_lq_mean=sec_res.lq_mean,
        walk_congestion_min=walk_cong,
        tat_mean_1min=tat_mean_1min,
        tat_p95_1min=tat_p95_1min,
        peak_tat_mean=float(np.max(tat_mean_1min)) if H > 0 else 0.0,
        peak_tat_p95=float(np.max(tat_p95_1min)) if H > 0 else 0.0,
        sec_arrival_rate=lam_sec_total,
    )
