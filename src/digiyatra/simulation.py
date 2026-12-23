"""SimPy discrete-event simulation engine for DigiYatra and manual airport entry systems."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple
import numpy as np
import simpy

from digiyatra.arrivals import build_arrival_rate_curve, generate_homogeneous_arrivals, generate_nhpp_arrivals
from digiyatra.params import CostConfig, OutageConfig, PolicyConfig, ScenarioConfig, ServiceDistConfig, SLAConfig


@dataclass
class PassengerRecord:
    """Per-passenger simulation telemetry."""

    pid: int
    arrival_time: float
    orig_channel: str  # "D" or "M"
    assigned_channel: str  # "D" or "M"
    rerouted: bool = False
    service_start_time: Optional[float] = None
    departure_time: Optional[float] = None

    @property
    def wait_time(self) -> Optional[float]:
        if self.service_start_time is None:
            return None
        return self.service_start_time - self.arrival_time

    @property
    def system_time(self) -> Optional[float]:
        if self.departure_time is None:
            return None
        return self.departure_time - self.arrival_time


@dataclass
class ReplicationResult:
    """Aggregated telemetry from a single DES replication."""

    rep_id: int
    total_arrivals: int
    total_served: int
    in_system_at_end: int
    rerouted_count: int

    # Waiting times in minutes (all completed + queued wait lower-bounded at horizon)
    sys_wq_mean: float
    sys_wq_p95: float
    dy_wq_mean: float
    dy_wq_p95: float
    manual_wq_mean: float
    manual_wq_p95: float

    # Peak / outage-window waiting times in minutes
    outage_manual_wq_mean: float
    outage_manual_wq_p95: float
    recovery_time_min: float

    # Queue lengths & utilizations
    dy_lq_mean: float
    dy_lq_max: int
    manual_lq_mean: float
    manual_lq_max: int
    dy_util: float
    manual_util: float

    # Cost & gate-hours
    total_cost: float
    dy_gate_hours: float
    manual_gate_hours: float
    standby_idle_hours: float
    standby_active_hours: float
    hybrid_dy_hours: float
    hybrid_manual_hours: float
    switch_events: int

    # 1-minute telemetry series
    q_dy_series: np.ndarray
    q_manual_series: np.ndarray
    active_dy_series: np.ndarray
    active_manual_series: np.ndarray


@dataclass
class SimulationSummary:
    """Multi-replication summary with means, stds, and 95% confidence intervals."""

    n_reps: int
    metrics: Dict[str, Tuple[float, float, float]]  # name -> (mean, std, ci95_halfwidth)
    sla_normal_pass: bool
    sla_outage_pass: bool
    sla_overall_pass: bool
    mean_q_dy_series: np.ndarray
    mean_q_manual_series: np.ndarray
    mean_active_dy_series: np.ndarray
    mean_active_manual_series: np.ndarray

    def get(self, key: str) -> float:
        return self.metrics[key][0]


def sample_service_times(
    cfg: ServiceDistConfig,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Vectorized service-time sampler returning durations in minutes."""
    if n <= 0:
        return np.empty(0, dtype=float)

    mean_min = cfg.mean_sec / 60.0
    if cfg.dist == "exponential" or cfg.cv == 0.0:
        if cfg.cv == 0.0:
            base = np.full(n, mean_min, dtype=float)
        else:
            base = rng.exponential(scale=mean_min, size=n)
    elif cfg.dist == "gamma":
        shape = 1.0 / (cfg.cv ** 2)
        scale = mean_min * (cfg.cv ** 2)
        base = rng.gamma(shape=shape, scale=scale, size=n)
    elif cfg.dist in {"lognormal", "biometric_retry"}:
        sigma2 = np.log(1.0 + cfg.cv ** 2)
        sigma = float(np.sqrt(sigma2))
        mu = float(np.log(mean_min) - 0.5 * sigma2)
        base = rng.lognormal(mean=mu, sigma=sigma, size=n)
    else:
        raise ValueError(f"Unsupported dist: {cfg.dist}")

    if cfg.dist == "biometric_retry" and cfg.retry_prob > 0.0 and cfg.retry_extra_sec > 0.0:
        retry_mask = rng.uniform(0.0, 1.0, size=n) < cfg.retry_prob
        n_retry = int(np.sum(retry_mask))
        if n_retry > 0:
            extra_mean = cfg.retry_extra_sec / 60.0
            # Gamma extra delay with CV=0.5 around retry_extra_sec
            base[retry_mask] += rng.gamma(shape=4.0, scale=extra_mean / 4.0, size=n_retry)

    return np.maximum(base, 1e-5)


class _DynamicChannelPool:
    """Non-preemptive FIFO multi-server pool supporting dynamic capacity changes."""

    def __init__(
        self,
        env: simpy.Environment,
        initial_capacity: int,
        service_time_fn,
    ) -> None:
        self.env = env
        self.target_capacity = max(0, initial_capacity)
        self.busy = 0
        self.queue: Deque[PassengerRecord] = deque()
        self._service_time_fn = service_time_fn
        self.busy_area = 0.0
        self.queue_area = 0.0
        self.max_queue = 0
        self._last_t = 0.0

    def _accumulate(self) -> None:
        now = self.env.now
        dt = now - self._last_t
        if dt > 0.0:
            self.busy_area += self.busy * dt
            self.queue_area += len(self.queue) * dt
            self._last_t = now
        if len(self.queue) > self.max_queue:
            self.max_queue = len(self.queue)

    def finalize_areas(self, horizon: float) -> None:
        dt = horizon - self._last_t
        if dt > 0.0:
            self.busy_area += self.busy * dt
            self.queue_area += len(self.queue) * dt
            self._last_t = horizon
        if len(self.queue) > self.max_queue:
            self.max_queue = len(self.queue)

    def set_capacity(self, new_capacity: int) -> None:
        self._accumulate()
        self.target_capacity = max(0, int(new_capacity))
        self._dispatch()

    def submit(self, pax: PassengerRecord) -> None:
        self._accumulate()
        self.queue.append(pax)
        if len(self.queue) > self.max_queue:
            self.max_queue = len(self.queue)
        self._dispatch()

    def pop_all_waiting(self) -> List[PassengerRecord]:
        self._accumulate()
        waiting = list(self.queue)
        self.queue.clear()
        return waiting

    def _dispatch(self) -> None:
        while self.busy < self.target_capacity and self.queue:
            pax = self.queue.popleft()
            self.busy += 1
            pax.service_start_time = self.env.now
            self.env.process(self._serve(pax))

    def _serve(self, pax: PassengerRecord):
        svc = self._service_time_fn(pax)
        yield self.env.timeout(svc)
        self._accumulate()
        pax.departure_time = self.env.now
        self.busy -= 1
        self._dispatch()


class AirportEntrySimulator:
    """Discrete-event simulation of parallel DigiYatra and Manual entry channels."""

    def __init__(self, scenario: ScenarioConfig) -> None:
        self.scenario = scenario
        self.rate_curve = build_arrival_rate_curve(
            scenario.archetype, scenario.demand_regime, dt_min=1.0
        )

    def _build_rep_rngs(self, rep_id: int) -> Dict[str, np.random.Generator]:
        ss = np.random.SeedSequence([self.scenario.base_seed, rep_id])
        children = ss.spawn(4)
        return {
            "arrival": np.random.default_rng(children[0]),
            "class": np.random.default_rng(children[1]),
            "svc_d": np.random.default_rng(children[2]),
            "svc_m": np.random.default_rng(children[3]),
        }

    def run_replication(
        self,
        rep_id: int,
        stationary_rate: Optional[float] = None,
        horizon_override: Optional[float] = None,
    ) -> ReplicationResult:
        """Execute a single replication under Common Random Numbers."""
        sc = self.scenario
        horizon = float(horizon_override if horizon_override is not None else sc.archetype.horizon_minutes)
        rngs = self._build_rep_rngs(rep_id)

        if stationary_rate is not None:
            arr_times = generate_homogeneous_arrivals(stationary_rate, horizon, rngs["arrival"])
        else:
            arr_times = generate_nhpp_arrivals(self.rate_curve, horizon, rngs["arrival"], dt_min=1.0)

        n_arr = len(arr_times)
        is_dy = rngs["class"].uniform(0.0, 1.0, size=n_arr) < sc.adoption_share
        svc_d_times = sample_service_times(sc.service_digiyatra, n_arr, rngs["svc_d"])
        svc_m_times = sample_service_times(sc.service_manual, n_arr, rngs["svc_m"])

        env = simpy.Environment()
        pol = sc.policy
        out = sc.outage

        # Dynamic state variables
        outage_active = False
        outage_detected = False
        standby_active = 0  # 0 or pol.c_standby
        hybrid_manual = 0   # 0 .. pol.c_hybrid assigned to Manual
        mobilization_pending = False
        switch_pending = False
        last_mode_change_t = -1e9
        switch_events = 0

        # Exact continuous gate-hour area accumulators
        last_cost_t = 0.0
        area_dy_base = 0.0
        area_manual_base = 0.0
        area_standby_idle = 0.0
        area_standby_active = 0.0
        area_hybrid_dy = 0.0
        area_hybrid_manual = 0.0
        area_dy_operational = 0.0
        area_manual_operational = 0.0

        def current_operational_caps() -> Tuple[int, int]:
            dy_nom = pol.c_digiyatra + (pol.c_hybrid - hybrid_manual)
            if outage_active:
                dy_op = int(np.floor((1.0 - out.severity) * dy_nom))
            else:
                dy_op = dy_nom
            m_op = pol.c_manual + standby_active + hybrid_manual
            return dy_op, m_op

        def record_cost_area() -> None:
            nonlocal last_cost_t, area_dy_base, area_manual_base, area_standby_idle
            nonlocal area_standby_active, area_hybrid_dy, area_hybrid_manual
            nonlocal area_dy_operational, area_manual_operational
            now = env.now
            dt = now - last_cost_t
            if dt > 0.0:
                dy_op, m_op = current_operational_caps()
                area_dy_base += pol.c_digiyatra * dt
                area_manual_base += pol.c_manual * dt
                area_standby_idle += (pol.c_standby - standby_active) * dt
                area_standby_active += standby_active * dt
                area_hybrid_dy += (pol.c_hybrid - hybrid_manual) * dt
                area_hybrid_manual += hybrid_manual * dt
                area_dy_operational += dy_op * dt
                area_manual_operational += m_op * dt
                last_cost_t = now

        dy_init, m_init = current_operational_caps()
        dy_pool = _DynamicChannelPool(env, dy_init, lambda p: float(svc_d_times[p.pid]))
        manual_pool = _DynamicChannelPool(env, m_init, lambda p: float(svc_m_times[p.pid]))

        def reroute_dy_queue() -> None:
            waiting = dy_pool.pop_all_waiting()
            for wp in waiting:
                wp.assigned_channel = "M"
                wp.rerouted = True
                manual_pool.submit(wp)

        def sync_pools() -> None:
            dy_op, m_op = current_operational_caps()
            dy_pool.set_capacity(dy_op)
            manual_pool.set_capacity(m_op)
            if outage_detected and dy_pool.target_capacity == 0 and dy_pool.queue:
                reroute_dy_queue()

        def mobilize_standby_proc():
            nonlocal standby_active, mobilization_pending, last_mode_change_t, switch_events
            yield env.timeout(pol.mobilization_lag_min)
            record_cost_area()
            standby_active = pol.c_standby
            mobilization_pending = False
            last_mode_change_t = env.now
            switch_events += 1
            sync_pools()

        def switch_hybrid_proc(to_manual: bool):
            nonlocal hybrid_manual, switch_pending, last_mode_change_t, switch_events
            yield env.timeout(pol.switching_lag_min)
            record_cost_area()
            hybrid_manual = pol.c_hybrid if to_manual else 0
            switch_pending = False
            last_mode_change_t = env.now
            switch_events += 1
            sync_pools()

        def policy_monitor_step() -> None:
            nonlocal standby_active, hybrid_manual, mobilization_pending, switch_pending
            nonlocal last_mode_change_t, switch_events
            complete_outage_detected = outage_detected and (dy_pool.target_capacity == 0)
            q_m = len(manual_pool.queue)
            q_d = len(dy_pool.queue)
            sc_cfg = pol.switching_curve

            if pol.policy_type == "standby_backup" and pol.c_standby > 0:
                need_on = complete_outage_detected or (q_m >= sc_cfg.q_on)
                can_off = (not complete_outage_detected) and (q_m <= sc_cfg.q_off) and (
                    env.now - last_mode_change_t >= sc_cfg.min_hold_min
                )
                if standby_active == 0 and not mobilization_pending and need_on:
                    mobilization_pending = True
                    env.process(mobilize_standby_proc())
                elif standby_active > 0 and can_off:
                    record_cost_area()
                    standby_active = 0
                    last_mode_change_t = env.now
                    switch_events += 1
                    sync_pools()

            elif pol.policy_type == "flexible_hybrid" and pol.c_hybrid > 0:
                need_manual = complete_outage_detected or (
                    q_m >= sc_cfg.q_on and (q_d < sc_cfg.q_on or complete_outage_detected)
                )
                can_restore = (not complete_outage_detected) and (q_m <= sc_cfg.q_off) and (
                    env.now - last_mode_change_t >= sc_cfg.min_hold_min
                )
                if hybrid_manual == 0 and not switch_pending and need_manual:
                    switch_pending = True
                    env.process(switch_hybrid_proc(True))
                elif hybrid_manual > 0 and not switch_pending and can_restore:
                    switch_pending = True
                    env.process(switch_hybrid_proc(False))

        def outage_controller():
            nonlocal outage_active, outage_detected
            if out.severity <= 0.0 or out.duration_min <= 0.0 or out.start_min >= horizon:
                return
            yield env.timeout(out.start_min)
            record_cost_area()
            outage_active = True
            sync_pools()

            det_wait = min(out.detection_lag_min, out.duration_min)
            if det_wait > 0.0:
                yield env.timeout(det_wait)
            if outage_active:
                outage_detected = True
                if dy_pool.target_capacity == 0:
                    reroute_dy_queue()
                policy_monitor_step()

            rem = max(0.0, out.duration_min - det_wait)
            if rem > 0.0:
                yield env.timeout(rem)
            record_cost_area()
            outage_active = False
            outage_detected = False
            sync_pools()
            policy_monitor_step()

        passengers: List[PassengerRecord] = []

        def arrival_feeder():
            for pid in range(n_arr):
                t_arr = float(arr_times[pid])
                if t_arr > env.now:
                    yield env.timeout(t_arr - env.now)
                orig = "D" if bool(is_dy[pid]) else "M"
                assigned = orig
                rerouted = False

                if orig == "D":
                    if outage_detected and dy_pool.target_capacity == 0:
                        assigned = "M"
                        rerouted = True
                    elif (
                        outage_detected
                        and out.reroute_on_partial
                        and len(dy_pool.queue) > 2 * max(1, dy_pool.target_capacity)
                        and len(manual_pool.queue) < len(dy_pool.queue)
                    ):
                        assigned = "M"
                        rerouted = True

                pax = PassengerRecord(
                    pid=pid,
                    arrival_time=t_arr,
                    orig_channel=orig,
                    assigned_channel=assigned,
                    rerouted=rerouted,
                )
                passengers.append(pax)
                if assigned == "D":
                    dy_pool.submit(pax)
                else:
                    manual_pool.submit(pax)

                if pol.policy_type != "fixed":
                    policy_monitor_step()

        n_bins = int(np.ceil(horizon))
        q_dy_series = np.zeros(n_bins, dtype=float)
        q_manual_series = np.zeros(n_bins, dtype=float)
        active_dy_series = np.zeros(n_bins, dtype=float)
        active_manual_series = np.zeros(n_bins, dtype=float)

        def telemetry_sampler():
            for minute in range(n_bins):
                if minute > 0:
                    yield env.timeout(1.0)
                q_dy_series[minute] = len(dy_pool.queue)
                q_manual_series[minute] = len(manual_pool.queue)
                active_dy_series[minute] = dy_pool.target_capacity
                active_manual_series[minute] = manual_pool.target_capacity
                if pol.policy_type != "fixed":
                    policy_monitor_step()

        env.process(outage_controller())
        env.process(arrival_feeder())
        env.process(telemetry_sampler())
        env.run(until=horizon)

        record_cost_area()
        dy_pool.finalize_areas(horizon)
        manual_pool.finalize_areas(horizon)

        # Compute passenger wait metrics
        # Include passengers still waiting at horizon with lower-bound wait (horizon - arrival_time)
        dy_waits: List[float] = []
        manual_waits: List[float] = []
        sys_waits: List[float] = []
        outage_manual_waits: List[float] = []

        out_win_start = out.start_min
        out_win_end = out.start_min + out.duration_min + 30.0
        total_served = 0
        rerouted_count = 0

        for pax in passengers:
            if pax.departure_time is not None:
                total_served += 1
            if pax.rerouted:
                rerouted_count += 1
            w = pax.wait_time if pax.wait_time is not None else (horizon - pax.arrival_time)
            sys_waits.append(w)
            if pax.orig_channel == "D":
                dy_waits.append(w)
            if pax.assigned_channel == "M":
                manual_waits.append(w)
                if out.severity > 0.0 and out_win_start <= pax.arrival_time <= out_win_end:
                    outage_manual_waits.append(w)

        def stats(arr: List[float]) -> Tuple[float, float]:
            if not arr:
                return 0.0, 0.0
            a = np.asarray(arr, dtype=float)
            return float(np.mean(a)), float(np.percentile(a, 95))

        sys_mean, sys_p95 = stats(sys_waits)
        dy_mean, dy_p95 = stats(dy_waits)
        m_mean, m_p95 = stats(manual_waits)
        out_m_mean, out_m_p95 = stats(outage_manual_waits) if outage_manual_waits else (m_mean, m_p95)

        # Recovery time post-outage
        recovery_time = 0.0
        if out.severity > 0.0 and out.duration_min > 0.0:
            t_end_idx = int(np.ceil(out.start_min + out.duration_min))
            mu_m = sc.service_manual.effective_rate_per_min
            sla_m_mean = sc.sla.manual_mean_max_min
            if t_end_idx < n_bins:
                recovered_idx: Optional[int] = None
                consecutive = 0
                for idx in range(t_end_idx, n_bins):
                    cap = max(1.0, active_manual_series[idx])
                    est_wait = q_manual_series[idx] / (cap * mu_m)
                    q_ok = q_manual_series[idx] <= max(10.0, 2.0 * cap)
                    if est_wait <= sla_m_mean and q_ok:
                        consecutive += 1
                        if consecutive >= 5:
                            recovered_idx = idx - 4
                            break
                    else:
                        consecutive = 0
                if recovered_idx is not None:
                    recovery_time = float(max(0, recovered_idx - t_end_idx))
                else:
                    recovery_time = float(n_bins - t_end_idx)

        dy_gate_hr = area_dy_base / 60.0
        m_gate_hr = area_manual_base / 60.0
        sb_idle_hr = area_standby_idle / 60.0
        sb_act_hr = area_standby_active / 60.0
        hy_dy_hr = area_hybrid_dy / 60.0
        hy_m_hr = area_hybrid_manual / 60.0

        c_cfg = sc.costs
        total_cost = (
            dy_gate_hr * c_cfg.active_digiyatra_per_hr
            + m_gate_hr * c_cfg.active_manual_per_hr
            + sb_idle_hr * c_cfg.standby_idle_per_hr
            + sb_act_hr * c_cfg.standby_active_per_hr
            + hy_dy_hr * c_cfg.hybrid_dy_mode_per_hr
            + hy_m_hr * c_cfg.hybrid_manual_mode_per_hr
        )

        dy_util = (dy_pool.busy_area / area_dy_operational) if area_dy_operational > 0 else 0.0
        manual_util = (manual_pool.busy_area / area_manual_operational) if area_manual_operational > 0 else 0.0

        return ReplicationResult(
            rep_id=rep_id,
            total_arrivals=n_arr,
            total_served=total_served,
            in_system_at_end=n_arr - total_served,
            rerouted_count=rerouted_count,
            sys_wq_mean=sys_mean,
            sys_wq_p95=sys_p95,
            dy_wq_mean=dy_mean,
            dy_wq_p95=dy_p95,
            manual_wq_mean=m_mean,
            manual_wq_p95=m_p95,
            outage_manual_wq_mean=out_m_mean,
            outage_manual_wq_p95=out_m_p95,
            recovery_time_min=recovery_time,
            dy_lq_mean=dy_pool.queue_area / horizon,
            dy_lq_max=dy_pool.max_queue,
            manual_lq_mean=manual_pool.queue_area / horizon,
            manual_lq_max=manual_pool.max_queue,
            dy_util=dy_util,
            manual_util=manual_util,
            total_cost=total_cost,
            dy_gate_hours=dy_gate_hr,
            manual_gate_hours=m_gate_hr,
            standby_idle_hours=sb_idle_hr,
            standby_active_hours=sb_act_hr,
            hybrid_dy_hours=hy_dy_hr,
            hybrid_manual_hours=hy_m_hr,
            switch_events=switch_events,
            q_dy_series=q_dy_series,
            q_manual_series=q_manual_series,
            active_dy_series=active_dy_series,
            active_manual_series=active_manual_series,
        )

    def run(
        self,
        n_reps: int = 25,
        stationary_rate: Optional[float] = None,
        horizon_override: Optional[float] = None,
    ) -> SimulationSummary:
        """Run `n_reps` CRN replications and aggregate means, stds, and 95% CIs."""
        results = [
            self.run_replication(r, stationary_rate=stationary_rate, horizon_override=horizon_override)
            for r in range(n_reps)
        ]

        scalar_keys = [
            "total_arrivals",
            "total_served",
            "in_system_at_end",
            "rerouted_count",
            "sys_wq_mean",
            "sys_wq_p95",
            "dy_wq_mean",
            "dy_wq_p95",
            "manual_wq_mean",
            "manual_wq_p95",
            "outage_manual_wq_mean",
            "outage_manual_wq_p95",
            "recovery_time_min",
            "dy_lq_mean",
            "dy_lq_max",
            "manual_lq_mean",
            "manual_lq_max",
            "dy_util",
            "manual_util",
            "total_cost",
            "switch_events",
        ]

        metrics: Dict[str, Tuple[float, float, float]] = {}
        z = 1.96
        for k in scalar_keys:
            vals = np.asarray([getattr(res, k) for res in results], dtype=float)
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1)) if n_reps > 1 else 0.0
            ci = z * std / np.sqrt(n_reps) if n_reps > 1 else 0.0
            metrics[k] = (mean, std, float(ci))

        sla = self.scenario.sla
        normal_pass = (
            metrics["dy_wq_mean"][0] <= sla.digiyatra_mean_max_min
            and metrics["dy_wq_p95"][0] <= sla.digiyatra_p95_max_min
            and metrics["manual_wq_mean"][0] <= sla.manual_mean_max_min
            and metrics["manual_wq_p95"][0] <= sla.manual_p95_max_min
        )
        if self.scenario.outage.severity > 0.0:
            outage_pass = (
                metrics["outage_manual_wq_p95"][0] <= sla.outage_manual_p95_max_min
                and metrics["recovery_time_min"][0] <= sla.outage_recovery_max_min
            )
            overall_pass = outage_pass and (
                metrics["dy_wq_mean"][0] <= sla.digiyatra_mean_max_min or self.scenario.outage.severity >= 1.0
            )
        else:
            outage_pass = True
            overall_pass = normal_pass

        mean_q_dy = np.mean([r.q_dy_series for r in results], axis=0)
        mean_q_m = np.mean([r.q_manual_series for r in results], axis=0)
        mean_act_dy = np.mean([r.active_dy_series for r in results], axis=0)
        mean_act_m = np.mean([r.active_manual_series for r in results], axis=0)

        return SimulationSummary(
            n_reps=n_reps,
            metrics=metrics,
            sla_normal_pass=normal_pass,
            sla_outage_pass=outage_pass,
            sla_overall_pass=overall_pass,
            mean_q_dy_series=mean_q_dy,
            mean_q_manual_series=mean_q_m,
            mean_active_dy_series=mean_act_dy,
            mean_active_manual_series=mean_act_m,
        )
