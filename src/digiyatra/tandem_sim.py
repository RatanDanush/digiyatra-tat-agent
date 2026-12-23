"""3-Stage Tandem Airport Terminal SimPy DES (Entry -> Check-In/Bag-Drop -> Security).

Supports:
- Origin departing passengers (from departing flight schedules + show-up curve)
- Inbound arriving transfer passengers (from arriving flight schedules + deplaning kernel)
- Non-preemptive dynamic lane pools with mobilization lags & 30-min minimum shift holds
- Closed-loop 15-minute controller callbacks (Static, Reactive, or Rolling-Horizon Gate Agent)
- Optional DigiYatra Entry outages and Security X-ray lane closures
- Strict CRN reproducibility and exact passenger mass conservation
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, List, Optional, Protocol, Tuple
import numpy as np
import simpy

from digiyatra.arrivals import generate_nhpp_arrivals
from digiyatra.params import ArchetypeConfig, OutageConfig, ServiceDistConfig
from digiyatra.schedules import FlightSchedule, TandemTerminalConfig, compute_tandem_arrival_curves
from digiyatra.simulation import sample_service_times


@dataclass
class TandemPassenger:
    """Per-passenger end-to-end telemetry across terminal stages."""

    pid: int
    pax_type: str  # "origin_bagdrop" | "origin_direct" | "transfer_recheck" | "transfer_airside"
    t_system_enter: float
    entry_channel: str = ""  # "D" | "M" | ""
    t_entry_start: Optional[float] = None
    t_entry_done: Optional[float] = None
    t_ck_arrive: Optional[float] = None
    t_ck_start: Optional[float] = None
    t_ck_done: Optional[float] = None
    t_sec_arrive: Optional[float] = None
    t_sec_start: Optional[float] = None
    t_sec_done: Optional[float] = None

    @property
    def tat_min(self) -> Optional[float]:
        if self.t_sec_done is None:
            return None
        return self.t_sec_done - self.t_system_enter

    @property
    def entry_wait(self) -> Optional[float]:
        if self.t_entry_start is None:
            return None
        return self.t_entry_start - self.t_system_enter

    @property
    def ck_wait(self) -> Optional[float]:
        if self.t_ck_start is None or self.t_ck_arrive is None:
            return None
        return self.t_ck_start - self.t_ck_arrive

    @property
    def sec_wait(self) -> Optional[float]:
        if self.t_sec_start is None or self.t_sec_arrive is None:
            return None
        return self.t_sec_start - self.t_sec_arrive


@dataclass
class ControlObservation:
    """Live state snapshot passed to a gate controller every 15-minute epoch."""

    epoch_idx: int
    time_min: float
    q_entry_d: int
    q_entry_m: int
    q_ck: int
    q_sec: int
    open_ck: int
    open_sec: int
    min_allowed_ck: int  # respects 30-min shift hold locks
    min_allowed_sec: int
    max_avail_sec: int   # respects active security X-ray lane closures
    dy_outage_active: bool
    dy_outage_severity: float
    sec_outage_active: bool


class TandemController(Protocol):
    """Interface for Static, Reactive, and Predictive Gate Control Agent."""

    def reset(self) -> None: ...

    def decide(self, obs: ControlObservation) -> Tuple[int, int]: ...


@dataclass
class SecurityOutageConfig:
    """Optional partial Security X-ray/lane closure disruption."""

    lanes_down: int = 0
    start_min: float = 120.0
    duration_min: float = 60.0

    def active_down(self, t: float) -> int:
        if self.lanes_down <= 0 or self.duration_min <= 0.0:
            return 0
        if self.start_min <= t < self.start_min + self.duration_min:
            return self.lanes_down
        return 0


@dataclass
class TandemSimResult:
    """Aggregated telemetry from a single tandem terminal DES replication."""

    rep_id: int
    total_origin_arrivals: int
    total_transfer_arrivals: int
    total_served: int
    in_system_at_end: int

    tat_mean_min: float
    tat_p95_min: float
    origin_tat_p95_min: float
    transfer_tat_p95_min: float
    ck_sec_tat_p95_min: float

    entry_wq_mean_min: float
    entry_wq_p95_min: float
    ck_wq_mean_min: float
    ck_wq_p95_min: float
    sec_wq_mean_min: float
    sec_wq_p95_min: float

    pct_windows_under_15m: float
    checkin_lane_hours: float
    security_lane_hours: float
    total_staffing_cost: float
    total_switch_events: int

    # 1-minute telemetry series
    q_ck_series: np.ndarray
    q_sec_series: np.ndarray
    open_ck_series: np.ndarray
    open_sec_series: np.ndarray
    rolling_tat_p95_15m: np.ndarray  # length = horizon / 15
    decision_log: List[Any] = field(default_factory=list)


class _FIFOStageServer:
    """Non-preemptive dynamic multi-server FIFO queue with configurable open lag."""

    def __init__(
        self,
        env: simpy.Environment,
        name: str,
        initial_servers: int,
        open_lag_min: float,
        svc_sampler: Callable[[int], float],
        on_start: Callable[[TandemPassenger, float], None],
        on_complete: Callable[[TandemPassenger, float], None],
    ) -> None:
        self.env = env
        self.name = name
        self.target = max(0, int(initial_servers))
        self.open_lag_min = float(open_lag_min)
        self.active_idle = 0
        self.busy = 0
        self.opening_in_progress = 0
        self.queue: Deque[TandemPassenger] = deque()
        self.svc_sampler = svc_sampler
        self.on_start = on_start
        self.on_complete = on_complete
        self.switch_events = 0
        self.server_minutes_accum = 0.0
        self.last_area_t = 0.0

        # Track open times for shift hold enforcement (oldest->newest or newest timestamps)
        self._open_epochs: List[float] = [0.0] * self.target
        for _ in range(self.target):
            self.active_idle += 1

    @property
    def total_available(self) -> int:
        return self.active_idle + self.busy + self.opening_in_progress

    def _update_area(self) -> None:
        now = self.env.now
        dt = now - self.last_area_t
        if dt > 0:
            self.server_minutes_accum += (self.active_idle + self.busy) * dt
            self.last_area_t = now

    def queue_len(self) -> int:
        return len(self.queue)

    def min_allowed_under_hold(self, now: float, min_hold_min: float, hard_min: int) -> int:
        """Return minimum lane count allowed without closing a lane held < min_hold_min."""
        locked = sum(1 for t_open in self._open_epochs if (now - t_open) < min_hold_min - 1e-6)
        return max(hard_min, locked)

    def set_target(self, new_target: int, immediate: bool = False) -> None:
        new_target = max(0, int(new_target))
        if new_target == self.target:
            return
        self._update_area()
        now = self.env.now
        if new_target > self.target:
            delta = new_target - self.target
            self.switch_events += delta
            self.target = new_target
            for _ in range(delta):
                self._open_epochs.append(now)
                if immediate or self.open_lag_min <= 0.0:
                    self.active_idle += 1
                    self._try_dispatch()
                else:
                    self.opening_in_progress += 1
                    self.env.process(self._delayed_open(self.open_lag_min))
        else:
            delta = self.target - new_target
            self.switch_events += delta
            self.target = new_target
            # Release idle servers immediately; busy servers retire non-preemptively on finish
            if delta <= len(self._open_epochs):
                self._open_epochs = self._open_epochs[:new_target]
            to_drop_idle = min(delta, self.active_idle)
            self.active_idle -= to_drop_idle

    def _delayed_open(self, lag: float):
        yield self.env.timeout(lag)
        self._update_area()
        self.opening_in_progress = max(0, self.opening_in_progress - 1)
        if self.active_idle + self.busy < self.target:
            self.active_idle += 1
            self._try_dispatch()

    def enqueue(self, pax: TandemPassenger) -> None:
        self.queue.append(pax)
        self._try_dispatch()

    def _try_dispatch(self) -> None:
        while self.active_idle > 0 and self.queue:
            self.active_idle -= 1
            self.busy += 1
            pax = self.queue.popleft()
            self.env.process(self._serve(pax))

    def _serve(self, pax: TandemPassenger):
        t_start = self.env.now
        self.on_start(pax, t_start)
        dur = max(1e-4, float(self.svc_sampler(pax.pid)))
        yield self.env.timeout(dur)
        self._update_area()
        self.busy -= 1
        self.on_complete(pax, self.env.now)
        # Non-preemptive retirement if over target
        if self.active_idle + self.busy >= self.target:
            pass
        else:
            self.active_idle += 1
            self._try_dispatch()

    def finalize_area(self, horizon: float) -> float:
        dt = horizon - self.last_area_t
        if dt > 0:
            self.server_minutes_accum += (self.active_idle + self.busy) * dt
            self.last_area_t = horizon
        return self.server_minutes_accum / 60.0


def _dy_sev_at(outage: OutageConfig, t: float) -> float:
    if outage.severity <= 0.0 or outage.duration_min <= 0.0:
        return 0.0
    if outage.start_min <= t < outage.start_min + outage.duration_min:
        return float(outage.severity)
    return 0.0


def _sample_erlang(mean_sec: float, k: int, n: int, rng: np.random.Generator) -> np.ndarray:
    if n <= 0:
        return np.empty(0, dtype=float)
    mean_min = mean_sec / 60.0
    scale = mean_min / max(1, k)
    return rng.gamma(shape=float(k), scale=scale, size=n)


class TandemTerminalSimulator:
    """CRN-reproducible 3-stage SimPy DES (Entry -> Check-in/Bag-Drop -> Security)."""

    def __init__(
        self,
        schedule: FlightSchedule,
        archetype: ArchetypeConfig,
        tcfg: TandemTerminalConfig,
        svc_dy: ServiceDistConfig,
        svc_manual: ServiceDistConfig,
        adoption_share: float = 0.50,
        demand_regime: str = "peak",
        dy_outage: Optional[OutageConfig] = None,
        sec_outage: Optional[SecurityOutageConfig] = None,
        base_seed: int = 20261220,
    ) -> None:
        self.schedule = schedule
        self.archetype = archetype
        self.tcfg = tcfg
        self.svc_dy = svc_dy
        self.svc_manual = svc_manual
        self.adoption_share = float(adoption_share)
        self.demand_regime = demand_regime
        self.dy_outage = dy_outage or OutageConfig(severity=0.0, start_min=120.0, duration_min=0.0)
        self.sec_outage = sec_outage or SecurityOutageConfig(lanes_down=0, start_min=120.0, duration_min=0.0)
        self.base_seed = int(base_seed)

        self.curves = compute_tandem_arrival_curves(schedule, archetype, tcfg, demand_regime=demand_regime)

    def run(
        self,
        controller: TandemController,
        n_reps: int = 1,
        target_tat_p95: Optional[float] = None,
    ) -> List[TandemSimResult]:
        sla_tat = float(self.tcfg.tat_p95_max_min if target_tat_p95 is None else target_tat_p95)
        results: List[TandemSimResult] = []
        for rep in range(n_reps):
            results.append(self._run_single(controller, rep_id=rep, sla_tat=sla_tat))
        return results

    def _run_single(self, controller: TandemController, rep_id: int, sla_tat: float) -> TandemSimResult:
        controller.reset()
        tcfg = self.tcfg
        horizon = float(self.schedule.horizon_minutes)
        n_mins = int(round(horizon))

        # Independent CRN RNG streams
        ss = np.random.SeedSequence([self.base_seed, rep_id])
        r_org, r_tr, r_cls, r_dy, r_man, r_ck, r_sec, r_rte = [
            np.random.default_rng(s) for s in ss.spawn(8)
        ]

        # Generate exact NHPP arrivals
        origin_times = generate_nhpp_arrivals(self.curves["lam_entry"], horizon, r_org)
        lam_tr_total = self.curves["lam_arr_transfer_sec"] + self.curves["lam_arr_transfer_checkin"]
        transfer_times = generate_nhpp_arrivals(lam_tr_total, horizon, r_tr)

        n_org = len(origin_times)
        n_tr = len(transfer_times)
        n_tot = n_org + n_tr

        # Pre-sample service times & routing draws
        dy_svcs = sample_service_times(self.svc_dy, n_org, r_dy)
        man_svcs = sample_service_times(self.svc_manual, n_org, r_man)
        is_dy = r_cls.random(n_org) < self.adoption_share
        is_bagdrop = r_rte.random(n_org) < tcfg.bag_drop_share
        is_tr_recheck = r_rte.random(n_tr) < tcfg.self_transfer_recheck_share

        ck_svcs = _sample_erlang(tcfg.checkin_mean_sec, tcfg.checkin_erlang_k, n_tot, r_ck)
        sec_svcs = _sample_erlang(tcfg.security_mean_sec, tcfg.security_erlang_k, n_tot, r_sec)

        env = simpy.Environment()
        records: List[TandemPassenger] = []

        # Telemetry arrays
        q_ck_series = np.zeros(n_mins, dtype=float)
        q_sec_series = np.zeros(n_mins, dtype=float)
        open_ck_series = np.zeros(n_mins, dtype=float)
        open_sec_series = np.zeros(n_mins, dtype=float)

        def _entry_done_cb(pax: TandemPassenger, t_now: float) -> None:
            pax.t_entry_done = t_now
            r_flow = len(srv_ck.queue) + len(srv_sec.queue)
            cong = tcfg.alpha_congestion_min_per_pax * r_flow
            if pax.pax_type == "origin_bagdrop":
                env.process(_walk_to_ck(pax, tcfg.entry_to_checkin_min + cong))
            else:
                env.process(_walk_to_sec(pax, tcfg.entry_to_security_direct_min + cong))

        def _ck_start_cb(pax: TandemPassenger, t_now: float) -> None:
            pax.t_ck_start = t_now

        def _ck_done_cb(pax: TandemPassenger, t_now: float) -> None:
            pax.t_ck_done = t_now
            r_flow = len(srv_ck.queue) + len(srv_sec.queue)
            cong = tcfg.alpha_congestion_min_per_pax * r_flow
            env.process(_walk_to_sec(pax, tcfg.checkin_to_security_min + cong))

        def _sec_start_cb(pax: TandemPassenger, t_now: float) -> None:
            pax.t_sec_start = t_now

        def _sec_done_cb(pax: TandemPassenger, t_now: float) -> None:
            pax.t_sec_done = t_now

        def _walk_to_ck(pax: TandemPassenger, walk_min: float):
            yield env.timeout(max(0.0, walk_min))
            pax.t_ck_arrive = env.now
            srv_ck.enqueue(pax)

        def _walk_to_sec(pax: TandemPassenger, walk_min: float):
            yield env.timeout(max(0.0, walk_min))
            pax.t_sec_arrive = env.now
            srv_sec.enqueue(pax)

        # Stage 0 Entry lane pools (fixed empirical entry bank)
        srv_dy = _FIFOStageServer(
            env,
            "entry_dy",
            tcfg.entry_dy_gates,
            open_lag_min=0.0,
            svc_sampler=lambda pid: dy_svcs[pid] * (2.0 if _dy_sev_at(self.dy_outage, env.now) == 0.5 else 1.0),
            on_start=lambda p, t: setattr(p, "t_entry_start", t),
            on_complete=_entry_done_cb,
        )
        srv_man = _FIFOStageServer(
            env,
            "entry_man",
            tcfg.entry_manual_gates,
            open_lag_min=0.0,
            svc_sampler=lambda pid: man_svcs[pid],
            on_start=lambda p, t: setattr(p, "t_entry_start", t),
            on_complete=_entry_done_cb,
        )

        # Initialize Stage 1 & Stage 2 servers via epoch-0 decision
        init_obs = ControlObservation(
            epoch_idx=0,
            time_min=0.0,
            q_entry_d=0,
            q_entry_m=0,
            q_ck=0,
            q_sec=0,
            open_ck=tcfg.checkin_min,
            open_sec=tcfg.security_min,
            min_allowed_ck=tcfg.checkin_min,
            min_allowed_sec=tcfg.security_min,
            max_avail_sec=tcfg.security_max - self.sec_outage.active_down(0.0),
            dy_outage_active=_dy_sev_at(self.dy_outage, 0.0) > 0.0,
            dy_outage_severity=_dy_sev_at(self.dy_outage, 0.0),
            sec_outage_active=self.sec_outage.active_down(0.0) > 0,
        )
        init_ck, init_sec = controller.decide(init_obs)

        srv_ck = _FIFOStageServer(
            env,
            "checkin",
            init_ck,
            open_lag_min=tcfg.checkin_open_lag_min,
            svc_sampler=lambda pid: ck_svcs[pid],
            on_start=_ck_start_cb,
            on_complete=_ck_done_cb,
        )
        srv_sec = _FIFOStageServer(
            env,
            "security",
            init_sec,
            open_lag_min=tcfg.security_open_lag_min,
            svc_sampler=lambda pid: sec_svcs[pid],
            on_start=_sec_start_cb,
            on_complete=_sec_done_cb,
        )

        def _spawn_origin():
            prev = 0.0
            for idx, t_arr in enumerate(origin_times):
                dt = t_arr - prev
                if dt > 0:
                    yield env.timeout(dt)
                prev = t_arr
                ptype = "origin_bagdrop" if is_bagdrop[idx] else "origin_direct"
                pax = TandemPassenger(pid=idx, pax_type=ptype, t_system_enter=t_arr)
                records.append(pax)
                sev = _dy_sev_at(self.dy_outage, t_arr)
                if is_dy[idx] and sev < 1.0:
                    pax.entry_channel = "D"
                    srv_dy.enqueue(pax)
                else:
                    pax.entry_channel = "M"
                    srv_man.enqueue(pax)

        def _spawn_transfer():
            prev = 0.0
            for j, t_arr in enumerate(transfer_times):
                dt = t_arr - prev
                if dt > 0:
                    yield env.timeout(dt)
                prev = t_arr
                pid = n_org + j
                if is_tr_recheck[j]:
                    pax = TandemPassenger(pid=pid, pax_type="transfer_recheck", t_system_enter=t_arr)
                    records.append(pax)
                    pax.t_ck_arrive = t_arr
                    srv_ck.enqueue(pax)
                else:
                    pax = TandemPassenger(pid=pid, pax_type="transfer_airside", t_system_enter=t_arr)
                    records.append(pax)
                    env.process(_walk_to_sec(pax, tcfg.arrival_gate_to_transfer_sec_min))

        def _control_loop():
            n_ep = int(np.ceil(horizon / tcfg.epoch_min))
            for ep in range(1, n_ep):
                yield env.timeout(tcfg.epoch_min)
                now = env.now
                sev = _dy_sev_at(self.dy_outage, now)
                sec_down = self.sec_outage.active_down(now)
                max_sec = max(1, tcfg.security_max - sec_down)
                obs = ControlObservation(
                    epoch_idx=ep,
                    time_min=now,
                    q_entry_d=srv_dy.queue_len(),
                    q_entry_m=srv_man.queue_len(),
                    q_ck=srv_ck.queue_len(),
                    q_sec=srv_sec.queue_len(),
                    open_ck=srv_ck.target,
                    open_sec=min(srv_sec.target, max_sec),
                    min_allowed_ck=srv_ck.min_allowed_under_hold(now, tcfg.min_hold_min, tcfg.checkin_min),
                    min_allowed_sec=min(
                        max_sec,
                        srv_sec.min_allowed_under_hold(now, tcfg.min_hold_min, tcfg.security_min),
                    ),
                    max_avail_sec=max_sec,
                    dy_outage_active=sev > 0.0,
                    dy_outage_severity=sev,
                    sec_outage_active=sec_down > 0,
                )
                tgt_ck, tgt_sec = controller.decide(obs)
                tgt_ck = int(np.clip(tgt_ck, tcfg.checkin_min, tcfg.checkin_max))
                tgt_sec = int(np.clip(tgt_sec, min(tcfg.security_min, max_sec), max_sec))
                srv_ck.set_target(tgt_ck)
                srv_sec.set_target(tgt_sec)

        def _telemetry_loop():
            for m in range(n_mins):
                q_ck_series[m] = srv_ck.queue_len()
                q_sec_series[m] = srv_sec.queue_len()
                open_ck_series[m] = srv_ck.active_idle + srv_ck.busy
                open_sec_series[m] = srv_sec.active_idle + srv_sec.busy
                yield env.timeout(1.0)

        env.process(_spawn_origin())
        env.process(_spawn_transfer())
        env.process(_control_loop())
        env.process(_telemetry_loop())
        env.run(until=horizon)

        ck_hrs = srv_ck.finalize_area(horizon)
        sec_hrs = srv_sec.finalize_area(horizon)
        total_switches = srv_ck.switch_events + srv_sec.switch_events
        staffing_cost = (
            ck_hrs * tcfg.checkin_cost_per_hr
            + sec_hrs * tcfg.security_cost_per_hr
            + total_switches * tcfg.switch_cost_per_lane
        )

        # Compute TAT & per-stage metrics
        tats = [p.tat_min for p in records if p.tat_min is not None]
        org_tats = [p.tat_min for p in records if p.tat_min is not None and p.pax_type.startswith("origin")]
        tr_tats = [p.tat_min for p in records if p.tat_min is not None and p.pax_type.startswith("transfer")]
        ck_sec_tats = [
            (p.t_sec_done - (p.t_ck_arrive if p.t_ck_arrive is not None else p.t_sec_arrive))
            for p in records
            if p.t_sec_done is not None and (p.t_ck_arrive is not None or p.t_sec_arrive is not None)
        ]

        entry_ws = [p.entry_wait for p in records if p.entry_wait is not None]
        ck_ws = [p.ck_wait for p in records if p.ck_wait is not None]
        sec_ws = [p.sec_wait for p in records if p.sec_wait is not None]

        # 15-min rolling P95 TAT by arrival window
        n_ep = int(np.ceil(horizon / tcfg.epoch_min))
        rolling_p95 = np.zeros(n_ep, dtype=float)
        win_buckets: List[List[float]] = [[] for _ in range(n_ep)]
        for p in records:
            if p.tat_min is not None:
                ep = min(n_ep - 1, max(0, int(p.t_system_enter // tcfg.epoch_min)))
                win_buckets[ep].append(p.tat_min)
        non_empty = 0
        passed_15 = 0
        for ep in range(n_ep):
            if win_buckets[ep]:
                val = float(np.percentile(win_buckets[ep], 95))
                rolling_p95[ep] = val
                non_empty += 1
                if val <= sla_tat:
                    passed_15 += 1

        total_served = len(tats)
        in_sys = len(records) - total_served
        decision_log = list(getattr(controller, "decision_log", []))

        return TandemSimResult(
            rep_id=rep_id,
            total_origin_arrivals=n_org,
            total_transfer_arrivals=n_tr,
            total_served=total_served,
            in_system_at_end=in_sys,
            tat_mean_min=float(np.mean(tats)) if tats else 0.0,
            tat_p95_min=float(np.percentile(tats, 95)) if tats else 0.0,
            origin_tat_p95_min=float(np.percentile(org_tats, 95)) if org_tats else 0.0,
            transfer_tat_p95_min=float(np.percentile(tr_tats, 95)) if tr_tats else 0.0,
            ck_sec_tat_p95_min=float(np.percentile(ck_sec_tats, 95)) if ck_sec_tats else 0.0,
            entry_wq_mean_min=float(np.mean(entry_ws)) if entry_ws else 0.0,
            entry_wq_p95_min=float(np.percentile(entry_ws, 95)) if entry_ws else 0.0,
            ck_wq_mean_min=float(np.mean(ck_ws)) if ck_ws else 0.0,
            ck_wq_p95_min=float(np.percentile(ck_ws, 95)) if ck_ws else 0.0,
            sec_wq_mean_min=float(np.mean(sec_ws)) if sec_ws else 0.0,
            sec_wq_p95_min=float(np.percentile(sec_ws, 95)) if sec_ws else 0.0,
            pct_windows_under_15m=(100.0 * passed_15 / max(1, non_empty)),
            checkin_lane_hours=ck_hrs,
            security_lane_hours=sec_hrs,
            total_staffing_cost=staffing_cost,
            total_switch_events=total_switches,
            q_ck_series=q_ck_series,
            q_sec_series=q_sec_series,
            open_ck_series=open_ck_series,
            open_sec_series=open_sec_series,
            rolling_tat_p95_15m=rolling_p95,
            decision_log=decision_log,
        )
