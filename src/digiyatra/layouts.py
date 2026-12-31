"""Multi-zone spatial terminal layout simulator (Entry -> Check-In -> Security -> Departure Gate).

Evaluates 4 ACRP Report 25 / IATA ADRM terminal layouts (L1-L4) for AMD T1 and BLR T1,
tracking BOTH Processing TAT (Entry -> Security, <= 15m P95) and full
Entry-to-Departure-Gate time (Entry -> Security -> Gate Walk, <= 20m P95),
plus optional per-passenger traces for 60-FPS HTML5 canvas timelapse animations.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import math
import numpy as np
import simpy
import yaml

from digiyatra.arrivals import generate_nhpp_arrivals
from digiyatra.gate_agent import TerminalGateControlAgent
from digiyatra.params import ArchetypeConfig, CONFIG_DIR, OutageConfig, ServiceDistConfig
from digiyatra.schedules import (
    FlightEvent,
    FlightSchedule,
    TandemTerminalConfig,
    compute_tandem_arrival_curves,
)
from digiyatra.simulation import sample_service_times
from digiyatra.tandem_sim import (
    ControlObservation,
    SecurityOutageConfig,
    TandemPassenger,
    _FIFOStageServer,
    _dy_sev_at,
    _sample_erlang,
)

LAYOUTS_CONFIG_PATH = CONFIG_DIR / "terminal_layouts.yaml"


@dataclass
class LayoutConfig:
    """Typed layout specification loaded from config/terminal_layouts.yaml."""

    layout_id: str
    short_label: str
    name: str
    archetype_name: str
    n_zones: int
    zone_shares: List[float]
    n_gates_per_zone: int
    pre_walk_dy_mult: float
    pre_walk_manual_mult: float
    has_travelator: bool
    walk_speed_mps: float
    travelator_speed_mps: float
    travelator_threshold_m: float
    post_sec_walk_min_m: float
    post_sec_walk_max_m: float
    min_lanes_per_zone_ck: int
    min_lanes_per_zone_sec: int
    processing_tat_p95_sla_min: float
    entry_to_gate_p95_sla_min: float
    alpha_corridor_congestion_min_per_pax: float
    summary: str
    pros: str
    cons: str


@dataclass
class PassengerTrace:
    """Compact per-passenger trajectory record across all terminal stages."""

    pid: int
    zone_id: int
    gate_idx: int
    pax_type: str
    entry_channel: str
    t_enter: float
    t_entry_start: Optional[float]
    t_entry_done: Optional[float]
    t_ck_arrive: Optional[float]
    t_ck_start: Optional[float]
    t_ck_done: Optional[float]
    t_sec_arrive: Optional[float]
    t_sec_start: Optional[float]
    t_sec_done: Optional[float]
    t_gate_arrive: Optional[float]
    post_sec_walk_min: float
    processing_tat_min: Optional[float]
    entry_to_gate_min: Optional[float]


@dataclass
class LayoutSimResult:
    """Aggregated dual-metric telemetry across all K zones of a terminal layout."""

    layout_id: str
    layout_name: str
    short_label: str
    archetype_name: str
    demand_scale: float
    n_zones: int
    total_origin_arrivals: int
    total_transfer_arrivals: int
    total_served: int
    in_system_at_end: int

    # Dual TAT metrics
    processing_tat_mean_min: float
    processing_tat_p95_min: float
    post_sec_walk_mean_min: float
    post_sec_walk_p95_min: float
    entry_to_gate_mean_min: float
    entry_to_gate_p95_min: float

    # Stacked time breakdown (mean minutes per completed passenger)
    entry_wq_mean_min: float
    pre_sec_walk_mean_min: float
    ck_wq_mean_min: float
    sec_wq_mean_min: float
    service_mean_min: float

    pct_windows_proc_under_15m: float
    pct_windows_e2g_under_20m: float

    # Aggregated staffing & cost across all K zones
    checkin_lane_hours: float
    security_lane_hours: float
    total_staffing_cost: float
    inr_cost_day: float
    total_switch_events: int

    # Per-zone 1-minute telemetry arrays & rolling 15-min P95 series
    zone_open_ck: List[np.ndarray]
    zone_open_sec: List[np.ndarray]
    zone_q_ck: List[np.ndarray]
    zone_q_sec: List[np.ndarray]
    rolling_proc_p95_15m: np.ndarray
    rolling_e2g_p95_15m: np.ndarray
    traces: List[PassengerTrace] = field(default_factory=list)


def _load_raw_layouts(path: Optional[str | Path] = None) -> Dict[str, Any]:
    cfg_path = Path(path) if path else LAYOUTS_CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def list_layout_ids(path: Optional[str | Path] = None) -> List[str]:
    """Return ordered list of layout identifiers defined in terminal_layouts.yaml."""
    raw = _load_raw_layouts(path)
    return list(raw["layouts"].keys())


def load_layout_config(
    layout_id: str,
    archetype_name: str,
    path: Optional[str | Path] = None,
) -> LayoutConfig:
    """Load typed LayoutConfig for a given layout ID and airport archetype."""
    raw = _load_raw_layouts(path)
    d = raw["layout_defaults"]
    if layout_id not in raw["layouts"]:
        raise KeyError(f"Unknown layout_id '{layout_id}'; available: {list(raw['layouts'].keys())}")
    L = raw["layouts"][layout_id]
    if archetype_name not in L["archetypes"]:
        raise KeyError(f"Archetype '{archetype_name}' missing under layout '{layout_id}'")
    a = L["archetypes"][archetype_name]
    shares = [float(s) for s in L["zone_shares"]]
    s_sum = sum(shares)
    shares = [s / s_sum for s in shares]
    return LayoutConfig(
        layout_id=layout_id,
        short_label=str(L["short_label"]),
        name=str(L["name"]),
        archetype_name=archetype_name,
        n_zones=int(L["n_zones"]),
        zone_shares=shares,
        n_gates_per_zone=int(L["n_gates_per_zone"]),
        pre_walk_dy_mult=float(L["pre_walk_dy_mult"]),
        pre_walk_manual_mult=float(L["pre_walk_manual_mult"]),
        has_travelator=bool(L["has_travelator"]),
        walk_speed_mps=float(d["walk_speed_mps"]),
        travelator_speed_mps=float(d["travelator_speed_mps"]),
        travelator_threshold_m=float(d["travelator_threshold_m"]),
        post_sec_walk_min_m=float(a["post_sec_walk_min_m"]),
        post_sec_walk_max_m=float(a["post_sec_walk_max_m"]),
        min_lanes_per_zone_ck=int(L["min_lanes_per_zone_ck"]),
        min_lanes_per_zone_sec=int(L["min_lanes_per_zone_sec"]),
        processing_tat_p95_sla_min=float(d["processing_tat_p95_sla_min"]),
        entry_to_gate_p95_sla_min=float(d["entry_to_gate_p95_sla_min"]),
        alpha_corridor_congestion_min_per_pax=float(d["alpha_corridor_congestion_min_per_pax"]),
        summary=str(L["summary"]),
        pros=str(L["pros"]),
        cons=str(L["cons"]),
    )


def compute_post_security_walk_min(
    dist_m: float,
    layout: LayoutConfig,
    corridor_pax: int = 0,
) -> float:
    """Compute post-security walk duration (min), with optional travelator assistance."""
    d = max(0.0, float(dist_m))
    v_walk = max(0.1, layout.walk_speed_mps * 60.0)  # m/min
    if layout.has_travelator and d > layout.travelator_threshold_m:
        thr = layout.travelator_threshold_m
        v_trav = max(v_walk, layout.travelator_speed_mps * 60.0)
        base_min = thr / v_walk + (d - thr) / v_trav
    else:
        base_min = d / v_walk
    cong = layout.alpha_corridor_congestion_min_per_pax * max(0, int(corridor_pax))
    return base_min + cong


def gate_distance_m(gate_idx: int, layout: LayoutConfig) -> float:
    """Deterministic distance (m) from zone security exit to boarding gate index."""
    if layout.n_gates_per_zone <= 1:
        return layout.post_sec_walk_min_m
    frac = float(np.clip(gate_idx, 0, layout.n_gates_per_zone - 1)) / float(layout.n_gates_per_zone - 1)
    return layout.post_sec_walk_min_m + frac * (layout.post_sec_walk_max_m - layout.post_sec_walk_min_m)


def scale_flight_schedule(schedule: FlightSchedule, demand_scale: float) -> FlightSchedule:
    """Scale passenger counts across all flights cleanly by demand_scale."""
    scale = max(0.1, float(demand_scale))
    if abs(scale - 1.0) < 1e-9:
        return schedule
    new_flights = [
        replace(f, passengers=max(10, int(round(f.passengers * scale))))
        for f in schedule.flights
    ]
    return FlightSchedule(
        archetype_name=schedule.archetype_name,
        start_hour=schedule.start_hour,
        horizon_minutes=schedule.horizon_minutes,
        flights=new_flights,
    )


def partition_schedule_for_zones(
    schedule: FlightSchedule,
    zone_shares: List[float],
    seed: int = 20261220,
) -> List[FlightSchedule]:
    """Deterministically partition a FlightSchedule across K zones matching zone_shares."""
    k = len(zone_shares)
    if k <= 1:
        return [schedule]
    shares = np.asarray(zone_shares, dtype=float)
    shares = shares / shares.sum()
    zone_flights: List[List[FlightEvent]] = [[] for _ in range(k)]

    # Weighted deficit allocation preserves exact flight waves per zone and exact total flights
    for mtype in ("departure", "arrival"):
        subset = [f for f in schedule.flights if f.movement_type == mtype]
        subset.sort(key=lambda x: (x.effective_min, x.flight_id))
        counts = np.zeros(k, dtype=float)
        for idx, f in enumerate(subset):
            target = (idx + 1) * shares
            z = int(np.argmax(target - counts))
            zone_flights[z].append(f)
            counts[z] += 1.0

    return [
        FlightSchedule(
            archetype_name=schedule.archetype_name,
            start_hour=schedule.start_hour,
            horizon_minutes=schedule.horizon_minutes,
            flights=sorted(zf, key=lambda x: (x.effective_min, x.flight_id)),
        )
        for zf in zone_flights
    ]


def _allocate_int_across_zones(total: int, shares: List[float], min_each: int = 1) -> List[int]:
    """Deterministically split an integer count across zones by largest share deficit."""
    k = len(shares)
    if k <= 1:
        return [max(min_each, int(total))]
    norm = np.asarray(shares, dtype=float)
    norm = norm / norm.sum()
    tot = max(k * min_each, int(total))
    alloc = np.full(k, min_each, dtype=int)
    remaining = tot - int(alloc.sum())
    if remaining <= 0:
        return alloc.tolist()
    ideal = norm * tot
    for _ in range(remaining):
        deficit = ideal - alloc
        z = int(np.argmax(deficit))
        alloc[z] += 1
    return alloc.tolist()


def _make_zone_tcfg(
    tcfg: TandemTerminalConfig,
    layout: LayoutConfig,
    zone_id: int,
    demand_scale: float,
) -> TandemTerminalConfig:
    """Scale Entry gates and Check-In/Security bounds fairly across ALL layouts (L1-L4)."""
    eff_share = float(layout.zone_shares[zone_id])
    cap_mult = max(1.0, float(demand_scale))

    # Identical terminal-wide Entry gate scaling across L1-L4 (eliminates L1/L2 starvation at 1.4x-1.8x)
    tot_dy = max(layout.n_zones, int(math.ceil(tcfg.entry_dy_gates * cap_mult)))
    tot_man = max(layout.n_zones, int(math.ceil(tcfg.entry_manual_gates * cap_mult)))
    dy_alloc = _allocate_int_across_zones(tot_dy, layout.zone_shares, min_each=1)
    man_alloc = _allocate_int_across_zones(tot_man, layout.zone_shares, min_each=1)

    # Identical *1.25 Check-In / Security lane cap headroom across ALL layouts (apples-to-apples surge comparison)
    ck_min = max(layout.min_lanes_per_zone_ck, int(round(tcfg.checkin_min * eff_share)))
    sec_min = max(layout.min_lanes_per_zone_sec, int(round(tcfg.security_min * eff_share)))
    ck_max = max(ck_min + 4, int(math.ceil(tcfg.checkin_max * eff_share * cap_mult * 1.25)))
    sec_max = max(sec_min + 3, int(math.ceil(tcfg.security_max * eff_share * cap_mult * 1.25)))

    return replace(
        tcfg,
        entry_dy_gates=dy_alloc[zone_id],
        entry_manual_gates=man_alloc[zone_id],
        checkin_min=ck_min,
        checkin_max=ck_max,
        security_min=sec_min,
        security_max=sec_max,
        static_peak_checkin=max(ck_min, int(math.ceil(tcfg.static_peak_checkin * eff_share))),
        static_peak_security=max(sec_min, int(math.ceil(tcfg.static_peak_security * eff_share))),
        reactive_ck_q_on=max(4, int(round(tcfg.reactive_ck_q_on * eff_share))),
        reactive_ck_q_off=max(1, int(round(tcfg.reactive_ck_q_off * eff_share))),
        reactive_sec_q_on=max(5, int(round(tcfg.reactive_sec_q_on * eff_share))),
        reactive_sec_q_off=max(1, int(round(tcfg.reactive_sec_q_off * eff_share))),
    )


@dataclass
class _SpatialPax:
    pax: TandemPassenger
    zone_id: int
    gate_idx: int
    pre_walk_min: float = 0.0
    post_sec_walk_min: float = 0.0
    t_gate_arrive: Optional[float] = None


class LayoutTerminalSimulator:
    """Multi-zone SimPy DES measuring Entry->Security TAT and Entry->Departure-Gate time."""

    def __init__(
        self,
        schedule: FlightSchedule,
        archetype: ArchetypeConfig,
        tcfg: TandemTerminalConfig,
        layout: LayoutConfig,
        svc_dy: ServiceDistConfig,
        svc_manual: ServiceDistConfig,
        adoption_share: float = 0.50,
        demand_regime: str = "peak",
        demand_scale: float = 1.0,
        dy_outage: Optional[OutageConfig] = None,
        sec_outage: Optional[SecurityOutageConfig] = None,
        target_tat_p95_min: Optional[float] = None,
        base_seed: int = 20261220,
    ) -> None:
        self.base_schedule = schedule
        self.archetype = archetype
        self.tcfg = tcfg
        self.layout = layout
        self.svc_dy = svc_dy
        self.svc_manual = svc_manual
        self.adoption_share = float(adoption_share)
        self.demand_regime = demand_regime
        self.demand_scale = float(demand_scale)
        self.dy_outage = dy_outage or OutageConfig(severity=0.0, start_min=120.0, duration_min=0.0)
        self.sec_outage = sec_outage or SecurityOutageConfig(lanes_down=0, start_min=120.0, duration_min=0.0)
        self.target_tat_p95_min = float(
            layout.processing_tat_p95_sla_min if target_tat_p95_min is None else target_tat_p95_min
        )
        self.base_seed = int(base_seed)

        self.scaled_schedule = scale_flight_schedule(schedule, self.demand_scale)
        self.zone_schedules = partition_schedule_for_zones(
            self.scaled_schedule, self.layout.zone_shares, seed=self.base_seed
        )

    def run(self, n_reps: int = 1, capture_traces: bool = False) -> List[LayoutSimResult]:
        return [self._run_single(rep_id=r, capture_traces=capture_traces and r == 0) for r in range(n_reps)]

    def _run_zone(
        self,
        zone_id: int,
        zone_sched: FlightSchedule,
        zone_share: float,
        rep_id: int,
    ) -> Tuple[Dict[str, Any], List[_SpatialPax]]:
        layout = self.layout
        z_tcfg = _make_zone_tcfg(self.tcfg, layout, zone_id, self.demand_scale)
        horizon = float(zone_sched.horizon_minutes)
        n_mins = int(round(horizon))

        # Zone-local Gate Control Agent (uses the exact same Simaiakis-Balakrishnan MPC engine!)
        agent = TerminalGateControlAgent(
            zone_sched,
            self.archetype,
            z_tcfg,
            demand_regime=self.demand_regime,
            target_tat_p95_min=self.target_tat_p95_min,
        )
        if layout.n_zones > 1:
            from digiyatra.transient import TransientErlangStation
            ck_cap = max(50, int(120 * zone_share))
            sec_cap = max(60, int(140 * zone_share))
            agent.ck_station = TransientErlangStation(
                z_tcfg.checkin_rate_per_min, z_tcfg.checkin_erlang_k, c_cap_pax=ck_cap, cv2=z_tcfg.checkin_cv ** 2
            )
            agent.sec_station = TransientErlangStation(
                z_tcfg.security_rate_per_min, z_tcfg.security_erlang_k, c_cap_pax=sec_cap, cv2=z_tcfg.security_cv ** 2
            )
        curves = agent.curves

        ss = np.random.SeedSequence([self.base_seed, rep_id, zone_id + 1])
        r_org, r_tr, r_cls, r_dy, r_man, r_ck, r_sec, r_rte, r_gate = [
            np.random.default_rng(s) for s in ss.spawn(9)
        ]

        origin_times = generate_nhpp_arrivals(curves["lam_entry"], horizon, r_org)
        lam_tr_total = curves["lam_arr_transfer_sec"] + curves["lam_arr_transfer_checkin"]
        transfer_times = generate_nhpp_arrivals(lam_tr_total, horizon, r_tr)

        n_org = len(origin_times)
        n_tr = len(transfer_times)
        n_tot = n_org + n_tr

        dy_svcs = sample_service_times(self.svc_dy, n_org, r_dy)
        man_svcs = sample_service_times(self.svc_manual, n_org, r_man)
        is_dy = r_cls.random(n_org) < self.adoption_share
        is_bagdrop = r_rte.random(n_org) < z_tcfg.bag_drop_share
        is_tr_recheck = r_rte.random(n_tr) < z_tcfg.self_transfer_recheck_share

        ck_svcs = _sample_erlang(z_tcfg.checkin_mean_sec, z_tcfg.checkin_erlang_k, n_tot, r_ck)
        sec_svcs = _sample_erlang(z_tcfg.security_mean_sec, z_tcfg.security_erlang_k, n_tot, r_sec)
        gate_choices = r_gate.integers(0, layout.n_gates_per_zone, size=n_tot)

        env = simpy.Environment()
        sp_records: List[_SpatialPax] = []
        pax_map: Dict[int, _SpatialPax] = {}

        q_ck_series = np.zeros(n_mins, dtype=float)
        q_sec_series = np.zeros(n_mins, dtype=float)
        open_ck_series = np.zeros(n_mins, dtype=float)
        open_sec_series = np.zeros(n_mins, dtype=float)

        def _pre_walk_mult(pax: TandemPassenger) -> float:
            return layout.pre_walk_dy_mult if pax.entry_channel == "D" else layout.pre_walk_manual_mult

        def _entry_done_cb(pax: TandemPassenger, t_now: float) -> None:
            pax.t_entry_done = t_now
            r_flow = len(srv_ck.queue) + len(srv_sec.queue)
            cong = z_tcfg.alpha_congestion_min_per_pax * r_flow
            mult = _pre_walk_mult(pax)
            if pax.pax_type == "origin_bagdrop":
                w = z_tcfg.entry_to_checkin_min * mult + cong
                pax_map[pax.pid].pre_walk_min += w
                env.process(_walk_to_ck(pax, w))
            else:
                w = z_tcfg.entry_to_security_direct_min * mult + cong
                pax_map[pax.pid].pre_walk_min += w
                env.process(_walk_to_sec(pax, w))

        def _ck_done_cb(pax: TandemPassenger, t_now: float) -> None:
            pax.t_ck_done = t_now
            r_flow = len(srv_ck.queue) + len(srv_sec.queue)
            cong = z_tcfg.alpha_congestion_min_per_pax * r_flow
            w = z_tcfg.checkin_to_security_min * _pre_walk_mult(pax) + cong
            pax_map[pax.pid].pre_walk_min += w
            env.process(_walk_to_sec(pax, w))

        def _sec_done_cb(pax: TandemPassenger, t_now: float) -> None:
            pax.t_sec_done = t_now
            sp = pax_map[pax.pid]
            dist_m = gate_distance_m(sp.gate_idx, layout)
            corridor_pax = max(0, len(srv_sec.queue) // 2)
            w_post = compute_post_security_walk_min(dist_m, layout, corridor_pax=corridor_pax)
            sp.post_sec_walk_min = w_post
            sp.t_gate_arrive = t_now + w_post

        def _walk_to_ck(pax: TandemPassenger, walk_min: float):
            yield env.timeout(max(0.0, walk_min))
            pax.t_ck_arrive = env.now
            srv_ck.enqueue(pax)

        def _walk_to_sec(pax: TandemPassenger, walk_min: float):
            yield env.timeout(max(0.0, walk_min))
            pax.t_sec_arrive = env.now
            srv_sec.enqueue(pax)

        srv_dy = _FIFOStageServer(
            env,
            "entry_dy",
            z_tcfg.entry_dy_gates,
            open_lag_min=0.0,
            svc_sampler=lambda pid: dy_svcs[pid] * (2.0 if _dy_sev_at(self.dy_outage, env.now) == 0.5 else 1.0),
            on_start=lambda p, t: setattr(p, "t_entry_start", t),
            on_complete=_entry_done_cb,
        )
        srv_man = _FIFOStageServer(
            env,
            "entry_man",
            z_tcfg.entry_manual_gates,
            open_lag_min=0.0,
            svc_sampler=lambda pid: man_svcs[pid],
            on_start=lambda p, t: setattr(p, "t_entry_start", t),
            on_complete=_entry_done_cb,
        )

        init_obs = ControlObservation(
            epoch_idx=0,
            time_min=0.0,
            q_entry_d=0,
            q_entry_m=0,
            q_ck=0,
            q_sec=0,
            open_ck=z_tcfg.checkin_min,
            open_sec=z_tcfg.security_min,
            min_allowed_ck=z_tcfg.checkin_min,
            min_allowed_sec=z_tcfg.security_min,
            max_avail_sec=max(1, z_tcfg.security_max - self.sec_outage.active_down(0.0)),
            dy_outage_active=_dy_sev_at(self.dy_outage, 0.0) > 0.0,
            dy_outage_severity=_dy_sev_at(self.dy_outage, 0.0),
            sec_outage_active=self.sec_outage.active_down(0.0) > 0,
        )
        init_ck, init_sec = agent.decide(init_obs)

        srv_ck = _FIFOStageServer(
            env,
            "checkin",
            init_ck,
            open_lag_min=z_tcfg.checkin_open_lag_min,
            svc_sampler=lambda pid: ck_svcs[pid],
            on_start=lambda p, t: setattr(p, "t_ck_start", t),
            on_complete=_ck_done_cb,
        )
        srv_sec = _FIFOStageServer(
            env,
            "security",
            init_sec,
            open_lag_min=z_tcfg.security_open_lag_min,
            svc_sampler=lambda pid: sec_svcs[pid],
            on_start=lambda p, t: setattr(p, "t_sec_start", t),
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
                sp = _SpatialPax(pax=pax, zone_id=zone_id, gate_idx=int(gate_choices[idx]))
                sp_records.append(sp)
                pax_map[idx] = sp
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
                    sp = _SpatialPax(pax=pax, zone_id=zone_id, gate_idx=int(gate_choices[pid]))
                    sp_records.append(sp)
                    pax_map[pid] = sp
                    pax.t_ck_arrive = t_arr
                    srv_ck.enqueue(pax)
                else:
                    pax = TandemPassenger(pid=pid, pax_type="transfer_airside", t_system_enter=t_arr)
                    w = z_tcfg.arrival_gate_to_transfer_sec_min
                    sp = _SpatialPax(pax=pax, zone_id=zone_id, gate_idx=int(gate_choices[pid]), pre_walk_min=w)
                    sp_records.append(sp)
                    pax_map[pid] = sp
                    env.process(_walk_to_sec(pax, w))

        def _control_loop():
            n_ep = int(np.ceil(horizon / z_tcfg.epoch_min))
            for ep in range(1, n_ep):
                yield env.timeout(z_tcfg.epoch_min)
                now = env.now
                sev = _dy_sev_at(self.dy_outage, now)
                sec_down = self.sec_outage.active_down(now)
                max_sec = max(1, z_tcfg.security_max - sec_down)
                obs = ControlObservation(
                    epoch_idx=ep,
                    time_min=now,
                    q_entry_d=srv_dy.queue_len(),
                    q_entry_m=srv_man.queue_len(),
                    q_ck=srv_ck.queue_len(),
                    q_sec=srv_sec.queue_len(),
                    open_ck=srv_ck.target,
                    open_sec=min(srv_sec.target, max_sec),
                    min_allowed_ck=srv_ck.min_allowed_under_hold(now, z_tcfg.min_hold_min, z_tcfg.checkin_min),
                    min_allowed_sec=min(
                        max_sec,
                        srv_sec.min_allowed_under_hold(now, z_tcfg.min_hold_min, z_tcfg.security_min),
                    ),
                    max_avail_sec=max_sec,
                    dy_outage_active=sev > 0.0,
                    dy_outage_severity=sev,
                    sec_outage_active=sec_down > 0,
                )
                tgt_ck, tgt_sec = agent.decide(obs)
                tgt_ck = int(np.clip(tgt_ck, z_tcfg.checkin_min, z_tcfg.checkin_max))
                tgt_sec = int(np.clip(tgt_sec, min(z_tcfg.security_min, max_sec), max_sec))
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
        switches = srv_ck.switch_events + srv_sec.switch_events
        cost = (
            ck_hrs * z_tcfg.checkin_cost_per_hr
            + sec_hrs * z_tcfg.security_cost_per_hr
            + switches * z_tcfg.switch_cost_per_lane
        )
        zone_meta = {
            "n_org": n_org,
            "n_tr": n_tr,
            "ck_hrs": ck_hrs,
            "sec_hrs": sec_hrs,
            "switches": switches,
            "cost": cost,
            "q_ck": q_ck_series,
            "q_sec": q_sec_series,
            "open_ck": open_ck_series,
            "open_sec": open_sec_series,
        }
        return zone_meta, sp_records

    def _run_single(self, rep_id: int, capture_traces: bool = False) -> LayoutSimResult:
        horizon = float(self.scaled_schedule.horizon_minutes)
        n_ep = int(np.ceil(horizon / self.tcfg.epoch_min))

        all_sp: List[_SpatialPax] = []
        tot_org = 0
        tot_tr = 0
        tot_ck_hrs = 0.0
        tot_sec_hrs = 0.0
        tot_cost = 0.0
        tot_sw = 0
        z_open_ck: List[np.ndarray] = []
        z_open_sec: List[np.ndarray] = []
        z_q_ck: List[np.ndarray] = []
        z_q_sec: List[np.ndarray] = []

        for z_id, (z_sched, z_share) in enumerate(zip(self.zone_schedules, self.layout.zone_shares)):
            meta, sp_list = self._run_zone(z_id, z_sched, z_share, rep_id)
            tot_org += meta["n_org"]
            tot_tr += meta["n_tr"]
            tot_ck_hrs += meta["ck_hrs"]
            tot_sec_hrs += meta["sec_hrs"]
            tot_cost += meta["cost"]
            tot_sw += meta["switches"]
            z_open_ck.append(meta["open_ck"])
            z_open_sec.append(meta["open_sec"])
            z_q_ck.append(meta["q_ck"])
            z_q_sec.append(meta["q_sec"])
            all_sp.extend(sp_list)

        proc_tats: List[float] = []
        e2g_tats: List[float] = []
        post_walks: List[float] = []
        entry_ws: List[float] = []
        pre_walks: List[float] = []
        ck_ws: List[float] = []
        sec_ws: List[float] = []
        svc_totals: List[float] = []
        win_proc: List[List[float]] = [[] for _ in range(n_ep)]
        win_e2g: List[List[float]] = [[] for _ in range(n_ep)]
        traces: List[PassengerTrace] = []

        for sp in all_sp:
            p = sp.pax
            ptat = p.tat_min
            e2g = (sp.t_gate_arrive - p.t_system_enter) if sp.t_gate_arrive is not None else None
            if ptat is not None and e2g is not None:
                proc_tats.append(ptat)
                e2g_tats.append(e2g)
                post_walks.append(sp.post_sec_walk_min)
                pre_walks.append(sp.pre_walk_min)
                ew = p.entry_wait or 0.0
                cw = p.ck_wait or 0.0
                sw = p.sec_wait or 0.0
                entry_ws.append(ew)
                ck_ws.append(cw)
                sec_ws.append(sw)
                s_ent = (p.t_entry_done - p.t_entry_start) if (p.t_entry_done is not None and p.t_entry_start is not None) else 0.0
                s_ck = (p.t_ck_done - p.t_ck_start) if (p.t_ck_done is not None and p.t_ck_start is not None) else 0.0
                s_sec = (p.t_sec_done - p.t_sec_start) if (p.t_sec_done is not None and p.t_sec_start is not None) else 0.0
                svc_totals.append(s_ent + s_ck + s_sec)

                ep = min(n_ep - 1, max(0, int(p.t_system_enter // self.tcfg.epoch_min)))
                win_proc[ep].append(ptat)
                win_e2g[ep].append(e2g)

            if capture_traces:
                traces.append(
                    PassengerTrace(
                        pid=p.pid,
                        zone_id=sp.zone_id,
                        gate_idx=sp.gate_idx,
                        pax_type=p.pax_type,
                        entry_channel=p.entry_channel,
                        t_enter=p.t_system_enter,
                        t_entry_start=p.t_entry_start,
                        t_entry_done=p.t_entry_done,
                        t_ck_arrive=p.t_ck_arrive,
                        t_ck_start=p.t_ck_start,
                        t_ck_done=p.t_ck_done,
                        t_sec_arrive=p.t_sec_arrive,
                        t_sec_start=p.t_sec_start,
                        t_sec_done=p.t_sec_done,
                        t_gate_arrive=sp.t_gate_arrive,
                        post_sec_walk_min=sp.post_sec_walk_min,
                        processing_tat_min=ptat,
                        entry_to_gate_min=e2g,
                    )
                )

        rolling_proc = np.zeros(n_ep, dtype=float)
        rolling_e2g = np.zeros(n_ep, dtype=float)
        ne_proc = ne_e2g = ok_proc = ok_e2g = 0
        for ep in range(n_ep):
            if win_proc[ep]:
                v = float(np.percentile(win_proc[ep], 95))
                rolling_proc[ep] = v
                ne_proc += 1
                if v <= self.layout.processing_tat_p95_sla_min:
                    ok_proc += 1
            if win_e2g[ep]:
                v2 = float(np.percentile(win_e2g[ep], 95))
                rolling_e2g[ep] = v2
                ne_e2g += 1
                if v2 <= self.layout.entry_to_gate_p95_sla_min:
                    ok_e2g += 1

        total_served = len(proc_tats)
        in_sys = len(all_sp) - total_served

        return LayoutSimResult(
            layout_id=self.layout.layout_id,
            layout_name=self.layout.name,
            short_label=self.layout.short_label,
            archetype_name=self.archetype.name,
            demand_scale=self.demand_scale,
            n_zones=self.layout.n_zones,
            total_origin_arrivals=tot_org,
            total_transfer_arrivals=tot_tr,
            total_served=total_served,
            in_system_at_end=in_sys,
            processing_tat_mean_min=float(np.mean(proc_tats)) if proc_tats else 0.0,
            processing_tat_p95_min=float(np.percentile(proc_tats, 95)) if proc_tats else 0.0,
            post_sec_walk_mean_min=float(np.mean(post_walks)) if post_walks else 0.0,
            post_sec_walk_p95_min=float(np.percentile(post_walks, 95)) if post_walks else 0.0,
            entry_to_gate_mean_min=float(np.mean(e2g_tats)) if e2g_tats else 0.0,
            entry_to_gate_p95_min=float(np.percentile(e2g_tats, 95)) if e2g_tats else 0.0,
            entry_wq_mean_min=float(np.mean(entry_ws)) if entry_ws else 0.0,
            pre_sec_walk_mean_min=float(np.mean(pre_walks)) if pre_walks else 0.0,
            ck_wq_mean_min=float(np.mean(ck_ws)) if ck_ws else 0.0,
            sec_wq_mean_min=float(np.mean(sec_ws)) if sec_ws else 0.0,
            service_mean_min=float(np.mean(svc_totals)) if svc_totals else 0.0,
            pct_windows_proc_under_15m=100.0 * ok_proc / max(1, ne_proc),
            pct_windows_e2g_under_20m=100.0 * ok_e2g / max(1, ne_e2g),
            checkin_lane_hours=tot_ck_hrs,
            security_lane_hours=tot_sec_hrs,
            total_staffing_cost=tot_cost,
            inr_cost_day=tot_cost * self.tcfg.inr_per_cost_unit,
            total_switch_events=tot_sw,
            zone_open_ck=z_open_ck,
            zone_open_sec=z_open_sec,
            zone_q_ck=z_q_ck,
            zone_q_sec=z_q_sec,
            rolling_proc_p95_15m=rolling_proc,
            rolling_e2g_p95_15m=rolling_e2g,
            traces=traces,
        )
