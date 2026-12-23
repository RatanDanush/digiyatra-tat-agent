"""Aircraft departure and arrival schedules with turnaround delay propagation and tandem demand curves."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.stats import gamma as gamma_dist
import yaml

from digiyatra.params import ArchetypeConfig, CONFIG_DIR, load_archetype


@dataclass
class TandemTerminalConfig:
    """Typed tandem terminal configuration loaded from config/tandem_terminal.yaml."""

    archetype_name: str
    label: str
    daily_flights_target: int
    od_share: float
    arrival_transfer_share: float

    # Service parameters
    checkin_mean_sec: float
    checkin_cv: float
    checkin_erlang_k: int
    security_mean_sec: float
    security_cv: float
    security_erlang_k: int

    # Routing shares
    bag_drop_share: float
    self_transfer_recheck_share: float

    # Transit times (min) & Simaiakis-Balakrishnan alpha
    entry_to_checkin_min: float
    checkin_to_security_min: float
    entry_to_security_direct_min: float
    arrival_gate_to_transfer_sec_min: float
    alpha_congestion_min_per_pax: float

    # Deplane kernel (triangular over [min, max] with mode)
    deplane_min_lag_min: float
    deplane_max_lag_min: float
    deplane_mode_lag_min: float

    # Staffing & control
    checkin_open_lag_min: float
    security_open_lag_min: float
    min_hold_min: float
    epoch_min: float
    lookahead_min: float
    checkin_cost_per_hr: float
    security_cost_per_hr: float
    switch_cost_per_lane: float
    inr_per_cost_unit: float

    # SLA targets
    tat_p95_max_min: float
    tat_mean_max_min: float
    agent_p95_safety_target_min: float

    # Lane bounds & baselines
    entry_dy_gates: int
    entry_manual_gates: int
    checkin_min: int
    checkin_max: int
    security_min: int
    security_max: int
    static_peak_checkin: int
    static_peak_security: int
    reactive_ck_q_on: int
    reactive_ck_q_off: int
    reactive_sec_q_on: int
    reactive_sec_q_off: int
    min_turnaround_min: float

    @property
    def checkin_rate_per_min(self) -> float:
        return 60.0 / self.checkin_mean_sec

    @property
    def security_rate_per_min(self) -> float:
        return 60.0 / self.security_mean_sec


def load_tandem_config(
    archetype_name: str,
    path: Optional[str | Path] = None,
) -> TandemTerminalConfig:
    """Load tandem terminal config for the specified archetype."""
    cfg_path = Path(path) if path else CONFIG_DIR / "tandem_terminal.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    d = raw["tandem_defaults"]
    if archetype_name not in raw["archetypes"]:
        raise KeyError(f"Unknown archetype '{archetype_name}' in {cfg_path}")
    a = raw["archetypes"][archetype_name]
    return TandemTerminalConfig(
        archetype_name=archetype_name,
        label=str(a["label"]),
        daily_flights_target=int(a["daily_flights_target"]),
        od_share=float(a["od_share"]),
        arrival_transfer_share=float(a["arrival_transfer_share"]),
        checkin_mean_sec=float(d["service"]["checkin"]["mean_sec"]),
        checkin_cv=float(d["service"]["checkin"]["cv"]),
        checkin_erlang_k=int(d["service"]["checkin"]["erlang_k"]),
        security_mean_sec=float(d["service"]["security"]["mean_sec"]),
        security_cv=float(d["service"]["security"]["cv"]),
        security_erlang_k=int(d["service"]["security"]["erlang_k"]),
        bag_drop_share=float(d["routing"]["bag_drop_share"]),
        self_transfer_recheck_share=float(d["routing"]["self_transfer_recheck_share"]),
        entry_to_checkin_min=float(d["transit_min"]["entry_to_checkin"]),
        checkin_to_security_min=float(d["transit_min"]["checkin_to_security"]),
        entry_to_security_direct_min=float(d["transit_min"]["entry_to_security_direct"]),
        arrival_gate_to_transfer_sec_min=float(d["transit_min"]["arrival_gate_to_transfer_sec"]),
        alpha_congestion_min_per_pax=float(d["transit_min"]["alpha_congestion_min_per_pax"]),
        deplane_min_lag_min=float(d["deplane_kernel"]["min_lag_min"]),
        deplane_max_lag_min=float(d["deplane_kernel"]["max_lag_min"]),
        deplane_mode_lag_min=float(d["deplane_kernel"]["mode_lag_min"]),
        checkin_open_lag_min=float(d["staffing"]["checkin_open_lag_min"]),
        security_open_lag_min=float(d["staffing"]["security_open_lag_min"]),
        min_hold_min=float(d["staffing"]["min_hold_min"]),
        epoch_min=float(d["staffing"]["epoch_min"]),
        lookahead_min=float(d["staffing"]["lookahead_min"]),
        checkin_cost_per_hr=float(d["staffing"]["costs"]["checkin_per_hr"]),
        security_cost_per_hr=float(d["staffing"]["costs"]["security_per_hr"]),
        switch_cost_per_lane=float(d["staffing"]["costs"]["switch_cost_per_lane"]),
        inr_per_cost_unit=float(d["staffing"]["costs"]["inr_per_cost_unit"]),
        tat_p95_max_min=float(d["tat_sla"]["p95_max_min"]),
        tat_mean_max_min=float(d["tat_sla"]["mean_max_min"]),
        agent_p95_safety_target_min=float(d["tat_sla"]["agent_p95_safety_target_min"]),
        entry_dy_gates=int(a["entry_dy_gates"]),
        entry_manual_gates=int(a["entry_manual_gates"]),
        checkin_min=int(a["checkin_min"]),
        checkin_max=int(a["checkin_max"]),
        security_min=int(a["security_min"]),
        security_max=int(a["security_max"]),
        static_peak_checkin=int(a["static_peak_checkin"]),
        static_peak_security=int(a["static_peak_security"]),
        reactive_ck_q_on=int(a["reactive_ck_q_on"]),
        reactive_ck_q_off=int(a["reactive_ck_q_off"]),
        reactive_sec_q_on=int(a["reactive_sec_q_on"]),
        reactive_sec_q_off=int(a["reactive_sec_q_off"]),
        min_turnaround_min=float(d["turnaround"]["min_turnaround_min"]),
    )


@dataclass
class FlightEvent:
    """Single departing or arriving aircraft movement."""

    flight_id: str
    movement_type: str  # "departure" or "arrival"
    scheduled_min: float  # minutes since 04:00 IST
    delay_min: float
    passengers: int  # total onboard passengers
    transfer_share: float
    bag_drop_share: float
    linked_outbound_id: Optional[str] = None
    min_turnaround_min: float = 45.0

    @property
    def effective_min(self) -> float:
        return self.scheduled_min + self.delay_min

    @property
    def origin_passengers(self) -> float:
        return self.passengers * max(0.0, 1.0 - self.transfer_share)

    @property
    def transfer_passengers(self) -> float:
        return self.passengers * self.transfer_share


@dataclass
class FlightSchedule:
    """Container for paired aircraft departures and arrivals."""

    archetype_name: str
    start_hour: int
    horizon_minutes: float
    flights: List[FlightEvent] = field(default_factory=list)
    propagated_departures_count: int = 0

    @property
    def departures(self) -> List[FlightEvent]:
        return [f for f in self.flights if f.movement_type == "departure"]

    @property
    def arrivals(self) -> List[FlightEvent]:
        return [f for f in self.flights if f.movement_type == "arrival"]


def propagate_turnaround_delays(schedule: FlightSchedule) -> FlightSchedule:
    """Propagate inbound arrival delays to linked outbound departures respecting min turnaround."""
    flight_map: Dict[str, FlightEvent] = {f.flight_id: replace(f) for f in schedule.flights}
    shifted = 0
    for f in list(flight_map.values()):
        if f.movement_type == "arrival" and f.linked_outbound_id and f.linked_outbound_id in flight_map:
            out_f = flight_map[f.linked_outbound_id]
            min_dep_eff = f.effective_min + f.min_turnaround_min
            if out_f.effective_min < min_dep_eff:
                new_delay = min_dep_eff - out_f.scheduled_min
                if new_delay > out_f.delay_min + 1e-6:
                    out_f.delay_min = new_delay
                    shifted += 1
    return FlightSchedule(
        archetype_name=schedule.archetype_name,
        start_hour=schedule.start_hour,
        horizon_minutes=schedule.horizon_minutes,
        flights=sorted(flight_map.values(), key=lambda x: (x.effective_min, x.flight_id)),
        propagated_departures_count=shifted,
    )


def build_empirical_schedule(
    archetype_name: str,
    demand_regime: str = "peak",
    seed: int = 20261220,
) -> FlightSchedule:
    """Synthesize individual departure & arrival flights matching empirical Dec 2026 wave totals."""
    arch = load_archetype(archetype_name)
    tcfg = load_tandem_config(archetype_name)
    rng = np.random.default_rng(seed)

    # Convert kerbside wave passenger counts back to total onboard passengers
    wave_dep_totals = [w.passengers / tcfg.od_share for w in arch.flight_waves]
    total_dep_pax = sum(wave_dep_totals)

    # Allocate exact target number of flights proportionally across waves inside [0, horizon]
    target_n = tcfg.daily_flights_target
    raw_weights = np.array([w.passengers for w in arch.flight_waves], dtype=float)
    raw_weights /= raw_weights.sum()
    counts = np.maximum(1, np.floor(raw_weights * target_n).astype(int))
    while counts.sum() > target_n:
        idx = int(np.argmax(counts - raw_weights * target_n))
        if counts[idx] > 1:
            counts[idx] -= 1
        else:
            break
    while counts.sum() < target_n:
        idx = int(np.argmax(raw_weights * target_n - counts))
        counts[idx] += 1

    regime = arch.demand_regimes[demand_regime]
    scale = regime.scale_factor

    flights: List[FlightEvent] = []
    dep_idx = 0
    departures: List[FlightEvent] = []
    for w_idx, wave in enumerate(arch.flight_waves):
        n_fl = int(counts[w_idx])
        pax_total = wave_dep_totals[w_idx] * scale
        per_fl_base = pax_total / max(1, n_fl)
        offsets = np.linspace(-10.0, 10.0, n_fl) if n_fl > 1 else np.array([0.0])
        for k in range(n_fl):
            dep_idx += 1
            jitter = float(rng.uniform(-2.5, 2.5))
            sched_t = max(5.0, wave.departure_min + float(offsets[k]) + jitter)
            pax_fl = max(60, int(round(per_fl_base)))
            fe = FlightEvent(
                flight_id=f"DEP-{dep_idx:03d}",
                movement_type="departure",
                scheduled_min=round(sched_t, 1),
                delay_min=0.0,
                passengers=pax_fl,
                transfer_share=tcfg.arrival_transfer_share,
                bag_drop_share=tcfg.bag_drop_share,
                linked_outbound_id=None,
                min_turnaround_min=tcfg.min_turnaround_min,
            )
            departures.append(fe)
            flights.append(fe)

    # Create paired arrivals shifted earlier by turnaround slack (50-75 min); ~50% linked to departures
    arrivals: List[FlightEvent] = []
    for a_idx, dep in enumerate(departures, start=1):
        turn_slack = float(rng.uniform(50.0, 75.0))
        arr_t = max(2.0, dep.scheduled_min - turn_slack)
        linked = dep.flight_id if (a_idx % 2 == 0) else None
        fe_arr = FlightEvent(
            flight_id=f"ARR-{a_idx:03d}",
            movement_type="arrival",
            scheduled_min=round(arr_t, 1),
            delay_min=0.0,
            passengers=dep.passengers,
            transfer_share=tcfg.arrival_transfer_share,
            bag_drop_share=tcfg.bag_drop_share,
            linked_outbound_id=linked,
            min_turnaround_min=tcfg.min_turnaround_min,
        )
        arrivals.append(fe_arr)
        flights.append(fe_arr)

    return FlightSchedule(
        archetype_name=archetype_name,
        start_hour=arch.start_hour,
        horizon_minutes=arch.horizon_minutes,
        flights=sorted(flights, key=lambda x: (x.effective_min, x.flight_id)),
    )


def apply_schedule_disruption(
    schedule: FlightSchedule,
    delay_window: Optional[Tuple[float, float]] = None,
    delay_min: float = 0.0,
    movement_filter: str = "arrival",  # "arrival" | "departure" | "both"
    extra_departures: Optional[List[Tuple[float, int]]] = None,
    transfer_share_override: Optional[float] = None,
    propagate: bool = True,
) -> FlightSchedule:
    """Return a copy of FlightSchedule with injected delays, surges, or transfer shifts."""
    new_flights: List[FlightEvent] = []
    for f in schedule.flights:
        nf = replace(f)
        if transfer_share_override is not None:
            nf.transfer_share = float(np.clip(transfer_share_override, 0.0, 0.6))
        if delay_window is not None and delay_min > 0.0:
            t_lo, t_hi = delay_window
            if t_lo <= nf.scheduled_min <= t_hi:
                if movement_filter == "both" or nf.movement_type == movement_filter:
                    nf.delay_min += float(delay_min)
        new_flights.append(nf)

    if extra_departures:
        base_n = len([x for x in new_flights if x.movement_type == "departure"])
        default_tr = new_flights[0].transfer_share if new_flights else 0.10
        default_bg = new_flights[0].bag_drop_share if new_flights else 0.60
        for i, (dep_t, pax) in enumerate(extra_departures, start=1):
            new_flights.append(
                FlightEvent(
                    flight_id=f"XTR-{base_n + i:03d}",
                    movement_type="departure",
                    scheduled_min=float(dep_t),
                    delay_min=0.0,
                    passengers=int(pax),
                    transfer_share=default_tr,
                    bag_drop_share=default_bg,
                    min_turnaround_min=45.0,
                )
            )

    updated = FlightSchedule(
        archetype_name=schedule.archetype_name,
        start_hour=schedule.start_hour,
        horizon_minutes=schedule.horizon_minutes,
        flights=sorted(new_flights, key=lambda x: (x.effective_min, x.flight_id)),
    )
    return propagate_turnaround_delays(updated) if propagate else updated


def schedule_to_df(schedule: FlightSchedule) -> pd.DataFrame:
    """Serialize FlightSchedule to a pandas DataFrame suitable for CSV download."""
    rows = [
        {
            "flight_id": f.flight_id,
            "movement_type": f.movement_type,
            "scheduled_min": f.scheduled_min,
            "delay_min": f.delay_min,
            "effective_min": round(f.effective_min, 1),
            "passengers": f.passengers,
            "transfer_share": f.transfer_share,
            "bag_drop_share": f.bag_drop_share,
            "linked_outbound_id": f.linked_outbound_id or "",
            "min_turnaround_min": f.min_turnaround_min,
        }
        for f in schedule.flights
    ]
    return pd.DataFrame(rows)


def load_schedule_from_df(
    df: pd.DataFrame,
    archetype_name: str = "large_blr_del",
    start_hour: int = 4,
    horizon_minutes: float = 1080.0,
) -> FlightSchedule:
    """Parse a user-uploaded CSV DataFrame into a validated FlightSchedule."""
    required = {"flight_id", "movement_type", "scheduled_min", "passengers"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Schedule CSV missing required columns: {sorted(missing)}")

    tcfg = load_tandem_config(archetype_name)
    flights: List[FlightEvent] = []
    for _, r in df.iterrows():
        mtype = str(r["movement_type"]).strip().lower()
        if mtype not in {"departure", "arrival"}:
            raise ValueError(f"Invalid movement_type '{mtype}'; expected 'departure' or 'arrival'")
        linked = str(r.get("linked_outbound_id", "")).strip() or None
        if linked == "nan":
            linked = None
        flights.append(
            FlightEvent(
                flight_id=str(r["flight_id"]).strip(),
                movement_type=mtype,
                scheduled_min=float(r["scheduled_min"]),
                delay_min=float(r.get("delay_min", 0.0) or 0.0),
                passengers=max(1, int(r["passengers"])),
                transfer_share=float(r.get("transfer_share", tcfg.arrival_transfer_share)),
                bag_drop_share=float(r.get("bag_drop_share", tcfg.bag_drop_share)),
                linked_outbound_id=linked,
                min_turnaround_min=float(r.get("min_turnaround_min", tcfg.min_turnaround_min)),
            )
        )
    sched = FlightSchedule(
        archetype_name=archetype_name,
        start_hour=start_hour,
        horizon_minutes=horizon_minutes,
        flights=sorted(flights, key=lambda x: (x.effective_min, x.flight_id)),
    )
    return propagate_turnaround_delays(sched)


def _shift_series(arr: np.ndarray, lag_min: float) -> np.ndarray:
    """Shift a 1-minute arrival rate series forward by lag_min (conservative interpolation)."""
    lag_i = int(round(lag_min))
    if lag_i <= 0:
        return arr.copy()
    out = np.zeros_like(arr)
    if lag_i < len(arr):
        out[lag_i:] = arr[:-lag_i]
    return out


def _triangular_kernel(min_lag: float, mode_lag: float, max_lag: float) -> Tuple[np.ndarray, np.ndarray]:
    """Discrete normalized triangular deplaning kernel."""
    lags = np.arange(int(np.floor(min_lag)), int(np.ceil(max_lag)) + 1, dtype=float)
    w = np.zeros_like(lags)
    for i, x in enumerate(lags):
        if min_lag <= x <= mode_lag:
            w[i] = (x - min_lag) / max(1e-6, mode_lag - min_lag)
        elif mode_lag < x <= max_lag:
            w[i] = (max_lag - x) / max(1e-6, max_lag - mode_lag)
    s = w.sum()
    if s <= 0:
        w[len(w) // 2] = 1.0
    else:
        w /= s
    return lags.astype(int), w


def compute_tandem_arrival_curves(
    schedule: FlightSchedule,
    archetype: ArchetypeConfig,
    tcfg: TandemTerminalConfig,
    demand_regime: str = "peak",
    dt_min: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Compute minute-by-minute arrival rates for all tandem terminal stages."""
    horizon = int(np.ceil(schedule.horizon_minutes / dt_min))
    t_mid = (np.arange(horizon) + 0.5) * dt_min

    # Truncated shifted Gamma show-up density for departing origin passengers
    sc = archetype.showup_curve
    lo, hi = sc.min_lead_min, sc.max_lead_min
    dist = gamma_dist(a=sc.gamma_shape, scale=sc.gamma_scale)
    norm_mass = float(dist.cdf(hi - lo))

    lam_entry = np.zeros(horizon, dtype=float)
    lam_origin_ck_raw = np.zeros(horizon, dtype=float)
    lam_origin_dir_raw = np.zeros(horizon, dtype=float)

    n_epochs = int(np.ceil(schedule.horizon_minutes / tcfg.epoch_min))
    dep_flights_15m = np.zeros(n_epochs, dtype=int)
    arr_flights_15m = np.zeros(n_epochs, dtype=int)
    transfer_pax_15m = np.zeros(n_epochs, dtype=float)

    for f in schedule.departures:
        t_dep = f.effective_min
        ep = int(np.floor(t_dep / tcfg.epoch_min))
        if 0 <= ep < n_epochs:
            dep_flights_15m[ep] += 1
        tau = t_dep - t_mid
        mask = (tau >= lo) & (tau <= hi)
        if np.any(mask):
            pdf_vals = dist.pdf(tau[mask] - lo) / norm_mass
            contrib = f.origin_passengers * pdf_vals
            lam_entry[mask] += contrib
            lam_origin_ck_raw[mask] += contrib * f.bag_drop_share
            lam_origin_dir_raw[mask] += contrib * (1.0 - f.bag_drop_share)

    # Apply burst multipliers if requested (matching Part 1 regime stress)
    regime = archetype.demand_regimes[demand_regime]
    if regime.burst_amplitude > 0.0 and regime.burst_windows:
        mult = np.ones(horizon, dtype=float)
        for bw in regime.burst_windows:
            mult += regime.burst_amplitude * np.exp(-0.5 * ((t_mid - bw.center_min) / max(bw.width_min, 1e-6)) ** 2)
        lam_entry *= mult
        lam_origin_ck_raw *= mult
        lam_origin_dir_raw *= mult

    # Arriving flights -> inbound transfer passengers deplaning into Security / Self-transfer Check-in
    lag_offsets, kernel = _triangular_kernel(
        tcfg.deplane_min_lag_min,
        tcfg.deplane_mode_lag_min,
        tcfg.deplane_max_lag_min,
    )
    lam_arr_xfer_sec = np.zeros(horizon, dtype=float)
    lam_arr_xfer_ck = np.zeros(horizon, dtype=float)
    for f in schedule.arrivals:
        t_arr = f.effective_min
        ep = int(np.floor(t_arr / tcfg.epoch_min))
        if 0 <= ep < n_epochs:
            arr_flights_15m[ep] += 1
            transfer_pax_15m[ep] += f.transfer_passengers
        xfer = f.transfer_passengers
        if xfer <= 0:
            continue
        sec_xfer = xfer * (1.0 - tcfg.self_transfer_recheck_share)
        ck_xfer = xfer * tcfg.self_transfer_recheck_share
        for off, w in zip(lag_offsets, kernel):
            idx = int(round(t_arr)) + int(off)
            if 0 <= idx < horizon:
                lam_arr_xfer_sec[idx] += sec_xfer * float(w)
                lam_arr_xfer_ck[idx] += ck_xfer * float(w)

    lam_origin_checkin = _shift_series(lam_origin_ck_raw, tcfg.entry_to_checkin_min)
    lam_origin_direct_sec = _shift_series(lam_origin_dir_raw, tcfg.entry_to_security_direct_min)

    return {
        "lam_entry": np.maximum(lam_entry, 0.0),
        "lam_origin_checkin": np.maximum(lam_origin_checkin, 0.0),
        "lam_origin_direct_sec": np.maximum(lam_origin_direct_sec, 0.0),
        "lam_arr_transfer_sec": np.maximum(lam_arr_xfer_sec, 0.0),
        "lam_arr_transfer_checkin": np.maximum(lam_arr_xfer_ck, 0.0),
        "lam_checkin_total": np.maximum(lam_origin_checkin + lam_arr_xfer_ck, 0.0),
        "dep_flights_15m": dep_flights_15m,
        "arr_flights_15m": arr_flights_15m,
        "transfer_pax_15m": transfer_pax_15m,
    }
