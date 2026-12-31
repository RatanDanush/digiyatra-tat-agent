"""Rolling-Horizon Terminal Gate Control Agent & Offline/Optional-Gemini Duty Advisor.

Every 15-minute epoch, `TerminalGateControlAgent` observes live terminal queues and looks
45 minutes ahead across departing AND arriving flight schedules using the Simaiakis &
Balakrishnan (2014/2016) inspired `TransientErlangStation` predictor to open the minimum-cost
(Ticket Check-in, Security) lane counts that keep end-to-end P95 TAT <= 15 minutes.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import re
from typing import Any, Dict, List, Optional, Tuple
import urllib.error
import urllib.request
import numpy as np
import pandas as pd

from digiyatra.analytical import mgc_metrics
from digiyatra.params import ArchetypeConfig, OutageConfig, ServiceDistConfig
from digiyatra.schedules import (
    FlightSchedule,
    TandemTerminalConfig,
    apply_schedule_disruption,
    compute_tandem_arrival_curves,
)
from digiyatra.tandem_sim import ControlObservation, SecurityOutageConfig, TandemSimResult, TandemTerminalSimulator
from digiyatra.transient import TransientErlangStation, predict_tandem_tat


def _fmt_clock(start_hour: int, minutes_from_start: float) -> str:
    tot_min = int(round(start_hour * 60 + minutes_from_start))
    hh = (tot_min // 60) % 24
    mm = tot_min % 60
    return f"{hh:02d}:{mm:02d}"


@dataclass
class AgentDecisionRecord:
    """Explainable 15-minute staffing decision emitted by the Gate Control Agent."""

    epoch_idx: int
    time_min: float
    time_str: str
    upcoming_dep_flights: int
    upcoming_arr_flights: int
    upcoming_origin_pax: int
    upcoming_transfer_pax: int
    obs_q_ck: int
    obs_q_sec: int
    prev_c_ck: int
    prev_c_sec: int
    target_c_ck: int
    target_c_sec: int
    pred_tat_p95_no_action: float
    pred_tat_p95_after_action: float
    reason: str


class StaticPeakController:
    """Baseline 1: Fixed peak-sized Check-in and Security lanes all day."""

    def __init__(self, c_checkin: int, c_security: int, start_hour: int = 4) -> None:
        self.c_checkin = int(c_checkin)
        self.c_security = int(c_security)
        self.start_hour = int(start_hour)
        self.decision_log: List[AgentDecisionRecord] = []

    def reset(self) -> None:
        self.decision_log = []

    def decide(self, obs: ControlObservation) -> Tuple[int, int]:
        tgt_sec = min(self.c_security, obs.max_avail_sec)
        return self.c_checkin, max(1, tgt_sec)


class ReactiveThresholdController:
    """Baseline 2: Queue-reactive stepping with no flight-schedule lookahead."""

    def __init__(self, tcfg: TandemTerminalConfig, start_hour: int = 4) -> None:
        self.tcfg = tcfg
        self.start_hour = int(start_hour)
        self.decision_log: List[AgentDecisionRecord] = []

    def reset(self) -> None:
        self.decision_log = []

    def decide(self, obs: ControlObservation) -> Tuple[int, int]:
        tcfg = self.tcfg
        c_ck = obs.open_ck
        c_sec = obs.open_sec

        # Step up aggressively when queues breach threshold; step down slowly when quiet
        if obs.q_ck >= tcfg.reactive_ck_q_on:
            c_ck = min(tcfg.checkin_max, c_ck + max(2, (obs.q_ck - tcfg.reactive_ck_q_on) // 5 + 1))
        elif obs.q_ck <= tcfg.reactive_ck_q_off:
            c_ck = max(obs.min_allowed_ck, c_ck - 2)

        if obs.q_sec >= tcfg.reactive_sec_q_on:
            c_sec = min(obs.max_avail_sec, c_sec + max(2, (obs.q_sec - tcfg.reactive_sec_q_on) // 6 + 1))
        elif obs.q_sec <= tcfg.reactive_sec_q_off:
            c_sec = max(obs.min_allowed_sec, c_sec - 2)

        c_ck = int(np.clip(c_ck, obs.min_allowed_ck, tcfg.checkin_max))
        c_sec = int(np.clip(c_sec, min(obs.min_allowed_sec, obs.max_avail_sec), obs.max_avail_sec))
        return c_ck, c_sec


class TerminalGateControlAgent:
    """Proactive rolling-horizon MPC agent using departing & arriving flight schedules.

    Uses Simaiakis & Balakrishnan (2014/2016) transient Erlang-stage Markov prediction
    over a 45-minute lookahead to choose minimum-cost (Check-in, Security) lane counts
    maintaining end-to-end P95 TAT <= target_tat_p95 (default 15.0 min, safety target 13.5 min).
    """

    def __init__(
        self,
        schedule: FlightSchedule,
        archetype: ArchetypeConfig,
        tcfg: TandemTerminalConfig,
        demand_regime: str = "peak",
        target_tat_p95_min: Optional[float] = None,
        safety_margin_min: float = 3.0,
    ) -> None:
        self.schedule = schedule
        self.archetype = archetype
        self.tcfg = tcfg
        self.demand_regime = demand_regime
        self.hard_tat_target = float(tcfg.tat_p95_max_min if target_tat_p95_min is None else target_tat_p95_min)
        self.safety_target = max(6.0, self.hard_tat_target - float(safety_margin_min))

        self.curves = compute_tandem_arrival_curves(schedule, archetype, tcfg, demand_regime=demand_regime)
        self.ck_station = TransientErlangStation(
            tcfg.checkin_rate_per_min, tcfg.checkin_erlang_k, c_cap_pax=120, cv2=tcfg.checkin_cv ** 2
        )
        self.sec_station = TransientErlangStation(
            tcfg.security_rate_per_min, tcfg.security_erlang_k, c_cap_pax=140, cv2=tcfg.security_cv ** 2
        )
        self.decision_log: List[AgentDecisionRecord] = []

    def reset(self) -> None:
        self.decision_log = []

    def _lane_schedule_vec(self, prev_c: int, target_c: int, lag_min: float, horizon_len: int) -> np.ndarray:
        vec = np.full(horizon_len, target_c, dtype=int)
        if target_c > prev_c and lag_min > 0:
            lag_i = min(horizon_len, int(round(lag_min)))
            vec[:lag_i] = prev_c
        return vec

    def _stage_lower_bound(self, peak_lam: float, init_q: float, mu: float, cv2: float, target_wq_p95: float, c_lo: int, c_hi: int) -> int:
        # Include fluid drain rate over 10 min to prevent under-sizing when starting from a backlog
        eff_lam = peak_lam + init_q / 10.0
        for c in range(c_lo, c_hi + 1):
            m = mgc_metrics(eff_lam, mu, cv2, c)
            if m.stable and m.wq_p95 <= target_wq_p95:
                return c
        return c_hi

    def decide(self, obs: ControlObservation) -> Tuple[int, int]:
        tcfg = self.tcfg
        t0 = int(round(obs.time_min))
        H = int(round(tcfg.lookahead_min))
        max_len = len(self.curves["lam_origin_checkin"])
        t1 = min(max_len, t0 + H)
        if t0 >= max_len or t1 - t0 < 2:
            return obs.open_ck, obs.open_sec

        # Slice 45-min lookahead demand curves (+6% surge cushion absorbs Poisson wave fluctuations)
        s_org_ck = self.curves["lam_origin_checkin"][t0:t1] * 1.06
        s_org_dir = self.curves["lam_origin_direct_sec"][t0:t1] * 1.06
        s_tr_ck = self.curves["lam_arr_transfer_checkin"][t0:t1] * 1.06
        s_tr_sec = self.curves["lam_arr_transfer_sec"][t0:t1] * 1.06
        win_len = len(s_org_ck)

        # Flight counts in lookahead window (for explainability)
        ep0 = int(obs.epoch_idx)
        n_ep_look = max(1, int(math.ceil(tcfg.lookahead_min / tcfg.epoch_min)))
        ep1 = min(len(self.curves["dep_flights_15m"]), ep0 + n_ep_look)
        up_deps = int(self.curves["dep_flights_15m"][ep0:ep1].sum())
        up_arrs = int(self.curves["arr_flights_15m"][ep0:ep1].sum())
        up_xfer_pax = int(round(self.curves["transfer_pax_15m"][ep0:ep1].sum()))
        up_orig_pax = int(round((s_org_ck + s_org_dir).sum()))

        # Estimate Entry stage delay context
        if obs.dy_outage_active and obs.dy_outage_severity >= 1.0:
            entry_mean, entry_p95 = 1.5, 4.5
        elif obs.dy_outage_active:
            entry_mean, entry_p95 = 0.6, 2.0
        else:
            entry_mean, entry_p95 = 0.10, 0.50

        # Evaluate "do nothing" baseline
        ck_no_vec = np.full(win_len, obs.open_ck, dtype=int)
        sec_no_vec = np.full(win_len, min(obs.open_sec, obs.max_avail_sec), dtype=int)
        pred_no = predict_tandem_tat(
            s_org_ck, s_org_dir, s_tr_ck, s_tr_sec,
            ck_no_vec, sec_no_vec, tcfg,
            init_q_ck=obs.q_ck, init_q_sec=obs.q_sec,
            entry_wq_mean_const=entry_mean, entry_wq_p95_const=entry_p95,
            ck_station=self.ck_station, sec_station=self.sec_station,
        )

        # Stage-budget split for fast candidate bracketing (~4.5m walk+svc+entry leaves ~9m wait budget)
        wait_budget = max(2.5, self.safety_target - (tcfg.entry_to_checkin_min + tcfg.checkin_to_security_min + 1.0 / tcfg.checkin_rate_per_min + 1.0 / tcfg.security_rate_per_min + entry_mean))
        peak_ck_lam = float(np.max(s_org_ck + s_tr_ck))
        peak_sec_lam = float(np.max(s_org_ck + s_org_dir + s_tr_ck + s_tr_sec))

        c_ck_lo = max(obs.min_allowed_ck, tcfg.checkin_min)
        c_sec_lo = min(obs.max_avail_sec, max(obs.min_allowed_sec, tcfg.security_min))

        # Tight transient check-in candidates around analytical lower bound
        ck_seed = self._stage_lower_bound(peak_ck_lam, obs.q_ck, tcfg.checkin_rate_per_min, tcfg.checkin_cv ** 2, 0.55 * wait_budget, c_ck_lo, tcfg.checkin_max)
        sec_seed = self._stage_lower_bound(peak_sec_lam, obs.q_sec, tcfg.security_rate_per_min, tcfg.security_cv ** 2, 0.45 * wait_budget, c_sec_lo, obs.max_avail_sec)

        ck_candidates = sorted({c for c in [c_ck_lo, ck_seed - 2, ck_seed - 1, ck_seed, ck_seed + 1, ck_seed + 2, ck_seed + 3, ck_seed + 4, obs.open_ck, tcfg.checkin_max] if c_ck_lo <= c <= tcfg.checkin_max})
        sec_candidates = sorted({c for c in [c_sec_lo, sec_seed - 2, sec_seed - 1, sec_seed, sec_seed + 1, sec_seed + 2, sec_seed + 3, sec_seed + 4, min(obs.open_sec, obs.max_avail_sec), obs.max_avail_sec] if c_sec_lo <= c <= obs.max_avail_sec})

        # Step 1: pick best Check-in lane count keeping ck_wq_p95 comfortably inside budget
        best_ck = obs.open_ck
        ck_target_wq = 0.55 * wait_budget
        ck_feasible_found = False
        best_ck_cost = float("inf")
        best_ck_infeas_key = (float("inf"), float("inf"), float("inf"))
        lag_ck = min(win_len - 1, int(round(tcfg.checkin_open_lag_min)))
        chosen_ck_res = None

        for c_ck in ck_candidates:
            ck_vec = self._lane_schedule_vec(obs.open_ck, c_ck, tcfg.checkin_open_lag_min, win_len)
            ck_pmf0 = self.ck_station.make_initial_pmf(obs.q_ck + ck_vec[0])
            res_ck = self.ck_station.propagate(
                s_org_ck + s_tr_ck, ck_vec, init_pmf=ck_pmf0, init_q_waiting=obs.q_ck
            )
            p95_ck = float(np.max(res_ck.wq_p95))
            sw_ck = abs(c_ck - obs.open_ck) * tcfg.switch_cost_per_lane
            cost_ck = c_ck * tcfg.checkin_cost_per_hr * (tcfg.lookahead_min / 60.0) + sw_ck
            if p95_ck <= ck_target_wq:
                if (not ck_feasible_found) or (cost_ck < best_ck_cost):
                    ck_feasible_found = True
                    best_ck_cost = cost_ck
                    best_ck = c_ck
                    chosen_ck_res = res_ck
            elif not ck_feasible_found:
                # Rank infeasible backlog epochs by post-lag P95 & ending queue to avoid lag-window ties
                post_lag_ck = float(np.max(res_ck.wq_p95[lag_ck:]))
                end_ck_q = float(res_ck.lq_mean[-1])
                infeas_key = (round(post_lag_ck, 2), round(end_ck_q, 1), round(cost_ck, 2))
                if infeas_key < best_ck_infeas_key:
                    best_ck_infeas_key = infeas_key
                    best_ck = c_ck
                    chosen_ck_res = res_ck

        # Step 2: evaluate Security candidates given chosen Check-in throughput & verify full tandem P95 TAT
        best_sec = min(obs.open_sec, obs.max_avail_sec)
        best_pair_cost = float("inf")
        best_tat_p95 = float("inf")
        best_infeas_key = (float("inf"), float("inf"), float("inf"))
        best_post_lag_tat = float("inf")
        lag_sec = min(win_len - 1, int(round(tcfg.security_open_lag_min)))
        feasible_found = False

        ck_vec_best = self._lane_schedule_vec(obs.open_ck, best_ck, tcfg.checkin_open_lag_min, win_len)
        for c_sec in sec_candidates:
            sec_vec = self._lane_schedule_vec(min(obs.open_sec, obs.max_avail_sec), c_sec, tcfg.security_open_lag_min, win_len)
            pred = predict_tandem_tat(
                s_org_ck, s_org_dir, s_tr_ck, s_tr_sec,
                ck_vec_best, sec_vec, tcfg,
                init_q_ck=obs.q_ck, init_q_sec=obs.q_sec,
                entry_wq_mean_const=entry_mean, entry_wq_p95_const=entry_p95,
                ck_station=self.ck_station, sec_station=self.sec_station,
                precomputed_ck_res=chosen_ck_res,
            )
            sw_cost = (abs(best_ck - obs.open_ck) + abs(c_sec - obs.open_sec)) * tcfg.switch_cost_per_lane
            tot_cost = (
                best_ck * tcfg.checkin_cost_per_hr + c_sec * tcfg.security_cost_per_hr
            ) * (tcfg.lookahead_min / 60.0) + sw_cost
            if pred.peak_tat_p95 <= self.safety_target:
                if (not feasible_found) or (tot_cost < best_pair_cost):
                    feasible_found = True
                    best_pair_cost = tot_cost
                    best_sec = c_sec
                    best_tat_p95 = pred.peak_tat_p95
            elif not feasible_found:
                # Rank infeasible backlog epochs by post-lag TAT & ending queue to avoid lag-window ties
                post_lag_tat = float(np.max(pred.tat_p95_1min[lag_sec:]))
                end_backlog = float(pred.sec_lq_mean[-1] + pred.ck_lq_mean[-1])
                key = (round(post_lag_tat, 2), round(end_backlog, 1), round(tot_cost, 2))
                if key < best_infeas_key:
                    best_infeas_key = key
                    best_post_lag_tat = post_lag_tat
                    best_tat_p95 = pred.peak_tat_p95
                    best_sec = c_sec

        # Also check if bumping Check-in by +2 rescues TAT when Security alone didn't reach target
        if not feasible_found and best_ck + 2 <= tcfg.checkin_max:
            for c_ck_alt in sorted({min(tcfg.checkin_max, best_ck + 2), tcfg.checkin_max}):
                ck_vec_alt = self._lane_schedule_vec(obs.open_ck, c_ck_alt, tcfg.checkin_open_lag_min, win_len)
                sec_vec_max = self._lane_schedule_vec(min(obs.open_sec, obs.max_avail_sec), obs.max_avail_sec, tcfg.security_open_lag_min, win_len)
                pred_alt = predict_tandem_tat(
                    s_org_ck, s_org_dir, s_tr_ck, s_tr_sec,
                    ck_vec_alt, sec_vec_max, tcfg,
                    init_q_ck=obs.q_ck, init_q_sec=obs.q_sec,
                    entry_wq_mean_const=entry_mean, entry_wq_p95_const=entry_p95,
                    ck_station=self.ck_station, sec_station=self.sec_station,
                )
                alt_post_lag = float(np.max(pred_alt.tat_p95_1min[lag_sec:]))
                if alt_post_lag < best_post_lag_tat:
                    best_post_lag_tat = alt_post_lag
                    best_ck = c_ck_alt
                    best_sec = obs.max_avail_sec
                    best_tat_p95 = pred_alt.peak_tat_p95

        # Construct clear plain-English explanation
        d_ck = best_ck - obs.open_ck
        d_sec = best_sec - obs.open_sec
        parts: List[str] = []
        if d_ck > 0:
            parts.append(f"Open +{d_ck} check-in")
        elif d_ck < 0:
            parts.append(f"Close {d_ck} check-in")
        if d_sec > 0:
            parts.append(f"Open +{d_sec} security")
        elif d_sec < 0:
            parts.append(f"Close {d_sec} security")
        action_str = " & ".join(parts) if parts else "Hold current lanes"

        drivers: List[str] = [f"{up_deps} dep / {up_arrs} arr in next 45m"]
        if up_xfer_pax > 0:
            drivers.append(f"{up_xfer_pax} inbound transfers")
        if obs.q_ck >= 8 or obs.q_sec >= 8:
            drivers.append(f"live queues CK={obs.q_ck}, SEC={obs.q_sec}")
        if obs.sec_outage_active:
            drivers.append(f"SEC lane cap={obs.max_avail_sec} (outage)")
        if obs.dy_outage_active:
            drivers.append(f"DY outage ({int(obs.dy_outage_severity*100)}%)")
        alert = ""
        if best_tat_p95 > self.hard_tat_target:
            alert = " [CAPACITY ALERT: max lanes active]"
        reason = f"{action_str} ({'; '.join(drivers)}). P95 TAT: {pred_no.peak_tat_p95:.1f}m -> {best_tat_p95:.1f}m.{alert}"

        self.decision_log.append(
            AgentDecisionRecord(
                epoch_idx=obs.epoch_idx,
                time_min=obs.time_min,
                time_str=_fmt_clock(self.schedule.start_hour, obs.time_min),
                upcoming_dep_flights=up_deps,
                upcoming_arr_flights=up_arrs,
                upcoming_origin_pax=up_orig_pax,
                upcoming_transfer_pax=up_xfer_pax,
                obs_q_ck=obs.q_ck,
                obs_q_sec=obs.q_sec,
                prev_c_ck=obs.open_ck,
                prev_c_sec=obs.open_sec,
                target_c_ck=best_ck,
                target_c_sec=best_sec,
                pred_tat_p95_no_action=round(pred_no.peak_tat_p95, 2),
                pred_tat_p95_after_action=round(best_tat_p95, 2),
                reason=reason,
            )
        )
        return best_ck, best_sec


# =============================================================================
# Offline-First + Optional Gemini REST "Ask the Duty Agent" Advisor
# =============================================================================

def _parse_time_to_min_since_start(text: str, start_hour: int = 4, default_min: float = 120.0) -> float:
    m = re.search(r"\b(\d{1,2}):(\d{2})\b", text)
    if m:
        hh, mm = int(m.group(1)), int(m.group(2))
        val = (hh - start_hour) * 60 + mm
        return float(max(0, min(1020, val)))
    return default_min


def parse_duty_query(query_text: str, tcfg: TandemTerminalConfig, start_hour: int = 4) -> Dict[str, Any]:
    """Deterministically extract disruption parameters from a plain-English query."""
    q = query_text.lower()
    params: Dict[str, Any] = {
        "delay_window": None,
        "delay_min": 0.0,
        "movement_filter": "arrival",
        "extra_departures": [],
        "dy_outage": OutageConfig(severity=0.0, start_min=120.0, duration_min=0.0),
        "sec_outage": SecurityOutageConfig(lanes_down=0, start_min=120.0, duration_min=0.0),
        "tat_target_min": tcfg.tat_p95_max_min,
        "parsed_notes": [],
    }

    t_ref = _parse_time_to_min_since_start(q, start_hour=start_hour, default_min=120.0)

    # Duration helper
    m_dur = re.search(r"for\s+(\d+)\s*(?:min|m|minutes)", q)
    dur_min = float(m_dur.group(1)) if m_dur else 60.0
    m_hr = re.search(r"for\s+(\d+(?:\.\d+)?)\s*(?:hr|hour|hours)", q)
    if m_hr:
        dur_min = float(m_hr.group(1)) * 60.0

    # 1. Delays (arrivals / departures / flights)
    if "delay" in q or "late" in q:
        m_del = re.search(r"(\d+)\s*(?:min|m|minutes)", q)
        delay_val = float(m_del.group(1)) if m_del else 30.0
        mov = "arrival" if ("arrival" in q or "inbound" in q) else ("departure" if "departure" in q else "both")
        params["delay_window"] = (max(0.0, t_ref - 30.0), t_ref + 90.0)
        params["delay_min"] = delay_val
        params["movement_filter"] = mov
        params["parsed_notes"].append(f"Delayed {mov} flights in [{_fmt_clock(start_hour, max(0.0, t_ref-30.0))}–{_fmt_clock(start_hour, t_ref+90.0)}] by +{int(delay_val)} min")

    # 2. Extra surge flights
    m_add = re.search(r"(?:add|extra|surge)\s+(\d+)\s*(?:extra\s+)?(?:flight|flights|charter)", q)
    if m_add:
        n_extra = max(1, min(10, int(m_add.group(1))))
        dep_t = _parse_time_to_min_since_start(q, start_hour=start_hour, default_min=180.0)
        params["extra_departures"] = [(dep_t + i * 5.0, 175) for i in range(n_extra)]
        params["parsed_notes"].append(f"Added {n_extra} extra departure flights (~175 pax each) around {_fmt_clock(start_hour, dep_t)}")

    # 3. Security X-ray / lane outage
    if "security" in q and any(w in q for w in ["close", "down", "outage", "fail", "x-ray", "xray"]):
        m_lanes = re.search(r"(\d+)\s*(?:security|x-?ray|lane|lanes)", q)
        n_down = int(m_lanes.group(1)) if m_lanes else 2
        params["sec_outage"] = SecurityOutageConfig(lanes_down=n_down, start_min=t_ref, duration_min=dur_min)
        params["parsed_notes"].append(f"Closed {n_down} security lane(s) at {_fmt_clock(start_hour, t_ref)} for {int(dur_min)} min")

    # 4. DigiYatra outage
    if "digiyatra" in q or "e-gate" in q or "biometric" in q or re.search(r"\bdy\b", q):
        if any(w in q for w in ["outage", "down", "fail", "crash", "slow"]):
            sev = 0.5 if ("50%" in q or "partial" in q or "half" in q) else 1.0
            params["dy_outage"] = OutageConfig(severity=sev, start_min=t_ref, duration_min=dur_min)
            params["parsed_notes"].append(f"DigiYatra {int(sev*100)}% outage at {_fmt_clock(start_hour, t_ref)} for {int(dur_min)} min")

    # 5. Custom TAT target
    m_tat = re.search(r"tat\s*(?:under|below|<=|<|target\s*(?:to)?)\s*(\d+(?:\.\d+)?)", q)
    if m_tat:
        tgt = float(np.clip(float(m_tat.group(1)), 9.0, 25.0))
        params["tat_target_min"] = tgt
        params["parsed_notes"].append(f"Set end-to-end P95 TAT target to {tgt:.1f} min")

    if not params["parsed_notes"]:
        params["parsed_notes"].append("No explicit disruption detected — running baseline schedule evaluation.")
    return params


class DutyAgentAdvisor:
    """Runs grounded OR Gate Control simulations for natural-language duty-manager queries."""

    def __init__(
        self,
        base_schedule: FlightSchedule,
        archetype: ArchetypeConfig,
        tcfg: TandemTerminalConfig,
        svc_dy: ServiceDistConfig,
        svc_manual: ServiceDistConfig,
        adoption_share: float = 0.50,
    ) -> None:
        self.base_schedule = base_schedule
        self.archetype = archetype
        self.tcfg = tcfg
        self.svc_dy = svc_dy
        self.svc_manual = svc_manual
        self.adoption_share = float(adoption_share)

    def answer_query(
        self,
        query_text: str,
        gemini_api_key: Optional[str] = None,
        n_reps: int = 2,
    ) -> Dict[str, Any]:
        parsed = parse_duty_query(query_text, self.tcfg, start_hour=self.archetype.start_hour)
        disrupted = apply_schedule_disruption(
            self.base_schedule,
            delay_window=parsed["delay_window"],
            delay_min=parsed["delay_min"],
            movement_filter=parsed["movement_filter"],
            extra_departures=parsed["extra_departures"] or None,
            propagate=True,
        )
        agent = TerminalGateControlAgent(
            disrupted, self.archetype, self.tcfg,
            target_tat_p95_min=parsed["tat_target_min"],
        )
        sim = TandemTerminalSimulator(
            disrupted, self.archetype, self.tcfg, self.svc_dy, self.svc_manual,
            adoption_share=self.adoption_share,
            dy_outage=parsed["dy_outage"],
            sec_outage=parsed["sec_outage"],
        )
        res_list = sim.run(agent, n_reps=n_reps, target_tat_p95=parsed["tat_target_min"])
        res = res_list[0]

        # Also compare against Static Peak on identical disruption
        static_ctrl = StaticPeakController(self.tcfg.static_peak_checkin, self.tcfg.static_peak_security)
        static_res = sim.run(static_ctrl, n_reps=1, target_tat_p95=parsed["tat_target_min"])[0]
        savings_pct = (static_res.total_staffing_cost - res.total_staffing_cost) / max(1e-9, static_res.total_staffing_cost) * 100.0

        log_df = pd.DataFrame([r.__dict__ for r in res.decision_log])
        active_changes = [r for r in res.decision_log if r.target_c_ck != r.prev_c_ck or r.target_c_sec != r.prev_c_sec]
        top_actions = [f"- **{r.time_str}**: {r.reason}" for r in active_changes[:6]]

        offline_briefing = (
            f"**Parsed Scenario:** {'; '.join(parsed['parsed_notes'])}\n"
            f"- **Linked Outbound Departures Delayed:** `{disrupted.propagated_departures_count}` flights\n"
            f"- **Agent End-to-End P95 TAT:** `{res.tat_p95_min:.2f} min` (Mean `{res.tat_mean_min:.2f} min`, "
            f"`{res.pct_windows_under_15m:.1f}%` of 15-min windows ≤ `{parsed['tat_target_min']:.1f} min`)\n"
            f"- **Staffing Cost vs. Static Peak:** `{res.total_staffing_cost:.1f}` vs. `{static_res.total_staffing_cost:.1f}` units/day "
            f"(**{savings_pct:+.1f}%** {'savings' if savings_pct >= 0 else 'extra'})\n"
            f"- **Key Lane Actions:**\n" + ("\n".join(top_actions) if top_actions else "- Lanes stayed steady throughout.")
        )

        llm_note = None
        if gemini_api_key and gemini_api_key.strip():
            llm_note = self._synthesize_with_gemini_rest(query_text, parsed, res, static_res, savings_pct, active_changes[:6], gemini_api_key.strip())

        return {
            "briefing": llm_note or offline_briefing,
            "used_gemini": llm_note is not None,
            "parsed": parsed,
            "agent_result": res,
            "static_result": static_res,
            "savings_pct": savings_pct,
            "decision_df": log_df,
            "disrupted_schedule": disrupted,
        }

    def _synthesize_with_gemini_rest(
        self,
        query_text: str,
        parsed: Dict[str, Any],
        res: TandemSimResult,
        static_res: TandemSimResult,
        savings_pct: float,
        key_actions: List[AgentDecisionRecord],
        api_key: str,
    ) -> Optional[str]:
        """Optional Gemini REST synthesis grounded strictly in verified OR engine outputs."""
        payload_data = {
            "query": query_text,
            "scenario_notes": parsed["parsed_notes"],
            "tat_target_min": parsed["tat_target_min"],
            "agent_tat_p95_min": round(res.tat_p95_min, 2),
            "agent_tat_mean_min": round(res.tat_mean_min, 2),
            "windows_under_target_pct": round(res.pct_windows_under_15m, 1),
            "agent_cost": round(res.total_staffing_cost, 1),
            "static_cost": round(static_res.total_staffing_cost, 1),
            "cost_savings_vs_static_pct": round(savings_pct, 1),
            "key_actions": [r.reason for r in key_actions],
        }
        prompt = (
            "You are an airport terminal operations duty advisor. Using ONLY the verified JSON numbers below "
            "(do NOT invent any figures), write a concise 4-5 bullet executive briefing answering the user's question:\n"
            + json.dumps(payload_data, indent=2)
        )
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
        body = json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data["candidates"][0]["content"]["parts"][0]["text"]
        except (urllib.error.URLError, KeyError, IndexError, TimeoutError, ValueError):
            return None
