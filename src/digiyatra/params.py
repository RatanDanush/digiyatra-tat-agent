"""Typed configuration dataclasses and YAML loaders for DigiYatra capacity planning."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"


@dataclass
class ServiceDistConfig:
    """Service-time distribution specification for a single verification channel."""

    dist: str = "lognormal"  # exponential | gamma | lognormal | biometric_retry
    mean_sec: float = 10.0
    cv: float = 0.50
    retry_prob: float = 0.0
    retry_extra_sec: float = 0.0

    def __post_init__(self) -> None:
        valid = {"exponential", "gamma", "lognormal", "biometric_retry"}
        if self.dist not in valid:
            raise ValueError(f"Unsupported distribution '{self.dist}'; expected one of {valid}")
        if self.mean_sec <= 0:
            raise ValueError("mean_sec must be positive")
        if self.cv < 0:
            raise ValueError("cv must be non-negative")
        if not (0.0 <= self.retry_prob <= 1.0):
            raise ValueError("retry_prob must be in [0, 1]")

    @property
    def effective_mean_min(self) -> float:
        """Expected effective service time in minutes (including optional retry)."""
        if self.dist == "biometric_retry":
            return (self.mean_sec + self.retry_prob * self.retry_extra_sec) / 60.0
        return self.mean_sec / 60.0

    @property
    def effective_rate_per_min(self) -> float:
        """Effective service rate mu in passengers per minute."""
        return 1.0 / self.effective_mean_min

    @property
    def effective_cv2(self) -> float:
        """Effective squared coefficient of variation of service time."""
        if self.dist == "exponential":
            return 1.0
        base_mean = self.mean_sec / 60.0
        base_var = (self.cv * base_mean) ** 2
        if self.dist == "biometric_retry" and self.retry_prob > 0 and self.retry_extra_sec > 0:
            extra = self.retry_extra_sec / 60.0
            # Mixture variance: E[Var(S|R)] + Var(E[S|R]); extra time is exponential/deterministic approx
            # Here retry adds an exponential/gamma extra stage with CV=0.5 around retry_extra_sec
            extra_var = (0.5 * extra) ** 2
            cond_var = base_var + self.retry_prob * extra_var
            between_var = self.retry_prob * (1.0 - self.retry_prob) * (extra ** 2)
            total_mean = self.effective_mean_min
            return (cond_var + between_var) / (total_mean ** 2)
        return self.cv ** 2


@dataclass
class OutageConfig:
    """Biometric disruption parameters."""

    severity: float = 0.0  # 0.0 = none, 0.5 = 50% offline, 1.0 = complete outage
    start_min: float = 110.0
    duration_min: float = 60.0
    detection_lag_min: float = 3.0
    reroute_on_partial: bool = False  # If True, excess queue spills over during partial outage

    def __post_init__(self) -> None:
        if not (0.0 <= self.severity <= 1.0):
            raise ValueError("severity must be in [0, 1]")
        if self.duration_min < 0 or self.detection_lag_min < 0:
            raise ValueError("Outage duration and lag must be non-negative")


@dataclass
class SwitchingCurveConfig:
    """Hysteretic switching thresholds for standby and hybrid gates."""

    q_on: int = 18
    q_off: int = 6
    min_hold_min: float = 10.0

    def __post_init__(self) -> None:
        if self.q_off >= self.q_on:
            raise ValueError("q_off must be strictly less than q_on to prevent thrashing")


@dataclass
class PolicyConfig:
    """Gate allocation and dynamic contingency policy configuration."""

    policy_type: str = "fixed"  # fixed | standby_backup | flexible_hybrid
    c_digiyatra: int = 3
    c_manual: int = 8
    c_standby: int = 0
    c_hybrid: int = 0
    mobilization_lag_min: float = 10.0
    switching_lag_min: float = 5.0
    switching_curve: SwitchingCurveConfig = field(default_factory=SwitchingCurveConfig)

    def __post_init__(self) -> None:
        valid = {"fixed", "standby_backup", "flexible_hybrid"}
        if self.policy_type not in valid:
            raise ValueError(f"Unsupported policy_type '{self.policy_type}'; expected one of {valid}")
        if min(self.c_digiyatra, self.c_manual, self.c_standby, self.c_hybrid) < 0:
            raise ValueError("Gate counts must be non-negative")
        if self.c_manual == 0 and self.c_standby == 0 and self.c_hybrid == 0:
            raise ValueError("At least one manual-capable gate must exist")

    @property
    def total_base_gates(self) -> int:
        """Total physical gate bank excluding unactivated standby reserve."""
        return self.c_digiyatra + self.c_manual + self.c_hybrid


@dataclass
class SLAConfig:
    """Service-level agreement thresholds (normal ops + outage resilience)."""

    digiyatra_mean_max_min: float = 2.0
    digiyatra_p95_max_min: float = 5.0
    manual_mean_max_min: float = 5.0
    manual_p95_max_min: float = 10.0
    outage_manual_p95_max_min: float = 20.0
    outage_recovery_max_min: float = 45.0


@dataclass
class CostConfig:
    """Normalized hourly operating cost weights by gate state."""

    active_manual_per_hr: float = 1.00
    active_digiyatra_per_hr: float = 0.45
    standby_idle_per_hr: float = 0.30
    standby_active_per_hr: float = 1.00
    hybrid_dy_mode_per_hr: float = 0.65
    hybrid_manual_mode_per_hr: float = 1.15
    inr_per_cost_unit: float = 800.0


@dataclass
class FlightWave:
    departure_min: float
    passengers: int


@dataclass
class ShowUpCurveConfig:
    min_lead_min: float = 15.0
    max_lead_min: float = 165.0
    gamma_shape: float = 3.2
    gamma_scale: float = 18.0


@dataclass
class BurstWindow:
    center_min: float
    width_min: float


@dataclass
class DemandRegimeConfig:
    scale_factor: float = 1.0
    burst_amplitude: float = 0.0
    burst_windows: List[BurstWindow] = field(default_factory=list)


@dataclass
class ArchetypeConfig:
    name: str
    label: str
    horizon_minutes: float
    start_hour: int
    gate_capacity_min: int
    gate_capacity_max: int
    default_standby_max: int
    default_hybrid_max: int
    showup_curve: ShowUpCurveConfig
    flight_waves: List[FlightWave]
    demand_regimes: Dict[str, DemandRegimeConfig]
    default_outage_start_min: float = 110.0


@dataclass
class ScenarioConfig:
    """Complete scenario specification passed to the DES engine."""

    archetype: ArchetypeConfig
    demand_regime: str = "peak"
    adoption_share: float = 0.45
    service_digiyatra: ServiceDistConfig = field(default_factory=lambda: ServiceDistConfig("lognormal", 10.0, 0.50))
    service_manual: ServiceDistConfig = field(default_factory=lambda: ServiceDistConfig("lognormal", 30.0, 0.45))
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    outage: OutageConfig = field(default_factory=OutageConfig)
    sla: SLAConfig = field(default_factory=SLAConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    base_seed: int = 20261001

    def __post_init__(self) -> None:
        if not (0.0 <= self.adoption_share <= 1.0):
            raise ValueError("adoption_share must be in [0, 1]")
        if self.demand_regime not in self.archetype.demand_regimes:
            raise ValueError(
                f"Unknown demand_regime '{self.demand_regime}'; "
                f"available: {list(self.archetype.demand_regimes.keys())}"
            )


def load_archetype(name_or_path: str | Path) -> ArchetypeConfig:
    """Load an airport terminal archetype YAML configuration."""
    path = Path(name_or_path)
    if not path.exists():
        candidate = CONFIG_DIR / f"{name_or_path}.yaml"
        if candidate.exists():
            path = candidate
        else:
            raise FileNotFoundError(f"Archetype config not found: {name_or_path}")

    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    showup = ShowUpCurveConfig(**raw["showup_curve"])
    waves = [FlightWave(**w) for w in raw["flight_waves"]]
    regimes: Dict[str, DemandRegimeConfig] = {}
    for r_name, r_data in raw["demand_regimes"].items():
        bw = [BurstWindow(**b) for b in r_data.get("burst_windows", [])]
        regimes[r_name] = DemandRegimeConfig(
            scale_factor=float(r_data["scale_factor"]),
            burst_amplitude=float(r_data.get("burst_amplitude", 0.0)),
            burst_windows=bw,
        )

    return ArchetypeConfig(
        name=raw["name"],
        label=raw["label"],
        horizon_minutes=float(raw["horizon_minutes"]),
        start_hour=int(raw["start_hour"]),
        gate_capacity_min=int(raw["gate_capacity_min"]),
        gate_capacity_max=int(raw["gate_capacity_max"]),
        default_standby_max=int(raw.get("default_standby_max", 6)),
        default_hybrid_max=int(raw.get("default_hybrid_max", 6)),
        showup_curve=showup,
        flight_waves=waves,
        demand_regimes=regimes,
        default_outage_start_min=float(raw.get("default_outage_start_min", 110.0)),
    )


def load_sla_costs(path: Optional[str | Path] = None) -> Tuple[
    ServiceDistConfig,
    ServiceDistConfig,
    Dict[str, float],
    SLAConfig,
    CostConfig,
    Dict[str, float],
    Dict[str, SwitchingCurveConfig],
]:
    """Load shared service distributions, SLAs, costs, lags, and switching curves."""
    cfg_path = Path(path) if path else CONFIG_DIR / "sla_costs.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    svc_d = ServiceDistConfig(**raw["service"]["digiyatra"])
    svc_m = ServiceDistConfig(**raw["service"]["manual"])
    adoptions = {k: float(v) for k, v in raw["adoption_levels"].items()}
    sla = SLAConfig(
        digiyatra_mean_max_min=float(raw["slas"]["normal"]["digiyatra_mean_max_min"]),
        digiyatra_p95_max_min=float(raw["slas"]["normal"]["digiyatra_p95_max_min"]),
        manual_mean_max_min=float(raw["slas"]["normal"]["manual_mean_max_min"]),
        manual_p95_max_min=float(raw["slas"]["normal"]["manual_p95_max_min"]),
        outage_manual_p95_max_min=float(raw["slas"]["outage"]["manual_p95_max_min"]),
        outage_recovery_max_min=float(raw["slas"]["outage"]["recovery_time_max_min"]),
    )
    costs = CostConfig(**raw["costs"])
    lags = {k: float(v) for k, v in raw["lags"].items()}
    curves = {
        k: SwitchingCurveConfig(**v) for k, v in raw["switching_curve"].items()
    }
    return svc_d, svc_m, adoptions, sla, costs, lags, curves


def load_experiments_config(path: Optional[str | Path] = None) -> dict:
    """Load experimental factors and replication budgets."""
    cfg_path = Path(path) if path else CONFIG_DIR / "experiments.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
