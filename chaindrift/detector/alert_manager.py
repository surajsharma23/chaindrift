"""
Alert Manager and Root-Cause Diagnostic Interpreter for Concept Drift.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Any, Optional
import numpy as np


class AlertLevel(Enum):
    NORMAL = 0
    WARNING = 1
    DRIFT_ALARM = 2


@dataclass
class DriftAlert:
    """
    Represents an alert emitted by a drift detection engine.
    """
    time_step: int
    level: AlertLevel
    score: float
    warning_threshold: float
    alarm_threshold: float
    detector_name: str
    details: Dict[str, Any] = field(default_factory=dict)
    root_cause_diagnosis: str = ""

    def is_alarm(self) -> bool:
        return self.level == AlertLevel.DRIFT_ALARM

    def is_warning(self) -> bool:
        return self.level == AlertLevel.WARNING


class AlertManager:
    """
    Maintains alert histories and generates interpretable forensic reports.
    """
    def __init__(self, warning_sigma: float = 2.0, alarm_sigma: float = 3.0, min_relative_margin: float = 0.25):
        self.warning_sigma = warning_sigma
        self.alarm_sigma = alarm_sigma
        self.min_relative_margin = min_relative_margin
        self.history: List[DriftAlert] = []

    def evaluate_score(
        self,
        time_step: int,
        score: float,
        baseline_mean: float,
        baseline_std: float,
        detector_name: str,
        details: Optional[Dict[str, Any]] = None,
        feature_shifts: Optional[Dict[str, float]] = None
    ) -> DriftAlert:
        """
        Determines the alert level and generates automated diagnostic text.
        Applies a minimum effect size margin to avoid false alarms when baseline variance is artificially small.
        """
        std = max(baseline_std, 1e-4)
        margin = max(self.alarm_sigma * std, self.min_relative_margin * baseline_mean)
        warn_margin = max(self.warning_sigma * std, (self.min_relative_margin * 0.6) * baseline_mean)

        warn_thresh = baseline_mean + warn_margin
        alarm_thresh = baseline_mean + margin

        if score >= alarm_thresh:
            level = AlertLevel.DRIFT_ALARM
        elif score >= warn_thresh:
            level = AlertLevel.WARNING
        else:
            level = AlertLevel.NORMAL

        diagnosis = ""
        if level != AlertLevel.NORMAL:
            diag_parts = []
            if details and "mmd2" in details and details["mmd2"] > 0.05:
                diag_parts.append("Significant Explanation Distribution Shift (EDS)")
            if details and "alignment_drift" in details and details["alignment_drift"] > 0.3:
                diag_parts.append("Temporal Explanation Misalignment (TEA)")
            if feature_shifts:
                top_shifted = sorted(feature_shifts.items(), key=lambda kv: abs(kv[1]), reverse=True)[:3]
                shift_desc = ", ".join([f"{k} ({v:+.2f})" for k, v in top_shifted])
                diag_parts.append(f"Dominant feature attribution shifts: {shift_desc}")
            
            diagnosis = "; ".join(diag_parts) if diag_parts else "Distribution variance exceeds threshold."

        alert = DriftAlert(
            time_step=time_step,
            level=level,
            score=score,
            warning_threshold=warn_thresh,
            alarm_threshold=alarm_thresh,
            detector_name=detector_name,
            details=details or {},
            root_cause_diagnosis=diagnosis
        )
        self.history.append(alert)
        return alert

    def get_alarms(self) -> List[DriftAlert]:
        return [a for a in self.history if a.is_alarm()]

    def get_warnings(self) -> List[DriftAlert]:
        return [a for a in self.history if a.is_warning()]
