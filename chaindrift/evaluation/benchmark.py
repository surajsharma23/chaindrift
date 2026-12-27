"""
Benchmark Runner and Evaluation Protocols for Concept Drift Detection on Dynamic Graphs.

Quantifies:
- Mean Time to Detection (MTD / Latency)
- False Alarm Rate (FAR) under stationary distribution
- Lead time before model F1 degradation
- Comparison across ChainDrift and 4 standard baselines
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
import numpy as np
import torch
from chaindrift.data.temporal_graph import TemporalGraphStream
from chaindrift.data.synthetic_generator import DriftEvent
from chaindrift.models.gnn_backbones import BitcoinGCN, BitcoinGAT, BitcoinGraphSAGE
from chaindrift.models.trainer import TemporalGNNTrainer
from chaindrift.detector.chaindrift_detector import ChainDriftDetector
from chaindrift.detector.baselines import (
    CovariateShiftDetector,
    PredictionEntropyDetector,
    TopologicalDriftDetector,
    SupervisedErrorDetector
)
from chaindrift.detector.alert_manager import AlertLevel


@dataclass
class DetectorBenchmarkResult:
    detector_name: str
    scores: List[float]
    alarm_timesteps: List[int]
    warning_timesteps: List[int]
    detection_latencies: Dict[str, Optional[int]]  # Latency per drift event
    false_alarm_rate: float
    total_alarms: int


@dataclass
class BenchmarkResults:
    timesteps: List[int]
    drift_events: List[DriftEvent]
    model_metrics: List[Dict[str, float]]
    detector_results: Dict[str, DetectorBenchmarkResult]

    def to_summary_dict(self) -> Dict[str, Dict[str, Any]]:
        summary = {}
        for name, res in self.detector_results.items():
            summary[name] = {
                "False Alarm Rate (FAR)": f"{res.false_alarm_rate:.2%}",
                "Total Alarms": res.total_alarms,
                "Latencies": res.detection_latencies
            }
        return summary


class BenchmarkRunner:
    """
    Executes comprehensive comparative experiments across ChainDrift and baselines.
    """
    def __init__(
        self,
        stream: TemporalGraphStream,
        drift_events: List[DriftEvent],
        train_timesteps: int = 5,
        model_type: str = "gcn",
        seed: int = 42
    ):
        self.stream = stream
        self.drift_events = drift_events
        self.train_timesteps = train_timesteps
        self.model_type = model_type
        self.seed = seed

    def run(self, verbose: bool = True) -> BenchmarkResults:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        ref_snapshots = self.stream.snapshots[:self.train_timesteps]
        eval_snapshots = self.stream.snapshots[self.train_timesteps:]
        in_channels = self.stream[0].num_features

        # 1. Initialize and train model on reference snapshots
        if self.model_type.lower() == "gat":
            model = BitcoinGAT(in_channels=in_channels, hidden_channels=32, heads=2, out_channels=2)
        elif self.model_type.lower() == "sage":
            model = BitcoinGraphSAGE(in_channels=in_channels, hidden_channels=48, out_channels=2)
        else:
            model = BitcoinGCN(in_channels=in_channels, hidden_channels=48, out_channels=2)

        if verbose:
            print(f"[Benchmark] Training {self.model_type.upper()} backbone on snapshots 1..{self.train_timesteps}...")

        trainer = TemporalGNNTrainer(model, lr=0.01)
        trainer.train_on_snapshots(ref_snapshots, epochs=40, verbose=False)

        # 2. Evaluate model across all snapshots
        if verbose:
            print("[Benchmark] Evaluating model performance across timeline...")
        model_metrics = trainer.evaluate_stream(self.stream)

        # 3. Initialize all detectors
        if verbose:
            print("[Benchmark] Calibrating reference distributions for all detectors...")

        chaindrift = ChainDriftDetector(model, sample_size_per_step=12)
        chaindrift.fit_reference(ref_snapshots, verbose=False)

        covariate = CovariateShiftDetector()
        covariate.fit_reference(ref_snapshots)

        entropy_det = PredictionEntropyDetector(model)
        entropy_det.fit_reference(ref_snapshots)

        topology_det = TopologicalDriftDetector()
        topology_det.fit_reference(ref_snapshots)

        supervised_oracle = SupervisedErrorDetector(label_delay=0)
        ref_errors = [m["error_rate"] for m in model_metrics[:self.train_timesteps]]
        supervised_oracle.fit_reference(ref_errors)

        detectors = {
            "ChainDrift (Ours)": chaindrift,
            "Covariate Shift (MMD/Wass)": covariate,
            "Prediction Entropy": entropy_det,
            "Topological Drift": topology_det,
            "Supervised Error (Oracle)": supervised_oracle
        }

        # 4. Stream evaluation snapshots through detectors
        detector_histories: Dict[str, Dict[str, List]] = {
            name: {"scores": [], "alarms": [], "warnings": []}
            for name in detectors.keys()
        }

        if verbose:
            print(f"[Benchmark] Streaming {len(self.stream)} snapshots through monitoring pipeline...")

        for s in self.stream:
            t = s.time_step
            # ChainDrift
            if t <= self.train_timesteps:
                # In reference period, score internal baseline
                cd_score = chaindrift.baseline_mean
                cd_is_alarm, cd_is_warn = False, False
            else:
                alert_cd = chaindrift.update(s)
                cd_score = alert_cd.score
                cd_is_alarm = alert_cd.is_alarm()
                cd_is_warn = alert_cd.is_warning()

            detector_histories["ChainDrift (Ours)"]["scores"].append(cd_score)
            if cd_is_alarm:
                detector_histories["ChainDrift (Ours)"]["alarms"].append(t)
            if cd_is_warn:
                detector_histories["ChainDrift (Ours)"]["warnings"].append(t)

            # Covariate Shift
            if t <= self.train_timesteps:
                cov_score = covariate.baseline_mean
                cov_alarm, cov_warn = False, False
            else:
                alert_cov = covariate.update(s)
                cov_score = alert_cov.score
                cov_alarm, cov_warn = alert_cov.is_alarm(), alert_cov.is_warning()

            detector_histories["Covariate Shift (MMD/Wass)"]["scores"].append(cov_score)
            if cov_alarm:
                detector_histories["Covariate Shift (MMD/Wass)"]["alarms"].append(t)
            if cov_warn:
                detector_histories["Covariate Shift (MMD/Wass)"]["warnings"].append(t)

            # Prediction Entropy
            if t <= self.train_timesteps:
                ent_score = entropy_det.baseline_mean
                ent_alarm, ent_warn = False, False
            else:
                alert_ent = entropy_det.update(s)
                ent_score = alert_ent.score
                ent_alarm, ent_warn = alert_ent.is_alarm(), alert_ent.is_warning()

            detector_histories["Prediction Entropy"]["scores"].append(ent_score)
            if ent_alarm:
                detector_histories["Prediction Entropy"]["alarms"].append(t)
            if ent_warn:
                detector_histories["Prediction Entropy"]["warnings"].append(t)

            # Topological Drift
            if t <= self.train_timesteps:
                top_score = topology_det.baseline_mean
                top_alarm, top_warn = False, False
            else:
                alert_top = topology_det.update(s)
                top_score = alert_top.score
                top_alarm, top_warn = alert_top.is_alarm(), alert_top.is_warning()

            detector_histories["Topological Drift"]["scores"].append(top_score)
            if top_alarm:
                detector_histories["Topological Drift"]["alarms"].append(t)
            if top_warn:
                detector_histories["Topological Drift"]["warnings"].append(t)

            # Supervised Error
            err = model_metrics[t - 1]["error_rate"]
            if t <= self.train_timesteps:
                sup_score = supervised_oracle.baseline_error
                sup_alarm, sup_warn = False, False
            else:
                alert_sup = supervised_oracle.update(t, err)
                sup_score = alert_sup.score
                sup_alarm, sup_warn = alert_sup.is_alarm(), alert_sup.is_warning()

            detector_histories["Supervised Error (Oracle)"]["scores"].append(sup_score)
            if sup_alarm:
                detector_histories["Supervised Error (Oracle)"]["alarms"].append(t)
            if sup_warn:
                detector_histories["Supervised Error (Oracle)"]["warnings"].append(t)

        # 5. Compute scientific metrics (Latency and False Alarm Rate)
        detector_results: Dict[str, DetectorBenchmarkResult] = {}
        drift_timesteps = [d.time_step for d in self.drift_events]
        first_drift_t = min(drift_timesteps) if drift_timesteps else 999

        for name, history in detector_histories.items():
            alarms = history["alarms"]
            warnings = history["warnings"]

            # False alarms: alarms occurring BEFORE the first true drift event and after train period
            stationary_steps = [t for t in range(self.train_timesteps + 1, first_drift_t)]
            num_stationary = len(stationary_steps)
            false_alarms = [t for t in alarms if t in stationary_steps]
            far = float(len(false_alarms) / max(num_stationary, 1))

            # Latency per drift event: steps from drift event to first subsequent alarm
            latencies = {}
            for d in self.drift_events:
                subsequent_alarms = [t for t in alarms if t >= d.time_step]
                if subsequent_alarms:
                    latency = min(subsequent_alarms) - d.time_step
                else:
                    latency = None  # Failed to detect
                latencies[f"t={d.time_step} ({d.drift_type})"] = latency

            detector_results[name] = DetectorBenchmarkResult(
                detector_name=name,
                scores=history["scores"],
                alarm_timesteps=alarms,
                warning_timesteps=warnings,
                detection_latencies=latencies,
                false_alarm_rate=far,
                total_alarms=len(alarms)
            )

        all_timesteps = self.stream.get_time_steps()
        return BenchmarkResults(
            timesteps=all_timesteps,
            drift_events=self.drift_events,
            model_metrics=model_metrics,
            detector_results=detector_results
        )
