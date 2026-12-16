from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from statistics import fmean

import numpy as np

from .config import PredictorConfig, PredictorKind


def _features(lengths: Sequence[tuple[int, int]]) -> tuple[int, int, int, int, float]:
    if not lengths or any(e < 1 or p < 0 for e, p in lengths):
        raise ValueError(f"Invalid batch lengths: {lengths}")
    return (
        len(lengths),
        sum(e for e, _ in lengths),
        sum(p for _, p in lengths),
        max(e + p for e, p in lengths),
        sum(e * (p + e / 2) for e, p in lengths),
    )


def _composition(lengths: Sequence[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    return tuple(sorted((e, p) for e, p in lengths))


def _scale(x: np.ndarray) -> np.ndarray:
    scale = x.std(axis=0)
    scale[scale == 0] = 1
    return scale


def fit_calibrated_latency_model(step_records: list[dict], output_path: Path) -> dict:
    from sklearn.linear_model import Ridge

    samples = defaultdict(lambda: defaultdict(list))
    for row in step_records:
        lengths = [(r["extend_input_len"], r["prefix_indices_len"]) for r in row["request_infos"]]
        if not lengths:
            continue
        latency_ms = float(row["iter_latency"]) * 1000
        if not math.isfinite(latency_ms) or latency_ms <= 0:
            raise ValueError(f"Invalid iter_latency: {row['iter_latency']}")
        count = row.get("prefill_count")
        if count is None:
            count = int(row["forward_mode"] in (1, 3))
        if not 0 <= count <= len(lengths):
            raise ValueError(f"Invalid prefill_count: {count}")
        mode = "extend" if count else "decode"
        samples[mode][_composition(lengths)].append(latency_ms)
    if not samples:
        raise ValueError("No calibration steps")
    artifact = {}
    for mode, groups in samples.items():
        x = np.asarray([_features(key) for key in groups], dtype=float)
        y = [fmean(group) for group in groups.values()]
        scale = _scale(x)
        reg = Ridge(alpha=1, positive=True).fit(
            x / scale, y, sample_weight=[len(g) for g in groups.values()]
        )
        artifact[mode] = {
            "table_ms": {json.dumps(key): latency for key, latency in zip(groups, y, strict=True)},
            "weights": (reg.coef_ / scale).tolist(),
            "intercept": float(reg.intercept_),
        }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(artifact, allow_nan=False), encoding="utf-8")
    return artifact


def _load_segments(config: PredictorConfig) -> dict[str, _Segment]:
    if config.kind == PredictorKind.LINEAR:
        return {}
    if not config.artifact_path:
        raise ValueError(f"{config.kind} requires artifact_path")
    data = json.loads(Path(config.artifact_path).read_text(encoding="utf-8"))
    if not data:
        raise ValueError("Empty latency artifact")
    if config.kind == PredictorKind.REPLAY_KNN and not data.keys() & {"extend", "decode"}:
        segments = defaultdict(dict)
        for key, seconds in data.items():
            mode = "extend" if any(e > 1 for e, _ in json.loads(key)) else "decode"
            segments[mode][key] = float(seconds) * 1000
        data = {mode: {"table_ms": table} for mode, table in segments.items()}
    if data.keys() - {"extend", "decode"}:
        raise ValueError("Expected extend or decode latency data")
    return {mode: _Segment(values) for mode, values in data.items()}


class _Segment:
    def __init__(self, data: dict):
        self.exact = {_composition(json.loads(key)): ms for key, ms in data["table_ms"].items()}
        self.latencies = np.asarray(list(self.exact.values()), dtype=float)
        if not self.exact or not np.all(np.isfinite(self.latencies) & (self.latencies > 0)):
            raise ValueError("Expected a non-empty table of positive finite latencies")
        x = np.asarray([_features(key) for key in self.exact], dtype=float)
        self.minimum = x.min(axis=0)
        self.maximum = x.max(axis=0)
        self.weights = np.asarray(data.get("weights"))
        self.intercept = data.get("intercept")
        self.mean = x[:, :3].mean(axis=0)
        self.scale = _scale(x[:, :3])
        self.points = (x[:, :3] - self.mean) / self.scale
        self.tree = None

    def interpolate(self, features: tuple, k: int) -> float:
        from sklearn.neighbors import KDTree

        if self.tree is None:
            self.tree = KDTree(self.points)
        point = (features[:3] - self.mean) / self.scale
        distances, indices = self.tree.query([point], k=min(k, len(self.points)))
        weights = 1 / np.maximum(distances[0], 1e-12)
        return float(np.average(self.latencies[indices[0]], weights=weights))


class CalibratedBatchLatencyModel:
    def __init__(self, config: PredictorConfig):
        self.config = config
        self.segments = _load_segments(config)
        self.predictions = self.exact_hits = self.knn_fallbacks = self.extrapolations = 0
        self.linear_fallbacks = 0

    @property
    def fallback_rate(self) -> float:
        return (self.knn_fallbacks + self.linear_fallbacks) / max(self.predictions, 1)

    def get_metrics(self) -> dict:
        return {
            "predictions": self.predictions,
            "exact_hits": self.exact_hits,
            "knn_fallbacks": self.knn_fallbacks,
            "linear_fallbacks": self.linear_fallbacks,
            "extrapolations": self.extrapolations,
            "fallback_rate": self.fallback_rate,
        }

    def predict_ms(self, is_extend: bool, lengths: Sequence[tuple[int, int]]) -> float:
        x = _features(lengths)
        self.predictions += 1
        cfg = self.config
        segment = self.segments.get("extend" if is_extend else "decode")
        if segment is None and cfg.kind == PredictorKind.REPLAY_KNN:
            self.knn_fallbacks += 1
            self.extrapolations += 1
            ms = next(iter(self.segments.values())).interpolate(x, cfg.knn_k)
        elif segment is None:
            if cfg.kind != PredictorKind.LINEAR:
                self.linear_fallbacks += 1
            ms = (
                cfg.base_ms + cfg.per_extend_token_ms * x[1]
                if is_extend
                else cfg.decode_base_ms + cfg.per_decode_token_ms * x[2]
            )
        elif (
            cfg.kind == PredictorKind.REPLAY_KNN and (key := _composition(lengths)) in segment.exact
        ):
            self.exact_hits += 1
            ms = segment.exact[key]
        else:
            outside = np.any(x < segment.minimum) or np.any(x > segment.maximum)
            self.extrapolations += int(outside)
            ms = None
            if cfg.kind == PredictorKind.CALIBRATED_ML and not outside:
                ms = float(segment.intercept + segment.weights @ x)
            if ms is None or ms <= 0:
                self.knn_fallbacks += 1
                ms = segment.interpolate(x, cfg.knn_k)
        if not math.isfinite(ms) or ms <= 0:
            raise ValueError(f"Non-positive or invalid latency for {x}: {ms} ms")
        return ms


def hisim_predictor_factory(latency: CalibratedBatchLatencyModel):
    from sglang_simulator.time_predictor.base import InferTimePredictor, ScheduleBatch

    class CalibratedTimePredictor(InferTimePredictor):
        def predict_infer_time(self, batch: ScheduleBatch) -> float:
            return latency.predict_ms(batch.is_prefill(), batch.request_info()) / 1000

        def get_metrics(self) -> dict:
            return latency.get_metrics()

    return CalibratedTimePredictor
