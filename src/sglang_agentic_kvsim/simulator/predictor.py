from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from statistics import fmean, median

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


def _extended_features(
    lengths: Sequence[tuple[int, int]],
) -> tuple[int, int, int, int, int, int, int, int, int]:
    return (
        len(lengths),
        sum(e for e, _ in lengths),
        sum(p for _, p in lengths),
        max(e for e, _ in lengths),
        max(p for _, p in lengths),
        max(e + p for e, p in lengths),
        sum(e * p for e, p in lengths),
        sum(e * e for e, _ in lengths),
        sum(1 for _, p in lengths if p > 0),
    )


def _composition(lengths: Sequence[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    return tuple(sorted((e, p) for e, p in lengths))


def _scale(x: np.ndarray) -> np.ndarray:
    scale = x.std(axis=0)
    scale[scale == 0] = 1
    return scale


def _eval_tree(tree: dict, features: Sequence[float]) -> float:
    node = 0
    feat = tree["f"]
    thresh = tree["t"]
    left = tree["l"]
    right = tree["r"]
    val = tree["v"]
    while left[node] != -1:
        node = left[node] if features[feat[node]] <= thresh[node] else right[node]
    return float(val[node])


def _step_mode(row: dict) -> str:
    count = row.get("prefill_count")
    if count is None:
        count = int(row["forward_mode"] in (1, 3))
    return "extend" if count else "decode"


def _step_rids(row: dict) -> set[str]:
    return {str(r.get("rid")) for r in row.get("request_infos", ()) if r.get("rid") is not None}


def _extract_scheduler_overhead_ms(step_records: Sequence[dict]) -> dict[str, float]:
    gaps: dict[str, list[float]] = {"extend": [], "decode": []}
    for idx in range(1, len(step_records)):
        prev = step_records[idx - 1]
        curr = step_records[idx]
        if "start_timestamp" not in prev or "start_timestamp" not in curr:
            continue
        prev_rids = _step_rids(prev)
        curr_rids = _step_rids(curr)
        if prev_rids and curr_rids and not (prev_rids & curr_rids):
            continue
        if prev.get("collector_mode") == "cuda_event":
            if prev.get("enable_overlap"):
                if idx < 2:
                    continue
                prev2 = step_records[idx - 2]
                if (
                    prev2.get("collector_mode") != "cuda_event"
                    or "start_timestamp" not in prev2
                ):
                    continue
                prev2_rids = _step_rids(prev2)
                if prev2_rids and prev_rids and not (prev2_rids & prev_rids):
                    continue
                if (float(prev["start_timestamp"]) - float(prev2["start_timestamp"])) > 0.5:
                    continue
                wall_ms = (float(curr["start_timestamp"]) - float(prev["start_timestamp"])) * 1000.0
                gpu_ms = float(prev2.get("gpu_forward_ms", float(prev2["iter_latency"]) * 1000.0))
                gap_ms = wall_ms - gpu_ms
                if -5.0 <= gap_ms < 25.0:
                    gaps[_step_mode(prev2)].append(max(0.0, gap_ms))
            else:
                wall_ms = (float(curr["start_timestamp"]) - float(prev["start_timestamp"])) * 1000.0
                gpu_ms = float(prev.get("gpu_forward_ms", float(prev["iter_latency"]) * 1000.0))
                gap_ms = wall_ms - gpu_ms
                if -5.0 <= gap_ms < 25.0:
                    gaps[_step_mode(prev)].append(max(0.0, gap_ms))
            continue
        if "end_timestamp" not in prev:
            continue
        gap_ms = (float(curr["start_timestamp"]) - float(prev["end_timestamp"])) * 1000.0
        if 0.0 <= gap_ms < 25.0:
            gaps[_step_mode(prev)].append(gap_ms)
    return {mode: float(median(vals)) if vals else 0.0 for mode, vals in gaps.items()}


def fit_calibrated_latency_model(
    step_records: list[dict], output_path: Path, *, metadata: dict | None = None
) -> dict:
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.linear_model import Ridge

    overhead_ms = _extract_scheduler_overhead_ms(step_records)
    samples = defaultdict(lambda: defaultdict(list))
    raw_rows: dict[str, list[tuple[Sequence[tuple[int, int]], float]]] = defaultdict(list)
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
        raw_rows[mode].append((lengths, latency_ms))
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
        weights = reg.coef_ / scale
        intercept = float(reg.intercept_)
        payload: dict = {
            "table_ms": {json.dumps(key): latency for key, latency in zip(groups, y, strict=True)},
            "weights": weights.tolist(),
            "intercept": intercept,
            "overhead_ms": overhead_ms.get(mode, 0.0),
        }
        mode_raw = raw_rows[mode]
        if len(mode_raw) >= 20:
            x5 = np.asarray([_features(ls) for ls, _ in mode_raw], dtype=float)
            x9 = np.asarray([_extended_features(ls) for ls, _ in mode_raw], dtype=float)
            y_raw = np.asarray([lat for _, lat in mode_raw], dtype=float)
            residuals = y_raw - (intercept + x5 @ weights)
            gbr = GradientBoostingRegressor(
                n_estimators=50,
                max_depth=4,
                learning_rate=0.08,
                min_samples_leaf=5,
                random_state=42,
            ).fit(x9, residuals)
            payload["residual_init_ms"] = float(gbr.init_.constant_[0][0])
            payload["residual_learning_rate"] = float(gbr.learning_rate)
            payload["residual_trees"] = [
                {
                    "f": est[0].tree_.feature.tolist(),
                    "t": [round(float(v), 4) for v in est[0].tree_.threshold.tolist()],
                    "l": est[0].tree_.children_left.tolist(),
                    "r": est[0].tree_.children_right.tolist(),
                    "v": [round(float(v), 4) for v in est[0].tree_.value.ravel().tolist()],
                }
                for est in gbr.estimators_
            ]
        artifact[mode] = payload
    if metadata is not None:
        artifact["metadata"] = dict(metadata)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(artifact, allow_nan=False), encoding="utf-8")
    return artifact


def check_artifact_compatibility(
    artifact_metadata: dict | None, server_config: dict | object | None
) -> list[str]:
    if not artifact_metadata or server_config is None:
        return []
    cfg = (
        server_config.model_dump()
        if hasattr(server_config, "model_dump")
        else dict(server_config)
        if isinstance(server_config, dict)
        else {}
    )
    warnings: list[str] = []
    art_model = artifact_metadata.get("model_name")
    srv_model = cfg.get("model_path")
    if art_model and srv_model and Path(str(srv_model)).name != str(art_model):
        warnings.append(f"model mismatch: artifact={art_model} vs server={Path(str(srv_model)).name}")
    for key in (
        "attention_backend",
        "disable_decode_cuda_graph",
        "disable_prefill_cuda_graph",
        "page_size",
        "chunked_prefill_size",
    ):
        a_val = artifact_metadata.get(key)
        s_val = cfg.get(key)
        if a_val is not None and s_val is not None and a_val != s_val:
            warnings.append(f"{key} mismatch: artifact={a_val} vs server={s_val}")
    return warnings


def _load_segments(config: PredictorConfig) -> tuple[dict[str, _Segment], dict]:
    if config.kind == PredictorKind.LINEAR:
        return {}, {}
    if not config.artifact_path:
        raise ValueError(f"{config.kind} requires artifact_path")
    data = json.loads(Path(config.artifact_path).read_text(encoding="utf-8"))
    if not data:
        raise ValueError("Empty latency artifact")
    metadata = dict(data.pop("metadata", {})) if isinstance(data.get("metadata"), dict) else {}
    if config.kind == PredictorKind.REPLAY_KNN and not data.keys() & {"extend", "decode"}:
        segments = defaultdict(dict)
        for key, seconds in data.items():
            mode = "extend" if any(e > 1 for e, _ in json.loads(key)) else "decode"
            segments[mode][key] = float(seconds) * 1000
        data = {mode: {"table_ms": table} for mode, table in segments.items()}
    if data.keys() - {"extend", "decode"}:
        raise ValueError("Expected extend or decode latency data")
    return {mode: _Segment(values) for mode, values in data.items()}, metadata


class _Segment:
    def __init__(self, data: dict):
        self.exact = {_composition(json.loads(key)): ms for key, ms in data["table_ms"].items()}
        self.latencies = np.asarray(list(self.exact.values()), dtype=float)
        if not self.exact or not np.all(np.isfinite(self.latencies) & (self.latencies > 0)):
            raise ValueError("Expected a non-empty table of positive finite latencies")
        x = np.asarray([_features(key) for key in self.exact], dtype=float)
        x9 = np.asarray([_extended_features(key) for key in self.exact], dtype=float)
        self.minimum = x.min(axis=0)
        self.maximum = x.max(axis=0)
        self.span = np.maximum(self.maximum - self.minimum, 1.0)
        self.ext_min = x9.min(axis=0)
        self.ext_max = x9.max(axis=0)
        self.weights = np.asarray(data.get("weights"))
        self.intercept = data.get("intercept")
        self.overhead_ms = float(data.get("overhead_ms", 0.0))
        self.residual_init_ms = float(data.get("residual_init_ms", 0.0))
        self.residual_lr = float(data.get("residual_learning_rate", 0.0))
        self.residual_trees: list[dict] = list(data.get("residual_trees", ()))
        self.mean = x[:, :3].mean(axis=0)
        self.scale = _scale(x[:, :3])
        self.points = (x[:, :3] - self.mean) / self.scale
        self.tree = None

    def predict_residual(
        self, lengths: Sequence[tuple[int, int]], features: Sequence[float] | None = None
    ) -> float:
        if not self.residual_trees:
            return 0.0
        ext = np.asarray(_extended_features(lengths), dtype=float)
        clamped = np.clip(ext, self.ext_min, self.ext_max)
        delta = self.residual_init_ms
        lr = self.residual_lr
        for tree in self.residual_trees:
            delta += lr * _eval_tree(tree, clamped)
        if features is not None:
            feat_arr = np.asarray(features, dtype=float)
            excess = np.maximum(0.0, self.minimum - feat_arr) + np.maximum(
                0.0, feat_arr - self.maximum
            )
            dist = float(np.sum(excess / self.span))
            if dist > 0.0:
                delta *= math.exp(-dist)
        return delta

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
        self.segments, self.artifact_metadata = _load_segments(config)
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

    def predict_ms(
        self,
        is_extend: bool,
        lengths: Sequence[tuple[int, int]],
        *,
        include_overhead: bool = True,
    ) -> float:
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
            ms = segment.exact[key] + (segment.overhead_ms if include_overhead else 0.0)
        else:
            outside = bool(np.any(x < segment.minimum) or np.any(x > segment.maximum))
            self.extrapolations += int(outside)
            ms = None
            if cfg.kind == PredictorKind.CALIBRATED_ML and segment.intercept is not None:
                base_ms = float(segment.intercept + segment.weights @ x)
                if not outside or segment.residual_trees:
                    cand = base_ms + segment.predict_residual(lengths, x)
                    ms = cand if cand > 0 else base_ms
            if ms is None or ms <= 0:
                self.knn_fallbacks += 1
                ms = segment.interpolate(x, cfg.knn_k)
            if include_overhead:
                ms += segment.overhead_ms
        if not math.isfinite(ms) or ms <= 0:
            raise ValueError(f"Non-positive or invalid latency for {x}: {ms} ms")
        return ms * cfg.timing_scale


def hisim_predictor_factory(latency: CalibratedBatchLatencyModel):
    from sglang_simulator.time_predictor.base import InferTimePredictor, ScheduleBatch

    class CalibratedTimePredictor(InferTimePredictor):
        def predict_infer_time(self, batch: ScheduleBatch) -> float:
            return latency.predict_ms(batch.is_prefill(), batch.request_info()) / 1000

        def get_metrics(self) -> dict:
            return latency.get_metrics()

    return CalibratedTimePredictor
