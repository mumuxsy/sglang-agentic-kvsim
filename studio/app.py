from __future__ import annotations

import gzip
import hashlib
import json
import struct
from collections import OrderedDict
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import plotly.graph_objects as go

ROOT = Path(__file__).resolve().parent
REPORTS_DIR = (
    ROOT / "reports"
    if (ROOT / "reports").is_dir()
    else ROOT.parent / "reports"
    if (ROOT.parent / "reports").is_dir()
    else ROOT
)
SAMPLE_DIR = (
    ROOT / "data" / "sample"
    if (ROOT / "data" / "sample").is_dir()
    else ROOT.parent / "data" / "sample"
    if (ROOT.parent / "data" / "sample").is_dir()
    else ROOT
)

POLICY_COLORS = {
    "lru": "#0284C7",
    "slru": "#0D9488",
    "tlru": "#D97706",
    "priority": "#7C3AED",
}

MODEL_KV_KIB_PER_TOKEN = {
    "Qwen3-0.6B (FP16/BF16, 112 KiB/tok)": 112.0,
    "Qwen3-1.7B (BF16 GQA, 112 KiB/tok)": 112.0,
    "Qwen3-8B (BF16 GQA, 144 KiB/tok)": 144.0,
    "Qwen3-32B (BF16 GQA, 256 KiB/tok)": 256.0,
    "Qwen3-72B (BF16 GQA, 320 KiB/tok)": 320.0,
}

MATRIX_REPORTS = {
    "weka_eval_matrix (Qwen3-0.6B, 4x5, 20 cells)": "matrix_weka_4x5_report.json",
    "weka_eval_heldout (Qwen3-0.6B, 4x3, zero retrain)": "heldout_weka_4x3_report.json",
    "weka_v3_long_decode (192-tok OOD, 4x3, zero retrain)": "v3_long_decode_4x3_report.json",
    "weka_v3_compaction_branch (20.8% rollback, 4x3, zero retrain)": "v3_compaction_branch_4x3_report.json",
    "Qwen3-1.7B Second Model (weka_eval_matrix, 4x3)": "v3_qwen3_1_7b_matrix_4x3_report.json",
    "Qwen3-1.7B Second Model (weka_eval_heldout, 4x3)": "v3_qwen3_1_7b_4x3_report.json",
    "Default Overlap + CUDA Graph (weka_eval_heldout, 4x3)": "v3_default_overlap_cg_4x3_report.json",
}

SPECIAL_VIEWS = [
    "Cross-Config Robustness (LPM / Priority / page=1)",
    "5-Level Mattson / SHARDS MRC Mechanism Ablation",
]

MODELSCOPE_SPLITS = {
    "Bundled Sample: weka_mini.jsonl.gz (Local)": ("local", "weka_mini.jsonl.gz"),
    "ModelScope Hub: weka_eval_heldout.jsonl.gz (20 sessions, 59 turns)": (
        "ms",
        "splits/weka_eval_heldout.jsonl.gz",
    ),
    "ModelScope Hub: weka_eval_matrix.jsonl.gz (31 sessions, 163 turns)": (
        "ms",
        "splits/weka_eval_matrix.jsonl.gz",
    ),
    "ModelScope Hub: weka_v3_long_decode.jsonl.gz (29 sessions, 94 turns, 192 tok)": (
        "ms",
        "splits/weka_v3_long_decode.jsonl.gz",
    ),
    "ModelScope Hub: weka_v3_compaction_branch.jsonl.gz (15 sessions, 92 turns)": (
        "ms",
        "splits/weka_v3_compaction_branch.jsonl.gz",
    ),
    "ModelScope Hub: weka_calib_train.jsonl.gz (45 sessions, 126 turns)": (
        "ms",
        "splits/weka_calib_train.jsonl.gz",
    ),
}

CUSTOM_CSS = """
.gradio-container {
    max-width: 1380px !important;
    background: #F8FAFC !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}
.kv-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 12px 18px;
    background: #0F172A;
    color: #F8FAFC;
    border-radius: 10px;
    margin-bottom: 10px;
}
.kv-topbar h1 {
    margin: 0;
    font-size: 18px;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: #F8FAFC;
}
.kv-links a {
    color: #7DD3FC;
    text-decoration: none;
    font-size: 13px;
    margin-left: 16px;
    font-weight: 500;
}
.kv-links a:hover {
    text-decoration: underline;
}
.kv-kpi-strip {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
    margin-bottom: 10px;
}
.kv-kpi {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 10px 14px;
}
.kv-kpi-label {
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #64748B;
    font-weight: 600;
}
.kv-kpi-val {
    font-size: 20px;
    font-weight: 700;
    color: #0F172A;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    margin-top: 2px;
}
.kv-kpi-sub {
    font-size: 12px;
    color: #0D9488;
    font-weight: 500;
}
.kv-diag-bar {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 12px 16px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 13px;
    color: #0F172A;
}
.modebar-container {
    opacity: 0.12 !important;
    transition: opacity 0.2s ease;
}
.modebar-container:hover {
    opacity: 1 !important;
}
.js-plotly-plot, .plot-container, .svg-container {
    width: 100% !important;
}
"""


def _load_json(name: str) -> dict[str, Any] | None:
    path = REPORTS_DIR / name
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _base_layout(
    title: str, height: int = 380, margin: dict[str, int] | None = None
) -> dict[str, Any]:
    return {
        "title": {"text": title, "font": {"size": 14, "color": "#0F172A"}},
        "paper_bgcolor": "#FFFFFF",
        "plot_bgcolor": "#F8FAFC",
        "font": {"color": "#1E293B", "size": 12},
        "height": height,
        "margin": margin or {"l": 54, "r": 24, "t": 44, "b": 44},
        "legend": {"orientation": "h", "y": -0.22, "x": 0.0},
    }


def _kpi_html() -> str:
    mat = _load_json("matrix_weka_4x5_report.json")
    held = _load_json("heldout_weka_4x3_report.json")
    ld = _load_json("v3_long_decode_4x3_report.json")
    cb = _load_json("v3_compaction_branch_4x3_report.json")
    q17 = _load_json("v3_qwen3_1_7b_matrix_4x3_report.json")
    cross = _load_json("cross_config_verification.json")
    scale = _load_json("scale_256k_cpu.json")

    mat_mae = f"{mat['matrix']['mae_pp']:.3f} pp" if mat else "N/A"
    mat_max = f"MaxAE {mat['matrix']['max_abs_error_pp']:.3f} pp (20 cells)" if mat else ""

    std_cells = []
    for rep in (mat, held, ld, cb):
        if rep and rep.get("matrix"):
            std_cells.extend(rep["matrix"]["cells"])
    if len(std_cells) >= 56:
        multi_label = "56-Cell Multi-Regime MAE"
        multi_val = f"{sum(c['abs_error_pp'] for c in std_cells) / len(std_cells):.3f} pp"
        multi_sub = "4 disjoint Weka regimes, zero retrain"
    else:
        multi_label = "Held-out 4x3 MAE (Zero Retrain)"
        multi_val = f"{held['matrix']['mae_pp']:.3f} pp" if held else "N/A"
        multi_sub = f"MaxAE {held['matrix']['max_abs_error_pp']:.3f} pp (12 unseen)" if held else ""

    if q17 and cross:
        third_label = "Qwen3-1.7B & Cross-Config"
        third_val = f"{q17['matrix']['mae_pp']:.3f} / {cross['mae_pp']:.3f} pp"
        third_sub = "3x params (12c) & LPM/Prio/page=1 PASS"
    elif cross:
        third_label = "Cross-Config Robustness"
        third_val = f"{cross['mae_pp']:.3f} pp"
        third_sub = f"MaxAE {cross['max_error_pp']:.3f} pp ({cross['num_scenarios']} configs)"
    else:
        third_label = "3x Repeat Determinism"
        third_val = "N/A"
        third_sub = "Repeat stats unavailable"

    if scale and scale.get("runs"):
        top_run = max(scale["runs"], key=lambda r: r["max_total_tokens"])
        scale_val = f"{top_run['max_total_tokens'] // 1024:,}K slots"
        scale_sub = (
            f"CPU {top_run['wall_time_s']:.1f}s | "
            f"{top_run['peak_worker_rss_mib'] / 1024:.2f} GiB RSS | 393 traces"
        )
    else:
        scale_val = "N/A"
        scale_sub = "256K scaling report unavailable"

    return (
        "<div class='kv-kpi-strip'>"
        f"<div class='kv-kpi'><div class='kv-kpi-label'>Primary 4x5 Matrix MAE</div>"
        f"<div class='kv-kpi-val'>{mat_mae}</div><div class='kv-kpi-sub'>{mat_max}</div></div>"
        f"<div class='kv-kpi'><div class='kv-kpi-label'>{multi_label}</div>"
        f"<div class='kv-kpi-val'>{multi_val}</div><div class='kv-kpi-sub'>{multi_sub}</div></div>"
        f"<div class='kv-kpi'><div class='kv-kpi-label'>{third_label}</div>"
        f"<div class='kv-kpi-val'>{third_val}</div><div class='kv-kpi-sub'>{third_sub}</div></div>"
        f"<div class='kv-kpi'><div class='kv-kpi-label'>256K Pure-CPU Scaling</div>"
        f"<div class='kv-kpi-val'>{scale_val}</div><div class='kv-kpi-sub'>{scale_sub}</div></div>"
        "</div>"
    )


def _render_matrix_view(dataset_choice: str):
    if dataset_choice == "Cross-Config Robustness (LPM / Priority / page=1)":
        cross = _load_json("cross_config_verification.json")
        if not cross:
            empty = go.Figure()
            empty.update_layout(**_base_layout("Cross-Config report not yet available"))
            return empty, empty, empty, []
        rows = cross["results"]
        names = [r["name"] for r in rows]
        fig_curve = go.Figure()
        fig_curve.add_trace(
            go.Bar(
                name="Real SGLang Server",
                x=names,
                y=[r["server_hit_rate_pct"] for r in rows],
                marker_color="#0284C7",
            )
        )
        fig_curve.add_trace(
            go.Bar(
                name="Offline Calibrated HiSim",
                x=names,
                y=[r["sim_hit_rate_pct"] for r in rows],
                marker_color="#0D9488",
            )
        )
        fig_curve.update_layout(
            **_base_layout("Cross-Config Hit Rate: Real SGLang Server vs Offline HiSim"),
            barmode="group",
            yaxis_title="Cache Hit Rate (%)",
        )

        fig_err = go.Figure(
            go.Bar(
                x=names,
                y=[r["signed_error_pp"] for r in rows],
                marker_color=["#0D9488" if abs(r["signed_error_pp"]) <= 1.0 else "#D97706" for r in rows],
                text=[f"{r['signed_error_pp']:+.3f} pp" for r in rows],
                textposition="outside",
            )
        )
        fig_err.add_hline(y=0, line_color="#475569", line_width=1)
        fig_err.update_layout(
            **_base_layout(f"Signed Error (MAE {cross['mae_pp']:.3f} pp, MaxAE {cross['max_error_pp']:.3f} pp)"),
            yaxis_title="Signed Error (pp)",
        )

        fig_ab = go.Figure(
            go.Bar(
                x=names,
                y=[r["duration_ratio"] for r in rows],
                marker_color="#6366F1",
                text=[f"{r['duration_ratio']:.3f}x" for r in rows],
                textposition="outside",
            )
        )
        fig_ab.add_hline(y=1.0, line_dash="dash", line_color="#0F172A")
        fig_ab.update_layout(
            **_base_layout("End-to-End Closed-Loop Duration Ratio (Sim / Server)", height=310),
            yaxis_title="Duration Ratio",
        )
        table = [
            [
                r["name"],
                f"sched={r['schedule_policy']}, prio={r['enable_priority_scheduling']}, pg={r['page_size']}, {r['policy']}",
                f"{r['server_hit_rate_pct']:.2f}%",
                f"{r['sim_hit_rate_pct']:.2f}%",
                f"{r['signed_error_pp']:+.3f} pp",
                f"{r['abs_error_pp']:.3f} pp",
                f"{r['duration_ratio']:.4f}x",
                "PASS"
                if r.get("passes_cell_gate", r["abs_error_pp"] <= 5.0 and r.get("server_failed", 0) == 0 and r.get("sim_failed", 0) == 0)
                else "FAIL",
            ]
            for r in rows
        ]
        return fig_curve, fig_err, fig_ab, table

    if dataset_choice == "5-Level Mattson / SHARDS MRC Mechanism Ablation":
        mrc = _load_json("mrc_mechanism_ablation.json")
        if not mrc:
            empty = go.Figure()
            empty.update_layout(**_base_layout("MRC ablation report not available"))
            return empty, empty, empty, []
        splits = mrc["splits"]
        s0 = splits[0]
        levels = [
            ("L1: Exact Mattson MRC", "level1_exact_mattson_arrival"),
            ("L2: SHARDS (R=0.10)", "level2_shards_arrival"),
            ("L3: Oracle-Order Serial", "level3_real_order_serial_lru"),
            ("L4: HiSim Linear", "level4_closed_loop_hisim_linear"),
            ("L5: HiSim Calibrated ML", "level5_closed_loop_hisim_calibrated"),
        ]
        fig_curve = go.Figure()
        for sp in splits:
            fig_curve.add_trace(
                go.Bar(
                    name=sp["split"],
                    x=[lbl for lbl, _ in levels],
                    y=[sp["summary"][key]["mae_pp"] for _, key in levels],
                    text=[f"{sp['summary'][key]['mae_pp']:.2f} pp" for _, key in levels],
                    textposition="outside",
                )
            )
        fig_curve.update_layout(
            **_base_layout("Five-Level Controlled LRU Decomposition (MAE vs Live SGLang)"),
            barmode="group",
            yaxis_title="MAE (pp)",
        )
        caps = [r["max_total_tokens"] // 1024 for r in s0["rows"]]
        fig_heat = go.Figure()
        for label, field, col, dash in [
            ("Live SGLang LRU", "server_lru_pct", "#0F172A", "solid"),
            ("L5: Calibrated HiSim", "level5_hisim_calibrated_pct", "#0D9488", "dash"),
            ("L3: Oracle-Order Serial", "level3_ordered_serial_lru_pct", "#D97706", "dot"),
            ("L1: Exact Mattson MRC", "level1_exact_mattson_arrival_pct", "#94A3B8", "dashdot"),
        ]:
            fig_heat.add_trace(
                go.Scatter(
                    x=caps,
                    y=[r[field] for r in s0["rows"]],
                    mode="lines+markers",
                    name=label,
                    line={"color": col, "width": 2.3, "dash": dash},
                )
            )
        fig_heat.update_layout(
            **_base_layout("LRU Hit Rate Curves on weka_eval_matrix (Live vs MRC vs HiSim)"),
            xaxis_title="KV Capacity (K tokens)",
            yaxis_title="Hit Rate (%)",
        )
        fig_ab = go.Figure(
            go.Bar(
                x=[sp["split"] for sp in splits],
                y=[sp["summary"]["level2_shards_sampling_gap"]["mae_pp"] for sp in splits],
                marker_color="#0284C7",
                text=[
                    f"{sp['summary']['level2_shards_sampling_gap']['mae_pp']:.3f} pp"
                    for sp in splits
                ],
                textposition="outside",
            )
        )
        fig_ab.add_hline(y=1.0, line_dash="dot", line_color="#0D9488", annotation_text="FAST '15 1.0 pp ref")
        fig_ab.update_layout(
            **_base_layout("SHARDS Spatial Sampling Gap vs Exact Mattson MRC (R=0.10)", height=310),
            yaxis_title="Sampling Gap MAE (pp)",
        )
        table = []
        for sp in splits:
            for lbl, key in levels:
                sm = sp["summary"][key]
                table.append(
                    [
                        lbl,
                        sp["split"],
                        "-",
                        "-",
                        "-",
                        f"{sm['mae_pp']:.4f} pp",
                        f"MaxAE {sm['max_ae_pp']:.4f} pp",
                        "PASS" if sm["mae_pp"] <= 2.0 and sm["max_ae_pp"] <= 5.0 else "FAIL",
                    ]
                )
        return fig_curve, fig_heat, fig_ab, table

    fname = MATRIX_REPORTS.get(dataset_choice, "matrix_weka_4x5_report.json")
    report = _load_json(fname)
    if not report:
        empty = go.Figure()
        empty.update_layout(**_base_layout("Report file missing"))
        return empty, empty, empty, []

    cells = report["matrix"]["cells"]
    policies = ["lru", "slru", "tlru", "priority"]
    caps = sorted({c["max_total_tokens"] for c in cells})
    lookup = {(c["policy"], c["max_total_tokens"]): c for c in cells}

    fig_curve = go.Figure()
    for pol in policies:
        color = POLICY_COLORS[pol]
        srv_y = [lookup[(pol, cap)]["server_hit_rate"] * 100.0 for cap in caps]
        sim_y = [lookup[(pol, cap)]["sim_hit_rate"] * 100.0 for cap in caps]
        cap_k = [cap / 1024.0 for cap in caps]
        fig_curve.add_trace(
            go.Scatter(
                x=cap_k,
                y=srv_y,
                mode="lines+markers",
                name=f"{pol.upper()} Server",
                line={"color": color, "width": 2.4},
                marker={"size": 7},
            )
        )
        fig_curve.add_trace(
            go.Scatter(
                x=cap_k,
                y=sim_y,
                mode="lines+markers",
                name=f"{pol.upper()} Sim",
                line={"color": color, "width": 2.0, "dash": "dash"},
                marker={"size": 6, "symbol": "diamond-open"},
            )
        )
    fig_curve.update_layout(
        **_base_layout(
            "Cache Hit Rate vs KV Capacity (Solid = Real SGLang, Dashed = Offline HiSim)",
            height=400,
            margin={"l": 56, "r": 24, "t": 48, "b": 84},
        ),
        xaxis_title="KV Capacity (K tokens)",
        yaxis_title="Token-Weighted Hit Rate (%)",
    )

    z = [[lookup[(pol, cap)]["signed_error_pp"] for cap in caps] for pol in policies]
    text_z = [[f"{val:+.3f}" for val in row] for row in z]
    fig_heat = go.Figure(
        go.Heatmap(
            z=z,
            x=[f"{cap // 1024}K" for cap in caps],
            y=[p.upper() for p in policies],
            colorscale="RdBu",
            zmid=0.0,
            zmin=-2.0,
            zmax=2.0,
            text=text_z,
            texttemplate="%{text} pp",
            colorbar={"title": "pp"},
        )
    )
    fig_heat.update_layout(
        **_base_layout(
            f"Signed Error Heatmap (MAE {report['matrix']['mae_pp']:.3f} pp, "
            f"MaxAE {report['matrix']['max_abs_error_pp']:.3f} pp)"
        ),
        xaxis_title="KV Capacity",
        yaxis_title="Eviction Policy",
    )

    ab_rows = list(report.get("ablations", ()))
    knn = _load_json("matrix_weka_4x5_knn_k5.json") if dataset_choice.startswith("weka_eval_matrix") else None
    if knn and all("knn" not in r["tier"] for r in ab_rows):
        knn_mat = knn["matrix"]
        insert_row = {
            "tier": "3_replay_knn_closed_loop_hisim_k5",
            "mae_pp": round(knn_mat["mae_pp"], 4),
            "max_abs_error_pp": round(knn_mat["max_abs_error_pp"], 4),
            "passes_gate": knn_mat["passes_gate"],
        }
        ab_rows = ab_rows[:2] + [insert_row] + ab_rows[2:]

    def _tier_label(raw: str) -> str:
        if raw.startswith("1_"):
            return "Tier 1: Serial Page-LRU"
        if raw.startswith("2_"):
            return "Tier 2: Uncalibrated Linear HiSim"
        if "knn" in raw:
            return "Tier 3: Replay-kNN HiSim (k=5)"
        return "Tier 4: Calibrated ML HiSim"

    fig_ab = go.Figure()
    if ab_rows:
        fig_ab.add_trace(
            go.Bar(
                name="MAE (pp)",
                x=[_tier_label(r["tier"]) for r in ab_rows],
                y=[r["mae_pp"] for r in ab_rows],
                marker_color=["#E11D48", "#D97706", "#0284C7", "#0D9488"][: len(ab_rows)],
                text=[f"{r['mae_pp']:.3f} pp" for r in ab_rows],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig_ab.add_hline(
            y=1.0,
            line_dash="dot",
            line_color="#0D9488",
            annotation_text="Excellence (1.0 pp)",
            annotation_position="top right",
        )
        fig_ab.add_hline(
            y=2.0,
            line_dash="dash",
            line_color="#E11D48",
            annotation_text="Gate (2.0 pp)",
            annotation_position="top left",
        )
    fig_ab.update_layout(
        **_base_layout("4-Tier Ablation Ladder (Lower MAE Is Better, Log Scale)", height=320),
        yaxis_type="log",
        yaxis_range=[-0.8, 2.0],
        yaxis_title="MAE (pp, log scale)",
    )

    table = [
        [
            c["policy"].upper(),
            f"{c['max_total_tokens']:,}",
            f"{c['server_hit_rate'] * 100:.2f}%",
            f"{c['sim_hit_rate'] * 100:.2f}%",
            f"{c['signed_error_pp']:+.3f} pp",
            f"{c['abs_error_pp']:.3f} pp",
            f"{c['server_repeat_std_pp']:.3f} pp" if c.get("server_repeat_std_pp") is not None else "-",
            "PASS"
            if (
                c["abs_error_pp"] <= 5.0
                and c.get("server_failed", 0) == 0
                and c.get("sim_failed", 0) == 0
                and c.get("server_num_requests", 0) == c.get("sim_num_requests", 0)
                and c.get("server_num_requests", 0) > 0
            )
            else "FAIL",
        ]
        for c in cells
    ]
    return fig_curve, fig_heat, fig_ab, table


def _render_planner(dataset_choice: str, target_hit_pct: float, model_preset: str):
    fname = MATRIX_REPORTS.get(dataset_choice, "matrix_weka_4x5_report.json")
    report = _load_json(fname)
    if not report:
        return "Report unavailable.", go.Figure()

    kib_per_tok = MODEL_KV_KIB_PER_TOKEN[model_preset]
    cells = report["matrix"]["cells"]
    caps = sorted({c["max_total_tokens"] for c in cells})
    by_cap: dict[int, list[dict[str, Any]]] = {cap: [] for cap in caps}
    for c in cells:
        by_cap[c["max_total_tokens"]].append(c)

    target = target_hit_pct / 100.0
    sim_best_points = []
    srv_best_points = []
    sim_rec = None
    srv_rec = None
    for cap in caps:
        best_sim = max(by_cap[cap], key=lambda x: x["sim_hit_rate"])
        best_srv = max(by_cap[cap], key=lambda x: x["server_hit_rate"])
        vram_gib = cap * kib_per_tok / (1024.0 * 1024.0)
        sim_best_points.append((vram_gib, best_sim["sim_hit_rate"] * 100.0, best_sim["policy"], cap))
        srv_best_points.append((vram_gib, best_srv["server_hit_rate"] * 100.0, best_srv["policy"], cap))
        if sim_rec is None and best_sim["sim_hit_rate"] >= target:
            sim_rec = (cap, vram_gib, best_sim["policy"], best_sim["sim_hit_rate"] * 100.0)
        if srv_rec is None and best_srv["server_hit_rate"] >= target:
            srv_rec = (cap, vram_gib, best_srv["policy"], best_srv["server_hit_rate"] * 100.0)

    max_vram = caps[-1] * kib_per_tok / (1024.0 * 1024.0)
    if sim_rec:
        saved_pct = (1.0 - sim_rec[1] / max_vram) * 100.0
        sim_text = (
            f"Simulator Recommendation: {sim_rec[0]:,} tokens ({sim_rec[1]:.2f} GiB KV VRAM) "
            f"using {sim_rec[2].upper()} -> {sim_rec[3]:.2f}% hit rate "
            f"(saves {saved_pct:.1f}% KV VRAM vs max {caps[-1]:,}-token budget)"
        )
    else:
        sim_text = f"Simulator Recommendation: Target {target_hit_pct:.1f}% exceeds max evaluated budget ({caps[-1]:,} tokens)."

    if srv_rec:
        srv_text = (
            f"Real Server Ground Truth: {srv_rec[0]:,} tokens ({srv_rec[1]:.2f} GiB KV VRAM) "
            f"using {srv_rec[2].upper()} -> {srv_rec[3]:.2f}% hit rate"
        )
    else:
        srv_text = f"Real Server Ground Truth: Target {target_hit_pct:.1f}% exceeds max evaluated budget."

    if sim_rec is None and srv_rec is None:
        match_badge = "TARGET EXCEEDS EVALUATED BUDGET"
    elif sim_rec and srv_rec and sim_rec[0] == srv_rec[0]:
        match_badge = "EXACT CAPACITY MATCH"
    else:
        match_badge = "ADJACENT CAPACITY TIER"
    summary_html = (
        f"<div class='kv-diag-bar'>"
        f"<strong>[{match_badge}]</strong> Target >= {target_hit_pct:.1f}% | {model_preset} "
        f"(KV VRAM scaled from Qwen3-0.6B hit-rate curves)<br/>"
        f"{sim_text}<br/>{srv_text}</div>"
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[p[0] for p in srv_best_points],
            y=[p[1] for p in srv_best_points],
            mode="lines+markers+text",
            name="Server Best-Policy Frontier",
            text=[p[2].upper() for p in srv_best_points],
            textposition="top center",
            line={"color": "#0284C7", "width": 2.6},
            marker={"size": 9},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[p[0] for p in sim_best_points],
            y=[p[1] for p in sim_best_points],
            mode="lines+markers+text",
            name="Offline Simulator Frontier",
            text=[p[2].upper() for p in sim_best_points],
            textposition="bottom center",
            line={"color": "#0D9488", "width": 2.4, "dash": "dash"},
            marker={"size": 8, "symbol": "diamond"},
        )
    )
    fig.add_hline(
        y=target_hit_pct,
        line_dash="dot",
        line_color="#D97706",
        annotation_text=f"Target {target_hit_pct:.1f}%",
    )
    all_y = [p[1] for p in srv_best_points] + [p[1] for p in sim_best_points] + [target_hit_pct]
    fig.update_layout(
        **_base_layout(
            "KV VRAM vs Optimal Cache Hit Rate Pareto Frontier",
            height=420,
            margin={"l": 56, "r": 32, "t": 48, "b": 64},
        ),
        xaxis_title=f"KV Cache VRAM ({model_preset.split(' ')[0]}, GiB)",
        yaxis_title="Best-Policy Hit Rate (%)",
        yaxis_range=[max(0.0, min(all_y) - 6.0), min(100.0, max(all_y) + 8.0)],
    )
    return summary_html, fig


def _divergence_cells(dataset_choice: str) -> list[str]:
    fname = MATRIX_REPORTS.get(dataset_choice, "matrix_weka_4x5_report.json")
    report = _load_json(fname)
    if not report:
        return []
    return list(report.get("divergences", {}).keys())


def _render_divergence(dataset_choice: str, cell_key: str):
    fname = MATRIX_REPORTS.get(dataset_choice, "matrix_weka_4x5_report.json")
    report = _load_json(fname)
    if not report or cell_key not in report.get("divergences", {}):
        empty = go.Figure()
        empty.update_layout(**_base_layout("Select a valid calibration cell"))
        return "<div class='kv-diag-bar'>No divergence record found.</div>", empty

    div = report["divergences"][cell_key]
    first = div.get("first_divergence")
    dreq = div.get("request_level_abs_diff_pp")
    cgap = div.get("cancellation_gap_pp")
    dreq_line = (
        f"<br/><strong>Request-Level D_req:</strong> {dreq:.4f} pp | "
        f"<strong>Cancellation Gap:</strong> {cgap:.4f} pp | "
        f"<strong>Divergent Turns:</strong> {div.get('divergent_turn_count')}/{div.get('total_matched_turns')}"
        if dreq is not None and cgap is not None
        else ""
    )
    if first:
        header = (
            f"<div class='kv-diag-bar'>"
            f"<strong>Cell:</strong> {cell_key} | "
            f"<strong>Completion Order Flipped:</strong> {div.get('completion_order_flipped')} | "
            f"<strong>Active Req Delta:</strong> {div.get('active_requests_delta')}"
            f"{dreq_line}<br/>"
            f"<strong>First Divergence Turn:</strong> {first['turn_id']}<br/>"
            f"Server Cached: {first['server_cached_tokens']:,} tok | "
            f"Sim Cached: {first['sim_cached_tokens']:,} tok | "
            f"Delta: {first['delta_tokens']:+,} tok<br/>"
            f"Admit State -> evictable={first.get('evictable_size')}, "
            f"protected={first.get('protected_size')}, "
            f"free={first.get('free_tokens')}, "
            f"evicted_before_admit={first.get('evicted_tokens_before_admit')}"
            f"</div>"
        )
    else:
        header = (
            f"<div class='kv-diag-bar'><strong>Cell:</strong> {cell_key} | "
            f"EXACT TURN-BY-TURN MATCH (Zero Divergence){dreq_line}</div>"
        )

    top = div.get("top_errors", [])[:10]
    fig = go.Figure()
    max_abs = 1024
    if top:
        labels = [t["turn_id"][-34:] for t in reversed(top)]
        deltas = [t["delta_tokens"] for t in reversed(top)]
        max_abs = max((abs(d) for d in deltas), default=1024)
        fig.add_trace(
            go.Bar(
                y=labels,
                x=deltas,
                orientation="h",
                marker_color=["#0D9488" if d >= 0 else "#E11D48" for d in deltas],
                text=[f"{d:+,} tok" for d in deltas],
                textposition="outside",
                cliponaxis=False,
            )
        )
        fig.add_vline(x=0, line_color="#475569", line_width=1)
    fig.update_layout(
        **_base_layout(
            f"Top-10 Per-Turn Cached Token Deltas (Sim - Server) for {cell_key}",
            height=440,
            margin={"l": 240, "r": 64, "t": 48, "b": 48},
        ),
        xaxis_title="Cached Token Delta (Sim - Server)",
        xaxis_range=[-max_abs * 1.32, max_abs * 1.32],
    )
    return header, fig


MAX_TRACE_BYTES = 32 * 1024 * 1024


def _load_trace_payload(path: Path) -> dict[str, Any]:
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as stream:
            raw_bytes = stream.read(MAX_TRACE_BYTES + 1)
    else:
        with path.open("rb") as stream:
            raw_bytes = stream.read(MAX_TRACE_BYTES + 1)
    if len(raw_bytes) > MAX_TRACE_BYTES:
        raise ValueError(f"Trace exceeds {MAX_TRACE_BYTES // (1024 * 1024)} MiB decompressed limit")
    raw = raw_bytes.decode("utf-8")
    name_lower = path.name.lower()
    is_jsonl = name_lower.endswith((".jsonl", ".jsonl.gz"))
    if not is_jsonl:
        data = json.loads(raw)
        if not isinstance(data, dict) or not isinstance(data.get("sessions"), list):
            raise ValueError("JSON trace must contain a top-level 'sessions' list")
        payload = {"metadata": data.get("metadata") or {}, "sessions": data["sessions"]}
    else:
        sessions = []
        meta: dict[str, Any] = {}
        for line in raw.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if "metadata" in row and "turns" not in row:
                meta = row["metadata"]
            elif row.get("record_type") == "session":
                sessions.append(row["session"])
            elif "turns" in row:
                sessions.append(row)
        payload = {"metadata": meta, "sessions": sessions}
    if not payload["sessions"]:
        raise ValueError("Trace contains zero sessions")
    return payload


def _run_serial_page_lru(payload: dict[str, Any], capacity: int, page_size: int) -> dict[str, Any]:
    meta = payload.get("metadata", {})
    block_size = int(meta.get("block_size", 64) or 64)
    hash_scope = str(meta.get("hash_id_scope", meta.get("hash_scope", "local")))
    sessions = sorted(
        payload.get("sessions", []),
        key=lambda s: float(s.get("arrival_time_s", 0.0) or 0.0),
    )
    main_turns = 0
    sub_turns = 0
    non_mono = 0
    adj_pairs = 0
    prompt_lens: list[int] = []
    max_pages = max(1, capacity // page_size)
    cache: OrderedDict[bytes, None] = OrderedDict()
    total_prompt = 0
    total_cached = 0
    turn_hit_rates: list[float] = []
    pages_per_block = max(1, block_size // page_size)

    for sess in sessions:
        role = sess.get("role", "main")
        scope_prefix = (
            ""
            if hash_scope == "global"
            else f"{sess.get('trace_id') or sess.get('session_id', '')}:"
        )
        prev_seq: list[Any] | None = None
        for t in sess.get("turns", []):
            if role == "subagent":
                sub_turns += 1
            else:
                main_turns += 1
            in_toks = t.get("input_token_ids")
            out_toks = t.get("recorded_output_token_ids")
            hashes = list(t.get("hash_ids") or [])
            plen = len(in_toks) if in_toks is not None else int(t.get("input_len") or 0)
            olen = len(out_toks) if out_toks is not None else int(t.get("output_len") or 0)
            prompt_lens.append(plen)
            cur_seq: list[Any] = list(in_toks) if in_toks is not None else hashes
            if prev_seq is not None and cur_seq:
                adj_pairs += 1
                lcp = 0
                for a, b in zip(prev_seq, cur_seq):
                    if a == b:
                        lcp += 1
                    else:
                        break
                if lcp < len(prev_seq):
                    non_mono += 1
            prev_seq = cur_seq

            prefix = hashlib.sha256()
            cached = 0
            turn_id = str(t.get("turn_id", ""))
            if in_toks is not None:
                tokens = list(in_toks) + (
                    list(out_toks)
                    if out_toks is not None
                    else [31000 + (i % 1000) for i in range(olen)]
                )
                for end in range(page_size, len(tokens) + 1, page_size):
                    prefix.update(struct.pack(f"<{page_size}I", *tokens[end - page_size : end]))
                    key = prefix.digest()
                    if key in cache:
                        if end <= plen and end == cached + page_size:
                            cached = end
                        cache.move_to_end(key)
                    else:
                        cache[key] = None
                        if len(cache) > max_pages:
                            cache.popitem(last=False)
            else:
                total_pages = (plen + olen) // page_size
                prompt_pages = plen // page_size
                for p in range(total_pages):
                    if p < prompt_pages:
                        blk_idx = p // pages_per_block
                        sub_idx = p % pages_per_block
                        if blk_idx < len(hashes):
                            page_sig = f"B:{scope_prefix}{hashes[blk_idx]}:{sub_idx}"
                        else:
                            page_sig = f"T:{turn_id}:{p}"
                    else:
                        page_sig = f"O:{turn_id}:{p}"
                    prefix.update(page_sig.encode("utf-8"))
                    key = prefix.digest()
                    if key in cache:
                        if p < prompt_pages and p * page_size == cached:
                            cached += page_size
                        cache.move_to_end(key)
                    else:
                        cache[key] = None
                        if len(cache) > max_pages:
                            cache.popitem(last=False)

            total_prompt += plen
            total_cached += cached
            turn_hit_rates.append(cached / max(plen, 1) * 100.0)

    return {
        "num_sessions": len(sessions),
        "num_turns": len(prompt_lens),
        "main_turns": main_turns,
        "subagent_turns": sub_turns,
        "subagent_ratio_pct": sub_turns / max(len(prompt_lens), 1) * 100.0,
        "non_monotonic_pct": non_mono / max(adj_pairs, 1) * 100.0,
        "total_prompt_tokens": total_prompt,
        "max_prompt_tokens": max(prompt_lens) if prompt_lens else 0,
        "median_prompt_tokens": int(np.median(prompt_lens)) if prompt_lens else 0,
        "serial_lru_hit_rate_pct": total_cached / max(total_prompt, 1) * 100.0,
        "prompt_lens": prompt_lens,
        "turn_hit_rates": turn_hit_rates,
    }


def _analyze_trace(split_choice: str, uploaded_file: str | None, capacity: int, page_size: int):
    try:
        if uploaded_file:
            trace_path = Path(uploaded_file)
            source_label = f"Uploaded: {trace_path.name}"
        else:
            mode, rel = MODELSCOPE_SPLITS[split_choice]
            if mode == "local":
                trace_path = SAMPLE_DIR / rel
                source_label = f"Local Sample: {rel}"
            else:
                from modelscope.hub.file_download import dataset_file_download

                trace_path = Path(
                    dataset_file_download(
                        dataset_id="mumu0718/sglang-agentic-kvsim-traces",
                        file_path=rel,
                    )
                )
                source_label = f"ms://mumu0718/sglang-agentic-kvsim-traces/{rel}"

        payload = _load_trace_payload(trace_path)
        res = _run_serial_page_lru(payload, int(capacity), int(page_size))
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        empty = go.Figure()
        empty.update_layout(**_base_layout("Trace analysis failed"))
        return f"<div class='kv-diag-bar'>Error: {exc}</div>", empty, empty

    summary = (
        f"<div class='kv-diag-bar'>"
        f"<strong>Source:</strong> {source_label}<br/>"
        f"Sessions: {res['num_sessions']} | Turns: {res['num_turns']} "
        f"(Main {res['main_turns']}, Subagent {res['subagent_turns']} = {res['subagent_ratio_pct']:.1f}%) | "
        f"Non-Monotonic Adjacent Turns: {res['non_monotonic_pct']:.1f}%<br/>"
        f"Prompt Tokens: total={res['total_prompt_tokens']:,}, median={res['median_prompt_tokens']:,}, "
        f"max={res['max_prompt_tokens']:,} | "
        f"<strong>Serial Page-LRU Baseline (cap={int(capacity):,}, page={int(page_size)}): "
        f"{res['serial_lru_hit_rate_pct']:.2f}%</strong> "
        f"(ignores concurrent active pinning & chunked-prefill interleaving; use CLI `kvsim simulate` for closed-loop HiSim)"
        f"</div>"
    )

    fig_hist = go.Figure(
        go.Histogram(x=res["prompt_lens"], nbinsx=24, marker_color="#0284C7")
    )
    fig_hist.update_layout(
        **_base_layout("Prompt Length Distribution (Tokens)", height=340),
        xaxis_title="Prompt Length (tokens)",
        yaxis_title="Turn Count",
    )

    fig_traj = go.Figure(
        go.Scatter(
            x=list(range(1, len(res["turn_hit_rates"]) + 1)),
            y=res["turn_hit_rates"],
            mode="lines+markers",
            line={"color": "#0D9488", "width": 1.8},
            marker={"size": 4},
        )
    )
    fig_traj.update_layout(
        **_base_layout("Per-Turn Cache Hit Rate Trajectory (Serial Page-LRU)", height=340),
        xaxis_title="Turn Arrival Order",
        yaxis_title="Turn Hit Rate (%)",
    )
    return summary, fig_hist, fig_traj


def build_demo() -> gr.Blocks:
    matrix_choices = list(MATRIX_REPORTS.keys())
    default_choice = matrix_choices[0]
    init_curve, init_heat, init_ab, init_table = _render_matrix_view(default_choice)
    init_plan_html, init_plan_fig = _render_planner(
        default_choice,
        50.0,
        "Qwen3-32B (BF16 GQA, 256 KiB/tok)",
    )
    init_cells = _divergence_cells(default_choice)
    init_cell = init_cells[0] if init_cells else ""
    init_div_html, init_div_fig = _render_divergence(default_choice, init_cell)
    init_trace_html, init_hist, init_traj = _analyze_trace(
        "Bundled Sample: weka_mini.jsonl.gz (Local)", None, 32768, 16
    )

    major = int(gr.__version__.split(".", maxsplit=1)[0])
    blocks_kwargs: dict[str, Any] = {"title": "SGLang Agentic KV Cache Simulator"}
    if major < 6:
        blocks_kwargs["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as demo:
        gr.HTML(
            "<div class='kv-topbar'>"
            "<h1>SGLang Agentic KV Cache Offline Simulator (AIHT2027 Topic 3.2)</h1>"
            "<div class='kv-links'>"
            "<a href='https://github.com/mumuxsy/sglang-agentic-kvsim' target='_blank'>GitHub Source</a>"
            "<a href='https://modelscope.cn/datasets/mumu0718/sglang-agentic-kvsim-traces' target='_blank'>ModelScope Dataset</a>"
            "</div></div>" + _kpi_html()
        )

        with gr.Tabs():
            with gr.Tab("Calibration Matrix & Ablations"):
                ds_selector = gr.Dropdown(
                    choices=matrix_choices + SPECIAL_VIEWS,
                    value=default_choice,
                    label="Verified RTX 4090 Ground Truth Suite (97 Policy/Config Cells + MRC)",
                )
                with gr.Row():
                    curve_plot = gr.Plot(value=init_curve, show_label=False)
                    heat_plot = gr.Plot(value=init_heat, show_label=False)
                ablation_plot = gr.Plot(value=init_ab, show_label=False)
                cell_table = gr.Dataframe(
                    headers=[
                        "Policy / Scenario",
                        "Capacity / Config",
                        "Server Hit %",
                        "Sim Hit %",
                        "Signed Error",
                        "Abs Error",
                        "Repeat Std / Dur Ratio",
                        "Gate",
                    ],
                    value=init_table,
                    interactive=False,
                )
                ds_selector.change(
                    _render_matrix_view,
                    inputs=[ds_selector],
                    outputs=[curve_plot, heat_plot, ablation_plot, cell_table],
                )

            with gr.Tab("KV Capacity & Policy Planner"):
                with gr.Row():
                    plan_ds = gr.Dropdown(
                        choices=matrix_choices,
                        value=default_choice,
                        label="Workload Suite",
                    )
                    target_slider = gr.Slider(
                        minimum=25.0,
                        maximum=70.0,
                        value=50.0,
                        step=1.0,
                        label="Target Cache Hit Rate (%)",
                    )
                    model_dd = gr.Dropdown(
                        choices=list(MODEL_KV_KIB_PER_TOKEN.keys()),
                        value="Qwen3-32B (BF16 GQA, 256 KiB/tok)",
                        label="Target Deployment Model (KV Footprint)",
                    )
                plan_html = gr.HTML(value=init_plan_html)
                plan_plot = gr.Plot(value=init_plan_fig, show_label=False)
                for ctrl in (plan_ds, target_slider, model_dd):
                    ctrl.change(
                        _render_planner,
                        inputs=[plan_ds, target_slider, model_dd],
                        outputs=[plan_html, plan_plot],
                    )

            with gr.Tab("First-Divergence Diagnostics"):
                with gr.Row():
                    div_ds = gr.Dropdown(
                        choices=matrix_choices,
                        value=default_choice,
                        label="Suite",
                    )
                    div_cell = gr.Dropdown(
                        choices=init_cells,
                        value=init_cell,
                        label="Policy @ Capacity Cell",
                    )
                div_html = gr.HTML(value=init_div_html)
                div_plot = gr.Plot(value=init_div_fig, show_label=False)

                def _update_div_split(choice: str):
                    cells = _divergence_cells(choice)
                    first = cells[0] if cells else ""
                    html, fig = _render_divergence(choice, first)
                    return gr.update(choices=cells, value=first), html, fig

                div_ds.change(
                    _update_div_split,
                    inputs=[div_ds],
                    outputs=[div_cell, div_html, div_plot],
                )
                div_cell.change(
                    _render_divergence,
                    inputs=[div_ds, div_cell],
                    outputs=[div_html, div_plot],
                )

            with gr.Tab("Live Agentic Trace Lab"):
                with gr.Row():
                    trace_dd = gr.Dropdown(
                        choices=list(MODELSCOPE_SPLITS.keys()),
                        value="Bundled Sample: weka_mini.jsonl.gz (Local)",
                        label="Select ModelScope or Bundled Weka Trace",
                    )
                    upload_box = gr.File(
                        label="Or Upload Custom Trace (.json / .jsonl.gz)",
                        type="filepath",
                        height=88,
                    )
                with gr.Row():
                    cap_slider = gr.Slider(
                        minimum=16384,
                        maximum=262144,
                        value=32768,
                        step=4096,
                        label="KV Capacity (tokens)",
                    )
                    page_radio = gr.Radio(
                        choices=[1, 16, 64],
                        value=16,
                        label="RadixCache Page Size",
                    )
                    run_btn = gr.Button("Analyze Trace & Run Baseline", variant="primary")
                trace_html = gr.HTML(value=init_trace_html)
                with gr.Row():
                    hist_plot = gr.Plot(value=init_hist, show_label=False)
                    traj_plot = gr.Plot(value=init_traj, show_label=False)
                run_btn.click(
                    _analyze_trace,
                    inputs=[trace_dd, upload_box, cap_slider, page_radio],
                    outputs=[trace_html, hist_plot, traj_plot],
                )

    return demo


if __name__ == "__main__":
    major = int(gr.__version__.split(".", maxsplit=1)[0])
    demo = build_demo()
    if major >= 6:
        demo.launch(css=CUSTOM_CSS)
    else:
        demo.launch()
