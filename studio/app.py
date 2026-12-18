from __future__ import annotations

import gzip
import hashlib
import json
import math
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
    "Qwen3.5-4B (Hybrid GDN+Full, 32 KiB/tok full)": 32.0,
    "Qwen3-8B (BF16 GQA, 144 KiB/tok)": 144.0,
    "Qwen3-32B (BF16 GQA, 256 KiB/tok)": 256.0,
    "Qwen3-72B (BF16 GQA, 320 KiB/tok)": 320.0,
}

MATRIX_REPORTS = {
    "Primary Weka 4x5 (Qwen3-0.6B, sync preset, 20 cells, MAE 0.273 pp)": "matrix_weka_4x5_report.json",
    "Qwen3.5-4B Hybrid GDN+Full (Weka 4x3, 12 cells, MAE 0.296 pp)": "qwen3_5_4b_matrix_4x3_report.json",
    "Qwen3.5-4B Hybrid x Live DeepSeek-Flash (4x2, 8 cells, MAE 0.124 pp)": "qwen3_5_4b_deepseek_flash_4x2_report.json",
    "Real Text SWE-bench OpenHands (Zero-Shot, 12 cells, MAE 0.351 pp)": "swebench_text_4x3_report.json",
    "Frozen Blind Weka (Zero Retrain, 12 cells, MAE 0.638 pp)": "blind_weka_4x3_report.json",
    "Held-out Weka (Qwen3-0.6B, sync preset, 12 cells, MAE 0.320 pp)": "heldout_weka_4x3_report.json",
    "Long-Decode 192-tok OOD (sync preset, 12 cells, MAE 0.431 pp)": "long_decode_4x3_report.json",
    "Compaction & Branching (12 cells, 20.8% rollback)": "compaction_branch_4x3_report.json",
    "Qwen3-1.7B Second Model Matrix (12 cells)": "qwen3_1_7b_matrix_4x3_report.json",
    "Qwen3-1.7B Held-out (12 cells, fails gate)": "qwen3_1_7b_heldout_4x3_report.json",
    "Default Overlap + CUDA Graph (12 cells, fails gate)": "default_overlap_cg_4x3_report.json",
}

SPECIAL_VIEWS = [
    "Qwen3.5-4B Hybrid Checkpoint & Mamba Isolation (Live RTX 4090)",
    "Multi-Page (1/16/64) & Multi-Chunk (1K-4K) Generalization",
    "Plug-in Custom Eviction Policies (Live RTX 4090)",
    "Cross-Config Robustness (LPM / Priority / page=1)",
    "5-Level Mattson / SHARDS MRC Mechanism Ablation",
]

MODELSCOPE_SPLITS = {
    "Bundled Sample: weka_mini.jsonl.gz (Local)": ("local", "weka_mini.jsonl.gz"),
    "Bundled Sample: deepseek_flash_mini.jsonl.gz (Local, Dec-2026)": (
        "local",
        "deepseek_flash_mini.jsonl.gz",
    ),
    "ModelScope Hub: live_deepseek_flash_eval.jsonl.gz (Live Dec-2026 API, 156 turns, Apache-2.0)": (
        "ms",
        "splits/live_deepseek_flash_eval.jsonl.gz",
    ),
    "ModelScope Hub: swebench_openhands_eval.jsonl.gz (Real Text, 78 turns, CC-BY-4.0)": (
        "ms",
        "splits/swebench_openhands_eval.jsonl.gz",
    ),
    "ModelScope Hub: weka_v4_blind_eval.jsonl.gz (Disjoint Blind, 95 turns)": (
        "ms",
        "splits/weka_v4_blind_eval.jsonl.gz",
    ),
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
    max-width: 1400px !important;
    background: #FFFFFF !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}
.kv-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 12px 20px;
    background: #0F172A;
    color: #F8FAFC;
    border-radius: 8px 8px 0 0;
}
.kv-topbar h1 {
    margin: 0;
    font-size: 17px;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: #F8FAFC;
}
.kv-links a {
    color: #7DD3FC;
    text-decoration: none;
    font-size: 13px;
    margin-left: 18px;
    font-weight: 500;
}
.kv-links a:hover {
    text-decoration: underline;
}
.kv-ribbon {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0;
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    border-top: none;
    border-radius: 0 0 8px 8px;
    margin-bottom: 12px;
}
.kv-metric {
    flex: 1 1 180px;
    padding: 8px 16px;
    border-right: 1px solid #E2E8F0;
}
.kv-metric:last-child {
    border-right: none;
}
.kv-metric-k {
    font-size: 11px;
    color: #64748B;
    font-weight: 600;
    letter-spacing: 0.02em;
}
.kv-metric-v {
    font-size: 16px;
    font-weight: 700;
    color: #0F172A;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}
.kv-metric-s {
    font-size: 11px;
    color: #0D9488;
    font-weight: 500;
}
.kv-diag-bar {
    background: #F8FAFC;
    border-left: 3px solid #0284C7;
    padding: 10px 14px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 12.5px;
    color: #0F172A;
}
.modebar-container {
    display: none !important;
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
    audit = _load_json("fixed_preset_audit.json")
    q35 = _load_json("qwen3_5_4b_matrix_4x3_report.json")
    q35_dsf = _load_json("qwen3_5_4b_deepseek_flash_4x2_report.json")
    hc = _load_json("hicache_l1_l2_report.json")
    reg = _load_json("policy_regret_and_sensitivity.json")
    ab = _load_json("live_ab_ttft.json")

    if audit:
        default, sync = "qwen3-0.6b-rtx4090", "qwen3-0.6b-rtx4090-sync"
        overall = audit["overall_by_eager_preset"]
        gates = [s["passes_gate"] for s in audit["suites"] if s["preset"] != default]
        m1_v = f"{overall[sync]['mae_pp']:.3f} pp"
        m1_s = (
            f"{overall[sync]['num_cells']} cells, {sum(gates)}/{len(gates)} suites pass "
            f"(0.6B sync; default {overall[default]['mae_pp']:.3f} pp)"
        )
    else:
        m1_v, m1_s = "N/A", ""

    m2_v = f"{q35['matrix']['mae_pp']:.3f} pp" if q35 else "N/A"
    dsf_s = f"; {q35_dsf['matrix']['mae_pp']:.3f} pp Live API" if q35_dsf else ""
    m2_s = f"7/12 exact (24 GDN+8 Full{dsf_s})" if q35 else ""

    m3_v = f"{hc['weka_matrix']['total_mae_pp']:.3f} pp" if hc else "N/A"
    m3_s = "L1+L2 HiCache (Spearman 1.00)" if hc else ""

    if reg:
        ra = reg["regret_audit"]
        red = (1.0 - ra["risk_adjusted_mean_regret_pp"] / ra["mean_always_lru_regret_pp"]) * 100.0
        m4_v = f"{ra['mean_sim_regret_pp']:.3f} / {ra['risk_adjusted_mean_regret_pp']:.3f} pp"
        m4_s = f"CPU (-64%, 25.8x) / Hybrid 41c (-{red:.0f}%)"
    else:
        m4_v, m4_s = "N/A", ""

    if ab:
        d = ab["live_ab_summary"]["delta_recommended_vs_lru"]
        m5_v = f"{d['ttft_mean_change_pct']:.2f}% TTFT"
        ws_ab = _load_json("live_ab_ws_srpt_ttft.json")
        if ws_ab:
            wd = ws_ab["live_ab_summary"]["delta_recommended_vs_lru"]
            ws_gain_str = f"; WS-SRPT +{wd['hit_rate_gain_pp']:.2f} pp / {wd['ttft_p50_change_pct']:.1f}% P50"
        else:
            ws_gain_str = ""
        m5_s = f"SLRU +{d['hit_rate_gain_pp']:.2f} pp{ws_gain_str}"
    else:
        m5_v, m5_s = "N/A", ""

    items = [
        ("Fixed-Preset MAE", m1_v, m1_s),
        ("Qwen3.5-4B Hybrid MAE", m2_v, m2_s),
        ("L1+L2 HiCache MAE", m3_v, m3_s),
        ("Policy Regret (±5%)", m4_v, m4_s),
        ("Live RTX 4090 Gains", m5_v, m5_s),
    ]
    cells = "".join(
        f"<div class='kv-metric'><div class='kv-metric-k'>{k}</div>"
        f"<div class='kv-metric-v'>{v}</div><div class='kv-metric-s'>{s}</div></div>"
        for k, v, s in items
    )
    return f"<div class='kv-ribbon'>{cells}</div>"


def _render_hicache_view():
    hc = _load_json("hicache_l1_l2_report.json")
    if not hc:
        empty = go.Figure()
        empty.update_layout(**_base_layout("HiCache L1+L2 report not available"))
        return "<div class='kv-diag-bar'>HiCache report not available.</div>", empty, empty, []

    wm = hc["weka_matrix"]
    pcie = hc["pcie_bandwidth"]
    cells = wm["cells"]
    banner = (
        f"<div class='kv-diag-bar'>"
        f"<strong>L1 GPU + L2 Host DRAM HiCache (hicache_ratio=2.0, write_through):</strong> "
        f"Total MAE = <strong>{wm['total_mae_pp']:.4f} pp</strong> (MaxAE {wm['total_max_ae_pp']:.4f} pp) | "
        f"L1 Device MAE = {wm['device_mae_pp']:.4f} pp | L2 Host MAE = {wm['host_mae_pp']:.4f} pp | "
        f"Measured PCIe BW: H2D {pcie['measured_h2d_effective_gb_s']:.2f} GB/s, D2H {pcie['measured_d2h_effective_gb_s']:.2f} GB/s"
        f"</div>"
    )

    def _cap_fig(cap: int, title: str) -> go.Figure:
        sub = {c["policy"]: c for c in cells if int(c["max_total_tokens"]) == cap}
        pols = ["lru", "slru", "tlru", "priority"]
        labels = [p.upper() for p in pols]
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                name="Server L1 Device",
                x=labels,
                y=[sub[p]["server_device_hit_pct"] for p in pols],
                offsetgroup="srv",
                marker_color="#0284C7",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Server L2 Host",
                x=labels,
                y=[sub[p]["server_host_hit_pct"] for p in pols],
                base=[sub[p]["server_device_hit_pct"] for p in pols],
                offsetgroup="srv",
                marker_color="#0D9488",
            )
        )
        fig.add_trace(
            go.Bar(
                name="HiSim L1 Device",
                x=labels,
                y=[sub[p]["sim_device_hit_pct"] for p in pols],
                offsetgroup="sim",
                marker_color="#38BDF8",
            )
        )
        fig.add_trace(
            go.Bar(
                name="HiSim L2 Host",
                x=labels,
                y=[sub[p]["sim_host_hit_pct"] for p in pols],
                base=[sub[p]["sim_device_hit_pct"] for p in pols],
                offsetgroup="sim",
                marker_color="#5EEAD4",
            )
        )
        fig.update_layout(
            **_base_layout(title, height=350),
            barmode="group",
            yaxis_title="Cache Hit Rate (%)",
            yaxis_range=[0, 82],
        )
        return fig

    fig_28 = _cap_fig(28672, "28K L1 + 57K L2 (slru wins +5.22 pp over lru)")
    fig_45 = _cap_fig(45056, "45K L1 + 90K L2 (winner flips to lru at 71.21%)")
    rows = [
        [
            c["policy"].upper(),
            f"{int(c['max_total_tokens']):,}",
            f"{c['server_device_hit_pct']:.2f}% / {c['sim_device_hit_pct']:.2f}%",
            f"{c['server_host_hit_pct']:.2f}% / {c['sim_host_hit_pct']:.2f}%",
            f"{c['server_total_hit_pct']:.2f}% / {c['sim_total_hit_pct']:.2f}%",
            f"{c['total_abs_err_pp']:.4f} pp",
            f"{c['server_host_tokens']:,} / {c['sim_host_tokens']:,}",
        ]
        for c in cells
    ]
    return banner, fig_28, fig_45, rows


def _render_systems_impact_view():
    reg = _load_json("policy_regret_and_sensitivity.json")
    ab = _load_json("live_ab_ttft.json")
    col = _load_json("cuda_event_collector_ab.json")

    fig_reg = go.Figure()
    if reg:
        ra = reg["regret_audit"]
        fig_reg.add_trace(
            go.Bar(
                x=["Always-LRU", "Nominal HiSim", "Risk-Flagged (±5%)"],
                y=[
                    ra["mean_always_lru_regret_pp"],
                    ra["mean_sim_regret_pp"],
                    ra["risk_adjusted_mean_regret_pp"],
                ],
                marker_color=["#94A3B8", "#0284C7", "#0D9488"],
                text=[
                    f"{ra['mean_always_lru_regret_pp']:.3f} pp",
                    f"{ra['mean_sim_regret_pp']:.3f} pp",
                    f"{ra['risk_adjusted_mean_regret_pp']:.3f} pp",
                ],
                textposition="outside",
            )
        )
    fig_reg.update_layout(
        **_base_layout("Policy Regret Across 23 Groups (92 RTX 4090 Runs)", height=330),
        yaxis_title="Mean Regret vs Oracle (pp)",
        yaxis_range=[0, 1.4],
    )

    fig_col = go.Figure()
    if col:
        arms = col["summary_by_arm"]
        fig_col.add_trace(
            go.Bar(
                x=["Sync (Eager)", "CUDA-Event (Eager)", "CUDA-Event (Overlap+CG)"],
                y=[
                    arms["sync_collector_eager"]["duration_overhead_pct"],
                    arms["cuda_event_eager"]["duration_overhead_pct"],
                    arms["cuda_event_overlap_cg"]["duration_overhead_pct"],
                ],
                marker_color=["#DC2626", "#D97706", "#0D9488"],
                text=[
                    f"{arms['sync_collector_eager']['duration_overhead_pct']:+.2f}%",
                    f"{arms['cuda_event_eager']['duration_overhead_pct']:+.2f}%",
                    f"{arms['cuda_event_overlap_cg']['duration_overhead_pct']:+.2f}%",
                ],
                textposition="outside",
            )
        )
    fig_col.update_layout(
        **_base_layout("Collector Runtime Overhead (18 Interleaved Runs)", height=330),
        yaxis_title="End-to-End Overhead (%)",
        yaxis_range=[-0.3, 2.5],
    )

    ab_banner = ""
    parts: list[str] = []
    if ab:
        s = ab["live_ab_summary"]
        d = s["delta_recommended_vs_lru"]
        parts.append(
            f"<div class='kv-diag-bar'>"
            f"<strong>Live RTX 4090 Streaming A/B #1 (SLRU vs LRU @ 61,440):</strong> "
            f"<code>kvsim recommend</code> selected <strong>SLRU</strong> in 37.1s on CPU "
            f"(~{s['decision_speedup_vs_gpu_sweep']:.1f}x est. vs 4-policy GPU sweep) -> "
            f"Hit Rate <strong>+{d['hit_rate_gain_pp']:.2f} pp</strong> ({s['baseline_lru']['hit_rate_pct']:.2f}% -> {s['recommended']['hit_rate_pct']:.2f}%), "
            f"Mean TTFT <strong>{d['ttft_mean_change_pct']:.2f}%</strong> ({s['baseline_lru']['ttft_mean_ms']:.0f} -> {s['recommended']['ttft_mean_ms']:.0f} ms), "
            f"Mean E2E <strong>{d['e2e_mean_change_pct']:.2f}%</strong>, Prompt Throughput <strong>+{d['throughput_gain_pct']:.2f}%</strong>"
            f"</div>"
        )
    ws_ab = _load_json("live_ab_ws_srpt_ttft.json")
    if ws_ab:
        ws = ws_ab["live_ab_summary"]
        wd = ws["delta_recommended_vs_lru"]
        parts.append(
            f"<div class='kv-diag-bar'>"
            f"<strong>Live RTX 4090 Streaming A/B #2 (Zero-Header Plug-in WS-SRPT vs LRU @ 45,056):</strong> "
            f"Hit Rate <strong>+{wd['hit_rate_gain_pp']:.2f} pp</strong> ({ws['baseline_lru']['hit_rate_pct']:.2f}% -> {ws['recommended']['hit_rate_pct']:.2f}%), "
            f"P50 TTFT <strong>{wd['ttft_p50_change_pct']:.2f}%</strong> ({ws['baseline_lru']['ttft_p50_ms']:.0f} -> {ws['recommended']['ttft_p50_ms']:.0f} ms), "
            f"Mean TTFT <strong>{wd['ttft_mean_change_pct']:.2f}%</strong>, "
            f"Mean E2E <strong>{wd['e2e_mean_change_pct']:.2f}%</strong>, "
            f"Prompt Throughput <strong>+{wd['throughput_gain_pct']:.2f}%</strong> (P90 TTFT {wd['ttft_p90_change_pct']:+.2f}%)"
            f"</div>"
        )
    ab_banner = "".join(parts)
    return ab_banner, fig_reg, fig_col


def _render_matrix_view(dataset_choice: str):
    if dataset_choice == "Qwen3.5-4B Hybrid Checkpoint & Mamba Isolation (Live RTX 4090)":
        iso = _load_json("qwen3_5_hybrid_checkpoint_isolation.json")
        if not iso:
            empty = go.Figure()
            empty.update_layout(**_base_layout("Qwen3.5-4B hybrid isolation report not available"))
            return empty, empty, empty, []
        rows = iso["cells"]
        labels = [
            f"{r['max_total_tokens']//1000}K L{r['hybrid_cache_checkpoints_level']} m{r['max_mamba_cache_size']} {r['policy']}"
            for r in rows
        ]
        fig_curve = go.Figure()
        fig_curve.add_trace(
            go.Bar(
                name="Live RTX 4090 Hit (%)",
                x=labels,
                y=[r["server_hit_rate"] * 100.0 for r in rows],
                marker_color="#0284C7",
            )
        )
        fig_curve.add_trace(
            go.Bar(
                name="Offline HiSim Hit (%)",
                x=labels,
                y=[r["sim_hit_rate"] * 100.0 for r in rows],
                marker_color="#0D9488",
            )
        )
        fig_curve.update_layout(
            **_base_layout(
                f"Qwen3.5-4B Hybrid Checkpoint (L2 vs L3) & Mamba Pool Isolation (MAE {iso['overall_mae_pp']:.4f} pp, {iso['exact_zero_cells']}/{iso['num_cells']} exact)",
                height=400,
                margin={"l": 56, "r": 24, "t": 48, "b": 92},
            ),
            barmode="group",
            yaxis_title="Cache Hit Rate (%)",
        )
        fig_err = go.Figure(
            go.Bar(
                x=labels,
                y=[r["server_mean_e2e_ms"] / 1000.0 for r in rows],
                marker_color=[
                    "#0D9488" if r["hybrid_cache_checkpoints_level"] == 3 else "#94A3B8"
                    for r in rows
                ],
                text=[f"{r['server_mean_e2e_ms']/1000.0:.2f}s" for r in rows],
                textposition="outside",
            )
        )
        fig_err.update_layout(
            **_base_layout(
                "Live RTX 4090 Mean Request E2E Latency (45K L2->L3: -28/-29%; 60K joint: -35.7%)",
                height=400,
                margin={"l": 56, "r": 24, "t": 48, "b": 92},
            ),
            yaxis_title="Mean E2E Latency (s)",
        )
        cpu_pts = iso.get("cpu_262k_isolation") or []
        fig_ab = go.Figure()
        if cpu_pts:
            c_lbls = [
                f"{p['dataset_name']} L{p['hybrid_cache_checkpoints_level']} ti={p['mamba_track_interval']}"
                for p in cpu_pts
            ]
            fig_ab.add_trace(
                go.Bar(
                    x=c_lbls,
                    y=[p["sim_hit_rate"] * 100.0 for p in cpu_pts],
                    marker_color=[
                        "#0D9488" if p["hybrid_cache_checkpoints_level"] == 3 else "#94A3B8"
                        for p in cpu_pts
                    ],
                    text=[f"{p['sim_hit_rate']*100:.2f}%" for p in cpu_pts],
                    textposition="outside",
                )
            )
        fig_ab.update_layout(
            **_base_layout("Pure-CPU 262K Single-Factor Isolation (L2 vs L3 & track_interval 256 vs 64)", height=310),
            yaxis_title="Offline Sim Hit Rate (%)",
            yaxis_range=[0, 96],
        )
        table = [
            [
                f"L{r['hybrid_cache_checkpoints_level']} / mamba={r['max_mamba_cache_size']} / {r['policy'].upper()}",
                f"{r['max_total_tokens']:,} KV slots",
                f"{r['server_hit_rate']*100:.2f}%",
                f"{r['sim_hit_rate']*100:.2f}%",
                f"{r['signed_diff_pp']:+.4f} pp",
                f"{r['abs_err_pp']:.4f} pp",
                f"{r['server_mean_e2e_ms']:.1f} ms | {(r.get('root_cause') or {}).get('category', 'N/A')}",
                "PASS" if r["abs_err_pp"] <= 5.0 and r.get("integrity_ok", True) else "FAIL",
            ]
            for r in rows
        ]
        return fig_curve, fig_err, fig_ab, table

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

    if dataset_choice == "Multi-Page (1/16/64) & Multi-Chunk (1K-4K) Generalization":
        pg = _load_json("page_and_chunk_generalization.json")
        if not pg:
            empty = go.Figure()
            empty.update_layout(**_base_layout("Page/chunk generalization report not available"))
            return empty, empty, empty, []
        rows = pg["cells"]
        labels = [f"p{r['page_size']}/c{r['chunked_prefill_size']}/{r['policy']}" for r in rows]
        fig_curve = go.Figure()
        fig_curve.add_trace(
            go.Bar(name="Live SGLang Server", x=labels, y=[r["server_hit_rate"] * 100.0 for r in rows], marker_color="#0284C7")
        )
        fig_curve.add_trace(
            go.Bar(name="Offline HiSim (Zero Retrain)", x=labels, y=[r["sim_hit_rate"] * 100.0 for r in rows], marker_color="#0D9488")
        )
        fig_curve.update_layout(
            **_base_layout("Multi-Page & Multi-Chunk Hit Rate (45K slots, Qwen3-0.6B)", height=400, margin={"l": 56, "r": 24, "t": 48, "b": 92}),
            barmode="group",
            yaxis_title="Hit Rate (%)",
        )
        fig_err = go.Figure(
            go.Bar(
                x=labels,
                y=[r["signed_diff_pp"] for r in rows],
                marker_color=["#0D9488" if r["abs_err_pp"] <= 0.3 else "#0284C7" for r in rows],
                text=[f"{r['signed_diff_pp']:+.3f}" for r in rows],
                textposition="outside",
            )
        )
        fig_err.add_hline(y=0, line_color="#475569", line_width=1)
        fig_err.update_layout(
            **_base_layout(f"Signed Error (MAE {pg['overall_mae_pp']:.4f} pp, MaxAE {pg['overall_max_abs_err_pp']:.4f} pp)", height=400, margin={"l": 56, "r": 24, "t": 48, "b": 92}),
            yaxis_title="Signed Error (pp)",
        )
        fig_ab = go.Figure()
        fig_ab.add_trace(
            go.Bar(name="M0 Cold Miss (%)", x=labels, y=[r["server_miss_attribution"]["compulsory_miss_rate"] * 100.0 for r in rows], marker_color="#94A3B8")
        )
        fig_ab.add_trace(
            go.Bar(name="M2 Capacity Evict (%)", x=labels, y=[r["server_miss_attribution"]["capacity_miss_rate"] * 100.0 for r in rows], marker_color="#EA580C")
        )
        fig_ab.update_layout(
            **_base_layout("M0 Compulsory vs M2 Capacity Miss Attribution", height=310, margin={"l": 56, "r": 24, "t": 44, "b": 84}),
            barmode="stack",
            yaxis_title="Share of Prompt Tokens (%)",
        )
        table = [
            [
                f"page={r['page_size']}, chunk={r['chunked_prefill_size']}",
                r["policy"].upper(),
                f"{r['server_hit_rate']*100:.2f}%",
                f"{r['sim_hit_rate']*100:.2f}%",
                f"{r['signed_diff_pp']:+.4f} pp",
                f"{r['abs_err_pp']:.4f} pp",
                (r.get("root_cause") or {}).get("category", "N/A"),
                "PASS" if r["abs_err_pp"] <= 5.0 else "FAIL",
            ]
            for r in rows
        ]
        return fig_curve, fig_err, fig_ab, table

    if dataset_choice == "Plug-in Custom Eviction Policies (Live RTX 4090)":
        cp = _load_json("custom_policy_prototyping.json")
        if not cp:
            empty = go.Figure()
            empty.update_layout(**_base_layout("Custom policy report not available"))
            return empty, empty, empty, []
        ver = cp.get("live_gpu_verifications") or []
        if not ver:
            empty = go.Figure()
            empty.update_layout(**_base_layout("No live GPU verifications recorded in this custom-policy report"))
            return empty, empty, empty, []
        sel = [v for v in ver if (v["dataset_name"], int(v["capacity"])) in {("weka_eval_matrix", 45056), ("weka_eval_heldout", 28672), ("swebench_openhands_eval", 28672)}]
        x_lbls = [f"{v['dataset_name'].replace('_openhands_eval', '').replace('weka_eval_', 'weka_')}@{v['capacity']//1024}K {v['policy']}" for v in sel]
        fig_curve = go.Figure()
        fig_curve.add_trace(go.Bar(name="Live RTX 4090 Hit (%)", x=x_lbls, y=[v["server_hit_rate"] * 100.0 for v in sel], marker_color="#0284C7"))
        fig_curve.add_trace(go.Bar(name="Offline HiSim Hit (%)", x=x_lbls, y=[v["sim_hit_rate"] * 100.0 for v in sel], marker_color="#0D9488"))
        fig_curve.update_layout(
            **_base_layout("Live GPU vs Offline HiSim across Built-in & Plug-in Policies", height=400, margin={"l": 56, "r": 24, "t": 48, "b": 100}),
            barmode="group",
            yaxis_title="Hit Rate (%)",
        )
        custom_only = [v for v in ver if v["kind"] == "custom"]
        fig_err = go.Figure()
        if custom_only:
            c_lbls = [f"{v['dataset_name'].replace('_openhands_eval', '').replace('weka_eval_', 'weka_')}@{v['capacity']//1024}K {v['policy']}" for v in custom_only]
            c_mae = sum(v["abs_err_pp"] for v in custom_only) / len(custom_only)
            fig_err.add_trace(
                go.Bar(
                    x=c_lbls,
                    y=[v["abs_err_pp"] for v in custom_only],
                    marker_color=["#059669" if v["abs_err_pp"] == 0.0 else "#7C3AED" for v in custom_only],
                    text=[f"{v['abs_err_pp']:.3f}" for v in custom_only],
                    textposition="outside",
                )
            )
            fig_err.update_layout(
                **_base_layout(f"Sim-to-Real Abs Error on {len(custom_only)} Plug-in Custom Policy Runs (MAE {c_mae:.4f} pp)", height=400, margin={"l": 56, "r": 24, "t": 48, "b": 100}),
                yaxis_title="Abs Error (pp)",
            )
        else:
            fig_err.update_layout(
                **_base_layout("No plug-in custom policy live runs in report", height=400),
            )
        m45 = [v for v in ver if v["dataset_name"] == "weka_eval_matrix" and int(v["capacity"]) == 45056]
        fig_ab = go.Figure(
            go.Bar(
                x=[v["policy"] for v in m45],
                y=[v["server_mean_e2e_ms"] for v in m45],
                marker_color=["#0D9488" if v["policy"] == "ws_srpt" else "#64748B" for v in m45],
                text=[f"{v['server_mean_e2e_ms']:.0f} ms" for v in m45],
                textposition="outside",
            )
        )
        fig_ab.update_layout(
            **_base_layout("Live RTX 4090 Mean Request E2E Latency on weka_eval_matrix@45K (WS-SRPT -189.5 ms vs LRU)", height=310),
            yaxis_title="Mean E2E Latency (ms)",
            yaxis_range=[7400, 8350],
        )
        table = [
            [
                f"{v['dataset_name']}@{v['capacity']}",
                f"{v['policy']} ({v['kind']})",
                f"{v['server_hit_rate']*100:.2f}%",
                f"{v['sim_hit_rate']*100:.2f}%",
                f"{v['signed_diff_pp']:+.4f} pp",
                f"{v['abs_err_pp']:.4f} pp",
                f"{v['server_mean_e2e_ms']:.1f} ms | {(v.get('root_cause') or {}).get('category', 'N/A')}",
                "PASS" if v["abs_err_pp"] <= 5.0 else "FAIL",
            ]
            for v in ver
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
            f"MaxAE {report['matrix']['max_abs_error_pp']:.3f} pp)",
            height=400,
            margin={"l": 56, "r": 24, "t": 48, "b": 84},
        ),
        xaxis_title="KV Capacity",
        yaxis_title="Eviction Policy",
    )

    ab_rows = list(report.get("ablations", ()))
    knn = _load_json("matrix_weka_4x5_knn_k5.json") if fname == "matrix_weka_4x5_report.json" else None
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
        fig_ab.add_hline(y=1.0, line_dash="dot", line_color="#0D9488")
        fig_ab.add_hline(y=2.0, line_dash="dash", line_color="#E11D48")
        fig_ab.add_annotation(
            x=1.0,
            xref="paper",
            y=math.log10(1.0),
            yref="y",
            text="Excellence (1.0 pp)",
            showarrow=False,
            xanchor="right",
            yanchor="bottom",
            font={"size": 11, "color": "#0D9488"},
        )
        fig_ab.add_annotation(
            x=1.0,
            xref="paper",
            y=math.log10(2.0),
            yref="y",
            text="Gate (2.0 pp)",
            showarrow=False,
            xanchor="right",
            yanchor="bottom",
            font={"size": 11, "color": "#E11D48"},
        )
    tier_title = f"{len(ab_rows)}-Tier Ablation Ladder (Lower MAE Is Better, Log Scale)"
    fig_ab.update_layout(
        **_base_layout(tier_title, height=320),
        yaxis_type="log",
        yaxis_range=[-0.8, 1.85],
        yaxis_tickvals=[0.2, 0.5, 1, 2, 5, 10, 30],
        yaxis_ticktext=["0.2", "0.5", "1", "2", "5", "10", "30"],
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
    init_hc_html, init_hc_28, init_hc_45, init_hc_rows = _render_hicache_view()
    init_ab_html, init_reg_fig, init_col_fig = _render_systems_impact_view()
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
            with gr.Tab("Calibration & Generalization"):
                ds_selector = gr.Dropdown(
                    choices=matrix_choices + SPECIAL_VIEWS,
                    value=default_choice,
                    label="Verified RTX 4090 Ground Truth Suite (236 Live Records / 197 Matrix Cells)",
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
                        "Diagnostics / E2E / Dur Ratio",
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

            with gr.Tab("L1+L2 HiCache Breakdown"):
                gr.HTML(value=init_hc_html)
                with gr.Row():
                    gr.Plot(value=init_hc_28, show_label=False)
                    gr.Plot(value=init_hc_45, show_label=False)
                gr.Dataframe(
                    headers=[
                        "Policy",
                        "L1 Slots",
                        "L1 Device (Srv/Sim)",
                        "L2 Host (Srv/Sim)",
                        "Total Hit (Srv/Sim)",
                        "Total |Err|",
                        "Host Tokens (Srv/Sim)",
                    ],
                    value=init_hc_rows,
                    interactive=False,
                )

            with gr.Tab("Policy Regret, TTFT & Planner"):
                gr.HTML(value=init_ab_html)
                with gr.Row():
                    gr.Plot(value=init_reg_fig, show_label=False)
                    gr.Plot(value=init_col_fig, show_label=False)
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
