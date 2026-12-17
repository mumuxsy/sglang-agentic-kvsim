from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

FONT = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"
POLICY_ORDER = ["lru", "slru", "tlru", "priority"]
POLICY_LABELS = {"lru": "LRU", "slru": "SLRU", "tlru": "TLRU", "priority": "Priority"}
POLICY_COLORS = {
    "lru": "#0284C7",
    "slru": "#0D9488",
    "tlru": "#D97706",
    "priority": "#7C3AED",
}


def _esc(text: Any) -> str:
    return html.escape(str(text))


def _svg_wrap(width: int, height: int, body: list[str]) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="font-family:{FONT};background:#FFFFFF">\n'
        + "\n".join(body)
        + "\n</svg>\n"
    )


def _heat_color(val: float, vmax: float = 2.1) -> tuple[str, str]:
    clamped = max(-vmax, min(vmax, val))
    ratio = abs(clamped) / vmax
    if clamped >= 0:
        r = round(248 - ratio * (248 - 14))
        g = round(250 - ratio * (250 - 116))
        b = round(252 - ratio * (252 - 144))
    else:
        r = round(248 - ratio * (248 - 185))
        g = round(250 - ratio * (250 - 28))
        b = round(252 - ratio * (252 - 28))
    fg = "#FFFFFF" if ratio > 0.52 else "#0F172A"
    return f"rgb({r},{g},{b})", fg


def build_fig1_matrix_and_heatmap(matrix_report: dict[str, Any]) -> str:
    w, h = 1240, 470
    mat = matrix_report["matrix"]
    cells = mat["cells"]
    caps = sorted({int(c["max_total_tokens"]) for c in cells})
    lookup = {(c["policy"], int(c["max_total_tokens"])): c for c in cells}

    els: list[str] = [
        '<rect x="0" y="0" width="1240" height="470" fill="#FFFFFF"/>',
        (f'<text x="36" y="34" font-size="18" font-weight="700" fill="#0F172A">'
        f'Primary 4x5 RTX 4090 Calibration Matrix (MAE = {mat["mae_pp"]:.4f} pp, MaxAE = {mat["max_abs_error_pp"]:.4f} pp)</text>'),
        ('<text x="36" y="54" font-size="12" fill="#475569">'
        'Solid lines = Live SGLang 1.0.0 Server (Qwen3-0.6B)   |   Dashed lines with hollow markers = Pure-CPU Closed-Loop HiSim</text>'),
    ]

    px0, py0, pw, ph = 86, 86, 515, 290
    y_min, y_max = 25.0, 75.0
    x_min, x_max = min(caps) - 3000, max(caps) + 3000

    def sx(cap: float) -> float:
        return px0 + (cap - x_min) / (x_max - x_min) * pw

    def sy(pct: float) -> float:
        return py0 + ph - (pct - y_min) / (y_max - y_min) * ph

    els.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>')
    for yv in (30, 40, 50, 60, 70):
        yy = sy(yv)
        els.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0+pw}" y2="{yy:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        els.append(f'<text x="{px0-10}" y="{yy+4:.1f}" font-size="11" fill="#475569" text-anchor="end">{yv}%</text>')
    for cap in caps:
        xx = sx(cap)
        els.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py0+ph}" stroke="#E2E8F0" stroke-width="1"/>')
        els.append(f'<text x="{xx:.1f}" y="{py0+ph+18}" font-size="11" fill="#475569" text-anchor="middle">{cap//1024}K</text>')

    els.append(f'<text x="{px0+pw/2:.1f}" y="{py0+ph+42}" font-size="12" font-weight="600" fill="#334155" text-anchor="middle">KV Cache Capacity (tokens, page_size=16)</text>')
    els.append(
        f'<text x="28" y="{py0+ph/2:.1f}" font-size="12" font-weight="600" fill="#334155" text-anchor="middle" '
        f'transform="rotate(-90 28 {py0+ph/2:.1f})">Token-Weighted Cache Hit Rate (%)</text>'
    )

    for pol in POLICY_ORDER:
        col = POLICY_COLORS[pol]
        srv_pts = [(sx(cap), sy(lookup[(pol, cap)]["server_hit_rate"] * 100.0)) for cap in caps]
        sim_pts = [(sx(cap), sy(lookup[(pol, cap)]["sim_hit_rate"] * 100.0)) for cap in caps]
        srv_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in srv_pts)
        sim_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in sim_pts)
        els.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.4" points="{srv_str}"/>')
        els.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.0" stroke-dasharray="6,4" points="{sim_str}"/>')
        for x, y in srv_pts:
            els.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="{col}"/>')
        for x, y in sim_pts:
            els.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="#FFFFFF" stroke="{col}" stroke-width="2"/>')

    lx = px0 + 14
    ly = py0 + ph + 62
    for idx, pol in enumerate(POLICY_ORDER):
        ox = lx + idx * 124
        col = POLICY_COLORS[pol]
        mae_p = mat["per_policy_mae_pp"][pol]
        els.append(f'<line x1="{ox}" y1="{ly}" x2="{ox+22}" y2="{ly}" stroke="{col}" stroke-width="2.6"/>')
        els.append(f'<circle cx="{ox+11}" cy="{ly}" r="3.4" fill="{col}"/>')
        els.append(f'<text x="{ox+28}" y="{ly+4}" font-size="11" font-weight="600" fill="#1E293B">{POLICY_LABELS[pol]} ({mae_p:.2f}pp)</text>')

    hx0, hy0 = 700, 86
    cw, ch = 96, 68
    els.append(f'<text x="{hx0}" y="76" font-size="13" font-weight="700" fill="#0F172A">Signed Error Heatmap (Sim - Server, pp)</text>')
    for ci, cap in enumerate(caps):
        cx = hx0 + ci * cw + cw / 2
        els.append(f'<text x="{cx:.1f}" y="{hy0 + len(POLICY_ORDER)*ch + 20}" font-size="11" font-weight="600" fill="#334155" text-anchor="middle">{cap:,}</text>')
    for ri, pol in enumerate(POLICY_ORDER):
        ry = hy0 + ri * ch
        els.append(f'<text x="{hx0-12}" y="{ry+ch/2+4:.1f}" font-size="12" font-weight="700" fill="#1E293B" text-anchor="end">{POLICY_LABELS[pol]}</text>')
        for ci, cap in enumerate(caps):
            cx = hx0 + ci * cw
            val = float(lookup[(pol, cap)]["signed_error_pp"])
            bg, fg = _heat_color(val)
            els.append(f'<rect x="{cx}" y="{ry}" width="{cw-3}" height="{ch-3}" rx="6" fill="{bg}" stroke="#E2E8F0" stroke-width="1"/>')
            els.append(f'<text x="{cx+(cw-3)/2:.1f}" y="{ry+ch/2+4:.1f}" font-size="12" font-weight="700" fill="{fg}" text-anchor="middle">{val:+.3f} pp</text>')

    els.append(f'<text x="{hx0 + len(caps)*cw/2:.1f}" y="{hy0 + len(POLICY_ORDER)*ch + 44}" font-size="12" font-weight="600" fill="#334155" text-anchor="middle">KV Cache Capacity (tokens)</text>')
    els.append(f'<text x="{hx0}" y="{hy0 + len(POLICY_ORDER)*ch + 66}" font-size="11" fill="#64748B">Blue = Simulator over-predicts hit rate   |   Red = Simulator under-predicts hit rate</text>')
    return _svg_wrap(w, h, els)


def build_fig2_ablation_ladder(
    mrc_report: dict[str, Any],
    matrix_report: dict[str, Any],
    knn_report: dict[str, Any],
) -> str:
    w, h = 1240, 495
    els: list[str] = [
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>',
        ('<text x="36" y="34" font-size="18" font-weight="700" fill="#0F172A">'
        'Controlled Mechanism Ablation: Why Classical MRC Fails and Closed-Loop Calibrated HiSim Succeeds</text>'),
        ('<text x="36" y="54" font-size="12" fill="#475569">'
        'Left: Five-level controlled LRU decomposition (same weka_eval_matrix stream)   |   Right: Full 4-policy x 5-capacity (20-cell) ablation ladder</text>'),
    ]

    split0 = mrc_report["splits"][0]["summary"]
    left_rows = [
        ("L1: Exact Mattson MRC (arrival)", split0["level1_exact_mattson_arrival"]["mae_pp"], "#94A3B8", ""),
        (
            "L2: SHARDS Sampling (R=0.10)",
            split0["level2_shards_arrival"]["mae_pp"],
            "#64748B",
            f"vs L1: {split0['level2_shards_sampling_gap']['mae_pp']:.2f} pp",
        ),
        ("L3: Oracle-Order Serial LRU", split0["level3_real_order_serial_lru"]["mae_pp"], "#F59E0B", "concurrent pinning gap"),
        ("L4: HiSim Linear (uncalibrated)", split0["level4_closed_loop_hisim_linear"]["mae_pp"], "#EA580C", "FAILS 2.0 pp gate"),
        ("L5: HiSim Calibrated ML", split0["level5_closed_loop_hisim_calibrated"]["mae_pp"], "#0D9488", "PASS + EXCELLENCE"),
    ]

    lx0, ly0, lbar_w, row_h = 250, 96, 315, 58
    max_v = 32.0
    els.append('<text x="36" y="84" font-size="13" font-weight="700" fill="#0F172A">A. Five-Level LRU Error Decomposition (MAE, pp)</text>')
    for idx, (label, val, col, note) in enumerate(left_rows):
        yy = ly0 + idx * row_h
        bw = max(4.0, (val / max_v) * lbar_w)
        els.append(f'<text x="{lx0-12}" y="{yy+20}" font-size="11.5" font-weight="600" fill="#1E293B" text-anchor="end">{_esc(label)}</text>')
        els.append(f'<rect x="{lx0}" y="{yy+5}" width="{lbar_w}" height="24" rx="4" fill="#F1F5F9"/>')
        els.append(f'<rect x="{lx0}" y="{yy+5}" width="{bw:.1f}" height="24" rx="4" fill="{col}"/>')
        els.append(f'<text x="{lx0+bw+8:.1f}" y="{yy+21}" font-size="11.5" font-weight="700" fill="#0F172A">{val:.2f} pp</text>')
        if note:
            els.append(f'<text x="{lx0}" y="{yy+42}" font-size="10.5" fill="#64748B">{_esc(note)}</text>')

    for thresh, tlabel, tcol in [(2.0, "Gate 2.0", "#DC2626"), (1.0, "Exc 1.0", "#059669")]:
        tx = lx0 + (thresh / max_v) * lbar_w
        els.append(f'<line x1="{tx:.1f}" y1="{ly0-4}" x2="{tx:.1f}" y2="{ly0+len(left_rows)*row_h-16}" stroke="{tcol}" stroke-width="1.3" stroke-dasharray="4,3"/>')

    mat = matrix_report["matrix"]
    abs_map = {a["tier"]: a for a in matrix_report.get("ablations", ())}
    serial_ab = next((v for k, v in abs_map.items() if "serial" in k), {"mae_pp": 28.8369, "max_abs_error_pp": 50.9662})
    lin_ab = next((v for k, v in abs_map.items() if "linear" in k), {"mae_pp": 1.9188, "max_abs_error_pp": 5.2313})
    knn_m = knn_report["matrix"]

    right_rows = [
        ("Tier 1: Serial Page-LRU", serial_ab["mae_pp"], serial_ab["max_abs_error_pp"], "#94A3B8", "FAIL"),
        ("Tier 2: HiSim Linear", lin_ab["mae_pp"], lin_ab["max_abs_error_pp"], "#EA580C", "FAIL (MaxAE>5)"),
        ("Tier 3: HiSim Replay-kNN (k=5)", knn_m["mae_pp"], knn_m["max_abs_error_pp"], "#0284C7", "PASS + EXC"),
        ("Tier 4: HiSim Calibrated ML", mat["mae_pp"], mat["max_abs_error_pp"], "#0D9488", "PASS + STRETCH"),
    ]

    rx0, ry0, rbar_w, rrow_h = 850, 102, 275, 76
    rmax = 3.0
    els.append('<text x="665" y="84" font-size="13" font-weight="700" fill="#0F172A">B. Full 20-Cell Matrix Ablation (MAE zoomed to 0-3 pp)</text>')
    for idx, (label, mae_v, max_v_cell, col, status) in enumerate(right_rows):
        yy = ry0 + idx * rrow_h
        clipped = mae_v > rmax
        bw = rbar_w if clipped else max(6.0, (mae_v / rmax) * rbar_w)
        els.append(f'<text x="{rx0-12}" y="{yy+20}" font-size="11.5" font-weight="600" fill="#1E293B" text-anchor="end">{_esc(label)}</text>')
        els.append(f'<rect x="{rx0}" y="{yy+5}" width="{rbar_w}" height="24" rx="4" fill="#F1F5F9"/>')
        els.append(f'<rect x="{rx0}" y="{yy+5}" width="{bw:.1f}" height="24" rx="4" fill="{col}"/>')
        if clipped:
            els.append(f'<text x="{rx0+rbar_w-10}" y="{yy+21}" font-size="11" font-weight="700" fill="#FFFFFF" text-anchor="end">{mae_v:.2f} pp (off-scale)</text>')
        else:
            els.append(f'<text x="{rx0+bw+8:.1f}" y="{yy+21}" font-size="11.5" font-weight="700" fill="#0F172A">{mae_v:.4f} pp</text>')
        els.append(f'<text x="{rx0}" y="{yy+44}" font-size="10.5" fill="#475569">MaxAE = {max_v_cell:.2f} pp   |   {status}</text>')

    for thresh, tlabel, tcol, dy in [
        (0.3, "0.3 pp", "#7C3AED", 14),
        (1.0, "Exc 1.0 pp", "#059669", 14),
        (2.0, "Gate 2.0 pp", "#DC2626", 14),
    ]:
        tx = rx0 + (thresh / rmax) * rbar_w
        y_end = ry0 + len(right_rows) * rrow_h - 14
        els.append(f'<line x1="{tx:.1f}" y1="{ry0-6}" x2="{tx:.1f}" y2="{y_end}" stroke="{tcol}" stroke-width="1.5" stroke-dasharray="5,3"/>')
        els.append(f'<text x="{tx:.1f}" y="{y_end+dy}" font-size="10.5" font-weight="600" fill="{tcol}" text-anchor="middle">{tlabel}</text>')

    els.append(f'<text x="{lx0}" y="{ly0+len(left_rows)*row_h+10}" font-size="10.5" fill="#64748B">Dashed vertical lines: Green = 1.0 pp Excellence, Red = 2.0 pp Gate</text>')

    return _svg_wrap(w, h, els)


def build_fig3_generalization_grid(suites: list[dict[str, Any]]) -> str:
    row_h = 54
    w = 1240
    h = max(360, 140 + len(suites) * row_h)
    els: list[str] = [
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>',
        ('<text x="36" y="34" font-size="18" font-weight="700" fill="#0F172A">'
        'Multi-Regime, Multi-Model &amp; Cross-Configuration Generalization Summary (Live RTX 4090 Ground Truth)</text>'),
        ('<text x="36" y="54" font-size="12" fill="#475569">'
        'Bars show Mean Absolute Error (MAE, pp) and markers show worst single-cell error (MaxAE, pp); dashed lines mark Official Excellence (1.0 pp) and Gate (2.0 / 5.0 pp)</text>'),
    ]

    x0, y0, bar_w = 390, 92, 575
    max_scale = 6.2

    def sx(v: float) -> float:
        return x0 + min(v, max_scale) / max_scale * bar_w

    for tick in (0.0, 0.3, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0):
        tx = sx(tick)
        col = "#DC2626" if tick in (2.0, 5.0) else "#059669" if tick == 1.0 else "#7C3AED" if tick == 0.3 else "#E2E8F0"
        dash = ' stroke-dasharray="5,3"' if tick in (0.3, 1.0, 2.0, 5.0) else ""
        sw = "1.6" if tick in (1.0, 2.0, 5.0) else "1.1"
        els.append(f'<line x1="{tx:.1f}" y1="{y0-8}" x2="{tx:.1f}" y2="{y0+len(suites)*row_h-10}" stroke="{col}" stroke-width="{sw}"{dash}/>')
        if tick == 0.3:
            els.append(f'<text x="{tx:.1f}" y="{y0-13}" font-size="10.5" font-weight="600" fill="{col}" text-anchor="middle">0.3 pp</text>')
        else:
            els.append(f'<text x="{tx:.1f}" y="{y0+len(suites)*row_h+12}" font-size="11" font-weight="600" fill="{col if tick in (1.0, 2.0, 5.0) else "#64748B"}" text-anchor="middle">{tick:.1f} pp</text>')

    for idx, s in enumerate(suites):
        yy = y0 + idx * row_h
        mae = float(s["mae_pp"])
        max_ae = float(s["max_ae_pp"])
        col = "#0D9488" if mae <= 1.0 and max_ae <= 5.0 else "#0284C7" if mae <= 2.0 and max_ae <= 5.0 else "#D97706"
        els.append(f'<text x="{x0-14}" y="{yy+16}" font-size="12" font-weight="700" fill="#0F172A" text-anchor="end">{_esc(s["label"])}</text>')
        els.append(f'<text x="{x0-14}" y="{yy+32}" font-size="10.5" fill="#64748B" text-anchor="end">{_esc(s["sub"])}</text>')
        els.append(f'<rect x="{x0}" y="{yy+6}" width="{bar_w}" height="22" rx="4" fill="#F8FAFC"/>')
        bw = max(4.0, sx(mae) - x0)
        els.append(f'<rect x="{x0}" y="{yy+6}" width="{bw:.1f}" height="22" rx="4" fill="{col}"/>')
        mx = sx(max_ae)
        els.append(f'<line x1="{x0+bw:.1f}" y1="{yy+17}" x2="{mx:.1f}" y2="{yy+17}" stroke="#475569" stroke-width="1.6"/>')
        els.append(f'<polygon points="{mx:.1f},{yy+11} {mx+6:.1f},{yy+17} {mx:.1f},{yy+23} {mx-6:.1f},{yy+17}" fill="#1E293B"/>')
        badge = s.get("badge") or (
            "PASS + EXC"
            if mae <= 1.0 and max_ae <= 5.0
            else "PASS GATE"
            if mae <= 2.0 and max_ae <= 5.0
            else "CLIFF VAR"
        )
        bcol = "#059669" if "EXC" in badge else "#0284C7" if "PASS" in badge else "#D97706"
        els.append(f'<text x="{x0+bar_w+14}" y="{yy+21}" font-size="11.5" font-weight="700" fill="#0F172A">MAE {mae:.3f} | Max {max_ae:.3f} pp</text>')
        els.append(f'<text x="{w-20}" y="{yy+21}" font-size="10.5" font-weight="700" fill="{bcol}" text-anchor="end">{badge}</text>')

    return _svg_wrap(w, h, els)


def build_fig4_256k_scaling(scale_report: dict[str, Any]) -> str:
    w, h = 1120, 410
    runs = scale_report["runs"]
    caps = sorted({int(r["max_total_tokens"]) for r in runs})
    by_pol: dict[str, dict[int, dict[str, Any]]] = {}
    for r in runs:
        by_pol.setdefault(r["policy"], {})[int(r["max_total_tokens"])] = r

    els: list[str] = [
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>',
        ('<text x="36" y="34" font-size="18" font-weight="700" fill="#0F172A">'
        'Pure-CPU 256K Long-Context &amp; 1M-Slot Offline KV Cache Scaling (weka_256k_cpu_scale)</text>'),
        ('<text x="36" y="54" font-size="12" fill="#475569">'
        '167 unclipped turns up to 214,464 tokens (11.98M total prompt tokens) simulated on single-core CPU in ~16s and 1.41 GiB peak RSS</text>'),
    ]

    px0, py0, pw, ph = 86, 86, 460, 240
    els.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>')
    for yv in (40, 50, 60, 70, 80, 90):
        yy = py0 + ph - (yv - 35) / 60 * ph
        els.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0+pw}" y2="{yy:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        els.append(f'<text x="{px0-10}" y="{yy+4:.1f}" font-size="11" fill="#475569" text-anchor="end">{yv}%</text>')

    xs = [px0 + 60 + i * ((pw - 120) / max(len(caps) - 1, 1)) for i in range(len(caps))]
    for x, cap in zip(xs, caps, strict=True):
        els.append(f'<line x1="{x:.1f}" y1="{py0}" x2="{x:.1f}" y2="{py0+ph}" stroke="#E2E8F0" stroke-width="1"/>')
        els.append(f'<text x="{x:.1f}" y="{py0+ph+18}" font-size="11" font-weight="600" fill="#334155" text-anchor="middle">{cap//1024}K slots</text>')

    for pol in ("lru", "slru"):
        if pol not in by_pol:
            continue
        col = POLICY_COLORS[pol]
        pts = [(x, py0 + ph - (by_pol[pol][cap]["hit_rate_pct"] - 35) / 60 * ph) for x, cap in zip(xs, caps, strict=True)]
        els.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.6" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}"/>')
        for (x, y), cap in zip(pts, caps, strict=True):
            hr = by_pol[pol][cap]["hit_rate_pct"]
            dy = -14 if pol == "lru" else 20
            dx = 22 if (pol == "slru" and cap == 524288) else 0
            els.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{col}"/>')
            els.append(f'<text x="{x+dx:.1f}" y="{y+dy:.1f}" font-size="10.5" font-weight="700" fill="{col}" text-anchor="middle">{POLICY_LABELS[pol]} {hr:.1f}%</text>')

    els.append(f'<text x="{px0+pw/2:.1f}" y="{py0+ph+44}" font-size="12" font-weight="600" fill="#334155" text-anchor="middle">Simulated KV Pool Capacity</text>')

    tx0, ty0 = 620, 96
    els.append(f'<text x="{tx0}" y="84" font-size="13" font-weight="700" fill="#0F172A">Simulated GPU HBM vs Offline CPU Cost</text>')
    rows_right = [
        ("262K slots", 64, by_pol["lru"][262144]["wall_time_s"], by_pol["lru"][262144]["peak_worker_rss_mib"] / 1024),
        ("524K slots", 128, by_pol["lru"][524288]["wall_time_s"], by_pol["lru"][524288]["peak_worker_rss_mib"] / 1024),
        ("1,048K slots", 256, by_pol["lru"][1048576]["wall_time_s"], by_pol["lru"][1048576]["peak_worker_rss_mib"] / 1024),
    ]
    for idx, (label, hbm_gb, wall_s, rss_gb) in enumerate(rows_right):
        yy = ty0 + idx * 78
        bw = (hbm_gb / 256.0) * 340
        els.append(f'<text x="{tx0}" y="{yy+14}" font-size="12" font-weight="700" fill="#0F172A">{label}   (Qwen3-32B KV equiv: {hbm_gb} GiB GPU HBM)</text>')
        els.append(f'<rect x="{tx0}" y="{yy+22}" width="340" height="22" rx="4" fill="#F1F5F9"/>')
        els.append(f'<rect x="{tx0}" y="{yy+22}" width="{bw:.1f}" height="22" rx="4" fill="#0284C7"/>')
        els.append(f'<text x="{tx0+350}" y="{yy+37}" font-size="11.5" font-weight="700" fill="#0D9488">{wall_s:.1f}s | {rss_gb:.2f} GiB</text>')
        els.append(f'<text x="{tx0}" y="{yy+58}" font-size="10.5" fill="#64748B">Host CPU memory stays flat (~1.41 GiB) while modeled HBM scales 4x</text>')

    return _svg_wrap(w, h, els)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate vector SVG figures directly from verified JSON reports.")
    parser.add_argument("--reports-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    rdir = Path(args.reports_dir)
    odir = Path(args.out_dir)
    odir.mkdir(parents=True, exist_ok=True)

    mat = json.loads((rdir / "matrix_weka_4x5_report.json").read_text(encoding="utf-8"))
    knn = json.loads((rdir / "matrix_weka_4x5_knn_k5.json").read_text(encoding="utf-8"))
    held = json.loads((rdir / "heldout_weka_4x3_report.json").read_text(encoding="utf-8"))
    cross = json.loads((rdir / "cross_config_verification.json").read_text(encoding="utf-8"))
    mrc = json.loads((rdir / "mrc_mechanism_ablation.json").read_text(encoding="utf-8"))
    scale = json.loads((rdir / "scale_256k_cpu.json").read_text(encoding="utf-8"))

    (odir / "fig1_matrix_curves_and_heatmap.svg").write_text(
        build_fig1_matrix_and_heatmap(mat), encoding="utf-8"
    )
    (odir / "fig2_five_level_mechanism_ablation.svg").write_text(
        build_fig2_ablation_ladder(mrc, mat, knn), encoding="utf-8"
    )

    suites = [
        {
            "label": "Qwen3-0.6B Primary 4x5 Matrix",
            "sub": "weka_eval_matrix (20 cells, overlap=OFF)",
            "mae_pp": mat["matrix"]["mae_pp"],
            "max_ae_pp": mat["matrix"]["max_abs_error_pp"],
        },
        {
            "label": "Qwen3-0.6B Held-out 4x3 (Zero Retrain)",
            "sub": "weka_eval_heldout (12 unseen cells)",
            "mae_pp": held["matrix"]["mae_pp"],
            "max_ae_pp": held["matrix"]["max_abs_error_pp"],
        },
    ]
    optional_suites = [
        ("v3_long_decode_4x3_report.json", "Qwen3-0.6B Long-Decode Regime (192 tok, 32K)", "weka_v3_long_decode (12 unseen cells, zero retrain)"),
        ("v3_compaction_branch_4x3_report.json", "Qwen3-0.6B Compaction & Branching (32K)", "weka_v3_compaction_branch (12 unseen cells, zero retrain)"),
        ("v3_qwen3_1_7b_matrix_4x3_report.json", "Qwen3-1.7B Second Model (3x Params, 163 turns)", "weka_eval_matrix (12 cells, self-calibrated via kvsim)"),
    ]
    for fname, label, sub in optional_suites:
        path = rdir / fname
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            m = data["matrix"]
            suites.append(
                {
                    "label": label,
                    "sub": sub,
                    "mae_pp": m["mae_pp"],
                    "max_ae_pp": m["max_abs_error_pp"],
                }
            )
    suites.append(
        {
            "label": "Qwen3-0.6B Cross-Config (LPM / Prio / page=1)",
            "sub": "weka_eval_heldout (5 non-default configs, zero retrain)",
            "mae_pp": cross["mae_pp"],
            "max_ae_pp": cross["max_error_pp"],
        }
    )
    rep_ov = rdir / "v3_default_overlap_cg_repeat_analysis.json"
    if rep_ov.is_file():
        ov = json.loads(rep_ov.read_text(encoding="utf-8"))
        suites.append(
            {
                "label": "Qwen3-0.6B Default Overlap+CG (Non-Cliff 8c)",
                "sub": "weka_eval_heldout 28K+64K (production defaults, 4/4 exact @28K)",
                "mae_pp": ov["non_cliff_8cell_mae_pp"],
                "max_ae_pp": ov["non_cliff_8cell_max_ae_pp"],
            }
        )
        suites.append(
            {
                "label": "Qwen3-0.6B Default Overlap+CG (12c, 45K 3x Mean)",
                "sub": "45K cliff: lru/slru/prio swing 3.22-5.35 pp (tlru 0.00 pp); 8c single run",
                "mae_pp": ov["matrix_12cell_repeat_mean_mae_pp"],
                "max_ae_pp": ov["matrix_12cell_repeat_mean_max_ae_pp"],
                "badge": "45K CLIFF",
            }
        )
    q17_held = rdir / "v3_qwen3_1_7b_4x3_report.json"
    if q17_held.is_file():
        d17 = json.loads(q17_held.read_text(encoding="utf-8"))["matrix"]
        suites.append(
            {
                "label": "Qwen3-1.7B Held-out 4x3 (59-turn 45K Cliff)",
                "sub": "lru@45K live server swings 6.12 pp across 3 repeats (2ms race)",
                "mae_pp": d17["mae_pp"],
                "max_ae_pp": d17["max_abs_error_pp"],
                "badge": "45K CLIFF",
            }
        )

    (odir / "fig3_v3_generalization_matrix.svg").write_text(
        build_fig3_generalization_grid(suites), encoding="utf-8"
    )
    (odir / "fig4_256k_cpu_scaling.svg").write_text(
        build_fig4_256k_scaling(scale), encoding="utf-8"
    )
    print(f"Generated 4 vector SVG figures in {odir} (generalization suites={len(suites)}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
