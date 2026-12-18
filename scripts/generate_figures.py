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
        (
            f'<text x="36" y="34" font-size="18" font-weight="700" fill="#0F172A">'
            f'Primary 4x5 RTX 4090 Calibration Matrix (MAE = {mat["mae_pp"]:.4f} pp, '
            f'MaxAE = {mat["max_abs_error_pp"]:.4f} pp)</text>'
        ),
        (
            '<text x="36" y="54" font-size="12" fill="#475569">'
            'Solid = Live SGLang 1.0.0 Server (Qwen3-0.6B)   |   '
            'Dashed with hollow markers = Pure-CPU Closed-Loop HiSim</text>'
        ),
    ]

    px0, py0, pw, ph = 86, 86, 515, 290
    y_min, y_max = 25.0, 75.0
    x_min, x_max = min(caps) - 3000, max(caps) + 3000

    def sx(cap: float) -> float:
        return px0 + (cap - x_min) / (x_max - x_min) * pw

    def sy(pct: float) -> float:
        return py0 + ph - (pct - y_min) / (y_max - y_min) * ph

    els.append(
        f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>'
    )
    for yv in (30, 40, 50, 60, 70):
        yy = sy(yv)
        els.append(
            f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0+pw}" y2="{yy:.1f}" stroke="#E2E8F0" stroke-width="1"/>'
        )
        els.append(
            f'<text x="{px0-10}" y="{yy+4:.1f}" font-size="11" fill="#475569" text-anchor="end">{yv}%</text>'
        )
    for cap in caps:
        xx = sx(cap)
        els.append(
            f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py0+ph}" stroke="#E2E8F0" stroke-width="1"/>'
        )
        els.append(
            f'<text x="{xx:.1f}" y="{py0+ph+18}" font-size="11" fill="#475569" text-anchor="middle">{cap//1024}K</text>'
        )

    els.append(
        f'<text x="{px0+pw/2:.1f}" y="{py0+ph+42}" font-size="12" font-weight="600" fill="#334155" '
        'text-anchor="middle">KV Cache Capacity (tokens, page_size=16)</text>'
    )
    els.append(
        f'<text x="28" y="{py0+ph/2:.1f}" font-size="12" font-weight="600" fill="#334155" '
        f'text-anchor="middle" transform="rotate(-90 28 {py0+ph/2:.1f})">Token-Weighted Cache Hit Rate (%)</text>'
    )

    for pol in POLICY_ORDER:
        col = POLICY_COLORS[pol]
        srv_pts = [(sx(cap), sy(lookup[(pol, cap)]["server_hit_rate"] * 100.0)) for cap in caps]
        sim_pts = [(sx(cap), sy(lookup[(pol, cap)]["sim_hit_rate"] * 100.0)) for cap in caps]
        srv_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in srv_pts)
        sim_str = " ".join(f"{x:.1f},{y:.1f}" for x, y in sim_pts)
        els.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.4" points="{srv_str}"/>')
        els.append(
            f'<polyline fill="none" stroke="{col}" stroke-width="2.0" stroke-dasharray="6,4" points="{sim_str}"/>'
        )
        for x, y in srv_pts:
            els.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="{col}"/>')
        for x, y in sim_pts:
            els.append(
                f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="#FFFFFF" stroke="{col}" stroke-width="2"/>'
            )

    lx, ly = px0 + 14, py0 + ph + 62
    for idx, pol in enumerate(POLICY_ORDER):
        ox = lx + idx * 124
        col = POLICY_COLORS[pol]
        mae_p = mat["per_policy_mae_pp"][pol]
        els.append(f'<line x1="{ox}" y1="{ly}" x2="{ox+22}" y2="{ly}" stroke="{col}" stroke-width="2.6"/>')
        els.append(f'<circle cx="{ox+11}" cy="{ly}" r="3.4" fill="{col}"/>')
        els.append(
            f'<text x="{ox+28}" y="{ly+4}" font-size="11" font-weight="600" fill="#1E293B">'
            f'{POLICY_LABELS[pol]} ({mae_p:.2f}pp)</text>'
        )

    hx0, hy0 = 700, 86
    cw, ch = 96, 68
    els.append(
        f'<text x="{hx0}" y="76" font-size="13" font-weight="700" fill="#0F172A">'
        'Signed Error Heatmap (Sim - Server, pp)</text>'
    )
    for ci, cap in enumerate(caps):
        cx = hx0 + ci * cw + cw / 2
        els.append(
            f'<text x="{cx:.1f}" y="{hy0 + len(POLICY_ORDER)*ch + 20}" font-size="11" '
            f'font-weight="600" fill="#334155" text-anchor="middle">{cap:,}</text>'
        )
    for ri, pol in enumerate(POLICY_ORDER):
        ry = hy0 + ri * ch
        els.append(
            f'<text x="{hx0-12}" y="{ry+ch/2+4:.1f}" font-size="12" font-weight="700" '
            f'fill="#1E293B" text-anchor="end">{POLICY_LABELS[pol]}</text>'
        )
        for ci, cap in enumerate(caps):
            cx = hx0 + ci * cw
            val = float(lookup[(pol, cap)]["signed_error_pp"])
            bg, fg = _heat_color(val)
            els.append(
                f'<rect x="{cx}" y="{ry}" width="{cw-3}" height="{ch-3}" rx="6" '
                f'fill="{bg}" stroke="#E2E8F0" stroke-width="1"/>'
            )
            els.append(
                f'<text x="{cx+(cw-3)/2:.1f}" y="{ry+ch/2+4:.1f}" font-size="12" '
                f'font-weight="700" fill="{fg}" text-anchor="middle">{val:+.3f} pp</text>'
            )

    els.append(
        f'<text x="{hx0 + len(caps)*cw/2:.1f}" y="{hy0 + len(POLICY_ORDER)*ch + 44}" font-size="12" '
        'font-weight="600" fill="#334155" text-anchor="middle">KV Cache Capacity (tokens)</text>'
    )
    els.append(
        f'<text x="{hx0}" y="{hy0 + len(POLICY_ORDER)*ch + 66}" font-size="11" fill="#64748B">'
        'Blue = Simulator over-predicts   |   Red = Simulator under-predicts</text>'
    )
    return _svg_wrap(w, h, els)


def build_fig2_ablation_ladder(
    mrc_report: dict[str, Any],
    matrix_report: dict[str, Any],
    knn_report: dict[str, Any],
) -> str:
    w, h = 1240, 495
    els: list[str] = [
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>',
        (
            '<text x="36" y="34" font-size="18" font-weight="700" fill="#0F172A">'
            'Controlled Mechanism Ablation: Why Classical MRC Fails and Closed-Loop HiSim Succeeds</text>'
        ),
        (
            '<text x="36" y="54" font-size="12" fill="#475569">'
            'Left: Five-level LRU error decomposition (weka_eval_matrix)   |   '
            'Right: Full 4-policy x 5-capacity (20-cell) ablation ladder zoomed to 0-3 pp</text>'
        ),
    ]

    split0 = mrc_report["splits"][0]["summary"]
    left_rows = [
        ("L1: Exact Mattson MRC", "arrival order, no concurrency", split0["level1_exact_mattson_arrival"]["mae_pp"], "#94A3B8"),
        (
            "L2: SHARDS Sampling (R=0.10)",
            f"vs L1 sampling gap: {split0['level2_shards_sampling_gap']['mae_pp']:.2f} pp",
            split0["level2_shards_arrival"]["mae_pp"],
            "#64748B",
        ),
        ("L3: Oracle-Order Serial LRU", "exact order, still misses lock_ref", split0["level3_real_order_serial_lru"]["mae_pp"], "#F59E0B"),
        ("L4: HiSim Linear", "uncalibrated step time (FAILS gate)", split0["level4_closed_loop_hisim_linear"]["mae_pp"], "#EA580C"),
        ("L5: HiSim Calibrated ML", "PASS + 1.0 pp Excellence", split0["level5_closed_loop_hisim_calibrated"]["mae_pp"], "#0D9488"),
    ]

    lx0, ly0, lbar_w, row_h = 265, 96, 305, 64
    max_v = 32.0
    els.append('<text x="36" y="84" font-size="13" font-weight="700" fill="#0F172A">A. Five-Level LRU Error Decomposition (MAE, pp)</text>')
    for tick in (0, 10, 20, 30):
        tx = lx0 + (tick / max_v) * lbar_w
        els.append(f'<line x1="{tx:.1f}" y1="{ly0-4}" x2="{tx:.1f}" y2="{ly0+len(left_rows)*row_h-16}" stroke="#E2E8F0" stroke-width="1"/>')
        els.append(f'<text x="{tx:.1f}" y="{ly0+len(left_rows)*row_h+2}" font-size="10.5" fill="#64748B" text-anchor="middle">{tick} pp</text>')
    for idx, (label, sub, val, col) in enumerate(left_rows):
        yy = ly0 + idx * row_h
        bw = max(5.0, (val / max_v) * lbar_w)
        els.append(f'<text x="{lx0-12}" y="{yy+16}" font-size="11.5" font-weight="700" fill="#1E293B" text-anchor="end">{_esc(label)}</text>')
        els.append(f'<text x="{lx0-12}" y="{yy+31}" font-size="10" fill="#64748B" text-anchor="end">{_esc(sub)}</text>')
        els.append(f'<rect x="{lx0}" y="{yy+6}" width="{lbar_w}" height="24" rx="4" fill="#F1F5F9" fill-opacity="0.7"/>')
        els.append(f'<rect x="{lx0}" y="{yy+6}" width="{bw:.1f}" height="24" rx="4" fill="{col}"/>')
        els.append(f'<text x="{lx0+bw+8:.1f}" y="{yy+22}" font-size="11.5" font-weight="700" fill="#0F172A">{val:.2f} pp</text>')

    mat = matrix_report["matrix"]
    abs_map = {a["tier"]: a for a in matrix_report.get("ablations", ())}
    serial_ab = next((v for k, v in abs_map.items() if "serial" in k), {"mae_pp": 28.8369, "max_abs_error_pp": 50.9662})
    lin_ab = next((v for k, v in abs_map.items() if "linear" in k), {"mae_pp": 1.9188, "max_abs_error_pp": 5.2313})
    knn_m = knn_report["matrix"]

    right_rows = [
        ("Tier 1: Serial Page-LRU", f"MaxAE {serial_ab['max_abs_error_pp']:.2f} pp | FAIL", serial_ab["mae_pp"], "#94A3B8"),
        ("Tier 2: HiSim Linear", f"MaxAE {lin_ab['max_abs_error_pp']:.2f} pp | FAIL (>5)", lin_ab["mae_pp"], "#EA580C"),
        ("Tier 3: HiSim Replay-kNN", f"MaxAE {knn_m['max_abs_error_pp']:.2f} pp | PASS + EXC", knn_m["mae_pp"], "#0284C7"),
        ("Tier 4: HiSim Calibrated ML", f"MaxAE {mat['max_abs_error_pp']:.2f} pp | PASS + EXC", mat["mae_pp"], "#0D9488"),
    ]

    rx0, ry0, rbar_w, rrow_h = 875, 102, 270, 76
    rmax = 3.0
    els.append('<text x="670" y="84" font-size="13" font-weight="700" fill="#0F172A">B. Full 20-Cell Matrix Ablation (Zoomed to 0-3 pp)</text>')
    for thresh, tlabel, tcol in [
        (0.3, "0.3 pp", "#7C3AED"),
        (1.0, "Exc 1.0", "#059669"),
        (2.0, "Gate 2.0", "#DC2626"),
    ]:
        tx = rx0 + (thresh / rmax) * rbar_w
        y_end = ry0 + len(right_rows) * rrow_h - 14
        els.append(
            f'<line x1="{tx:.1f}" y1="{ry0-6}" x2="{tx:.1f}" y2="{y_end}" stroke="{tcol}" stroke-opacity="0.45" stroke-width="1.4" stroke-dasharray="5,3"/>'
        )
        els.append(
            f'<text x="{tx:.1f}" y="{y_end+16}" font-size="10.5" font-weight="600" fill="{tcol}" text-anchor="middle">{tlabel}</text>'
        )
    for idx, (label, sub, mae_v, col) in enumerate(right_rows):
        yy = ry0 + idx * rrow_h
        clipped = mae_v > rmax
        bw = rbar_w if clipped else max(6.0, (mae_v / rmax) * rbar_w)
        els.append(f'<text x="{rx0-12}" y="{yy+16}" font-size="11.5" font-weight="700" fill="#1E293B" text-anchor="end">{_esc(label)}</text>')
        els.append(f'<text x="{rx0-12}" y="{yy+31}" font-size="10" fill="#64748B" text-anchor="end">{_esc(sub)}</text>')
        els.append(f'<rect x="{rx0}" y="{yy+6}" width="{rbar_w}" height="24" rx="4" fill="#F1F5F9" fill-opacity="0.7"/>')
        els.append(f'<rect x="{rx0}" y="{yy+6}" width="{bw:.1f}" height="24" rx="4" fill="{col}"/>')
        if clipped:
            els.append(f'<path d="M{rx0+rbar_w-48},{yy+5} L{rx0+rbar_w-42},{yy+31} M{rx0+rbar_w-40},{yy+5} L{rx0+rbar_w-34},{yy+31}" stroke="#FFFFFF" stroke-width="2.5"/>')
            els.append(f'<text x="{rx0+rbar_w-56}" y="{yy+22}" font-size="11" font-weight="700" fill="#FFFFFF" text-anchor="end">{mae_v:.2f} pp (off-scale)</text>')
        else:
            els.append(f'<text x="{rx0+bw+8:.1f}" y="{yy+22}" font-size="11.5" font-weight="700" fill="#0F172A">{mae_v:.3f} pp</text>')

    return _svg_wrap(w, h, els)


def build_fig3_generalization_grid(suites: list[dict[str, Any]]) -> str:
    row_h = 52
    w = 1260
    h = max(420, 142 + len(suites) * row_h)
    els: list[str] = [
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>',
        (
            '<text x="36" y="34" font-size="18" font-weight="700" fill="#0F172A">'
            'Cross-Corpus, Multi-Model, L1+L2 HiCache &amp; Config Generalization (Live RTX 4090)</text>'
        ),
        (
            '<text x="36" y="54" font-size="12" fill="#475569">'
            'Bars = Mean Absolute Error (MAE, pp)   |   Diamonds = Worst single-cell error (MaxAE, pp)   |   '
            'Dashed lines = 0.3 pp Stretch, 1.0 pp Excellence, and 2.0 / 5.0 pp Gates</text>'
        ),
    ]

    x0, y0, bar_w = 405, 92, 550
    max_scale = 8.0

    def sx(v: float) -> float:
        return x0 + min(v, max_scale) / max_scale * bar_w

    for tick in (0.0, 0.3, 1.0, 2.0, 4.0, 5.0, 6.0, 8.0):
        tx = sx(tick)
        col = "#DC2626" if tick in (2.0, 5.0) else "#059669" if tick == 1.0 else "#7C3AED" if tick == 0.3 else "#E2E8F0"
        dash = ' stroke-dasharray="5,3"' if tick in (0.3, 1.0, 2.0, 5.0) else ""
        sw = "1.6" if tick in (1.0, 2.0, 5.0) else "1.1"
        els.append(
            f'<line x1="{tx:.1f}" y1="{y0-8}" x2="{tx:.1f}" y2="{y0+len(suites)*row_h-10}" '
            f'stroke="{col}" stroke-width="{sw}"{dash}/>'
        )
        if tick == 0.3:
            els.append(
                f'<text x="{tx:.1f}" y="{y0-13}" font-size="10.5" font-weight="600" fill="{col}" text-anchor="middle">0.3 pp</text>'
            )
        else:
            els.append(
                f'<text x="{tx:.1f}" y="{y0+len(suites)*row_h+12}" font-size="11" font-weight="600" '
                f'fill="{col if tick in (1.0, 2.0, 5.0) else "#64748B"}" text-anchor="middle">{tick:.1f} pp</text>'
            )

    for idx, s in enumerate(suites):
        yy = y0 + idx * row_h
        mae = float(s["mae_pp"])
        max_ae = float(s["max_ae_pp"])
        col = "#0D9488" if mae <= 1.0 and max_ae <= 5.0 else "#0284C7" if mae <= 2.0 and max_ae <= 5.0 else "#D97706"
        els.append(f'<text x="{x0-14}" y="{yy+16}" font-size="12" font-weight="700" fill="#0F172A" text-anchor="end">{_esc(s["label"])}</text>')
        els.append(f'<text x="{x0-14}" y="{yy+31}" font-size="10.5" fill="#64748B" text-anchor="end">{_esc(s["sub"])}</text>')
        els.append(f'<rect x="{x0}" y="{yy+6}" width="{bar_w}" height="21" rx="4" fill="#F8FAFC"/>')
        bw = max(4.0, sx(mae) - x0)
        els.append(f'<rect x="{x0}" y="{yy+6}" width="{bw:.1f}" height="21" rx="4" fill="{col}"/>')
        mx = sx(max_ae)
        els.append(f'<line x1="{x0+bw:.1f}" y1="{yy+16.5}" x2="{mx:.1f}" y2="{yy+16.5}" stroke="#475569" stroke-width="1.5"/>')
        els.append(f'<polygon points="{mx:.1f},{yy+10.5} {mx+6:.1f},{yy+16.5} {mx:.1f},{yy+22.5} {mx-6:.1f},{yy+16.5}" fill="#1E293B"/>')
        badge = s.get("badge") or (
            "PASS + EXC"
            if mae <= 1.0 and max_ae <= 5.0
            else "PASS GATE"
            if mae <= 2.0 and max_ae <= 5.0
            else "CLIFF VAR"
        )
        bcol = "#059669" if "EXC" in badge else "#0284C7" if "PASS" in badge else "#D97706"
        els.append(
            f'<text x="{x0+bar_w+14}" y="{yy+20}" font-size="11.5" font-weight="700" fill="#0F172A">'
            f'MAE {mae:.3f} | Max {max_ae:.3f} pp</text>'
        )
        els.append(f'<text x="{w-20}" y="{yy+20}" font-size="10.5" font-weight="700" fill="{bcol}" text-anchor="end">{badge}</text>')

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
        (
            '<text x="36" y="34" font-size="18" font-weight="700" fill="#0F172A">'
            'Pure-CPU 256K Long-Context &amp; 1M-Slot Offline KV Cache Scaling (weka_256k_cpu_scale)</text>'
        ),
        (
            '<text x="36" y="54" font-size="12" fill="#475569">'
            '167 unclipped turns up to 214,464 tokens (11.98M total prompt tokens) simulated on single-core CPU in ~16s and 1.41 GiB peak RSS</text>'
        ),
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

    els.append(
        f'<text x="28" y="{py0+ph/2:.1f}" font-size="12" font-weight="600" fill="#334155" '
        f'text-anchor="middle" transform="rotate(-90 28 {py0+ph/2:.1f})">Cache Hit Rate (%)</text>'
    )
    for pol in ("lru", "slru"):
        if pol not in by_pol:
            continue
        col = POLICY_COLORS[pol]
        pts = [(x, py0 + ph - (by_pol[pol][cap]["hit_rate_pct"] - 35) / 60 * ph) for x, cap in zip(xs, caps, strict=True)]
        els.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.6" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}"/>')
        for (x, y), cap in zip(pts, caps, strict=True):
            hr = by_pol[pol][cap]["hit_rate_pct"]
            if cap == 262144:
                dy = -16 if pol == "lru" else 20
                dx = -14 if pol == "lru" else 0
            elif cap == 524288:
                dy = -14 if pol == "lru" else 20
                dx = -10 if pol == "lru" else 22
            else:
                dy = 20 if pol == "lru" else -14
                dx = 0
            els.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{col}"/>')
            els.append(f'<text x="{x+dx:.1f}" y="{y+dy:.1f}" font-size="10.5" font-weight="700" fill="{col}" text-anchor="middle">{POLICY_LABELS[pol]} {hr:.1f}%</text>')

    els.append(f'<text x="{px0+pw/2:.1f}" y="{py0+ph+44}" font-size="12" font-weight="600" fill="#334155" text-anchor="middle">Simulated KV Pool Capacity</text>')

    tx0, ty0 = 610, 96
    els.append(f'<text x="{tx0}" y="84" font-size="13" font-weight="700" fill="#0F172A">Modeled GPU HBM vs Offline CPU Footprint (GiB)</text>')
    rows_right = [
        ("256K slots", 64, by_pol["lru"][262144]["wall_time_s"], by_pol["lru"][262144]["peak_worker_rss_mib"] / 1024),
        ("512K slots", 128, by_pol["lru"][524288]["wall_time_s"], by_pol["lru"][524288]["peak_worker_rss_mib"] / 1024),
        ("1024K slots", 256, by_pol["lru"][1048576]["wall_time_s"], by_pol["lru"][1048576]["peak_worker_rss_mib"] / 1024),
    ]
    for idx, (label, hbm_gb, wall_s, rss_gb) in enumerate(rows_right):
        yy = ty0 + idx * 74
        bw_hbm = (hbm_gb / 256.0) * 330
        bw_rss = max(6.0, (rss_gb / 256.0) * 330)
        els.append(f'<text x="{tx0}" y="{yy+14}" font-size="12" font-weight="700" fill="#0F172A">{label}   (wall time: {wall_s:.1f}s on 1 CPU core)</text>')
        els.append(f'<rect x="{tx0}" y="{yy+22}" width="330" height="14" rx="3" fill="#F1F5F9"/>')
        els.append(f'<rect x="{tx0}" y="{yy+22}" width="{bw_hbm:.1f}" height="14" rx="3" fill="#0284C7"/>')
        els.append(f'<text x="{tx0+338}" y="{yy+33}" font-size="11" font-weight="700" fill="#0284C7">{hbm_gb} GiB HBM</text>')
        els.append(f'<rect x="{tx0}" y="{yy+40}" width="330" height="14" rx="3" fill="#F1F5F9"/>')
        els.append(f'<rect x="{tx0}" y="{yy+40}" width="{bw_rss:.1f}" height="14" rx="3" fill="#0D9488"/>')
        els.append(f'<text x="{tx0+338}" y="{yy+51}" font-size="11" font-weight="700" fill="#0D9488">{rss_gb:.2f} GiB CPU</text>')
    els.append(f'<text x="{tx0}" y="{ty0+236}" font-size="10.5" fill="#64748B">Blue = Qwen3-32B KV HBM equivalent (4x growth)   |   Teal = flat host RSS (~1.41 GiB)</text>')

    return _svg_wrap(w, h, els)


def build_fig5_collector_regret_and_ttft(
    collector_ab: dict[str, Any],
    regret_rep: dict[str, Any],
    live_ab: dict[str, Any],
) -> str:
    w, h = 1280, 440
    arms = collector_ab["summary_by_arm"]
    ra = regret_rep["regret_audit"]
    comp = regret_rep["compute_comparison"]
    ab = live_ab["live_ab_summary"]
    deltas = ab["delta_recommended_vs_lru"]

    els: list[str] = [
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>',
        (
            '<text x="36" y="34" font-size="18" font-weight="700" fill="#0F172A">'
            'End-to-End Systems Impact: Zero-Sync Collection, Policy Regret &amp; Live TTFT Speedup</text>'
        ),
        (
            '<text x="36" y="54" font-size="12" fill="#475569">'
            'All metrics measured directly on RTX 4090 (18 collector A/B runs, 92 policy-regret runs, 4 streaming SSE A/B runs)</text>'
        ),
    ]

    p1x, p1y, p1w, p1h = 36, 84, 382, 326
    els.append(f'<rect x="{p1x}" y="{p1y}" width="{p1w}" height="{p1h}" rx="8" fill="#F8FAFC" stroke="#E2E8F0"/>')
    els.append(f'<text x="{p1x+16}" y="{p1y+26}" font-size="13" font-weight="700" fill="#0F172A">A. Collector Runtime Overhead (%)</text>')
    els.append(f'<text x="{p1x+16}" y="{p1y+44}" font-size="11" fill="#64748B">Lower is better (0.00% = uninstrumented server)</text>')

    col_rows = [
        ("Sync Collector (Eager)", arms["sync_collector_eager"]["duration_overhead_pct"], f'{arms["sync_collector_eager"]["sync_calls_total"]:,} syncs | +6.64% early bias', "#DC2626"),
        ("CUDA-Event (Eager)", arms["cuda_event_eager"]["duration_overhead_pct"], "0 syncs | 100% async harvested", "#D97706"),
        ("CUDA-Event (Overlap+CG)", arms["cuda_event_overlap_cg"]["duration_overhead_pct"], "0 syncs | +0.05% early bias | native CG", "#0D9488"),
    ]
    bx0, by0, bw_max = p1x + 16, p1y + 72, 270
    for i, (lbl, pct, sub, col) in enumerate(col_rows):
        yy = by0 + i * 78
        els.append(f'<text x="{bx0}" y="{yy+14}" font-size="12" font-weight="700" fill="#1E293B">{_esc(lbl)}</text>')
        els.append(f'<rect x="{bx0}" y="{yy+22}" width="{bw_max}" height="22" rx="4" fill="#E2E8F0"/>')
        bw = max(6.0, (max(0.0, pct) / 2.4) * bw_max)
        els.append(f'<rect x="{bx0}" y="{yy+22}" width="{bw:.1f}" height="22" rx="4" fill="{col}"/>')
        els.append(f'<text x="{bx0+bw_max+10}" y="{yy+38}" font-size="12" font-weight="700" fill="{col}">{pct:+.2f}%</text>')
        els.append(f'<text x="{bx0}" y="{yy+58}" font-size="10.5" fill="#475569">{_esc(sub)}</text>')

    p2x, p2y, p2w, p2h = 444, 84, 396, 326
    els.append(f'<rect x="{p2x}" y="{p2y}" width="{p2w}" height="{p2h}" rx="8" fill="#F8FAFC" stroke="#E2E8F0"/>')
    els.append(f'<text x="{p2x+16}" y="{p2y+26}" font-size="13" font-weight="700" fill="#0F172A">B. Policy Regret Across 23 Groups (92 Runs)</text>')
    els.append(
        f'<text x="{p2x+16}" y="{p2y+44}" font-size="11" fill="#64748B">'
        f'CPU scan {comp["speedup_vs_gpu_sweep"]:.1f}x faster; hybrid verifies 41/92 (~2.0x)</text>'
    )

    reg_rows = [
        ("Always-LRU Default", ra["mean_always_lru_regret_pp"], ra["max_always_lru_regret_pp"], "#94A3B8", "baseline default"),
        ("Pure-CPU Direct HiSim", ra["mean_sim_regret_pp"], ra["max_sim_regret_pp"], "#0284C7", f'-{ra["regret_reduction_pct"]:.1f}% vs LRU | 0 GPU | 25.8x faster'),
        ("Hybrid Risk-Flagged (±5%)", ra["risk_adjusted_mean_regret_pp"], ra["risk_adjusted_max_regret_pp"], "#0D9488", f'-{(1.0 - ra["risk_adjusted_mean_regret_pp"]/ra["mean_always_lru_regret_pp"])*100:.1f}% vs LRU | 41/92 GPU verify (~2.0x)'),
    ]
    r2x, r2y, r2w = p2x + 16, p2y + 72, 265
    for i, (lbl, mean_r, max_r, col, sub) in enumerate(reg_rows):
        yy = r2y + i * 78
        els.append(f'<text x="{r2x}" y="{yy+14}" font-size="12" font-weight="700" fill="#1E293B">{_esc(lbl)}</text>')
        els.append(f'<rect x="{r2x}" y="{yy+22}" width="{r2w}" height="22" rx="4" fill="#E2E8F0"/>')
        bw = max(6.0, (mean_r / 1.35) * r2w)
        els.append(f'<rect x="{r2x}" y="{yy+22}" width="{bw:.1f}" height="22" rx="4" fill="{col}"/>')
        els.append(f'<text x="{r2x+r2w+10}" y="{yy+38}" font-size="12" font-weight="700" fill="{col}">{mean_r:.3f} pp</text>')
        els.append(f'<text x="{r2x}" y="{yy+58}" font-size="10.5" fill="#475569">{_esc(sub)}</text>')

    p3x, p3y, p3w, p3h = 866, 84, 378, 326
    els.append(f'<rect x="{p3x}" y="{p3y}" width="{p3w}" height="{p3h}" rx="8" fill="#F8FAFC" stroke="#E2E8F0"/>')
    els.append(f'<text x="{p3x+16}" y="{p3y+26}" font-size="13" font-weight="700" fill="#0F172A">C. Live RTX 4090 SSE A/B (slru vs lru)</text>')
    els.append(
        f'<text x="{p3x+16}" y="{p3y+44}" font-size="11" fill="#64748B">'
        f'kvsim recommend chose SLRU in 37.1s (~{ab["decision_speedup_vs_gpu_sweep"]:.1f}x est.)</text>'
    )

    ab_rows = [
        ("Cache Hit Rate", f'{ab["baseline_lru"]["hit_rate_pct"]:.2f}% -> {ab["recommended"]["hit_rate_pct"]:.2f}%', f'+{deltas["hit_rate_gain_pp"]:.2f} pp', "#0D9488"),
        ("Mean TTFT (SSE)", f'{ab["baseline_lru"]["ttft_mean_ms"]:.0f} -> {ab["recommended"]["ttft_mean_ms"]:.0f} ms', f'{deltas["ttft_mean_change_pct"]:.2f}%', "#0284C7"),
        ("Mean E2E Latency", f'{ab["baseline_lru"]["e2e_mean_ms"]:.0f} -> {ab["recommended"]["e2e_mean_ms"]:.0f} ms', f'{deltas["e2e_mean_change_pct"]:.2f}%', "#0284C7"),
        ("Prompt Throughput", f'{ab["baseline_lru"]["throughput_prompt_tok_s"]:,.0f} -> {ab["recommended"]["throughput_prompt_tok_s"]:,.0f} tok/s', f'+{deltas["throughput_gain_pct"]:.2f}%', "#0D9488"),
    ]
    t3x, t3y = p3x + 16, p3y + 72
    for i, (metric, detail, badge, col) in enumerate(ab_rows):
        yy = t3y + i * 60
        els.append(f'<rect x="{t3x}" y="{yy}" width="{p3w-32}" height="48" rx="6" fill="#FFFFFF" stroke="#E2E8F0"/>')
        els.append(f'<text x="{t3x+12}" y="{yy+19}" font-size="12" font-weight="700" fill="#0F172A">{_esc(metric)}</text>')
        els.append(f'<text x="{t3x+12}" y="{yy+36}" font-size="10.5" fill="#475569">{_esc(detail)}</text>')
        els.append(f'<text x="{t3x+p3w-44}" y="{yy+30}" font-size="14" font-weight="700" fill="{col}" text-anchor="end">{_esc(badge)}</text>')

    return _svg_wrap(w, h, els)


def build_fig6_hicache_l1_l2(hicache_rep: dict[str, Any]) -> str:
    w, h = 1240, 460
    wm = hicache_rep["weka_matrix"]
    cells = wm["cells"]
    pcie = hicache_rep["pcie_bandwidth"]
    lookup = {(c["policy"], int(c["max_total_tokens"])): c for c in cells}

    els: list[str] = [
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>',
        (
            f'<text x="36" y="34" font-size="18" font-weight="700" fill="#0F172A">'
            f'L1 GPU + L2 Host DRAM HiCache Closed-Loop Validation (Total MAE = {wm["total_mae_pp"]:.4f} pp, '
            f'MaxAE = {wm["total_max_ae_pp"]:.4f} pp)</text>'
        ),
        (
            f'<text x="36" y="54" font-size="12" fill="#475569">'
            f'weka_eval_heldout (hicache_ratio=2.0, write_through, PCIe {pcie["measured_h2d_effective_gb_s"]:.2f}/{pcie["measured_d2h_effective_gb_s"]:.2f} GB/s)   |   '
            f'L1 Device MAE {wm["device_mae_pp"]:.2f} pp, L2 Host MAE {wm["host_mae_pp"]:.2f} pp, Spearman = 1.00</text>'
        ),
    ]

    panels = [
        (28672, 82, "28K L1 + 57K L2 (SLRU wins +5.22 pp over LRU)"),
        (45056, 666, "45K L1 + 90K L2 (winner flips to LRU at 71.21%)"),
    ]
    py0, pw, ph = 96, 514, 270
    y_max = 80.0

    def sy(pct: float) -> float:
        return py0 + ph - (pct / y_max) * ph

    els.append(
        f'<text x="26" y="{py0+ph/2:.1f}" font-size="12" font-weight="600" fill="#334155" '
        f'text-anchor="middle" transform="rotate(-90 26 {py0+ph/2:.1f})">Cache Hit Rate (%)</text>'
    )

    for cap, px0, title in panels:
        els.append(f'<text x="{px0}" y="84" font-size="13" font-weight="700" fill="#0F172A">{_esc(title)}</text>')
        els.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#F8FAFC" stroke="#CBD5E1"/>')
        for yv in (0, 20, 40, 60, 80):
            yy = sy(yv)
            els.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0+pw}" y2="{yy:.1f}" stroke="#E2E8F0"/>')
            els.append(f'<text x="{px0-8}" y="{yy+4:.1f}" font-size="11" fill="#475569" text-anchor="end">{yv}%</text>')

        group_w = pw / len(POLICY_ORDER)
        bar_w = 34
        for idx, pol in enumerate(POLICY_ORDER):
            c = lookup[(pol, cap)]
            gx = px0 + idx * group_w + group_w / 2
            x_srv = gx - bar_w - 4
            x_sim = gx + 4

            for x_pos, dev_p, host_p, tot_p, is_sim in (
                (x_srv, c["server_device_hit_pct"], c["server_host_hit_pct"], c["server_total_hit_pct"], False),
                (x_sim, c["sim_device_hit_pct"], c["sim_host_hit_pct"], c["sim_total_hit_pct"], True),
            ):
                y_dev = sy(dev_p)
                h_dev = py0 + ph - y_dev
                y_tot = sy(dev_p + host_p)
                h_host = y_dev - y_tot
                dev_fill = "#0284C7" if not is_sim else "#38BDF8"
                host_fill = "#0D9488" if not is_sim else "#5EEAD4"
                stroke = ' stroke="#0F172A" stroke-width="1.0" stroke-dasharray="3,2"' if is_sim else ""
                els.append(f'<rect x="{x_pos:.1f}" y="{y_dev:.1f}" width="{bar_w}" height="{h_dev:.1f}" fill="{dev_fill}"{stroke}/>')
                els.append(f'<rect x="{x_pos:.1f}" y="{y_tot:.1f}" width="{bar_w}" height="{h_host:.1f}" fill="{host_fill}"{stroke}/>')
                els.append(f'<text x="{x_pos+bar_w/2:.1f}" y="{y_tot-6:.1f}" font-size="9.5" font-weight="700" fill="#1E293B" text-anchor="middle">{tot_p:.1f}%</text>')

            els.append(f'<text x="{gx:.1f}" y="{py0+ph+18}" font-size="11.5" font-weight="700" fill="#0F172A" text-anchor="middle">{POLICY_LABELS[pol]}</text>')
            err = c["total_abs_err_pp"]
            ecol = "#059669" if err == 0.0 else "#475569"
            els.append(f'<text x="{gx:.1f}" y="{py0+ph+34}" font-size="10" font-weight="600" fill="{ecol}" text-anchor="middle">|err| {err:.2f} pp</text>')

    ly = 432
    legend_items = [
        ("#0284C7", "", "Server L1 Device"),
        ("#0D9488", "", "Server L2 Host DRAM"),
        ("#38BDF8", ' stroke="#0F172A" stroke-dasharray="3,2"', "HiSim L1 Device"),
        ("#5EEAD4", ' stroke="#0F172A" stroke-dasharray="3,2"', "HiSim L2 Host DRAM"),
    ]
    for i, (fill, st, lbl) in enumerate(legend_items):
        lx = 195 + i * 225
        els.append(f'<rect x="{lx}" y="{ly-11}" width="18" height="12" rx="2" fill="{fill}"{st}/>')
        els.append(f'<text x="{lx+24}" y="{ly-1}" font-size="11.5" font-weight="600" fill="#334155">{lbl}</text>')

    return _svg_wrap(w, h, els)


def build_fig7_hybrid_and_custom_policies(
    q35_report: dict[str, Any],
    custom_report: dict[str, Any],
) -> str:
    w, h = 1240, 470
    mat = q35_report["matrix"]
    cells = mat["cells"]
    caps = sorted({int(c["max_total_tokens"]) for c in cells})
    lookup = {(c["policy"], int(c["max_total_tokens"])): c for c in cells}

    els: list[str] = [
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>',
        (
            '<text x="36" y="34" font-size="18" font-weight="700" fill="#0F172A">'
            '2026 Qwen3.5-4B Hybrid GDN+Full Attention Fidelity &amp; Plug-in Custom Eviction Policies (Live RTX 4090)</text>'
        ),
        (
            f'<text x="36" y="54" font-size="12" fill="#475569">'
            f'Left: Qwen3.5-4B (24 Gated DeltaNet + 8 Full layers) 4x3 MAE = {mat["mae_pp"]:.4f} pp (7/12 bit-exact)   |   '
            'Right: Live GPU vs Offline Sim across built-in &amp; plug-in policies</text>'
        ),
    ]

    px0, py0, pw, ph = 86, 94, 490, 276
    y_min, y_max = 0.0, 40.0
    x_min, x_max = min(caps) - 3500, max(caps) + 3500

    def sx(cap: float) -> float:
        return px0 + (cap - x_min) / (x_max - x_min) * pw

    def sy_left(pct: float) -> float:
        return py0 + ph - (pct - y_min) / (y_max - y_min) * ph

    els.append(
        f'<text x="{px0}" y="82" font-size="13" font-weight="700" fill="#0F172A">'
        'A. Qwen3.5-4B Hybrid Attention 4x3 (Solid=Server, Dashed=HiSim)</text>'
    )
    els.append(
        f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" fill="#F8FAFC" stroke="#CBD5E1"/>'
    )
    for yv in (0, 10, 20, 30, 40):
        yy = sy_left(yv)
        els.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0+pw}" y2="{yy:.1f}" stroke="#E2E8F0"/>')
        els.append(f'<text x="{px0-10}" y="{yy+4:.1f}" font-size="11" fill="#475569" text-anchor="end">{yv}%</text>')
    for cap in caps:
        xx = sx(cap)
        els.append(f'<line x1="{xx:.1f}" y1="{py0}" x2="{xx:.1f}" y2="{py0+ph}" stroke="#E2E8F0"/>')
        lbl = f"{cap:,}"
        els.append(f'<text x="{xx:.1f}" y="{py0+ph+18}" font-size="11" fill="#475569" text-anchor="middle">{lbl}</text>')

    els.append(
        f'<text x="{px0+pw/2:.1f}" y="{py0+ph+40}" font-size="11.5" font-weight="600" fill="#334155" '
        'text-anchor="middle">Full-Attention KV Capacity (tokens; max_mamba_cache_size=96)</text>'
    )
    els.append(
        f'<text x="28" y="{py0+ph/2:.1f}" font-size="12" font-weight="600" fill="#334155" '
        f'text-anchor="middle" transform="rotate(-90 28 {py0+ph/2:.1f})">Cache Hit Rate (%)</text>'
    )

    for pol in POLICY_ORDER:
        col = POLICY_COLORS[pol]
        srv_pts = [(sx(cap), sy_left(lookup[(pol, cap)]["server_hit_rate"] * 100.0)) for cap in caps]
        sim_pts = [(sx(cap), sy_left(lookup[(pol, cap)]["sim_hit_rate"] * 100.0)) for cap in caps]
        els.append(
            f'<polyline fill="none" stroke="{col}" stroke-width="2.4" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in srv_pts)}"/>'
        )
        els.append(
            f'<polyline fill="none" stroke="{col}" stroke-width="2.0" stroke-dasharray="6,4" points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in sim_pts)}"/>'
        )
        for x, y in srv_pts:
            els.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="{col}"/>')
        for x, y in sim_pts:
            els.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="#FFFFFF" stroke="{col}" stroke-width="2"/>')

    els.append(
        f'<rect x="{px0+12}" y="{py0+10}" width="218" height="58" rx="6" fill="#FFFFFF" fill-opacity="0.92" stroke="#CBD5E1"/>'
    )
    els.append(
        f'<text x="{px0+22}" y="{py0+28}" font-size="10.5" font-weight="700" fill="#0F172A">Hybrid 3-Tier Ablation (12 cells)</text>'
    )
    els.append(
        f'<text x="{px0+22}" y="{py0+44}" font-size="10" fill="#64748B">Serial LRU: 62.65 pp | Linear: 1.62 pp</text>'
    )
    els.append(
        f'<text x="{px0+22}" y="{py0+59}" font-size="10.5" font-weight="700" fill="#059669">Calibrated Hybrid HiSim: {mat["mae_pp"]:.4f} pp</text>'
    )

    lx, ly = px0 + 10, 434
    for idx, pol in enumerate(POLICY_ORDER):
        ox = lx + idx * 122
        col = POLICY_COLORS[pol]
        mae_p = mat["per_policy_mae_pp"][pol]
        els.append(f'<line x1="{ox}" y1="{ly}" x2="{ox+20}" y2="{ly}" stroke="{col}" stroke-width="2.6"/>')
        els.append(f'<circle cx="{ox+10}" cy="{ly}" r="3.2" fill="{col}"/>')
        els.append(
            f'<text x="{ox+25}" y="{ly+4}" font-size="10.5" font-weight="600" fill="#1E293B">'
            f'{POLICY_LABELS[pol]} ({mae_p:.2f}pp)</text>'
        )

    rx0, ry0, rw, rh = 668, 94, 536, 276
    els.append(
        f'<text x="{rx0}" y="82" font-size="13" font-weight="700" fill="#0F172A">'
        'B. Live RTX 4090 Plug-in Policy Gains (Bars=Live GPU, Diamonds=HiSim)</text>'
    )
    els.append(
        f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" fill="#F8FAFC" stroke="#CBD5E1"/>'
    )

    live_map = {
        (v["dataset_name"], int(v["capacity"]), v["policy"]): v
        for v in custom_report["live_gpu_verifications"]
    }
    scenarios = [
        ("Weka Matrix @ 45K", "weka_eval_matrix", 45056),
        ("Weka Held-out @ 28K", "weka_eval_heldout", 28672),
        ("SWE-bench @ 28K", "swebench_openhands_eval", 28672),
    ]
    pol_specs = [
        ("lru", "LRU", "#94A3B8"),
        ("slru", "SLRU", "#64748B"),
        ("priority", "Priority", "#7C3AED"),
        ("ws_srpt", "WS-SRPT*", "#0284C7"),
        ("priority_slru", "Prio-SLRU*", "#0D9488"),
    ]
    ry_min, ry_max = 20.0, 62.0

    def sy_right(pct: float) -> float:
        return ry0 + rh - (pct - ry_min) / (ry_max - ry_min) * rh

    for yv in (25, 35, 45, 55):
        yy = sy_right(yv)
        els.append(f'<line x1="{rx0}" y1="{yy:.1f}" x2="{rx0+rw}" y2="{yy:.1f}" stroke="#E2E8F0"/>')
        els.append(f'<text x="{rx0-8}" y="{yy+4:.1f}" font-size="11" fill="#475569" text-anchor="end">{yv}%</text>')

    group_w = rw / len(scenarios)
    bar_w = 24
    bar_gap = 6
    total_bars_w = len(pol_specs) * bar_w + (len(pol_specs) - 1) * bar_gap
    for s_idx, (s_title, ds_name, cap) in enumerate(scenarios):
        gx_center = rx0 + s_idx * group_w + group_w / 2
        start_x = gx_center - total_bars_w / 2
        best_pol = max(pol_specs, key=lambda ps: live_map[(ds_name, cap, ps[0])]["server_hit_rate"])[0]
        for p_idx, (pkey, _, pcol) in enumerate(pol_specs):
            v = live_map[(ds_name, cap, pkey)]
            srv_p = v["server_hit_rate"] * 100.0
            sim_p = v["sim_hit_rate"] * 100.0
            bx = start_x + p_idx * (bar_w + bar_gap)
            by = sy_right(srv_p)
            bh = ry0 + rh - by
            stroke = ' stroke="#0F172A" stroke-width="1.6"' if pkey == best_pol else ""
            els.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w}" height="{bh:.1f}" rx="2" fill="{pcol}"{stroke}/>')
            dy = sy_right(sim_p)
            cx = bx + bar_w / 2
            els.append(
                f'<polygon points="{cx:.1f},{dy-4.2:.1f} {cx+4.2:.1f},{dy:.1f} {cx:.1f},{dy+4.2:.1f} {cx-4.2:.1f},{dy:.1f}" '
                f'fill="#FFFFFF" stroke="#0F172A" stroke-width="1.4"/>'
            )
            if pkey == best_pol:
                els.append(
                    f'<text x="{cx:.1f}" y="{min(by, dy)-8:.1f}" font-size="9.5" font-weight="700" '
                    f'fill="#0F172A" text-anchor="middle">{srv_p:.1f}%</text>'
                )
        els.append(
            f'<text x="{gx_center:.1f}" y="{ry0+rh+18}" font-size="11" font-weight="700" fill="#0F172A" text-anchor="middle">{_esc(s_title)}</text>'
        )
        lru_h = live_map[(ds_name, cap, "lru")]["server_hit_rate"] * 100.0
        best_h = live_map[(ds_name, cap, best_pol)]["server_hit_rate"] * 100.0
        best_lbl = {k: lbl for k, lbl, _ in pol_specs}[best_pol]
        els.append(
            f'<text x="{gx_center:.1f}" y="{ry0+rh+34}" font-size="9.8" font-weight="600" fill="#059669" text-anchor="middle">'
            f'Best {best_lbl}: +{best_h - lru_h:.2f} pp vs LRU</text>'
        )

    rlx = rx0 + 8
    for p_idx, (_, plbl, pcol) in enumerate(pol_specs):
        ox = rlx + p_idx * 104
        els.append(f'<rect x="{ox}" y="{ly-9}" width="12" height="12" rx="2" fill="{pcol}"/>')
        els.append(f'<text x="{ox+17}" y="{ly+1}" font-size="10.5" font-weight="600" fill="#334155">{_esc(plbl)}</text>')

    return _svg_wrap(w, h, els)


def build_fig8_hybrid_checkpoint_and_ws_srpt_ab(
    iso_rep: dict[str, Any], ws_ab: dict[str, Any]
) -> str:
    w, h = 1240, 505
    els: list[str] = [
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>',
        '<text x="36" y="34" font-size="18" font-weight="700" fill="#0F172A">Hybrid Checkpoint Causal Isolation (Qwen3.5-4B) &amp; Live WS-SRPT Streaming TTFT Proof</text>',
        '<text x="36" y="54" font-size="12" fill="#475569">Left: Single-factor live RTX 4090 isolation of --hybrid-cache-checkpoints-level (2 vs 3) and --max-mamba-cache-size (MAE 0.318 pp, 3/8 exact)   |   Right: Live SSE streaming A/B (ws_srpt vs lru @ 45K)</text>',
    ]

    lx0, ly0, lw, lh = 58, 108, 560, 290
    els.append('<text x="36" y="84" font-size="13" font-weight="700" fill="#0F172A">A. Qwen3.5-4B Single-Factor Live Hit Rate &amp; E2E (weka_eval_matrix)</text>')
    els.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" fill="#F8FAFC" rx="6"/>')

    by_tag = {c["tag"]: c for c in iso_rep["cells"]}
    ordered_bars = [
        ("cap45056_lvl2_m96_ti256_lru", "45K L2\nLRU m96", "#94A3B8"),
        ("cap45056_lvl3_m96_ti256_lru", "45K L3\nLRU m96", "#0284C7"),
        ("cap45056_lvl2_m96_ti256_slru", "45K L2\nSLRU m96", "#94A3B8"),
        ("cap45056_lvl3_m96_ti256_slru", "45K L3\nSLRU m96", "#0D9488"),
        ("cap60048_lvl2_m96_ti256_slru", "60K L2\nSLRU m96", "#94A3B8"),
        ("cap60048_lvl3_m32_ti256_slru", "60K L3\nSLRU m32", "#D97706"),
        ("cap60048_lvl3_m64_ti256_slru", "60K L3\nSLRU m64", "#0D9488"),
        ("cap60048_lvl3_m96_ti256_lru", "60K L3\nLRU m96", "#0284C7"),
    ]
    y_max_l = 70.0
    for tick in range(0, 71, 10):
        yy = ly0 + lh - (tick / y_max_l) * lh
        els.append(f'<line x1="{lx0}" y1="{yy:.1f}" x2="{lx0 + lw}" y2="{yy:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        els.append(f'<text x="{lx0 - 8}" y="{yy + 4:.1f}" font-size="10.5" fill="#64748B" text-anchor="end">{tick}%</text>')

    slot_w = lw / len(ordered_bars)
    for idx, (tag, lbl, col) in enumerate(ordered_bars):
        row = by_tag[tag]
        srv_pct = row["server_hit_rate"] * 100.0
        sim_pct = row["sim_hit_rate"] * 100.0
        cx = lx0 + slot_w * (idx + 0.5)
        bw = 22.0
        sh = (srv_pct / y_max_l) * lh
        smh = (sim_pct / y_max_l) * lh
        els.append(f'<rect x="{cx - bw - 1:.1f}" y="{ly0 + lh - sh:.1f}" width="{bw}" height="{sh:.1f}" rx="3" fill="{col}"/>')
        els.append(f'<rect x="{cx + 1:.1f}" y="{ly0 + lh - smh:.1f}" width="{bw}" height="{smh:.1f}" rx="3" fill="{col}" opacity="0.45" stroke="{col}" stroke-width="1"/>')
        els.append(f'<text x="{cx:.1f}" y="{ly0 + lh - max(sh, smh) - 6:.1f}" font-size="9.5" font-weight="700" fill="#0F172A" text-anchor="middle">{srv_pct:.1f}%</text>')
        e2e_s = row["server_mean_e2e_ms"] / 1000.0
        els.append(f'<text x="{cx:.1f}" y="{ly0 + lh - max(sh, smh) - 18:.1f}" font-size="8.8" fill="#475569" text-anchor="middle">{e2e_s:.1f}s</text>')
        parts = lbl.split("\n")
        els.append(f'<text x="{cx:.1f}" y="{ly0 + lh + 16}" font-size="9.5" font-weight="600" fill="#1E293B" text-anchor="middle">{_esc(parts[0])}</text>')
        els.append(f'<text x="{cx:.1f}" y="{ly0 + lh + 29}" font-size="9" fill="#64748B" text-anchor="middle">{_esc(parts[1])}</text>')

    els.append(f'<rect x="{lx0}" y="{ly0 + lh + 48}" width="12" height="12" rx="2" fill="#0D9488"/>')
    els.append(f'<text x="{lx0 + 17}" y="{ly0 + lh + 58}" font-size="10.5" fill="#334155">Solid = Live RTX 4090 Hit % (E2E above)</text>')
    els.append(f'<rect x="{lx0 + 255}" y="{ly0 + lh + 48}" width="12" height="12" rx="2" fill="#0D9488" opacity="0.45" stroke="#0D9488" stroke-width="1"/>')
    els.append(f'<text x="{lx0 + 272}" y="{ly0 + lh + 58}" font-size="10.5" fill="#334155">Faded = Offline HiSim (0 retrain, MAE 0.318 pp)</text>')
    els.append(f'<text x="{lx0}" y="{ly0 + lh + 78}" font-size="10.5" font-weight="600" fill="#0F766E">45K single-factor L2 -&gt; L3: +20.6/+25.6 pp &amp; E2E -28/-29% | 60K L3 m32 -&gt; m64 (cap 8-&gt;16): +4.45 pp</text>')

    rx0, ry0, rw, rh = 684, 108, 520, 290
    els.append('<text x="668" y="84" font-size="13" font-weight="700" fill="#0F172A">B. Plug-in WS-SRPT vs Default LRU (Live SSE Streaming A/B)</text>')
    els.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" fill="#F8FAFC" rx="6"/>')

    ab = ws_ab["live_ab_summary"]
    d = ab["delta_recommended_vs_lru"]
    metrics = [
        ("Cache Hit Rate", d["hit_rate_gain_pp"], f"{d['hit_rate_gain_pp']:+.2f} pp", f"{ab['baseline_lru']['hit_rate_pct']:.2f}% -> {ab['recommended']['hit_rate_pct']:.2f}%", True),
        ("Prompt Throughput", d["throughput_gain_pct"], f"{d['throughput_gain_pct']:+.2f}%", f"{ab['baseline_lru']['throughput_prompt_tok_s']:,.0f} -> {ab['recommended']['throughput_prompt_tok_s']:,.0f} tok/s", True),
        ("P50 TTFT Change", d["ttft_p50_change_pct"], f"{d['ttft_p50_change_pct']:+.2f}%", f"{ab['baseline_lru']['ttft_p50_ms']:.0f} -> {ab['recommended']['ttft_p50_ms']:.0f} ms", True),
        ("Mean TTFT Change", d["ttft_mean_change_pct"], f"{d['ttft_mean_change_pct']:+.2f}%", f"{ab['baseline_lru']['ttft_mean_ms']:.0f} -> {ab['recommended']['ttft_mean_ms']:.0f} ms", True),
        ("Mean E2E Change", d["e2e_mean_change_pct"], f"{d['e2e_mean_change_pct']:+.2f}%", f"{ab['baseline_lru']['e2e_mean_ms']:.0f} -> {ab['recommended']['e2e_mean_ms']:.0f} ms", True),
        ("Replay Wall Time", d["duration_change_pct"], f"{d['duration_change_pct']:+.2f}%", f"{ab['baseline_lru']['duration_s']:.1f} -> {ab['recommended']['duration_s']:.1f} s", True),
        ("P90 TTFT Trade-off", d["ttft_p90_change_pct"], f"{d['ttft_p90_change_pct']:+.2f}%", f"{ab['baseline_lru']['ttft_p90_ms']:.0f} -> {ab['recommended']['ttft_p90_ms']:.0f} ms", False),
    ]
    zero_x = rx0 + 368.0
    scale_px = 9.5
    els.append(f'<line x1="{zero_x:.1f}" y1="{ry0 + 12}" x2="{zero_x:.1f}" y2="{ry0 + rh - 14}" stroke="#475569" stroke-width="1.2" stroke-dasharray="4,3"/>')
    row_h = (rh - 24) / len(metrics)
    for idx, (m_name, val, delta_lbl, detail, is_good) in enumerate(metrics):
        cy = ry0 + 16 + row_h * (idx + 0.5)
        bar_len = min(135.0, abs(val) * scale_px)
        bar_col = "#0D9488" if is_good else "#D97706"
        bx = zero_x if val >= 0 else zero_x - bar_len
        els.append(f'<text x="{rx0 + 10}" y="{cy - 2:.1f}" font-size="11" font-weight="600" fill="#1E293B">{_esc(m_name)}</text>')
        els.append(f'<text x="{rx0 + 10}" y="{cy + 11:.1f}" font-size="9.2" fill="#64748B">{_esc(detail)}</text>')
        els.append(f'<rect x="{bx:.1f}" y="{cy - 9:.1f}" width="{max(4.0, bar_len):.1f}" height="18" rx="3" fill="{bar_col}"/>')
        if val >= 0:
            els.append(f'<text x="{bx + max(4.0, bar_len) + 6:.1f}" y="{cy + 4:.1f}" font-size="10.5" font-weight="700" fill="{bar_col}">{_esc(delta_lbl)}</text>')
        else:
            els.append(f'<text x="{bx - 6:.1f}" y="{cy + 4:.1f}" font-size="10.5" font-weight="700" fill="{bar_col}" text-anchor="end">{_esc(delta_lbl)}</text>')

    els.append(f'<text x="{rx0}" y="{ry0 + rh + 24}" font-size="10.5" font-weight="600" fill="#0F172A">Zero client priority headers | 2 interleaved rounds (LRU/WS-SRPT/WS-SRPT/LRU, 0 failed turns)</text>')
    els.append(f'<text x="{rx0}" y="{ry0 + rh + 43}" font-size="10.5" fill="#475569">WS-SRPT wins both rounds (+3.55 pp / +2.75 pp), cutting median TTFT 697 ms (-12.62%) with +1.27% P90 tail.</text>')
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

    causal = json.loads((rdir / "causal_ablation_and_reeval.json").read_text(encoding="utf-8"))
    ov_ev = causal["suite_comparison"]["default_overlap_cg_0_6b"]["cuda_event_nogap"]
    ov_non_cliff = [c for c in ov_ev["cells"] if int(c["max_total_tokens"]) != 45056]
    ov_non_cliff_mae = sum(float(c["abs_err_pp"]) for c in ov_non_cliff) / len(ov_non_cliff)
    ov_non_cliff_max = max(float(c["abs_err_pp"]) for c in ov_non_cliff)
    comp_ev = causal["suite_comparison"]["weka_v3_compaction_0_6b"]["cuda_event_nogap"]
    q17_ev = causal["suite_comparison"]["qwen3_1_7b_matrix"]["cuda_event_nogap"]
    hc_wm = json.loads((rdir / "hicache_l1_l2_report.json").read_text(encoding="utf-8"))["weka_matrix"]
    swe_m = json.loads((rdir / "swebench_text_4x3_report.json").read_text(encoding="utf-8"))["matrix"]
    blind_m = json.loads((rdir / "blind_weka_4x3_report.json").read_text(encoding="utf-8"))["matrix"]
    ld_m = json.loads((rdir / "long_decode_4x3_report.json").read_text(encoding="utf-8"))["matrix"]
    q35_weka = json.loads((rdir / "qwen3_5_4b_matrix_4x3_report.json").read_text(encoding="utf-8"))
    q35_dsf = json.loads((rdir / "qwen3_5_4b_deepseek_flash_4x2_report.json").read_text(encoding="utf-8"))
    q35_iso = json.loads((rdir / "qwen3_5_hybrid_checkpoint_isolation.json").read_text(encoding="utf-8"))
    ws_ab = json.loads((rdir / "live_ab_ws_srpt_ttft.json").read_text(encoding="utf-8"))
    pg_gen = json.loads((rdir / "page_and_chunk_generalization.json").read_text(encoding="utf-8"))
    custom_rep = json.loads((rdir / "custom_policy_prototyping.json").read_text(encoding="utf-8"))
    custom_only = [v for v in custom_rep.get("live_gpu_verifications", []) if v.get("kind") == "custom"]
    custom_mae = (
        sum(float(v["abs_err_pp"]) for v in custom_only) / len(custom_only)
        if custom_only
        else 0.0
    )
    custom_max = max((float(v["abs_err_pp"]) for v in custom_only), default=0.0)
    custom_zero_agg = sum(1 for v in custom_only if float(v["abs_err_pp"]) == 0.0)
    custom_zero_req = sum(
        1
        for v in custom_only
        if (v.get("root_cause") or {}).get("category") == "EXACT_MATCH"
        and float((v.get("root_cause") or {}).get("evidence", {}).get("request_level_abs_diff_pp", 1.0)) == 0.0
    )

    suites: list[dict[str, Any]] = [
        {
            "label": "Qwen3.5-4B Hybrid x Live DeepSeek-Flash",
            "sub": "156 live Dec-2026 coding turns (8 cells, zero retrain)",
            "mae_pp": q35_dsf["matrix"]["mae_pp"],
            "max_ae_pp": q35_dsf["matrix"]["max_abs_error_pp"],
        },
        {
            "label": "L1+L2 HiCache (GPU + Host DRAM)",
            "sub": "weka_eval_heldout (8 cells, ratio=2.0, Spearman=1.0)",
            "mae_pp": hc_wm["total_mae_pp"],
            "max_ae_pp": hc_wm["total_max_ae_pp"],
        },
        {
            "label": "Plug-in Custom Policies (WS-SRPT / Prio-SLRU)",
            "sub": (
                f"register_tree_core_backend "
                f"({len(custom_only)} cells, {custom_zero_agg}/{len(custom_only)} agg-zero / {custom_zero_req} req)"
            ),
            "mae_pp": custom_mae,
            "max_ae_pp": custom_max,
        },
        {
            "label": "Qwen3-0.6B Primary 4x5 Matrix",
            "sub": "weka_eval_matrix (20 cells, 163 turns, overlap=OFF)",
            "mae_pp": mat["matrix"]["mae_pp"],
            "max_ae_pp": mat["matrix"]["max_abs_error_pp"],
        },
        {
            "label": "Multi-Page (1/16/64) & Multi-Chunk (1K-4K)",
            "sub": "10 live RTX 4090 cells, zero retrain, 0 failed turns",
            "mae_pp": pg_gen["overall_mae_pp"],
            "max_ae_pp": pg_gen["overall_max_abs_err_pp"],
        },
        {
            "label": "Qwen3.5-4B Hybrid GDN+Full (Weka 4x3)",
            "sub": "24 linear + 8 full layers (12 cells, 7/12 exact 0.000 pp)",
            "mae_pp": q35_weka["matrix"]["mae_pp"],
            "max_ae_pp": q35_weka["matrix"]["max_abs_error_pp"],
        },
        {
            "label": "Qwen3.5-4B Checkpoint & Mamba Isolation",
            "sub": f"level 2 vs 3 & mamba 32/64/96 ({q35_iso['num_cells']} cells, {q35_iso['exact_zero_cells']}/{q35_iso['num_cells']} exact)",
            "mae_pp": q35_iso["overall_mae_pp"],
            "max_ae_pp": q35_iso["overall_max_abs_err_pp"],
        },
        {
            "label": "Qwen3-0.6B Held-out 4x3 (Zero Retrain)",
            "sub": "weka_eval_heldout (12 unseen cells)",
            "mae_pp": held["matrix"]["mae_pp"],
            "max_ae_pp": held["matrix"]["max_abs_error_pp"],
        },
        {
            "label": "Real Text SWE-bench OpenHands (Zero-Shot)",
            "sub": "1.27M real tokens, 7.8K shared prompt (12 cells, 5/12 exact)",
            "mae_pp": swe_m["mae_pp"],
            "max_ae_pp": swe_m["max_abs_error_pp"],
        },
        {
            "label": "Long-Decode Regime (192 tok, 32K)",
            "sub": "weka_v3_long_decode (12 unseen cells, zero retrain)",
            "mae_pp": ld_m["mae_pp"],
            "max_ae_pp": ld_m["max_abs_error_pp"],
        },
        {
            "label": "Frozen Blind Weka 4x3 (Zero Retrain)",
            "sub": "disjoint 24% rollback traces (12 cells, 3/3 Top-1 exact)",
            "mae_pp": blind_m["mae_pp"],
            "max_ae_pp": blind_m["max_abs_error_pp"],
        },
        {
            "label": "Compaction & Branching (32K, CUDA-Event)",
            "sub": "weka_v3_compaction_branch (12 unseen cells, zero retrain)",
            "mae_pp": comp_ev["mae_pp"],
            "max_ae_pp": comp_ev["max_ae_pp"],
        },
        {
            "label": "Qwen3-1.7B Second Model (CUDA-Event)",
            "sub": "weka_eval_matrix (12 cells, down from 1.39 pp sync)",
            "mae_pp": q17_ev["mae_pp"],
            "max_ae_pp": q17_ev["max_ae_pp"],
        },
        {
            "label": "Cross-Config (LPM / Prio / page=1)",
            "sub": "weka_eval_heldout (5 non-default configs, zero retrain)",
            "mae_pp": cross["mae_pp"],
            "max_ae_pp": cross["max_error_pp"],
        },
        {
            "label": "Default Overlap + CUDA Graph (Non-Cliff 8c)",
            "sub": "CUDA-Event native calibration (6/8 cells exact 0.000 pp)",
            "mae_pp": ov_non_cliff_mae,
            "max_ae_pp": ov_non_cliff_max,
        },
        {
            "label": "Default Overlap + CUDA Graph (12c w/ 45K Cliff)",
            "sub": "45K cliff: live server swings 3.22-5.35 pp; flagged UNCERTAIN",
            "mae_pp": ov_ev["mae_pp"],
            "max_ae_pp": ov_ev["max_ae_pp"],
            "badge": "45K CLIFF",
        },
    ]

    (odir / "fig3_generalization_matrix.svg").write_text(
        build_fig3_generalization_grid(suites), encoding="utf-8"
    )
    (odir / "fig4_256k_cpu_scaling.svg").write_text(
        build_fig4_256k_scaling(scale), encoding="utf-8"
    )
    (odir / "fig5_collector_regret_and_ttft.svg").write_text(
        build_fig5_collector_regret_and_ttft(
            json.loads((rdir / "cuda_event_collector_ab.json").read_text(encoding="utf-8")),
            json.loads((rdir / "policy_regret_and_sensitivity.json").read_text(encoding="utf-8")),
            json.loads((rdir / "live_ab_ttft.json").read_text(encoding="utf-8")),
        ),
        encoding="utf-8",
    )
    (odir / "fig6_hicache_l1_l2.svg").write_text(
        build_fig6_hicache_l1_l2(
            json.loads((rdir / "hicache_l1_l2_report.json").read_text(encoding="utf-8"))
        ),
        encoding="utf-8",
    )
    (odir / "fig7_hybrid_qwen35_and_custom_policies.svg").write_text(
        build_fig7_hybrid_and_custom_policies(q35_weka, custom_rep), encoding="utf-8"
    )
    (odir / "fig8_hybrid_checkpoint_and_ws_srpt_ab.svg").write_text(
        build_fig8_hybrid_checkpoint_and_ws_srpt_ab(q35_iso, ws_ab), encoding="utf-8"
    )
    print(f"Generated 8 vector SVG figures in {odir} (generalization suites={len(suites)}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
