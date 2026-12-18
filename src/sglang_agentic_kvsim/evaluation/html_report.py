from __future__ import annotations

import shlex
from html import escape
from pathlib import Path
from typing import Any

from .recommender import RecommendationReport

_POLICY_COLORS = {
    "lru": "#0284C7",
    "slru": "#0D9488",
    "tlru": "#D97706",
    "priority": "#7C3AED",
}


def _svg_hit_rate_chart(report: RecommendationReport) -> str:
    caps = [c.max_total_tokens for c in report.by_capacity]
    if not caps:
        return "<p class='empty'>No capacity points available.</p>"
    policies = [p.policy for p in report.by_capacity[0].policies]
    w, h = 920, 340
    ml, mr, mt, mb = 66, 28, 34, 54
    pw, ph = w - ml - mr, h - mt - mb

    all_vals: list[float] = []
    for cap_rec in report.by_capacity:
        for p in cap_rec.policies:
            all_vals.extend(p.hit_rates_by_scale_pct.values())
            all_vals.append(p.nominal_hit_rate_pct)
    raw_lo = max(0.0, min(all_vals, default=0.0) - 4.0)
    raw_hi = min(100.0, max(all_vals, default=100.0) + 5.0)
    y_min = max(0.0, (int(raw_lo) // 5) * 5)
    y_max = min(100.0, ((int(raw_hi) + 4) // 5) * 5)
    if y_max - y_min < 15.0:
        y_min = max(0.0, y_min - 5.0)
        y_max = min(100.0, y_max + 5.0)

    def _x(idx: int) -> float:
        if len(caps) == 1:
            return ml + pw * 0.5
        return ml + (idx / (len(caps) - 1)) * pw

    def _y(val: float) -> float:
        return mt + ph * (1.0 - (val - y_min) / max(y_max - y_min, 1e-6))

    els: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Cache Hit Rate vs KV Capacity">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#FFFFFF"/>',
    ]
    for step in range(6):
        yv = y_min + (y_max - y_min) * step / 5.0
        yy = _y(yv)
        els.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{w - mr}" y2="{yy:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        els.append(
            f'<text x="{ml - 10}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" fill="#64748B">{yv:.0f}%</text>'
        )

    for idx, cap in enumerate(caps):
        xx = _x(idx)
        cap_rec = report.by_capacity[idx]
        if cap_rec.status == "UNCERTAIN":
            bx0 = max(float(ml), xx - 16.0)
            bx1 = min(float(w - mr), xx + 16.0)
            els.append(
                f'<rect x="{bx0:.1f}" y="{mt}" width="{bx1 - bx0:.1f}" height="{ph}" fill="#FEF3C7" opacity="0.65"/>'
            )
        els.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + ph}" stroke="#F1F5F9" stroke-width="1"/>')
        els.append(
            f'<text x="{xx:.1f}" y="{h - 24}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">{cap:,}</text>'
        )

    for pol in policies:
        color = _POLICY_COLORS.get(pol, "#475569")
        pts_nom: list[tuple[float, float]] = []
        pts_hi: list[tuple[float, float]] = []
        pts_lo: list[tuple[float, float]] = []
        for idx, cap_rec in enumerate(report.by_capacity):
            pcell = next((p for p in cap_rec.policies if p.policy == pol), None)
            if pcell is None:
                continue
            xx = _x(idx)
            vals = list(pcell.hit_rates_by_scale_pct.values()) or [pcell.nominal_hit_rate_pct]
            pts_nom.append((xx, _y(pcell.nominal_hit_rate_pct)))
            pts_hi.append((xx, _y(max(vals))))
            pts_lo.append((xx, _y(min(vals))))

        if len(pts_hi) >= 2:
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts_hi + list(reversed(pts_lo)))
            els.append(f'<polygon points="{poly}" fill="{color}" opacity="0.12"/>')
        if len(pts_nom) >= 2:
            d = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts_nom)
            els.append(f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="2.4"/>')
        for idx, (xx, yy) in enumerate(pts_nom):
            is_win = report.by_capacity[idx].recommended_policy == pol
            r = 5.5 if is_win else 3.8
            stroke = "#0F172A" if is_win else "#FFFFFF"
            sw = 1.6 if is_win else 1.2
            els.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="{r}" fill="{color}" stroke="{stroke}" stroke-width="{sw}"/>')

    lx = ml
    for pol in policies:
        color = _POLICY_COLORS.get(pol, "#475569")
        els.append(f'<rect x="{lx}" y="10" width="12" height="12" rx="2" fill="{color}"/>')
        els.append(f'<text x="{lx + 17}" y="20" font-size="11.5" font-weight="600" fill="#1E293B">{escape(pol.upper())}</text>')
        lx += 92
    els.append(
        f'<rect x="{lx}" y="10" width="12" height="12" rx="2" fill="#FEF3C7" stroke="#D97706" stroke-width="1"/>'
    )
    els.append(
        f'<text x="{lx + 17}" y="20" font-size="11" fill="#64748B">UNCERTAIN (timing-sensitive cliff)</text>'
    )
    els.append(
        f'<text x="{ml + pw / 2:.1f}" y="{h - 5}" text-anchor="middle" font-size="11.5" fill="#64748B">KV Cache Capacity (max_total_tokens)</text>'
    )
    els.append("</svg>")
    return "\n".join(els)


def _sanitize_model_ref(raw_model: str, public_model_id: str | None) -> str:
    if public_model_id:
        return public_model_id
    text = raw_model.strip()
    if not text:
        return "/path/to/model"
    if text.startswith("/") or "\\" in text or Path(text).is_absolute():
        return f"/path/to/{Path(text).name or 'model'}"
    return text


def render_recommendation_html(
    report: RecommendationReport,
    *,
    launch_context: dict[str, Any] | None = None,
) -> str:
    ctx = launch_context or {}
    confident_n = sum(1 for r in report.by_capacity if r.status == "CONFIDENT")
    uncertain_n = len(report.by_capacity) - confident_n
    best_row = max(report.by_capacity, key=lambda r: r.recommended_hit_rate_pct, default=None)

    model_ref = _sanitize_model_ref(
        str(ctx.get("model_path") or report.model_name),
        ctx.get("public_model_id"),
    )
    cmd_lines = [
        "python -m sglang.launch_server \\",
        f"  --model-path {shlex.quote(model_ref)} \\",
    ]
    if best_row is not None:
        cmd_lines.append(f"  --max-total-tokens {best_row.max_total_tokens} \\")
        cmd_lines.append(f"  --radix-eviction-policy {shlex.quote(best_row.recommended_policy)} \\")
        if best_row.recommended_policy == "slru":
            cmd_lines.append("  --radix-eviction-policy-config '{\"protected_threshold\": 2}' \\")
        elif best_row.recommended_policy == "tlru":
            cmd_lines.append(
                "  --radix-eviction-policy-config '{\"threshold\": 6144, \"next_prompt_estimate\": 1024}' \\"
            )
    if ctx.get("chunked_prefill_size"):
        cmd_lines.append(f"  --chunked-prefill-size {int(ctx['chunked_prefill_size'])} \\")
    if ctx.get("max_running_requests"):
        cmd_lines.append(f"  --max-running-requests {int(ctx['max_running_requests'])} \\")
    if ctx.get("max_mamba_cache_size"):
        cmd_lines.append(f"  --max-mamba-cache-size {int(ctx['max_mamba_cache_size'])} \\")
    if ctx.get("mamba_ssm_dtype"):
        cmd_lines.append(f"  --mamba-ssm-dtype {shlex.quote(str(ctx['mamba_ssm_dtype']))} \\")
    if ctx.get("hybrid_cache_checkpoints_level"):
        cmd_lines.append(
            f"  --hybrid-cache-checkpoints-level {int(ctx['hybrid_cache_checkpoints_level'])} \\"
        )
    cmd_lines.append(f"  --page-size {int(ctx.get('page_size', 16))}")
    launch_cmd = "\n".join(cmd_lines)

    cap_rows_html: list[str] = []
    for r in report.by_capacity:
        badge_cls = "badge-ok" if r.status == "CONFIDENT" else "badge-warn"
        cands = ", ".join(r.gpu_verify_candidates) if r.gpu_verify_candidates else "None needed"
        reason_text = "; ".join(r.reasons) if r.reasons else "Stable across timing perturbations"
        cap_rows_html.append(
            "<tr>"
            f"<td class='num'><code>{r.max_total_tokens:,}</code></td>"
            f"<td><strong>{escape(r.recommended_policy.upper())}</strong></td>"
            f"<td class='num'>{r.recommended_hit_rate_pct:.2f}%</td>"
            f"<td class='num'>{r.gain_over_lru_pp:+.2f} pp</td>"
            f"<td class='num'>{r.max_policy_swing_pp:.2f} pp</td>"
            f"<td><span class='{badge_cls}'>{escape(r.status)}</span></td>"
            f"<td><code>{escape(cands)}</code></td>"
            f"<td class='note'>{escape(reason_text)}</td>"
            "</tr>"
        )

    plan_rows_html: list[str] = []
    for p in report.target_plans:
        if p.min_tokens is None:
            plan_rows_html.append(
                "<tr>"
                f"<td class='num'>&ge; {p.target_hit_rate_pct:.1f}%</td>"
                "<td colspan='3' class='note'>Not reached within swept capacities (increase max_total_tokens or enable L2 HiCache)</td>"
                "</tr>"
            )
        else:
            plan_rows_html.append(
                "<tr>"
                f"<td class='num'>&ge; {p.target_hit_rate_pct:.1f}%</td>"
                f"<td class='num'><code>{p.min_tokens:,}</code></td>"
                f"<td><strong>{escape((p.policy or '').upper())}</strong></td>"
                f"<td class='num'>{p.predicted_hit_rate_pct:.2f}% ({escape(p.status or '')})</td>"
                "</tr>"
            )

    scales_str = ", ".join(f"{s:.2f}x" for s in report.perturbation_scales)
    chart_svg = _svg_hit_rate_chart(report)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>KV Cache Policy &amp; Capacity Report — {escape(report.dataset_name)}</title>
<style>
  :root {{
    --ink: #0F172A; --muted: #475569; --line: #E2E8F0; --bg: #F8FAFC;
    --teal: #0D9488; --amber: #B45309; --amber-bg: #FEF3C7; --ok-bg: #CCFBF1;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 28px 24px 48px; background: var(--bg); color: var(--ink);
    font: 14px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
  }}
  .wrap {{ max-width: 1020px; margin: 0 auto; }}
  header {{
    background: #0F172A; color: #F8FAFC; padding: 20px 24px; border-radius: 10px;
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 12px;
  }}
  header h1 {{ margin: 0; font-size: 19px; font-weight: 700; letter-spacing: -0.01em; }}
  header .meta {{ font-size: 12.5px; color: #CBD5E1; }}
  .strip {{
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 1px;
    background: var(--line); border: 1px solid var(--line); border-radius: 8px;
    overflow: hidden; margin-top: 16px;
  }}
  .stat {{ background: #FFFFFF; padding: 13px 16px; }}
  .stat-k {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); }}
  .stat-v {{ font-size: 18px; font-weight: 700; margin-top: 3px; }}
  section {{
    background: #FFFFFF; border: 1px solid var(--line); border-radius: 10px;
    padding: 18px 20px; margin-top: 18px;
  }}
  h2 {{ margin: 0 0 12px; font-size: 15px; font-weight: 700; color: var(--ink); }}
  .chart-svg {{ width: 100%; height: auto; display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; }}
  th {{ font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.03em; color: var(--muted); background: #F8FAFC; }}
  td.num, th.num {{ text-align: right; white-space: nowrap; }}
  td.note {{ color: var(--muted); font-size: 12.5px; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }}
  .badge-ok {{ display: inline-block; padding: 2px 8px; border-radius: 999px; background: var(--ok-bg); color: #115E59; font-weight: 600; font-size: 11.5px; }}
  .badge-warn {{ display: inline-block; padding: 2px 8px; border-radius: 999px; background: var(--amber-bg); color: var(--amber); font-weight: 600; font-size: 11.5px; }}
  pre {{
    margin: 0; padding: 14px 16px; background: #0F172A; color: #E2E8F0;
    border-radius: 8px; overflow-x: auto; font-size: 12.5px; line-height: 1.5;
  }}
  footer {{ margin-top: 18px; text-align: center; font-size: 12px; color: var(--muted); }}
  @media (max-width: 720px) {{ .strip {{ grid-template-columns: repeat(2, 1fr); }} }}
  @media print {{ body {{ background: #FFF; padding: 0; }} section, header {{ break-inside: avoid; }} }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>SGLang Agentic KV Cache Recommendation Report</h1>
    <div class="meta">Dataset: {escape(report.dataset_name)} &middot; Model: {escape(report.model_name)}</div>
  </header>

  <div class="strip">
    <div class="stat">
      <div class="stat-k">Offline CPU Runs</div>
      <div class="stat-v">{report.total_sim_runs} sims ({report.cpu_wall_time_s:.1f}s)</div>
    </div>
    <div class="stat">
      <div class="stat-k">Perturbation Scales</div>
      <div class="stat-v">{escape(scales_str)}</div>
    </div>
    <div class="stat">
      <div class="stat-k">Confident Capacities</div>
      <div class="stat-v">{confident_n} / {len(report.by_capacity)}</div>
    </div>
    <div class="stat">
      <div class="stat-k">Cliff Warnings</div>
      <div class="stat-v">{uncertain_n} UNCERTAIN</div>
    </div>
  </div>

  <section>
    <h2>Hit Rate vs KV Capacity (Shaded Bands = Timing Perturbation Range)</h2>
    {chart_svg}
  </section>

  <section>
    <h2>Policy Recommendations &amp; Sensitivity Audit</h2>
    <table>
      <thead>
        <tr>
          <th class="num">KV Slots</th>
          <th>Recommended</th>
          <th class="num">Predicted Hit</th>
          <th class="num">vs LRU</th>
          <th class="num">Max Swing</th>
          <th>Status</th>
          <th>GPU Verify Set</th>
          <th>Assessment</th>
        </tr>
      </thead>
      <tbody>
        {''.join(cap_rows_html)}
      </tbody>
    </table>
  </section>

  <section>
    <h2>Target Hit-Rate Capacity Planner</h2>
    <table>
      <thead>
        <tr>
          <th class="num">Target Hit Rate</th>
          <th class="num">Minimum KV Slots</th>
          <th>Policy</th>
          <th class="num">Predicted Hit Rate</th>
        </tr>
      </thead>
      <tbody>
        {''.join(plan_rows_html)}
      </tbody>
    </table>
  </section>

  <section>
    <h2>Suggested SGLang Server Flags (verify <code>--model-path</code> points to weights)</h2>
    <pre>{escape(launch_cmd)}</pre>
  </section>

  <footer>Generated offline by sglang-agentic-kvsim (zero external CDN assets).</footer>
</div>
</body>
</html>
"""
