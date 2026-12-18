from __future__ import annotations

import shlex
from html import escape
from pathlib import Path
from typing import Any

from .mrc import MrcCapacityPoint, ShardsMrcResult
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
    w, h = 920, 344
    ml, mr, mt, mb = 78, 36, 36, 54
    pw, ph = w - ml - mr, h - mt - mb
    x_pad = pw * 0.06 if len(caps) > 1 else 0.0
    inner_w = pw - 2.0 * x_pad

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
        return ml + x_pad + (idx / (len(caps) - 1)) * inner_w

    def _y(val: float) -> float:
        return mt + ph * (1.0 - (val - y_min) / max(y_max - y_min, 1e-6))

    els: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Cache Hit Rate vs KV Capacity">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#FFFFFF"/>',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1"/>',
    ]
    for step in range(6):
        yv = y_min + (y_max - y_min) * step / 5.0
        yy = _y(yv)
        els.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{w - mr}" y2="{yy:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        els.append(
            f'<text x="{ml - 10}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" fill="#64748B">{yv:.0f}%</text>'
        )
    els.append(
        f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" '
        f'fill="#475569" transform="rotate(-90 18 {mt + ph / 2:.1f})">Cache Hit Rate (%)</text>'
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


def _build_launch_cmd(
    model_name: str,
    best_row: Any | None,
    launch_context: dict[str, Any] | None,
) -> str:
    ctx = launch_context or {}
    model_ref = _sanitize_model_ref(
        str(ctx.get("model_path") or model_name),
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
    return "\n".join(cmd_lines)


def _copy_pre_block(code_text: str, block_id: str) -> str:
    return (
        "<div class='code-box'>"
        f"<button type='button' class='copy-btn' data-target='{block_id}' onclick='copyCmd(this)'>Copy</button>"
        f"<pre id='{block_id}'>{escape(code_text)}</pre>"
        "</div>"
    )


_COPY_SCRIPT = (
    "<script>"
    "function copyCmd(btn){"
    "var el=document.getElementById(btn.getAttribute('data-target'));"
    "if(!el)return;"
    "var txt=el.textContent||'';"
    "function flash(label){btn.textContent=label;setTimeout(function(){btn.textContent='Copy';},1600);}"
    "function fallback(){"
    "var ta=document.createElement('textarea');"
    "ta.value=txt;ta.style.position='fixed';ta.style.opacity='0';"
    "document.body.appendChild(ta);ta.select();"
    "var ok=false;try{ok=document.execCommand('copy');}catch(e){}"
    "document.body.removeChild(ta);"
    "if(!ok&&window.getSelection){var s=window.getSelection();s.removeAllRanges();s.selectAllChildren(el);}"
    "flash(ok?'Copied':'Press Ctrl+C');"
    "}"
    "if(navigator.clipboard&&navigator.clipboard.writeText){"
    "navigator.clipboard.writeText(txt).then(function(){flash('Copied');},fallback);"
    "}else{fallback();}"
    "}"
    "</script>"
)


def render_recommendation_html(
    report: RecommendationReport,
    *,
    launch_context: dict[str, Any] | None = None,
) -> str:
    confident_n = sum(1 for r in report.by_capacity if r.status == "CONFIDENT")
    uncertain_n = len(report.by_capacity) - confident_n
    best_row = max(report.by_capacity, key=lambda r: r.recommended_hit_rate_pct, default=None)
    launch_cmd = _build_launch_cmd(report.model_name, best_row, launch_context)

    cap_rows_html: list[str] = []
    for r in report.by_capacity:
        badge_cls = "badge-ok" if r.status == "CONFIDENT" else "badge-warn"
        cands = ", ".join(r.gpu_verify_candidates) if r.gpu_verify_candidates else "None needed"
        reason_text = "; ".join(r.reasons) if r.reasons else "Stable across timing perturbations"
        cap_rows_html.append(
            "<tr>"
            f"<td class='num-left'><code>{r.max_total_tokens:,}</code></td>"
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
                f"<td class='num-left'>&ge; {p.target_hit_rate_pct:.1f}%</td>"
                "<td colspan='3' class='note'>Not reached within swept capacities (increase max_total_tokens or enable L2 HiCache)</td>"
                "</tr>"
            )
        else:
            plan_rows_html.append(
                "<tr>"
                f"<td class='num-left'>&ge; {p.target_hit_rate_pct:.1f}%</td>"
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
  td.num, th.num {{ text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }}
  td.num-left, th.num-left {{ text-align: left; white-space: nowrap; font-variant-numeric: tabular-nums; }}
  td.note {{ color: var(--muted); font-size: 12.5px; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }}
  .badge-ok {{ display: inline-block; padding: 2px 8px; border-radius: 999px; background: var(--ok-bg); color: #115E59; font-weight: 600; font-size: 11.5px; }}
  .badge-warn {{ display: inline-block; padding: 2px 8px; border-radius: 999px; background: var(--amber-bg); color: var(--amber); font-weight: 600; font-size: 11.5px; }}
  .code-box {{ position: relative; }}
  .copy-btn {{
    position: absolute; top: 10px; right: 10px; padding: 4px 10px; border-radius: 6px;
    border: 1px solid #334155; background: #1E293B; color: #E2E8F0; font-size: 11.5px;
    font-weight: 600; cursor: pointer;
  }}
  .copy-btn:hover {{ background: #334155; }}
  pre {{
    margin: 0; padding: 14px 68px 14px 16px; background: #0F172A; color: #E2E8F0;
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
          <th class="num-left">KV Slots</th>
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
          <th class="num-left">Target Hit Rate</th>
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
    {_copy_pre_block(launch_cmd, "rec-launch-cmd")}
  </section>

  <footer>Generated offline by sglang-agentic-kvsim (zero external CDN assets).</footer>
</div>
{_COPY_SCRIPT}
</body>
</html>
"""


def _svg_mrc_chart(exact_points: list[MrcCapacityPoint], shards: ShardsMrcResult) -> str:
    if not exact_points:
        return "<p class='empty'>No capacity points available.</p>"
    w, h = 920, 330
    ml, mr, mt, mb = 78, 36, 36, 54
    pw, ph = w - ml - mr, h - mt - mb
    x_pad = pw * 0.06 if len(exact_points) > 1 else 0.0
    inner_w = pw - 2.0 * x_pad

    ex_vals = [p.hit_rate * 100.0 for p in exact_points]
    sh_vals = [p.hit_rate * 100.0 for p in shards.points]
    all_vals = ex_vals + sh_vals
    raw_lo = max(0.0, min(all_vals, default=0.0) - 5.0)
    raw_hi = min(100.0, max(all_vals, default=100.0) + 6.0)
    y_min = max(0.0, (int(raw_lo) // 5) * 5)
    y_max = min(100.0, ((int(raw_hi) + 4) // 5) * 5)
    if y_max - y_min < 15.0:
        y_min = max(0.0, y_min - 5.0)
        y_max = min(100.0, y_max + 5.0)

    n = len(exact_points)

    def _x(idx: int) -> float:
        if n == 1:
            return ml + pw * 0.5
        return ml + x_pad + (idx / (n - 1)) * inner_w

    def _y(val: float) -> float:
        return mt + ph * (1.0 - (val - y_min) / max(y_max - y_min, 1e-6))

    els: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Working-Set Cache Hit Rate Curve">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#FFFFFF"/>',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#F8FAFC" stroke="#E2E8F0" stroke-width="1"/>',
    ]
    for step in range(6):
        yv = y_min + (y_max - y_min) * step / 5.0
        yy = _y(yv)
        els.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{w - mr}" y2="{yy:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        els.append(
            f'<text x="{ml - 10}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" fill="#64748B">{yv:.0f}%</text>'
        )

    els.append(
        f'<text x="18" y="{mt + ph / 2:.1f}" text-anchor="middle" font-size="11.5" font-weight="600" '
        f'fill="#475569" transform="rotate(-90 18 {mt + ph / 2:.1f})">Cache Hit Rate (%)</text>'
    )

    for idx, pt in enumerate(exact_points):
        xx = _x(idx)
        cap_label = f"{pt.max_total_tokens:,}"
        els.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{mt + ph}" stroke="#E2E8F0" stroke-dasharray="3,3" stroke-width="1"/>')
        els.append(
            f'<text x="{xx:.1f}" y="{mt + ph + 20}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">{escape(cap_label)}</text>'
        )

    ex_pts = " ".join(f"{_x(i):.1f},{_y(v):.1f}" for i, v in enumerate(ex_vals))
    sh_pts = " ".join(f"{_x(i):.1f},{_y(v):.1f}" for i, v in enumerate(sh_vals))
    els.append(f'<polyline fill="none" stroke="#0D9488" stroke-width="2.6" points="{ex_pts}"/>')
    els.append(f'<polyline fill="none" stroke="#D97706" stroke-width="2.2" stroke-dasharray="6,4" points="{sh_pts}"/>')

    for idx, (ev, sv) in enumerate(zip(ex_vals, sh_vals, strict=True)):
        xx = _x(idx)
        ey = _y(ev)
        sy = _y(sv)
        els.append(f'<circle cx="{xx:.1f}" cy="{ey:.1f}" r="4.6" fill="#0D9488" stroke="#FFFFFF" stroke-width="1.5"/>')
        els.append(f'<circle cx="{xx:.1f}" cy="{sy:.1f}" r="3.6" fill="#D97706" stroke="#FFFFFF" stroke-width="1.2"/>')
        els.append(
            f'<text x="{xx:.1f}" y="{min(ey, sy) - 11:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="#0F172A">{ev:.1f}%</text>'
        )

    max_delta = max((abs(s - e) for e, s in zip(ex_vals, sh_vals, strict=True)), default=0.0)
    els.append(f'<line x1="{ml}" y1="16" x2="{ml + 20}" y2="16" stroke="#0D9488" stroke-width="2.6"/>')
    els.append(f'<text x="{ml + 26}" y="20" font-size="11.5" font-weight="600" fill="#1E293B">Exact LRU Hit Rate</text>')
    els.append(f'<line x1="{ml + 168}" y1="16" x2="{ml + 188}" y2="16" stroke="#D97706" stroke-width="2.2" stroke-dasharray="6,4"/>')
    els.append(
        f'<text x="{ml + 194}" y="20" font-size="11.5" font-weight="600" fill="#1E293B">'
        f'SHARDS ({shards.sampling_rate * 100:.0f}% sample, max |delta| {max_delta:.2f} pp)</text>'
    )
    els.append(
        f'<text x="{ml + pw / 2:.1f}" y="{h - 6}" text-anchor="middle" font-size="11.5" fill="#64748B">'
        f'KV Cache Capacity (max_total_tokens, page_size=16)</text>'
    )
    els.append("</svg>")
    return "\n".join(els)


def render_demo_html(
    dataset_name: str,
    stats: dict[str, Any],
    exact_points: list[MrcCapacityPoint],
    shards: ShardsMrcResult,
    *,
    dataset_ref: str | None = None,
    preset_name: str | None = None,
    recommendation: RecommendationReport | None = None,
    launch_context: dict[str, Any] | None = None,
) -> str:
    mrc_rows: list[str] = []
    for ex, sh in zip(exact_points, shards.points, strict=True):
        delta = (sh.hit_rate - ex.hit_rate) * 100.0
        mrc_rows.append(
            "<tr>"
            f"<td class='num-left'>{ex.max_total_tokens:,}</td>"
            f"<td class='num'><strong>{ex.hit_rate * 100:.2f}%</strong></td>"
            f"<td class='num'>{sh.hit_rate * 100:.2f}%</td>"
            f"<td class='num'>{delta:+.2f} pp</td>"
            "</tr>"
        )

    isl = stats.get("isl") or {}
    osl = stats.get("osl") or {}
    think = stats.get("think_time_s") or {}
    anatomy_rows = [
        f"<tr><td>Prompt Length (tokens)</td><td class='num'>{isl.get('p50', 0):,.0f}</td><td class='num'>{isl.get('p90', 0):,.0f}</td><td class='num'>{isl.get('p99', 0):,.0f}</td></tr>",
        f"<tr><td>Output Length (tokens)</td><td class='num'>{osl.get('p50', 0):,.0f}</td><td class='num'>{osl.get('p90', 0):,.0f}</td><td class='num'>{osl.get('p99', 0):,.0f}</td></tr>",
        f"<tr><td>Inter-Turn Think Time (s)</td><td class='num'>{think.get('p50', 0):.3f}</td><td class='num'>{think.get('p90', 0):.3f}</td><td class='num'>{think.get('p99', 0):.3f}</td></tr>",
    ]

    strict_append_pct = stats.get("strict_append_ratio", 0.0) * 100.0
    mode_label = "Closed-Loop HiSim Preview" if recommendation is not None else "Zero-GPU Offline Preview"
    safe_dataset_arg = _sanitize_model_ref(dataset_ref or "sample:weka-mini", None)
    hisim_section = ""
    if recommendation is not None:
        rec_rows: list[str] = []
        for r in recommendation.by_capacity:
            badge_cls = "badge-ok" if r.status == "CONFIDENT" else "badge-warn"
            rec_rows.append(
                "<tr>"
                f"<td class='num-left'>{r.max_total_tokens:,}</td>"
                f"<td><strong>{escape(r.recommended_policy.upper())}</strong></td>"
                f"<td class='num'>{r.recommended_hit_rate_pct:.2f}%</td>"
                f"<td class='num'>{r.gain_over_lru_pp:+.2f} pp</td>"
                f"<td><span class='{badge_cls}'>{escape(r.status)}</span></td>"
                "</tr>"
            )
        best_row = max(recommendation.by_capacity, key=lambda r: r.recommended_hit_rate_pct, default=None)
        launch_cmd = _build_launch_cmd(recommendation.model_name, best_row, launch_context)
        hisim_section = (
            "<section>"
            f"<h2>Closed-Loop HiSim Policy Recommendation ({escape(recommendation.model_name)})</h2>"
            "<table><thead><tr>"
            "<th class='num-left'>KV Slots</th><th>Recommended</th><th class='num'>Predicted Hit</th>"
            "<th class='num'>vs LRU</th><th>Status</th>"
            "</tr></thead><tbody>"
            + "".join(rec_rows)
            + "</tbody></table>"
            "</section>"
            "<section>"
            "<h2>Suggested SGLang Server Flags (verify <code>--model-path</code> points to weights)</h2>"
            + _copy_pre_block(launch_cmd, "demo-launch-cmd")
            + "</section>"
        )
    else:
        swept_caps = ",".join(str(p.max_total_tokens) for p in exact_points) or "28672,45056,65536"
        chosen_preset = (preset_name or "qwen3-0.6b-rtx4090").strip() or "qwen3-0.6b-rtx4090"
        path_hint = (
            " (replace the redacted <code>/path/to/...</code> placeholder with your local dataset path)"
            if safe_dataset_arg.startswith("/path/to/")
            else ""
        )
        next_cmd = (
            "kvsim recommend \\\n"
            f"  --preset {shlex.quote(chosen_preset)} \\\n"
            f"  --dataset {shlex.quote(safe_dataset_arg)} \\\n"
            f"  --capacities {swept_caps} \\\n"
            "  --html-report kvsim_report.html"
        )
        hisim_section = (
            "<section>"
            "<h2>Next Step: Closed-Loop Multi-Policy Simulation (Requires SGLang HiSim)</h2>"
            "<p class='note'>Serial LRU MRC gives a fast zero-GPU working-set preview. "
            "Install SGLang HiSim to model concurrent prefill/decode batching, eviction policies (LRU/SLRU/TLRU/Priority), "
            f"and timing-cliff sensitivity{path_hint}:</p>"
            + _copy_pre_block(next_cmd, "demo-next-cmd")
            + "</section>"
        )

    chart_svg = _svg_mrc_chart(exact_points, shards)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>KV Cache Quickstart Demo — {escape(dataset_name)}</title>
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
  .stat-v {{ font-size: 18px; font-weight: 700; margin-top: 3px; font-variant-numeric: tabular-nums; }}
  section {{
    background: #FFFFFF; border: 1px solid var(--line); border-radius: 10px;
    padding: 18px 20px; margin-top: 18px;
  }}
  h2 {{ margin: 0 0 12px; font-size: 15px; font-weight: 700; color: var(--ink); }}
  .chart-svg {{ width: 100%; height: auto; display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; }}
  th {{ font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.03em; color: var(--muted); background: #F8FAFC; }}
  td.num, th.num {{ text-align: right; white-space: nowrap; font-variant-numeric: tabular-nums; }}
  td.num-left, th.num-left {{ text-align: left; white-space: nowrap; font-variant-numeric: tabular-nums; }}
  p.note {{ margin: 0 0 12px; color: var(--muted); font-size: 13px; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }}
  .badge-ok {{ display: inline-block; padding: 2px 8px; border-radius: 999px; background: var(--ok-bg); color: #115E59; font-weight: 600; font-size: 11.5px; }}
  .badge-warn {{ display: inline-block; padding: 2px 8px; border-radius: 999px; background: var(--amber-bg); color: var(--amber); font-weight: 600; font-size: 11.5px; }}
  .code-box {{ position: relative; }}
  .copy-btn {{
    position: absolute; top: 10px; right: 10px; padding: 4px 10px; border-radius: 6px;
    border: 1px solid #334155; background: #1E293B; color: #E2E8F0; font-size: 11.5px;
    font-weight: 600; cursor: pointer;
  }}
  .copy-btn:hover {{ background: #334155; }}
  pre {{
    margin: 0; padding: 14px 68px 14px 16px; background: #0F172A; color: #E2E8F0;
    border-radius: 8px; overflow-x: auto; font-size: 12.5px; line-height: 1.5;
  }}
  footer {{ margin-top: 18px; text-align: center; font-size: 12px; color: var(--muted); }}
  @media (max-width: 720px) {{ .strip {{ grid-template-columns: repeat(2, 1fr); }} }}
  @media print {{ body {{ background: #FFF; padding: 0; }} section, header {{ break-inside: avoid; }} .copy-btn {{ display: none; }} }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>SGLang Agentic KV Cache Quickstart Report</h1>
    <div class="meta">Dataset: {escape(dataset_name)} &middot; {escape(mode_label)}</div>
  </header>

  <div class="strip">
    <div class="stat">
      <div class="stat-k">Sessions (Main / Sub)</div>
      <div class="stat-v">{stats['num_sessions']} ({stats['num_main_sessions']} / {stats['num_subagent_sessions']})</div>
    </div>
    <div class="stat">
      <div class="stat-k">Total Turns</div>
      <div class="stat-v">{stats['total_turns']:,}</div>
    </div>
    <div class="stat">
      <div class="stat-k">Prompt Tokens</div>
      <div class="stat-v">{stats['total_input_tokens']:,}</div>
    </div>
    <div class="stat">
      <div class="stat-k">Strict Append Turns</div>
      <div class="stat-v">{strict_append_pct:.1f}%</div>
    </div>
  </div>

  <section>
    <h2>Zero-GPU Working-Set Hit-Rate Curve (Exact LRU vs SHARDS)</h2>
    {chart_svg}
  </section>

  <section>
    <h2>Working-Set Hit-Rate Table (Exact LRU vs SHARDS)</h2>
    <table>
      <thead>
        <tr>
          <th class="num-left">KV Slots</th>
          <th class="num">Exact LRU Hit</th>
          <th class="num">SHARDS Hit</th>
          <th class="num">Sampling Delta</th>
        </tr>
      </thead>
      <tbody>
        {''.join(mrc_rows)}
      </tbody>
    </table>
  </section>

  <section>
    <h2>Agentic Trace Anatomy (Strict Append {stats['strict_append_ratio'] * 100:.1f}% &middot; Partial Branch {stats['partial_branch_ratio'] * 100:.1f}% &middot; Length Rollback {stats['length_rollback_ratio'] * 100:.1f}%, non-exclusive)</h2>
    <table>
      <thead>
        <tr>
          <th>Distribution Metric</th>
          <th class="num">P50</th>
          <th class="num">P90</th>
          <th class="num">P99</th>
        </tr>
      </thead>
      <tbody>
        {''.join(anatomy_rows)}
      </tbody>
    </table>
  </section>

  {hisim_section}

  <footer>Generated offline by sglang-agentic-kvsim (zero external CDN assets).</footer>
</div>
{_COPY_SCRIPT}
</body>
</html>
"""
