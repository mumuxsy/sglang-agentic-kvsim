from __future__ import annotations

import hashlib
import json
import re
import sys
import tokenize
from pathlib import Path
from statistics import fmean

from sglang_agentic_kvsim.presets import (
    BUILTIN_PRESETS,
    BUILTIN_SAMPLES,
    resolve_preset,
    resolve_sample_path,
)
from sglang_agentic_kvsim.trace import load_dataset


def _verify_reports_and_docs(repo: Path, errors: list[str]) -> None:
    rdir = repo / "reports"
    q35_weka = json.loads((rdir / "qwen3_5_4b_matrix_4x3_report.json").read_text(encoding="utf-8"))
    q35_dsf = json.loads((rdir / "qwen3_5_4b_deepseek_flash_4x2_report.json").read_text(encoding="utf-8"))
    q35_iso = json.loads((rdir / "qwen3_5_hybrid_checkpoint_isolation.json").read_text(encoding="utf-8"))
    ws_ab = json.loads((rdir / "live_ab_ws_srpt_ttft.json").read_text(encoding="utf-8"))
    pg = json.loads((rdir / "page_and_chunk_generalization.json").read_text(encoding="utf-8"))
    cp = json.loads((rdir / "custom_policy_prototyping.json").read_text(encoding="utf-8"))

    audit = json.loads((rdir / "fixed_preset_audit.json").read_text(encoding="utf-8"))
    for preset, declared in audit["by_preset"].items():
        cells = [c for s in audit["suites"] if s["preset"] == preset for c in s["cells"]]
        cell_errors = [abs(c["sim_hit_pct"] - c["server_hit_pct"][0]) for c in cells]
        if (
            len(cell_errors) != declared["num_cells"]
            or abs(fmean(cell_errors) - declared["mae_pp"]) > 1e-9
            or abs(max(cell_errors) - declared["max_ae_pp"]) > 1e-9
            or sum(e <= 1.0 for e in cell_errors) != declared["cells_within_1pp"]
        ):
            errors.append(f"fixed_preset_audit summary does not match its cells for {preset}")

    iso_cells = q35_iso.get("cells", [])
    iso_mae = fmean(float(c["abs_err_pp"]) for c in iso_cells)
    if (
        len(iso_cells) != 8
        or abs(iso_mae - float(q35_iso["overall_mae_pp"])) > 1e-4
        or not q35_iso.get("passes_gate")
        or int(q35_iso.get("total_failed_turns", -1)) != 0
    ):
        errors.append("qwen3_5_hybrid_checkpoint_isolation failed count/MAE/gate/failed check")
    iso_by_tag = {str(c["tag"]): c for c in iso_cells}
    lru45_gain = (
        float(iso_by_tag["cap45056_lvl3_m96_ti256_lru"]["server_hit_rate"])
        - float(iso_by_tag["cap45056_lvl2_m96_ti256_lru"]["server_hit_rate"])
    ) * 100.0
    slru45_gain = (
        float(iso_by_tag["cap45056_lvl3_m96_ti256_slru"]["server_hit_rate"])
        - float(iso_by_tag["cap45056_lvl2_m96_ti256_slru"]["server_hit_rate"])
    ) * 100.0
    if abs(lru45_gain - 25.5758) > 0.02 or abs(slru45_gain - 20.5619) > 0.02:
        errors.append(
            f"qwen3_5_hybrid_checkpoint_isolation 45K single-factor L2->L3 drift: lru={lru45_gain:.4f}, slru={slru45_gain:.4f}"
        )

    ws_agg = ws_ab["live_ab_summary"]
    ws_delta = ws_agg["delta_recommended_vs_lru"]
    ws_runs = ws_ab.get("runs", {})
    raw_lru_hit = fmean(float(r["hit_rate_pct"]) for r in ws_runs.get("lru", []))
    raw_ws_hit = fmean(float(r["hit_rate_pct"]) for r in ws_runs.get("ws_srpt", []))
    raw_lru_wall = fmean(float(r["wall_including_boot_s"]) for r in ws_runs.get("lru", []))
    raw_ws_wall = fmean(float(r["wall_including_boot_s"]) for r in ws_runs.get("ws_srpt", []))
    expected_2pol_s = raw_lru_wall + raw_ws_wall
    expected_speedup = expected_2pol_s / float(ws_ab["offline_recommendation"]["cpu_wall_time_s"])
    if (
        abs((raw_ws_hit - raw_lru_hit) - float(ws_delta["hit_rate_gain_pp"])) > 1e-4
        or abs(expected_2pol_s - float(ws_agg.get("measured_2policy_gpu_ab_s", -1.0))) > 1e-3
        or abs(expected_speedup - float(ws_agg.get("decision_speedup_vs_2policy_gpu_ab", -1.0))) > 1e-3
        or "estimated_4policy_gpu_sweep_s" in ws_agg
        or "decision_speedup_vs_gpu_sweep" in ws_agg
    ):
        errors.append("live_ab_ws_srpt_ttft raw 4-run average or 2-policy speedup mismatch")
    if ws_delta["hit_rate_gain_pp"] <= 2.5 or ws_delta["ttft_p50_change_pct"] >= -10.0:
        errors.append(f"Unexpected ws_srpt streaming A/B delta: {ws_delta}")

    ws_md = (rdir / "live_ab_ws_srpt_ttft.md").read_text(encoding="utf-8")
    if "12.30x" not in ws_md or "24.6x" in ws_md:
        errors.append("live_ab_ws_srpt_ttft.md speedup wording mismatch (expected 12.30x, not 24.6x)")

    for patch_name in (
        "01_bench_serving_agentic_trace.patch",
        "02_hisim_closed_loop_dispatcher.patch",
        "03_hisim_async_cuda_event_collector.patch",
        "04_hisim_hybrid_mamba_pool_sizing.patch",
    ):
        if not (repo / "upstream_prs" / patch_name).is_file():
            errors.append(f"Missing upstream patch file: upstream_prs/{patch_name}")

    pg_cells = pg.get("cells", [])
    seen_pg: set[tuple[int, int, str, int]] = set()
    for c in pg_cells:
        ckey = (int(c["page_size"]), int(c["chunked_prefill_size"]), str(c["policy"]), int(c["max_total_tokens"]))
        if ckey in seen_pg:
            errors.append(f"Duplicate page/chunk cell key: {ckey}")
        seen_pg.add(ckey)
    pg_mae = fmean(float(c["abs_err_pp"]) for c in pg_cells)
    if abs(pg_mae - float(pg["overall_mae_pp"])) > 1e-4:
        errors.append(f"page_and_chunk_generalization MAE mismatch: computed {pg_mae:.6f} vs {pg['overall_mae_pp']}")
    if not pg.get("passes_gate") or not pg.get("all_integrity_ok") or int(pg.get("total_failed_turns", -1)) != 0:
        errors.append("page_and_chunk_generalization failed gate/integrity/failed_turns check")

    live_ver = cp.get("live_gpu_verifications", [])
    custom_only = [v for v in live_ver if v.get("kind") == "custom"]
    if len(custom_only) != 12:
        errors.append(f"Expected 12 custom live GPU verifications, got {len(custom_only)}")
    for v in live_ver:
        if v.get("server_mean_ttft_ms") == 0.0 or v.get("server_p95_ttft_ms") == 0.0:
            errors.append(f"Non-streaming custom policy row reports 0.0 TTFT instead of null: {v['dataset_name']}@{v['capacity']} {v['policy']}")

    custom_mae = fmean(float(v["abs_err_pp"]) for v in custom_only)
    custom_zero_agg = sum(1 for v in custom_only if float(v["abs_err_pp"]) == 0.0)
    custom_zero_req = sum(
        1
        for v in custom_only
        if (v.get("root_cause") or {}).get("category") == "EXACT_MATCH"
        and float((v.get("root_cause") or {}).get("evidence", {}).get("request_level_abs_diff_pp", 1.0)) == 0.0
    )
    if custom_zero_agg != 4 or custom_zero_req != 2:
        errors.append(f"Unexpected custom zero counts: agg={custom_zero_agg}, per_req={custom_zero_req}")

    m45 = {
        v["policy"]: v
        for v in live_ver
        if v.get("dataset_name") == "weka_eval_matrix" and int(v.get("capacity", 0)) == 45056
    }
    ws_gain_pp = (m45["ws_srpt"]["server_hit_rate"] - m45["lru"]["server_hit_rate"]) * 100.0
    ws_e2e_delta = m45["ws_srpt"]["server_mean_e2e_ms"] - m45["lru"]["server_mean_e2e_ms"]
    if abs(ws_gain_pp - 2.508155) > 0.01 or abs(ws_e2e_delta - (-189.52)) > 0.2:
        errors.append(f"WS-SRPT live delta drift: gain={ws_gain_pp:.4f} pp, e2e={ws_e2e_delta:.2f} ms")

    readme = (repo / "README.md").read_text(encoding="utf-8")
    readme_en = (repo / "README_EN.md").read_text(encoding="utf-8")
    tech = (repo / "docs/TECHNICAL_REPORT.md").read_text(encoding="utf-8")
    data_readme = (repo / "data/README.md").read_text(encoding="utf-8")
    studio_app = (repo / "studio/app.py").read_text(encoding="utf-8")
    fig3 = (repo / "docs/figures/fig3_generalization_matrix.svg").read_text(encoding="utf-8")

    expected_tokens = [
        ("README.md", readme, f"{q35_weka['matrix']['mae_pp']:.4f}"),
        ("README.md", readme, f"{q35_dsf['matrix']['mae_pp']:.4f}"),
        ("README.md", readme, f"{q35_iso['overall_mae_pp']:.4f}"),
        ("README.md", readme, f"{pg['overall_mae_pp']:.4f}"),
        ("README.md", readme, f"{custom_mae:.4f}"),
        ("README.md", readme, "+2.51 pp"),
        ("README.md", readme, "+3.15 pp"),
        ("README.md", readme, "4/12"),
        ("README.md", readme, "236"),
        ("README.md", readme, "197"),
        ("README.md", readme, "+20.56"),
        ("README.md", readme, "+25.58"),
        ("README_EN.md", readme_en, "236"),
        ("README_EN.md", readme_en, "197"),
        ("README_EN.md", readme_en, "+20.56"),
        ("README_EN.md", readme_en, "+25.58"),
        ("README_EN.md", readme_en, "+1.27%"),
        ("README_EN.md", readme_en, f"{q35_iso['overall_mae_pp']:.4f}"),
        ("README_EN.md", readme_en, "+3.15 pp"),
        ("docs/TECHNICAL_REPORT.md", tech, "+2.51 pp"),
        ("docs/TECHNICAL_REPORT.md", tech, "+3.15 pp"),
        ("docs/TECHNICAL_REPORT.md", tech, "+20.56"),
        ("docs/TECHNICAL_REPORT.md", tech, "+25.58"),
        ("docs/TECHNICAL_REPORT.md", tech, f"{q35_iso['overall_mae_pp']:.4f}"),
        ("docs/TECHNICAL_REPORT.md", tech, "4/12"),
        ("data/README.md", data_readme, "127,051"),
        ("studio/app.py", studio_app, "236 Live Records / 197 Matrix Cells"),
        ("docs/figures/fig3_generalization_matrix.svg", fig3, "4/12 agg-zero / 2 req"),
        ("docs/figures/fig3_generalization_matrix.svg", fig3, "level 2 vs 3"),
    ]
    for declared in audit["by_preset"].values():
        row = f"**{declared['mae_pp']:.4f}** | {declared['max_ae_pp']:.4f} | {declared['cells_within_1pp']}/{declared['num_cells']}"
        expected_tokens += [("README.md", readme, row), ("README_EN.md", readme_en, row)]
    for declared in audit["overall_by_eager_preset"].values():
        expected_tokens += [
            (fname, content, f"{declared['mae_pp']:.4f} pp")
            for fname, content in (
                ("README.md", readme),
                ("README_EN.md", readme_en),
                ("docs/TECHNICAL_REPORT.md", tech),
            )
        ]
    for fname, content, token in expected_tokens:
        if token not in content:
            errors.append(f"Expected verified metric {token!r} missing from {fname}")

    stale_patterns = [
        (
            "README.md",
            readme,
            [
                "5/12 格零误差",
                "+2.50 pp",
                "10.89–11.58",
                "不到 650 KB",
                "累计 224 项",
                "189 个策略",
                "64 以上趋于饱和",
                "24.6x",
                "7.2747",
            ],
        ),
        (
            "docs/TECHNICAL_REPORT.md",
            tech,
            ["+2.50 pp", "5/12 格零误差", "64 以上趋于饱和", "24.6x"],
        ),
        ("data/README.md", data_readme, ["131,176"]),
        ("studio/app.py", studio_app, ["164 Live Records", "129 Matrix Cells", "224 Live Records", "189 Matrix Cells", "+2.50 pp"]),
        ("docs/figures/fig3_generalization_matrix.svg", fig3, ["register_tree_core_backend (12 cells, 5/12 exact)"]),
    ]
    for fname, content, forbidden_list in stale_patterns:
        for bad in forbidden_list:
            if bad in content:
                errors.append(f"Stale metric/text {bad!r} found in {fname}")


def main() -> int:
    repo = Path(__file__).resolve().parents[1]
    outer_datasets = repo.parent / "datasets"
    errors: list[str] = []

    for p in sorted(repo.rglob("*.py")):
        if any(x in p.parts for x in (".git", "__pycache__", ".ruff_cache", ".pytest_cache")):
            continue
        with p.open("rb") as f:
            for tok in tokenize.tokenize(f.readline):
                if tok.type == tokenize.COMMENT:
                    errors.append(f"Comment found in {p.relative_to(repo)}:{tok.start[0]}")
                    break

    local_path_pat = re.compile(r"(?<![.\w])/(?:home|Users)/[A-Za-z0-9_.-]+|(?<![.\w])/data/[^\s\"']*[\u4e00-\u9fff]")
    secret_pat = re.compile(r"sk-cp-[A-Za-z0-9_-]{12,}|sk-[A-Za-z0-9_-]{28,}")
    for p in sorted(repo.rglob("*")):
        if not p.is_file() or any(x in p.parts for x in (".git", "__pycache__", ".ruff_cache", ".pytest_cache")):
            continue
        if p.suffix in {".gz", ".png", ".whl", ".pyc"} or p.name == "verify_release_manifest.py":
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if local_path_pat.search(txt):
            errors.append(f"Local path leak in {p.relative_to(repo)}")
        if secret_pat.search(txt):
            errors.append(f"Potential API secret leak in {p.relative_to(repo)}")

    for md_rel in ("README.md", "README_EN.md", "docs/TECHNICAL_REPORT.md", "data/README.md", "upstream_prs/PATCH_VERIFICATION.md"):
        md_path = repo / md_rel
        txt = md_path.read_text(encoding="utf-8")
        for m in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", txt):
            href = m.group(1).strip()
            if href.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target = (md_path.parent / href.split("#", 1)[0]).resolve()
            if not target.exists():
                errors.append(f"Broken relative link in {md_rel}: {href}")

    for name in BUILTIN_PRESETS:
        resolved = resolve_preset(name)
        art = resolved["predictor_artifact"]
        if art is not None:
            src_cfg = repo / "configs" / Path(art).name
            if not src_cfg.is_file() or Path(art).read_bytes() != src_cfg.read_bytes():
                errors.append(f"Bundled profile mismatch for preset {name}: {Path(art).name}")

    for uri in BUILTIN_SAMPLES:
        path = Path(resolve_sample_path(uri))
        ds = load_dataset(path)
        if "swebench" in uri and ds.metadata.license != "CC-BY-4.0":
            errors.append(f"{uri} top-level license is {ds.metadata.license!r}, expected 'CC-BY-4.0'")
        if "deepseek" in uri and ds.metadata.license != "Apache-2.0":
            errors.append(f"{uri} top-level license is {ds.metadata.license!r}, expected 'Apache-2.0'")

    manifest = json.loads((repo / "reports/dataset_manifest.json").read_text(encoding="utf-8"))
    for section in ("splits", "samples"):
        sec = manifest.get(section)
        if not isinstance(sec, dict):
            continue
        for key, entry in sec.items():
            if not isinstance(entry, dict) or not entry.get("sha256"):
                continue
            fname = Path(entry.get("path", "")).name
            declared_lic = entry.get("license")
            found_any = False
            for candidate in (
                outer_datasets / fname,
                repo / "data/sample" / fname,
                repo / "src/sglang_agentic_kvsim/assets/sample" / fname,
            ):
                if candidate.is_file():
                    found_any = True
                    actual = hashlib.sha256(candidate.read_bytes()).hexdigest()
                    if actual != entry["sha256"]:
                        errors.append(f"Manifest SHA-256 mismatch for {section}.{key} ({candidate})")
                    if declared_lic:
                        ds = load_dataset(candidate)
                        if ds.metadata.license != declared_lic:
                            errors.append(
                                f"{candidate} top-level license is {ds.metadata.license!r}, expected {declared_lic!r}"
                            )
            if section == "samples" and not found_any:
                errors.append(f"Bundled sample missing for manifest entry {section}.{key}: {fname}")
            if section == "splits" and outer_datasets.is_dir() and not found_any:
                errors.append(f"Outer split missing for manifest entry {section}.{key}: {fname}")

    _verify_reports_and_docs(repo, errors)

    if errors:
        print("RELEASE VERIFICATION FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print("RELEASE VERIFICATION PASSED (0 errors).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
