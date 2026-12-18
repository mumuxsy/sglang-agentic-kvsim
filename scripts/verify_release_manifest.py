from __future__ import annotations

import hashlib
import json
import re
import sys
import tokenize
from pathlib import Path

from sglang_agentic_kvsim.presets import (
    BUILTIN_PRESETS,
    BUILTIN_SAMPLES,
    resolve_preset,
    resolve_sample_path,
)
from sglang_agentic_kvsim.trace import load_dataset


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
    for p in sorted(repo.rglob("*")):
        if not p.is_file() or any(x in p.parts for x in (".git", "__pycache__", ".ruff_cache", ".pytest_cache")):
            continue
        if p.suffix in {".gz", ".png", ".whl", ".pyc"} or p.name == "verify_release_manifest.py":
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if local_path_pat.search(txt):
            errors.append(f"Local path leak in {p.relative_to(repo)}")

    for md_rel in ("README.md", "docs/TECHNICAL_REPORT.md", "data/README.md", "upstream_prs/PATCH_VERIFICATION.md"):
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

    manifest = json.loads((repo / "reports/dataset_manifest.json").read_text(encoding="utf-8"))
    for section in ("splits", "samples"):
        sec = manifest.get(section)
        if not isinstance(sec, dict):
            continue
        for key, entry in sec.items():
            if not isinstance(entry, dict) or not entry.get("sha256"):
                continue
            fname = Path(entry.get("path", "")).name
            for candidate in (
                outer_datasets / fname,
                repo / "data/sample" / fname,
                repo / "src/sglang_agentic_kvsim/assets/sample" / fname,
            ):
                if candidate.is_file():
                    actual = hashlib.sha256(candidate.read_bytes()).hexdigest()
                    if actual != entry["sha256"]:
                        errors.append(f"Manifest SHA-256 mismatch for {section}.{key} ({candidate.name})")
                    if "swebench" in key:
                        ds = load_dataset(candidate)
                        if ds.metadata.license != "CC-BY-4.0":
                            errors.append(f"{candidate.name} top-level license is {ds.metadata.license!r}")
                    break

    if errors:
        print("RELEASE VERIFICATION FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1
    print("RELEASE VERIFICATION PASSED (0 errors).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
