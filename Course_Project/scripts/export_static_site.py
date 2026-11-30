#!/usr/bin/env python3
"""Export a self-contained static web/static/data/ bundle for GitHub Pages hosting."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "web"))

import server  # noqa: E402


def main() -> None:
    static_dir = PROJECT_ROOT / "web" / "static"
    out_dir = static_dir / "data"
    previews_dir = out_dir / "previews"
    presets_dir = out_dir / "presets"
    figures_dir = out_dir / "figures"
    visuals_dir = out_dir / "visuals"

    for d in (previews_dir, presets_dir, figures_dir, visuals_dir):
        d.mkdir(parents=True, exist_ok=True)

    overview = server.STATE.get_overview_payload()
    master = server.STATE.get_master_table_payload()

    # Copy tested dataset files + previews
    exported_previews = 0
    exported_presets = 0
    for p in overview.get("presets", []):
        name = p["name"]
        src_path = PROJECT_ROOT / p["path"]
        if src_path.is_file():
            dst_name = src_path.name
            shutil.copy2(src_path, presets_dir / dst_name)
            p["file_bytes"] = int(src_path.stat().st_size)
            p["static_path"] = f"data/presets/{dst_name}"
            exported_presets += 1
        png = server.STATE.get_preview_png(name)
        if png is not None:
            (previews_dir / f"{name}.png").write_bytes(png)
            exported_previews += 1

    # Copy cataloged figures & visual grids
    for f in overview.get("figures", []):
        src = PROJECT_ROOT / "results" / "figures" / f["file"]
        if src.is_file():
            shutil.copy2(src, figures_dir / f["file"])
            f["static_path"] = f"data/figures/{f['file']}"

    for v in overview.get("visuals", []):
        src = PROJECT_ROOT / "results" / "visuals" / v["file"]
        if src.is_file():
            shutil.copy2(src, visuals_dir / v["file"])
            v["static_path"] = f"data/visuals/{v['file']}"

    # Copy compiled report anonymously as report.pdf
    pdf_src = PROJECT_ROOT / "documentation" / "Final_Report_2023112004_DIP_JSSC.pdf"
    if pdf_src.is_file():
        shutil.copy2(pdf_src, out_dir / "report.pdf")

    # Bundle src/jscc/*.py + browser_engine.py into one single JSON so Pyodide never hits path 404s
    src_bundle: dict[str, str] = {}
    jscc_pkg_dir = PROJECT_ROOT / "src" / "jscc"
    for py_file in sorted(jscc_pkg_dir.glob("*.py")):
        src_bundle[f"jscc/{py_file.name}"] = py_file.read_text(encoding="utf-8")
    engine_file = static_dir / "browser_engine.py"
    if engine_file.is_file():
        src_bundle["browser_engine.py"] = engine_file.read_text(encoding="utf-8")

    (out_dir / "jscc_bundle.json").write_text(json.dumps(src_bundle), encoding="utf-8")
    (out_dir / "overview.json").write_text(json.dumps(overview, separators=(",", ":")), encoding="utf-8")
    (out_dir / "master_table.json").write_text(json.dumps(master, separators=(",", ":")), encoding="utf-8")

    print(
        f"Exported self-contained static bundle to {out_dir}: "
        f"{exported_presets} presets, {exported_previews} previews, "
        f"{len(overview['figures'])} figures, {len(overview['visuals'])} visuals, "
        f"{len(src_bundle)} python modules in jscc_bundle.json."
    )


if __name__ == "__main__":
    main()
