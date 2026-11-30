#!/usr/bin/env python3
"""Export static JSON metadata and preset previews for GitHub Pages hosting."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "web"))

import server  # noqa: E402


def main() -> None:
    out_dir = PROJECT_ROOT / "web" / "static" / "data"
    previews_dir = out_dir / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)

    overview = server.STATE.get_overview_payload()
    master = server.STATE.get_master_table_payload()

    # Attach exact file byte sizes on presets so static UI knows original file sizes immediately
    for p in overview.get("presets", []):
        p_path = PROJECT_ROOT / p["path"]
        if p_path.exists():
            p["file_bytes"] = int(p_path.stat().st_size)

    (out_dir / "overview.json").write_text(json.dumps(overview, separators=(",", ":")), encoding="utf-8")
    (out_dir / "master_table.json").write_text(json.dumps(master, separators=(",", ":")), encoding="utf-8")

    exported_previews = 0
    for p in overview.get("presets", []):
        name = p["name"]
        png = server.STATE.get_preview_png(name)
        if png is not None:
            (previews_dir / f"{name}.png").write_bytes(png)
            exported_previews += 1

    print(
        f"Exported static assets to {out_dir}: "
        f"overview.json ({len(overview['presets'])} presets, {len(overview['figures'])} figures, {len(overview['visuals'])} visuals), "
        f"master_table.json ({len(master['rows'])} rows), {exported_previews} PNG previews."
    )


if __name__ == "__main__":
    main()
