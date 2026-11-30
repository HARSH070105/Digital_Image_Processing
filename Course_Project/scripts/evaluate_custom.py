#!/usr/bin/env python3
"""Evaluate any custom image or multispectral cube (Grayscale, RGB, or C-band .tif/.npz/.mat/.png/.jpg).

Usage examples:
  1. Drop images (.png/.jpg/.tif/.bmp/.npz/.mat) into data/custom/ and run:
       .venv/bin/python scripts/evaluate_custom.py
  2. Or pass explicit paths (supports RGB, Grayscale, or Multispectral cubes!):
       .venv/bin/python scripts/evaluate_custom.py --images data/color/lena_color.png --spectral klt --snr 4.0
       .venv/bin/python scripts/evaluate_custom.py --images data/multispectral/indian_pines_8band.npz --spectral klt --snr 4.0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from jscc.io_utils import IMAGE_EXTENSIONS, ImageCube, load_image_cube
from jscc.pipeline import JSCCTransceiver


METHODS_TO_COMPARE = [
    ("jscc_uep_rcpc", "Proposed JSCC-UEP (RCPC)"),
    ("jscc_uep_ldpc", "Proposed JSCC-UEP (LDPC)"),
    ("separation_waterfilling", "Water-filling + SPIHT"),
    ("eep_monolithic_spiht", "EEP SPIHT (Rc=1/2)"),
    ("unprotected_jpeg_scan", "Unprotected JPEG (Scan)"),
]


def save_visual_comparison(
    cube: ImageCube,
    results: List,
    out_path: Path,
    case_label: str,
    snr_db: float,
    bpp: float,
) -> None:
    n_panels = 1 + len(results)
    cols = 3
    rows = (n_panels + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.4 * rows), dpi=160)
    axes_flat = np.asarray(axes).ravel()

    h, w, c = cube.shape_hwc
    orig_vis = cube.to_rgb_preview()
    cmap = "gray" if c == 1 else None
    axes_flat[0].imshow(orig_vis, cmap=cmap, vmin=0 if c == 1 else None, vmax=255 if c == 1 else None)
    axes_flat[0].set_title(f"Original: {cube.name}\n({h}x{w}x{c}, {cube.modality})", fontsize=9.8, fontweight="bold")
    axes_flat[0].axis("off")

    for i, (label, res) in enumerate(results, start=1):
        ax = axes_flat[i]
        vis = cube.to_rgb_preview(res.reconstructed)
        ax.imshow(vis, cmap=cmap, vmin=0 if c == 1 else None, vmax=255 if c == 1 else None)
        psnr = res.metrics["psnr_db"]
        ssim = res.metrics["ssim"]
        sam_str = f" | SAM: {res.metrics['sam_deg']:.2f}°" if c > 1 else ""
        ax.set_title(f"{label}\nPSNR: {psnr:.2f} dB | SSIM: {ssim:.4f}{sam_str}", fontsize=9.2)
        ax.axis("off")

    for j in range(n_panels, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle(
        f"Custom Evaluation — {cube.name} ({cube.modality}) | {case_label} | SNR={snr_db:.1f} dB | Budget={bpp:.2f} bpp/band",
        fontsize=11.5,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate custom Grayscale, RGB, or Multispectral images.")
    parser.add_argument("--images", nargs="*", help="Optional explicit image/cube file paths.")
    parser.add_argument("--case", default="case_a", choices=["case_a", "case_b"], help="OFDM channel case.")
    parser.add_argument("--snr", type=float, default=4.0, help="Average channel SNR in dB.")
    parser.add_argument("--bpp", type=float, default=0.5, help="Channel budget in bits per pixel per band.")
    parser.add_argument("--wavelet", default="cdf97", choices=["cdf97", "legall53"], help="2D-DWT wavelet.")
    parser.add_argument("--spectral", default="auto", choices=["auto", "klt", "ycbcr", "independent"], help="Spectral decorrelation mode.")
    parser.add_argument("--resize", type=int, default=None, help="Optional square resize (default: native resolution).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for channel realization.")
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "results" / "custom"), help="Output directory.")
    args = parser.parse_args()

    image_paths: List[Path] = []
    if args.images:
        for p in args.images:
            path = Path(p).expanduser().resolve()
            if not path.exists():
                raise FileNotFoundError(f"Image not found: {path}")
            image_paths.append(path)
    else:
        custom_dir = PROJECT_ROOT / "data" / "custom"
        if custom_dir.exists():
            image_paths = [
                p for p in sorted(custom_dir.iterdir())
                if p.suffix.lower() in IMAGE_EXTENSIONS and not p.name.startswith(".") and p.name != "README.md"
            ]
        if not image_paths:
            print(
                f"No images found in {custom_dir}. Running demo on data/color/lena_color.png.\n"
                "Drop .png/.jpg/.tif/.bmp/.npz/.mat files into data/custom/ or pass --images <path>."
            )
            image_paths = [PROJECT_ROOT / "data" / "color" / "lena_color.png"]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target_sz = (args.resize, args.resize) if args.resize else None

    txrx = JSCCTransceiver(wavelet=args.wavelet, levels=5, n_subcarriers=64)
    profile = txrx.channel.sample_profile(args.case, avg_snr_db=args.snr, seed=args.seed)

    all_rows = []
    for img_path in image_paths:
        cube = load_image_cube(img_path, target_size=target_sz)
        artifacts = txrx.prepare_image_artifacts(
            cube.data, max_bpp=max(1.5, args.bpp * 2.0), spectral_mode=args.spectral
        )

        vis_items = []
        for method_id, method_label in METHODS_TO_COMPARE:
            res = txrx.evaluate_once(
                method=method_id,
                image=cube.data,
                image_name=cube.name,
                profile=profile,
                target_bpp=args.bpp,
                seed=args.seed + 100,
                artifacts=artifacts,
                spectral_mode=args.spectral,
            )
            vis_items.append((method_label, res))
            row = {
                "image": cube.name,
                "modality": cube.modality,
                "shape": f"{cube.shape_hwc[0]}x{cube.shape_hwc[1]}x{cube.shape_hwc[2]}",
                "method": method_id,
                "method_label": method_label,
                "spectral_mode": res.spectral_mode,
                "wavelet": res.wavelet,
                "channel_case": res.channel_case,
                "avg_snr_db": res.avg_snr_db,
                "target_bpp_per_band": res.target_bpp,
                "actual_channel_bpp_per_band": round(res.actual_channel_bpp, 4),
                "psnr_db": round(res.metrics["psnr_db"], 3),
                "ssim": round(res.metrics["ssim"], 4),
                "sam_deg": round(res.metrics["sam_deg"], 3),
                "ergas": round(res.metrics["ergas"], 3),
                "catastrophic_failure": int(res.metrics["catastrophic_failure"]),
            }
            all_rows.append(row)

            if method_id == "jscc_uep_rcpc" and res.allocation is not None:
                alloc_dump = {
                    "image": cube.name,
                    "shape_hwc": list(cube.shape_hwc),
                    "spectral_mode": res.spectral_mode,
                    "channel_case": res.channel_case,
                    "avg_snr_db": args.snr,
                    "lambda_star": res.allocation.lambda_star,
                    "expected_psnr_db": res.allocation.expected_psnr_db,
                    "tiers": [
                        {
                            "tier": a.tier_name,
                            "source_bits": a.source_bits,
                            "fec_rate": a.fec_rate_label,
                            "channel_bits": a.channel_bits,
                            "n_subcarriers": int(len(a.subcarriers)),
                            "eff_snr_db": round(a.effective_snr_db, 2),
                            "delta_d_mse": round(a.delta_d_mse, 3),
                        }
                        for a in res.allocation.tier_allocations
                    ],
                }
                (out_dir / f"{cube.name}_uep_allocation.json").write_text(json.dumps(alloc_dump, indent=2) + "\n")

        vis_path = out_dir / f"{cube.name}_comparison_{args.case}_snr{int(args.snr)}.png"
        save_visual_comparison(cube, vis_items, vis_path, profile.case_name, args.snr, args.bpp)
        print(f"Saved visual comparison: {vis_path.relative_to(PROJECT_ROOT)}")

    df = pd.DataFrame(all_rows)
    csv_path = out_dir / "custom_metrics.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved metrics table: {csv_path.relative_to(PROJECT_ROOT)}")
    print(df[["image", "shape", "method_label", "psnr_db", "ssim", "sam_deg", "actual_channel_bpp_per_band"]].to_string(index=False))


if __name__ == "__main__":
    main()
