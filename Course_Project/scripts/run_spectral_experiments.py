#!/usr/bin/env python3
"""Run Color RGB, Multispectral Remote Sensing, and JPEG Header-vs-Scan Error Experiments.

Saves outputs to:
  - results/metrics/rgb_sweep.csv
  - results/metrics/multispectral_sweep.csv
  - results/metrics/jpeg_header_vs_scan.csv
  - results/metrics/spectral_allocations.json
  - results/visuals/compare_rgb_*.png & compare_ms_*.png & compare_jpeg_*.png
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from jscc.io_utils import ImageCube, discover_all_datasets, load_image_cube
from jscc.pipeline import JSCCTransceiver

METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
VISUALS_DIR = PROJECT_ROOT / "results" / "visuals"


def save_cube_visual_grid(
    cube: ImageCube,
    panels: List[tuple],
    out_path: Path,
    title: str,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 9.2), dpi=170)
    axes_flat = axes.ravel()
    c = cube.n_bands
    cmap = "gray" if c == 1 else None

    axes_flat[0].imshow(cube.to_rgb_preview(), cmap=cmap, vmin=0 if c == 1 else None, vmax=255 if c == 1 else None)
    h, w, _ = cube.shape_hwc
    axes_flat[0].set_title(f"Original: {cube.name}\n({h}x{w}x{c}, {cube.modality})", fontsize=10.2, fontweight="bold")
    axes_flat[0].axis("off")

    for i, (label, rec, metrics) in enumerate(panels[:5], start=1):
        ax = axes_flat[i]
        ax.imshow(cube.to_rgb_preview(rec), cmap=cmap, vmin=0 if c == 1 else None, vmax=255 if c == 1 else None)
        sam_txt = f" | SAM: {metrics['sam_deg']:.2f}°" if c > 1 else ""
        ax.set_title(
            f"{label}\nPSNR: {metrics['psnr_db']:.2f} dB | SSIM: {metrics['ssim']:.4f}{sam_txt}",
            fontsize=9.3,
            fontweight="bold" if "Proposed" in label else "normal",
        )
        ax.axis("off")

    fig.suptitle(title, fontsize=12.0, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_jpeg_header_vs_scan_experiment(txrx: JSCCTransceiver, gray_paths: Dict[str, Path]) -> None:
    print("[1/3] Quantifying Unprotected JPEG Raw (Header Crash) vs Header-Safe Scan Corruption...")
    rows: List[Dict[str, object]] = []
    snrs = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    for name in ("lena", "cameraman", "barbara", "peppers"):
        if name not in gray_paths:
            continue
        cube = load_image_cube(gray_paths[name])
        for case in ("case_a", "case_b"):
            for snr in snrs:
                for mc in range(3):
                    prof = txrx.channel.sample_profile(case, avg_snr_db=snr, seed=1000 + mc * 37 + int(snr * 10))
                    for method, lbl in [
                        ("unprotected_jpeg", "Unprotected JPEG (Raw)"),
                        ("unprotected_jpeg_scan", "Unprotected JPEG (Header-Safe Scan)"),
                    ]:
                        res = txrx.evaluate_once(method, cube.data, name, prof, target_bpp=0.5, seed=5000 + mc)
                        rows.append(
                            {
                                "image": name,
                                "channel_case": res.channel_case,
                                "avg_snr_db": snr,
                                "mc_trial": mc,
                                "method": method,
                                "method_label": lbl,
                                "psnr_db": round(res.metrics["psnr_db"], 4),
                                "ssim": round(res.metrics["ssim"], 5),
                                "decode_failed": int(bool(res.extra_info.get("decode_failed", False))),  # type: ignore[union-attr]
                                "catastrophic_failure": int(res.metrics["catastrophic_failure"]),
                            }
                        )
    pd.DataFrame(rows).to_csv(METRICS_DIR / "jpeg_header_vs_scan.csv", index=False)

    # Save visual comparison on Lena at 6 dB Case A showing Gray crash vs MCU streaks vs Proposed
    lena = load_image_cube(gray_paths["lena"])
    arts = txrx.prepare_image_artifacts(lena.data, max_bpp=1.0)
    prof = txrx.channel.sample_profile("case_a", avg_snr_db=6.0, seed=1060)
    panels = []
    for m, lbl in [
        ("jscc_uep_rcpc", "Proposed JSCC-UEP (RCPC)"),
        ("separation_waterfilling", "Water-filling + SPIHT"),
        ("eep_monolithic_spiht", "EEP SPIHT (Rc=1/2)"),
        ("unprotected_jpeg_scan", "JPEG (Header-Safe, Scan Uncoded)"),
        ("unprotected_jpeg", "JPEG (Raw Uncoded -> Header Crash)"),
    ]:
        r = txrx.evaluate_once(m, lena.data, "lena", prof, target_bpp=0.5, seed=5000, artifacts=arts)
        panels.append((lbl, r.reconstructed, r.metrics))
    save_cube_visual_grid(
        lena,
        panels,
        VISUALS_DIR / "compare_jpeg_modes_lena_case_a_snr6.png",
        "Unprotected JPEG Failure Analysis: Header Crash (Gray) vs. Scan Corruption (Lena, Case A, SNR=6 dB)",
    )


def run_rgb_benchmark(txrx: JSCCTransceiver, rgb_paths: Dict[str, Path]) -> None:
    print("[2/3] Running Color RGB (C=3) Spectral Transform & JSCC-UEP Benchmark...")
    cubes = {k: load_image_cube(p) for k, p in rgb_paths.items()}
    snrs = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    cases = ["case_a", "case_b"]
    n_mc = 3

    # Precompute artifacts per spectral mode for each RGB image
    arts_by_mode: Dict[str, Dict[str, dict]] = {"klt": {}, "ycbcr": {}, "independent": {}}
    for sp_mode in arts_by_mode:
        for name, cube in cubes.items():
            arts_by_mode[sp_mode][name] = txrx.prepare_image_artifacts(cube.data, max_bpp=1.2, spectral_mode=sp_mode)

    configs = [
        ("jscc_uep_rcpc", "klt", "JSCC-UEP (KLT + RCPC)"),
        ("jscc_uep_rcpc", "ycbcr", "JSCC-UEP (YCbCr + RCPC)"),
        ("jscc_uep_rcpc", "independent", "JSCC-UEP (Indep. RGB + RCPC)"),
        ("separation_waterfilling", "klt", "Water-filling + SPIHT (KLT)"),
        ("eep_monolithic_spiht", "independent", "EEP SPIHT (Indep. RGB)"),
        ("unprotected_jpeg_scan", "ycbcr_jpeg", "Unprotected JPEG (Scan)"),
        ("unprotected_jpeg", "ycbcr_jpeg", "Unprotected JPEG (Raw)"),
    ]

    rows: List[Dict[str, object]] = []
    pbar = tqdm(total=len(cubes) * len(cases) * len(snrs) * n_mc, desc="RGB Sweep", unit="trial")
    for name, cube in cubes.items():
        for case in cases:
            for snr in snrs:
                for mc in range(n_mc):
                    prof = txrx.channel.sample_profile(case, avg_snr_db=snr, seed=2000 + mc * 41 + int(snr * 10))
                    for method, sp_mode, lbl in configs:
                        arts = arts_by_mode.get(sp_mode, {}).get(name)
                        res = txrx.evaluate_once(
                            method=method,
                            image=cube.data,
                            image_name=name,
                            profile=prof,
                            target_bpp=0.5,
                            seed=6000 + mc,
                            artifacts=arts,
                            spectral_mode=sp_mode if sp_mode in ("klt", "ycbcr", "independent") else "auto",
                        )
                        rows.append(
                            {
                                "image": name,
                                "n_bands": 3,
                                "channel_case": res.channel_case,
                                "avg_snr_db": snr,
                                "mc_trial": mc,
                                "method": method,
                                "spectral_mode": sp_mode,
                                "config_label": lbl,
                                "actual_channel_bpp": round(res.actual_channel_bpp, 5),
                                "psnr_db": round(res.metrics["psnr_db"], 4),
                                "ssim": round(res.metrics["ssim"], 5),
                                "sam_deg": round(res.metrics["sam_deg"], 4),
                                "ergas": round(res.metrics["ergas"], 4),
                                "catastrophic_failure": int(res.metrics["catastrophic_failure"]),
                            }
                        )
                    pbar.update(1)
    pbar.close()
    pd.DataFrame(rows).to_csv(METRICS_DIR / "rgb_sweep.csv", index=False)

    # Save RGB visual comparison grids at SNR = 4 dB Case A
    for name in ("lena_color", "peppers_color", "astronaut_color"):
        if name not in cubes:
            continue
        cube = cubes[name]
        prof = txrx.channel.sample_profile("case_a", avg_snr_db=4.0, seed=2040)
        panels = []
        for method, sp_mode, lbl in [
            ("jscc_uep_rcpc", "klt", "Proposed JSCC-UEP (KLT)"),
            ("jscc_uep_rcpc", "ycbcr", "JSCC-UEP (YCbCr)"),
            ("separation_waterfilling", "klt", "Water-filling + SPIHT"),
            ("eep_monolithic_spiht", "independent", "EEP SPIHT (Indep. RGB)"),
            ("unprotected_jpeg_scan", "ycbcr_jpeg", "Unprotected JPEG (Scan)"),
        ]:
            arts = arts_by_mode.get(sp_mode, {}).get(name)
            r = txrx.evaluate_once(method, cube.data, name, prof, target_bpp=0.5, seed=6000, artifacts=arts)
            panels.append((lbl, r.reconstructed, r.metrics))
        save_cube_visual_grid(
            cube,
            panels,
            VISUALS_DIR / f"compare_rgb_{name}_case_a_snr4.png",
            f"Color RGB Reconstruction ({name}) — Case A Multipath | SNR = 4 dB | 0.50 bpp/band",
        )


def run_multispectral_benchmark(txrx: JSCCTransceiver, ms_paths: Dict[str, Path]) -> None:
    print("[3/3] Running Multispectral (8-band & 16-band Remote Sensing) JSCC-UEP Benchmark...")
    cubes = {k: load_image_cube(p) for k, p in ms_paths.items()}
    snrs = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    cases = ["case_a", "case_b"]
    n_mc = 3

    arts_by_mode: Dict[str, Dict[str, dict]] = {"klt": {}, "independent": {}}
    for sp_mode in arts_by_mode:
        for name, cube in cubes.items():
            arts_by_mode[sp_mode][name] = txrx.prepare_image_artifacts(cube.data, max_bpp=1.2, spectral_mode=sp_mode)

    configs = [
        ("jscc_uep_rcpc", "klt", "Proposed JSCC-UEP (KLT + RCPC)"),
        ("jscc_uep_rcpc", "independent", "JSCC-UEP (Indep. Bands + RCPC)"),
        ("separation_waterfilling", "klt", "Water-filling + SPIHT (KLT)"),
        ("eep_monolithic_spiht", "independent", "EEP SPIHT (Indep. Bands)"),
        ("unprotected_jpeg_scan", "per_band_jpeg", "Unprotected Per-Band JPEG (Scan)"),
        ("unprotected_jpeg", "per_band_jpeg", "Unprotected Per-Band JPEG (Raw)"),
    ]

    rows: List[Dict[str, object]] = []
    alloc_snaps: List[Dict[str, object]] = []
    pbar = tqdm(total=len(cubes) * len(cases) * len(snrs) * n_mc, desc="Multispectral Sweep", unit="trial")

    for name, cube in cubes.items():
        n_b = cube.n_bands
        for case in cases:
            for snr in snrs:
                for mc in range(n_mc):
                    prof = txrx.channel.sample_profile(case, avg_snr_db=snr, seed=3000 + mc * 43 + int(snr * 10))
                    for method, sp_mode, lbl in configs:
                        arts = arts_by_mode.get(sp_mode, {}).get(name)
                        res = txrx.evaluate_once(
                            method=method,
                            image=cube.data,
                            image_name=name,
                            profile=prof,
                            target_bpp=0.5,
                            seed=7000 + mc,
                            artifacts=arts,
                            spectral_mode=sp_mode if sp_mode in ("klt", "independent") else "auto",
                        )
                        rows.append(
                            {
                                "image": name,
                                "n_bands": n_b,
                                "shape": f"{cube.shape_hwc[0]}x{cube.shape_hwc[1]}x{n_b}",
                                "channel_case": res.channel_case,
                                "avg_snr_db": snr,
                                "mc_trial": mc,
                                "method": method,
                                "spectral_mode": sp_mode,
                                "config_label": lbl,
                                "actual_channel_bpp": round(res.actual_channel_bpp, 5),
                                "psnr_db": round(res.metrics["psnr_db"], 4),
                                "ssim": round(res.metrics["ssim"], 5),
                                "sam_deg": round(res.metrics["sam_deg"], 4),
                                "ergas": round(res.metrics["ergas"], 4),
                                "catastrophic_failure": int(res.metrics["catastrophic_failure"]),
                            }
                        )
                        if (
                            name == "pavia_urban_8band"
                            and mc == 0
                            and method == "jscc_uep_rcpc"
                            and sp_mode == "klt"
                            and snr == 4.0
                            and res.allocation is not None
                        ):
                            alloc_snaps.append(
                                {
                                    "image": name,
                                    "channel_case": res.channel_case,
                                    "avg_snr_db": snr,
                                    "actual_psnr_db": round(res.metrics["psnr_db"], 3),
                                    "actual_sam_deg": round(res.metrics["sam_deg"], 3),
                                    "top_10_tiers": [
                                        {
                                            "tier": a.tier_name,
                                            "source_bits": a.source_bits,
                                            "fec_rate": a.fec_rate_label,
                                            "eff_snr_db": round(a.effective_snr_db, 2),
                                            "delta_d_mse": round(a.delta_d_mse, 3),
                                        }
                                        for a in res.allocation.tier_allocations[:10]
                                    ],
                                }
                            )
                    pbar.update(1)
    pbar.close()

    pd.DataFrame(rows).to_csv(METRICS_DIR / "multispectral_sweep.csv", index=False)
    (METRICS_DIR / "spectral_allocations.json").write_text(json.dumps(alloc_snaps, indent=2) + "\n")

    # False-color RGB visual comparison grids at 4 dB Case A
    for name in cubes:
        cube = cubes[name]
        prof = txrx.channel.sample_profile("case_a", avg_snr_db=4.0, seed=3040)
        panels = []
        for method, sp_mode, lbl in [
            ("jscc_uep_rcpc", "klt", "Proposed JSCC-UEP (KLT)"),
            ("jscc_uep_rcpc", "independent", "JSCC-UEP (Indep. Bands)"),
            ("separation_waterfilling", "klt", "Water-filling + SPIHT"),
            ("eep_monolithic_spiht", "independent", "EEP SPIHT (Indep. Bands)"),
            ("unprotected_jpeg_scan", "per_band_jpeg", "Unprotected JPEG (Scan)"),
        ]:
            arts = arts_by_mode.get(sp_mode, {}).get(name)
            r = txrx.evaluate_once(method, cube.data, name, prof, target_bpp=0.5, seed=7000, artifacts=arts)
            panels.append((lbl, r.reconstructed, r.metrics))
        save_cube_visual_grid(
            cube,
            panels,
            VISUALS_DIR / f"compare_ms_{name}_case_a_snr4.png",
            f"Multispectral False-Color Reconstruction ({name}, {cube.n_bands} bands) — Case A | SNR=4 dB | 0.50 bpp/band",
        )


def main() -> None:
    t0 = time.time()
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    VISUALS_DIR.mkdir(parents=True, exist_ok=True)

    groups = discover_all_datasets(PROJECT_ROOT / "data")
    txrx = JSCCTransceiver(wavelet="cdf97", levels=5, n_subcarriers=64)

    run_jpeg_header_vs_scan_experiment(txrx, groups["grayscale"])
    run_rgb_benchmark(txrx, groups["rgb"])
    run_multispectral_benchmark(txrx, groups["multispectral"])
    print(f"\nAll spectral & JPEG analyses finished in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
