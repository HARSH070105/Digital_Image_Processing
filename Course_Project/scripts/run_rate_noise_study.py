#!/usr/bin/env python3
"""Holistic Rate vs. Increasing Noise, FEC Selection, and Post-FEC Compression Study.

Generates:
  - results/metrics/rate_vs_noise_grayscale.csv
  - results/metrics/fec_tier_rate_schedule.csv
  - results/metrics/compression_mechanism_study.csv
  - results/metrics/rate_vs_noise_multispectral.csv
  - results/visuals/compare_compression_post_fec_lena_snr4.png
"""

from __future__ import annotations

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

from jscc.baselines import encode_jpeg_to_budget
from jscc.io_utils import discover_all_datasets, load_grayscale_image, load_image_cube
from jscc.metrics import compute_image_metrics
from jscc.pipeline import JSCCTransceiver

METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
VISUALS_DIR = PROJECT_ROOT / "results" / "visuals"

METHOD_LABELS = {
    "jscc_uep_rcpc": "Proposed JSCC-UEP (RCPC)",
    "jscc_uep_ldpc": "Proposed JSCC-UEP (LDPC)",
    "separation_waterfilling": "Water-filling + SPIHT",
    "eep_monolithic_spiht": "EEP SPIHT (Rc=1/2)",
    "coded_jpeg_rcpc": "Coded JPEG (Rc=1/2 RCPC)",
    "raw_pcm_rcpc": "Raw Uncompressed PCM (Rc=1/2 RCPC)",
    "unprotected_jpeg": "Unprotected JPEG (Rc=1)",
}


def run_grayscale_rate_vs_noise(txrx: JSCCTransceiver, images: Dict[str, np.ndarray]) -> None:
    print("[1/4] Running 2D Grayscale Rate x Increasing Noise sweep (Case A Urban Multipath)...")
    subset_names = [k for k in ("lena", "cameraman", "barbara", "peppers") if k in images]
    budgets = [0.25, 0.50, 0.75, 1.00, 1.25]
    snrs = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    methods = [
        "jscc_uep_rcpc",
        "jscc_uep_ldpc",
        "separation_waterfilling",
        "eep_monolithic_spiht",
        "coded_jpeg_rcpc",
        "raw_pcm_rcpc",
        "unprotected_jpeg",
    ]
    n_mc = 3

    arts_cache = {k: txrx.prepare_image_artifacts(images[k], max_bpp=1.5) for k in subset_names}

    rows: List[Dict[str, object]] = []
    sched_rows: List[Dict[str, object]] = []

    pbar = tqdm(
        total=len(subset_names) * len(budgets) * len(snrs) * n_mc,
        desc="Rate x Noise (Gray)",
        unit="trial",
    )
    for img_name in subset_names:
        img = images[img_name]
        arts = arts_cache[img_name]
        for bpp in budgets:
            for snr in snrs:
                for mc in range(n_mc):
                    prof = txrx.channel.sample_profile(
                        "case_a", avg_snr_db=snr, seed=4000 + mc * 43 + int(round(snr * 10))
                    )
                    avg_uncoded_ber = float(np.mean(prof.raw_ber))
                    for method in methods:
                        res = txrx.evaluate_once(
                            method=method,
                            image=img,
                            image_name=img_name,
                            profile=prof,
                            target_bpp=bpp,
                            seed=8000 + mc * 67 + int(round(snr * 10)),
                            artifacts=arts,
                        )
                        mse = float(res.metrics["mse"])
                        rmse = float(np.sqrt(max(mse, 0.0)))
                        ch_bpp = max(float(res.actual_channel_bpp), 1e-9)
                        src_bpp = max(float(res.source_bpp), 1e-9)
                        eff_rc = min(1.0, float(res.source_bpp) / ch_bpp)
                        fec_oh_pct = 100.0 * max(0.0, ch_bpp - float(res.source_bpp)) / src_bpp
                        rows.append(
                            {
                                "image": img_name,
                                "channel_case": res.channel_case,
                                "avg_snr_db": snr,
                                "avg_uncoded_ber": round(avg_uncoded_ber, 6),
                                "mc_trial": mc,
                                "method": method,
                                "method_label": METHOD_LABELS[method],
                                "target_bpp": bpp,
                                "actual_channel_bpp": round(float(res.actual_channel_bpp), 5),
                                "source_bpp": round(float(res.source_bpp), 5),
                                "effective_fec_rate": round(eff_rc, 5),
                                "fec_overhead_pct": round(fec_oh_pct, 2),
                                "source_compression_ratio": round(8.0 / src_bpp, 3),
                                "post_fec_net_compression_ratio": round(8.0 / ch_bpp, 3),
                                "rmse": round(rmse, 4),
                                "mse": round(mse, 4),
                                "mae": round(float(res.metrics["mae"]), 4),
                                "psnr_db": round(float(res.metrics["psnr_db"]), 4),
                                "ssim": round(float(res.metrics["ssim"]), 5),
                                "catastrophic_failure": int(res.metrics["catastrophic_failure"]),
                            }
                        )

                        # Capture per-tier FEC schedules on lena mc==0 across budgets & SNRs
                        if (
                            img_name == "lena"
                            and mc == 0
                            and res.allocation is not None
                            and method in ("jscc_uep_rcpc", "jscc_uep_ldpc")
                            and bpp in (0.25, 0.50, 1.00)
                        ):
                            for idx, ta in enumerate(res.allocation.tier_allocations):
                                sched_rows.append(
                                    {
                                        "method": method,
                                        "method_label": METHOD_LABELS[method],
                                        "target_bpp": bpp,
                                        "avg_snr_db": snr,
                                        "tier_idx": idx + 1,
                                        "tier_name": ta.tier_name,
                                        "source_bits": int(ta.source_bits),
                                        "channel_bits": int(ta.channel_bits),
                                        "fec_rate_label": ta.fec_rate_label,
                                        "fec_rate_val": round(float(ta.fec_rate_value), 4),
                                        "eff_snr_db": round(float(ta.effective_snr_db), 2),
                                        "delta_d_mse": round(float(ta.delta_d_mse), 3),
                                    }
                                )
                    pbar.update(1)
    pbar.close()

    pd.DataFrame(rows).to_csv(METRICS_DIR / "rate_vs_noise_grayscale.csv", index=False)
    pd.DataFrame(sched_rows).to_csv(METRICS_DIR / "fec_tier_rate_schedule.csv", index=False)


def run_compression_mechanism_comparison(
    txrx: JSCCTransceiver,
    gray_images: Dict[str, np.ndarray],
    ms_paths: Dict[str, Path],
) -> None:
    print("[2/4] Comparing Compression Mechanisms (Noiseless vs. Noisy & Post-FEC Ratios)...")
    rows: List[Dict[str, object]] = []
    budgets = [0.25, 0.50, 1.00, 1.50]

    # 1. Clean (noiseless) comparison on lena & barbara to separate compression efficiency from channel protection
    for img_name in ("lena", "barbara"):
        if img_name not in gray_images:
            continue
        img = gray_images[img_name]
        clean_prof = txrx.channel.sample_profile("case_a", avg_snr_db=60.0, seed=1)
        arts = txrx.prepare_image_artifacts(img, max_bpp=2.0)

        for bpp in budgets:
            budget_bits = int(round(bpp * img.size))
            res_pcm = txrx.evaluate_once("raw_pcm_rcpc", img, img_name, clean_prof, target_bpp=bpp, seed=10, artifacts=arts)
            res_jpeg_c = txrx.evaluate_once("coded_jpeg_rcpc", img, img_name, clean_prof, target_bpp=bpp, seed=10, artifacts=arts)
            res_spiht_eep = txrx.evaluate_once("eep_monolithic_spiht", img, img_name, clean_prof, target_bpp=bpp, seed=10, artifacts=arts)
            res_uep = txrx.evaluate_once("jscc_uep_rcpc", img, img_name, clean_prof, target_bpp=bpp, seed=10, artifacts=arts)

            # Pure clean source-only (Rc=1) JPEG & Monolithic SPIHT at `bpp`
            _, q_clean, jpeg_bits_clean = encode_jpeg_to_budget(img, budget_bits)
            import io
            from PIL import Image
            from jscc.io_utils import bits_to_bytes
            with Image.open(io.BytesIO(bits_to_bytes(jpeg_bits_clean))) as im:
                rec_jclean = np.asarray(im.convert("L"), dtype=np.float64)
            m_jclean = compute_image_metrics(img, rec_jclean)

            bs_mono = txrx.mono_codec.encode(img, target_bits=budget_bits, pyramid=arts["pyramid"])
            rec_sclean = txrx.mono_codec.decode(bs_mono.bits, bs_mono.n_max, img.shape, arts["pyramid"])
            m_sclean = compute_image_metrics(img, rec_sclean)

            for mech_lbl, src_b, ch_b, m_dict in [
                ("Raw Spatial PCM + RCPC (Rc=1/2)", res_pcm.source_bpp, res_pcm.actual_channel_bpp, res_pcm.metrics),
                ("JPEG DCT (Clean Source Rc=1)", len(jpeg_bits_clean) / img.size, len(jpeg_bits_clean) / img.size, m_jclean),
                ("Coded JPEG + RCPC (Rc=1/2)", res_jpeg_c.source_bpp, res_jpeg_c.actual_channel_bpp, res_jpeg_c.metrics),
                ("2D-DWT SPIHT (Clean Source Rc=1)", len(bs_mono.bits) / img.size, len(bs_mono.bits) / img.size, m_sclean),
                ("EEP DWT-SPIHT + RCPC (Rc=1/2)", res_spiht_eep.source_bpp, res_spiht_eep.actual_channel_bpp, res_spiht_eep.metrics),
                ("Proposed Tiered DWT-Quadtree + RCPC UEP (60 dB)", res_uep.source_bpp, res_uep.actual_channel_bpp, res_uep.metrics),
            ]:
                ch_safe = max(float(ch_b), 1e-9)
                rows.append(
                    {
                        "image": img_name,
                        "modality": "grayscale",
                        "condition": "noiseless_clean",
                        "target_bpp": bpp,
                        "mechanism": mech_lbl,
                        "source_bpp": round(float(src_b), 5),
                        "channel_bpp": round(float(ch_b), 5),
                        "post_fec_net_compression_ratio": round(8.0 / ch_safe, 3),
                        "rmse": round(float(np.sqrt(max(m_dict["mse"], 0.0))), 4),
                        "psnr_db": round(float(m_dict["psnr_db"]), 4),
                        "ssim": round(float(m_dict["ssim"]), 5),
                    }
                )

    # Save visual comparison grid: Raw PCM + FEC vs Coded JPEG vs EEP SPIHT vs Proposed JSCC-UEP on lena (4 dB, 0.50 bpp)
    if "lena" in gray_images:
        img = gray_images["lena"]
        arts = txrx.prepare_image_artifacts(img, max_bpp=1.5)
        prof = txrx.channel.sample_profile("case_a", avg_snr_db=4.0, seed=4100)
        panels = []
        for m_id, lbl in [
            ("jscc_uep_rcpc", "Proposed DWT+Quadtree\nJSCC-UEP (RCPC)"),
            ("separation_waterfilling", "Water-filling +\nMonolithic SPIHT"),
            ("eep_monolithic_spiht", "EEP SPIHT\n(Rc=1/2 RCPC)"),
            ("coded_jpeg_rcpc", "Coded JPEG\n(Rc=1/2 RCPC)"),
            ("raw_pcm_rcpc", "Raw Uncompressed PCM\n(Rc=1/2 RCPC)"),
        ]:
            res = txrx.evaluate_once(m_id, img, "lena", prof, target_bpp=0.50, seed=8100, artifacts=arts)
            rmse = float(np.sqrt(max(res.metrics["mse"], 0.0)))
            panels.append((f"{lbl}\nCh: {res.actual_channel_bpp:.2f} bpp ({8.0/max(res.actual_channel_bpp,1e-6):.1f}x net)", res.reconstructed, res.metrics, rmse))

        fig, axes = plt.subplots(2, 3, figsize=(13.6, 10.8), dpi=170)
        flat = axes.ravel()
        flat[0].imshow(img, cmap="gray", vmin=0, vmax=255)
        flat[0].set_title("Original Uncompressed Raw (Lena)\n8.00 bpp | 16.0 bpp w/ Rc=1/2 FEC", fontsize=9.8, fontweight="bold", pad=8)
        flat[0].axis("off")
        for i, (lbl, rec, m_dict, rmse) in enumerate(panels, start=1):
            flat[i].imshow(rec, cmap="gray", vmin=0, vmax=255)
            flat[i].set_title(
                f"{lbl}\nPSNR: {m_dict['psnr_db']:.2f} dB | RMSE: {rmse:.2f} | SSIM: {m_dict['ssim']:.3f}",
                fontsize=9.2,
                fontweight="bold" if "Proposed" in lbl else "normal",
                pad=8,
            )
            flat[i].axis("off")
        fig.suptitle(
            "Why Compression Matters Even After FEC — Lena (Case A Multipath, SNR = 4 dB, Total Budget = 0.50 bpp)",
            fontsize=12.2,
            fontweight="bold",
            y=0.98,
        )
        fig.subplots_adjust(top=0.89, hspace=0.38, wspace=0.10)
        fig.savefig(VISUALS_DIR / "compare_compression_post_fec_lena_snr4.png", bbox_inches="tight")
        plt.close(fig)

    pd.DataFrame(rows).to_csv(METRICS_DIR / "compression_mechanism_study.csv", index=False)


def run_multispectral_rate_vs_noise(txrx: JSCCTransceiver, ms_paths: Dict[str, Path]) -> None:
    print("[3/4] Running Multispectral Rate x Increasing Noise sweep (PaviaU & Indian Pines 8-band)...")
    target_names = [k for k in ("pavia_urban_8band", "indian_pines_8band") if k in ms_paths]
    cubes = {k: load_image_cube(ms_paths[k]) for k in target_names}
    budgets = [0.25, 0.50, 1.00]
    snrs = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    n_mc = 2

    arts_klt = {k: txrx.prepare_image_artifacts(cubes[k].data, max_bpp=1.5, spectral_mode="klt") for k in cubes}
    arts_indep = {k: txrx.prepare_image_artifacts(cubes[k].data, max_bpp=1.5, spectral_mode="independent") for k in cubes}

    configs = [
        ("jscc_uep_rcpc", "klt", "Proposed JSCC-UEP (KLT + RCPC)"),
        ("jscc_uep_rcpc", "independent", "JSCC-UEP (Indep. Bands + RCPC)"),
        ("eep_monolithic_spiht", "independent", "EEP SPIHT (Indep. Bands)"),
        ("coded_jpeg_rcpc", "per_band_jpeg", "Coded Per-Band JPEG (Rc=1/2)"),
        ("raw_pcm_rcpc", "independent", "Raw Uncompressed PCM (Rc=1/2)"),
    ]

    rows: List[Dict[str, object]] = []
    pbar = tqdm(total=len(cubes) * len(budgets) * len(snrs) * n_mc, desc="Rate x Noise (MS)", unit="trial")
    for name, cube in cubes.items():
        for bpp in budgets:
            for snr in snrs:
                for mc in range(n_mc):
                    prof = txrx.channel.sample_profile("case_a", avg_snr_db=snr, seed=5000 + mc * 41 + int(snr * 10))
                    for method, sp_mode, lbl in configs:
                        arts = arts_klt[name] if sp_mode == "klt" else arts_indep[name] if sp_mode == "independent" else None
                        res = txrx.evaluate_once(
                            method=method,
                            image=cube.data,
                            image_name=name,
                            profile=prof,
                            target_bpp=bpp,
                            seed=9000 + mc * 53 + int(snr * 10),
                            artifacts=arts,
                            spectral_mode=sp_mode if sp_mode in ("klt", "independent") else "auto",
                        )
                        mse = float(res.metrics["mse"])
                        ch_bpp = max(float(res.actual_channel_bpp), 1e-9)
                        src_bpp = float(res.source_bpp)
                        rows.append(
                            {
                                "image": name,
                                "n_bands": cube.n_bands,
                                "channel_case": res.channel_case,
                                "avg_snr_db": snr,
                                "mc_trial": mc,
                                "config_label": lbl,
                                "target_bpp": bpp,
                                "actual_channel_bpp": round(float(res.actual_channel_bpp), 5),
                                "source_bpp": round(src_bpp, 5),
                                "effective_fec_rate": round(min(1.0, src_bpp / ch_bpp), 5),
                                "post_fec_net_compression_ratio": round(8.0 / ch_bpp, 3),
                                "rmse": round(float(np.sqrt(max(mse, 0.0))), 4),
                                "psnr_db": round(float(res.metrics["psnr_db"]), 4),
                                "ssim": round(float(res.metrics["ssim"]), 5),
                                "sam_deg": round(float(res.metrics["sam_deg"]), 4),
                                "catastrophic_failure": int(res.metrics["catastrophic_failure"]),
                            }
                        )
                    pbar.update(1)
    pbar.close()
    pd.DataFrame(rows).to_csv(METRICS_DIR / "rate_vs_noise_multispectral.csv", index=False)


def main() -> None:
    t0 = time.time()
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    VISUALS_DIR.mkdir(parents=True, exist_ok=True)

    datasets = discover_all_datasets(PROJECT_ROOT / "data")
    gray_images = {k: load_grayscale_image(p) for k, p in datasets["grayscale"].items()}

    txrx = JSCCTransceiver(wavelet="cdf97", levels=5, n_subcarriers=64)
    run_grayscale_rate_vs_noise(txrx, gray_images)
    run_compression_mechanism_comparison(txrx, gray_images, datasets["multispectral"])
    run_multispectral_rate_vs_noise(txrx, datasets["multispectral"])

    elapsed = time.time() - t0
    print(f"[4/4] Holistic rate & noise study completed in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
