#!/usr/bin/env python3
"""Run the full research-grade JSCC-UEP experimental suite.

Generates reproducible metrics (CSV/JSON) in results/metrics/ and visual
comparison grids in results/visuals/ across:
  1. Subband & bit-plane sensitivity analysis (Delta D_i) for CDF 9/7 & LeGall 5/3.
  2. Monolithic SPIHT vs. Subband-Tiered SPIHT single-bit-flip desynchronization study.
  3. Variable-rate RCPC & short-block LDPC calibrated waterfall BER curves.
  4. Main SNR sweep (0..12 dB) across all 7 benchmark images, Case A & Case B,
     all 8 methods (Proposed RCPC, Proposed LDPC, 2 Ablations, 4 Baselines), 5 MC seeds.
  5. Rate-Distortion (0.25..1.25 bpp) & Wavelet (CDF 9/7 vs. LeGall 5/3) study.
  6. Lagrangian UEP allocation snapshots and visual reconstruction grids.
"""

from __future__ import annotations

import argparse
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

from jscc.fec import LDPCManager, RCPCManager
from jscc.io_utils import discover_images, load_grayscale_image
from jscc.metrics import compute_image_metrics
from jscc.pipeline import JSCCTransceiver
from jscc.spiht import SPIHTCodec
from jscc.wavelets import measure_subband_bitplane_sensitivity

METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
VISUALS_DIR = PROJECT_ROOT / "results" / "visuals"

METHOD_DISPLAY = {
    "jscc_uep_rcpc": "Proposed JSCC-UEP (RCPC)",
    "jscc_uep_ldpc": "Proposed JSCC-UEP (LDPC)",
    "ablation_fec_only": "Ablation: Variable FEC Only",
    "ablation_map_only": "Ablation: Subcarrier Map Only",
    "eep_tiered_spiht": "EEP Tiered SPIHT (Rc=1/2)",
    "eep_monolithic_spiht": "Baseline: EEP SPIHT (Rc=1/2)",
    "separation_waterfilling": "Baseline: Water-filling + SPIHT",
    "unprotected_jpeg": "Baseline: Unprotected JPEG",
}


def run_sensitivity_study(images: Dict[str, np.ndarray]) -> None:
    print("[1/5] Running wavelet subband bit-plane sensitivity & SPIHT desync analysis...")
    sens_rows: List[Dict[str, object]] = []
    for img_name in ("lena", "cameraman", "barbara"):
        if img_name not in images:
            continue
        img = images[img_name]
        for wv in ("cdf97", "legall53"):
            rows = measure_subband_bitplane_sensitivity(img, wavelet=wv, levels=5, rng_seed=42)
            for r in rows:
                r["image"] = img_name
                r["wavelet"] = wv
                sens_rows.append(r)

    pd.DataFrame(sens_rows).to_csv(METRICS_DIR / "sensitivity_analysis.csv", index=False)

    # Single-bit-flip desynchronization comparison: Monolithic SPIHT vs Tiered Packet SPIHT
    desync_rows: List[Dict[str, object]] = []
    codec_mono = SPIHTCodec(wavelet="cdf97", levels=5)
    txrx = JSCCTransceiver(wavelet="cdf97", levels=5)
    for img_name in ("lena", "cameraman", "barbara"):
        if img_name not in images:
            continue
        img = images[img_name]
        bs = codec_mono.encode(img, target_bits=int(0.25 * img.size))
        clean_rec = codec_mono.decode(bs.bits, bs.n_max, image_shape=img.shape)
        clean_psnr = compute_image_metrics(img, clean_rec)["psnr_db"]

        for frac in (0.005, 0.02, 0.05, 0.15, 0.35, 0.65, 0.90):
            pos = min(len(bs.bits) - 1, max(0, int(frac * len(bs.bits))))
            corrupted = bs.bits.copy()
            corrupted[pos] ^= 1
            rec = codec_mono.decode(corrupted, bs.n_max, image_shape=img.shape)
            m = compute_image_metrics(img, rec)
            desync_rows.append(
                {
                    "image": img_name,
                    "coder": "monolithic_spiht",
                    "error_position_frac": frac,
                    "clean_psnr_db": round(clean_psnr, 3),
                    "corrupted_psnr_db": round(m["psnr_db"], 3),
                    "psnr_drop_db": round(clean_psnr - m["psnr_db"], 3),
                    "ssim": round(m["ssim"], 4),
                }
            )

        # Tiered SPIHT with single bit flip inside each individual tier (without CRC discard vs with CRC)
        ps, pyr = txrx.packet_codec.encode_and_profile(img, n_rate_points=10, max_bpp=0.5)
        tx_bits = [s.bits[: min(len(s.bits), max(128, s.max_source_bits // 2))] for s in ps.segments]
        crcs = [txrx.packet_codec.compute_crc16(b) for b in tx_bits]
        clean_tiered, _ = txrx.packet_codec.decode_segments(tx_bits, ps.segments, pyr, expected_crcs=crcs)
        clean_t_psnr = compute_image_metrics(img, clean_tiered)["psnr_db"]
        for t_idx in range(len(ps.segments)):
            corrupted_list = [b.copy() for b in tx_bits]
            if len(corrupted_list[t_idx]) > 0:
                corrupted_list[t_idx][len(corrupted_list[t_idx]) // 4] ^= 1
            rec_t, _ = txrx.packet_codec.decode_segments(
                corrupted_list, ps.segments, pyr, expected_crcs=crcs, fallback_zero_on_crc_fail=True
            )
            m_t = compute_image_metrics(img, rec_t)
            desync_rows.append(
                {
                    "image": img_name,
                    "coder": f"tiered_spiht_tier{t_idx + 1}",
                    "error_position_frac": (t_idx + 1) / len(ps.segments),
                    "clean_psnr_db": round(clean_t_psnr, 3),
                    "corrupted_psnr_db": round(m_t["psnr_db"], 3),
                    "psnr_drop_db": round(clean_t_psnr - m_t["psnr_db"], 3),
                    "ssim": round(m_t["ssim"], 4),
                }
            )

    pd.DataFrame(desync_rows).to_csv(METRICS_DIR / "spiht_desync_sensitivity.csv", index=False)


def run_fec_waterfall_study() -> None:
    print("[2/5] Measuring empirical RCPC & short-block LDPC BER waterfall curves...")
    rcpc = RCPCManager(frame_info_len=252)
    ldpc = LDPCManager(block_n=240)
    rng = np.random.default_rng(2026)

    snr_grid = np.linspace(-2.0, 10.0, 13)
    rows: List[Dict[str, object]] = []

    n_bits_rcpc = 40 * 252
    src_rcpc = rng.integers(0, 2, size=n_bits_rcpc, dtype=np.uint8)
    for rate in RCPCManager.available_rates():
        meta = rcpc.encode(src_rcpc, rate)
        tx = 1.0 - 2.0 * meta.coded_bits.astype(np.float64)
        for db in snr_grid:
            snr_lin = 10.0 ** (db / 10.0)
            sigma = 1.0 / np.sqrt(2.0 * snr_lin)
            rx = tx + rng.normal(0.0, sigma, size=len(tx))
            dec = rcpc.decode(2.0 * rx / (sigma ** 2), meta)
            ber = float(np.mean(dec != src_rcpc))
            rows.append(
                {
                    "fec_family": "RCPC (Kc=5, P=8)",
                    "rate_label": rate,
                    "rate_value": round(rcpc.rate_value(rate), 4),
                    "snr_db": float(db),
                    "empirical_ber": ber,
                    "calibrated_ber": rcpc.estimate_ber(rate, snr_lin),
                }
            )

    for rate in LDPCManager.available_rates():
        if rate == "1":
            n_bits_ldpc = 40 * 240
        else:
            code = ldpc._get_code(rate)
            n_bits_ldpc = 40 * int(code["k"])  # type: ignore[arg-type]
        src_ldpc = rng.integers(0, 2, size=n_bits_ldpc, dtype=np.uint8)
        meta = ldpc.encode(src_ldpc, rate)
        tx = 1.0 - 2.0 * meta.coded_bits.astype(np.float64)
        for db in snr_grid:
            snr_lin = 10.0 ** (db / 10.0)
            sigma = 1.0 / np.sqrt(2.0 * snr_lin)
            rx = tx + rng.normal(0.0, sigma, size=len(tx))
            dec = ldpc.decode(2.0 * rx / (sigma ** 2), meta)
            ber = float(np.mean(dec != src_ldpc))
            rows.append(
                {
                    "fec_family": "LDPC (N=240, MinSum)",
                    "rate_label": rate,
                    "rate_value": round(float(meta.rate_value), 4),
                    "snr_db": float(db),
                    "empirical_ber": ber,
                    "calibrated_ber": ldpc.estimate_ber(rate, snr_lin),
                }
            )

    pd.DataFrame(rows).to_csv(METRICS_DIR / "fec_ber_curves.csv", index=False)


def save_visual_grid(
    image_name: str,
    original: np.ndarray,
    panels: List[tuple],
    out_path: Path,
    title: str,
) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 9.2), dpi=170)
    axes_flat = axes.ravel()

    axes_flat[0].imshow(original, cmap="gray", vmin=0, vmax=255)
    axes_flat[0].set_title(f"Original: {image_name.capitalize()} (512x512)", fontsize=10.5, fontweight="bold")
    axes_flat[0].axis("off")

    for i, (label, rec, metrics) in enumerate(panels[:5], start=1):
        ax = axes_flat[i]
        ax.imshow(rec, cmap="gray", vmin=0, vmax=255)
        ax.set_title(
            f"{label}\nPSNR: {metrics['psnr_db']:.2f} dB | SSIM: {metrics['ssim']:.4f}",
            fontsize=9.8,
            fontweight="bold" if "Proposed" in label else "normal",
        )
        ax.axis("off")

    fig.suptitle(title, fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_snr_sweep_and_visuals(
    images: Dict[str, np.ndarray],
    n_mc: int = 5,
    snr_list: List[float] | None = None,
    target_bpp: float = 0.50,
) -> None:
    print("[3/5] Running SNR sweep across Case A & Case B, all 7 images, and all 8 methods...")
    if snr_list is None:
        snr_list = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]

    txrx = JSCCTransceiver(wavelet="cdf97", levels=5, n_subcarriers=64)
    artifacts_cache = {
        name: txrx.prepare_image_artifacts(img, max_bpp=1.5)
        for name, img in images.items()
    }

    methods = list(txrx.SUPPORTED_METHODS)
    cases = ["case_a", "case_b"]
    rows: List[Dict[str, object]] = []
    allocation_examples: List[Dict[str, object]] = []

    total_iters = len(images) * len(cases) * len(snr_list) * n_mc
    pbar = tqdm(total=total_iters, desc="SNR Sweep", unit="trial")

    for img_name, img in images.items():
        arts = artifacts_cache[img_name]
        for case in cases:
            for snr_db in snr_list:
                for mc in range(n_mc):
                    ch_seed = 1000 + mc * 37 + int(round(snr_db * 10))
                    tx_seed = 5000 + mc * 101 + int(round(snr_db * 10))
                    profile = txrx.channel.sample_profile(case, avg_snr_db=snr_db, seed=ch_seed)

                    for method in methods:
                        res = txrx.evaluate_once(
                            method=method,
                            image=img,
                            image_name=img_name,
                            profile=profile,
                            target_bpp=target_bpp,
                            seed=tx_seed,
                            artifacts=arts,
                        )
                        rows.append(
                            {
                                "image": img_name,
                                "channel_case": res.channel_case,
                                "avg_snr_db": snr_db,
                                "mc_trial": mc,
                                "method": method,
                                "method_label": METHOD_DISPLAY[method],
                                "target_bpp": target_bpp,
                                "actual_channel_bpp": round(res.actual_channel_bpp, 5),
                                "source_bpp": round(res.source_bpp, 5),
                                "psnr_db": round(res.metrics["psnr_db"], 4),
                                "ssim": round(res.metrics["ssim"], 5),
                                "mse": round(res.metrics["mse"], 4),
                                "catastrophic_failure": int(res.metrics["catastrophic_failure"]),
                            }
                        )

                        # Save representative allocation breakdowns for Lena (mc == 0)
                        if (
                            img_name == "lena"
                            and mc == 0
                            and method == "jscc_uep_rcpc"
                            and snr_db in (2.0, 4.0, 8.0)
                            and res.allocation is not None
                        ):
                            allocation_examples.append(
                                {
                                    "image": img_name,
                                    "channel_case": res.channel_case,
                                    "avg_snr_db": snr_db,
                                    "target_bpp": target_bpp,
                                    "lambda_star": res.allocation.lambda_star,
                                    "actual_psnr_db": round(res.metrics["psnr_db"], 3),
                                    "actual_ssim": round(res.metrics["ssim"], 4),
                                    "subcarrier_snr_db": [round(float(x), 2) for x in profile.snr_db],
                                    "tiers": [
                                        {
                                            "tier": a.tier_name,
                                            "source_bits": a.source_bits,
                                            "fec_rate": a.fec_rate_label,
                                            "channel_bits": a.channel_bits,
                                            "n_subcarriers": int(len(a.subcarriers)),
                                            "eff_snr_db": round(a.effective_snr_db, 2),
                                            "delta_d_mse": round(a.delta_d_mse, 3),
                                            "pred_seg_err": round(a.predicted_seg_err_prob, 5),
                                        }
                                        for a in res.allocation.tier_allocations
                                    ],
                                }
                            )
                    pbar.update(1)
    pbar.close()

    df = pd.DataFrame(rows)
    df.to_csv(METRICS_DIR / "snr_sweep.csv", index=False)

    summary = (
        df.groupby(["channel_case", "avg_snr_db", "method", "method_label"], as_index=False)
        .agg(
            mean_psnr_db=("psnr_db", "mean"),
            std_psnr_db=("psnr_db", "std"),
            mean_ssim=("ssim", "mean"),
            std_ssim=("ssim", "std"),
            catastrophic_rate=("catastrophic_failure", "mean"),
            mean_channel_bpp=("actual_channel_bpp", "mean"),
            mean_source_bpp=("source_bpp", "mean"),
        )
    )
    summary.to_csv(METRICS_DIR / "snr_sweep_summary.csv", index=False)
    (METRICS_DIR / "allocation_examples.json").write_text(json.dumps(allocation_examples, indent=2) + "\n")

    # Save visual comparison grids for key images and SNRs
    print("[4/5] Generating side-by-side visual comparison grids...")
    vis_methods = [
        ("jscc_uep_rcpc", "Proposed JSCC-UEP (RCPC)"),
        ("jscc_uep_ldpc", "Proposed JSCC-UEP (LDPC)"),
        ("separation_waterfilling", "Water-filling + SPIHT"),
        ("eep_monolithic_spiht", "EEP SPIHT (Rc=1/2)"),
        ("unprotected_jpeg", "Unprotected JPEG"),
    ]
    vis_configs = [
        ("lena", "case_a", 4.0),
        ("lena", "case_a", 2.0),
        ("lena", "case_b", 4.0),
        ("cameraman", "case_a", 4.0),
        ("cameraman", "case_b", 4.0),
        ("barbara", "case_a", 4.0),
        ("peppers", "case_a", 4.0),
        ("boat", "case_a", 4.0),
        ("mandrill", "case_a", 4.0),
        ("house", "case_a", 4.0),
    ]
    for img_name, case, snr_db in vis_configs:
        if img_name not in images:
            continue
        img = images[img_name]
        arts = artifacts_cache[img_name]
        profile = txrx.channel.sample_profile(case, avg_snr_db=snr_db, seed=1000 + int(snr_db * 10))
        panels = []
        for m_id, m_lbl in vis_methods:
            r = txrx.evaluate_once(m_id, img, img_name, profile, target_bpp=target_bpp, seed=5000, artifacts=arts)
            panels.append((m_lbl, r.reconstructed, r.metrics))
        out_png = VISUALS_DIR / f"compare_{img_name}_{case}_snr{int(snr_db)}.png"
        save_visual_grid(
            img_name,
            img,
            panels,
            out_png,
            f"Visual Reconstruction ({img_name.capitalize()}) — {profile.case_name} | Avg SNR = {snr_db:.0f} dB | Budget = {target_bpp:.2f} bpp",
        )


def run_rd_and_wavelet_study(images: Dict[str, np.ndarray], n_mc: int = 3) -> None:
    print("[5/5] Running Rate-Distortion (0.25..1.25 bpp) & Wavelet (CDF 9/7 vs LeGall 5/3) study...")
    subset = [k for k in ("lena", "cameraman", "barbara", "peppers") if k in images]
    budgets = [0.25, 0.50, 0.75, 1.00, 1.25]
    methods = ["jscc_uep_rcpc", "eep_monolithic_spiht", "separation_waterfilling", "unprotected_jpeg"]

    rows: List[Dict[str, object]] = []
    for wavelet in ("cdf97", "legall53"):
        txrx = JSCCTransceiver(wavelet=wavelet, levels=5, n_subcarriers=64)
        arts_map = {k: txrx.prepare_image_artifacts(images[k], max_bpp=1.5) for k in subset}

        for case in ("case_a", "case_b"):
            snr_db = 4.0
            for bpp in budgets:
                for img_name in subset:
                    img = images[img_name]
                    arts = arts_map[img_name]
                    for mc in range(n_mc):
                        profile = txrx.channel.sample_profile(case, avg_snr_db=snr_db, seed=3000 + mc * 29)
                        for method in methods:
                            # JPEG doesn't depend on wavelet; still record once under cdf97
                            if method == "unprotected_jpeg" and wavelet != "cdf97":
                                continue
                            res = txrx.evaluate_once(
                                method=method,
                                image=img,
                                image_name=img_name,
                                profile=profile,
                                target_bpp=bpp,
                                seed=7000 + mc * 53,
                                artifacts=arts,
                            )
                            rows.append(
                                {
                                    "wavelet": res.wavelet,
                                    "channel_case": res.channel_case,
                                    "avg_snr_db": snr_db,
                                    "target_bpp": bpp,
                                    "actual_channel_bpp": round(res.actual_channel_bpp, 5),
                                    "image": img_name,
                                    "mc_trial": mc,
                                    "method": method,
                                    "method_label": METHOD_DISPLAY[method],
                                    "psnr_db": round(res.metrics["psnr_db"], 4),
                                    "ssim": round(res.metrics["ssim"], 5),
                                }
                            )

    pd.DataFrame(rows).to_csv(METRICS_DIR / "rd_curves.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run comprehensive JSCC-UEP experiments.")
    parser.add_argument("--quick", action="store_true", help="Fast subset smoke run (3 images, 2 MC seeds).")
    parser.add_argument("--mc", type=int, default=5, help="Monte Carlo trials per SNR point.")
    args = parser.parse_args()

    t0 = time.time()
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    VISUALS_DIR.mkdir(parents=True, exist_ok=True)

    img_paths = discover_images(PROJECT_ROOT / "data", include_custom=False)
    if not img_paths:
        raise RuntimeError("No benchmark images found in data/benchmarks/. Run scripts/download_data.py first.")

    if args.quick:
        selected = {k: img_paths[k] for k in ("lena", "cameraman", "barbara") if k in img_paths}
        n_mc = 2
        snrs = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    else:
        selected = img_paths
        n_mc = args.mc
        snrs = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0]

    images = {name: load_grayscale_image(path) for name, path in selected.items()}
    print(f"Loaded {len(images)} benchmark images: {list(images.keys())}")

    run_sensitivity_study(images)
    run_fec_waterfall_study()
    run_snr_sweep_and_visuals(images, n_mc=n_mc, snr_list=snrs, target_bpp=0.50)
    run_rd_and_wavelet_study(images, n_mc=min(n_mc, 3))

    elapsed = time.time() - t0
    print(f"\nAll experiments finished in {elapsed:.1f}s. Metrics saved to {METRICS_DIR.relative_to(PROJECT_ROOT)}/")


if __name__ == "__main__":
    main()
