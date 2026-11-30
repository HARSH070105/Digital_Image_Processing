#!/usr/bin/env python3
"""Generate publication figures, comprehensive Markdown report (results/report.md),
and standalone multi-page PDF document (results/JSCC_UEP_Research_Report.pdf).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from jscc.channel import HeterogeneousOFDMChannel, water_filling_power

METRICS_DIR = PROJECT_ROOT / "results" / "metrics"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
VISUALS_DIR = PROJECT_ROOT / "results" / "visuals"
RESULTS_DIR = PROJECT_ROOT / "results"
MANIFEST_PATH = PROJECT_ROOT / "data" / "dataset_manifest.json"

sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)

PALETTE = {
    "jscc_uep_rcpc": "#0B6E4F",
    "jscc_uep_ldpc": "#2E86AB",
    "ablation_fec_only": "#F18F01",
    "ablation_map_only": "#A23B72",
    "eep_tiered_spiht": "#6C757D",
    "eep_monolithic_spiht": "#D95D39",
    "separation_waterfilling": "#4A4E69",
    "unprotected_jpeg": "#C1121F",
}

LABELS = {
    "jscc_uep_rcpc": "Proposed JSCC-UEP (RCPC)",
    "jscc_uep_ldpc": "Proposed JSCC-UEP (LDPC)",
    "ablation_fec_only": "Ablation: Variable FEC Only",
    "ablation_map_only": "Ablation: Subcarrier Map Only",
    "eep_tiered_spiht": "EEP Tiered SPIHT (Rc=1/2)",
    "eep_monolithic_spiht": "Baseline: EEP SPIHT (Rc=1/2)",
    "separation_waterfilling": "Baseline: Water-filling + SPIHT",
    "unprotected_jpeg": "Baseline: Unprotected JPEG",
}


def plot_fig1_channel_and_allocation(allocs: List[Dict]) -> None:
    ch = HeterogeneousOFDMChannel(n_subcarriers=64)
    prof_a = ch.sample_profile("case_a", avg_snr_db=4.0, seed=1037)
    prof_b = ch.sample_profile("case_b", avg_snr_db=4.0, seed=1037)
    wf_a = water_filling_power(prof_a.channel_gains_sq, 10.0 ** 0.4)
    wf_snr_a_db = 10.0 * np.log10(np.maximum(prof_a.channel_gains_sq * wf_a * (10.0 ** 0.4), 1e-4))

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=200)
    k = np.arange(64)
    axes[0].plot(k, prof_a.snr_db, label="Case A: Urban Multipath Fading", color="#0B6E4F", linewidth=2.0)
    axes[0].plot(k, prof_b.snr_db, label="Case B: Distance-based Attenuation", color="#2E86AB", linewidth=2.0, linestyle="--")
    axes[0].plot(k, wf_snr_a_db, label="Case A + Water-filling Power", color="#4A4E69", linewidth=1.4, alpha=0.85, linestyle=":")
    axes[0].axhline(4.0, color="#666666", linestyle="-.", linewidth=1.0, label="Mean SNR (4.0 dB)")
    axes[0].set_title("(a) Heterogeneous OFDM Subcarrier SNR Profiles (K=64)", fontweight="bold")
    axes[0].set_xlabel("Subcarrier Index k")
    axes[0].set_ylabel("Subcarrier SNR (dB)")
    axes[0].legend(fontsize=8.5, loc="lower left")
    axes[0].set_ylim(-20, 14)

    ex_a = next((x for x in allocs if x["channel_case"] == "case_a_multipath" and x["avg_snr_db"] == 4.0), allocs[0])
    tiers = ex_a["tiers"]
    names = [t["tier"].replace("_", "\n") for t in tiers]
    src_kb = [t["source_bits"] / 1000.0 for t in tiers]
    chn_kb = [t["channel_bits"] / 1000.0 for t in tiers]
    fec_lbls = [f"Rc={t['fec_rate']}\n({t['eff_snr_db']:.1f} dB)" for t in tiers]

    x_pos = np.arange(len(tiers))
    width = 0.36
    axes[1].bar(x_pos - width / 2, src_kb, width, label="Source Bits (kbits)", color="#2E86AB")
    b2 = axes[1].bar(x_pos + width / 2, chn_kb, width, label="Channel Bits (kbits)", color="#0B6E4F")
    for idx, rect in enumerate(b2):
        h = rect.get_height()
        axes[1].text(
            rect.get_x() + rect.get_width() / 2.0,
            h + 0.6,
            fec_lbls[idx] if tiers[idx]["source_bits"] > 0 else "Dropped",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#222222",
        )
    axes[1].set_title("(b) Lagrangian UEP Allocation (Lena, Case A, SNR=4 dB)", fontweight="bold")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(names, fontsize=8)
    axes[1].set_ylabel("Bit Budget (kbits)")
    axes[1].set_ylim(0, max(chn_kb) * 1.28 + 2.0)
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_channel_profiles_and_uep_mapping.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_sensitivity_and_desync(sens_df: pd.DataFrame, desync_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=200)

    sub_order = ["LL", "LH5", "HL5", "HH5", "LH4", "HL4", "HH4", "LH3", "HL3", "HH3", "LH2", "HL2", "HH2", "LH1", "HL1", "HH1"]
    top_local = sens_df.sort_values("bitplane", ascending=False).groupby(["image", "wavelet", "subband"], as_index=False).head(2)
    top_bp = top_local.groupby(["subband", "wavelet"], as_index=False)["delta_mse_per_bit_flip"].mean()
    top_bp["subband"] = pd.Categorical(top_bp["subband"], categories=sub_order, ordered=True)
    top_bp = top_bp.sort_values("subband")

    for wv, col, lbl in [("cdf97", "#0B6E4F", "CDF 9/7 (bior4.4)"), ("legall53", "#2E86AB", "LeGall 5/3 (bior2.2)")]:
        d = top_bp[top_bp["wavelet"] == wv]
        x_idx = [sub_order.index(s) for s in d["subband"]]
        axes[0].semilogy(x_idx, np.maximum(d["delta_mse_per_bit_flip"], 1e-5), marker="o", color=col, linewidth=2.0, label=lbl)
    axes[0].set_xticks(range(len(sub_order)))
    axes[0].set_xticklabels(sub_order, rotation=45, ha="right", fontsize=8)
    axes[0].set_title("(a) Subband Perceptual Sensitivity (Top 2 Bit-Planes / Subband)", fontweight="bold")
    axes[0].set_ylabel("Mean ΔMSE per Single Bit Flip (log scale)")
    axes[0].set_xlabel("2D-DWT Subband (Coarse LL → Fine HH1)")
    axes[0].legend(fontsize=8.5)

    mono = desync_df[desync_df["coder"] == "monolithic_spiht"].groupby("error_position_frac", as_index=False)["corrupted_psnr_db"].mean()
    tiered = desync_df[desync_df["coder"].str.startswith("tiered_spiht")].groupby("error_position_frac", as_index=False)["corrupted_psnr_db"].mean()

    axes[1].plot(mono["error_position_frac"] * 100.0, mono["corrupted_psnr_db"], marker="s", color="#D95D39", linewidth=2.2, label="Monolithic SPIHT (1 Bit Flip)")
    axes[1].plot(tiered["error_position_frac"] * 100.0, tiered["corrupted_psnr_db"], marker="o", color="#0B6E4F", linewidth=2.2, label="Subband-Tiered SPIHT (1 Bit Flip in Tier)")
    axes[1].axhline(15.0, color="#C1121F", linestyle="--", linewidth=1.2, label="Catastrophic Failure Threshold (15 dB)")
    axes[1].set_title("(b) Single-Bit-Error Desynchronization Vulnerability", fontweight="bold")
    axes[1].set_xlabel("Normalized Bitstream / Priority Position (%)")
    axes[1].set_ylabel("Reconstructed PSNR (dB)")
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_sensitivity_and_spiht_desync.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_fec_waterfalls(fec_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=200, sharey=True)
    for ax, fam in zip(axes, ["RCPC (Kc=5, P=8)", "LDPC (N=240, MinSum)"]):
        sub = fec_df[fec_df["fec_family"] == fam]
        for r_lbl, grp in sub.groupby("rate_label", sort=False):
            ber_vals = np.maximum(grp["empirical_ber"].to_numpy(), 1e-5)
            ax.semilogy(grp["snr_db"], ber_vals, marker="o", markersize=4, linewidth=1.8, label=f"Rc = {r_lbl}")
        ax.set_title(f"Waterfall Curves: {fam}", fontweight="bold")
        ax.set_xlabel("Channel SNR (dB)")
        ax.set_ylabel("Bit Error Rate (BER)")
        ax.set_ylim(1e-5, 0.6)
        ax.legend(fontsize=8, ncol=2)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_fec_waterfall_curves.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_snr_sweeps(df: pd.DataFrame) -> None:
    core_methods = [
        "jscc_uep_rcpc",
        "jscc_uep_ldpc",
        "separation_waterfilling",
        "eep_monolithic_spiht",
        "unprotected_jpeg",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.4, 9.2), dpi=200)
    cases = [("case_a_multipath", "Case A: Urban Multipath Fading"), ("case_b_attenuation", "Case B: Distance-based Attenuation")]

    for col_idx, (case_id, case_title) in enumerate(cases):
        sub = df[df["channel_case"] == case_id]
        for m in core_methods:
            m_df = sub[sub["method"] == m]
            grp = m_df.groupby("avg_snr_db", as_index=False).agg(
                psnr_m=("psnr_db", "mean"),
                psnr_s=("psnr_db", "std"),
                ssim_m=("ssim", "mean"),
                ssim_s=("ssim", "std"),
            )
            lw = 2.6 if m == "jscc_uep_rcpc" else 1.8
            ls = "-" if "jscc" in m else ("--" if m != "unprotected_jpeg" else ":")
            axes[0, col_idx].plot(grp["avg_snr_db"], grp["psnr_m"], marker="o", linewidth=lw, linestyle=ls, color=PALETTE[m], label=LABELS[m])
            axes[0, col_idx].fill_between(grp["avg_snr_db"], grp["psnr_m"] - 0.5 * grp["psnr_s"], grp["psnr_m"] + 0.5 * grp["psnr_s"], color=PALETTE[m], alpha=0.12)

            axes[1, col_idx].plot(grp["avg_snr_db"], grp["ssim_m"], marker="s", linewidth=lw, linestyle=ls, color=PALETTE[m], label=LABELS[m])
            axes[1, col_idx].fill_between(grp["avg_snr_db"], np.clip(grp["ssim_m"] - 0.5 * grp["ssim_s"], 0, 1), np.clip(grp["ssim_m"] + 0.5 * grp["ssim_s"], 0, 1), color=PALETTE[m], alpha=0.12)

        axes[0, col_idx].set_title(f"{case_title} — PSNR", fontweight="bold")
        axes[0, col_idx].set_ylabel("Mean PSNR (dB)")
        axes[0, col_idx].set_xlabel("Average Channel SNR (dB)")
        axes[0, col_idx].legend(fontsize=8, loc="lower right")

        axes[1, col_idx].set_title(f"{case_title} — SSIM", fontweight="bold")
        axes[1, col_idx].set_ylabel("Mean SSIM")
        axes[1, col_idx].set_xlabel("Average Channel SNR (dB)")
        axes[1, col_idx].set_ylim(0.0, 1.0)
        axes[1, col_idx].legend(fontsize=8, loc="lower right")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_snr_sweep_case_a_b.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig5_ablation_and_failures(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.9), dpi=200)
    abl_methods = ["jscc_uep_rcpc", "ablation_fec_only", "ablation_map_only", "eep_tiered_spiht", "eep_monolithic_spiht"]
    sub = df[(df["channel_case"] == "case_a_multipath") & (df["avg_snr_db"].isin([2.0, 4.0, 6.0])) & (df["method"].isin(abl_methods))]
    piv = sub.groupby(["avg_snr_db", "method"], as_index=False)["psnr_db"].mean()

    snrs = [2.0, 4.0, 6.0]
    x = np.arange(len(snrs))
    w = 0.15
    for idx, m in enumerate(abl_methods):
        vals = [float(piv[(piv["avg_snr_db"] == s) & (piv["method"] == m)]["psnr_db"].iloc[0]) for s in snrs]
        axes[0].bar(x + (idx - 2) * w, vals, w, label=LABELS[m], color=PALETTE[m])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"SNR = {int(s)} dB" for s in snrs])
    axes[0].set_ylabel("Mean PSNR (dB)")
    axes[0].set_ylim(0, 35.5)
    axes[0].set_title("(a) Component Ablation Study (Case A Multipath)", fontweight="bold")
    axes[0].legend(fontsize=7.5, ncol=2, loc="upper left")

    sub_a = df[df["channel_case"] == "case_a_multipath"]
    for m in ["jscc_uep_rcpc", "jscc_uep_ldpc", "separation_waterfilling", "eep_monolithic_spiht", "unprotected_jpeg"]:
        grp = sub_a[sub_a["method"] == m].groupby("avg_snr_db", as_index=False)["catastrophic_failure"].mean()
        axes[1].plot(grp["avg_snr_db"], grp["catastrophic_failure"] * 100.0, marker="o", linewidth=2.0, color=PALETTE[m], label=LABELS[m])
    axes[1].set_title("(b) Catastrophic Failure Rate (PSNR < 15 dB, Case A)", fontweight="bold")
    axes[1].set_xlabel("Average Channel SNR (dB)")
    axes[1].set_ylabel("Failure Rate (%)")
    axes[1].set_ylim(-4, 105)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_ablation_and_failure_rate.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig6_rd_and_wavelets(rd_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), dpi=200)
    ca = rd_df[rd_df["channel_case"] == "case_a_multipath"]
    specs = [
        ("jscc_uep_rcpc", "cdf97", "#0B6E4F", "-", "JSCC-UEP RCPC (CDF 9/7)"),
        ("jscc_uep_rcpc", "legall53", "#2E86AB", "--", "JSCC-UEP RCPC (LeGall 5/3)"),
        ("separation_waterfilling", "cdf97", "#4A4E69", "-.", "Water-filling + SPIHT"),
        ("eep_monolithic_spiht", "cdf97", "#D95D39", ":", "EEP Monolithic SPIHT"),
        ("unprotected_jpeg", "dct_jpeg", "#C1121F", ":", "Unprotected JPEG"),
    ]
    for m, wv, col, ls, lbl in specs:
        d = ca[(ca["method"] == m) & (ca["wavelet"] == wv)].groupby("target_bpp", as_index=False)["psnr_db"].mean()
        if not d.empty:
            axes[0].plot(d["target_bpp"], d["psnr_db"], marker="o", color=col, linestyle=ls, linewidth=2.0, label=lbl)
    axes[0].set_title("(a) Rate-Distortion Curve (Case A, SNR = 4 dB)", fontweight="bold")
    axes[0].set_xlabel("Total Channel Rate Budget (bpp)")
    axes[0].set_ylabel("Mean PSNR (dB)")
    axes[0].legend(fontsize=8.2)

    sub_wv = rd_df[(rd_df["method"] == "jscc_uep_rcpc") & (rd_df["target_bpp"].isin([0.5, 1.0]))]
    grp = sub_wv.groupby(["image", "wavelet"], as_index=False)["psnr_db"].mean()
    imgs = sorted(grp["image"].unique())
    x = np.arange(len(imgs))
    w = 0.35
    v97 = [float(grp[(grp["image"] == im) & (grp["wavelet"] == "cdf97")]["psnr_db"].iloc[0]) for im in imgs]
    v53 = [float(grp[(grp["image"] == im) & (grp["wavelet"] == "legall53")]["psnr_db"].iloc[0]) for im in imgs]
    axes[1].bar(x - w / 2, v97, w, label="CDF 9/7 (bior4.4)", color="#0B6E4F")
    axes[1].bar(x + w / 2, v53, w, label="LeGall 5/3 (bior2.2)", color="#2E86AB")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([im.capitalize() for im in imgs])
    axes[1].set_ylabel("Mean PSNR (dB)")
    axes[1].set_title("(b) Wavelet Basis Comparison (JSCC-UEP, SNR = 4 dB)", fontweight="bold")
    axes[1].legend(fontsize=8.5)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig6_rd_and_wavelets.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig7_per_image(df: pd.DataFrame) -> None:
    sub = df[(df["channel_case"] == "case_a_multipath") & (df["avg_snr_db"] == 4.0)]
    methods = ["jscc_uep_rcpc", "jscc_uep_ldpc", "separation_waterfilling", "eep_monolithic_spiht", "unprotected_jpeg"]
    grp = sub[sub["method"].isin(methods)].groupby(["image", "method"], as_index=False)["psnr_db"].mean()
    imgs = sorted(grp["image"].unique())

    fig, ax = plt.subplots(figsize=(13.2, 4.8), dpi=200)
    x = np.arange(len(imgs))
    w = 0.16
    for idx, m in enumerate(methods):
        vals = [float(grp[(grp["image"] == im) & (grp["method"] == m)]["psnr_db"].iloc[0]) for im in imgs]
        ax.bar(x + (idx - 2) * w, vals, w, label=LABELS[m], color=PALETTE[m])
    ax.set_xticks(x)
    ax.set_xticklabels([im.capitalize() for im in imgs])
    ax.set_ylabel("Mean PSNR (dB)")
    ax.set_ylim(0, 46)
    ax.set_title("Per-Image Grayscale Performance (Case A Urban Multipath Fading, SNR = 4 dB, 0.50 bpp)", fontweight="bold")
    ax.legend(fontsize=8.3, ncol=3, loc="upper right")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig7_per_image_breakdown.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig8_multispectral_and_rgb(rgb_df: pd.DataFrame, ms_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=200)

    # (a) Multispectral (8-band & 16-band) PSNR vs SNR (Case A)
    ms_a = ms_df[ms_df["channel_case"] == "case_a_multipath"]
    ms_styles = [
        ("Proposed JSCC-UEP (KLT + RCPC)", "#0B6E4F", "-", 2.5),
        ("JSCC-UEP (Indep. Bands + RCPC)", "#2E86AB", "--", 2.0),
        ("Water-filling + SPIHT (KLT)", "#4A4E69", "-.", 1.9),
        ("EEP SPIHT (Indep. Bands)", "#D95D39", ":", 2.0),
        ("Unprotected Per-Band JPEG (Scan)", "#F18F01", "--", 1.8),
        ("Unprotected Per-Band JPEG (Raw)", "#C1121F", ":", 1.8),
    ]
    for lbl, col, ls, lw in ms_styles:
        d = ms_a[ms_a["config_label"] == lbl].groupby("avg_snr_db", as_index=False)["psnr_db"].mean()
        if not d.empty:
            axes[0].plot(d["avg_snr_db"], d["psnr_db"], marker="o", color=col, linestyle=ls, linewidth=lw, label=lbl)
    axes[0].set_title("(a) Multispectral Cubes (8/16-Band) — PSNR", fontweight="bold")
    axes[0].set_xlabel("Average Channel SNR (dB)")
    axes[0].set_ylabel("Mean Cube PSNR (dB)")
    axes[0].legend(fontsize=7.3, loc="lower right")

    # (b) Multispectral Spectral Angle Mapper (SAM, lower is better)
    for lbl, col, ls, lw in ms_styles:
        d = ms_a[ms_a["config_label"] == lbl].groupby("avg_snr_db", as_index=False)["sam_deg"].mean()
        if not d.empty:
            axes[1].plot(d["avg_snr_db"], d["sam_deg"], marker="s", color=col, linestyle=ls, linewidth=lw, label=lbl)
    axes[1].set_title("(b) Multispectral Spectral Fidelity — SAM (°)", fontweight="bold")
    axes[1].set_xlabel("Average Channel SNR (dB)")
    axes[1].set_ylabel("Mean Spectral Angle Mapper (deg, ↓ better)")
    axes[1].legend(fontsize=7.3, loc="upper right")

    # (c) Color RGB (C=3): KLT vs YCbCr vs Independent vs Baselines across Case A
    rgb_a = rgb_df[rgb_df["channel_case"] == "case_a_multipath"]
    rgb_styles = [
        ("JSCC-UEP (KLT + RCPC)", "#0B6E4F", "-", 2.5),
        ("JSCC-UEP (YCbCr + RCPC)", "#1B998B", "--", 2.0),
        ("JSCC-UEP (Indep. RGB + RCPC)", "#2E86AB", ":", 2.0),
        ("Water-filling + SPIHT (KLT)", "#4A4E69", "-.", 1.9),
        ("EEP SPIHT (Indep. RGB)", "#D95D39", ":", 2.0),
        ("Unprotected JPEG (Scan)", "#F18F01", "--", 1.8),
    ]
    for lbl, col, ls, lw in rgb_styles:
        d = rgb_a[rgb_a["config_label"] == lbl].groupby("avg_snr_db", as_index=False)["psnr_db"].mean()
        if not d.empty:
            axes[2].plot(d["avg_snr_db"], d["psnr_db"], marker="o", color=col, linestyle=ls, linewidth=lw, label=lbl)
    axes[2].set_title("(c) Color RGB (C=3) Spectral Transform Comparison", fontweight="bold")
    axes[2].set_xlabel("Average Channel SNR (dB)")
    axes[2].set_ylabel("Mean RGB PSNR (dB)")
    axes[2].legend(fontsize=7.3, loc="lower right")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig8_multispectral_and_rgb.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig9_jpeg_analysis(jpeg_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7), dpi=200)
    for ax, case_id, title in [
        (axes[0], "case_a_multipath", "(a) Unprotected JPEG: Raw vs Header-Safe (Case A)"),
        (axes[1], "case_b_attenuation", "(b) Unprotected JPEG: Raw vs Header-Safe (Case B)"),
    ]:
        sub = jpeg_df[jpeg_df["channel_case"] == case_id]
        for m, col, lbl in [
            ("unprotected_jpeg", "#C1121F", "Raw Unprotected JPEG (PSNR)"),
            ("unprotected_jpeg_scan", "#F18F01", "Header-Safe Scan-Uncoded JPEG (PSNR)"),
        ]:
            g = sub[sub["method"] == m].groupby("avg_snr_db", as_index=False).agg(
                psnr=("psnr_db", "mean"), fail=("decode_failed", "mean")
            )
            ax.plot(g["avg_snr_db"], g["psnr"], marker="o", color=col, linewidth=2.2, label=lbl)
            ax2_vals = g["fail"] * 100.0
            if m == "unprotected_jpeg":
                ax_r = ax.twinx()
                ax_r.bar(g["avg_snr_db"], ax2_vals, width=0.85, color="#C1121F", alpha=0.18, label="Raw Header Parse Crash (%)")
                ax_r.set_ylabel("Header Parse Crash Rate (%)", color="#C1121F")
                ax_r.set_ylim(0, 110)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Average Channel SNR (dB)")
        ax.set_ylabel("Mean PSNR (dB)")
        ax.set_ylim(7, 24)
        ax.legend(fontsize=8.2, loc="center left")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig9_jpeg_header_vs_scan.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig10_rate_vs_error_across_noise(rate_df: pd.DataFrame) -> None:
    """2x3 chart: Rate vs. RMSE at fixed noise regimes (top) & RMSE vs. Increasing Noise across rates (bottom)."""
    methods_plot = [
        ("jscc_uep_rcpc", "Proposed JSCC-UEP (RCPC)", "#0B6E4F", "-", "o", 2.6),
        ("jscc_uep_ldpc", "Proposed JSCC-UEP (LDPC)", "#2E86AB", "-", "s", 1.9),
        ("separation_waterfilling", "Water-filling + SPIHT", "#4A4E69", "-.", "^", 1.8),
        ("eep_monolithic_spiht", "EEP SPIHT (Rc=1/2)", "#D95D39", "--", "d", 1.8),
        ("coded_jpeg_rcpc", "Coded JPEG (Rc=1/2 RCPC)", "#A23B72", ":", "v", 1.8),
        ("raw_pcm_rcpc", "Raw Uncompressed PCM (Rc=1/2)", "#6C757D", "--", "x", 1.7),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.6), dpi=200)

    # Top row: Rate vs Error (RMSE) at Low Noise (10 dB), Moderate Noise (4 dB), Severe Noise (0 dB)
    snr_panels = [
        (10.0, "(a) Low Noise (SNR = 10 dB, BER ≈ 0.011)"),
        (4.0, "(b) Moderate Noise (SNR = 4 dB, BER ≈ 0.049)"),
        (0.0, "(c) Severe Noise (SNR = 0 dB, BER ≈ 0.111)"),
    ]
    for col, (snr_val, title) in enumerate(snr_panels):
        ax = axes[0, col]
        sub = rate_df[rate_df["avg_snr_db"] == snr_val]
        for m, lbl, col_hex, ls, mk, lw in methods_plot:
            g = sub[sub["method"] == m].groupby("target_bpp", as_index=False)["rmse"].mean()
            if not g.empty:
                ax.plot(g["target_bpp"], g["rmse"], marker=mk, linestyle=ls, color=col_hex, linewidth=lw, markersize=5.2, label=lbl)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Total Channel Rate Budget (bpp)")
        ax.set_ylabel("Mean Reconstruction Error (RMSE ↓)")
        ax.set_xticks([0.25, 0.50, 0.75, 1.00, 1.25])
        ax.set_ylim(0, 122 if snr_val in (0.0, 4.0) else 22)

    # Bottom row: Image Error (RMSE) vs Increasing Noise (Decreasing SNR: 12 dB -> 0 dB) across Rates
    rate_panels = [
        (0.25, "(d) Increasing Noise @ 0.25 bpp (32× Net Comp.)"),
        (0.50, "(e) Increasing Noise @ 0.50 bpp (16× Net Comp.)"),
        (1.00, "(f) Increasing Noise @ 1.00 bpp (8× Net Comp.)"),
    ]
    for col, (bpp_val, title) in enumerate(rate_panels):
        ax = axes[1, col]
        sub = rate_df[rate_df["target_bpp"] == bpp_val]
        for m, lbl, col_hex, ls, mk, lw in methods_plot:
            g = sub[sub["method"] == m].groupby("avg_snr_db", as_index=False)["rmse"].mean().sort_values("avg_snr_db", ascending=False)
            if not g.empty:
                ax.plot(g["avg_snr_db"], g["rmse"], marker=mk, linestyle=ls, color=col_hex, linewidth=lw, markersize=5.2, label=lbl)
        ax.invert_xaxis()
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Increasing Channel Noise (SNR 12 dB → 0 dB)")
        ax.set_ylabel("Mean Reconstruction Error (RMSE ↓)")
        ax.set_xticks([12, 10, 8, 6, 4, 2, 0])
        ax.set_ylim(0, 118)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=6, fontsize=8.4, frameon=True)
    fig.suptitle(
        "Rate vs. Image Error Across Increasing Channel Noise (Case A Urban Multipath, Grayscale Benchmarks)",
        fontsize=13.0,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.89])
    fig.savefig(FIGURES_DIR / "fig10_rate_vs_error_across_noise.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig11_fec_selection_and_why(rate_df: pd.DataFrame, sched_df: pd.DataFrame) -> None:
    """1x3 chart explaining WHICH FEC and code rates were chosen across SNR/budgets/tiers and WHY."""
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.1), dpi=200)

    # (a) Effective Code Rate Rc = R_s / R_total vs Increasing Noise across budgets
    for bpp, col, ls in [
        (0.25, "#1B998B", "--"),
        (0.50, "#0B6E4F", "-"),
        (1.00, "#084C61", "-."),
    ]:
        g = (
            rate_df[(rate_df["method"] == "jscc_uep_rcpc") & (rate_df["target_bpp"] == bpp)]
            .groupby("avg_snr_db", as_index=False)["effective_fec_rate"]
            .mean()
            .sort_values("avg_snr_db", ascending=False)
        )
        axes[0].plot(g["avg_snr_db"], g["effective_fec_rate"], marker="o", linewidth=2.2, color=col, linestyle=ls, label=f"RCPC UEP @ {bpp:.2f} bpp")

    g_ldpc = (
        rate_df[(rate_df["method"] == "jscc_uep_ldpc") & (rate_df["target_bpp"] == 0.50)]
        .groupby("avg_snr_db", as_index=False)["effective_fec_rate"]
        .mean()
        .sort_values("avg_snr_db", ascending=False)
    )
    axes[0].plot(g_ldpc["avg_snr_db"], g_ldpc["effective_fec_rate"], marker="s", linewidth=2.0, color="#2E86AB", linestyle=":", label="LDPC UEP @ 0.50 bpp")
    axes[0].axhline(0.50, color="#D95D39", linestyle="--", linewidth=1.4, label="Fixed EEP / Water-fill (Rc=0.50)")
    axes[0].invert_xaxis()
    axes[0].set_xticks([12, 10, 8, 6, 4, 2, 0])
    axes[0].set_ylim(0.25, 0.95)
    axes[0].set_title("(a) Chosen Effective FEC Rate vs. Increasing Noise", fontweight="bold")
    axes[0].set_xlabel("Increasing Channel Noise (SNR 12 dB → 0 dB)")
    axes[0].set_ylabel("Effective Code Rate R_c = R_s / R_total")
    axes[0].legend(fontsize=7.6, loc="lower left")

    # (b) Per-Tier Chosen RCPC Rate Heatmap on Lena @ 0.50 bpp across Increasing Noise
    sub_h = sched_df[(sched_df["method"] == "jscc_uep_rcpc") & (sched_df["target_bpp"] == 0.50)].copy()
    snrs_desc = [12.0, 10.0, 8.0, 6.0, 4.0, 2.0, 0.0]
    tiers_sorted = sorted(sub_h["tier_idx"].unique())
    tier_lbls = ["T1 (LL)", "T2 (Coarse)", "T3 (Mid)", "T4 (Fine)", "T5 (Finest)", "T6 (HH1)"]
    mat_val = np.zeros((len(tiers_sorted), len(snrs_desc)), dtype=float)
    annot_txt = [["" for _ in snrs_desc] for _ in tiers_sorted]
    for r_i, t_idx in enumerate(tiers_sorted):
        for c_i, s_val in enumerate(snrs_desc):
            row = sub_h[(sub_h["tier_idx"] == t_idx) & (sub_h["avg_snr_db"] == s_val)].iloc[0]
            if int(row["source_bits"]) <= 0:
                mat_val[r_i, c_i] = 0.0
                annot_txt[r_i][c_i] = "Pruned"
            else:
                mat_val[r_i, c_i] = float(row["fec_rate_val"])
                annot_txt[r_i][c_i] = str(row["fec_rate_label"])

    sns.heatmap(
        mat_val,
        ax=axes[1],
        cmap="YlGn",
        vmin=0.0,
        vmax=1.0,
        annot=np.array(annot_txt),
        fmt="",
        cbar_kws={"label": "Chosen FEC Code Rate (0 = Pruned)"},
        xticklabels=[f"{int(s)} dB" for s in snrs_desc],
        yticklabels=tier_lbls[: len(tiers_sorted)],
        linewidths=0.6,
        linecolor="#CCCCCC",
        annot_kws={"fontsize": 8.0, "fontweight": "bold"},
    )
    axes[1].set_title("(b) Per-Tier RCPC Allocation & Pruning (Lena, 0.50 bpp)", fontweight="bold")
    axes[1].set_xlabel("Increasing Channel Noise (SNR 12 dB → 0 dB)")
    axes[1].set_ylabel("DWT Priority Tier (Coarse → Fine)")

    # (c) Why RCPC Beats Short-Block LDPC: RMSE advantage across 0.50 & 1.00 bpp
    for bpp, ls, alpha_lw in [(0.50, "-", 2.3), (1.00, "--", 2.0)]:
        r_rcpc = rate_df[(rate_df["method"] == "jscc_uep_rcpc") & (rate_df["target_bpp"] == bpp)].groupby("avg_snr_db", as_index=False)["rmse"].mean().sort_values("avg_snr_db", ascending=False)
        r_ldpc = rate_df[(rate_df["method"] == "jscc_uep_ldpc") & (rate_df["target_bpp"] == bpp)].groupby("avg_snr_db", as_index=False)["rmse"].mean().sort_values("avg_snr_db", ascending=False)
        axes[2].plot(r_rcpc["avg_snr_db"], r_rcpc["rmse"], marker="o", linewidth=alpha_lw, linestyle=ls, color="#0B6E4F", label=f"RCPC (Kc=5, Viterbi) @ {bpp:.2f} bpp")
        axes[2].plot(r_ldpc["avg_snr_db"], r_ldpc["rmse"], marker="s", linewidth=alpha_lw, linestyle=ls, color="#2E86AB", label=f"LDPC (N=240, MinSum BP) @ {bpp:.2f} bpp")
    axes[2].invert_xaxis()
    axes[2].set_xticks([12, 10, 8, 6, 4, 2, 0])
    axes[2].set_title("(c) Why RCPC (Kc=5) Beats Short-Block LDPC (N=240)", fontweight="bold")
    axes[2].set_xlabel("Increasing Channel Noise (SNR 12 dB → 0 dB)")
    axes[2].set_ylabel("Mean Reconstruction Error (RMSE ↓)")
    axes[2].legend(fontsize=7.6, loc="upper left")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig11_fec_selection_and_why.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig12_compression_post_fec_benefit(comp_df: pd.DataFrame, rate_df: pd.DataFrame) -> None:
    """1x3 chart showing data compression remains superior EVEN AFTER paying FEC parity overhead."""
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.0), dpi=200)

    # (a) Clean Noiseless Compression Mechanisms: RMSE vs Net Post-FEC Compression Ratio (x vs 8 bpp Raw)
    mech_specs = [
        ("Raw Spatial PCM + RCPC (Rc=1/2)", "#6C757D", "--", "x"),
        ("Coded JPEG + RCPC (Rc=1/2)", "#A23B72", ":", "v"),
        ("EEP DWT-SPIHT + RCPC (Rc=1/2)", "#D95D39", "-.", "d"),
        ("JPEG DCT (Clean Source Rc=1)", "#F18F01", "--", "^"),
        ("Proposed Tiered DWT-Quadtree + RCPC UEP (60 dB)", "#0B6E4F", "-", "o"),
        ("2D-DWT SPIHT (Clean Source Rc=1)", "#2E86AB", ":", "s"),
    ]
    clean_m = comp_df.groupby(["mechanism", "target_bpp"], as_index=False)[["post_fec_net_compression_ratio", "rmse"]].mean()
    for mech, col, ls, mk in mech_specs:
        d = clean_m[clean_m["mechanism"] == mech].sort_values("target_bpp")
        if not d.empty:
            short_lbl = mech.replace(" (Clean Source Rc=1)", " (No FEC)").replace(" (60 dB)", "")
            axes[0].plot(d["target_bpp"], d["rmse"], marker=mk, linestyle=ls, color=col, linewidth=2.0, label=short_lbl)
    axes[0].set_title("(a) Compression Error Even After FEC Overhead (Clean)", fontweight="bold")
    axes[0].set_xlabel("Total Channel Budget bpp (32× @ 0.25 → 5.3× @ 1.50)")
    axes[0].set_ylabel("Mean Error RMSE (↓ Better)")
    axes[0].set_xticks([0.25, 0.50, 1.00, 1.50])
    axes[0].legend(fontsize=7.1, loc="upper right")

    # (b) Noisy Comparison at Severe/Moderate Noise (SNR=2 dB, 0.50 bpp = 16x Net Compression)
    sub_n = rate_df[(rate_df["avg_snr_db"] == 2.0) & (rate_df["target_bpp"] == 0.50)]
    comp_methods = [
        ("jscc_uep_rcpc", "DWT+Quad.\nJSCC-UEP\n(RCPC)", "#0B6E4F"),
        ("raw_pcm_rcpc", "Raw PCM\n(Rc=1/2\nRCPC)", "#6C757D"),
        ("separation_waterfilling", "Water-fill\n+ SPIHT\n(Rc=1/2)", "#4A4E69"),
        ("eep_monolithic_spiht", "EEP\nSPIHT\n(Rc=1/2)", "#D95D39"),
        ("unprotected_jpeg", "Unprot.\nJPEG\n(Rc=1)", "#C1121F"),
        ("coded_jpeg_rcpc", "Coded\nJPEG\n(Rc=1/2)", "#A23B72"),
    ]
    vals_rmse = [float(sub_n[sub_n["method"] == m]["rmse"].mean()) for m, _, _ in comp_methods]
    bars = axes[1].bar(range(len(comp_methods)), vals_rmse, color=[c for _, _, c in comp_methods], width=0.56)
    for rect, v in zip(bars, vals_rmse):
        axes[1].text(rect.get_x() + rect.get_width() / 2.0, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[1].set_xticks(range(len(comp_methods)))
    axes[1].set_xticklabels([l for _, l, _ in comp_methods], fontsize=7.8)
    axes[1].set_ylabel("Mean Image Error RMSE (↓ Better)")
    axes[1].set_ylim(0, max(vals_rmse) * 1.16)
    axes[1].set_title("(b) Mechanisms @ 0.50 bpp (16× Net Comp., SNR = 2 dB)", fontweight="bold")

    # (c) Bit Budget Breakdown: Source vs FEC Parity vs Uncompressed Raw (16.0 bpp @ Rc=1/2)
    g_stk = (
        rate_df[(rate_df["method"] == "jscc_uep_rcpc") & (rate_df["target_bpp"] == 1.00)]
        .groupby("avg_snr_db", as_index=False)[["source_bpp", "actual_channel_bpp"]]
        .mean()
        .sort_values("avg_snr_db", ascending=False)
    )
    x_s = np.arange(len(g_stk))
    src_b = g_stk["source_bpp"].to_numpy()
    par_b = np.maximum(0.0, g_stk["actual_channel_bpp"].to_numpy() - src_b)
    axes[2].bar(x_s, src_b, width=0.55, color="#2E86AB", label="Compressed Source Bits (R_s)")
    axes[2].bar(x_s, par_b, width=0.55, bottom=src_b, color="#0B6E4F", label="RCPC Parity Overhead (R_ch - R_s)")
    for xi, tot in zip(x_s, src_b + par_b):
        axes[2].text(xi, tot + 0.03, f"{8.0/tot:.1f}×\nnet", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0B3B2E")
    axes[2].set_xticks(x_s)
    axes[2].set_xticklabels([f"{int(s)} dB" for s in g_stk["avg_snr_db"]])
    axes[2].set_ylim(0, 1.32)
    axes[2].set_title("(c) Source + FEC Budget Split (1.00 bpp vs 16.0 bpp Raw+FEC)", fontweight="bold")
    axes[2].set_xlabel("Increasing Channel Noise (SNR 12 dB → 0 dB)")
    axes[2].set_ylabel("Bits per Pixel (bpp)")
    axes[2].legend(fontsize=7.8, loc="upper right")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig12_compression_post_fec_benefit.png", bbox_inches="tight")
    plt.close(fig)


def plot_fig13_multispectral_rate_vs_noise(ms_rate_df: pd.DataFrame) -> None:
    """1x3 chart for Multispectral (8-band) Rate x Increasing Noise & Spectral SAM trade-off."""
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0), dpi=200)
    styles = [
        ("Proposed JSCC-UEP (KLT + RCPC)", "#0B6E4F", "-", "o", 2.5),
        ("JSCC-UEP (Indep. Bands + RCPC)", "#2E86AB", "--", "s", 1.9),
        ("EEP SPIHT (Indep. Bands)", "#D95D39", "-.", "d", 1.9),
        ("Coded Per-Band JPEG (Rc=1/2)", "#A23B72", ":", "v", 1.8),
        ("Raw Uncompressed PCM (Rc=1/2)", "#6C757D", "--", "x", 1.8),
    ]

    # (a) Rate vs Cube RMSE @ Low Noise (10 dB) vs Severe Noise (0 dB)
    for snr_v, alpha_ls in [(0.0, "-"), (10.0, "--")]:
        sub = ms_rate_df[ms_rate_df["avg_snr_db"] == snr_v]
        for lbl, col, _, mk, lw in styles:
            if snr_v == 10.0 and lbl not in ("Proposed JSCC-UEP (KLT + RCPC)", "Raw Uncompressed PCM (Rc=1/2)"):
                continue
            d = sub[sub["config_label"] == lbl].groupby("target_bpp", as_index=False)["rmse"].mean()
            if not d.empty:
                axes[0].plot(
                    d["target_bpp"], d["rmse"], marker=mk, color=col, linestyle=alpha_ls, linewidth=lw,
                    label=f"{lbl.replace(' (Rc=1/2)', '')} ({int(snr_v)} dB)"
                )
    axes[0].set_title("(a) Multispectral Rate vs. Cube Error (0 dB vs 10 dB)", fontweight="bold")
    axes[0].set_xlabel("Channel Rate Budget (bpp / band)")
    axes[0].set_ylabel("Mean Cube RMSE (↓ Better)")
    axes[0].set_xticks([0.25, 0.50, 1.00])
    axes[0].set_ylim(0, 108)
    axes[0].legend(fontsize=6.9, loc="upper right", ncol=2)

    # (b) Cube RMSE vs Increasing Noise (10 dB -> 0 dB) at 0.50 bpp/band (16x Net Compression)
    sub_b = ms_rate_df[ms_rate_df["target_bpp"] == 0.50]
    for lbl, col, ls, mk, lw in styles:
        d = sub_b[sub_b["config_label"] == lbl].groupby("avg_snr_db", as_index=False)["rmse"].mean().sort_values("avg_snr_db", ascending=False)
        if not d.empty:
            axes[1].plot(d["avg_snr_db"], d["rmse"], marker=mk, color=col, linestyle=ls, linewidth=lw, label=lbl)
    axes[1].invert_xaxis()
    axes[1].set_xticks([10, 8, 6, 4, 2, 0])
    axes[1].set_title("(b) Multispectral Error vs. Increasing Noise (0.50 bpp/band)", fontweight="bold")
    axes[1].set_xlabel("Increasing Channel Noise (SNR 10 dB → 0 dB)")
    axes[1].set_ylabel("Mean Cube RMSE (↓ Better)")
    axes[1].legend(fontsize=7.3, loc="upper left")

    # (c) Spectral Fidelity SAM (deg) for Proposed KLT+RCPC vs Indep & Baselines across Rates
    for bpp, col, ls in [(0.25, "#1B998B", "--"), (0.50, "#0B6E4F", "-"), (1.00, "#084C61", "-.")]:
        d = ms_rate_df[(ms_rate_df["config_label"] == "Proposed JSCC-UEP (KLT + RCPC)") & (ms_rate_df["target_bpp"] == bpp)].groupby("avg_snr_db", as_index=False)["sam_deg"].mean().sort_values("avg_snr_db", ascending=False)
        axes[2].plot(d["avg_snr_db"], d["sam_deg"], marker="o", color=col, linestyle=ls, linewidth=2.2, label=f"Proposed KLT+RCPC @ {bpp:.2f} bpp/b")
    for lbl, col, ls in [("EEP SPIHT (Indep. Bands)", "#D95D39", ":"), ("Raw Uncompressed PCM (Rc=1/2)", "#6C757D", "--")]:
        d = ms_rate_df[(ms_rate_df["config_label"] == lbl) & (ms_rate_df["target_bpp"] == 0.50)].groupby("avg_snr_db", as_index=False)["sam_deg"].mean().sort_values("avg_snr_db", ascending=False)
        axes[2].plot(d["avg_snr_db"], d["sam_deg"], marker="s", color=col, linestyle=ls, linewidth=1.8, label=f"{lbl} @ 0.50 bpp/b")
    axes[2].invert_xaxis()
    axes[2].set_xticks([10, 8, 6, 4, 2, 0])
    axes[2].set_title("(c) Spectral Angle Error (SAM°) vs. Increasing Noise", fontweight="bold")
    axes[2].set_xlabel("Increasing Channel Noise (SNR 10 dB → 0 dB)")
    axes[2].set_ylabel("Mean Spectral Angle Mapper (deg, ↓ Better)")
    axes[2].legend(fontsize=7.2, loc="upper left")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "fig13_multispectral_rate_vs_noise.png", bbox_inches="tight")
    plt.close(fig)


def build_comprehensive_markdown(
    snr_summary: pd.DataFrame,
    rd_df: pd.DataFrame,
    rgb_df: pd.DataFrame,
    ms_df: pd.DataFrame,
    jpeg_df: pd.DataFrame,
    allocs: List[Dict],
    ms_allocs: List[Dict],
    manifest: Dict,
) -> None:
    lines: List[str] = []
    lines.append("# Comprehensive Research Report: Spectrum-Agnostic JSCC with Unequal Error Protection (UEP)")
    lines.append("")
    lines.append("**Author:** Harsh Kapoor (`harsh.kapoor@research.iiit.ac.in`, Roll No. `2023112004`)  ")
    lines.append("**Affiliation:** Signal Processing and Communication Research Centre, IIIT Hyderabad  ")
    lines.append("**Scope:** Grayscale ($C=1$), Color RGB ($C=3$), and Multispectral Remote Sensing ($C=8, 16$) Image Transmission over Heterogeneous OFDM Channels")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Executive Summary")
    lines.append(
        "This document consolidates the complete theoretical formulation, dataset inventory, algorithmic architecture, "
        "experimental results, ablations, and visual artifact analyses for the classical Joint Source-and-Channel Coding (JSCC) "
        "framework with Unequal Error Protection (UEP). The transceiver generalizes seamlessly across arbitrary spatial dimensions "
        "and spectral band counts ($C=1, 3, 8, 16$) by combining:"
    )
    lines.append("- **Spectral Decorrelation**: Karhunen-Loève Transform (KLT/PCA) or ITU-R BT.601 YCbCr (for $C=3$) or independent per-band coding.")
    lines.append("- **Multi-level 2D-DWT**: `CDF 9/7` (`bior4.4`) and `LeGall 5/3` (`bior2.2`) with edge-padding for arbitrary dimensions.")
    lines.append("- **Progressive Source Coding**: Exact Said & Pearlman (1996) SPIHT and Error-Contained Subband-Tiered Quadtree SPIHT with 16-bit CRC packet isolation.")
    lines.append("- **Discrete Lagrangian R-D UEP Allocator**: Joint optimization of per-tier source bit budgets $\\{R_{s,i}\\}$, variable FEC rates $\\{R_{c,i}\\}$, and priority-sorted OFDM subcarrier bands ($p_1 \\le \\dots \\le p_K$).")
    lines.append("- **Variable-Rate FEC**: Hagenauer (1988) RCPC ($K_c=5, P=8$) with Soft-Decision Viterbi decoding and Short-Block Systematic LDPC ($N=240$, Normalized Min-Sum BP).")
    lines.append("")

    # Section 2: Complete Dataset Inventory
    lines.append("## 2. Real Benchmark Datasets & Provenance")
    lines.append("All raw downloads are preserved in `data/raw/`, standardized cubes in `data/benchmarks/`, `data/color/`, and `data/multispectral/`, with SHA-256 verification in `data/dataset_manifest.json`.")
    lines.append("")
    lines.append("### 2.1 Grayscale Benchmarks (`data/benchmarks/`, 512×512×1)")
    lines.append("| Image | Shape | Source | Download / Citation Link |")
    lines.append("| :--- | :---: | :--- | :--- |")
    for item in manifest.get("images", []):
        lines.append(f"| `{item['name']}` | `{item['standardized_size']}` | {item['source_label']} | [link]({item['download_url']}) |")
    lines.append("")
    lines.append("### 2.2 Color RGB Benchmarks (`data/color/`, 512×512×3)")
    lines.append("| Image | Shape | Source | Download / Citation Link |")
    lines.append("| :--- | :---: | :--- | :--- |")
    for item in manifest.get("color_images", []):
        lines.append(f"| `{item['name']}` | `{item['standardized_size']}` | {item['source_label']} | [link]({item['download_url']}) |")
    lines.append("")
    lines.append("### 2.3 Multispectral Remote Sensing Benchmarks (`data/multispectral/`, C=8 & C=16)")
    lines.append("| Dataset Cube | Original Cube | Standardized Shape | Source | Download / Citation Link |")
    lines.append("| :--- | :---: | :---: | :--- | :--- |")
    for item in manifest.get("multispectral_cubes", []):
        lines.append(f"| `{item['name']}` | `{item['original_shape']}` | `{item['standardized_shape']}` | {item['source_label']} | [link]({item['download_url']}) |")
    lines.append("")

    # Section 3: Unprotected JPEG Behavior Analysis
    lines.append("## 3. Why Unprotected Raw JPEG Collapses to Gray (and Header-Safe vs. Raw Scan Analysis)")
    lines.append(
        "A key empirical observation in Baseline 2 (**Unprotected JPEG**) is that raw uncoded JPEG transmission "
        "frequently renders as a solid mid-gray image (`PSNR ≈ 13.78 dB` average, `14.50 dB` on Lena) even at moderate-to-high average SNR (`6–12 dB`). "
        "This behavior is **physically authentic and intentional**:\n"
        "1. **Header Sensitivity**: The first ~400–600 bytes of a JPEG file carry critical structural markers (`SOI 0xFFD8`, `DQT`, `DHT` Huffman tables, `SOF0`, `SOS`). Under cyclic OFDM subcarrier mapping (`k = bit_idx mod 64`), even at 8–12 dB average SNR, deep multipath notches (Case A) or edge path-loss subcarriers (Case B) inject bit errors into those header bytes, causing `libjpeg` to fail parsing (`OSError`) and fall back to mid-gray (`128.0`).\n"
        "2. **Header-Safe Scan-Uncoded Comparison (`unprotected_jpeg_scan`)**: To separate header collapse from entropy-scan vulnerability, we also evaluated JPEG when headers are intact and only the DCT scan payload faces uncoded OFDM noise (`results/metrics/jpeg_header_vs_scan.csv`, `results/figures/fig9_jpeg_header_vs_scan.png`)."
    )
    lines.append("")
    j_sum = jpeg_df.groupby(["channel_case", "avg_snr_db", "method"], as_index=False).agg(
        psnr=("psnr_db", "mean"), crash=("decode_failed", "mean")
    )
    lines.append("| Channel Case | Avg SNR | Raw JPEG PSNR (Crash %) | Header-Safe Scan-Uncoded JPEG PSNR |")
    lines.append("| :--- | :---: | :---: | :---: |")
    for case_id in ("case_a_multipath", "case_b_attenuation"):
        for s in (0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0):
            r_raw = j_sum[(j_sum["channel_case"] == case_id) & (j_sum["avg_snr_db"] == s) & (j_sum["method"] == "unprotected_jpeg")]
            r_scn = j_sum[(j_sum["channel_case"] == case_id) & (j_sum["avg_snr_db"] == s) & (j_sum["method"] == "unprotected_jpeg_scan")]
            if not r_raw.empty and not r_scn.empty:
                lines.append(
                    f"| `{case_id}` | {s:.0f} dB | {r_raw['psnr'].iloc[0]:.2f} dB ({r_raw['crash'].iloc[0]*100:.0f}%) | {r_scn['psnr'].iloc[0]:.2f} dB |"
                )
    lines.append("")

    # Section 4: Grayscale Benchmark Results
    lines.append("## 4. Grayscale Benchmark Results (7 Images × 5 Monte Carlo Trials, 0.50 bpp)")
    for idx, (case_id, title) in enumerate([
        ("case_a_multipath", "Case A: Urban Multipath Fading"),
        ("case_b_attenuation", "Case B: Distance-based Attenuation"),
    ], start=1):
        lines.append(f"### 4.{idx} {title}")
        lines.append("| Method | SNR 0 dB | SNR 2 dB | SNR 4 dB | SNR 8 dB | Fail Rate @ 2 dB |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        sub = snr_summary[snr_summary["channel_case"] == case_id]
        for m in [
            "jscc_uep_rcpc", "jscc_uep_ldpc", "ablation_fec_only", "ablation_map_only",
            "eep_tiered_spiht", "separation_waterfilling", "eep_monolithic_spiht", "unprotected_jpeg",
        ]:
            cells = [LABELS[m]]
            for s in (0.0, 2.0, 4.0, 8.0):
                r = sub[(sub["method"] == m) & (sub["avg_snr_db"] == s)]
                cells.append(f"{r['mean_psnr_db'].iloc[0]:.2f} dB ({r['mean_ssim'].iloc[0]:.3f})" if not r.empty else "—")
            r2 = sub[(sub["method"] == m) & (sub["avg_snr_db"] == 2.0)]
            cells.append(f"{r2['catastrophic_rate'].iloc[0]*100:.1f}%" if not r2.empty else "—")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")

    # Section 5: Multispectral & Color RGB Results
    lines.append("## 5. Arbitrary-Spectrum Generalization: Color RGB (C=3) & Multispectral (C=8, 16)")
    lines.append(
        "By applying Karhunen-Loève Transform (KLT) spectral decorrelation prior to 2D-DWT + Tiered Quadtree SPIHT, "
        "the Lagrangian optimizer ranks **all $M = 6C$ spectral-spatial tiers** by MSE sensitivity $\\Delta D_i$ and protects "
        "high-eigenvalue coarse modes (`PC1-LL`, `PC2-LL`) with strong FEC on top subcarriers while gracefully attenuating minor spectral details."
    )
    lines.append("")
    lines.append("### 5.1 Multispectral Remote Sensing Summary (`indian_pines_8band`, `indian_pines_16band`, `pavia_urban_8band`, `salinas_8band`, 0.50 bpp/band)")
    ms_sum = ms_df.groupby(["channel_case", "avg_snr_db", "config_label"], as_index=False).agg(
        psnr=("psnr_db", "mean"), ssim=("ssim", "mean"), sam=("sam_deg", "mean"), ergas=("ergas", "mean")
    )
    lines.append("| Channel Case | SNR | Configuration | Cube PSNR | Mean Band SSIM | SAM (°, ↓) | ERGAS (↓) |")
    lines.append("| :--- | :---: | :--- | :---: | :---: | :---: | :---: |")
    for case_id in ("case_a_multipath", "case_b_attenuation"):
        for s in (0.0, 2.0, 4.0, 8.0):
            sub = ms_sum[(ms_sum["channel_case"] == case_id) & (ms_sum["avg_snr_db"] == s)].sort_values("psnr", ascending=False)
            for _, r in sub.iterrows():
                lines.append(
                    f"| `{case_id}` | {s:.0f} dB | {r['config_label']} | **{r['psnr']:.2f} dB** | {r['ssim']:.4f} | {r['sam']:.2f}° | {r['ergas']:.2f} |"
                )
    lines.append("")

    lines.append("### 5.2 Color RGB Summary (`lena_color`, `peppers_color`, `mandrill_color`, `astronaut_color`, Case A, 0.50 bpp/band)")
    rgb_sum = rgb_df[rgb_df["channel_case"] == "case_a_multipath"].groupby(["avg_snr_db", "config_label"], as_index=False).agg(
        psnr=("psnr_db", "mean"), ssim=("ssim", "mean"), sam=("sam_deg", "mean")
    )
    lines.append("| Avg SNR | Configuration | RGB PSNR | Mean SSIM | SAM (°, ↓) |")
    lines.append("| :---: | :--- | :---: | :---: | :---: |")
    for s in (0.0, 2.0, 4.0, 8.0):
        sub = rgb_sum[rgb_sum["avg_snr_db"] == s].sort_values("psnr", ascending=False)
        for _, r in sub.iterrows():
            lines.append(f"| {s:.0f} dB | {r['config_label']} | **{r['psnr']:.2f} dB** | {r['ssim']:.4f} | {r['sam']:.2f}° |")
    lines.append("")

    # Section 6: Lagrangian Allocations
    lines.append("## 6. Discrete Lagrangian UEP Allocation Snapshots")
    ex_a = next((x for x in allocs if x["channel_case"] == "case_a_multipath" and x["avg_snr_db"] == 4.0), allocs[0])
    lines.append(f"### 6.1 Grayscale `lena` (Case A, SNR = 4.0 dB, $\\lambda^* = {ex_a['lambda_star']:.6f}$, PSNR = {ex_a['actual_psnr_db']:.2f} dB)")
    lines.append("| Priority Tier | Source Bits $R_{s,i}$ | RCPC Rate $R_{c,i}$ | Channel Bits | Subcarriers | Eff. SNR | $\\Delta D_i$ |")
    lines.append("| :--- | ---: | :---: | ---: | ---: | ---: | ---: |")
    for t in ex_a["tiers"]:
        lines.append(f"| `{t['tier']}` | {t['source_bits']:,} | `{t['fec_rate']}` | {t['channel_bits']:,} | {t['n_subcarriers']} | {t['eff_snr_db']:.2f} dB | {t['delta_d_mse']:.2f} |")
    lines.append("")

    if ms_allocs:
        ms_ex = ms_allocs[0]
        lines.append(f"### 6.2 Multispectral `pavia_urban_8band` (KLT Top 10 Ranked Tiers, Case A, SNR = 4.0 dB, PSNR = {ms_ex['actual_psnr_db']:.2f} dB, SAM = {ms_ex['actual_sam_deg']:.2f}°)")
        lines.append("| Spectral-Spatial Tier | Source Bits | RCPC Rate | Eff. SNR | $\\Delta D_i$ |")
        lines.append("| :--- | ---: | :---: | ---: | ---: |")
        for t in ms_ex["top_10_tiers"]:
            lines.append(f"| `{t['tier']}` | {t['source_bits']:,} | `{t['fec_rate']}` | {t['eff_snr_db']:.2f} dB | {t['delta_d_mse']:.2f} |")
        lines.append("")

    # Section 7: Figures & Visuals Index
    lines.append("## 7. Generated Figures & Visual Catalog")
    lines.append("### Analytical Plots (`results/figures/`)")
    for p in sorted(FIGURES_DIR.glob("*.png")):
        lines.append(f"- [{p.name}](../results/figures/{p.name})")
    lines.append("")
    lines.append("### Visual Reconstruction Grids (`results/visuals/`)")
    for p in sorted(VISUALS_DIR.glob("*.png")):
        lines.append(f"- [{p.name}](../results/visuals/{p.name})")
    lines.append("")

    doc_dir = PROJECT_ROOT / "documentation"
    doc_dir.mkdir(parents=True, exist_ok=True)
    (doc_dir / "report.md").write_text("\n".join(lines) + "\n")


def build_pdf_report(
    snr_summary: pd.DataFrame,
    ms_df: pd.DataFrame,
    rgb_df: pd.DataFrame,
    jpeg_df: pd.DataFrame,
) -> None:
    """Export a clean multi-page standalone PDF research report to results/JSCC_UEP_Research_Report.pdf."""
    pdf_path = RESULTS_DIR / "JSCC_UEP_Research_Report.pdf"
    with PdfPages(pdf_path) as pdf:
        # Page 1: Title + Executive Summary + Key Tables
        fig = plt.figure(figsize=(11, 8.5), dpi=150)
        fig.patch.set_facecolor("white")
        ax = fig.add_axes([0.05, 0.05, 0.9, 0.9])
        ax.axis("off")

        ax.text(0.5, 0.95, "Analyzing JSCC: Joint Source-and-Channel Coding Techniques\nfor Unequal Channel Error Probabilities",
                ha="center", va="top", fontsize=15, fontweight="bold", color="#0B3B2E")
        ax.text(0.5, 0.86, "Harsh Kapoor (Roll No. 2023112004) — Signal Processing and Communication Research Centre, IIIT Hyderabad",
                ha="center", va="top", fontsize=10, color="#444444")

        summary_txt = (
            "1. Scope & Datasets:\n"
            "   • Grayscale (512×512×1): Lena, Barbara, Cameraman, Peppers, Mandrill, Boat, House (USC-SIPI / CMU / MIT)\n"
            "   • Color RGB (512×512×3): Lena Color, Peppers Color, Mandrill Color, Astronaut\n"
            "   • Multispectral (8/16-Band Remote Sensing): AVIRIS Indian Pines (145×145×8 & 16), ROSIS Pavia University (256×256×8), AVIRIS Salinas (256×217×8)\n\n"
            "2. Architecture:\n"
            "   • Spectrum-Agnostic Spectral Decorrelation (KLT/PCA, YCbCr, Independent) + L-level 2D-DWT (CDF 9/7 & LeGall 5/3)\n"
            "   • Said & Pearlman (1996) SPIHT + Error-Contained Subband-Tiered Quadtree SPIHT (16-bit CRC per tier)\n"
            "   • Discrete Lagrangian R-D UEP Allocator + Hagenauer RCPC (Kc=5, P=8) / Short-Block LDPC (N=240) + Sorted OFDM Mapping"
        )
        ax.text(0.02, 0.80, summary_txt, ha="left", va="top", fontsize=9.2, linespacing=1.45, family="sans-serif")

        # Embedded summary table (Case A Grayscale + Multispectral @ 0, 2, 4 dB)
        ca = snr_summary[snr_summary["channel_case"] == "case_a_multipath"]
        ms_a = ms_df[ms_df["channel_case"] == "case_a_multipath"].groupby(["avg_snr_db", "config_label"], as_index=False).agg(psnr=("psnr_db", "mean"), sam=("sam_deg", "mean"))

        tbl_rows = []
        for m in ["jscc_uep_rcpc", "jscc_uep_ldpc", "ablation_fec_only", "separation_waterfilling", "eep_monolithic_spiht", "unprotected_jpeg"]:
            v0 = ca[(ca["method"] == m) & (ca["avg_snr_db"] == 0.0)]["mean_psnr_db"].iloc[0]
            v2 = ca[(ca["method"] == m) & (ca["avg_snr_db"] == 2.0)]["mean_psnr_db"].iloc[0]
            v4 = ca[(ca["method"] == m) & (ca["avg_snr_db"] == 4.0)]["mean_psnr_db"].iloc[0]
            f2 = ca[(ca["method"] == m) & (ca["avg_snr_db"] == 2.0)]["catastrophic_rate"].iloc[0] * 100.0
            tbl_rows.append([LABELS[m], f"{v0:.2f} dB", f"{v2:.2f} dB", f"{v4:.2f} dB", f"{f2:.1f}%"])

        ax_tbl = fig.add_axes([0.06, 0.14, 0.88, 0.34])
        ax_tbl.axis("off")
        ax_tbl.set_title("Grayscale Benchmark Summary (Case A Urban Multipath, 7 Images × 5 MC Trials, 0.50 bpp)", fontsize=10.5, fontweight="bold", loc="left")
        tbl = ax_tbl.table(
            cellText=tbl_rows,
            colLabels=["Method", "SNR = 0 dB", "SNR = 2 dB", "SNR = 4 dB", "Fail Rate @ 2 dB"],
            loc="center",
            cellLoc="center",
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9)
        tbl.scale(1.0, 1.55)
        for c_i in range(5):
            tbl[0, c_i].set_facecolor("#0B6E4F")
            tbl[0, c_i].set_text_props(color="white", fontweight="bold")
            tbl[1, c_i].set_facecolor("#E6F4EA")

        pdf.savefig(fig)
        plt.close(fig)

        # Page 2+: Embed all 9 analytical figures + key visual comparison grids
        all_imgs = sorted(FIGURES_DIR.glob("*.png")) + [
            VISUALS_DIR / "compare_lena_case_a_snr2.png",
            VISUALS_DIR / "compare_jpeg_modes_lena_case_a_snr6.png",
            VISUALS_DIR / "compare_rgb_lena_color_case_a_snr4.png",
            VISUALS_DIR / "compare_ms_pavia_urban_8band_case_a_snr4.png",
            VISUALS_DIR / "compare_ms_indian_pines_8band_case_a_snr4.png",
        ]
        for img_path in all_imgs:
            if not img_path.exists():
                continue
            im = plt.imread(img_path)
            fig_p = plt.figure(figsize=(11, 7.5), dpi=150)
            ax_p = fig_p.add_axes([0.03, 0.04, 0.94, 0.90])
            ax_p.imshow(im)
            ax_p.axis("off")
            ax_p.set_title(img_path.stem.replace("_", " ").title(), fontsize=11, fontweight="bold")
            pdf.savefig(fig_p)
            plt.close(fig_p)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sens_df = pd.read_csv(METRICS_DIR / "sensitivity_analysis.csv")
    desync_df = pd.read_csv(METRICS_DIR / "spiht_desync_sensitivity.csv")
    fec_df = pd.read_csv(METRICS_DIR / "fec_ber_curves.csv")
    snr_df = pd.read_csv(METRICS_DIR / "snr_sweep.csv")
    snr_summary = pd.read_csv(METRICS_DIR / "snr_sweep_summary.csv")
    rd_df = pd.read_csv(METRICS_DIR / "rd_curves.csv")
    rgb_df = pd.read_csv(METRICS_DIR / "rgb_sweep.csv")
    ms_df = pd.read_csv(METRICS_DIR / "multispectral_sweep.csv")
    jpeg_df = pd.read_csv(METRICS_DIR / "jpeg_header_vs_scan.csv")
    allocs = json.loads((METRICS_DIR / "allocation_examples.json").read_text())
    ms_allocs = json.loads((METRICS_DIR / "spectral_allocations.json").read_text())
    manifest = json.loads(MANIFEST_PATH.read_text())

    plot_fig1_channel_and_allocation(allocs)
    plot_fig2_sensitivity_and_desync(sens_df, desync_df)
    plot_fig3_fec_waterfalls(fec_df)
    plot_fig4_snr_sweeps(snr_df)
    plot_fig5_ablation_and_failures(snr_df)
    plot_fig6_rd_and_wavelets(rd_df)
    plot_fig7_per_image(snr_df)
    plot_fig8_multispectral_and_rgb(rgb_df, ms_df)
    plot_fig9_jpeg_analysis(jpeg_df)

    rate_gray_p = METRICS_DIR / "rate_vs_noise_grayscale.csv"
    sched_p = METRICS_DIR / "fec_tier_rate_schedule.csv"
    comp_p = METRICS_DIR / "compression_mechanism_study.csv"
    rate_ms_p = METRICS_DIR / "rate_vs_noise_multispectral.csv"
    if rate_gray_p.exists() and sched_p.exists():
        rate_df = pd.read_csv(rate_gray_p)
        sched_df = pd.read_csv(sched_p)
        plot_fig10_rate_vs_error_across_noise(rate_df)
        plot_fig11_fec_selection_and_why(rate_df, sched_df)
        if comp_p.exists():
            comp_df = pd.read_csv(comp_p)
            plot_fig12_compression_post_fec_benefit(comp_df, rate_df)
    if rate_ms_p.exists():
        ms_rate_df = pd.read_csv(rate_ms_p)
        plot_fig13_multispectral_rate_vs_noise(ms_rate_df)

    build_comprehensive_markdown(snr_summary, rd_df, rgb_df, ms_df, jpeg_df, allocs, ms_allocs, manifest)
    print("Generated figures in results/figures/ and summary report in documentation/report.md")


if __name__ == "__main__":
    main()
