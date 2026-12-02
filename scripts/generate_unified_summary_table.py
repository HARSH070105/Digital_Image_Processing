#!/usr/bin/env python3
"""Generate unified summary table across BW, RGB, and Multispectral modalities.

Evaluates:
  - Modalities: BW (lena, 512x512x1), RGB (lena_color, 512x512x3),
                Multispectral (pavia_urban_8band, 256x256x8)
  - Channels:   Case A (Urban Multipath Fading) and Case B (Distance-based Attenuation)
  - Rates:      0.25, 0.50, 1.00 bpp/band
  - SNRs:       0.0, 4.0, 8.0, 12.0 dB
  - Methods:    jscc_uep_rcpc, jscc_uep_ldpc, separation_waterfilling,
                eep_monolithic_spiht, unprotected_jpeg

Outputs:
  - results/metrics/unified_rates_errors_summary.csv (trial-level + aggregated rows)
  - results/metrics/unified_rates_errors_agg.csv (clean aggregated table for reporting)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from jscc.io_utils import discover_all_datasets, load_grayscale_image, load_image_cube
from jscc.pipeline import JSCCTransceiver

METRICS_DIR = PROJECT_ROOT / "results" / "metrics"


def main() -> None:
    t0 = time.time()
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    datasets = discover_all_datasets(PROJECT_ROOT / "data")
    bw_img = load_grayscale_image(datasets["grayscale"]["lena"])
    rgb_cube = load_image_cube(datasets["rgb"]["lena_color"])
    ms_cube = load_image_cube(datasets["multispectral"]["pavia_urban_8band"])

    modalities = [
        ("BW", "lena", bw_img, "independent"),
        ("RGB", "lena_color", rgb_cube.data, "klt"),
        ("MS-8B", "pavia_urban_8band", ms_cube.data, "klt"),
    ]
    channels = [
        ("case_a", "Case A (Multipath)"),
        ("case_b", "Case B (Distance)"),
    ]
    budgets = [0.25, 0.50, 1.00]
    snrs = [0.0, 4.0, 8.0, 12.0]
    methods = [
        "jscc_uep_rcpc",
        "jscc_uep_ldpc",
        "separation_waterfilling",
        "eep_monolithic_spiht",
        "unprotected_jpeg",
    ]
    n_mc = 3

    txrx = JSCCTransceiver(wavelet="cdf97", levels=5, n_subcarriers=64)
    arts_cache = {
        img_name: txrx.prepare_image_artifacts(arr, max_bpp=1.5, spectral_mode=sp_mode)
        for (_, img_name, arr, sp_mode) in modalities
    }

    rows: List[Dict[str, object]] = []
    total_steps = len(modalities) * len(channels) * len(budgets) * len(snrs) * n_mc
    pbar = tqdm(total=total_steps, desc="Unified Table", unit="trial")

    for mod_label, img_name, arr, sp_mode in modalities:
        c_bands = 1 if arr.ndim == 2 else arr.shape[2]
        arts = arts_cache[img_name]
        for ch_key, ch_label in channels:
            for bpp in budgets:
                for snr in snrs:
                    for mc in range(n_mc):
                        seed_ch = 7100 + mc * 37 + int(round(snr * 10)) + (0 if ch_key == "case_a" else 500)
                        prof = txrx.channel.sample_profile(ch_key, avg_snr_db=snr, seed=seed_ch)
                        raw_ber = float(np.mean(prof.raw_ber))
                        for method in methods:
                            res = txrx.evaluate_once(
                                method=method,
                                image=arr,
                                image_name=img_name,
                                profile=prof,
                                target_bpp=bpp,
                                seed=9200 + mc * 53 + int(round(snr * 10)),
                                artifacts=arts,
                                spectral_mode=sp_mode,
                            )
                            src_bpp = float(res.source_bpp)
                            ch_bpp = max(float(res.actual_channel_bpp), 1e-9)
                            eff_rc = min(1.0, src_bpp / ch_bpp)
                            src_bits = max(int(round(src_bpp * arr.size)), 1)
                            extra = res.extra_info or {}
                            if method == "unprotected_jpeg":
                                bit_errs = int(extra.get("raw_bit_errors", 0))
                                crc_drop = 1.0 if bool(extra.get("decode_failed", False)) else 0.0
                            else:
                                bit_errs = int(extra.get("decoded_bit_errors", 0))
                                flags = extra.get("crc_ok_flags", None)
                                if flags:
                                    # Tier drop fraction across active non-zero tiers
                                    t_bits = extra.get("tier_source_bits", [])
                                    active = [(ok, tb) for ok, tb in zip(flags, t_bits) if tb > 0]
                                    crc_drop = (
                                        float(sum(1 for ok, _ in active if not ok)) / len(active)
                                        if active
                                        else 0.0
                                    )
                                else:
                                    crc_drop = 0.0

                            post_ber = float(bit_errs) / float(src_bits)
                            rmse = float(np.sqrt(max(float(res.metrics["mse"]), 0.0)))
                            rows.append(
                                {
                                    "modality": mod_label,
                                    "image": img_name,
                                    "n_bands": c_bands,
                                    "channel_key": ch_key,
                                    "channel_label": ch_label,
                                    "target_bpp": bpp,
                                    "avg_snr_db": snr,
                                    "mc_trial": mc,
                                    "method": method,
                                    "source_bpp": src_bpp,
                                    "channel_bpp": ch_bpp,
                                    "effective_fec_rate": eff_rc,
                                    "raw_channel_ber": raw_ber,
                                    "post_fec_ber": post_ber,
                                    "crc_tier_drop_rate": crc_drop,
                                    "rmse": rmse,
                                    "psnr_db": float(res.metrics["psnr_db"]),
                                    "ssim": float(res.metrics["ssim"]),
                                    "sam_deg": float(res.metrics.get("sam_deg", 0.0)),
                                    "catastrophic_failure": int(res.metrics["catastrophic_failure"]),
                                }
                            )
                        pbar.update(1)
    pbar.close()

    df = pd.DataFrame(rows)
    df.to_csv(METRICS_DIR / "unified_rates_errors_summary.csv", index=False)

    # Pivot side-by-side summary indexed by (modality, image, channel, target_bpp, avg_snr_db)
    grp_cols = ["modality", "image", "n_bands", "channel_key", "channel_label", "target_bpp", "avg_snr_db"]
    mean_df = (
        df.groupby(grp_cols + ["method"], as_index=False)
        .agg(
            source_bpp=("source_bpp", "mean"),
            channel_bpp=("channel_bpp", "mean"),
            effective_fec_rate=("effective_fec_rate", "mean"),
            raw_channel_ber=("raw_channel_ber", "mean"),
            post_fec_ber=("post_fec_ber", "mean"),
            crc_tier_drop_rate=("crc_tier_drop_rate", "mean"),
            rmse=("rmse", "mean"),
            psnr_db=("psnr_db", "mean"),
            sam_deg=("sam_deg", "mean"),
            fail_rate=("catastrophic_failure", "mean"),
        )
    )

    rcpc = mean_df[mean_df["method"] == "jscc_uep_rcpc"].set_index(grp_cols)
    ldpc = mean_df[mean_df["method"] == "jscc_uep_ldpc"].set_index(grp_cols)
    wf = mean_df[mean_df["method"] == "separation_waterfilling"].set_index(grp_cols)
    eep = mean_df[mean_df["method"] == "eep_monolithic_spiht"].set_index(grp_cols)
    jpeg = mean_df[mean_df["method"] == "unprotected_jpeg"].set_index(grp_cols)

    agg = pd.DataFrame(index=rcpc.index)
    agg["raw_ber"] = rcpc["raw_channel_ber"]
    agg["rcpc_src_bpp"] = rcpc["source_bpp"]
    agg["rcpc_ch_bpp"] = rcpc["channel_bpp"]
    agg["rcpc_eff_rc"] = rcpc["effective_fec_rate"]
    agg["rcpc_post_ber"] = rcpc["post_fec_ber"]
    agg["rcpc_crc_drop"] = rcpc["crc_tier_drop_rate"]
    agg["rcpc_rmse"] = rcpc["rmse"]
    agg["rcpc_psnr"] = rcpc["psnr_db"]
    agg["rcpc_sam"] = rcpc["sam_deg"]
    agg["ldpc_post_ber"] = ldpc["post_fec_ber"]
    agg["ldpc_rmse"] = ldpc["rmse"]
    agg["ldpc_psnr"] = ldpc["psnr_db"]
    agg["eep_post_ber"] = eep["post_fec_ber"]
    agg["eep_rmse"] = eep["rmse"]
    agg["eep_psnr"] = eep["psnr_db"]
    agg["eep_fail"] = eep["fail_rate"]
    agg["wf_rmse"] = wf["rmse"]
    agg["wf_psnr"] = wf["psnr_db"]
    agg["jpeg_rmse"] = jpeg["rmse"]
    agg["jpeg_psnr"] = jpeg["psnr_db"]
    agg = agg.reset_index()

    agg.to_csv(METRICS_DIR / "unified_rates_errors_agg.csv", index=False)
    print(f"Saved {len(df)} trial rows and {len(agg)} aggregated rows in {time.time() - t0:.1f}s.")


def _fmt_ber(val: float) -> str:
    if val <= 0.0:
        return "0"
    if val < 1e-4:
        return f"{val:.1e}".replace("e-0", "e-")
    return f"{val:.4f}"


def format_outputs() -> None:
    agg_path = METRICS_DIR / "unified_rates_errors_agg.csv"
    df = pd.read_csv(agg_path)
    mod_order = {"BW": 0, "RGB": 1, "MS-8B": 2}
    df["_mord"] = df["modality"].map(mod_order)
    df = df.sort_values(["_mord", "channel_key", "target_bpp", "avg_snr_db"]).reset_index(drop=True)

    # Markdown table
    md_lines = [
        "| Modality (Image) | Channel | Target ($R_{\\text{tot}}$) | SNR (dB) | $R_s$ | $R_{\\text{ch}}$ | Eff. $\\bar{R}_c$ | Raw Ch. BER | JSCC Post-FEC BER | JSCC RMSE / PSNR | LDPC PSNR | EEP BER | EEP RMSE / PSNR | WF PSNR |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    tex_rows: List[str] = []
    prev_mod = None
    prev_ch = None
    prev_rate = None

    for _, r in df.iterrows():
        mod = str(r["modality"])
        img = str(r["image"])
        ch_short = "Case A" if r["channel_key"] == "case_a" else "Case B"
        ch_full = "Case A (Multipath)" if r["channel_key"] == "case_a" else "Case B (Distance)"
        rate = f"{r['target_bpp']:.2f}"
        snr = f"{int(round(r['avg_snr_db']))}"
        rs = f"{r['rcpc_src_bpp']:.2f}"
        rch = f"{r['rcpc_ch_bpp']:.2f}"
        rc = f"{r['rcpc_eff_rc']:.2f}"
        raw_b = _fmt_ber(float(r["raw_ber"]))
        rcpc_b = _fmt_ber(float(r["rcpc_post_ber"]))
        eep_b = _fmt_ber(float(r["eep_post_ber"]))
        rcpc_err = f"{r['rcpc_rmse']:.2f} / {r['rcpc_psnr']:.2f}"
        ldpc_p = f"{r['ldpc_psnr']:.2f}"
        eep_err = f"{r['eep_rmse']:.2f} / {r['eep_psnr']:.2f}"
        wf_p = f"{r['wf_psnr']:.2f}"

        md_lines.append(
            f"| {mod} (`{img}`) | {ch_full} | {rate} | {snr} | {rs} | {rch} | {rc} | {raw_b} | {rcpc_b} | {rcpc_err} dB | {ldpc_p} dB | {eep_b} | {eep_err} dB | {wf_p} dB |"
        )

        if prev_mod is not None and mod != prev_mod:
            tex_rows.append(r"\midrule")
        elif prev_ch is not None and r["channel_key"] != prev_ch:
            tex_rows.append(r"\cmidrule(lr){2-14}")
        elif prev_rate is not None and r["target_bpp"] != prev_rate:
            tex_rows.append(r"\addlinespace[1pt]")

        mod_disp = f"\\textbf{{{mod}}}" if mod != prev_mod else ""
        ch_disp = ch_short if (r["channel_key"] != prev_ch or mod != prev_mod) else ""
        rate_disp = rate if (r["target_bpp"] != prev_rate or r["channel_key"] != prev_ch or mod != prev_mod) else ""

        p_rcpc = round(float(r["rcpc_psnr"]), 2)
        p_ldpc = round(float(r["ldpc_psnr"]), 2)
        p_eep = round(float(r["eep_psnr"]), 2)
        p_wf = round(float(r["wf_psnr"]), 2)
        best_p = max(p_rcpc, p_ldpc, p_eep, p_wf)

        e_rcpc = round(float(r["rcpc_rmse"]), 2)
        e_ldpc = round(float(r["ldpc_rmse"]), 2)
        e_eep = round(float(r["eep_rmse"]), 2)
        e_wf = round(float(r["wf_rmse"]), 2)
        best_e = min(e_rcpc, e_ldpc, e_eep, e_wf)

        rcpc_e_tex = f"\\ourbest{{{e_rcpc:.2f}}}" if e_rcpc == best_e else f"\\ours{{{e_rcpc:.2f}}}"
        rcpc_p_tex = f"\\ourbest{{{p_rcpc:.2f}}}" if p_rcpc == best_p else f"\\ours{{{p_rcpc:.2f}}}"
        rcpc_ber_tex = f"\\ours{{{rcpc_b}}}"
        ldpc_p_tex = f"\\ourbest{{{p_ldpc:.2f}}}" if p_ldpc == best_p else f"{p_ldpc:.2f}"
        eep_e_tex = f"\\best{{{e_eep:.2f}}}" if e_eep == best_e else f"{e_eep:.2f}"
        eep_p_tex = f"\\best{{{p_eep:.2f}}}" if p_eep == best_p else f"{p_eep:.2f}"
        wf_p_tex = f"\\best{{{p_wf:.2f}}}" if p_wf == best_p else f"{p_wf:.2f}"

        tex_rows.append(
            f"{mod_disp} & {ch_disp} & {rate_disp} & {snr} & {rs} & {rch} & \\ours{{{rc}}} & "
            f"{raw_b} & {rcpc_ber_tex} & {rcpc_e_tex} / {rcpc_p_tex} & "
            f"{ldpc_p_tex} & {eep_b} & {eep_e_tex} / {eep_p_tex} & {wf_p_tex} \\\\"
        )
        prev_mod = mod
        prev_ch = r["channel_key"]
        prev_rate = r["target_bpp"]

    (METRICS_DIR / "unified_rates_errors_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    out_tex = METRICS_DIR / "unified_rates_errors_rows.tex"
    out_tex.write_text("\n".join(tex_rows) + "\n", encoding="utf-8")
    print(f"Formatted {len(df)} rows into Markdown and LaTeX snippet.")


if __name__ == "__main__":
    if "--format-only" in sys.argv:
        format_outputs()
    else:
        main()
        format_outputs()
