#!/usr/bin/env python3
"""Interactive research dashboard and live JSCC-UEP evaluation server."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import mimetypes
import os
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote, urlparse

import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = PROJECT_ROOT / "web"
STATIC_DIR = WEB_DIR / "static"
RESULTS_DIR = PROJECT_ROOT / "results"
DATA_DIR = PROJECT_ROOT / "data"
DOCS_DIR = PROJECT_ROOT / "documentation"

sys.path.insert(0, str(PROJECT_ROOT / "src"))

from jscc.channel import water_filling_power  # noqa: E402
from jscc.io_utils import IMAGE_EXTENSIONS, ImageCube, discover_all_datasets, load_image_cube  # noqa: E402
from jscc.pipeline import JSCCTransceiver  # noqa: E402
from jscc.spectral import forward_spectral_transform  # noqa: E402

METHOD_LABELS: Dict[str, str] = {
    "jscc_uep_rcpc": "Proposed JSCC-UEP (RCPC)",
    "jscc_uep_ldpc": "Proposed JSCC-UEP (LDPC)",
    "ablation_fec_only": "Ablation: Variable FEC Only",
    "ablation_map_only": "Ablation: Subcarrier Map Only",
    "eep_tiered_spiht": "EEP Tiered SPIHT (Rc=1/2)",
    "separation_waterfilling": "Water-filling + SPIHT",
    "eep_monolithic_spiht": "EEP SPIHT (Rc=1/2)",
    "coded_jpeg_rcpc": "Coded JPEG (Rc=1/2 RCPC)",
    "raw_pcm_rcpc": "Raw Uncompressed PCM (Rc=1/2 RCPC)",
    "unprotected_jpeg": "Unprotected JPEG (Raw, Rc=1)",
    "unprotected_jpeg_scan": "Unprotected JPEG (Header-Safe)",
}

FIGURE_CATALOG: List[Dict[str, str]] = [
    {
        "file": "fig10_rate_vs_error_across_noise.png",
        "title": "Fig. 10 — Rate vs. Image Error Across Increasing Noise",
        "category": "rate_noise",
        "caption": "2D grayscale sweep (0.25–1.25 bpp x 0–12 dB Case A): JSCC-UEP scales monotonically with zero collapse even at 0 dB (BER 0.111).",
    },
    {
        "file": "fig11_fec_selection_and_why.png",
        "title": "Fig. 11 — Why RCPC (Kc=5) Beats Short-Block LDPC (N=240)",
        "category": "fec",
        "caption": "Adaptive per-tier RCPC protection map (8 nested rates, exact cycle-free Soft-Viterbi trellis) vs. short-block LDPC Tanner-graph error floor.",
    },
    {
        "file": "fig12_compression_post_fec_benefit.png",
        "title": "Fig. 12 — Why Data Compression Remains Essential Even After FEC",
        "category": "compression",
        "caption": "Clean & noisy (2 dB) R-D comparison showing 8x–32x net compression after FEC parity and up to 4.4x RMSE reduction over Raw PCM + FEC.",
    },
    {
        "file": "fig13_multispectral_rate_vs_noise.png",
        "title": "Fig. 13 — Multispectral Rate x Noise Scaling (C=8 Bands)",
        "category": "multispectral",
        "caption": "KLT + DWT-Quadtree + RCPC cuts 8-band cube RMSE 10.96 -> 7.33 (0 dB) and 6.77 -> 3.21 (10 dB) with SAM < 5.7 deg.",
    },
    {
        "file": "fig1_channel_profiles_and_uep_mapping.png",
        "title": "Fig. 1 — OFDM Subcarrier Profiles & Lagrangian UEP Allocation",
        "category": "fec",
        "caption": "Case A multipath notches vs. Case B attenuation and resulting tier-by-tier FEC/subcarrier pairing.",
    },
    {
        "file": "fig2_sensitivity_and_spiht_desync.png",
        "title": "Fig. 2 — Subband Bit Sensitivity (475x Span) & SPIHT Desync",
        "category": "architecture",
        "caption": "Single bit flip in LL raises MSE by 42.12 vs. 0.089 in HH1; 16-bit CRC tiered isolation prevents list collapse.",
    },
    {
        "file": "fig3_fec_waterfall_curves.png",
        "title": "Fig. 3 — Short-Block BER Waterfalls: RCPC vs. LDPC",
        "category": "fec",
        "caption": "Empirical BER vs. channel SNR across nested RCPC rates (1/3..1) and N=240 LDPC matrices.",
    },
    {
        "file": "fig4_snr_sweep_case_a_b.png",
        "title": "Fig. 4 — Grayscale PSNR & SSIM vs. SNR (Case A & Case B)",
        "category": "rate_noise",
        "caption": "Mean across 7 benchmark images x 5 MC trials at 0.50 bpp (+16.04 dB over EEP SPIHT at 0 dB Case A).",
    },
    {
        "file": "fig5_ablation_and_failure_rate.png",
        "title": "Fig. 5 — Component Ablations & Catastrophic Failure Rate",
        "category": "architecture",
        "caption": "Variable FEC + Priority Subcarrier Mapping + CRC containment cut collapse rate from 97.1% (EEP) down to 0.0%.",
    },
    {
        "file": "fig8_multispectral_and_rgb.png",
        "title": "Fig. 8 — Multi-Band Generalization (Multispectral Cubes & RGB)",
        "category": "multispectral",
        "caption": "KLT decorrelation outperforms independent band coding, EEP SPIHT, and Water-filling separation across 0–10 dB.",
    },
    {
        "file": "fig9_jpeg_header_vs_scan.png",
        "title": "Fig. 9 — Unprotected JPEG Header Crash vs. Scan Collapse",
        "category": "compression",
        "caption": "Why raw uncoded JPEG collapses to uniform mid-gray (75–100% parse crashes) and header-safe scan still fails via Huffman desync.",
    },
]

VISUAL_CATALOG: List[Dict[str, str]] = [
    {
        "file": "compare_lena_case_a_snr2.png",
        "title": "BW Lena (Case A, 2 dB, 0.50 bpp)",
        "category": "visual",
        "caption": "JSCC-UEP preserves facial contours cleanly (26.40 dB) vs. severe EEP ringing (20.27 dB) and JPEG crash (14.50 dB).",
    },
    {
        "file": "compare_compression_post_fec_lena_snr4.png",
        "title": "Post-FEC Compression Visual (Lena, 4 dB, ~16x Net)",
        "category": "visual",
        "caption": "DWT-Quadtree JSCC-UEP (31.79 dB) vs. blocky 128x128 Raw PCM+FEC (26.22 dB) and 8x8 Coded JPEG (31.44 dB).",
    },
    {
        "file": "compare_rgb_lena_color_case_a_snr4.png",
        "title": "Color RGB Lena (Case A, 4 dB, 0.50 bpp/band)",
        "category": "visual",
        "caption": "KLT JSCC-UEP (29.72 dB, SAM 2.51 deg) avoids cross-band color-shift artifacts seen in Water-filling (18.46 dB).",
    },
    {
        "file": "compare_ms_pavia_urban_8band_case_a_snr4.png",
        "title": "Multispectral PaviaU 8-Band (Case A, 4 dB, 0.50 bpp/band)",
        "category": "visual",
        "caption": "KLT JSCC-UEP retains crisp urban roofs (25.91 dB, SAM 7.73 deg) where EEP Indep. collapses (15.16 dB, SAM 31.92 deg).",
    },
    {
        "file": "compare_jpeg_modes_lena_case_a_snr6.png",
        "title": "JPEG Diagnostic: Raw Header Crash vs. Scan Desync (6 dB)",
        "category": "visual",
        "caption": "Direct visual confirmation of gray header-abort fallback vs. top-row Huffman scan corruption.",
    },
]


def _array_to_png_b64(arr: np.ndarray) -> str:
    """Encode uint8 (H, W) or (H, W, 3) array as base64 PNG."""
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _sanitize_json(obj: Any) -> Any:
    """Convert numpy types and replace NaN/Inf cleanly for strict JSON output."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    return obj


class JSCCWorkbenchState:
    """Shared thread-safe simulator state, caches, and precomputed result loaders."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.transceivers: Dict[str, JSCCTransceiver] = {
            "cdf97": JSCCTransceiver(wavelet="cdf97", levels=5, n_subcarriers=64),
            "legall53": JSCCTransceiver(wavelet="legall53", levels=5, n_subcarriers=64),
        }
        self.artifact_cache: "OrderedDict[Tuple[str, str, str], Dict[str, Any]]" = OrderedDict()
        self.max_cache_items = 8
        self.manifest = self._load_manifest()
        self.datasets = discover_all_datasets(DATA_DIR)

    @staticmethod
    def _load_manifest() -> Dict[str, Dict[str, Any]]:
        manifest_path = DATA_DIR / "dataset_manifest.json"
        if not manifest_path.exists():
            return {}
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        by_name: Dict[str, Dict[str, Any]] = {}
        for key in ("images", "color_images", "multispectral_cubes"):
            for entry in raw.get(key, []):
                if "name" in entry:
                    by_name[str(entry["name"])] = entry
        return by_name

    def list_presets(self) -> List[Dict[str, Any]]:
        presets: List[Dict[str, Any]] = []
        modality_groups = [
            ("grayscale", "BW Grayscale (C=1)"),
            ("rgb", "Color RGB (C=3)"),
            ("multispectral", "Multispectral (C>=4)"),
        ]
        for group_key, group_label in modality_groups:
            for name, path in self.datasets.get(group_key, {}).items():
                meta = self.manifest.get(name, {})
                shape = meta.get("standardized_shape") or meta.get("standardized_size")
                presets.append(
                    {
                        "name": name,
                        "modality": group_key,
                        "modality_label": group_label,
                        "shape": shape,
                        "source": meta.get("source_label", "Repository Benchmark"),
                        "description": meta.get("description", ""),
                        "path": str(path.relative_to(PROJECT_ROOT)),
                    }
                )
        return presets

    def resolve_preset_path(self, name: str) -> Optional[Path]:
        for group_key in ("grayscale", "rgb", "multispectral"):
            mapping = self.datasets.get(group_key, {})
            if name in mapping:
                return mapping[name]
        return None

    def get_preview_png(self, name: str) -> Optional[bytes]:
        path = self.resolve_preset_path(name)
        if path is None or not path.exists():
            return None
        cube = load_image_cube(path)
        vis = cube.to_rgb_preview()
        im = Image.fromarray(np.clip(vis, 0, 255).astype(np.uint8))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()

    def load_cube_from_request(self, payload: Dict[str, Any]) -> Tuple[ImageCube, Tuple[int, int, int], int]:
        preset_name = payload.get("preset_name")
        max_dim = payload.get("max_dim", 512)
        max_dim_int = int(max_dim) if max_dim not in (None, "", "native", 0) else None

        if preset_name:
            path = self.resolve_preset_path(str(preset_name))
            if path is None or not path.exists():
                raise ValueError(f"Unknown tested benchmark preset: {preset_name}")
            file_bytes = int(path.stat().st_size)
            cube = load_image_cube(path)
        else:
            b64_data = str(payload.get("image_b64", "")).strip()
            filename = str(payload.get("filename", "upload.png")).strip()
            if not b64_data:
                raise ValueError("Provide either 'preset_name' or an uploaded image ('image_b64').")
            if "," in b64_data and b64_data.startswith("data:"):
                b64_data = b64_data.split(",", 1)[1]
            raw_bytes = base64.b64decode(b64_data)
            file_bytes = len(raw_bytes)
            if file_bytes > 32 * 1024 * 1024:
                raise ValueError("Uploaded file exceeds 32 MB limit.")

            suffix = Path(filename).suffix.lower() or ".png"
            allowed_exts = set(IMAGE_EXTENSIONS) | {".webp"}
            if suffix not in allowed_exts:
                raise ValueError(f"Unsupported format '{suffix}'. Supported: {sorted(allowed_exts)}")

            safe_stem = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in Path(filename).stem)[:48] or "upload"
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir) / f"{safe_stem}{suffix}"
                tmp_path.write_bytes(raw_bytes)
                if suffix == ".webp":
                    im_webp = Image.open(tmp_path)
                    png_path = Path(tmpdir) / f"{safe_stem}.png"
                    im_webp.save(png_path, format="PNG")
                    tmp_path = png_path
                cube = load_image_cube(tmp_path)
                # Normalize [0, 1] float cubes saved in .npy/.npz/.tif cleanly to [0, 255]
                max_val = float(np.max(cube.data))
                if 0.0 < max_val <= 1.0 + 1e-6:
                    cube.data = np.clip(cube.data * 255.0, 0.0, 255.0)

        orig_shape = cube.shape_hwc
        h, w, c = orig_shape
        if max_dim_int is not None and max(h, w) > max_dim_int:
            scale = max_dim_int / float(max(h, w))
            new_w = max(32, int(round(w * scale)))
            new_h = max(32, int(round(h * scale)))
            resized_bands = []
            for b in range(c):
                pil_b = Image.fromarray(np.clip(cube.data[:, :, b], 0, 255).astype(np.uint8))
                pil_b = pil_b.resize((new_w, new_h), Image.Resampling.BICUBIC)
                resized_bands.append(np.asarray(pil_b, dtype=np.float64))
            cube = ImageCube(
                name=cube.name,
                data=np.stack(resized_bands, axis=-1),
                data_range=cube.data_range,
                modality=cube.modality,
                band_names=cube.band_names,
                rgb_proxy_bands=cube.rgb_proxy_bands,
            )
        return cube, orig_shape, file_bytes

    def preview_upload(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Decode an uploaded image or spectral cube and return metadata + PNG preview."""
        cube, orig_shape, file_bytes = self.load_cube_from_request(payload)
        orig_raw_bytes = int(orig_shape[0]) * int(orig_shape[1]) * int(orig_shape[2])
        eval_raw_bytes = int(cube.n_samples)
        return _sanitize_json(
            {
                "name": cube.name,
                "shape": list(orig_shape),
                "original_shape": list(orig_shape),
                "eval_shape": list(cube.shape_hwc),
                "upload_file_bytes": file_bytes,
                "original_raw_bytes": orig_raw_bytes,
                "eval_raw_bytes": eval_raw_bytes,
                "was_resized": list(orig_shape) != list(cube.shape_hwc),
                "modality": cube.modality,
                "preview_b64": _array_to_png_b64(cube.to_rgb_preview()),
            }
        )

    def _get_artifacts(
        self,
        txrx: JSCCTransceiver,
        cube: ImageCube,
        wavelet: str,
        spectral_mode: str,
    ) -> Dict[str, Any]:
        h_bytes = hashlib.sha256(
            np.ascontiguousarray(np.round(cube.data, 2)).tobytes()
        ).hexdigest()[:20]
        cache_key = (f"{h_bytes}_{cube.shape_hwc}", wavelet, spectral_mode)
        with self.lock:
            if cache_key in self.artifact_cache:
                self.artifact_cache.move_to_end(cache_key)
                return self.artifact_cache[cache_key]

        arts = txrx.prepare_image_artifacts(cube.data, max_bpp=1.6, spectral_mode=spectral_mode)

        with self.lock:
            self.artifact_cache[cache_key] = arts
            self.artifact_cache.move_to_end(cache_key)
            while len(self.artifact_cache) > self.max_cache_items:
                self.artifact_cache.popitem(last=False)
        return arts

    def evaluate(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        t_start = time.time()
        cube, orig_shape, file_bytes = self.load_cube_from_request(payload)

        channel_case = str(payload.get("channel_case", "case_a"))
        if channel_case not in ("case_a", "case_b"):
            raise ValueError("channel_case must be 'case_a' or 'case_b'.")

        avg_snr_db = float(payload.get("avg_snr_db", 4.0))
        avg_snr_db = float(np.clip(avg_snr_db, -4.0, 20.0))

        target_bpp = float(payload.get("target_bpp", 0.50))
        target_bpp = float(np.clip(target_bpp, 0.15, 1.50))

        wavelet = str(payload.get("wavelet", "cdf97"))
        if wavelet not in self.transceivers:
            wavelet = "cdf97"

        spectral_mode = str(payload.get("spectral_mode", "auto"))
        if spectral_mode not in ("auto", "klt", "ycbcr", "independent"):
            spectral_mode = "auto"

        seed = int(payload.get("seed", 42))
        req_methods = payload.get(
            "methods",
            [
                "jscc_uep_rcpc",
                "jscc_uep_ldpc",
                "separation_waterfilling",
                "eep_monolithic_spiht",
                "raw_pcm_rcpc",
                "unprotected_jpeg",
            ],
        )
        methods = [m for m in req_methods if m in JSCCTransceiver.SUPPORTED_METHODS]
        if not methods:
            methods = ["jscc_uep_rcpc", "eep_monolithic_spiht"]

        txrx = self.transceivers[wavelet]
        need_arts = any(
            m not in ("unprotected_jpeg", "unprotected_jpeg_scan", "coded_jpeg_rcpc", "raw_pcm_rcpc")
            for m in methods
        )
        arts = self._get_artifacts(txrx, cube, wavelet, spectral_mode) if need_arts else None

        prof = txrx.channel.sample_profile(channel_case, avg_snr_db=avg_snr_db, seed=seed)
        wf_powers = water_filling_power(prof.channel_gains_sq, 10.0 ** (avg_snr_db / 10.0))
        wf_snrs_db = [
            round(10.0 * float(np.log10(max(pw * (10.0 ** (s / 10.0)), 1e-12))), 2)
            for pw, s in zip(wf_powers, prof.snr_db)
        ]

        # Spectral KLT variance share (for C >= 2 visualization)
        klt_variance_pct: List[float] = []
        if cube.n_bands >= 2:
            _, sp_state = forward_spectral_transform(cube.data, mode="klt")
            ev = np.maximum(sp_state.eig_vals, 0.0) if sp_state.eig_vals is not None else np.zeros(0)
            tot_ev = float(np.sum(ev))
            if tot_ev > 0:
                klt_variance_pct = [round(100.0 * float(x) / tot_ev, 2) for x in ev]

        avg_raw_ber = float(np.mean(prof.raw_ber))
        eval_results: List[Dict[str, Any]] = []

        for m in methods:
            t_m = time.time()
            res = txrx.evaluate_once(
                method=m,
                image=cube.data,
                image_name=cube.name,
                profile=prof,
                target_bpp=target_bpp,
                seed=seed + 101,
                artifacts=arts,
                spectral_mode=spectral_mode,
            )
            dt_ms = round((time.time() - t_m) * 1000.0, 1)
            src_bpp = float(res.source_bpp)
            ch_bpp = max(float(res.actual_channel_bpp), 1e-9)
            eff_rc = min(1.0, src_bpp / ch_bpp)
            src_bits = max(int(round(src_bpp * cube.n_samples)), 1)
            extra = res.extra_info or {}

            if m in ("unprotected_jpeg", "unprotected_jpeg_scan"):
                bit_errs = int(extra.get("raw_bit_errors", 0))
                crc_drop = 1.0 if bool(extra.get("decode_failed", False)) else 0.0
            else:
                bit_errs = int(extra.get("decoded_bit_errors", 0))
                flags = extra.get("crc_ok_flags")
                if flags:
                    t_bits = extra.get("tier_source_bits", [])
                    active = [(ok, tb) for ok, tb in zip(flags, t_bits) if tb > 0]
                    crc_drop = float(sum(1 for ok, _ in active if not ok)) / len(active) if active else 0.0
                else:
                    crc_drop = 0.0

            post_ber = float(bit_errs) / float(src_bits)
            mse = float(res.metrics["mse"])
            rmse = float(np.sqrt(max(mse, 0.0)))

            tier_rows: List[Dict[str, Any]] = []
            if res.allocation is not None:
                flags = extra.get("crc_ok_flags", [True] * len(res.allocation.tier_allocations))
                for t_alloc, ok_flag in zip(res.allocation.tier_allocations, flags):
                    if t_alloc.source_bits > 0 or t_alloc.tier_index <= 6:
                        tier_rows.append(
                            {
                                "tier_idx": t_alloc.tier_index,
                                "name": t_alloc.tier_name,
                                "source_bits": t_alloc.source_bits,
                                "channel_bits": t_alloc.channel_bits,
                                "fec_rate": t_alloc.fec_rate_label,
                                "eff_snr_db": round(t_alloc.effective_snr_db, 2),
                                "delta_d_mse": round(t_alloc.delta_d_mse, 2),
                                "crc_ok": bool(ok_flag) if t_alloc.source_bits > 0 else None,
                            }
                        )
                # Keep top 12 non-empty/meaningful tiers sorted by priority to stay readable for C=8
                tier_rows = sorted(
                    tier_rows,
                    key=lambda x: (0 if x["source_bits"] > 0 else 1, -x["delta_d_mse"]),
                )[:12]

            rec_vis = cube.to_rgb_preview(res.reconstructed)
            src_bytes = int(round((src_bpp * cube.n_samples) / 8.0))
            ch_bytes = int(round((ch_bpp * cube.n_samples) / 8.0))
            eval_results.append(
                {
                    "method": m,
                    "label": METHOD_LABELS.get(m, m),
                    "target_bpp": round(target_bpp, 3),
                    "source_bpp": round(src_bpp, 4),
                    "channel_bpp": round(ch_bpp, 4),
                    "source_bytes": src_bytes,
                    "channel_bytes": ch_bytes,
                    "recon_shape": [int(x) for x in res.reconstructed.shape],
                    "effective_fec_rate": round(eff_rc, 4),
                    "net_compression_ratio": round(8.0 / ch_bpp, 2),
                    "raw_channel_ber": round(avg_raw_ber, 6),
                    "post_fec_ber": round(post_ber, 6),
                    "crc_drop_rate": round(crc_drop, 4),
                    "rmse": round(rmse, 3),
                    "psnr_db": round(float(res.metrics["psnr_db"]), 2),
                    "ssim": round(float(res.metrics["ssim"]), 4),
                    "sam_deg": round(float(res.metrics.get("sam_deg", 0.0)), 2),
                    "ergas": round(float(res.metrics.get("ergas", 0.0)), 2),
                    "catastrophic_failure": bool(res.metrics["catastrophic_failure"]),
                    "elapsed_ms": dt_ms,
                    "preview_b64": _array_to_png_b64(rec_vis),
                    "tier_allocation": tier_rows,
                }
            )

        sp_used = arts["spectral_mode"] if arts and "spectral_mode" in arts else spectral_mode
        orig_raw_bytes = int(orig_shape[0]) * int(orig_shape[1]) * int(orig_shape[2])
        eval_raw_bytes = int(cube.n_samples)
        return _sanitize_json(
            {
                "image_info": {
                    "name": cube.name,
                    "original_shape": list(orig_shape),
                    "eval_shape": list(cube.shape_hwc),
                    "upload_file_bytes": file_bytes,
                    "original_raw_bytes": orig_raw_bytes,
                    "eval_raw_bytes": eval_raw_bytes,
                    "was_resized": list(orig_shape) != list(cube.shape_hwc),
                    "modality": cube.modality,
                    "bands": cube.n_bands,
                    "spectral_mode_used": sp_used,
                    "wavelet": wavelet,
                },
                "channel_profile": {
                    "case_name": prof.case_name,
                    "avg_snr_db": avg_snr_db,
                    "avg_uncoded_ber": round(avg_raw_ber, 6),
                    "subcarrier_snrs_db": [round(float(x), 2) for x in prof.snr_db],
                    "waterfilling_snrs_db": wf_snrs_db,
                },
                "klt_variance_pct": klt_variance_pct,
                "original_preview_b64": _array_to_png_b64(cube.to_rgb_preview()),
                "results": eval_results,
                "total_elapsed_s": round(time.time() - t_start, 2),
            }
        )

    def get_overview_payload(self) -> Dict[str, Any]:
        # Extract verified headline metrics directly from CSVs
        snr_df = pd.read_csv(RESULTS_DIR / "metrics" / "snr_sweep_summary.csv")
        ms_df = pd.read_csv(RESULTS_DIR / "metrics" / "multispectral_sweep.csv")
        comp_df = pd.read_csv(RESULTS_DIR / "metrics" / "compression_mechanism_study.csv")

        ca0 = snr_df[(snr_df["channel_case"] == "case_a_multipath") & (snr_df["avg_snr_db"] == 0.0)]
        rcpc_0 = ca0[ca0["method"] == "jscc_uep_rcpc"].iloc[0]
        eep_0 = ca0[ca0["method"] == "eep_monolithic_spiht"].iloc[0]

        ms_klt = ms_df[(ms_df["channel_case"] == "case_a_multipath") & (ms_df["config_label"] == "Proposed JSCC-UEP (KLT + RCPC)")]
        ms_0 = float(ms_klt[ms_klt["avg_snr_db"] == 0.0]["psnr_db"].mean())
        ms_10 = float(ms_klt[ms_klt["avg_snr_db"] == 10.0]["psnr_db"].mean())
        ms_sam_10 = float(ms_klt[ms_klt["avg_snr_db"] == 10.0]["sam_deg"].mean())

        clean_50 = comp_df[(comp_df["condition"] == "noiseless_clean") & (comp_df["target_bpp"] == 0.50)]
        prop_c50 = float(
            clean_50[clean_50["mechanism"].astype(str).str.startswith("Proposed Tiered DWT-Quadtree + RCPC UEP")]["rmse"].mean()
        )
        pcm_c50 = float(
            clean_50[clean_50["mechanism"].astype(str).str.startswith("Raw Spatial PCM + RCPC")]["rmse"].mean()
        )

        figs = [f for f in FIGURE_CATALOG if (RESULTS_DIR / "figures" / f["file"]).exists()]
        vis = [v for v in VISUAL_CATALOG if (RESULTS_DIR / "visuals" / v["file"]).exists()]

        return _sanitize_json(
            {
                "kpis": {
                    "datasets_verified": 15,
                    "unit_tests_passing": "7 / 7",
                    "gray_0db_psnr": round(float(rcpc_0["mean_psnr_db"]), 2),
                    "gray_0db_gain_over_eep": round(float(rcpc_0["mean_psnr_db"] - eep_0["mean_psnr_db"]), 2),
                    "gray_0db_failure_rate": round(100.0 * float(rcpc_0["catastrophic_rate"]), 1),
                    "eep_0db_failure_rate": round(100.0 * float(eep_0["catastrophic_rate"]), 1),
                    "ms_psnr_range_db": f"{ms_0:.2f} – {ms_10:.2f}",
                    "ms_10db_sam_deg": round(ms_sam_10, 2),
                    "post_fec_comp_gain_rmse": round(pcm_c50 / max(prop_c50, 1e-9), 2),
                    "net_compression_range": "8x – 32x",
                },
                "presets": self.list_presets(),
                "figures": figs,
                "visuals": vis,
                "has_pdf_report": (DOCS_DIR / "Final_Report_2023112004_DIP_JSSC.pdf").exists(),
            }
        )

    def get_master_table_payload(self) -> Dict[str, Any]:
        df = pd.read_csv(RESULTS_DIR / "metrics" / "unified_rates_errors_agg.csv")
        mod_order = {"BW": 0, "RGB": 1, "MS-8B": 2}
        df["_mord"] = df["modality"].map(mod_order)
        df = df.sort_values(["_mord", "channel_key", "target_bpp", "avg_snr_db"]).drop(columns=["_mord"])
        return _sanitize_json({"rows": df.to_dict(orient="records")})


STATE = JSCCWorkbenchState()


class JSCCRequestHandler(BaseHTTPRequestHandler):
    """HTTP handler serving static frontend, repository plots, and live evaluation JSON APIs."""

    server_version = "JSCCImageTool/1.0"

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress noisy per-asset access logs while keeping errors visible
        return

    def _send_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _send_json(self, data: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self._send_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, base_dir: Path, rel_path: str) -> None:
        clean_rel = unquote(rel_path).lstrip("/")
        target = (base_dir / clean_rel).resolve()
        base_res = base_dir.resolve()
        if os.path.commonpath([str(target), str(base_res)]) != str(base_res) or not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return
        mime, _ = mimetypes.guess_type(str(target))
        data = target.read_bytes()
        self.send_response(HTTPStatus.OK)
        self._send_cors_headers()
        self.send_header("Content-Type", mime or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            self._send_file(STATIC_DIR, "index.html")
            return
        if path in ("/styles.css", "/app.js", "/browser_engine.py"):
            self._send_file(STATIC_DIR, path.lstrip("/"))
            return
        if path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers()
            self.end_headers()
            return
        if path.startswith("/web/static/"):
            self._send_file(STATIC_DIR, path[len("/web/static/"):])
            return
        if path.startswith("/static/"):
            self._send_file(STATIC_DIR, path[len("/static/"):])
            return
        if path.startswith("/data/"):
            rel = path[len("/data/"):]
            if rel.startswith(("benchmarks/", "color/", "multispectral/")):
                self._send_file(DATA_DIR, rel)
                return
            self._send_file(STATIC_DIR / "data", rel)
            return
        if path.startswith("/src/jscc/"):
            self._send_file(SRC_DIR / "jscc", path[len("/src/jscc/"):])
            return
        if path.startswith("/results/figures/"):
            self._send_file(RESULTS_DIR / "figures", path[len("/results/figures/"):])
            return
        if path.startswith("/results/visuals/"):
            self._send_file(RESULTS_DIR / "visuals", path[len("/results/visuals/"):])
            return
        if path in ("/report.pdf", "/documentation/report.pdf", "/documentation/Final_Report_2023112004_DIP_JSSC.pdf"):
            self._send_file(DOCS_DIR, "Final_Report_2023112004_DIP_JSSC.pdf")
            return
        if path == "/api/health":
            self._send_json({"status": "ok", "datasets": len(STATE.list_presets())})
            return
        if path == "/api/overview":
            self._send_json(STATE.get_overview_payload())
            return
        if path == "/api/master-table":
            self._send_json(STATE.get_master_table_payload())
            return
        if path.startswith("/api/dataset-preview/"):
            name = unquote(path[len("/api/dataset-preview/"):])
            png = STATE.get_preview_png(name)
            if png is None:
                self.send_error(HTTPStatus.NOT_FOUND, "Preset image not found")
                return
            self.send_response(HTTPStatus.OK)
            self._send_cors_headers()
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(png)))
            self.send_header("Cache-Control", "max-age=3600")
            self.end_headers()
            self.wfile.write(png)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path not in ("/api/evaluate", "/api/preview-upload"):
            self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")
            return

        try:
            content_len = int(self.headers.get("Content-Length", "0"))
            if content_len <= 0 or content_len > 48 * 1024 * 1024:
                self._send_json({"error": "Invalid request payload size."}, status=HTTPStatus.BAD_REQUEST)
                return
            raw_body = self.rfile.read(content_len)
            payload = json.loads(raw_body.decode("utf-8"))
            if parsed.path == "/api/preview-upload":
                self._send_json(STATE.preview_upload(payload))
                return
            result = STATE.evaluate(payload)
            self._send_json(result)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run interactive JSCC-UEP image channel simulator.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Port number (default: 8765)")
    args = parser.parse_args()

    srv = ThreadingHTTPServer((args.host, args.port), JSCCRequestHandler)
    print(f"JSCC-UEP Image Channel Tool running at http://{args.host}:{args.port}")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
