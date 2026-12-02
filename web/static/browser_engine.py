"""In-browser Pyodide execution adapter running the real src/jscc pipeline for GitHub Pages."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import tempfile
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

from jscc.channel import water_filling_power
from jscc.io_utils import IMAGE_EXTENSIONS, ImageCube, load_image_cube
from jscc.pipeline import JSCCTransceiver
from jscc.spectral import forward_spectral_transform

METHOD_LABELS: Dict[str, str] = {
    "jscc_uep_rcpc": "Proposed JSCC-UEP (RCPC)",
    "jscc_uep_ldpc": "Proposed JSCC-UEP (LDPC)",
    "separation_waterfilling": "Water-filling + SPIHT",
    "eep_monolithic_spiht": "EEP Monolithic SPIHT",
    "coded_jpeg_rcpc": "Coded JPEG + RCPC (Rc=1/2)",
    "raw_pcm_rcpc": "Raw Spatial PCM + RCPC",
    "unprotected_jpeg": "Unprotected JPEG (Rc=1)",
}

_TRANSCEIVERS: Dict[str, JSCCTransceiver] = {}
_ARTIFACT_CACHE: "OrderedDict[Tuple[str, str, str], Dict[str, Any]]" = OrderedDict()


def _get_txrx(wavelet: str) -> JSCCTransceiver:
    if wavelet not in _TRANSCEIVERS:
        _TRANSCEIVERS[wavelet] = JSCCTransceiver(wavelet=wavelet, levels=5, n_subcarriers=64)
    return _TRANSCEIVERS[wavelet]


def _array_to_png_b64(arr: np.ndarray) -> str:
    arr_u8 = np.clip(np.round(arr), 0, 255).astype(np.uint8)
    im = Image.fromarray(arr_u8)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, tuple):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    return obj


def _load_cube(payload: Dict[str, Any]) -> Tuple[ImageCube, Tuple[int, int, int], int]:
    max_dim = payload.get("max_dim", 512)
    max_dim_int = int(max_dim) if max_dim not in (None, "", "native", 0) else None

    b64_data = str(payload.get("image_b64", "")).strip()
    filename = str(payload.get("filename", "upload.png")).strip()
    if not b64_data:
        raise ValueError("No image bytes provided.")
    if "," in b64_data and b64_data.startswith("data:"):
        b64_data = b64_data.split(",", 1)[1]
    raw_bytes = base64.b64decode(b64_data)
    file_bytes = int(payload.get("file_bytes") or len(raw_bytes))
    if len(raw_bytes) > 32 * 1024 * 1024:
        raise ValueError("Uploaded file exceeds 32 MB limit.")

    suffix = Path(filename).suffix.lower() or ".png"
    allowed_exts = set(IMAGE_EXTENSIONS) | {".webp"}
    if suffix not in allowed_exts:
        raise ValueError(f"Unsupported format '{suffix}'.")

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
        max_val = float(np.max(cube.data))
        if 0.0 < max_val <= 1.0 + 1e-6:
            cube.data = np.clip(cube.data * 255.0, 0.0, 255.0)

    if payload.get("display_name"):
        cube.name = str(payload["display_name"])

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


def preview_upload_json(payload_json: str) -> str:
    payload = json.loads(payload_json)
    cube, orig_shape, file_bytes = _load_cube(payload)
    orig_raw = int(orig_shape[0]) * int(orig_shape[1]) * int(orig_shape[2])
    return json.dumps(
        _sanitize_json(
            {
                "name": cube.name,
                "shape": list(orig_shape),
                "original_shape": list(orig_shape),
                "eval_shape": list(cube.shape_hwc),
                "upload_file_bytes": file_bytes,
                "original_raw_bytes": orig_raw,
                "eval_raw_bytes": int(cube.n_samples),
                "was_resized": list(orig_shape) != list(cube.shape_hwc),
                "modality": cube.modality,
                "preview_b64": _array_to_png_b64(cube.to_rgb_preview()),
            }
        )
    )


def evaluate_json(payload_json: str) -> str:
    payload = json.loads(payload_json)
    t_start = time.time()
    cube, orig_shape, file_bytes = _load_cube(payload)

    channel_case = str(payload.get("channel_case", "case_a"))
    if channel_case not in ("case_a", "case_b"):
        channel_case = "case_a"
    avg_snr_db = float(np.clip(float(payload.get("avg_snr_db", 4.0)), -4.0, 20.0))
    target_bpp = float(np.clip(float(payload.get("target_bpp", 0.5)), 0.15, 2.0))
    wavelet = str(payload.get("wavelet", "cdf97"))
    if wavelet not in ("cdf97", "legall53"):
        wavelet = "cdf97"
    spectral_mode = str(payload.get("spectral_mode", "auto"))
    if spectral_mode not in ("auto", "klt", "ycbcr", "independent"):
        spectral_mode = "auto"
    seed = int(payload.get("seed", 42))

    requested_methods = payload.get(
        "methods",
        ["jscc_uep_rcpc", "jscc_uep_ldpc", "separation_waterfilling", "eep_monolithic_spiht", "raw_pcm_rcpc", "unprotected_jpeg"],
    )
    methods = [m for m in requested_methods if m in JSCCTransceiver.SUPPORTED_METHODS]
    if not methods:
        methods = ["jscc_uep_rcpc", "eep_monolithic_spiht"]

    txrx = _get_txrx(wavelet)
    need_arts = any(
        m not in ("unprotected_jpeg", "unprotected_jpeg_scan", "coded_jpeg_rcpc", "raw_pcm_rcpc")
        for m in methods
    )
    arts = None
    if need_arts:
        h_bytes = hashlib.sha256(np.ascontiguousarray(np.round(cube.data, 2)).tobytes()).hexdigest()[:20]
        cache_key = (f"{h_bytes}_{cube.shape_hwc}", wavelet, spectral_mode)
        if cache_key in _ARTIFACT_CACHE:
            _ARTIFACT_CACHE.move_to_end(cache_key)
            arts = _ARTIFACT_CACHE[cache_key]
        else:
            arts = txrx.prepare_image_artifacts(cube.data, max_bpp=max(target_bpp, 1.6), spectral_mode=spectral_mode)
            _ARTIFACT_CACHE[cache_key] = arts
            while len(_ARTIFACT_CACHE) > 4:
                _ARTIFACT_CACHE.popitem(last=False)

    prof = txrx.channel.sample_profile(channel_case, avg_snr_db=avg_snr_db, seed=seed)
    wf_powers = water_filling_power(prof.channel_gains_sq, 10.0 ** (avg_snr_db / 10.0))
    wf_snrs_db = [
        round(10.0 * float(np.log10(max(pw * (10.0 ** (s / 10.0)), 1e-12))), 2)
        for pw, s in zip(wf_powers, prof.snr_db)
    ]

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
            tier_rows = sorted(
                tier_rows,
                key=lambda x: (0 if x["source_bits"] > 0 else 1, -x["delta_d_mse"]),
            )[:12]

        rec_vis = cube.to_rgb_preview(res.reconstructed)
        eval_results.append(
            {
                "method": m,
                "label": METHOD_LABELS.get(m, m),
                "target_bpp": round(target_bpp, 3),
                "source_bpp": round(src_bpp, 4),
                "channel_bpp": round(ch_bpp, 4),
                "source_bytes": int(round((src_bpp * cube.n_samples) / 8.0)),
                "channel_bytes": int(round((ch_bpp * cube.n_samples) / 8.0)),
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
    orig_raw = int(orig_shape[0]) * int(orig_shape[1]) * int(orig_shape[2])
    return json.dumps(
        _sanitize_json(
            {
                "image_info": {
                    "name": cube.name,
                    "original_shape": list(orig_shape),
                    "eval_shape": list(cube.shape_hwc),
                    "upload_file_bytes": file_bytes,
                    "original_raw_bytes": orig_raw,
                    "eval_raw_bytes": int(cube.n_samples),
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
    )
