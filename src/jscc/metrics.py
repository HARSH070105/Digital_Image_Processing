"""Objective visual quality, spectral fidelity, and robustness metrics."""

from __future__ import annotations

from typing import Dict

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def compute_sam_degrees(reference: np.ndarray, reconstructed: np.ndarray) -> float:
    """Compute mean Spectral Angle Mapper (SAM) in degrees across spatial pixels (lower is better)."""
    if reference.ndim < 3 or reference.shape[2] < 2:
        return 0.0
    ref_flat = reference.reshape(-1, reference.shape[2])
    rec_flat = reconstructed.reshape(-1, reconstructed.shape[2])
    num = np.sum(ref_flat * rec_flat, axis=1)
    den = np.linalg.norm(ref_flat, axis=1) * np.linalg.norm(rec_flat, axis=1)
    valid = den > 1e-8
    if not np.any(valid):
        return 0.0
    cos_ang = np.clip(num[valid] / den[valid], -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(cos_ang))
    return float(np.mean(angles_deg))


def compute_ergas(reference: np.ndarray, reconstructed: np.ndarray, ratio: float = 1.0) -> float:
    """Compute ERGAS (dimensionless global relative multi-band reconstruction error, lower is better)."""
    if reference.ndim < 3:
        ref = reference[:, :, None]
        rec = reconstructed[:, :, None]
    else:
        ref = reference
        rec = reconstructed
    n_bands = ref.shape[2]
    rel_sq_sum = 0.0
    for b in range(n_bands):
        mu = float(np.mean(ref[:, :, b]))
        rmse = float(np.sqrt(np.mean((ref[:, :, b] - rec[:, :, b]) ** 2)))
        rel_sq_sum += (rmse / max(mu, 1e-3)) ** 2
    return float(100.0 * ratio * np.sqrt(rel_sq_sum / max(n_bands, 1)))


def compute_image_metrics(
    reference: np.ndarray,
    reconstructed: np.ndarray,
    data_range: float = 255.0,
    catastrophic_psnr_threshold: float = 15.0,
) -> Dict[str, float]:
    """Compute MSE, MAE, PSNR (dB), mean band-wise SSIM, SAM (deg), ERGAS, and failure flag.

    Supports both 2D grayscale (H, W) and 3D color/multispectral cubes (H, W, C).
    """
    ref = np.clip(np.asarray(reference, dtype=np.float64), 0.0, data_range)
    rec = np.clip(np.asarray(reconstructed, dtype=np.float64), 0.0, data_range)

    mse = float(np.mean((ref - rec) ** 2))
    mae = float(np.mean(np.abs(ref - rec)))
    if mse <= 1e-12:
        psnr = 100.0
    else:
        psnr = float(peak_signal_noise_ratio(ref, rec, data_range=data_range))

    if ref.ndim == 2:
        ssim = float(structural_similarity(ref, rec, data_range=data_range))
        sam_deg = 0.0
        ergas = compute_ergas(ref, rec)
    else:
        c = ref.shape[2]
        band_ssims = [
            float(structural_similarity(ref[:, :, b], rec[:, :, b], data_range=data_range))
            for b in range(c)
        ]
        ssim = float(np.mean(band_ssims))
        sam_deg = compute_sam_degrees(ref, rec)
        ergas = compute_ergas(ref, rec)

    catastrophic = 1.0 if psnr < catastrophic_psnr_threshold else 0.0

    return {
        "mse": mse,
        "mae": mae,
        "psnr_db": psnr,
        "ssim": ssim,
        "sam_deg": sam_deg,
        "ergas": ergas,
        "catastrophic_failure": catastrophic,
    }
