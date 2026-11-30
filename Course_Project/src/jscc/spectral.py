"""Spectral decorrelation transforms (KLT/PCA, YCbCr, Independent) for arbitrary C-band imagery."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class SpectralTransformState:
    """Invertible spectral transform parameters for a C-band image cube."""

    mode: str                    # 'klt', 'ycbcr', or 'independent'
    n_bands: int
    mean_vec: np.ndarray         # (C,) float32
    eig_vecs: np.ndarray         # (C, C) float32 (columns are spectral basis vectors)
    eig_vals: np.ndarray         # (C,) float64 spectral variance per transformed band
    header_bits: np.ndarray      # Compact binary representation of spectral side-info (if KLT)


def serialize_klt_header(mean_vec: np.ndarray, eig_vecs: np.ndarray) -> np.ndarray:
    """Serialize KLT mean vector & eigenvector matrix (float32) into a 1D uint8 bit array."""
    buf = np.concatenate([mean_vec.astype(np.float32).ravel(), eig_vecs.astype(np.float32).ravel()]).tobytes()
    return np.unpackbits(np.frombuffer(buf, dtype=np.uint8), bitorder="big").astype(np.uint8)


def deserialize_klt_header(bits: np.ndarray, n_bands: int) -> Tuple[np.ndarray, np.ndarray]:
    """Reconstruct KLT mean vector and eigenvector matrix from transmitted header bits."""
    raw = np.packbits(np.asarray(bits, dtype=np.uint8), bitorder="big").tobytes()
    n_floats = n_bands + n_bands * n_bands
    arr = np.frombuffer(raw[: n_floats * 4], dtype=np.float32).astype(np.float64)
    mean_vec = arr[:n_bands]
    eig_vecs = arr[n_bands:].reshape(n_bands, n_bands)
    return mean_vec, eig_vecs


# ITU-R BT.601 RGB <-> YCbCr matrices
_RGB_TO_YCBCR = np.array(
    [
        [0.299, 0.587, 0.114],
        [-0.168736, -0.331264, 0.5],
        [0.5, -0.418688, -0.081312],
    ],
    dtype=np.float64,
)
_YCBCR_TO_RGB = np.linalg.inv(_RGB_TO_YCBCR)


def forward_spectral_transform(
    cube: np.ndarray,
    mode: str = "auto",
) -> Tuple[np.ndarray, SpectralTransformState]:
    """Transform (H, W, C) cube into uncorrelated spectral bands ordered by importance.

    Modes:
      - 'auto': uses 'independent' for C=1, 'klt' for C >= 2 (optimal spectral energy compaction).
      - 'klt': Karhunen-Loeve Transform (PCA) across C bands, sorting eigenbands by variance.
      - 'ycbcr': ITU-R BT.601 transform for C=3 RGB (zero metadata overhead).
      - 'independent': no cross-band transform (treats all spectral channels directly).
    """
    arr = np.asarray(cube, dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    h, w, c = arr.shape

    chosen = mode.lower()
    if chosen == "auto":
        chosen = "independent" if c == 1 else "klt"

    if c == 1 or chosen == "independent":
        vars_ = np.var(arr.reshape(-1, c), axis=0)
        state = SpectralTransformState(
            mode="independent",
            n_bands=c,
            mean_vec=np.zeros(c, dtype=np.float32),
            eig_vecs=np.eye(c, dtype=np.float32),
            eig_vals=vars_,
            header_bits=np.zeros(0, dtype=np.uint8),
        )
        return arr.copy(), state

    if chosen == "ycbcr":
        if c != 3:
            raise ValueError(f"YCbCr spectral mode requires 3 channels, got C={c}")
        flat = arr.reshape(-1, 3)
        ycbcr = np.einsum("nc,dc->nd", flat, _RGB_TO_YCBCR)
        # Shift Cb/Cr by +128 so all channels sit cleanly in [0, 255]
        ycbcr[:, 1:] += 128.0
        out = ycbcr.reshape(h, w, 3)
        vars_ = np.var(ycbcr, axis=0)
        state = SpectralTransformState(
            mode="ycbcr",
            n_bands=3,
            mean_vec=np.array([0.0, 128.0, 128.0], dtype=np.float32),
            eig_vecs=_RGB_TO_YCBCR.astype(np.float32),
            eig_vals=vars_,
            header_bits=np.zeros(0, dtype=np.uint8),
        )
        return out, state

    if chosen == "klt":
        flat = arr.reshape(-1, c)
        mu = np.mean(flat, axis=0)
        centered = flat - mu[None, :]
        cov = np.einsum("ni,nj->ij", centered, centered) / max(len(centered) - 1, 1)
        eig_vals, eig_vecs = np.linalg.eigh(cov)
        order = np.argsort(eig_vals)[::-1]
        eig_vals = np.maximum(eig_vals[order], 0.0)
        eig_vecs = eig_vecs[:, order]  # (C, C) columns

        # Quantize mean_vec & eig_vecs to float32 before projecting so encoder & decoder match
        mu_f32 = mu.astype(np.float32)
        vecs_f32 = eig_vecs.astype(np.float32)
        proj = np.einsum("nc,cd->nd", flat - mu_f32.astype(np.float64)[None, :], vecs_f32.astype(np.float64))
        out = proj.reshape(h, w, c)
        hdr_bits = serialize_klt_header(mu_f32, vecs_f32)
        state = SpectralTransformState(
            mode="klt",
            n_bands=c,
            mean_vec=mu_f32,
            eig_vecs=vecs_f32,
            eig_vals=eig_vals,
            header_bits=hdr_bits,
        )
        return out, state

    raise ValueError(f"Unknown spectral mode: {mode}")


def inverse_spectral_transform(
    transformed_cube: np.ndarray,
    state: SpectralTransformState,
    rx_header_bits: Optional[np.ndarray] = None,
    data_range: float = 255.0,
) -> np.ndarray:
    """Invert spectral transform from decoded eigenbands/YCbCr/independent bands back to [0, data_range]."""
    h, w, c = transformed_cube.shape
    if state.mode == "independent":
        return np.clip(transformed_cube, 0.0, data_range)

    if state.mode == "ycbcr":
        flat = transformed_cube.reshape(-1, 3).copy()
        flat[:, 1:] -= 128.0
        rgb = np.einsum("nc,dc->nd", flat, _YCBCR_TO_RGB)
        return np.clip(rgb.reshape(h, w, 3), 0.0, data_range)

    if state.mode == "klt":
        if rx_header_bits is not None and len(rx_header_bits) == len(state.header_bits):
            mu, vecs = deserialize_klt_header(rx_header_bits, c)
        else:
            mu = state.mean_vec.astype(np.float64)
            vecs = state.eig_vecs.astype(np.float64)
        flat = transformed_cube.reshape(-1, c)
        rec = np.einsum("nd,cd->nc", flat, vecs) + mu[None, :]
        # Guard against NaN/Inf if header corrupted
        rec = np.nan_to_num(rec, nan=0.0, posinf=data_range, neginf=0.0)
        return np.clip(rec.reshape(h, w, c), 0.0, data_range)

    raise ValueError(f"Unknown spectral mode: {state.mode}")
