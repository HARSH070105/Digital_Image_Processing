"""Multi-level 2D-DWT decomposition for arbitrary shapes and bit-plane sensitivity analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pywt

WAVELET_MAP: Dict[str, str] = {
    "cdf97": "bior4.4",
    "legall53": "bior2.2",
    "haar": "haar",
}


@dataclass
class WaveletPyramid:
    """Structured container for an L-level 2D-DWT coefficient pyramid."""

    coeffs: List
    slices: List
    wavelet_name: str
    pywt_name: str
    levels: int
    image_shape: Tuple[int, int]
    padded_shape: Tuple[int, int]
    mode: str = "periodization"

    def to_matrix(self) -> np.ndarray:
        """Pack the DWT pyramid into a single (H_pad, W_pad) float64 array."""
        arr, _ = pywt.coeffs_to_array(self.coeffs)
        return arr

    def subband_masks(self) -> Dict[str, Tuple[slice, slice]]:
        """Return (row_slice, col_slice) inside the packed matrix for every subband."""
        _, slices = pywt.coeffs_to_array(self.coeffs)
        masks: Dict[str, Tuple[slice, slice]] = {"LL": slices[0]}
        for idx, detail_dict in enumerate(slices[1:]):
            level = self.levels - idx
            masks[f"LH{level}"] = detail_dict["da"]
            masks[f"HL{level}"] = detail_dict["ad"]
            masks[f"HH{level}"] = detail_dict["dd"]
        return masks

    def reconstruct(self, matrix: Optional[np.ndarray] = None, clip_bounds: Optional[Tuple[float, float]] = (0.0, 255.0)) -> np.ndarray:
        """Reconstruct 2D spatial band from this pyramid or an updated packed matrix."""
        if matrix is None:
            coeffs = self.coeffs
        else:
            coeffs = pywt.array_to_coeffs(matrix, self.slices, output_format="wavedec2")
        rec = pywt.waverec2(coeffs, wavelet=self.pywt_name, mode=self.mode)
        h, w = self.image_shape
        rec_crop = rec[:h, :w]
        if clip_bounds is not None:
            rec_crop = np.clip(rec_crop, clip_bounds[0], clip_bounds[1])
        return rec_crop


def resolve_wavelet_name(wavelet: str) -> str:
    return WAVELET_MAP.get(wavelet.lower(), wavelet)


def effective_levels_for_shape(height: int, width: int, requested_levels: int) -> int:
    """Ensure dyadic DWT levels fit safely inside arbitrary (H, W) dimensions."""
    min_dim = max(min(height, width), 8)
    max_safe = max(2, int(np.floor(np.log2(min_dim))) - 2)
    return max(2, min(requested_levels, max_safe))


def decompose_dwt(
    image: np.ndarray,
    wavelet: str = "cdf97",
    levels: int = 5,
    mode: str = "periodization",
) -> WaveletPyramid:
    """Compute L-level 2D-DWT decomposition supporting arbitrary (H, W) shapes via edge-reflect padding."""
    arr = np.asarray(image, dtype=np.float64)
    h, w = int(arr.shape[0]), int(arr.shape[1])
    eff_levels = effective_levels_for_shape(h, w, levels)
    mult = 1 << eff_levels

    pad_h = (mult - (h % mult)) % mult
    pad_w = (mult - (w % mult)) % mult
    if pad_h > 0 or pad_w > 0:
        arr_pad = np.pad(arr, ((0, pad_h), (0, pad_w)), mode="edge")
    else:
        arr_pad = arr

    pywt_name = resolve_wavelet_name(wavelet)
    coeffs = pywt.wavedec2(arr_pad, wavelet=pywt_name, level=eff_levels, mode=mode)
    _, slices = pywt.coeffs_to_array(coeffs)
    return WaveletPyramid(
        coeffs=coeffs,
        slices=slices,
        wavelet_name=wavelet,
        pywt_name=pywt_name,
        levels=eff_levels,
        image_shape=(h, w),
        padded_shape=(int(arr_pad.shape[0]), int(arr_pad.shape[1])),
        mode=mode,
    )


def reconstruct_dwt(
    pyramid: WaveletPyramid,
    matrix: Optional[np.ndarray] = None,
    clip_bounds: Optional[Tuple[float, float]] = (0.0, 255.0),
) -> np.ndarray:
    """Inverse 2D-DWT reconstruction."""
    return pyramid.reconstruct(matrix, clip_bounds=clip_bounds)


def subband_tiers(levels: int = 5) -> List[Tuple[str, List[str]]]:
    """Build priority subband tiers from coarse LL down to finest HH1 for any level >= 2."""
    if levels >= 5:
        return [
            ("T1_LL_Coarse", ["LL"]),
            ("T2_LH_HL_Coarse", [f"LH{levels}", f"HL{levels}", f"LH{levels - 1}", f"HL{levels - 1}"]),
            ("T3_Mid_Edges_Coarse_Diag", [f"LH{levels - 2}", f"HL{levels - 2}", f"HH{levels}", f"HH{levels - 1}"]),
            ("T4_Fine_Edges_Mid_Diag", ["LH2", "HL2", f"HH{levels - 2}"]),
            ("T5_Finest_Edges_Fine_Diag", ["LH1", "HL1", "HH2"]),
            ("T6_HH1_Finest_Detail", ["HH1"]),
        ]
    # Generic grouping for smaller spatial dimensions (e.g. levels=3 or 4 on 145x145 multispectral)
    tiers: List[Tuple[str, List[str]]] = [("T1_LL_Coarse", ["LL"])]
    tiers.append(("T2_LH_HL_Coarse", [f"LH{levels}", f"HL{levels}"]))
    if levels >= 3:
        mid_sbs = []
        for l in range(levels - 1, 1, -1):
            mid_sbs.extend([f"LH{l}", f"HL{l}", f"HH{l + 1}"])
        tiers.append(("T3_Mid_Edges_Diag", mid_sbs))
        tiers.append(("T4_Finest_Edges_Fine_Diag", ["LH1", "HL1", "HH2"]))
    else:
        tiers.append(("T3_Coarse_Diag_Finest_Edges", [f"HH{levels}", "LH1", "HL1"]))
    tiers.append(("T5_HH1_Finest_Detail", ["HH1"]))
    return tiers


def measure_subband_bitplane_sensitivity(
    image: np.ndarray,
    wavelet: str = "cdf97",
    levels: int = 5,
    rng_seed: int = 42,
) -> List[Dict[str, float]]:
    """Measure empirical MSE distortion impact (Delta D_i) by systematically flipping bit-plane bits."""
    rng = np.random.default_rng(rng_seed)
    band_2d = image[:, :, 0] if image.ndim == 3 else image
    pyr = decompose_dwt(band_2d, wavelet=wavelet, levels=levels)
    mat = pyr.to_matrix()
    masks = pyr.subband_masks()
    ref = pyr.reconstruct(mat)

    max_abs = float(np.max(np.abs(mat)))
    n_max = int(np.floor(np.log2(max(max_abs, 1.0))))
    q_mat = np.round(mat).astype(np.int64)

    rows: List[Dict[str, float]] = []
    for sb_name, (rs, cs) in masks.items():
        sub = q_mat[rs, cs]
        n_coeffs = sub.size
        sub_energy = float(np.mean(mat[rs, cs] ** 2))
        max_sb_plane = int(np.floor(np.log2(max(int(np.max(np.abs(sub))), 1))))

        for bp in range(max_sb_plane, max(max_sb_plane - 4, -1), -1):
            n_trials = min(16, n_coeffs)
            flat_idx = rng.choice(n_coeffs, size=n_trials, replace=False)
            mse_list = []
            for idx in flat_idx:
                r_loc, c_loc = divmod(int(idx), sub.shape[1])
                test = q_mat.astype(np.float64).copy()
                val = int(abs(sub[r_loc, c_loc])) ^ (1 << bp)
                sgn = 1 if sub[r_loc, c_loc] >= 0 else -1
                test[(rs.start or 0) + r_loc, (cs.start or 0) + c_loc] = float(sgn * val)
                rec_p = pyr.reconstruct(test)
                mse_list.append(float(np.mean((ref - rec_p) ** 2)))

            rows.append(
                {
                    "subband": sb_name,
                    "bitplane": int(bp),
                    "bitplane_rel_msb": int(n_max - bp),
                    "n_coeffs": int(n_coeffs),
                    "mean_energy": sub_energy,
                    "delta_mse_per_bit_flip": float(np.mean(mse_list)),
                    "std_mse_per_bit_flip": float(np.std(mse_list)),
                }
            )
    return rows
