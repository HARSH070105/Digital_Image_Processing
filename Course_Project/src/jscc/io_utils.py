"""Image and multispectral cube loading, spectral transforms, and bitstream utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.io as sio
try:
    import tifffile
except ImportError:  # pragma: no cover - optional fallback for browser WASM
    tifffile = None
from PIL import Image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".pgm", ".npy", ".npz", ".mat"}


@dataclass
class ImageCube:
    """Unified container for Grayscale (C=1), Color RGB (C=3), and Multispectral (C>=4) imagery."""

    name: str
    data: np.ndarray                 # (H, W, C) float64
    data_range: float                # e.g. 255.0
    modality: str                    # 'grayscale', 'rgb', or 'multispectral'
    band_names: List[str]
    rgb_proxy_bands: Tuple[int, int, int]  # Band indices used for RGB false-color visualization

    @property
    def shape_hwc(self) -> Tuple[int, int, int]:
        h, w, c = self.data.shape
        return (int(h), int(w), int(c))

    @property
    def n_bands(self) -> int:
        return int(self.data.shape[2])

    @property
    def n_samples(self) -> int:
        return int(self.data.size)

    def to_rgb_preview(self, arr: Optional[np.ndarray] = None) -> np.ndarray:
        """Render any (H, W, C) array to uint8 (H, W) or (H, W, 3) for visual inspection."""
        src = self.data if arr is None else arr
        if src.ndim == 2:
            return np.clip(np.round(src), 0, 255).astype(np.uint8)
        c = src.shape[2]
        if c == 1:
            return np.clip(np.round(src[:, :, 0]), 0, 255).astype(np.uint8)
        if c == 3 and self.modality == "rgb":
            return np.clip(np.round(src), 0, 255).astype(np.uint8)
        # False-color RGB composite for multispectral cubes
        r_i, g_i, b_i = [min(max(int(idx), 0), c - 1) for idx in self.rgb_proxy_bands]
        rgb = src[:, :, [r_i, g_i, b_i]]
        # Contrast-stretch gently using reference cube quantiles if dynamic range differs
        return np.clip(np.round(rgb * (255.0 / max(self.data_range, 1e-6))), 0, 255).astype(np.uint8)


def load_grayscale_image(path: Path, target_size: Tuple[int, int] = (512, 512)) -> np.ndarray:
    """Load an image as float64 2D grayscale array in [0, 255], resized to target_size if needed."""
    with Image.open(path) as im:
        gray = im.convert("L")
        if target_size is not None and gray.size != target_size:
            gray = gray.resize(target_size, Image.Resampling.BICUBIC)
        return np.asarray(gray, dtype=np.float64)


def load_image_cube(
    path: Path,
    target_size: Optional[Tuple[int, int]] = None,
    max_bands: Optional[int] = None,
) -> ImageCube:
    """Load any grayscale, RGB, or multispectral image cube into (H, W, C) float64."""
    suffix = path.suffix.lower()
    name = path.stem

    if suffix == ".npz":
        z = np.load(path)
        arr = np.asarray(z["cube"] if "cube" in z else z[list(z.keys())[0]], dtype=np.float64)
        rgb_bands_arr = z["rgb_bands"] if "rgb_bands" in z else np.array([min(2, arr.shape[2] - 1), min(1, arr.shape[2] - 1), 0])
        rgb_proxy = (int(rgb_bands_arr[0]), int(rgb_bands_arr[1]), int(rgb_bands_arr[2]))
    elif suffix == ".npy":
        arr = np.asarray(np.load(path), dtype=np.float64)
        rgb_proxy = (2, 1, 0) if arr.ndim == 3 and arr.shape[2] >= 3 else (0, 0, 0)
    elif suffix == ".mat":
        mat = sio.loadmat(path)
        candidates = [v for k, v in mat.items() if not k.startswith("__") and isinstance(v, np.ndarray) and v.ndim == 3]
        if not candidates:
            raise ValueError(f"No 3D hyperspectral/multispectral array found in {path}")
        arr = np.asarray(max(candidates, key=lambda x: x.size), dtype=np.float64)
        # Robustly scale raw sensor DN to [0, 255]
        lo, hi = float(np.percentile(arr, 0.05)), float(np.percentile(arr, 99.95))
        arr = np.clip((arr - lo) / max(hi - lo, 1e-6) * 255.0, 0.0, 255.0)
        rgb_proxy = (min(3, arr.shape[2] - 1), min(2, arr.shape[2] - 1), min(1, arr.shape[2] - 1))
    elif suffix in (".tif", ".tiff"):
        try:
            raw = tifffile.imread(path)
            arr = np.asarray(raw, dtype=np.float64)
            # Handle (C, H, W) vs (H, W, C)
            if arr.ndim == 3 and arr.shape[0] <= 32 and arr.shape[1] > 32 and arr.shape[2] > 32:
                arr = np.transpose(arr, (1, 2, 0))
            if arr.ndim == 3 and arr.shape[2] == 4:
                # Could be RGBA or 4-band RGB+NIR; keep all 4 unless standard PNG alpha
                pass
            if np.max(arr) > 255.0:
                lo, hi = float(np.percentile(arr, 0.05)), float(np.percentile(arr, 99.95))
                arr = np.clip((arr - lo) / max(hi - lo, 1e-6) * 255.0, 0.0, 255.0)
            rgb_proxy = (min(2, arr.shape[2] - 1), min(1, arr.shape[2] - 1), 0) if arr.ndim == 3 else (0, 0, 0)
        except Exception:
            with Image.open(path) as im:
                arr = np.asarray(im, dtype=np.float64)
                rgb_proxy = (2, 1, 0) if arr.ndim == 3 and arr.shape[2] >= 3 else (0, 0, 0)
    else:
        with Image.open(path) as im:
            if im.mode in ("RGBA", "LA", "P"):
                im = im.convert("RGB" if im.mode in ("RGBA", "P") else "L")
            arr = np.asarray(im, dtype=np.float64)
            rgb_proxy = (2, 1, 0) if arr.ndim == 3 and arr.shape[2] >= 3 else (0, 0, 0)

    if arr.ndim == 2:
        arr = arr[:, :, None]

    if max_bands is not None and arr.shape[2] > max_bands:
        idx = np.round(np.linspace(0, arr.shape[2] - 1, max_bands)).astype(int)
        arr = arr[:, :, idx]
        rgb_proxy = (min(2, arr.shape[2] - 1), min(1, arr.shape[2] - 1), 0)

    if target_size is not None and (arr.shape[1], arr.shape[0]) != target_size:
        resized = []
        for b in range(arr.shape[2]):
            pil_b = Image.fromarray(np.clip(arr[:, :, b], 0, 255).astype(np.uint8))
            pil_b = pil_b.resize(target_size, Image.Resampling.BICUBIC)
            resized.append(np.asarray(pil_b, dtype=np.float64))
        arr = np.stack(resized, axis=-1)

    c = arr.shape[2]
    if c == 1:
        modality = "grayscale"
        band_names = ["Gray"]
        rgb_proxy = (0, 0, 0)
    elif c == 3:
        modality = "rgb"
        band_names = ["Red", "Green", "Blue"]
        rgb_proxy = (0, 1, 2)
    else:
        modality = "multispectral"
        band_names = [f"Band_{i + 1}" for i in range(c)]

    return ImageCube(
        name=name,
        data=arr,
        data_range=255.0,
        modality=modality,
        band_names=band_names,
        rgb_proxy_bands=rgb_proxy,
    )


def discover_images(data_dir: Path, include_custom: bool = True) -> Dict[str, Path]:
    """Return mapping of grayscale image stem -> path from data/benchmarks and optionally data/custom."""
    images: Dict[str, Path] = {}
    bench_dir = data_dir / "benchmarks"
    if bench_dir.exists():
        for p in sorted(bench_dir.iterdir()):
            if p.suffix.lower() in IMAGE_EXTENSIONS and not p.name.startswith("."):
                images[p.stem] = p

    if include_custom:
        custom_dir = data_dir / "custom"
        if custom_dir.exists():
            for p in sorted(custom_dir.iterdir()):
                if p.suffix.lower() in IMAGE_EXTENSIONS and not p.name.startswith("."):
                    key = p.stem if p.stem not in images else f"custom_{p.stem}"
                    images[key] = p
    return images


def discover_all_datasets(data_dir: Path) -> Dict[str, Dict[str, Path]]:
    """Discover benchmark datasets grouped by modality: grayscale, rgb, multispectral, custom."""
    groups: Dict[str, Dict[str, Path]] = {
        "grayscale": {},
        "rgb": {},
        "multispectral": {},
        "custom": {},
    }
    mapping = [
        ("grayscale", data_dir / "benchmarks"),
        ("rgb", data_dir / "color"),
        ("multispectral", data_dir / "multispectral"),
        ("custom", data_dir / "custom"),
    ]
    for grp_name, folder in mapping:
        if folder.exists():
            for p in sorted(folder.iterdir()):
                if p.suffix.lower() in IMAGE_EXTENSIONS and not p.name.startswith(".") and p.name != "README.md":
                    groups[grp_name][p.stem] = p
    return groups


def bits_to_bytes(bits: np.ndarray) -> bytes:
    """Pack a 1D uint8/bool bit array (MSB-first) into bytes."""
    bits_u8 = np.asarray(bits, dtype=np.uint8)
    return np.packbits(bits_u8, bitorder="big").tobytes()


def bytes_to_bits(raw: bytes, n_bits: int) -> np.ndarray:
    """Unpack bytes (MSB-first) to exact length n_bits."""
    arr = np.frombuffer(raw, dtype=np.uint8)
    bits = np.unpackbits(arr, bitorder="big")
    return bits[:n_bits].astype(np.uint8)
