#!/usr/bin/env python3
"""Download and prepare real Grayscale, Color RGB, and Multispectral benchmark datasets.

Data sources:
1. USC-SIPI Image Database & Standard Test Images (Grayscale 512x512 & Color RGB 512x512):
   https://sipi.usc.edu/database/database.php?volume=misc
   https://github.com/mohammadimtiazz/standard-test-images-for-Image-Processing
2. scikit-image canonical datasets (Cameraman 512x512 Gray, Astronaut 512x512 RGB):
   https://scikit-image.org/docs/stable/api/skimage.data.html
3. UPV/EHU Computational Intelligence Group Hyperspectral/Multispectral Benchmarks
   (Indian Pines AVIRIS, Pavia University ROSIS, Salinas Valley AVIRIS):
   https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes

Raw downloads are stored in data/raw/, standardized datasets in:
  - data/benchmarks/    (512x512 grayscale PNGs)
  - data/color/         (512x512 3-band RGB PNGs)
  - data/multispectral/ (8-band / 16-band float32 multispectral .npz cubes)
and full provenance (URL, SHA-256, dimensions, spectral bands) in data/dataset_manifest.json.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import scipy.io as sio
import tifffile
from PIL import Image
from skimage import data as skimage_data

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
BENCHMARK_DIR = PROJECT_ROOT / "data" / "benchmarks"
COLOR_DIR = PROJECT_ROOT / "data" / "color"
MS_DIR = PROJECT_ROOT / "data" / "multispectral"
CUSTOM_DIR = PROJECT_ROOT / "data" / "custom"
MANIFEST_PATH = PROJECT_ROOT / "data" / "dataset_manifest.json"

TARGET_SIZE = (512, 512)

GRAYSCALE_SOURCES: List[Dict[str, str]] = [
    {
        "name": "lena",
        "filename": "lena_gray_512.tif",
        "url": "https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images/lena_gray_512.tif",
        "fallback_url": "http://www.cs.cmu.edu/~chuck/lennapg/lena_std.tif",
        "source_label": "Standard Test Images / CMU Lenna Archive",
        "citation_url": "http://www.cs.cmu.edu/~chuck/lennapg/",
        "description": "Classic 512x512 portrait benchmark with smooth regions, edges, and fine hair textures.",
    },
    {
        "name": "barbara",
        "filename": "barbara.bmp",
        "url": "https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images/barbara.bmp",
        "fallback_url": "https://www.hlevkin.com/hlevkin/TestImages/barbara.pgm",
        "source_label": "Standard Test Images for Image Processing (barbara.bmp)",
        "citation_url": "https://github.com/mohammadimtiazz/standard-test-images-for-Image-Processing",
        "description": "512x512 grayscale texture benchmark featuring high-frequency periodic stripes on scarf and tablecloth.",
    },
    {
        "name": "peppers",
        "filename": "peppers_gray.tif",
        "url": "https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images/peppers_gray.tif",
        "fallback_url": "https://sipi.usc.edu/database/download.php?vol=misc&img=4.2.07",
        "source_label": "USC-SIPI Image Database (Vol. 3 Misc, 4.2.07)",
        "citation_url": "https://sipi.usc.edu/database/database.php?volume=misc",
        "description": "USC-SIPI peppers benchmark combining large smooth gradients with sharp object boundaries.",
    },
    {
        "name": "mandrill",
        "filename": "mandril_gray.tif",
        "url": "https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images/mandril_gray.tif",
        "fallback_url": "https://sipi.usc.edu/database/download.php?vol=misc&img=4.2.03",
        "source_label": "USC-SIPI Image Database (Vol. 3 Misc, 4.2.03)",
        "citation_url": "https://sipi.usc.edu/database/database.php?volume=misc",
        "description": "USC-SIPI mandrill (baboon) benchmark dominated by dense high-frequency fur and whiskers.",
    },
    {
        "name": "boat",
        "filename": "boat.png",
        "url": "https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images/boat.png",
        "fallback_url": "https://sipi.usc.edu/database/download.php?vol=misc&img=boat.512",
        "source_label": "USC-SIPI Image Database (Vol. 3 Misc, boat.512)",
        "citation_url": "https://sipi.usc.edu/database/database.php?volume=misc",
        "description": "USC-SIPI 512x512 monochrome fishing boat with fine mast rigging and water reflections.",
    },
    {
        "name": "house",
        "filename": "house.tif",
        "url": "https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images/house.tif",
        "fallback_url": "https://sipi.usc.edu/database/download.php?vol=misc&img=4.1.05",
        "source_label": "USC-SIPI Image Database (Vol. 3 Misc, 4.1.05)",
        "citation_url": "https://sipi.usc.edu/database/database.php?volume=misc",
        "description": "Architectural benchmark with clean geometric edges and textured roof/brick patterns.",
    },
]

COLOR_SOURCES: List[Dict[str, str]] = [
    {
        "name": "lena_color",
        "filename": "lena_color_512.tif",
        "url": "https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images/lena_color_512.tif",
        "fallback_url": "http://www.cs.cmu.edu/~chuck/lennapg/lena_std.tif",
        "source_label": "Standard Test Images / CMU Lenna Color (512x512 RGB)",
        "citation_url": "http://www.cs.cmu.edu/~chuck/lennapg/",
        "description": "512x512 3-band RGB portrait benchmark for color spectral decorrelation (YCbCr / KLT).",
    },
    {
        "name": "peppers_color",
        "filename": "peppers_color.tif",
        "url": "https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images/peppers_color.tif",
        "fallback_url": "https://sipi.usc.edu/database/download.php?vol=misc&img=4.2.07",
        "source_label": "USC-SIPI Image Database (Vol. 3 Misc, 4.2.07 RGB)",
        "citation_url": "https://sipi.usc.edu/database/database.php?volume=misc",
        "description": "512x512 RGB peppers with strong red/green/yellow chrominance separation.",
    },
    {
        "name": "mandrill_color",
        "filename": "mandril_color.tif",
        "url": "https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images/mandril_color.tif",
        "fallback_url": "https://sipi.usc.edu/database/download.php?vol=misc&img=4.2.03",
        "source_label": "USC-SIPI Image Database (Vol. 3 Misc, 4.2.03 RGB)",
        "citation_url": "https://sipi.usc.edu/database/database.php?volume=misc",
        "description": "512x512 RGB mandrill with vivid blue/red facial color contrast and fine fur texture.",
    },
]

MULTISPECTRAL_SOURCES: List[Dict[str, object]] = [
    {
        "name": "indian_pines_8band",
        "raw_filename": "Indian_pines_corrected.mat",
        "mat_key": "indian_pines_corrected",
        "url": "https://raw.githubusercontent.com/YonghaoXu/RPNet/master/dataset/Indian_pines_corrected.mat",
        "fallback_url": "http://www.ehu.eus/ccwintco/uploads/6/67/Indian_pines_corrected.mat",
        "source_label": "AVIRIS Indian Pines (UPV/EHU Hyperspectral Benchmark via RPNet Mirror)",
        "citation_url": "https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes#Indian_Pines",
        "n_bands": 8,
        "crop_hw": None,  # 145x145 native
        "rgb_bands": [2, 1, 0],
        "description": "8-band VNIR/SWIR multispectral subset sampled across 200 AVIRIS channels (400-2500 nm) over Indiana agricultural/forest test site.",
    },
    {
        "name": "indian_pines_16band",
        "raw_filename": "Indian_pines_corrected.mat",
        "mat_key": "indian_pines_corrected",
        "url": "https://raw.githubusercontent.com/YonghaoXu/RPNet/master/dataset/Indian_pines_corrected.mat",
        "fallback_url": "http://www.ehu.eus/ccwintco/uploads/6/67/Indian_pines_corrected.mat",
        "source_label": "AVIRIS Indian Pines 16-Band (UPV/EHU Hyperspectral Benchmark via RPNet Mirror)",
        "citation_url": "https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes#Indian_Pines",
        "n_bands": 16,
        "crop_hw": None,
        "rgb_bands": [5, 3, 1],
        "description": "16-band high-spectral-resolution cube sampled across 200 AVIRIS channels (400-2500 nm).",
    },
    {
        "name": "pavia_urban_8band",
        "raw_filename": "PaviaU.mat",
        "mat_key": "paviaU",
        "url": "https://huggingface.co/datasets/Tanishq165/HSI_Datasets/resolve/main/Pavia%20University/PaviaU_data.mat",
        "fallback_url": "https://raw.githubusercontent.com/qianngli/ASPS_MN/master/PaviaU.mat",
        "source_label": "ROSIS Pavia University (UPV/EHU Urban Multispectral Benchmark via HuggingFace HSI_Datasets)",
        "citation_url": "https://huggingface.co/datasets/Tanishq165/HSI_Datasets",
        "n_bands": 8,
        "crop_hw": [256, 256],
        "rgb_bands": [4, 2, 0],
        "description": "256x256x8 urban multispectral crop sampled across 103 ROSIS channels (430-860 nm) featuring roofs, asphalt, and vegetation.",
    },
    {
        "name": "salinas_8band",
        "raw_filename": "Salinas_corrected.mat",
        "mat_key": "salinas_corrected",
        "url": "https://huggingface.co/datasets/Tanishq165/HSI_Datasets/resolve/main/Salinas/salinas_data.mat",
        "fallback_url": "http://www.ehu.eus/ccwintco/uploads/a/a3/Salinas_corrected.mat",
        "source_label": "AVIRIS Salinas Valley (UPV/EHU Agricultural Multispectral Benchmark via HuggingFace HSI_Datasets)",
        "citation_url": "https://huggingface.co/datasets/Tanishq165/HSI_Datasets",
        "n_bands": 8,
        "crop_hw": [256, 217],
        "rgb_bands": [2, 1, 0],
        "description": "256x217x8 agricultural multispectral crop sampled across 204 AVIRIS channels (400-2500 nm) over Salinas Valley, California.",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_with_fallback(url: str, fallback_url: Optional[str], dest: Path) -> str:
    headers = {"User-Agent": "Mozilla/5.0 (JSCC-DIP-Research-Benchmark/1.0)"}
    for candidate in [u for u in (url, fallback_url) if u]:
        try:
            req = urllib.request.Request(candidate, headers=headers)
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            if len(data) < 1024:
                raise ValueError(f"Downloaded payload unexpectedly small ({len(data)} bytes)")
            dest.write_bytes(data)
            return candidate
        except Exception as exc:
            print(f"  [warn] failed {candidate}: {exc}")
    raise RuntimeError(f"Could not download {dest.name} from primary or fallback URL")


def load_any_image(path: Path) -> Image.Image:
    try:
        with Image.open(path) as im:
            im.load()
            return im.copy()
    except Exception:
        arr = tifffile.imread(path)
        if arr.ndim == 3 and arr.shape[-1] > 3:
            arr = arr[..., :3]
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    COLOR_DIR.mkdir(parents=True, exist_ok=True)
    MS_DIR.mkdir(parents=True, exist_ok=True)
    CUSTOM_DIR.mkdir(parents=True, exist_ok=True)

    gray_manifest: List[Dict[str, object]] = []
    color_manifest: List[Dict[str, object]] = []
    ms_manifest: List[Dict[str, object]] = []

    # 1. Grayscale 512x512 benchmarks
    for item in GRAYSCALE_SOURCES:
        name = item["name"]
        raw_path = RAW_DIR / item["filename"]
        out_path = BENCHMARK_DIR / f"{name}.png"
        print(f"[Gray] {name}...")
        used_url = item["url"]
        if not raw_path.exists():
            used_url = download_with_fallback(item["url"], item.get("fallback_url"), raw_path)
        im = load_any_image(raw_path)
        orig_size = list(im.size)
        orig_mode = im.mode
        gray = im.convert("L")
        if gray.size != TARGET_SIZE:
            gray = gray.resize(TARGET_SIZE, Image.Resampling.BICUBIC)
        gray.save(out_path)
        gray_manifest.append(
            {
                "name": name,
                "benchmark_path": str(out_path.relative_to(PROJECT_ROOT)),
                "raw_path": str(raw_path.relative_to(PROJECT_ROOT)),
                "source_label": item["source_label"],
                "download_url": used_url,
                "citation_url": item["citation_url"],
                "original_size": orig_size,
                "original_mode": orig_mode,
                "standardized_size": [512, 512, 1],
                "sha256_raw": sha256_file(raw_path),
                "sha256_processed": sha256_file(out_path),
                "description": item["description"],
            }
        )

    print("[Gray] cameraman (skimage.data.camera)...")
    cam_arr = np.asarray(skimage_data.camera(), dtype=np.uint8)
    cam_raw = RAW_DIR / "cameraman_skimage.png"
    cam_out = BENCHMARK_DIR / "cameraman.png"
    Image.fromarray(cam_arr).save(cam_raw)
    Image.fromarray(cam_arr).save(cam_out)
    gray_manifest.append(
        {
            "name": "cameraman",
            "benchmark_path": str(cam_out.relative_to(PROJECT_ROOT)),
            "raw_path": str(cam_raw.relative_to(PROJECT_ROOT)),
            "source_label": "MIT / scikit-image canonical data (skimage.data.camera)",
            "download_url": "https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.camera",
            "citation_url": "https://scikit-image.org/docs/stable/api/skimage.data.html",
            "original_size": [int(cam_arr.shape[1]), int(cam_arr.shape[0])],
            "original_mode": "L",
            "standardized_size": [512, 512, 1],
            "sha256_raw": sha256_file(cam_raw),
            "sha256_processed": sha256_file(cam_out),
            "description": "Classic 512x512 cameraman benchmark featuring sharp silhouette edges and low-contrast grass/sky.",
        }
    )

    # 2. Color RGB 512x512 benchmarks
    for item in COLOR_SOURCES:
        name = item["name"]
        raw_path = RAW_DIR / item["filename"]
        out_path = COLOR_DIR / f"{name}.png"
        print(f"[RGB] {name}...")
        used_url = item["url"]
        if not raw_path.exists():
            used_url = download_with_fallback(item["url"], item.get("fallback_url"), raw_path)
        im = load_any_image(raw_path)
        orig_size = list(im.size)
        orig_mode = im.mode
        rgb = im.convert("RGB")
        if rgb.size != TARGET_SIZE:
            rgb = rgb.resize(TARGET_SIZE, Image.Resampling.BICUBIC)
        rgb.save(out_path)
        color_manifest.append(
            {
                "name": name,
                "benchmark_path": str(out_path.relative_to(PROJECT_ROOT)),
                "raw_path": str(raw_path.relative_to(PROJECT_ROOT)),
                "source_label": item["source_label"],
                "download_url": used_url,
                "citation_url": item["citation_url"],
                "original_size": orig_size,
                "original_mode": orig_mode,
                "standardized_size": [512, 512, 3],
                "sha256_raw": sha256_file(raw_path),
                "sha256_processed": sha256_file(out_path),
                "description": item["description"],
            }
        )

    print("[RGB] astronaut (skimage.data.astronaut)...")
    astro_arr = np.asarray(skimage_data.astronaut(), dtype=np.uint8)
    astro_raw = RAW_DIR / "astronaut_skimage.png"
    astro_out = COLOR_DIR / "astronaut_color.png"
    Image.fromarray(astro_arr).save(astro_raw)
    Image.fromarray(astro_arr).save(astro_out)
    color_manifest.append(
        {
            "name": "astronaut_color",
            "benchmark_path": str(astro_out.relative_to(PROJECT_ROOT)),
            "raw_path": str(astro_raw.relative_to(PROJECT_ROOT)),
            "source_label": "NASA / scikit-image canonical RGB data (skimage.data.astronaut)",
            "download_url": "https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut",
            "citation_url": "https://scikit-image.org/docs/stable/api/skimage.data.html",
            "original_size": [int(astro_arr.shape[1]), int(astro_arr.shape[0])],
            "original_mode": "RGB",
            "standardized_size": [512, 512, 3],
            "sha256_raw": sha256_file(astro_raw),
            "sha256_processed": sha256_file(astro_out),
            "description": "512x512 RGB NASA portrait (Eileen Collins) with skin tones, metallic shuttle details, and textile edges.",
        }
    )

    # 3. Multispectral Remote Sensing Cubes (.npz)
    for item in MULTISPECTRAL_SOURCES:
        name = str(item["name"])
        raw_path = RAW_DIR / str(item["raw_filename"])
        out_path = MS_DIR / f"{name}.npz"
        print(f"[Multispectral] {name}...")
        used_url = str(item["url"])
        if not raw_path.exists():
            try:
                used_url = download_with_fallback(str(item["url"]), str(item["fallback_url"]), raw_path)
            except Exception as exc:
                print(f"  [skip] Could not download {name}: {exc}")
                continue
        else:
            print(f"  [cached] {raw_path.relative_to(PROJECT_ROOT)}")

        mat_dict = sio.loadmat(raw_path)
        if str(item["mat_key"]) in mat_dict:
            cube_full = np.asarray(mat_dict[str(item["mat_key"])], dtype=np.float64)
        else:
            candidates = [
                v for k, v in mat_dict.items()
                if not k.startswith("__") and isinstance(v, np.ndarray) and v.ndim == 3
            ]
            if not candidates:
                raise KeyError(f"No 3D array in {raw_path}; keys={list(mat_dict.keys())}")
            cube_full = np.asarray(max(candidates, key=lambda x: x.size), dtype=np.float64)
        h_full, w_full, c_full = cube_full.shape

        crop_hw = item["crop_hw"]
        if crop_hw is not None:
            ch, cw = int(crop_hw[0]), int(crop_hw[1])
            r0 = max(0, (h_full - ch) // 2)
            c0 = max(0, (w_full - cw) // 2)
            cube_crop = cube_full[r0 : r0 + ch, c0 : c0 + cw, :]
        else:
            cube_crop = cube_full

        n_bands = int(item["n_bands"])
        # Uniformly sample n_bands across full spectral range (avoiding extreme edge water-absorption noisy bands)
        band_indices = np.round(np.linspace(4, c_full - 5, n_bands)).astype(np.int32)
        cube_ms = cube_crop[:, :, band_indices].astype(np.float32)

        # Robustly scale reflectance cube to [0, 255] float32 preserving inter-band energy ratios
        # (using 99.9th percentile global max so extreme sensor hot-pixels don't crush dynamic range)
        lo_val = float(np.percentile(cube_ms, 0.05))
        hi_val = float(np.percentile(cube_ms, 99.95))
        cube_scaled = np.clip((cube_ms - lo_val) / max(hi_val - lo_val, 1e-6) * 255.0, 0.0, 255.0).astype(np.float32)

        rgb_bands = np.asarray(item["rgb_bands"], dtype=np.int32)
        np.savez_compressed(
            out_path,
            cube=cube_scaled,
            band_indices=band_indices,
            rgb_bands=rgb_bands,
            source_shape=np.array([h_full, w_full, c_full], dtype=np.int32),
        )
        ms_manifest.append(
            {
                "name": name,
                "benchmark_path": str(out_path.relative_to(PROJECT_ROOT)),
                "raw_path": str(raw_path.relative_to(PROJECT_ROOT)),
                "source_label": item["source_label"],
                "download_url": used_url,
                "citation_url": item["citation_url"],
                "original_shape": [int(h_full), int(w_full), int(c_full)],
                "standardized_shape": [int(x) for x in cube_scaled.shape],
                "sampled_band_indices": [int(x) for x in band_indices],
                "rgb_proxy_bands": [int(x) for x in rgb_bands],
                "sha256_raw": sha256_file(raw_path),
                "sha256_processed": sha256_file(out_path),
                "description": item["description"],
            }
        )

    manifest = {
        "images": gray_manifest,
        "color_images": color_manifest,
        "multispectral_cubes": ms_manifest,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"\nSaved {len(gray_manifest)} grayscale, {len(color_manifest)} color RGB, "
        f"and {len(ms_manifest)} multispectral cubes.\nManifest: {MANIFEST_PATH.relative_to(PROJECT_ROOT)}"
    )


if __name__ == "__main__":
    main()
