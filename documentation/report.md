# Comprehensive Research Report: Spectrum-Agnostic JSCC with Unequal Error Protection (UEP)

**Author:** Harsh Kapoor ([harsh.kapoor@research.iiit.ac.in](mailto:harsh.kapoor@research.iiit.ac.in), Roll No. `2023112004`)  
**GitHub Repository:** [https://github.com/HARSH070105/Digital_Image_Processing](https://github.com/HARSH070105/Digital_Image_Processing)   
**Scope:** Grayscale ($C=1$), Color RGB ($C=3$), and Multispectral Remote Sensing ($C=8, 16$) Image Transmission over Heterogeneous OFDM Channels

---

## 1. Summary
This document consolidates the complete theoretical formulation, dataset inventory, algorithmic architecture, experimental results, ablations, and visual artifact analyses for the classical Joint Source-and-Channel Coding (JSCC) framework with Unequal Error Protection (UEP). The transceiver generalizes seamlessly across arbitrary spatial dimensions and spectral band counts ($C=1, 3, 8, 16$) by combining:
- **Spectral Decorrelation**: Karhunen-Loève Transform (KLT/PCA) or ITU-R BT.601 YCbCr (for $C=3$) or independent per-band coding.
- **Multi-level 2D-DWT**: `CDF 9/7` (`bior4.4`) and `LeGall 5/3` (`bior2.2`) with edge-padding for arbitrary dimensions.
- **Progressive Source Coding**: Exact Said & Pearlman (1996) SPIHT and Error-Contained Subband-Tiered Quadtree SPIHT with 16-bit CRC packet isolation.
- **Discrete Lagrangian R-D UEP Allocator**: Joint optimization of per-tier source bit budgets $\{R_{s,i}\}$, variable FEC rates $\{R_{c,i}\}$, and priority-sorted OFDM subcarrier bands ($p_1 \le \dots \le p_K$).
- **Variable-Rate FEC**: Hagenauer (1988) RCPC ($K_c=5, P=8$) with Soft-Decision Viterbi decoding and Short-Block Systematic LDPC ($N=240$, Normalized Min-Sum BP).

## 2. Real Benchmark Datasets & Provenance
All raw downloads are preserved in `data/raw/`, standardized cubes in `data/benchmarks/`, `data/color/`, and `data/multispectral/`, with SHA-256 verification in `data/dataset_manifest.json`.

### 2.1 Grayscale Benchmarks (`data/benchmarks/`, 512×512×1)
| Image | Shape | Source | Download / Citation Link |
| :--- | :---: | :--- | :--- |
| `lena` | `[512, 512, 1]` | Standard Test Images / CMU Lenna Archive | [link](https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images/lena_gray_512.tif) |
| `barbara` | `[512, 512, 1]` | Standard Test Images for Image Processing (barbara.bmp) | [link](https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images/barbara.bmp) |
| `peppers` | `[512, 512, 1]` | USC-SIPI Image Database (Vol. 3 Misc, 4.2.07) | [link](https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images/peppers_gray.tif) |
| `mandrill` | `[512, 512, 1]` | USC-SIPI Image Database (Vol. 3 Misc, 4.2.03) | [link](https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images/mandril_gray.tif) |
| `boat` | `[512, 512, 1]` | USC-SIPI Image Database (Vol. 3 Misc, boat.512) | [link](https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images/boat.png) |
| `house` | `[512, 512, 1]` | USC-SIPI Image Database (Vol. 3 Misc, 4.1.05) | [link](https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images/house.tif) |
| `cameraman` | `[512, 512, 1]` | MIT / scikit-image canonical data (skimage.data.camera) | [link](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.camera) |

### 2.2 Color RGB Benchmarks (`data/color/`, 512×512×3)
| Image | Shape | Source | Download / Citation Link |
| :--- | :---: | :--- | :--- |
| `lena_color` | `[512, 512, 3]` | Standard Test Images / CMU Lenna Color (512x512 RGB) | [link](https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images/lena_color_512.tif) |
| `peppers_color` | `[512, 512, 3]` | USC-SIPI Image Database (Vol. 3 Misc, 4.2.07 RGB) | [link](https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images/peppers_color.tif) |
| `mandrill_color` | `[512, 512, 3]` | USC-SIPI Image Database (Vol. 3 Misc, 4.2.03 RGB) | [link](https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images/mandril_color.tif) |
| `astronaut_color` | `[512, 512, 3]` | NASA / scikit-image canonical RGB data (skimage.data.astronaut) | [link](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut) |

### 2.3 Multispectral Remote Sensing Benchmarks (`data/multispectral/`, C=8 & C=16)
| Dataset Cube | Original Cube | Standardized Shape | Source | Download / Citation Link |
| :--- | :---: | :---: | :--- | :--- |
| `indian_pines_8band` | `[145, 145, 200]` | `[145, 145, 8]` | AVIRIS Indian Pines (UPV/EHU Hyperspectral Benchmark via RPNet Mirror) | [link](https://raw.githubusercontent.com/YonghaoXu/RPNet/master/dataset/Indian_pines_corrected.mat) |
| `indian_pines_16band` | `[145, 145, 200]` | `[145, 145, 16]` | AVIRIS Indian Pines 16-Band (UPV/EHU Hyperspectral Benchmark via RPNet Mirror) | [link](https://raw.githubusercontent.com/YonghaoXu/RPNet/master/dataset/Indian_pines_corrected.mat) |
| `pavia_urban_8band` | `[610, 340, 103]` | `[256, 256, 8]` | ROSIS Pavia University (UPV/EHU Urban Multispectral Benchmark via HuggingFace HSI_Datasets) | [link](https://huggingface.co/datasets/Tanishq165/HSI_Datasets/resolve/main/Pavia%20University/PaviaU_data.mat) |
| `salinas_8band` | `[204, 512, 217]` | `[204, 217, 8]` | AVIRIS Salinas Valley (UPV/EHU Agricultural Multispectral Benchmark via HuggingFace HSI_Datasets) | [link](https://huggingface.co/datasets/Tanishq165/HSI_Datasets/resolve/main/Salinas/salinas_data.mat) |

## 3. Why Unprotected Raw JPEG Collapses to Gray (and Header-Safe vs. Raw Scan Analysis)
A key empirical observation in Baseline 2 (**Unprotected JPEG**) is that raw uncoded JPEG transmission frequently renders as a solid mid-gray image (`PSNR ≈ 13.78 dB` average, `14.50 dB` on Lena) even at moderate-to-high average SNR (`6–12 dB`). This behavior is **physically authentic and intentional**:
1. **Header Sensitivity**: The first ~400–600 bytes of a JPEG file carry critical structural markers (`SOI 0xFFD8`, `DQT`, `DHT` Huffman tables, `SOF0`, `SOS`). Under cyclic OFDM subcarrier mapping (`k = bit_idx mod 64`), even at 8–12 dB average SNR, deep multipath notches (Case A) or edge path-loss subcarriers (Case B) inject bit errors into those header bytes, causing `libjpeg` to fail parsing (`OSError`) and fall back to mid-gray (`128.0`).
2. **Header-Safe Scan-Uncoded Comparison (`unprotected_jpeg_scan`)**: To separate header collapse from entropy-scan vulnerability, we also evaluated JPEG when headers are intact and only the DCT scan payload faces uncoded OFDM noise (`results/metrics/jpeg_header_vs_scan.csv`, `results/figures/fig9_jpeg_header_vs_scan.png`).

| Channel Case | Avg SNR | Raw JPEG PSNR (Crash %) | Header-Safe Scan-Uncoded JPEG PSNR |
| :--- | :---: | :---: | :---: |
| `case_a_multipath` | 0 dB | 13.21 dB (100%) | 12.38 dB |
| `case_a_multipath` | 2 dB | 13.21 dB (100%) | 12.28 dB |
| `case_a_multipath` | 4 dB | 13.21 dB (100%) | 11.99 dB |
| `case_a_multipath` | 6 dB | 13.21 dB (100%) | 11.65 dB |
| `case_a_multipath` | 8 dB | 11.35 dB (75%) | 11.22 dB |
| `case_a_multipath` | 10 dB | 13.21 dB (100%) | 10.26 dB |
| `case_a_multipath` | 12 dB | 11.35 dB (75%) | 11.91 dB |
| `case_b_attenuation` | 0 dB | 13.21 dB (100%) | 12.04 dB |
| `case_b_attenuation` | 2 dB | 13.21 dB (100%) | 11.85 dB |
| `case_b_attenuation` | 4 dB | 13.21 dB (100%) | 12.03 dB |
| `case_b_attenuation` | 6 dB | 13.21 dB (100%) | 12.07 dB |
| `case_b_attenuation` | 8 dB | 11.35 dB (75%) | 11.98 dB |
| `case_b_attenuation` | 10 dB | 10.70 dB (67%) | 10.14 dB |
| `case_b_attenuation` | 12 dB | 9.96 dB (33%) | 8.23 dB |

## 4. Grayscale Benchmark Results (7 Images × 5 Monte Carlo Trials, 0.50 bpp)
### 4.1 Case A: Urban Multipath Fading
| Method | SNR 0 dB | SNR 2 dB | SNR 4 dB | SNR 8 dB | Fail Rate @ 2 dB |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Proposed JSCC-UEP (RCPC) | 24.79 dB (0.634) | 25.13 dB (0.653) | 26.61 dB (0.727) | 30.26 dB (0.825) | 0.0% |
| Proposed JSCC-UEP (LDPC) | 20.63 dB (0.495) | 22.46 dB (0.547) | 23.43 dB (0.587) | 27.29 dB (0.731) | 0.0% |
| Ablation: Variable FEC Only | 16.18 dB (0.407) | 23.38 dB (0.643) | 27.00 dB (0.728) | 29.66 dB (0.805) | 0.0% |
| Ablation: Subcarrier Map Only | 10.76 dB (0.197) | 16.96 dB (0.383) | 21.47 dB (0.523) | 26.75 dB (0.713) | 22.9% |
| EEP Tiered SPIHT (Rc=1/2) | 6.54 dB (0.066) | 10.94 dB (0.240) | 20.09 dB (0.555) | 29.00 dB (0.791) | 77.1% |
| Baseline: Water-filling + SPIHT | 23.04 dB (0.514) | 28.15 dB (0.715) | 30.44 dB (0.795) | 31.03 dB (0.818) | 0.0% |
| Baseline: EEP SPIHT (Rc=1/2) | 8.75 dB (0.081) | 15.40 dB (0.285) | 25.46 dB (0.608) | 31.03 dB (0.818) | 48.6% |
| Baseline: Unprotected JPEG | 13.78 dB (0.424) | 13.78 dB (0.424) | 13.78 dB (0.424) | 12.42 dB (0.346) | 85.7% |

### 4.2 Case B: Distance-based Attenuation
| Method | SNR 0 dB | SNR 2 dB | SNR 4 dB | SNR 8 dB | Fail Rate @ 2 dB |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Proposed JSCC-UEP (RCPC) | 24.85 dB (0.633) | 24.37 dB (0.620) | 26.67 dB (0.734) | 31.05 dB (0.851) | 0.0% |
| Proposed JSCC-UEP (LDPC) | 21.49 dB (0.515) | 22.35 dB (0.537) | 22.70 dB (0.564) | 29.89 dB (0.827) | 0.0% |
| Ablation: Variable FEC Only | 17.02 dB (0.463) | 24.40 dB (0.679) | 28.01 dB (0.754) | 30.00 dB (0.818) | 0.0% |
| Ablation: Subcarrier Map Only | 9.69 dB (0.160) | 19.35 dB (0.464) | 21.84 dB (0.544) | 29.78 dB (0.815) | 2.9% |
| EEP Tiered SPIHT (Rc=1/2) | 6.32 dB (0.048) | 9.14 dB (0.191) | 22.61 dB (0.648) | 29.60 dB (0.801) | 100.0% |
| Baseline: Water-filling + SPIHT | 21.85 dB (0.489) | 25.59 dB (0.602) | 28.43 dB (0.746) | 31.03 dB (0.818) | 0.0% |
| Baseline: EEP SPIHT (Rc=1/2) | 8.54 dB (0.072) | 17.59 dB (0.312) | 28.77 dB (0.745) | 31.03 dB (0.818) | 14.3% |
| Baseline: Unprotected JPEG | 13.78 dB (0.424) | 13.78 dB (0.424) | 13.78 dB (0.424) | 13.78 dB (0.424) | 85.7% |

## 5. Arbitrary-Spectrum Generalization: Color RGB (C=3) & Multispectral (C=8, 16)
By applying Karhunen-Loève Transform (KLT) spectral decorrelation prior to 2D-DWT + Tiered Quadtree SPIHT, the Lagrangian optimizer ranks **all $M = 6C$ spectral-spatial tiers** by MSE sensitivity $\Delta D_i$ and protects high-eigenvalue coarse modes (`PC1-LL`, `PC2-LL`) with strong FEC on top subcarriers while gracefully attenuating minor spectral details.

### 5.1 Multispectral Remote Sensing Summary (`indian_pines_8band`, `indian_pines_16band`, `pavia_urban_8band`, `salinas_8band`, 0.50 bpp/band)
| Channel Case | SNR | Configuration | Cube PSNR | Mean Band SSIM | SAM (°, ↓) | ERGAS (↓) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `case_a_multipath` | 0 dB | Proposed JSCC-UEP (KLT + RCPC) | **31.17 dB** | 0.8621 | 5.46° | 16.18 |
| `case_a_multipath` | 0 dB | JSCC-UEP (Indep. Bands + RCPC) | **28.84 dB** | 0.7140 | 6.13° | 38.33 |
| `case_a_multipath` | 0 dB | Water-filling + SPIHT (KLT) | **28.12 dB** | 0.7736 | 8.01° | 21.23 |
| `case_a_multipath` | 0 dB | EEP SPIHT (Indep. Bands) | **14.86 dB** | 0.3098 | 33.31° | 100.49 |
| `case_a_multipath` | 0 dB | Unprotected Per-Band JPEG (Raw) | **9.29 dB** | 0.2719 | 31.14° | 1812.98 |
| `case_a_multipath` | 0 dB | Unprotected Per-Band JPEG (Scan) | **8.47 dB** | 0.2344 | 33.31° | 1504.86 |
| `case_a_multipath` | 2 dB | Proposed JSCC-UEP (KLT + RCPC) | **32.41 dB** | 0.8825 | 4.82° | 14.25 |
| `case_a_multipath` | 2 dB | JSCC-UEP (Indep. Bands + RCPC) | **29.69 dB** | 0.7507 | 5.83° | 33.90 |
| `case_a_multipath` | 2 dB | Water-filling + SPIHT (KLT) | **28.00 dB** | 0.7602 | 8.26° | 21.79 |
| `case_a_multipath` | 2 dB | EEP SPIHT (Indep. Bands) | **20.05 dB** | 0.4770 | 22.56° | 63.65 |
| `case_a_multipath` | 2 dB | Unprotected Per-Band JPEG (Raw) | **9.29 dB** | 0.2719 | 31.14° | 1812.98 |
| `case_a_multipath` | 2 dB | Unprotected Per-Band JPEG (Scan) | **8.26 dB** | 0.2250 | 34.83° | 1687.56 |
| `case_a_multipath` | 4 dB | Proposed JSCC-UEP (KLT + RCPC) | **32.38 dB** | 0.8896 | 4.75° | 14.91 |
| `case_a_multipath` | 4 dB | Water-filling + SPIHT (KLT) | **30.54 dB** | 0.8385 | 5.37° | 16.16 |
| `case_a_multipath` | 4 dB | JSCC-UEP (Indep. Bands + RCPC) | **29.76 dB** | 0.7507 | 5.74° | 37.10 |
| `case_a_multipath` | 4 dB | EEP SPIHT (Indep. Bands) | **24.43 dB** | 0.6387 | 13.96° | 35.17 |
| `case_a_multipath` | 4 dB | Unprotected Per-Band JPEG (Raw) | **9.29 dB** | 0.2719 | 31.14° | 1812.98 |
| `case_a_multipath` | 4 dB | Unprotected Per-Band JPEG (Scan) | **8.42 dB** | 0.2363 | 35.45° | 1609.08 |
| `case_a_multipath` | 8 dB | Proposed JSCC-UEP (KLT + RCPC) | **36.33 dB** | 0.9362 | 3.29° | 10.14 |
| `case_a_multipath` | 8 dB | JSCC-UEP (Indep. Bands + RCPC) | **33.19 dB** | 0.8599 | 4.22° | 26.09 |
| `case_a_multipath` | 8 dB | EEP SPIHT (Indep. Bands) | **30.54 dB** | 0.8385 | 5.37° | 16.16 |
| `case_a_multipath` | 8 dB | Water-filling + SPIHT (KLT) | **30.54 dB** | 0.8385 | 5.37° | 16.16 |
| `case_a_multipath` | 8 dB | Unprotected Per-Band JPEG (Raw) | **9.17 dB** | 0.2560 | 34.85° | 1808.20 |
| `case_a_multipath` | 8 dB | Unprotected Per-Band JPEG (Scan) | **8.37 dB** | 0.2281 | 36.08° | 1144.55 |
| `case_b_attenuation` | 0 dB | Proposed JSCC-UEP (KLT + RCPC) | **30.50 dB** | 0.8501 | 5.76° | 16.94 |
| `case_b_attenuation` | 0 dB | JSCC-UEP (Indep. Bands + RCPC) | **28.09 dB** | 0.6859 | 6.59° | 40.54 |
| `case_b_attenuation` | 0 dB | Water-filling + SPIHT (KLT) | **27.08 dB** | 0.7590 | 9.99° | 27.41 |
| `case_b_attenuation` | 0 dB | EEP SPIHT (Indep. Bands) | **13.86 dB** | 0.2686 | 36.17° | 105.81 |
| `case_b_attenuation` | 0 dB | Unprotected Per-Band JPEG (Raw) | **9.29 dB** | 0.2719 | 31.14° | 1812.98 |
| `case_b_attenuation` | 0 dB | Unprotected Per-Band JPEG (Scan) | **8.06 dB** | 0.2320 | 33.83° | 1842.27 |
| `case_b_attenuation` | 2 dB | Proposed JSCC-UEP (KLT + RCPC) | **32.35 dB** | 0.8879 | 4.83° | 14.49 |
| `case_b_attenuation` | 2 dB | JSCC-UEP (Indep. Bands + RCPC) | **29.44 dB** | 0.7436 | 5.85° | 36.48 |
| `case_b_attenuation` | 2 dB | Water-filling + SPIHT (KLT) | **28.72 dB** | 0.7968 | 7.39° | 19.81 |
| `case_b_attenuation` | 2 dB | EEP SPIHT (Indep. Bands) | **22.21 dB** | 0.6165 | 15.54° | 43.38 |
| `case_b_attenuation` | 2 dB | Unprotected Per-Band JPEG (Raw) | **9.29 dB** | 0.2719 | 31.14° | 1812.98 |
| `case_b_attenuation` | 2 dB | Unprotected Per-Band JPEG (Scan) | **7.97 dB** | 0.2082 | 36.23° | 1881.62 |
| `case_b_attenuation` | 4 dB | Proposed JSCC-UEP (KLT + RCPC) | **33.87 dB** | 0.8994 | 4.19° | 13.01 |
| `case_b_attenuation` | 4 dB | JSCC-UEP (Indep. Bands + RCPC) | **31.41 dB** | 0.8179 | 4.96° | 27.92 |
| `case_b_attenuation` | 4 dB | Water-filling + SPIHT (KLT) | **30.44 dB** | 0.8365 | 5.43° | 16.23 |
| `case_b_attenuation` | 4 dB | EEP SPIHT (Indep. Bands) | **29.94 dB** | 0.8199 | 6.14° | 17.76 |
| `case_b_attenuation` | 4 dB | Unprotected Per-Band JPEG (Raw) | **9.29 dB** | 0.2719 | 31.14° | 1812.98 |
| `case_b_attenuation` | 4 dB | Unprotected Per-Band JPEG (Scan) | **8.22 dB** | 0.2044 | 35.53° | 1432.32 |
| `case_b_attenuation` | 8 dB | Proposed JSCC-UEP (KLT + RCPC) | **36.59 dB** | 0.9375 | 3.24° | 9.72 |
| `case_b_attenuation` | 8 dB | JSCC-UEP (Indep. Bands + RCPC) | **33.48 dB** | 0.8794 | 4.25° | 18.36 |
| `case_b_attenuation` | 8 dB | EEP SPIHT (Indep. Bands) | **30.54 dB** | 0.8385 | 5.37° | 16.16 |
| `case_b_attenuation` | 8 dB | Water-filling + SPIHT (KLT) | **30.54 dB** | 0.8385 | 5.37° | 16.16 |
| `case_b_attenuation` | 8 dB | Unprotected Per-Band JPEG (Raw) | **9.69 dB** | 0.2565 | 38.24° | 1471.04 |
| `case_b_attenuation` | 8 dB | Unprotected Per-Band JPEG (Scan) | **9.17 dB** | 0.2442 | 30.81° | 672.55 |

### 5.2 Color RGB Summary (`lena_color`, `peppers_color`, `mandrill_color`, `astronaut_color`, Case A, 0.50 bpp/band)
| Avg SNR | Configuration | RGB PSNR | Mean SSIM | SAM (°, ↓) |
| :---: | :--- | :---: | :---: | :---: |
| 0 dB | JSCC-UEP (KLT + RCPC) | **24.24 dB** | 0.6533 | 3.64° |
| 0 dB | JSCC-UEP (YCbCr + RCPC) | **24.24 dB** | 0.6510 | 3.88° |
| 0 dB | JSCC-UEP (Indep. RGB + RCPC) | **22.34 dB** | 0.5615 | 4.90° |
| 0 dB | Water-filling + SPIHT (KLT) | **15.61 dB** | 0.2874 | 14.46° |
| 0 dB | Unprotected JPEG (Raw) | **11.60 dB** | 0.3076 | 11.75° |
| 0 dB | Unprotected JPEG (Scan) | **11.46 dB** | 0.3010 | 12.05° |
| 0 dB | EEP SPIHT (Indep. RGB) | **8.55 dB** | 0.0784 | 34.57° |
| 2 dB | JSCC-UEP (KLT + RCPC) | **23.80 dB** | 0.6437 | 3.78° |
| 2 dB | JSCC-UEP (YCbCr + RCPC) | **23.49 dB** | 0.6525 | 3.73° |
| 2 dB | JSCC-UEP (Indep. RGB + RCPC) | **21.67 dB** | 0.5410 | 4.78° |
| 2 dB | Water-filling + SPIHT (KLT) | **18.83 dB** | 0.4195 | 12.91° |
| 2 dB | Unprotected JPEG (Raw) | **11.60 dB** | 0.3076 | 11.75° |
| 2 dB | Unprotected JPEG (Scan) | **11.53 dB** | 0.3037 | 11.86° |
| 2 dB | EEP SPIHT (Indep. RGB) | **10.20 dB** | 0.1236 | 27.99° |
| 4 dB | JSCC-UEP (YCbCr + RCPC) | **25.11 dB** | 0.7193 | 3.67° |
| 4 dB | JSCC-UEP (KLT + RCPC) | **25.07 dB** | 0.7102 | 3.98° |
| 4 dB | JSCC-UEP (Indep. RGB + RCPC) | **23.75 dB** | 0.6335 | 3.37° |
| 4 dB | EEP SPIHT (Indep. RGB) | **23.71 dB** | 0.6407 | 5.65° |
| 4 dB | Water-filling + SPIHT (KLT) | **21.04 dB** | 0.5525 | 8.32° |
| 4 dB | Unprotected JPEG (Raw) | **11.60 dB** | 0.3076 | 11.75° |
| 4 dB | Unprotected JPEG (Scan) | **11.45 dB** | 0.3016 | 12.08° |
| 8 dB | Water-filling + SPIHT (KLT) | **27.02 dB** | 0.7292 | 2.84° |
| 8 dB | JSCC-UEP (YCbCr + RCPC) | **26.75 dB** | 0.7663 | 3.44° |
| 8 dB | JSCC-UEP (KLT + RCPC) | **26.64 dB** | 0.7534 | 3.74° |
| 8 dB | JSCC-UEP (Indep. RGB + RCPC) | **24.78 dB** | 0.6735 | 3.39° |
| 8 dB | EEP SPIHT (Indep. RGB) | **22.90 dB** | 0.6053 | 6.92° |
| 8 dB | Unprotected JPEG (Raw) | **11.60 dB** | 0.3076 | 11.75° |
| 8 dB | Unprotected JPEG (Scan) | **10.90 dB** | 0.2835 | 13.73° |

## 6. Discrete Lagrangian UEP Allocation Snapshots
### 6.1 Grayscale `lena` (Case A, SNR = 4.0 dB, $\lambda^* = 0.000038$, PSNR = 28.14 dB)
| Priority Tier | Source Bits $R_{s,i}$ | RCPC Rate $R_{c,i}$ | Channel Bits | Subcarriers | Eff. SNR | $\Delta D_i$ |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: |
| `T1_LL_Coarse` | 2,599 | `4/7` | 4,928 | 3 | 8.02 dB | 14746.85 |
| `T2_LH_HL_Coarse` | 12,634 | `4/7` | 22,848 | 13 | 6.90 dB | 517.41 |
| `T3_Mid_Edges_Coarse_Diag` | 28,837 | `1/3` | 88,320 | 48 | 2.11 dB | 176.69 |
| `T4_Fine_Edges_Mid_Diag` | 0 | `1/3` | 0 | 1 | -4.28 dB | 0.00 |
| `T5_Finest_Edges_Fine_Diag` | 0 | `1/3` | 0 | 1 | -4.28 dB | 0.00 |
| `T6_HH1_Finest_Detail` | 0 | `1/3` | 0 | 1 | -4.28 dB | 0.00 |

### 6.2 Multispectral `pavia_urban_8band` (KLT Top 10 Ranked Tiers, Case A, SNR = 4.0 dB, PSNR = 25.91 dB, SAM = 7.73°)
| Spectral-Spatial Tier | Source Bits | RCPC Rate | Eff. SNR | $\Delta D_i$ |
| :--- | ---: | :---: | ---: | ---: |
| `B0_T2_LH_HL_Coarse` | 4,653 | `8/9` | 9.18 dB | 178.46 |
| `B0_T3_Mid_Edges_Coarse_Diag` | 15,278 | `8/9` | 8.97 dB | 149.03 |
| `B0_T1_LL_Coarse` | 698 | `8/9` | 8.43 dB | 126.24 |
| `B1_T2_LH_HL_Coarse` | 4,427 | `4/5` | 8.16 dB | 77.18 |
| `B0_T4_Fine_Edges_Mid_Diag` | 36,227 | `2/3` | 6.63 dB | 75.68 |
| `B1_T3_Mid_Edges_Coarse_Diag` | 14,630 | `4/7` | 4.16 dB | 68.68 |
| `B1_T1_LL_Coarse` | 477 | `4/7` | 2.98 dB | 44.54 |
| `B1_T4_Fine_Edges_Mid_Diag` | 34,818 | `1/2` | 0.31 dB | 38.93 |
| `B0_T5_Finest_Edges_Fine_Diag` | 0 | `1/3` | -12.67 dB | 0.00 |
| `B1_T5_Finest_Edges_Fine_Diag` | 0 | `1/3` | -12.67 dB | 0.00 |

## 7. Generated Figures & Visual Catalog
### Analytical Plots (`results/figures/`)
- [fig10_rate_vs_error_across_noise.png](../results/figures/fig10_rate_vs_error_across_noise.png)
- [fig11_fec_selection_and_why.png](../results/figures/fig11_fec_selection_and_why.png)
- [fig12_compression_post_fec_benefit.png](../results/figures/fig12_compression_post_fec_benefit.png)
- [fig13_multispectral_rate_vs_noise.png](../results/figures/fig13_multispectral_rate_vs_noise.png)
- [fig1_channel_profiles_and_uep_mapping.png](../results/figures/fig1_channel_profiles_and_uep_mapping.png)
- [fig2_sensitivity_and_spiht_desync.png](../results/figures/fig2_sensitivity_and_spiht_desync.png)
- [fig3_fec_waterfall_curves.png](../results/figures/fig3_fec_waterfall_curves.png)
- [fig4_snr_sweep_case_a_b.png](../results/figures/fig4_snr_sweep_case_a_b.png)
- [fig5_ablation_and_failure_rate.png](../results/figures/fig5_ablation_and_failure_rate.png)
- [fig6_rd_and_wavelets.png](../results/figures/fig6_rd_and_wavelets.png)
- [fig7_per_image_breakdown.png](../results/figures/fig7_per_image_breakdown.png)
- [fig8_multispectral_and_rgb.png](../results/figures/fig8_multispectral_and_rgb.png)
- [fig9_jpeg_header_vs_scan.png](../results/figures/fig9_jpeg_header_vs_scan.png)

### Visual Reconstruction Grids (`results/visuals/`)
- [compare_barbara_case_a_snr4.png](../results/visuals/compare_barbara_case_a_snr4.png)
- [compare_boat_case_a_snr4.png](../results/visuals/compare_boat_case_a_snr4.png)
- [compare_cameraman_case_a_snr4.png](../results/visuals/compare_cameraman_case_a_snr4.png)
- [compare_cameraman_case_b_snr4.png](../results/visuals/compare_cameraman_case_b_snr4.png)
- [compare_compression_post_fec_lena_snr4.png](../results/visuals/compare_compression_post_fec_lena_snr4.png)
- [compare_house_case_a_snr4.png](../results/visuals/compare_house_case_a_snr4.png)
- [compare_jpeg_modes_lena_case_a_snr6.png](../results/visuals/compare_jpeg_modes_lena_case_a_snr6.png)
- [compare_lena_case_a_snr2.png](../results/visuals/compare_lena_case_a_snr2.png)
- [compare_lena_case_a_snr4.png](../results/visuals/compare_lena_case_a_snr4.png)
- [compare_lena_case_b_snr4.png](../results/visuals/compare_lena_case_b_snr4.png)
- [compare_mandrill_case_a_snr4.png](../results/visuals/compare_mandrill_case_a_snr4.png)
- [compare_ms_indian_pines_16band_case_a_snr4.png](../results/visuals/compare_ms_indian_pines_16band_case_a_snr4.png)
- [compare_ms_indian_pines_8band_case_a_snr4.png](../results/visuals/compare_ms_indian_pines_8band_case_a_snr4.png)
- [compare_ms_pavia_urban_8band_case_a_snr4.png](../results/visuals/compare_ms_pavia_urban_8band_case_a_snr4.png)
- [compare_ms_salinas_8band_case_a_snr4.png](../results/visuals/compare_ms_salinas_8band_case_a_snr4.png)
- [compare_peppers_case_a_snr4.png](../results/visuals/compare_peppers_case_a_snr4.png)
- [compare_rgb_astronaut_color_case_a_snr4.png](../results/visuals/compare_rgb_astronaut_color_case_a_snr4.png)
- [compare_rgb_lena_color_case_a_snr4.png](../results/visuals/compare_rgb_lena_color_case_a_snr4.png)
- [compare_rgb_peppers_color_case_a_snr4.png](../results/visuals/compare_rgb_peppers_color_case_a_snr4.png)

