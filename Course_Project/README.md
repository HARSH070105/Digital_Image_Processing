# Analyzing JSCC: Joint Source-and-Channel Coding Techniques for Unequal Channel Error Probabilities

**Author:** Harsh Kapoor (`harsh.kapoor@research.iiit.ac.in`, Roll No. `2023112004`)  

A research-grade, **spectrum-agnostic** simulation and evaluation framework implementing **classical Joint Source-and-Channel Coding (JSCC) with Unequal Error Protection (UEP)** over heterogeneous multicarrier OFDM channels. Works uniformly across **Grayscale ($C=1$)**, **Color RGB ($C=3$)**, and **Multispectral Remote Sensing ($C=8, 16, \dots$)** imagery of arbitrary spatial dimensions without deep learning overhead.

---

## Repository Structure

All datasets and experimental outputs are cleanly separated:

```text
Course_Project/
├── documentation/                          # All reports, LaTeX source & component diagrams
│   ├── diagrams/                           # Standalone component visuals (KLT & DWT tiers)
│   ├── Final_Report_2023112004_DIP_JSSC.tex # IEEE single-column LaTeX monograph
│   ├── Final_Report_2023112004_DIP_JSSC.pdf # Compiled IEEE single-column PDF report
│   └── report.md                           # Concise Markdown technical summary
├── data/                                   # All real datasets & user custom images
│   ├── raw/                                # Original downloaded files (.tif, .bmp, .png, .mat)
│   ├── benchmarks/                         # 7 standardized 512x512 Grayscale benchmarks
│   ├── color/                              # 4 standardized 512x512 Color RGB benchmarks
│   ├── multispectral/                      # 4 real AVIRIS / ROSIS 8-band & 16-band cubes (.npz)
│   ├── custom/                             # Drop any Grayscale, RGB, or Multispectral file here
│   └── dataset_manifest.json               # Full provenance, download URLs, shapes & SHA-256 hashes
├── results/                                # Quantitative outputs, plots & reconstruction grids
│   ├── metrics/                            # CSV & JSON tables + unified_rates_errors_agg.csv
│   ├── figures/                            # 13 publication-quality analytical plots (fig1 .. fig13)
│   ├── visuals/                            # Side-by-side visual comparison grids (Gray, RGB, MS)
│   └── custom/                             # Outputs from scripts/evaluate_custom.py
├── web/                                    # Interactive web dashboard & live image tester
│   ├── server.py                           # ThreadingHTTPServer API & simulator backend (port 8765)
│   └── static/                             # HTML/CSS/JS frontend (Major Results + Live Image Tester)
├── src/jscc/                               # Modular Python package
│   ├── spectral.py                         # Spectral decorrelation (KLT/PCA, YCbCr, Independent)
│   ├── wavelets.py                         # Arbitrary-shape 2D-DWT (CDF 9/7, LeGall 5/3) & ΔMSE sensitivity
│   ├── spiht.py                            # Exact SPIHT (1996) & Spectral-Spatial Quadtree Tier SPIHT
│   ├── fec.py                              # Variable-rate RCPC (Kc=5, P=8) + Soft Viterbi & LDPC (N=240)
│   ├── channel.py                          # Heterogeneous OFDM (Case A Multipath, Case B Attenuation) + Water-filling
│   ├── rd_optimizer.py                     # Discrete Lagrangian R-D UEP Allocator (Eq. 3-5)
│   ├── baselines.py                        # EEP (Rc=1/2), Coded JPEG, Raw PCM, Raw & Header-Safe JPEG, Water-filling
│   ├── metrics.py                          # PSNR, mean SSIM, SAM (degrees), ERGAS, Failure Rate
│   ├── pipeline.py                         # Unified spectrum-agnostic transceiver
│   └── io_utils.py                         # Cube loader (.png/.jpg/.tif/.npy/.npz/.mat) & bit-packing
├── scripts/
│   ├── download_data.py                    # Downloads all Grayscale, RGB & Multispectral datasets
│   ├── run_experiments.py                  # Full Grayscale SNR sweep, sensitivity, R-D & ablations
│   ├── run_spectral_experiments.py         # Color RGB, Multispectral & JPEG Header-vs-Scan suite
│   ├── run_rate_noise_study.py             # 2D Rate x Noise, FEC selection & post-FEC compression study
│   ├── generate_unified_summary_table.py   # Consolidated BW/RGB/MS table across channels, rates & SNRs
│   ├── generate_report.py                  # Builds all 13 figures & summary report.md
│   └── evaluate_custom.py                  # Easy CLI to test any custom image or multispectral cube
├── tests/
│   ├── test_jscc.py                        # Unit & end-to-end tests across C=1, C=3, and C=8
│   └── test_web.py                         # Web dashboard & live API evaluation tests
└── documentation/2023112004_DIP_proposal_JSSC.pdf
```

---

## Real Benchmark Datasets & Data Links

All source datasets are logged with exact download URLs and SHA-256 checksums in [data/dataset_manifest.json](data/dataset_manifest.json):

### 1. Grayscale Benchmarks (`data/benchmarks/`, 512×512×1)
| Image | Source | Direct Reference / Download Link |
| :--- | :--- | :--- |
| `lena` | Standard Test Images / CMU Lenna Archive | [lena_gray_512.tif](https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images/lena_gray_512.tif) ([Archive](http://www.cs.cmu.edu/~chuck/lennapg/)) |
| `barbara` | Standard Test Images for Image Processing | [barbara.bmp](https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images/barbara.bmp) |
| `peppers` | USC-SIPI Image Database (Vol. 3 Misc, `4.2.07`) | [peppers_gray.tif](https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images/peppers_gray.tif) ([USC-SIPI](https://sipi.usc.edu/database/database.php?volume=misc)) |
| `mandrill` | USC-SIPI Image Database (Vol. 3 Misc, `4.2.03`) | [mandril_gray.tif](https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images/mandril_gray.tif) ([USC-SIPI](https://sipi.usc.edu/database/database.php?volume=misc)) |
| `boat` | USC-SIPI Image Database (Vol. 3 Misc, `boat.512`) | [boat.png](https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images/boat.png) ([USC-SIPI](https://sipi.usc.edu/database/database.php?volume=misc)) |
| `house` | USC-SIPI Image Database (Vol. 3 Misc, `4.1.05`) | [house.tif](https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images/house.tif) ([USC-SIPI](https://sipi.usc.edu/database/database.php?volume=misc)) |
| `cameraman` | MIT / `scikit-image` canonical benchmark | [`skimage.data.camera()`](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.camera) |

### 2. Color RGB Benchmarks (`data/color/`, 512×512×3)
| Image | Source | Direct Reference / Download Link |
| :--- | :--- | :--- |
| `lena_color` | CMU Lenna Color / Standard Test Images | [lena_color_512.tif](https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images/lena_color_512.tif) |
| `peppers_color` | USC-SIPI Vol. 3 Misc (`4.2.07` RGB) | [peppers_color.tif](https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images/peppers_color.tif) |
| `mandrill_color` | USC-SIPI Vol. 3 Misc (`4.2.03` RGB) | [mandril_color.tif](https://raw.githubusercontent.com/mohammadimtiazz/standard-test-images-for-Image-Processing/master/standard_test_images/mandril_color.tif) |
| `astronaut_color` | NASA / `scikit-image` RGB benchmark | [`skimage.data.astronaut()`](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.astronaut) |

### 3. Multispectral Remote Sensing Benchmarks (`data/multispectral/`, C=8 & C=16)
| Cube | Shape | Sensor / Original Source | Direct Download Link |
| :--- | :---: | :--- | :--- |
| `indian_pines_8band` | `145×145×8` | AVIRIS Indian Pines (400–2500 nm, UPV/EHU) | [Indian_pines_corrected.mat](https://raw.githubusercontent.com/YonghaoXu/RPNet/master/dataset/Indian_pines_corrected.mat) ([UPV/EHU](https://www.ehu.eus/ccwintco/index.php/Hyperspectral_Remote_Sensing_Scenes)) |
| `indian_pines_16band` | `145×145×16` | AVIRIS Indian Pines 16-band subset | [Indian_pines_corrected.mat](https://raw.githubusercontent.com/YonghaoXu/RPNet/master/dataset/Indian_pines_corrected.mat) |
| `pavia_urban_8band` | `256×256×8` | ROSIS Pavia University (430–860 nm, UPV/EHU) | [PaviaU_data.mat](https://huggingface.co/datasets/Tanishq165/HSI_Datasets/resolve/main/Pavia%20University/PaviaU_data.mat) ([HuggingFace Mirror](https://huggingface.co/datasets/Tanishq165/HSI_Datasets)) |
| `salinas_8band` | `204×217×8` | AVIRIS Salinas Valley (400–2500 nm, UPV/EHU) | [salinas_data.mat](https://huggingface.co/datasets/Tanishq165/HSI_Datasets/resolve/main/Salinas/salinas_data.mat) ([HuggingFace Mirror](https://huggingface.co/datasets/Tanishq165/HSI_Datasets)) |

---

## Key Research Highlights

- **Spectrum-Agnostic KLT + UEP Gains on Multispectral Imagery**: Across all 4 real AVIRIS/ROSIS multispectral cubes under Case A multipath fading (`0.50 bpp/band`), **Proposed JSCC-UEP (`KLT + RCPC`)** achieves **31.17 dB / 5.46° SAM** at `0 dB` and **32.38 dB / 4.75° SAM** at `4 dB`, outperforming independent-band UEP by **+2.3–2.7 dB**, Water-filling + SPIHT by **+1.8–4.4 dB**, and EEP SPIHT by **+8.0–16.3 dB**.
- **Zero Catastrophic Failures on Grayscale & RGB**: Under severe Case A fading (`0–2 dB`), JSCC-UEP (`RCPC`) maintains **0.0% catastrophic failure rate** (`PSNR < 15 dB`), achieving **24.79–25.13 dB** on Grayscale (vs. **8.75–15.40 dB** for EEP SPIHT) and **24.24–23.80 dB** on Color RGB (vs. **8.55–10.20 dB** for EEP SPIHT).
- **Why Unprotected Raw JPEG Turns Gray**: Uncoded bit errors in the initial ~500-byte JPEG header markers (`SOI`, `DQT`, `DHT`, `SOF0`, `SOS`) break file parsing (`100%` crash rate at `0–6 dB` Case A), triggering a mid-gray fallback (`13.78 dB`). Even when headers are artificially protected (`unprotected_jpeg_scan`), uncoded DCT scan errors desynchronize Huffman coding into severe block streaking (`11.6–12.4 dB`).

Full tables (including the 72-row unified BW/RGB/Multispectral summary), intuitive explanations, component block diagrams, and plots are compiled in **[documentation/Final_Report_2023112004_DIP_JSSC.pdf](documentation/Final_Report_2023112004_DIP_JSSC.pdf)** (LaTeX source: [documentation/Final_Report_2023112004_DIP_JSSC.tex](documentation/Final_Report_2023112004_DIP_JSSC.tex)) and **[documentation/report.md](documentation/report.md)**.

To recompile the LaTeX report after edits:
```bash
tectonic documentation/Final_Report_2023112004_DIP_JSSC.tex
```

---

## How to Launch the Interactive Website

Try the deployed **Interactive Live Website** directly at **[https://harsh070105.github.io/Digital_Image_Processing/](https://harsh070105.github.io/Digital_Image_Processing/)**, or run the local workbench to explore verified results (interactive Table IX & figure lightbox gallery), pick any of the 15 tested benchmark images, or upload your own custom BW/RGB/multispectral image:

```bash
.venv/bin/python web/server.py --host 127.0.0.1 --port 8765
```
Then open **[http://127.0.0.1:8765](http://127.0.0.1:8765)** in your browser.

---

## How to Run

### 1. Environment Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Download / Verify All Datasets
```bash
.venv/bin/python scripts/download_data.py
```

### 3. Run Experiments & Build Reports
```bash
# 1. Grayscale SNR sweep, sensitivity, R-D & ablations (--quick for fast subset)
.venv/bin/python scripts/run_experiments.py --mc 5

# 2. Color RGB, Multispectral & JPEG Header-vs-Scan experiments
.venv/bin/python scripts/run_spectral_experiments.py

# 3. 2D Rate x Noise sweep & post-FEC compression study + unified table
.venv/bin/python scripts/run_rate_noise_study.py
.venv/bin/python scripts/generate_unified_summary_table.py

# 4. Generate all 13 figures in results/figures/ and documentation/report.md
.venv/bin/python scripts/generate_report.py
```

---

## How to Add Other Images (Any Spectra) & Check Results

`scripts/evaluate_custom.py` natively supports **Grayscale**, **Color RGB**, and **Multispectral** cubes (`.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.bmp`, `.pgm`, `.npy`, `.npz`, `.mat`) at native resolution (or optional `--resize`):

### Option A: Drop files into `data/custom/`
```bash
cp /path/to/your_image_or_cube.* data/custom/
.venv/bin/python scripts/evaluate_custom.py
```

### Option B: Pass Explicit Image Paths & Flags
```bash
# Test a custom Color RGB image
.venv/bin/python scripts/evaluate_custom.py \
  --images data/color/lena_color.png \
  --spectral klt --case case_a --snr 4.0 --bpp 0.50

# Test a real 8-band Multispectral cube
.venv/bin/python scripts/evaluate_custom.py \
  --images data/multispectral/indian_pines_8band.npz \
  --spectral klt --case case_a --snr 4.0 --bpp 0.50
```

**Custom evaluation outputs (`results/custom/`):**
- `<name>_comparison_<case>_snr<snr>.png` — side-by-side visual (or false-color RGB) comparison grid
- `<name>_uep_allocation.json` — exact Lagrangian source/FEC rates and subcarrier assignments
- `custom_metrics.csv` — PSNR, SSIM, SAM (degrees), ERGAS, and actual channel bpp/band

---

## Running Verification Tests

```bash
.venv/bin/pytest -v tests/
```


## AI Usage Disclaimer
The website and the documentation of the project was done using Anti-Gravity (Gemini) along with severla major restructuring and help in visualizations, code optimizations and making the test-benches. AI also helped in conducting the literature review and the background study for this project. These results and documentation was later verified by me independently. 