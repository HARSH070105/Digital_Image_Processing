# Digital Image Processing

Coursework and laboratory assignments for Digital Image Processing at IIIT Hyderabad.
This repository contains notebooks, reports, source code, input assets, and generated
results for the course assignments and project.

## Repository Layout

| Directory | Contents |
|---|---|
| [Assignment 0](./Assignment%200/) | Introductory image manipulation exercises, including grayscale conversion, brightness and contrast adjustment, pseudo-coloring, and greenscreen composition. |
| [Assignment 1](./Assignment%201/) | Spatial-domain convolution, bit-plane slicing and steganography, point/transfer functions, histogram processing, and greenscreen matting. |
| [Assignment 2](./Assignment%202/) | Fourier analysis, frequency-domain filtering, homomorphic filtering, edge-preserving smoothing, Wiener denoising, and motion deblurring. |
| [Course Project](./Course_Project/) | Course project proposal and related project material. |

The `digital_image_processing.pdf` file contains the course handout or reference
material distributed for the course.

## Assignment 0

The main notebook is [Assignment 0/Code.ipynb](./Assignment%200/Code.ipynb).
It demonstrates and saves results for:

- Red, green, blue, average, lightness, and luminosity grayscale variants
- Brighter and darker images
- Low- and high-contrast images
- Pseudo-colored images
- Greenscreen composition
- Checkerboard, fade, and slide video effects

Generated outputs are organized in the `brightness`, `contrast`, `grayscale`,
`greenscreen`, `pseudocolored`, and `output` folders.

## Assignment 1

The Assignment 1 [README](./Assignment%201/README.md) contains the detailed problem
map and asset list. Supporting code is in [code](./Assignment%201/code/), and
the assignment report is available as [DIP_A1_Report.pdf](./Assignment%201/DIP_A1_Report.pdf).

Install its dependencies from the repository root:

```bash
python -m pip install -r "Assignment 1/requirements.txt"
```

Open the relevant notebooks and Python files from the `Assignment 1` directory so
that relative image and output paths resolve correctly.

## Assignment 2

The self-contained [submission report](./Assignment%202/Submission/README.md) documents
the methods, experiments, derivations, and results. The six primary notebooks are
located in [Assignment 2/Submission](./Assignment%202/Submission/).

| Notebook | Topic |
|---|---|
| `Problem_1.ipynb` | Discrete Fourier transform and frequency-domain analysis |
| `Problem_2.ipynb` | Ideal, Butterworth, and Gaussian frequency filtering |
| `Problem_3.ipynb` | Homomorphic filtering |
| `Problem_4.ipynb` | Bilateral and Kuwahara edge-preserving smoothing |
| `Problem_5.ipynb` | Wiener image denoising |
| `Problem_6.ipynb` | Motion blur and deblurring |

The working environment used for Assignment 2 was Python 3.11 with JupyterLab.
The following packages cover the notebooks used throughout the repository:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy matplotlib scikit-image pillow opencv-python jupyterlab imageio imageio-ffmpeg
```

Start JupyterLab from the repository root:

```bash
jupyter lab
```

## Reproducibility

- Run notebooks from their assignment directory or adjust relative paths as needed.
- Keep the supplied `input`, `A2`, `additional_images`, and `images` assets in place.
- Generated files may be written into existing output or `results` directories.
- PDF reports provide a summary of the work and experiments.

## Course Project

The proposal document is [2023112004_DIP_proposal_JSSC.pdf](./Course_Project/2023112004_DIP_proposal_JSSC.pdf).
