# Custom Images Folder

Drop any custom image files (`.png`, `.jpg`, `.jpeg`, `.tif`, `.tiff`, `.bmp`, `.pgm`) into this folder and run:

```bash
.venv/bin/python scripts/evaluate_custom.py
```

Images are automatically converted to grayscale and resized to `512x512` (using bicubic resampling if needed) without modifying your original files. Results (comparison grids, allocation JSON, and metrics CSV) are written to `results/custom/`.
