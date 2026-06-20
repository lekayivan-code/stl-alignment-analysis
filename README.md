# STL Alignment and Section Visualization Toolkit

This repository contains two Python scripts for working with STL models:

- `align_stl.py` — aligns a scanned STL model to a nominal model using point-based matching and optional refinement.
- `calculation_visualisation.py` — analyzes cross-sections, fits profiles, computes metrics, and visualizes the result.

## Requirements

Python 3.9+

Install dependencies:

```bash
pip install -r requirements.txt
```

## Project structure

- `align_stl.py` — STL alignment script
- `calculation_visualisation.py` — section analysis and visualization script
- `requirements.txt` — Python dependencies
- `README.md` — usage guide
- `.gitignore` — files not needed in the repository

## Usage

### 1. Align STL models

```bash
python align_stl.py \
  --scan_stl scan_model.stl \
  --nominal_stl nominal_model.stl \
  --output_stl aligned_output.stl
```

You can also use the `--mode pairs` option if you have explicit point correspondences.

### 2. Analyze section profiles

```bash
python calculation_visualisation.py \
  --scan-stl scan_model.stl \
  --nominal-stl nominal_model.stl \
  --z 0.0 \
  --output out_section.png \
  --csv out_metrics.csv
```

## Notes

- The scripts expect valid STL files.
- For best results, use clean STL meshes with sufficient geometry detail.
- The visualization script can display plots interactively or save them to a file.

## License

This project is provided for educational and research use.
