# Scientific Paper: Regional Weather Forecasting with ERA5-Land Integration

This directory contains the LaTeX source files for the scientific paper:

**"Enhancing Regional Weather Forecasting over India through Land-Surface Data Integration: A UNet Approach with ERA5-Land"**

## Files

- `main.tex` - Main paper manuscript
- `supplementary.tex` - Supplementary materials with extended results
- `figures/` - Directory for paper figures (copy from `../notebooks/figures/`)
- `Makefile` - Build commands for compiling LaTeX

## Compilation

### Using Make

```bash
# Compile main paper
make main

# Compile supplementary materials  
make supplementary

# Compile both
make all

# Clean auxiliary files
make clean
```

### Manual Compilation

```bash
# Main paper
pdflatex main.tex
pdflatex main.tex  # Run twice for references

# Supplementary
pdflatex supplementary.tex
pdflatex supplementary.tex
```

## Required LaTeX Packages

The documents require the following packages (compatible with TeX Live 2018):

- graphicx
- amsmath, amssymb
- booktabs
- hyperref
- xcolor
- geometry
- float
- longtable

## Figures Setup

Before compiling, copy figures from the notebooks directory:

```bash
mkdir -p figures
cp -r ../notebooks/figures/* figures/
```

Or create symbolic links:

```bash
ln -s ../notebooks/figures figures
```

## Paper Structure

### Main Paper
1. **Introduction** - Motivation for regional weather forecasting and land-surface integration
2. **Related Work** - ML weather forecasting, land-atmosphere coupling, benchmarks
3. **Data** - IMDAA and ERA5-Land datasets
4. **Methodology** - UNet architecture, boundary forcing, training
5. **Results** - Baseline performance, ERA5-Land comparison, heat wave analysis
6. **Causal Inference** - Ablation study, correlation analysis, physical interpretation
7. **Discussion** - Findings, limitations, future work
8. **Conclusion** - Summary of contributions

### Supplementary Materials
- Complete variable list
- Detailed architecture specifications
- Extended training details
- Regional performance analysis
- Seasonal statistics
- Ablation study details
- Causal pathway analysis
- Heat wave event details
- Computational resources

## Citation

If you use this work, please cite:

```bibtex
@article{kudapa2025regional,
  title={Enhancing Regional Weather Forecasting over India through Land-Surface Data Integration: A UNet Approach with ERA5-Land},
  author={Kudapa, Milind},
  journal={arXiv preprint},
  year={2025}
}
```

## Related References

- IndiaWeatherBench: https://arxiv.org/abs/2509.00653
- ERA5-Land: https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land
- IMDAA: NCMRWF/National Monsoon Mission

## Contact

Milind Kudapa
Department of Earth and Environmental Engineering  
Columbia University  
mck2199@columbia.edu

