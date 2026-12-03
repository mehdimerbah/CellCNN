# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This repository recreates and extends the CellCnn paper for single-cell cytometry data analysis. CellCnn is a convolutional neural network designed to identify cell populations associated with disease phenotypes from single-cell measurements (e.g., flow cytometry, mass cytometry).

## Key Architecture

### CellCnn Model (`cellCnn/model.py`)
- **CellCnn class**: Main model class that wraps training and prediction
- **Multi-cell input approach**: Groups cells into "multi-cell inputs" (subsets of cells per sample) rather than classifying individual cells
- **Top-k pooling**: Custom pooling layer (`pool_top_k`) that averages the top k% of filter responses per filter
- **Filter-based interpretation**: Learned filters identify cell populations; weights can be clustered and interpreted biologically

### Core Modules
- `cellCnn/model.py` - Neural network architecture and training (TensorFlow/Keras)
- `cellCnn/utils.py` - Data loading (FCS files via flowio), preprocessing, subset generation, filter clustering
- `cellCnn/plotting.py` - Visualization (t-SNE maps, filter weights, population distributions)
- `cellCnn/downsample.py` - Cell subsampling strategies (random, k-means++, outlier-biased)
- `cellCnn/run_analysis.py` - CLI entry point for full CellCnn analysis

### Analysis Notebooks
- `NK_sc_analysis.ipynb` / `NK_sc_analysis_newSampling.ipynb` - Single-cell analysis with PCA, t-SNE, UMAP, clustering
- `NK_sc_classification.ipynb` - Classification experiments
- `classification_optimization_*.py` - Hyperparameter optimization scripts for classifiers

## Data Format

- **Input**: FCS files (flow cytometry standard) in `data/gated_NK/`
- **Labels**: CSV file mapping FCS filenames to phenotype labels (`data/NK_fcs_samples_with_labels.csv`)
- **Markers**: CSV file specifying marker names to use (`data/NK_markers.csv`)
- **Output**: Results stored in `output/` with plots in `output/plots/`

## Running CellCnn from CLI

```bash
python -m cellCnn.run_analysis \
    -f data/NK_fcs_samples_with_labels.csv \
    -m data/NK_markers.csv \
    -i data/gated_NK/ \
    -o output \
    --ncell 200 \
    --nsubset 1000 \
    --nrun 15
```

Key CLI arguments:
- `-f`: CSV with FCS filenames and labels
- `-m`: CSV with marker names
- `-i/--indir`: Directory containing FCS files
- `-o/--outdir`: Output directory
- `--ncell`: Cells per multi-cell input (default: 200)
- `--nsubset`: Number of multi-cell inputs per class (default: 1000)
- `--nrun`: Number of network configurations to try (default: 15)
- `--arcsinh/--no_arcsinh`: Apply arcsinh transformation (default: True)
- `--scale/--no_scale`: Z-transform features (default: True)

## Running Notebooks

Notebooks require Jupyter and depend on:
- TensorFlow, scikit-learn, pandas, numpy
- fcsparser (for FCS parsing in notebooks) or flowio (used by cellCnn)
- umap-learn, seaborn, matplotlib for visualization
- scanpy/leidenalg for Leiden clustering (optional)

## Key Concepts

1. **Multi-cell inputs**: Training samples are created by randomly selecting `ncell` cells from each biological sample, creating multiple "views" of each sample
2. **Consensus filters**: Filters from multiple training runs are clustered to find robust, reproducible cell population signatures
3. **Filter interpretation**: Each filter's weights indicate which marker combinations define a cell population; output weights indicate association with phenotype classes
