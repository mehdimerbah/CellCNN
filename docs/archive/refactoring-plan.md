# CellCNN Repository Refactoring Plan

## Executive Summary

This repository recreates and extends the CellCnn paper for NK cell single-cell cytometry analysis. After deep analysis of the main branch and feature branches (Ihor, Optimization), I've identified several areas requiring attention to make this a cohesive, publication-ready computational biology research repository.

---

## Current State Assessment

### Repository Structure
```
CellCNN/
├── cellCnn/                    # Core CellCnn library (from original paper)
│   ├── model.py               # Neural network implementation
│   ├── utils.py               # Data loading, preprocessing
│   ├── plotting.py            # Visualization functions
│   ├── downsample.py          # Cell subsampling strategies
│   ├── run_analysis.py        # CLI entry point
│   └── examples/              # Example notebooks (from original)
├── data/
│   ├── gated_NK/              # FCS files (20 samples)
│   ├── NK_fcs_samples_with_labels.csv
│   └── NK_markers.csv
├── output/plots/              # Generated plots (inconsistent naming)
├── NK_sc_analysis.ipynb       # Old analysis notebook
├── NK_sc_analysis_newSampling.ipynb  # Current main analysis
├── NK_sc_analysis_subsampled.ipynb   # Alternate analysis
├── NK_sc_classification.ipynb        # Classification experiments
├── classification_optimization_*.py  # Standalone optimization scripts
└── README.md                  # Minimal documentation
```

### Branch Analysis

#### `Ihor` Branch (Significant Work)
- **New files**: `main.py`, `model.py`, `plotting.py`, `utils.py`, `description.md`, `requirements.txt`
- **Key improvements**:
  - Standalone CLI with comprehensive argument parsing
  - CSV-based data input (not just FCS)
  - Better evaluation metrics (ROC AUC, balanced accuracy, confusion matrix, MCC)
  - Pre-computed projection data support in plotting
  - Documented hyperparameter optimization approach
  - Results: 75.18% accuracy, 0.9821 ROC AUC on NK cell classification
- **Issues**: Duplicates core modules at root level instead of extending `cellCnn/`

#### `Optimization` Branch
- Improved `NK_sc_analysis_subsampled.ipynb` with better organization
- Import error present (`spearmanr` from wrong module)
- Cleaner plotting functions

---

## Identified Issues

### 1. Code Organization
- [ ] Multiple duplicate notebooks with overlapping functionality
- [ ] Standalone scripts (`classification_optimization_*.py`) not integrated
- [ ] Ihor branch has valuable improvements but duplicates core modules
- [ ] No clear separation between library code and analysis scripts
- [ ] Missing `__init__.py` exports

### 2. Data Pipeline
- [ ] Marker list hardcoded in multiple places (37 markers repeated 6+ times)
- [ ] FCS loading code duplicated across notebooks
- [ ] Inconsistent preprocessing (some use `arcsinh`, some use `StandardScaler`)
- [ ] No data validation or quality control step
- [ ] Sample-level vs cell-level analysis not clearly distinguished

### 3. Analysis Workflow
- [ ] EDA, dimensionality reduction, clustering, and classification scattered across notebooks
- [ ] Incomplete cells (errors in notebooks: `MemoryError`, `ModuleNotFoundError`, `NameError`)
- [ ] Silhouette score calculation commented out
- [ ] No systematic hyperparameter tuning for clustering
- [ ] CellCnn model training not shown in main notebooks

### 4. Results & Reporting
- [ ] Plots saved with inconsistent naming (`_10k`, `_20k`, `_50k` suffixes)
- [ ] No summary tables or final results compilation
- [ ] Missing statistical tests for cluster quality
- [ ] No comparison between CellCnn and baseline classifiers
- [ ] `output_NK/` directory referenced but not present in main branch

### 5. Documentation
- [ ] README.md is minimal (2 lines)
- [ ] No environment/dependency specification
- [ ] No instructions for reproducing results
- [ ] Missing method descriptions and biological context

### 6. Reproducibility
- [ ] Random seeds not consistently set
- [ ] No config file for experiment parameters
- [ ] Results not versioned or logged
- [ ] Missing `requirements.txt` in main branch

---

## Refactoring Plan

### Phase 1: Repository Structure & Dependencies

#### 1.1 Create proper project structure
```
CellCNN/
├── cellcnn/                    # Renamed (PEP8 naming)
│   ├── __init__.py            # Proper exports
│   ├── model.py               # Keep existing
│   ├── utils.py               # Keep existing
│   ├── plotting.py            # Merge improvements from Ihor
│   ├── downsample.py          # Keep existing
│   ├── data/                  # NEW: Data loading module
│   │   ├── __init__.py
│   │   ├── loaders.py         # FCS and CSV loaders
│   │   └── preprocessing.py   # Scaling, transforms
│   ├── evaluation/            # NEW: Metrics module
│   │   ├── __init__.py
│   │   └── metrics.py         # From Ihor branch
│   └── cli.py                 # Merge run_analysis.py + Ihor's main.py
├── analysis/                   # NEW: Analysis scripts
│   ├── __init__.py
│   ├── config.py              # Centralized configuration
│   ├── eda.py                 # EDA functions from notebooks
│   ├── dimensionality.py      # PCA, t-SNE, UMAP
│   ├── clustering.py          # k-means, hierarchical, Leiden
│   └── classification.py      # Baseline classifiers
├── notebooks/                  # NEW: Clean notebooks
│   ├── 01_data_exploration.ipynb
│   ├── 02_dimensionality_reduction.ipynb
│   ├── 03_clustering_analysis.ipynb
│   ├── 04_cellcnn_training.ipynb
│   ├── 05_classification_comparison.ipynb
│   └── 06_results_summary.ipynb
├── scripts/                    # NEW: Standalone scripts
│   ├── run_full_analysis.py
│   ├── train_cellcnn.py
│   └── optimize_classifiers.py
├── data/                       # Keep existing
├── output/                     # Reorganized
│   ├── figures/               # Publication-ready figures
│   ├── tables/                # Results tables (CSV/LaTeX)
│   ├── models/                # Saved model weights
│   └── logs/                  # Training logs
├── tests/                      # NEW: Unit tests
├── environment.yml            # NEW: Conda environment
├── requirements.txt           # NEW: From Ihor + additions
├── pyproject.toml             # NEW: Modern Python packaging
├── README.md                  # Expanded documentation
├── CLAUDE.md                  # Keep existing
└── METHODS.md                 # NEW: Methods description
```

#### 1.2 Create dependency specification
```yaml
# environment.yml
name: cellcnn
channels:
  - conda-forge
  - defaults
dependencies:
  - python>=3.9
  - numpy>=1.21
  - pandas>=1.3
  - scikit-learn>=1.0
  - tensorflow>=2.10
  - matplotlib>=3.5
  - seaborn>=0.12
  - umap-learn>=0.5
  - leidenalg>=0.9
  - python-igraph>=0.10
  - fcsparser>=0.2
  - flowio>=1.0
  - scipy>=1.9
  - statsmodels>=0.13
  - jupyter
  - pip:
    - scanpy>=1.9
```

### Phase 2: Centralized Configuration

#### 2.1 Create config module (`analysis/config.py`)
```python
# Centralize all hardcoded values
MARKERS = [
    'CD3', 'CD27', 'CD19', 'CD4', 'CD8', 'CD57', '2DL1-S1', 'TRAIL',
    '2DL2-L3-S2', 'CD16', 'CD10', '3DL1-S1', 'CD117', '2DS4', 'ILT2-CD85j',
    'NKp46', 'NKG2D', 'NKG2C', '2B4', 'CD33', 'CD11b', 'NKp30', 'CD122',
    '3DL1', 'NKp44', 'CD127', '2DL1', 'CD94', 'CD34', 'CCR7', '2DL3',
    'NKG2A', 'HLA-DR', '2DL4', 'CD56', '2DL5', 'CD25'
]

SAMPLE_SIZES = [10000, 20000, 50000]
RANDOM_SEED = 42

# CellCnn defaults
CELLCNN_CONFIG = {
    'ncell': 500,
    'nsubset': 3000,
    'nrun': 100,
    'max_epochs': 50,
    'patience': 5,
}

# Dimensionality reduction
TSNE_CONFIG = {'perplexity': 10, 'n_iter': 1000, 'learning_rate': 200}
UMAP_CONFIG = {'n_neighbors': 10, 'min_dist': 0.1}
PCA_VARIANCE_THRESHOLD = 0.8

# Clustering
CLUSTERING_CONFIG = {
    'kmeans_n_clusters': 8,
    'hierarchical_n_clusters': 10,
    'leiden_resolution': 0.6,
}
```

### Phase 3: Data Pipeline Refactoring

#### 3.1 Create unified data loader (`cellcnn/data/loaders.py`)
- Single function to load FCS files with optional subsampling
- Support for both `fcsparser` and `flowio`
- Automatic marker validation
- Sample metadata tracking

#### 3.2 Create preprocessing module (`cellcnn/data/preprocessing.py`)
- Arcsinh transformation (cytometry standard)
- StandardScaler wrapper
- Outlier handling
- Train/test split utilities preserving sample structure

### Phase 4: Analysis Module Consolidation

#### 4.1 EDA module (`analysis/eda.py`)
- `plot_marker_distributions()` - histogram grids with consistent styling
- `plot_sample_sizes()` - cells per sample
- `compute_summary_statistics()` - per-marker stats

#### 4.2 Dimensionality reduction (`analysis/dimensionality.py`)
- `run_pca()` with variance explained analysis
- `run_tsne()` with parameter logging
- `run_umap()` with parameter logging
- `plot_embedding()` - unified embedding visualization
- `plot_marker_expression_on_embedding()` - feature overlays

#### 4.3 Clustering (`analysis/clustering.py`)
- `run_kmeans()`, `run_hierarchical()`, `run_leiden()`
- `evaluate_clustering()` - silhouette, Davies-Bouldin, Calinski-Harabasz
- `plot_clustering_results()` - consistent visualization

#### 4.4 Classification (`analysis/classification.py`)
- Merge `classification_optimization_*.py` functionality
- `run_baseline_classifiers()` - LR, SVM, RF with hyperparameter tuning
- `run_cellcnn()` - wrapper for CellCnn training
- `compare_methods()` - comprehensive comparison table

### Phase 5: Notebook Cleanup

#### 5.1 Create clean, sequential notebooks

**01_data_exploration.ipynb**
- Load data
- Sample statistics
- Marker distributions
- Quality control

**02_dimensionality_reduction.ipynb**
- PCA analysis and component selection
- t-SNE visualization
- UMAP visualization
- Method comparison

**03_clustering_analysis.ipynb**
- K-means clustering
- Hierarchical clustering
- Leiden clustering
- Cluster evaluation metrics
- Biological interpretation

**04_cellcnn_training.ipynb**
- CellCnn model training
- Filter analysis
- Selected population characterization
- Discriminative marker identification

**05_classification_comparison.ipynb**
- Baseline classifiers (LR, SVM, RF)
- CellCnn classification
- Performance comparison table
- ROC curves

**06_results_summary.ipynb**
- Consolidated results
- Publication-ready figures
- Statistical summaries
- Export tables

### Phase 6: Results & Reporting

#### 6.1 Standardize output structure
```
output/
├── figures/
│   ├── fig1_eda_marker_distributions.pdf
│   ├── fig2_dimensionality_reduction.pdf
│   ├── fig3_clustering_comparison.pdf
│   ├── fig4_cellcnn_filters.pdf
│   ├── fig5_classification_performance.pdf
│   └── supplementary/
├── tables/
│   ├── table1_sample_statistics.csv
│   ├── table2_clustering_metrics.csv
│   ├── table3_classification_results.csv
│   └── table_s1_marker_list.csv
├── models/
│   ├── cellcnn_best_model.keras
│   ├── rf_optimized.pkl
│   └── training_history.json
└── logs/
    └── experiment_YYYYMMDD_HHMMSS.log
```

#### 6.2 Create results aggregation script
- Collect metrics from all analyses
- Generate summary tables (CSV and LaTeX)
- Create publication-ready figures

### Phase 7: Documentation

#### 7.1 Expand README.md
```markdown
# CellCNN: NK Cell Classification from Flow Cytometry Data

## Overview
[Project description, biological context, key findings]

## Installation
[Environment setup instructions]

## Quick Start
[Basic usage example]

## Repository Structure
[Directory layout]

## Reproducing Results
[Step-by-step instructions]

## Methods
[Brief methods summary, link to METHODS.md]

## Results
[Key findings summary]

## Citation
[How to cite]

## License
[License information]
```

#### 7.2 Create METHODS.md
- Data description (NK cell samples, markers)
- Preprocessing pipeline
- Dimensionality reduction methods
- Clustering algorithms
- CellCnn architecture and training
- Evaluation metrics

### Phase 8: Testing & Validation

#### 8.1 Add unit tests
- Data loading tests
- Preprocessing tests
- Model tests (input/output shapes)
- Plotting tests (no errors)

#### 8.2 Create validation script
- End-to-end pipeline test
- Results reproducibility check

---

## Implementation Priority

### High Priority (Complete First)
1. Create `requirements.txt` / `environment.yml`
2. Centralize configuration (markers, parameters)
3. Fix broken notebook cells
4. Merge Ihor branch improvements (evaluation metrics, CLI)

### Medium Priority
5. Consolidate notebooks into clean sequence
6. Create analysis modules
7. Standardize output structure
8. Expand documentation

### Lower Priority
9. Add unit tests
10. Create publication figures
11. Package as installable library

---

## Migration Steps for Ihor Branch Improvements

The Ihor branch contains valuable work that should be integrated:

1. **Evaluation metrics** (`main.py:evaluate_predictions`)
   - Copy to `cellcnn/evaluation/metrics.py`
   - Add Matthews Correlation Coefficient, balanced accuracy

2. **CLI improvements** (`main.py:get_args`)
   - Merge with `run_analysis.py`
   - Support both FCS and CSV inputs

3. **Documentation** (`description.md`)
   - Incorporate hyperparameter documentation into METHODS.md
   - Use as template for results reporting

4. **Plotting improvements** (`plotting.py`)
   - `projection_data` parameter for pre-computed embeddings
   - Better figure sizing

---

## Estimated Effort

| Phase | Description | Effort |
|-------|-------------|--------|
| 1 | Repository structure | Medium |
| 2 | Configuration | Low |
| 3 | Data pipeline | Medium |
| 4 | Analysis modules | High |
| 5 | Notebook cleanup | High |
| 6 | Results/Reporting | Medium |
| 7 | Documentation | Medium |
| 8 | Testing | Medium |

---

## Notes

- The Optimization branch has minimal unique changes beyond main
- Core `cellCnn/` library code is stable and well-documented
- Primary work needed is in the analysis layer, not the model
- Consider using `scanpy` for a more standard single-cell workflow
