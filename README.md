# CellCNN for flow cytometry

This project reproduces and extends the CellCNN approach to binary phenotype prediction from gated natural killer (NK) cell samples. It also compares three neural architectures on a separate FlowCyt cell-type annotation task.

## Results

- **NK exploratory analysis.** The 10,000-cell, 37-marker snapshot includes UMAP, t-SNE and cluster diagnostics. The saved silhouette scores range from −0.003 to 0.045.
- **NK phenotype prediction.** Four saved CellCNN runs evaluated four held-out samples each. Accuracy ranged from 0.25 to 0.75 and AUROC was 0.50 in all four runs. These are exploratory runs over a small cohort.
- **FlowCyt cell-type annotation.** On a pooled-cell split, the MLP scored 0.9971 accuracy and the Transformer scored 0.9878 macro F1. The split does not measure generalization to unseen cases.

See the [results report](results/README.md) for all saved scores, figures and the historical branch experiments. [Methods](METHODS.md) documents the evaluation units and preprocessing.

## Run the workflows

From the repository root, create the environment.

```bash
conda env create -f environment.yml
conda activate cellcnn
```

For NK runs, put the original FCS files in `data/gated_NK/` with the filenames listed in [the label manifest](data/NK_fcs_samples_with_labels.csv). The [marker list](data/NK_markers.csv) is included. For FlowCyt, obtain the benchmark's FCS data using the [upstream instructions](https://github.com/VIPER-GENEVA/FlowCyt-Classification-Benchmark) and point `--data-dir` to its `raw/` folder.

```bash
python scripts/run_full_analysis.py --subsample-per-file 500 --output-dir output/runs/nk-exploration
python scripts/optimize_classifiers.py --output-dir output/runs/nk-classifiers
python scripts/train_cellcnn.py --fcs-dir data/gated_NK \
  --labels-file data/NK_fcs_samples_with_labels.csv \
  --markers-file data/NK_markers.csv --output-dir output/runs/nk-cellcnn
python scripts/train_transformer.py --output-dir output/runs/nk-transformer
python scripts/benchmark_flowcyt.py --data-dir data/flowcyt/raw --epochs 20 \
  --output-dir output/runs/flowcyt
```

Each script accepts `--help`. CellCNN training also accepts paired train and test CSVs with sample IDs and a response file. Use disjoint sample IDs for that mode. New runs write to `output/`. The curated tables and figures in [results](results/) are the saved project record.

## Repository layout

- [scripts](scripts/), [analysis](analysis/) and [src](src/) contain the current workflows and reusable code.
- [notebooks](notebooks/) contains the modular walkthrough. The root `NK_sc_*.ipynb` notebooks and `classification_optimization_*.py` scripts are the earlier experiments.
- [cellCnn](cellCnn/) preserves the original implementation and its CLI. [Archive notes](docs/archive/README.md) describe the two historical branches and their integration.

## Attribution

CellCNN is based on Arvaniti and Claassen, *Sensitive detection of rare disease-associated cell subsets via representation learning*, Nature Communications (2017), [DOI 10.1038/ncomms14825](https://doi.org/10.1038/ncomms14825). The FlowCyt dataset and benchmark are published by the [FlowCyt project](https://github.com/VIPER-GENEVA/FlowCyt-Classification-Benchmark).
