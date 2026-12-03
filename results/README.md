# Saved experiment results

## NK marker expression and clustering

The exploratory snapshot contains 10,000 cells and 37 markers. Silhouette is higher for tighter, more separated clusters. All three values are close to zero in this snapshot.

| Method | Silhouette | Davies–Bouldin | Calinski–Harabasz |
|---|---:|---:|---:|
| K-means | 0.0453 | 2.637 | 565.61 |
| Hierarchical | −0.0028 | 3.013 | 391.71 |
| Leiden | 0.0109 | 2.661 | 375.04 |

[Full cluster metrics](nk/clustering_metrics.csv) · [Data summary](nk/data_summary.txt) · [Marker statistics](nk/marker_statistics.csv) · [Leiden UMAP](nk/umap-leiden.png)

![UMAP density for the 10,000-cell NK snapshot](nk/umap-density.png)

## NK CellCNN specimen classification

Each row reports one December 18, 2025 run with four held-out specimens. A single correct prediction changes accuracy by 25 percentage points. The run suffix distinguishes the saved artifacts.

| Run suffix | Subsets | Model configurations | Test accuracy | Balanced accuracy | AUROC |
|---|---:|---:|---:|---:|---:|
| 223804 | 500 | 5 | 0.25 | 0.25 | 0.50 |
| 223851 | 500 | 5 | 0.50 | 0.50 | 0.50 |
| 224036 | 1,000 | 15 | 0.75 | 0.75 | 0.50 |
| 224135 | 1,000 | 15 | 0.75 | 0.75 | 0.50 |

[Training and test metrics with confusion counts](nk/cellcnn_runs.csv) · [Consensus filter weights from run 224135](nk/consensus-filter-weights.pdf)

The September 2024 Ihor branch reports 0.7518 accuracy, 0.8014 balanced accuracy and 0.9821 AUROC over 8,000 labeled prediction rows. The archived results do not establish specimen separation, so that experiment is listed separately from the four-specimen evaluations. The original classification and optimization notebooks record exploratory workflows. No comparable held-out specimen scores for the classical baselines or NK Transformer were available in the saved results. [Ihor experiment notes](../docs/archive/ihor-experiment.md)

## FlowCyt cell-type annotation

| Model | Accuracy | Balanced accuracy | Macro F1 | Weighted F1 | Parameters |
|---|---:|---:|---:|---:|---:|
| MLP | 0.9971 | 0.9968 | 0.9864 | 0.9972 | 3,461 |
| Transformer | 0.9970 | 0.9958 | 0.9878 | 0.9970 | 9,829 |
| CellCNN-style | 0.9533 | 0.9585 | 0.9259 | 0.9533 | 517 |

The results are from a pooled-cell split, with preprocessing fit before splitting. The saved confusion matrix is for the MLP, which had the highest accuracy. See [methods](../METHODS.md) for evaluation limitations.

[Full benchmark table](flowcyt/benchmark_results.csv) · [MLP confusion matrix](flowcyt/confusion_matrix.csv)

## Provenance

The tracked tables and selected figures are copied from the original output tree. The NK run table transcribes the four available aggregate `metrics.pkl` files. Raw cytometry data, per-cell exports, checkpoints and intermediate runs stay outside Git. Earlier plots remain available under [output/plots](../output/plots/) and [output_NK](../output_NK/).
