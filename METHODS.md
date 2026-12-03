# Methods

## NK exploratory analysis

The workspace contains 20 gated NK flow-cytometry samples with binary sample labels and 37 selected markers. The bundled manifests describe the inputs. The local NK FCS files emit offset warnings under FlowIO, and the loader uses its offset-recovery mode. The exploratory workflow subsamples cells per file, applies `arcsinh(x / 5)` and standardizes marker values. It uses PCA for dimensionality reduction, t-SNE and UMAP for visualization, and k-means, Ward hierarchical clustering and Leiden for clustering. Silhouette, Davies–Bouldin and Calinski–Harabasz are internal cluster diagnostics.

## NK phenotype prediction

CellCnn samples bags of cells from each specimen and learns convolutional filters followed by top-k pooling. The FCS training script holds out 20% of specimens, and each prediction pools cells within one specimen. For the December 2025 runs, the saved confusion matrices account for 16 training and four test specimens. The [run table](results/nk/cellcnn_runs.csv) includes training and test metrics, parameters and confusion matrix counts. The current CLI reads all 37 markers from the checked-in row-format manifest. The historical metrics files do not record the input marker count.

The original classical classifier notebook split pooled cells and fit transformations on the pooled data. The newer optimization script splits by specimen for the final test, but its scaler and PCA are still fit before the split, and its internal search does not group by specimen. Treat those experiments as exploratory. Held-out specimen evaluation requires preprocessing fit inside each training fold.

## FlowCyt cell-type annotation

The saved FlowCyt experiment compared an MLP, a Transformer and a CellCNN-style classifier on individual cells from cases 1–29. This is a different task from predicting an NK specimen's phenotype. The benchmark code arcsinh-transforms with cofactor 150, standardizes the pooled cells before splitting, and stratifies an 80/20 split by cell type. Cases contribute cells to both partitions, and scaling uses the test partition. The saved scores characterize this pooled-cell protocol. A held-out case benchmark would require case-based splitting and training-only preprocessing.

See the [results report](results/README.md) for reported values and artifact provenance.
