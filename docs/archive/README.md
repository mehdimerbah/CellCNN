# Historical experiments

The primary entry points are the [scripts in the root README](../../README.md#run-the-workflows). This directory records earlier branch experiments and their relationship to the current workflows.

| Branch | Preserved material | Current entry point |
|---|---|---|
| `Ihor` at `430ad87` | [Original experiment notes](ihor-experiment.md). Its standalone implementation, utilities, plots and original weights remain in the merge parent. | `scripts/train_cellcnn.py` provides paired CSV input, sample-level evaluation and filter plots. |
| `Optimization` at `4bab165` | [Embedding and classifier experiments](optimization.ipynb). The copy preserves source cells with embedded outputs cleared. The original notebook and outputs remain in the merge parent. | `scripts/run_full_analysis.py` and `scripts/optimize_classifiers.py` provide the maintained analysis and classifier workflows. The historical projection-scoring experiment stays in the archive. |

The branch merges intentionally select the research record and keep one active implementation. The [historical refactoring plan](refactoring-plan.md) records the earlier design decisions.
