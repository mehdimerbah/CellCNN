# CellCNN project guidance

Use the [README](README.md) for entry points and data setup. The current workflows are in `scripts/`, with shared code in `src/` and `analysis/`. The `cellCnn/` package and root notebooks preserve the original experiments.

Keep raw inputs in `data/gated_NK/` and `data/flowcyt/`. Write new experiments to `output/runs/`. The [results report](results/README.md) records the saved experiment metrics. See [methods](METHODS.md) for the distinction between NK specimen and FlowCyt cell-level evaluation.
