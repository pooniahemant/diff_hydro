# Reproducibility

Use the [quick-start commands](../README.md#quick-start) from the standalone directory. A five-basin example, existing notebook, exact model implementation and epoch-100 checkpoint are retained. The demo is a functional example, not the original national experiment. Default model dimensions are four components and hidden size 64. Full CAMELS-US inputs and source-specific independent evaluation products must be acquired separately.

The original export documented a successful short demo and checkpoint load with no missing/unexpected keys. The current reorganization does not constitute a fresh execution test. Prior training configurations, full diagnostics, data inventory, manuscript exports and scripts are preserved unchanged on the [archive branch](https://github.com/pooniahemant/diff_hydro/tree/archive/pre-cleanup-20261205). In particular, the original epoch-100 experiment resumed from an epoch-80 checkpoint; the compact training script does not reproduce that entire training history with a single command.

The independent validation and regional diagnostics are saved outputs, not an automatically runnable product retrieval pipeline in this curated branch. Consult original archived scripts for their data dependencies.
