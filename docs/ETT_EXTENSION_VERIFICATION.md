# Verification scope

## Executed in this environment

The original supplied pfn_ts_lab.zip was freshly extracted. New files were added;
no original code file was changed. Python compilation and CLI --help were checked.
37 CPU tests passed: 25 existing tests plus 12 extension tests.

Extension tests cover:
- Minute intervals stay 0.25 hours and ETT split targets are disjoint.
- Prefix training pools do not use label indices beyond the allowed prefix.
- ETTh/ETTm same-station folds are labelled and rejected by strict unseen-station mode.
- Selection on a dataset not in the training-source list is rejected.
- Balanced source scheduling and fixed total update budget.
- Saving/restoring multi-source checkpoints with strict source/backbone provenance.
- End-to-end B0/B1/B2 evaluation on a held-out station, explicit test permission.
- Source-file mutation causes restore failure; transfer is not a hash-check bypass.
- Legacy format-1 single-dataset checkpoint can use the explicit target evaluator.
- Changing target metric std changes only the score, not the model forecasts.
- ETTm daily seasonal baseline uses 96 samples, not 24.
- Resumed training matches uninterrupted training with the same final budget.
- Source validation subsampling covers more than one start-hour phase.

Tests use small procedural fixtures and DebugRidgeBackbone, explicitly NOT a PFN.
Their numbers do not represent ETT or LimiX forecasting performance.

## NOT executed

No CUDA is available here, and a direct dataset-download attempt failed due to network
DNS restrictions. Real ETT downloads and actual LimiX GPU training/transfer have therefore
NOT been run in this environment. No real model checkpoint was available to restore here.
The script reuses the user's already working LimiX adapter; it does not change that core.
The download script validates timestamps/schema/checksums at user runtime.
Training runs the existing input-gradient/frozen-state preflight before optimization.

Do not infer forecasting accuracy, GPU speed, or numerical performance from the CPU tests.
No new TimePFN or other published-model experiment was performed.
