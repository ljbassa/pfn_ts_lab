# Continue joint training with task-shaped inputs

From pfn_ts_lab use `bash scripts/task_adapt/run.sh` after an interruption.
This resumes only the original joint run in
`runs/synthetic/episode_parallel_20261209_221727/b`. The trainer checks
the original configuration and validation panel. The existing optimizer,
scheduler, normalized MSE, full LiMiX tuning and 50,000-update limit continue.
No additional arm or evaluation job is scheduled.

The original checkpoint is retained as `b/before_task_input_12500.pt`.
The original config describes the initial stream. Starting at update 12501
the input override in `b/task_input/switch.json` selects the task sampler.
The hashes are saved in checkpoint provenance and rank sampler state.
Preserve the task manifest, GP pool and sampler code when resuming.

The manifest contains 295 benchmark task settings. Values come exclusively
from synthetic 40/160-channel banks or, for H above 336, a separate 2048-step
TimePFN-kernel extension using rescaled periods and Cholesky draws.
Frequency controls calendar features and elapsed time. Dynamics use step units.
Each group of 12 microbatches has four tasks from each suite. Each rank draws
two raw, one natural conditional and one visibly active sample per microbatch.
The frontend sees all C channels. The MSE uses up to 8 sampled target channels
and every future timestamp. The original fixed validation uses all targets.

Check `b.log` and `b/status.json` for progress. The first new update
is checkpointed immediately, then the original save cadence continues.

## Input audit and migration at 13,000

The 40- and 160-channel independent banks share the same raw Arrow file.
An audit of updates 12501 through 13000 found reused underlying source rows
within 20 updates. The revised sampler reserves a disjoint 160-row block per
slot across both banks, then selects a quarter for a 40-channel sample.
It checks source and system uniqueness after gathering the two ranks.
Synthetic timestamps and calendar features use the evaluation adapter.
Training uses the synthetic context directly without missing-value processing.
The original validation panel stays unchanged. The migration records in
`b/task_input/alignment*.json` pin the checkpoint and sampler hashes.

Use `scripts/task_adapt/audit_inputs.py RUN_DIR FIRST LAST` with the pfn-ts
Python interpreter to inspect completed, flushed lineage rows. For example,
RUN_DIR is the path ending in `episode_parallel_20261209_221727/b`.
