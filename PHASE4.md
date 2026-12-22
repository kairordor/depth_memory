# Phase 4 (November 25): shortcut reads the previous memory M_l-1

All runs before Nov 25 read the UPDATED memory: S_l = (1-beta)x + beta*M_l, which equals
x + beta*(1-eta)*(M_l-1 - x). The intended model reads M_l-1: S_l = (1-beta)x + beta*M_l-1 (memory update unchanged).
So the old runs are the intended model with read strength beta*(1-eta): memory_fixed (.5,.5) really read at .25;
memory_learned spans the same function family but with eta coupled into the read.

Phase 3 was stopped on Nov 25 during depth b10 (10/15 done). Pre-change copies of every script: `backup_20261125/`.

## Code change

- `depth_memory_experiment.py --memory-read {updated,previous}` (default `updated`). `previous` adds
  `memory_read: previous` to study.json and to **memory** run configs only, so old run IDs are unchanged
  (checked: 150 core, 130 replacement, depth b10 IDs identical) and non-memory runs keep their IDs.
- The block forward reads `before` (M_l-1) instead of `after` when `memory_read == previous`; the same in `train_replacements.py`,
  which takes the read mode from the study root's study.json. `pattern_study.py` refuses a pattern from a study with another read mode.
- Self-test adds: previous read uses M_l-1, beta=0 is the ResNet limit (eta=1 no longer is), and updated read at
  beta/(1-eta) gives exactly the previous-read output.
- The source hash changed, so partly trained old checkpoints cannot resume; completed old results are unaffected.
- `reuse_runs.py OLD NEW` symlinks completed runs whose IDs appear in NEW/plan.json (only non-memory runs can match).

## Running

```bash
cd /home/jem/experiments/depth_memory_study
bash run_prev_pipeline.sh            # core, replacements, pattern, depth, final; each step resumes
bash run_prev_pipeline.sh depth      # or one step
```

| Step | New root | New runs | Reused |
|---|---|---|---|
| core | results_prev | 60 memory (×100 ep) | 90 plain/resnet/two_skip |
| replacements | replacement_results_prev | 80 (×30 ep) | 50 resnet-parent |
| pattern | results_pattern_prev | 15 (pattern re-derived from results_prev) | 5 resnet |
| depth | results_depth_b10_prev, results_depth_b18_prev | 11 + 15 | 4 resnet (b10); b18 never ran |
| final | analysis/equivalence_prev.csv | CPU | |

Core must finish before replacements and pattern. Depth does not depend on core.
