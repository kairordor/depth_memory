---
name: study-status
description: Report progress of the depth-wise memory study (phase 4 `run_prev_pipeline.sh`) — runs done/running/failed per results folder, current run and epoch, GPU and disk state. Use when jem asks "status", "how far is it", "is it still running", or similar. Read-only.
---

# Study status

Read-only check. Never start, stop, or resume training (jem launches everything in `screen`); never write into results folders. If something needs doing, give jem the command.

Run from `/home/jem/experiments/depth_memory_study`.

## 1. Run counts per phase-4 folder

Each run has `<folder>/runs/<run_id>/status.json` with a `"state"` field (e.g. `completed`). Non-memory runs are symlinks from the old folders (reused, not retrained) — count them separately.

```bash
for r in results_prev replacement_results_prev results_pattern_prev results_depth_b10_prev results_depth_b18_prev; do
 [ -d $r/runs ] || { echo "$r: not started"; continue; }
 echo "== $r  (planned: $(python3 -c "import json,sys;p=json.load(open('$r/plan.json'));print(len(p) if isinstance(p,list) else len(p.get('runs',p)))" 2>/dev/null || echo ?))"
 echo " reused(symlinks): $(find $r/runs -maxdepth 1 -type l | wc -l)"
 for d in $r/runs/*/; do [ -L "${d%/}" ] && continue; grep -ho '"state": *"[a-z_]*"' "$d/status.json" 2>/dev/null || echo '"state": "no_status"'; done | sort | uniq -c
done
```

Expected totals (CLAUDE.md): core 60 memory runs, replacements 80, pattern 15, depth 11 + 15.

## 2. Current run and epoch

```bash
L=$(ls -t logs/prev_pipeline_*.log | head -1); echo "$L"; grep '^==' "$L" | tail -1; tail -2 "$L"
```

Log lines are `<run_id> {json}` with `epoch`, `validation_accuracy`, `best_validation_accuracy`, `train_seconds`. Estimate time left for the current run from `train_seconds` × remaining epochs (100 for core). Flag tracebacks / `Error` / `nan` with `grep -nE 'Traceback|Error|nan' "$L" | tail`.

Check whether the log is still growing (compare its mtime to `date`); a stale log (>15 min with no new line) means the run probably died — say so.

## 3. Machine state

```bash
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
df -h /mnt/hdd0
screen -ls
```

The GPU and `/mnt/hdd0` are shared with other users. Warn if `/mnt/hdd0` is above ~90% (phase 4 already crashed once on a full disk, Nov 28).

## Report format

Short. One line per folder (done / running / failed / remaining, plus reused), the current run and epoch with its ETA, a rough ETA for the whole phase, and GPU/disk warnings. If the current-status section in `CLAUDE.md` is out of date, offer an updated line (don't edit it unasked).
