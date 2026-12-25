# Depth-wise memory study — project context

Edit this file freely. Claude Code reads it automatically at the start of every session
run from this folder, so whatever is written here is what Claude knows about the project.

## Where things are

- Server: `jem@133.78.184.119` (Envy-750, RTX 2060 12 GB, GPU and `/mnt/hdd0` disk shared with other users)
- Study folder: `/home/jem/experiments/depth_memory_study`
- Training Python: `/home/jem/venvs/ml/bin/python` (torch 2.5.1). Report/plots Python: `~/venvs/report/bin/python`
- Data: `/home/jem/jem/data`
- Docs in the study folder: `README.md`, `PHASE3.md`, `PHASE4.md`. Script backups: `backup_20261030/`, `backup_20261125/`

## Rules for working on this project

- Claude may launch training only when I (jem) explicitly ask for it in that session; otherwise it gives me the command.
  Launch inside the `screen` session (e.g. `screen -S <pid>.depth-memory -X stuff $'...\n'`), never as a bare background job.
- Always run experiments inside `screen`, so training keeps running on the server if the SSH connection drops.
  When giving me a command, give it wrapped for screen (see Commands).
- Never write into finished results folders. New experiments go into new folders.
- Code style: dense single-line Python, 1-space indent. Match it.
- Stop a run with Ctrl+C once (it saves at a safe point). Never `kill -9`.
- Check `nvidia-smi` and `df -h /mnt/hdd0` before long runs.

## The model

Per eligible block l, input x, residual F, memory reset at each stage to the stage-entry projected input:

```
M_l = (1-eta) M_{l-1} + eta x          # write
S_l = (1-beta) x + beta M_{l-1}        # read (intended, --memory-read previous)
out = ReLU(F(x) + S_l)
```

Learned: eta = sigmoid, beta = tanh, one scalar each per block. Fixed: eta = beta = 0.5.

**Bug found Nov 25:** every run before then read the updated memory M_l, i.e.
S = x + beta(1-eta)(M_{l-1} - x). That is the intended model with read strength beta(1-eta);
memory_fixed actually read at 0.25. Fixed by `--memory-read previous` (default stays `updated`
so old run IDs are unchanged). Non-memory runs are reused via `reuse_runs.py` symlinks.

## Phases and results

| Phase | Folder(s) | State |
|---|---|---|
| 1 Core: plain/resnet/two_skip/memory_fixed/memory_learned, CIFAR-10/100, batch 16/32/128, seeds 0 4 42 56 104, ResNet-32, 100 ep | `results` | done (150) |
| 2 Replacements: 25%/50% of blocks → 1x1 linear (+memory), 30 ep fine-tune | `replacement_results` | done (130 incl. linear_only) |
| 3 TOST, linear_only, idle latency, learned pattern as fixed design, depth ResNet-62 | `results_pattern`, `results_depth_b10`, `analysis/equivalence_phase3.csv` | done; depth stopped at 10/15 (old read) |
| 4 Rerun of all memory runs with the M_{l-1} read | `results_prev`, `replacement_results_prev`, `results_pattern_prev`, `results_depth_b{10,18}_prev` | running |

Key findings (old read unless noted):
- No accuracy gain: memory within ±0.3pp of ResNet; TOST ±0.5pp: 5/12 cells equivalent, 1 tiny +0.31pp, rest inconclusive.
- Networks depend on memory (bypass at all blocks −11 to −48pp at batch 128; shuffle up to −70pp), but that is co-adaptation.
- CIFAR-100 stage 3 learns eta→0, beta→−1 (S ≈ 2x − M); replicates on new seeds. Training it as a fixed pattern = ResNet (equivalent, +0.14pp).
- Replacements: linear_only (no shortcut) ≈ linear_plain; memory never better. Memory ≈1.7× slower at batch 1 on an idle GPU at equal MACs.
- ResNet-62 (3–4 seeds): no memory gain.
- M_{l-1} read, partial (CIFAR-10 batch 16/32, 18 runs): accuracy unchanged (±0.3pp); memory dependence stronger
  (bypass −47 to −77pp); stage 3 learns eta→1, beta→+1 = shortcut from the previous block's input. Last-block eta stays 0.5 (never read — sanity check).

## Current status (update this section)

- Nov 28: phase 4 crashed (disk `/mnt/hdd0` full, not caused by this study) after 18/60 core runs.
- Nov 30: resumed with `bash run_prev_pipeline.sh`.
- Dec 3: paused on jem's request (one Ctrl+C in screen `depth-memory`, clean exit "Summary: 129 completed runs"). Was in core step, run
  `cifar100_memory_learned_b16_s104_c9ef567720f6` at epoch 12/100. Resume: in screen `depth-memory`, `bash run_prev_pipeline.sh`.
- Dec 10 17:49: resumed by Claude on jem's request in screen `1623431.depth-memory`, log `logs/prev_pipeline_all_20261210_174945.log`;
  continued `cifar100_memory_learned_b16_s104` from epoch 13. Core 39/60 were done at that point. GPU shared with another user's GAN job.
- Dec 16 17:21: phase 4 COMPLETE (log ends "PREV PIPELINE STEP 'all' COMPLETE", no errors; b18 15/15; final TOST in `analysis/equivalence_prev.csv`). Dec 16 ~21:50 (Claude, user request): draft rebuilt from final data (collect.py rerun; backups `*.bak-20261216-*`, `data.bak-*`). Old-vs-new read table: `analysis/old_vs_new_read_equivalence.csv`. Prose updated: 6/19 memory-vs-ResNet cells have a 90% CI above 0 (CIFAR-100: core learned b32, pattern x3, ResNet-62 x2; +0.35 to +0.73 pp), 1 below (fixed b16, -0.51); none survives Holm over 19 (min adjusted p 0.08). New read vs old: CIFAR-100 cells up by up to 0.6 pp, replacement memory variants worse (to -1.84 pp vs linear_plain), reliance stronger; CIFAR-100 stage 3: blocks 11-12 keep beta<0/small eta, blocks 13-14 become skip-from-block-13 (eta->1, beta->1); last-block eta 0.50 (was not under old read).
- Dec 16: (Claude, AmRELU session, user request) two-column reading draft of the paper in `paper_twocol_v1/` (`collect.py` → data/figs, `build_pdf.py` → `depth_memory_paper_draft.pdf`; read-only on results). Built from phase-4 results with b18 at 14/15; to be rebuilt when the pipeline (last b18 run + final TOST) ends. `paper_draft_v1/` (aggregate.py, 15:56) was made by another session, not this one.
- Dec 17: new angle (jem): can depth history reduce computation? Study `compute_v1/` (PROTOCOL.md, run.sh). Written by one session, taken over by another after a disconnect (handover, no conflicting runs).
  Tests: A history-gated per-image skipping on the 30 b128 `results_prev` checkpoints (no training; + random/oracle/static/simrank/lesionrank baselines);
  B stochastic depth ± memory + ConvNet-AIG; C ResNet-20 ± memory + LM-ResNet + Momentum ResNet. Pilot = CIFAR-100, seeds 0 4 42 for B/C; scale-up after results (jem decides).
  16:08 started (jem's request) in screens `depth-compute-gate`, `depth-compute-pilot-b`, `depth-compute-pilot-c`; logs `compute_v1/logs/`. CPU tests + GPU smoke OK.
- Dec 17 ~16:45: (Claude, AmRELU session, jem's request) progress-report paper `depth_mem_experiment.md` (two-column paper layout: intro, related work,
  math-heavy methods/theory, protocol). Results are `[[RESULT: ...]]` placeholders, to be filled read-only once gate + pilot-b + pilot-c end
  (a background watcher in that session waits for the three `compute_v1/run.sh` processes). Separate from `compute_v1/report_v1/` (another session's collector).

- Dec 18 (Claude, jem's request): journal-level v2 of the two-column paper in `paper_twocol_v2/` (`collect_extra.py` read-only → per-run train/test/NLL,
  `make_figs.py`, `build_pdf.py` → `depth_memory_paper_v2.pdf`, 10 pp; reads v1 data/figs, v1 untouched). Adds architecture, input X, forward+backward
  for every model incl. replacements (memory backward checked against autograd), batch analysis (small batch underfits at fixed LR), depth analysis
  (learned memory at ResNet-110: test NLL 1.74 vs 1.28 ResNet, overconfident; all 17 stage-3 blocks learn beta<0). jem wants this standard for ALL reports.
  Dec 18 ~14:40 checks done (`paper_twocol_v2/depth_checks.py`, read-only GPU eval in screen `depth-checks`, now closed; data/depth_checks*.csv;
  recomputed test acc = stored exactly): ResNet-110 learned memory logit norm 84 vs 40 ResNet, stage-3 feature gain 19.9x vs 3.7x, T 2.80 vs 1.78;
  after temperature scaling learned memory has the BEST test NLL (1.004 vs 1.025 ResNet, 1.035 fixed) -> pure logit-scale overconfidence. In v2 as 6.3.1.
- Dec 18 14:10 (fork of the same session): compute_v1 reports brought to journal level (`depth_mem_experiment.md` 846 lines, `compute_v1/report_v1/build_pdf.py`
  -> 10 pp, `discussion.py`, `check_backward.py`; backups `*.bak-20261218-1410`). Test A filled; B 8/9 SD, C 9/15 partial; AIG, LM/Momentum and `gate-sd` pending
  (gate-sd not started, needs jem). After the pilots end: rerun collect.py + build_pdf.py, update numbers in discussion.py.
- Dec 19: pilots B (results_sd 9, results_aig 3) and C (results_shallow_b3 9, results_hist_b3 6) COMPLETE, no errors; gate-sd still not run.
- Dec 21 (Claude, jem's request): ONE combined journal-level report of everything, `paper_full_v3/` (`collect.py` = redirected copy of compute collector -> data_compute,
  `collect_bridge.py` -> data_bridge, `make_figs.py`, `build_pdf.py` -> `depth_memory_full_v3.pdf`, 16 pp; read-only; older reports untouched). Adds a bridge
  section (Part I observations -> predictions for compute -> outcomes) and cross-model coefficients: 1st eligible block of stage 2 has beta<0 in EVERY model
  (incl. LM k=-0.72); end-of-last-stage learned skip in every R20/R32 history model; SD pushes beta to -1 in 9/12 blocks; LM unbounded k8=+7.98, highest R20 NLL.
  AIG only 0.91-0.94 open at eval (target 0.7). Next-step options in report: gate-sd, bounded beta, A'.
- Dec 21 13:26 (Claude, jem's request): gate-sd started in screen `depth-compute-gatesd` (9 SD checkpoints -> compute_v1/results_gate_sd, then summarize).
  Added `--beta-param {tanh,sigmoid}` to depth_memory_experiment.py (default tanh; backup backup_20261221/; self-test PASS; default run IDs unchanged,
  sigmoid changes only memory_learned IDs). 
  gate-sd DONE 13:32 (summary in compute_v1/results_gate_sd/summary; final compare.py step crashed: import path bug in compare.py, pre-existing).
  Result: with SD, static 25% skipping costs only ~1-3 pp; memory+SD vs ResNet+SD drop: learned +0.2..+1.4 pp (CI mostly incl. 0), fixed -0.2..-2.5; EMA gate now BELOW random (-5.6..-6.4 pp at p .25).
- Dec 21 13:40 (Claude, jem's request): bounded-beta run started in screen `depth-bounded`, `results_bounded` (C100, b128, 5 seeds, --memory-read previous --beta-param sigmoid;
  20 non-learned runs symlinked from results_prev/results, 5 memory_learned train, ~50 min each), log `logs/bounded_*.log`. Not yet in the v3 report.
- Dec 21 15:15 (Claude, jem's request): NEW study `compute_v2/` (PROTOCOL.md written before training): train ResNet-32 to be skipped as deployed.
  Variants sdprot / gatesd / gatesd_smooth (protected blocks 4,9,14; drop .3625 at the other 9; no inverted scaling; gate = compute_v1 EMA score; smooth lambda .1),
  C100 seeds 0 4 42 -> compute_v2/results_<variant>; eval skip_eval.py (+ compute_v1 gate_eval) -> compute_v2/eval, gate_all. CPU test + GPU smoke PASS.
  Screen `depth-skip-v2` runs `bash compute_v2/run.sh all`: WAITS for the bounded run to end, then test -> train -> eval -> summarize.
  15:50 (jem: compare with existing methods): added literature baseline `modprot` (Mixture-of-Depths-style learned router, same protection/drop structure; skip_eval has a router-aware forward; compute_v1 gate_eval skipped for it). Now 12 runs (~12-13 h). PROTOCOL.md addendum = prior-work table + claimed differences. Waiting launcher was stopped (Ctrl+C, nothing trained) and relaunched.
- Dec 22 (Claude, jem's request): bounded run DONE (25/25, Dec 21 ~14:35) and compute_v2 DONE (12/12 + eval, Dec 22 04:49, no errors). Report v4 in
  `paper_full_v4/` (`collect_v4.py` read-only -> data_v4, `make_figs_v4.py`, `check_backward_v4.py` (new grads vs autograd PASS), `patch_v3_to_v4.py` applied to a
  copy of v3 build_pdf.py, `build_pdf.py` -> `depth_memory_full_v4.pdf`, 21 pp; v3 untouched; "options / decision: jem" table removed; Sec 8.1-8.3 procedures expanded; new 8.4 mechanism D, 9.2 gate-sd, Sec 10 Part III).
  Results: bounded (sigmoid) beta = ResNet acc (+0.15 [-0.42,+0.73]), = tanh (-0.21); beta -> 0 where tanh had beta<0 (blocks 6, 11-14), no end-of-stage skip, bypass-all -19 pp (tanh -66).
  compute_v2: gate-in-loop lifts EMA gate to random level only (Gate-SD pgate = SD-prot pgate); MoD-prot router beats random +1.5..+3.2 pp, 69.05% at 0.78 MACs (R32 full 69.92);
  skip-trained nets lose 1.0-1.7 pp at full depth; SD-prot + lesion-rank 50% = ResNet-20 at same MACs. H-corr confirmed (gate skip-count SD 2.5 vs 1.44 random).
- Dec 22 15:01 (Claude, jem's request): experiment E `compute_v3/` (PROTOCOL.md written first): MoD router given the depth history
  (modhist_s: [GAP(x), ||x-E||/||x||]; modhist_v: [GAP(x), GAP(x-E)]) vs compute_v2 modprot (reference, not retrained), C100 R32 seeds 0 4 42, 6 runs ~5 h.
  Code imports compute_v2 unchanged (skip_train_v3.py, skip_eval_v3.py, compare_v3.py); test_v3.py CPU PASS (incl. exact modprot reproduction), GPU smoke OK.
  Running in screen `898102.depth-router-hist`: `bash compute_v3/run.sh all` (test -> train -> eval -> summarize + compare), log compute_v3/logs/all_*.log.
  Primary E1: modhist_v pgate - modprot pgate at p .3625. Results go into the report afterwards (v4 -> v5).
  DONE Dec 22 20:39, no errors (compute_v3/eval/contrasts.csv). E1 -0.53 [-2.58,+1.51], E2 (modhist_s) +0.07 [-2.19,+2.32]; gate-random at p .3625
  +2.39 (both) vs +2.28 modprot; gated acc at 0.78 MACs 68.52 / 69.12 vs 69.05. History adds nothing detectable to the learned router. Not yet in a report.
- Dec 22 21:00 (Claude, jem's request "do everything" + bounded R110): confirmatory scale-up `scaleup_v1/` (PROTOCOL.md written first; contrasts H1-H7).
  Existing trainers unchanged, new seeds/datasets only, writes only under scaleup_v1/. p1 C100 seeds 56 104 (SD, AIG, R20, LM/Mom, compute_v2 x4, v3 x2; 30 runs);
  p2 C100 seeds 1 2 3 5 7 (sdprot, gatesd, modprot, modhist_s/v, R20 resnet; 30); p3 CIFAR-10 seeds 0 4 42 56 104 (all of p1 + bounded R32; 80, 20 bounded refs symlinked);
  p4 bounded R110 C100 5 seeds (5). 145 runs, ~5.5 days (est. finish ~Dec 28). `run.sh eval` after each phase (gate-sd, skip_eval, gate_all, v3, references).
  Plan dry run counts verified (140 + 5). Running in screen `972752.depth-scaleup`: `bash scaleup_v1/run.sh all`; log scaleup_v1/logs/all_*.log.
  Final analysis (pooling pilot seeds read-only, per dataset) still to be written: scaleup_v1/analyze.py.
  jem wants, AFTER the scale-up finishes: everything combined into ONE LaTeX paper as a .zip (plain two-column article). Tooling ready (Dec 22):
  TinyTeX in ~/.TinyTeX (binaries ~/.local/bin; installed with jem's OK), `paper_latex/build_tex.py <builder> <name>` converts a reportlab report builder
  (same text/eqs/tables/figs) to paper_latex/<name>/main.tex, compiles with lualatex, zips -> paper_latex/<name>.zip. Tested on v4: 24 pp, 0 errors,
  0 undefined refs, standalone unzip compiles (`paper_latex/v4_preview.zip`). Remaining steps when scale-up ends: write scaleup_v1/analyze.py (H1-H7),
  write paper_full_v5 (v4 + compute_v3 + pooled scale-up numbers, prose checked by reading), then
  `~/venvs/report/bin/python paper_latex/build_tex.py paper_full_v5/build_pdf.py depth_memory_v5`.
- Dec 22 (Claude, jem's request): GitHub backup (private repos kairordor/depth_memory, kairordor/AMReLU) via SSH key ~/.ssh/id_ed25519_github
  (public key + steps: /home/jem/experiments/github_ssh_key.txt). Staged copies in ~/github_backup/ (stage.py read-only on sources; no checkpoints/.gz/.jsonl/
  per-epoch logs; AmRELU feature-selection per-cell JSON as _archives/*.tar.xz), push.sh, README_BACKUP.md in each repo. Pushed 22:3x: depth_memory 15226 files,
  AMReLU 27365 files, remote == local. One-shot cron 2026-12-27 00:00 runs ~/github_backup/refresh.sh (re-list, re-stage, secret scan, push; log ~/github_backup/logs/).
  Server shuts down Dec 27, back Dec 28: Ctrl+C scale-up before, resume with `bash scaleup_v1/run.sh all` after.
- Dec 25 21:10 (Claude, jem's request): shutdown moved to Dec 26. Scale-up at that time: p1 30/30 + gate-sd eval done, p2 ~26/30 (R20 resnet seeds left), p3/p4 not started; GPU shared with masaki08 GAN (~30 s/epoch).
  GitHub refresh run manually 21:07. One-shot cron 2026-12-26 00:01 runs ~/github_backup/stop_and_backup.sh: ONE Ctrl+C to screen 972752.depth-scaleup, waits for clean exit (max 30 min, no further signals),
  logs state, then refresh.sh (backup both repos), removes itself; log ~/github_backup/logs/stop_and_backup_*.log. AFTER REBOOT: check that log, then in screen depth-scaleup `bash scaleup_v1/run.sh all` (resumes).
- Dec 17 16:30 (Claude, AmRELU session, jem's request): two-column PDF reading report `compute_v1/report_v1/` (`collect.py` read-only → data/figs, CPU; `build_pdf.py` → `compute_v1_report.pdf`; hand-written result reading goes in `discussion.py`). Methods derive why each mechanism should work (jem asked for theory/math). To be filled when pilots B/C end; watcher in that session.

## Commands

```bash
screen -S depth-memory                  # start a named screen session, then run the command inside it
# Ctrl+A then D = detach (training keeps running); screen -r depth-memory = reattach; screen -ls = list sessions
cd /home/jem/experiments/depth_memory_study
bash run_prev_pipeline.sh               # all phase-4 steps, resumes
bash run_prev_pipeline.sh core          # one step: core|replacements|pattern|depth|final
tail -f logs/prev_pipeline_*.log        # progress
~/venvs/report/bin/python analysis/report/build_report.py .   # old phase 1–3 PDF
```

## Next steps / my notes

- When phase 4 finishes: compare old vs new read for every study, check whether CIFAR-100 stage 3 keeps S ≈ 2x − M.
- A full-report script `analysis/report/build_full_report.py` was started but not finished (fails at `figs` not defined; build after phase 4).
