# Backup of the server copy (Envy-750, `jem@133.78.184.119`) — snapshot of 2026-12-22

Source folder: `/mnt/hdd0/home/jem/experiments/depth_memory_study`. This repository is a **GitHub-sized backup**, not the full folder:

| Kept as plain files | Code, notes (CLAUDE.md, PROTOCOL.md, ...), manuscripts/reports, figures, summaries, every run's final result/config files, logs, symlinks |
|---|---|
| Kept compressed (`_archives/`) | Many-small-file result trees and kept-type files > 20 MB, as `xz` split in 90 MB parts (see `_archives/MANIFEST.json`) |
| **Not in this repo** (stay on the server disk only) | Checkpoints (`*.pt`, `*.pth`, `*.ckpt`), `*.gz`/`*.tar` dumps, `*.npz`/`*.npy`, `*.jsonl` streams, per-epoch logs (`runs/*/epochs/`), caches |

Restore an archive (from the repo root):

```bash
cat _archives/archive0.tar.xz.part-* | xz -d | tar -xf -          # many-file tree -> original paths
cat _archives/<name>.xz.part-* | xz -d > <original path>          # one large file (original path in MANIFEST.json)
```
Made by `~/github_backup/stage.py` (read-only on the source).
