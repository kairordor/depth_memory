#!/usr/bin/env bash
# Updated sequence: core recovery, trained replacements, benchmark; no large sweep.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exec bash run_replacement_pipeline.sh "$@"
