#!/usr/bin/env bash
# Deprecated compatibility wrapper.
#
# The fair-14 design is superseded: Stephenson and Perez are explicit
# SCimilarity training datasets and Wilk is a separate Seq-Well arm.
# Use run_scimilarity_fair11.sh for the primary unseen 10x benchmark.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "[WARN] fair-14 is superseded; dispatching to the fair-11 unseen 10x protocol." >&2
exec bash "${SCRIPT_DIR}/run_scimilarity_fair11.sh" "$@"
