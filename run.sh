#!/usr/bin/env bash
# One command to reproduce every result, table and figure of the project.
#   bash run.sh           -> full run (~1 h on an 8-core CPU)
#   bash run.sh --quick   -> small demo subset (~5 min), results in results/quick/
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python scripts/download_data.py
python -m cmr.run_all "$@"
if [[ "${1:-}" != "--quick" ]]; then
  python -m cmr.failures            # phenomenon table + random failure sample
  python -m cmr.failures --render   # render the 5+ analysed failure cases
  python -m cmr.make_figures
fi
echo "Done. See results/ and figures/."
