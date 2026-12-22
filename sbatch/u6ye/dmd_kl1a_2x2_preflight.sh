#!/bin/bash
# Read-only validation of every input shared by the four stationary/rolling arms.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/dmd_kl1a_2x2_env.sh"

bad=0
check_file() {
  if [ -s "$1" ]; then printf 'ok      %s\n' "$1"; else printf 'MISSING %s\n' "$1"; bad=1; fi
}
check_dir() {
  if [ -d "$1" ]; then printf 'ok      %s\n' "$1"; else printf 'MISSING %s\n' "$1"; bad=1; fi
}

printf 'KL1A_DMD_PREFLIGHT account=brics.u6ye root=%s\n' "$DMD_ROOT"
check_dir "$DMD_CODE"
check_file "$DMD_CODE/sbatch/carncommit_long.sbatch"
check_file "$DMD_CODE/sbatch/u6qf/run_phase3_stationary_definitive_8node.sbatch"
check_file "$DMD_CODE/sbatch/u6qf/run_phase3_rolling_definitive_4node.sbatch"
check_file "$DMD_ODE_CKPT"
check_file "$DMD_TEACHER_CKPT"
check_file "$DMD_MANIFEST"
check_file "$DMD_BUNDLE"
check_file "$DMD_PY"
check_file "$DMD_CONDA_ACTIVATE"
check_dir "$DMD_ENCODED_ROOT"
check_dir "$DMD_HOLDOUT_ROOT"
check_dir "$DMD_HF_CACHE"

if grep -Hn '^#SBATCH[[:space:]]\+--account=' \
    "$HERE/dmd_kl1a_2x2_stationary.sbatch" \
    "$HERE/dmd_kl1a_2x2_rolling.sbatch" | grep -v 'brics.u6ye'; then
  echo 'ERROR: non-u6ye account found in campaign launchers' >&2
  bad=1
fi

if [ "$bad" -ne 0 ]; then
  echo 'KL1A_DMD_PREFLIGHT_INCOMPLETE' >&2
  exit 1
fi
mkdir -p "$DMD_LOG_ROOT"
echo 'KL1A_DMD_PREFLIGHT_OK'
