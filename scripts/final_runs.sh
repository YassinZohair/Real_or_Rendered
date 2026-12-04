#!/bin/bash
# Final delivery, Phases 2 to 5 (everything except RRDataset), in order. Each step skips finished work, so after
# a disconnect run it again. Crops live on the runtime's disk and are rebuilt in a new session.
# Smoke test first: ROR_SMOKE=1 bash scripts/final_runs.sh
set -eo pipefail
ROOT=${ROR_OUT:-/content/drive/MyDrive/aml_real_or_rendered}
SEEDS="0 1 2"
if [ "$ROR_SMOKE" = "1" ]; then
  SEEDS="0"
  mkdir -p "$ROOT/smoke/checkpoints"  # every new model starts from these Milestone 2 checkpoints
  cp -n "$ROOT"/checkpoints/{retrained_sd14,u2v2}_seed0.pth "$ROOT"/checkpoints/{u1,u1u2}_r8_seed0.pt "$ROOT/smoke/checkpoints/" || true
fi
OUT_DIR=$ROOT; [ "$ROR_SMOKE" = "1" ] && OUT_DIR="$ROOT/smoke"
mkdir -p "$OUT_DIR/logs"
LOG="$OUT_DIR/logs/final_runs_$(date +%m%d_%H%M).log"
step() { echo; echo "##### $(date +%H:%M) $*"; "$@" 2>&1; }

run() {
step python -m ror.data
if [ "$ROR_SMOKE" = "1" ]; then
  step python -m ror.features baseline
  step python -m ror.features u2
fi

# Phase 2: format audit first, because the matched test needs the real images' JPEG qualities
[ "$ROR_SMOKE" = "1" ] || step python -m ror.format_check firstlook
[ -f "$OUT_DIR/format_audit/real_jpeg_qualities.npy" ] || step python -m ror.format_check audit
step python -m ror.patches
step python -m ror.patches matched
step python -m ror.format_check probe

# Phase 3: the two missing combinations
step python -m ror.patches full
if [ "$ROR_SMOKE" = "1" ]; then step python -m ror.evalx genimage --only retrained_sd14 u2v2 u1_r8 u1u2_r8; fi
if [ "$ROR_SMOKE" = "1" ]; then
  for v in u3 full; do for f in concat gate; do for s in $SEEDS; do step python -m ror.u3 train --variant $v --fusion $f --seed $s; done; done; done
fi
for v in u2u3 u1u3; do for f in concat gate; do for s in $SEEDS; do
  step python -m ror.u3 train --variant $v --fusion $f --seed $s
done; done; done
step python -m ror.preds export_m2
step python -m ror.evalx matched

# Phase 4: validation scores, cutoffs, and the final-model rule written down before U4
step python -m ror.evalx genimage_val
step python -m ror.calibrate rule
step python -m ror.calibrate fit
step python -m ror.final_analysis

# Phase 5: U4
step python -m ror.patches robust
step python -m ror.robust features
step python -m ror.robust all
for t in genimage matched genimage_val; do step python -m ror.evalx $t --only u4a1 u4a2 u4f u4l; done
step python -m ror.calibrate fit
step python -m ror.final_analysis

# Phase 8: every figure, numbers.json, the manifest and the claim verdicts (CPU, about a minute), then the checks
step python -m ror.plots final
step python -m ror.plots check
echo "##### ALL DONE $(date +%H:%M)"
}
run | tee -a "$LOG"
