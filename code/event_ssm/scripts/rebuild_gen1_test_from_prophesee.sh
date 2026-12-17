#!/usr/bin/env bash
# =============================================================================
# Rebuild the Gen1 TEST split from Prophesee's raw test archives.
#
# WHY: every test evaluation reads data/gen1_raw/gen1/test/ (RVT format: stacked histogram, 50 ms window,
# 10 bins, 2 polarities = 20 channels). The thesis numbers were measured on the copy from UZH's preprocessed
# archive (gen1.tar). That copy was NOT backed up when the workstation was sold (2026-12-17, HANDOFF.md §4.3),
# so the chosen route (user decision 2026-12-17) is to rebuild it from Prophesee's public raw archives with
# the same RVT preprocessor. HANDOFF.md §4.3 lists the known (small) differences to the UZH copy.
#
# INPUT : data/test_a.7z + data/test_b.7z (~23 + ~20 GB) from Prophesee's Gen1 page (free sign-up form):
#         https://www.prophesee.ai/2020/01/24/prophesee-gen1-automotive-detection-dataset/
#         Reference hashes: docs/handoff/gen1_test_sources.sha256 (archives) and
#         docs/handoff/gen1_test_prophesee_bbox.sha256 (the 470 label files inside them).
# OUTPUT: data/gen1_stage9/preproc/test/<469 recordings>   (the folder the Stage-9 sweep scripts read)
#         data/gen1_raw/gen1/test -> ../../gen1_stage9/preproc/test   (symlink: the folder every test-eval
#                                                                     launcher reads)
# NEEDS : the cloud setup done first (code/event_ssm/scripts/cloud/setup_env_5090.sh): conda env
#         events_signals, external/ cloned at 7c871b5 with docs/patches/preprocess_full_stage9.patch applied.
#         7z (apt install p7zip-full). Disk: ~250 GB free at the peak (41 GB archives + ~142 GB .dat +
#         ~65 GB .dat.h5), + ~20 GB output. Afterwards the .dat files (and the archives) can be deleted.
# TIME  : extraction + conversion ~1-2 h, rendering ~1-3 h (CPU; NP workers, RAM-bound).
#
# USAGE (foreground, inside tmux; resumable: re-run the same command after an interruption):
#   bash code/event_ssm/scripts/rebuild_gen1_test_from_prophesee.sh            # all steps
#   bash code/event_ssm/scripts/rebuild_gen1_test_from_prophesee.sh render     # one step: verify|prep|render|link|check
#
# THEN check it (needs the EventSSM checkpoint, docs/handoff/CHECKPOINTS.md):
#   bash code/event_ssm/scripts/stage7_test_eval_local.sh      ->  test/AP must be 0.4620 (UZH copy: 0.4622)
# =============================================================================
set -euo pipefail

REPO="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/../../.." && pwd)"
STAGE9="${STAGE9_DIR:-$REPO/data/gen1_stage9}"
RAW="$STAGE9/raw/detection_dataset_duration_60s_ratio_1.0"       # test/ = 470 *_td.dat.h5 + *_bbox.npy
OUT="$STAGE9/preproc"                                             # dir CONTAINING test/
GENX="$REPO/external/ssms_event_cameras/RVT/scripts/genx"
EVAL_TEST="$REPO/data/gen1_raw/gen1/test"
NP="${NP:-3}"                                                     # render workers (16 GB RAM box: 3 was safe)
EXPECT_RAW="${EXPECT_RAW:-470}"   # raw recordings 'render' insists on (override only to test on a subset)
EXPECT=469    # 470 raw recordings; the RVT preprocessor skips 17-04-11_15-13-23_122500000_182500000 on
              # purpose (dirs_to_ignore: its only box is removed by the Gen1 label filter). UZH's copy has 470.

say() { echo "[rebuild-test] $*"; }

activate_env() {
  set +u; source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate events_signals; set -u
}

# 1) the archives are the ones the thesis used (a mismatch is only a warning: Prophesee may re-package them;
#    the label check after extraction is the one that matters)
verify() {
  local f ok=1
  for f in test_a.7z test_b.7z; do
    [[ -f "$REPO/data/$f" ]] || { say "ERROR: data/$f missing (download it from Prophesee's Gen1 page)"; exit 1; }
  done
  say "checking archive hashes (~2 min)..."
  ( cd "$REPO/data" && sha256sum -c --quiet "$REPO/docs/handoff/gen1_test_sources.sha256" ) || ok=0
  if [[ $ok -eq 1 ]]; then say "archives identical to the ones used for the thesis"
  else say "WARNING: archive hash differs from 2026 -- continuing; the label check after 'prep' decides"; fi
}

# 2) extract + convert .dat -> .dat.h5 (the existing, tested Stage-9 script; resumable)
prep() {
  [[ "$STAGE9" == "$REPO/data/gen1_stage9" ]] || { say "ERROR: prep writes to data/gen1_stage9 only"; exit 1; }
  bash "$REPO/code/event_ssm/scripts/stage9_prep_test.sh"
  say "checking the 470 label files against the 2026 hashes..."
  if ( cd "$RAW" && sha256sum -c --quiet "$REPO/docs/handoff/gen1_test_prophesee_bbox.sha256" ); then
    say "labels identical to the ones used for the thesis"
  else
    say "WARNING: some label files differ from 2026: results will not be comparable to the thesis numbers"
  fi
}

# 3) render the standard representation: 50 ms window, 50 ms stride (upstream default), 10 bins
render() {
  local n
  n=$(find "$RAW/test" -name '*_td.dat.h5' 2>/dev/null | wc -l)
  [[ "$n" -eq "$EXPECT_RAW" ]] || { say "ERROR: expected $EXPECT_RAW .dat.h5 under $RAW/test, found $n (run 'prep')"; exit 1; }
  mkdir -p "$RAW/train" "$RAW/val"                    # the preprocessor asserts all three splits exist
  grep -q 'TS_STEP_EV_REPR_MS' "$GENX/preprocess_dataset.py" || {
    say "ERROR: preprocessor not patched: apply docs/patches/preprocess_full_stage9.patch (setup_env_5090.sh does)"
    exit 1; }                                         # the patch also carries the Gen1 250 ms label-grid fix
  mkdir -p "$OUT"
  df -h "$OUT" | tail -1 | awk '{print "[rebuild-test] disk free: "$4}'
  activate_env
  export PYTHONUNBUFFERED=1
  unset TS_STEP_EV_REPR_MS                            # stride = upstream 50 ms (never inherit a true-rate value)
  cd "$GENX"                                          # conf_preprocess paths are relative to genx/
  python preprocess_dataset.py "$RAW" "$OUT" \
    conf_preprocess/representation/stacked_hist.yaml \
    conf_preprocess/extraction/const_duration.yaml \
    conf_preprocess/filter_gen1.yaml \
    -ds gen1 -np "$NP"
}

# 4) point the eval launchers at it (never replaces an existing test folder)
link() {
  if [[ -e "$EVAL_TEST" || -L "$EVAL_TEST" ]]; then
    say "data/gen1_raw/gen1/test already exists -> left as is ($(readlink -f "$EVAL_TEST"))"
  else
    mkdir -p "$(dirname "$EVAL_TEST")"
    ln -s "$(realpath --relative-to="$(dirname "$EVAL_TEST")" "$OUT/test")" "$EVAL_TEST"
    say "linked data/gen1_raw/gen1/test -> $(readlink "$EVAL_TEST")"
  fi
}

check() {
  local n
  n=$(find "$OUT/test" -path '*stacked_histogram_dt=50_nbins=10/event_representations.h5' 2>/dev/null | wc -l)
  say "rendered recordings: $n / $EXPECT"
  [[ "$n" -eq "$EXPECT" ]] || { say "ERROR: incomplete -- re-run 'render' (it resumes)"; exit 1; }
  say "DONE. Next: bash code/event_ssm/scripts/stage7_test_eval_local.sh  -> test/AP must be 0.4620"
}

case "${1:-all}" in
  verify) verify ;;
  prep)   prep ;;
  render) render ;;
  link)   link ;;
  check)  check ;;
  all)    verify; prep; render; link; check ;;
  *) echo "usage: $0 [verify|prep|render|link|check|all]" >&2; exit 2 ;;
esac
