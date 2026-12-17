#!/usr/bin/env bash
# Hand-off (2026-12-17): copy every file the thesis needs that git does NOT hold -- checkpoints, W&B offline
# runs, run logs, videos, bootstrap captures, the benchmark clip, reference papers, Claude notes -- into ONE
# private Hugging Face model repo. Files keep their repo-relative paths, so on a new machine
#
#     hf download AngryGhostMan/thesis-ssm-event-cameras-artifacts --local-dir <thesis repo root>
#
# puts every file back exactly where the scripts and docs expect it. What lives where: HANDOFF.md.
#
# NOT uploaded (user decision 2026-12-17, free HF tier = 100 GB private, ~78 GB already used by the
# train/val dataset repo): the Gen1 test split, the raw Prophesee test archives and the Stage-9 true-rate
# renders. HANDOFF.md §4 says where to get or rebuild them.
#
# Run from any directory, in tmux or a plain terminal -- NOT VS Code's terminal (a 2026-07 HF upload grew to
# 11 GB RSS and the OOM killer took VS Code down with it; see docs/runbooks/Cloud_Runbook_5090.md §1.3):
#
#   bash upload_artifacts_hf.sh stage    # build the hard-link staging tree + manifest (local only, ~2 min)
#   bash upload_artifacts_hf.sh upload   # resumable upload; re-run the same command if it stops
#   bash upload_artifacts_hf.sh verify   # every remote file vs the local copy: path, size, sha256
#   bash upload_artifacts_hf.sh all      # stage + upload + verify
set -euo pipefail

REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)}"
STAGE="${STAGE:-$HOME/thesis_hf_artifacts}"            # hard links: same filesystem as REPO, costs no space
HF_REPO="${HF_REPO:-AngryGhostMan/thesis-ssm-event-cameras-artifacts}"
MEMORY_DIR="${MEMORY_DIR:-$HOME/.claude/projects/-home-ghost-Desktop-thesis-ssm-event-cameras/memory}"
WORKERS="${UPLOAD_WORKERS:-2}"                          # 2 workers + no Xet = the memory-safe July setting
QUOTA_LEFT_GB="${QUOTA_LEFT_GB:-21}"                    # 100 GB free private storage - ~78 GB dataset repo

say() { echo "[handoff] $*"; }

activate_env() {
  set +u                                                # conda's activate.d scripts reference unbound vars
  source "${CONDA_SH:-$HOME/miniforge3/etc/profile.d/conda.sh}" && conda activate "${ENV_NAME:-events_signals}"
  set -u
}

# Every artifact, as a path relative to REPO (regular files only -- symlinks are re-created, not uploaded).
list_files() {
  cd "$REPO"
  {
    find checkpoints -maxdepth 1 -type f -name '*.ckpt'                       # published S5-RVT + RVT-B
    find external/ssms_event_cameras/RVT/RVT -type f -path '*/checkpoints/*.ckpt'   # all local training runs
    find external/ssms_event_cameras/RVT/wandb -type f                        # W&B offline runs (val curves)
    find external/ssms_event_cameras/RVT/outputs -type f                      # Hydra run dirs of the evals
    [[ -f external/ssms_event_cameras/RVT/evaluation_history.txt ]] \
      && echo external/ssms_event_cameras/RVT/evaluation_history.txt
    # small leftovers found by the final audit (2026-12-17): Lightning metrics.csv of the evaluations, Hydra dirs at
    # the external/ root, an unused copy of the S5 code that is not in upstream history, and thesis files that sat
    # on the workstation's Desktop (two draft builds of the report, 12 + 19 Nov; copied into _desktop_copies/)
    local d
    for d in external/ssms_event_cameras/RVT/validation_logs external/ssms_event_cameras/validation_logs \
             external/ssms_event_cameras/outputs external/ssms_event_cameras/RVT/models/s5 _desktop_copies; do
      [[ -d "$d" ]] && find "$d" -type f
    done
    # git-ignored files of the thesis repo: cloud checkpoints, logs, videos, .npy, bootstrap .pkl,
    # the benchmark clip, proof videos, paper PDFs, Claude/Superpowers notes. (data/gen1_smoke and
    # data/gen1_subset10 are symlink farms into data/gen1_raw, rebuilt by integration/make_smoke_dataset.py
    # and integration/make_train_subset.py -- not data, so not uploaded.)
    git ls-files --others --ignored --exclude-standard -- \
      results code/event_ssm/proofs/out thesis/references \
      .claude .superpowers PLAN_FIXES_FOR_CLAUDE.md
  } | grep -vE '(^|/)(__pycache__|\.pytest_cache)/|\.pyc$|(^|/)\.cache/huggingface/' | sort -u \
    | while IFS= read -r rel; do [[ -f "$rel" && ! -L "$rel" ]] && echo "$rel"; done   # regular files only
}

stage() {
  mkdir -p "$STAGE"
  local list="$STAGE.filelist" rel n=0
  list_files > "$list"
  say "linking $(wc -l < "$list") files into $STAGE"
  while IFS= read -r rel; do
    mkdir -p "$STAGE/$(dirname "$rel")"
    ln -f "$REPO/$rel" "$STAGE/$rel"
    n=$((n + 1))
  done < "$list"

  # Claude Code's memory notes for this project live outside the repo (~/.claude/projects/<path-key>/memory).
  if [[ -d "$MEMORY_DIR" ]]; then
    mkdir -p "$STAGE/_claude_home/memory"
    ln -f "$MEMORY_DIR"/*.md "$STAGE/_claude_home/memory/"
    say "linked $(ls "$MEMORY_DIR"/*.md | wc -l) Claude memory notes -> _claude_home/memory/"
  fi

  # Manifest (sha256 of every staged file, paths relative to the repo root) -- used by `verify` here and by
  # `sha256sum -c --ignore-missing _handoff/MANIFEST.sha256` after a download on the new machine.
  mkdir -p "$STAGE/_handoff"
  say "hashing (a few minutes for ~17 GB)..."
  ( cd "$STAGE" && find . -type f -not -path './.cache/*' -not -path './_handoff/*' -print0 \
      | sort -z | xargs -0 -P4 -n32 sha256sum | sort -k2 ) > "$STAGE/_handoff/MANIFEST.sha256"
  cp "$REPO/docs/handoff/CHECKPOINTS.md" "$STAGE/_handoff/CHECKPOINTS.md"

  local bytes gb
  bytes="$(find "$STAGE" -type f -not -path "$STAGE/.cache/*" -printf '%s\n' | awk '{s+=$1} END {print s}')"
  gb="$(awk -v b="$bytes" 'BEGIN {printf "%.1f", b/1e9}')"
  say "staged $n repo files + notes = $gb GB (free private quota left ~${QUOTA_LEFT_GB} GB)"
  if awk -v g="$gb" -v q="$QUOTA_LEFT_GB" 'BEGIN {exit !(g > q)}'; then
    say "WARNING: larger than the quota left -- the upload would fail part-way. Trim the list first."
    exit 1
  fi
}

upload() {
  activate_env
  if [[ -z "${HF_TOKEN:-}" ]] && ! hf auth whoami >/dev/null 2>&1; then
    say "ERROR: not logged in: run 'hf auth login' (write token) or export HF_TOKEN" >&2; exit 1
  fi
  [[ -f "$STAGE/_handoff/MANIFEST.sha256" ]] || { say "ERROR: run 'stage' first" >&2; exit 1; }
  # Refuse to upload into a repo that exists and is public; create it private otherwise.
  python - "$HF_REPO" <<'PY'
import sys
from huggingface_hub import HfApi
from huggingface_hub.utils import RepositoryNotFoundError
repo, api = sys.argv[1], HfApi()
try:
    info = api.model_info(repo)
    if not info.private:
        sys.exit(f"[handoff] ERROR: {repo} exists and is PUBLIC -- refusing to upload into it")
    print(f"[handoff] {repo} exists and is private")
except RepositoryNotFoundError:
    api.create_repo(repo, repo_type="model", private=True)
    print(f"[handoff] created private repo {repo}")
PY
  say "uploading $STAGE -> $HF_REPO (resumable: re-run this command if it stops)"
  HF_HUB_DISABLE_XET=1 hf upload-large-folder "$HF_REPO" "$STAGE" --repo-type model --num-workers "$WORKERS"
}

verify() {
  activate_env
  python "$(dirname "${BASH_SOURCE[0]}")/verify_artifacts_hf.py" "$HF_REPO" "$STAGE"
}

case "${1:-}" in
  stage)  stage ;;
  upload) upload ;;
  verify) verify ;;
  all)    stage; upload; verify ;;
  list)   list_files ;;
  *) echo "usage: $0 {stage|upload|verify|all|list}" >&2; exit 2 ;;
esac
