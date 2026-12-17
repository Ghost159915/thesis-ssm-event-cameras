# Project hand-off (December 2026)

The workstation that ran this project (GhostMachine: Ubuntu 24.04, RTX 5070 Ti, CUDA 12.8) was retired in
December 2026. This file says **where every part of the project lives now** and **how to continue** on a Mac
(writing, journal paper, peer review) or on a rented GPU machine (training, evaluation).

The thesis report was submitted on 2026-11-20 (commit `84d03b2`): source `thesis/latex/Thesis_Report_final.tex`,
PDF `thesis/latex/Thesis_Report_final.pdf`. Full project history and every result: [`CLAUDE.md`](CLAUDE.md).

---

## 1. Where everything is

| What | Where | Size | How to get it |
|---|---|---|---|
| Code, docs, thesis source + PDFs, figures, presentation, run configs, result numbers (JSON/CSV/MD) | **GitHub** (this repo, public) | ~0.2 GB | `git clone` |
| All 48 model checkpoints, W&B offline runs, run logs, videos, bootstrap captures, benchmark clip, paper PDFs, Claude notes | **Hugging Face, private model repo** `AngryGhostMan/thesis-ssm-event-cameras-artifacts` | 17.8 GB | §5 |
| Gen1 train + val, preprocessed (RVT format, 1458 + 429 recordings) | **Hugging Face, private dataset repo** `AngryGhostMan/gen1-rvt-preproc` | 78 GB | `code/event_ssm/scripts/cloud/pull_dataset.sh` |
| Gen1 test, preprocessed (470 recordings) | **not backed up**: public RVT archive | 20 GB | §4.3 |
| Raw Prophesee Gen1 test archives `test_a.7z`, `test_b.7z` | **not backed up**: Prophesee | 41 GB | §4.4 |
| Stage-9 true-rate test sets (`data/gen1_stage9/`) | **not backed up**: rebuilt by script | 130 GB | §4.4 |
| S5-RVT / RVT reference code (`external/ssms_event_cameras/`) | upstream GitHub `uzh-rpg/ssms_event_cameras` at commit `7c871b5` + our patches in [`docs/patches/`](docs/patches/) | small | `setup_env_5090.sh` does it (§4.1) |
| PureSSM 400k training curves (the one online run, `honest-violet-3`) | Weights & Biases cloud, project `RVT` | – | wandb.ai (all other runs are offline runs inside the HF artifacts repo) |
| Python environment | [`env/`](env/): `requirements_5070ti_final_2026-12-17.txt` (final `pip freeze`), `events_signals_conda_export_2026-12-17.yml`, older locks | – | `setup_env_5090.sh` builds it |
| Knowledge graph `graphify-out/` | not kept (regenerated) | – | `graphify update .` |

Why the test data is not backed up: the free Hugging Face tier allows 100 GB of private storage and the train/val
dataset already uses ~78 GB (decision 2026-12-17). ⚠️ The UZH download server (`download.ifi.uzh.ch`) **timed out
on 2026-12-17**. Check §4.3 works before you need it. If UZH stays down, §4.4 rebuilds everything from the
Prophesee archives.

## 2. Map of the repository

```
HANDOFF.md, README.md, CLAUDE.md   this file · project summary · full status/history (also the assistant's instructions)
code/event_ssm/                    the detectors and everything around them
  models/eventssm, puressm,          the three own models (+ spikingssm_np: NumPy reference of the spiking block)
         spikingssm
  integration/                       plugs the backbones into the RVT pipeline (Hydra), resume guard, checkpoint arm reader
  benchmark/  eval/                  speed/energy/FLOP harness · bootstrap confidence intervals
  scripts/                           one launcher per stage (stageNN_*.sh/.py); cloud/ = rented-GPU setup; handoff/ = this move
  configs/  tests/                   Hydra configs (linked into external/ by the setup script) · pytest suite
docs/
  results/                           result write-ups; Stage21_test_results.md = final test numbers
  notes/                             per-stage decision records (problems, fixes, reasoning)
  runbooks/                          how-to guides (cloud GPU, environment, resuming runs)
  plans/  specs/  research/  roadmap/  patches/  handoff/
thesis/
  latex/                             Thesis_Report_final.tex/.pdf (submitted), Thesis_Report_full (guided copy), draft_main (64-page draft)
  figures/                           one script per report figure (reads results/*.csv, writes latex/images/)
  presentation/  supervisor_report/  inrc_proposal/  diagrams/  admin/
results/                           per-stage numbers, tables, figures (heavy files are in the HF artifacts repo)
env/                               environment lock files
```

Where a thesis number comes from: [`docs/results/Stage21_test_results.md`](docs/results/Stage21_test_results.md)
(final test APs, bootstrap intervals, true-rate results, benchmark), the stage write-ups in `docs/results/`, and the
JSON files in `results/` they cite. Which checkpoint produced which result: [`docs/handoff/CHECKPOINTS.md`](docs/handoff/CHECKPOINTS.md).

## 3. Continue on the Mac (writing, journal paper, peer review)

The Mac cannot train or evaluate the models: the Mamba kernels (`mamba-ssm`, `causal-conv1d`) need an NVIDIA GPU.
Use the Mac for writing, figures and the CPU-only tests.

```bash
git clone https://github.com/Ghost159915/thesis-ssm-event-cameras.git
cd thesis-ssm-event-cameras
pip3 install -U "huggingface_hub>=1.0"   # gives the `hf` command (the commands below were tested with 1.18)
hf auth login                            # the artifacts repo is private: a read token is enough
```

To check downloaded files against the manifest (§5) you need `sha256sum`. If macOS does not have it,
`brew install coreutils` provides it (sometimes named `gsha256sum`).

- **Build the report:** install MacTeX (`brew install --cask mactex-no-gui`), then
  `cd thesis/latex && latexmk -pdf Thesis_Report_final.tex`. If you build with `-output-directory`, run bibtex from
  inside that directory, otherwise a stale `.bbl` is reused silently.
- **Redraw figures:** the scripts in `thesis/figures/` read the CSV files in `results/report_figs/`, which are in git
  (Python with numpy, pandas, matplotlib).
- **Tests without a GPU:** `cd code && PYTHONPATH=$PWD python3 -m pytest --noconftest -c event_ssm/pytest.ini --rootdir event_ssm event_ssm/tests/eval -q`
  (bootstrap tests) and the NumPy reference tests in `event_ssm/tests/models/spikingssm_np/`.
- **Bootstrap intervals on the Mac:** they run on the CPU. Download only the captures (~130 MB):
  `hf download AngryGhostMan/thesis-ssm-event-cameras-artifacts --local-dir . --include "results/stage21_bootstrap/*"`.
- **Claude Code memory:** `CLAUDE.md` is in git. The per-project memory notes are in the HF artifacts repo under
  `_claude_home/memory/`. Claude Code keeps them in `~/.claude/projects/<key>/memory/`, where `<key>` is the repo's
  full path with every `/` replaced by `-` (e.g. `-Users-you-Desktop-thesis-ssm-event-cameras`). Download, then
  copy without overwriting what is already there. Merge `MEMORY.md` by hand if the Mac already has one:
  ```bash
  hf download AngryGhostMan/thesis-ssm-event-cameras-artifacts --local-dir . --include "_claude_home/*"
  KEY=$(pwd | tr '/' '-'); mkdir -p ~/.claude/projects/$KEY/memory
  cp -n _claude_home/memory/*.md ~/.claude/projects/$KEY/memory/
  ```
  The same repo also holds `.claude/` (project settings, the graphify skill), `.superpowers/` and
  `PLAN_FIXES_FOR_CLAUDE.md`. A full download (§5) puts them back in place. Chat transcripts were not kept.

## 4. Continue on a rented GPU machine (training, evaluation)

The full beginner walk-through is [`docs/runbooks/Cloud_Runbook_5090.md`](docs/runbooks/Cloud_Runbook_5090.md)
(written for the Stage-13/14 PureSSM runs). The short version:

**Machine:** a Blackwell GPU (RTX 5090 32 GB, or RTX PRO 6000) so the `sm_120` / CUDA 12.8 stack is identical to the
one the results came from. Image `vastai/base-image:cuda-12.8.1-auto` worked. Disk ≥ 150 GB (78 train/val + 20 test
+ 18 artifacts + environment); add 130 GB to rebuild the true-rate sets. Curl-test the download speed before setting
anything up: one host advertised 2.4 Gbps and delivered 11 kB/s.

### 4.1 Code and environment (~20 min)
```bash
git clone https://github.com/Ghost159915/thesis-ssm-event-cameras.git ~/thesis-ssm-event-cameras
cd ~/thesis-ssm-event-cameras
bash code/event_ssm/scripts/cloud/setup_env_5090.sh
```
The setup script clones the reference repo into `external/` at the pinned commit, re-applies the patches in
`docs/patches/`, links the Hydra configs of all three own models (EventSSM, PureSSM, SpikingSSM), and builds the
`events_signals` conda environment (torch 2.11.0+cu128, mamba-ssm 2.3.2.post1, causal-conv1d 1.6.2.post1). Never
`pip install` a torch-dependent package without `--no-deps`: it silently replaces the CUDA 12.8 torch. Test, then
compare with [`env/requirements_5070ti_final_2026-12-17.txt`](env/requirements_5070ti_final_2026-12-17.txt):
`CUDA_VISIBLE_DEVICES="" pytest code/event_ssm/tests -q` (CPU set; `-m gpu` for the GPU set on an idle GPU).
Expected on a fresh machine: everything passes except possibly `spikingssm_np/test_np_core.py::test_layer_matches_sequence_reference`
(an exact-equality check that is off by 1e-15).

### 4.2 Training data and artifacts
```bash
hf auth login                                                   # token from huggingface.co/settings/tokens
bash code/event_ssm/scripts/cloud/pull_dataset.sh               # Gen1 train + val -> data/gen1_raw/gen1 (78 GB)
# artifacts: AFTER 4.1 (the external/ clone needs an empty folder). Everything (17.8 GB):
hf download AngryGhostMan/thesis-ssm-event-cameras-artifacts --local-dir .
# ...or only what you need, e.g. the nine thesis checkpoints:
hf download AngryGhostMan/thesis-ssm-event-cameras-artifacts --local-dir . \
  --include "checkpoints/*" --include "results/stage14_cloud/ckpts/epoch=*" \
  --include "external/ssms_event_cameras/RVT/RVT/8zotrwjw/*" --include "external/ssms_event_cameras/RVT/RVT/a43jctgx/*" \
  --include "external/ssms_event_cameras/RVT/RVT/igk6myyb/*" --include "external/ssms_event_cameras/RVT/RVT/sx14rpo8/*" \
  --include "external/ssms_event_cameras/RVT/RVT/rnak3sms/*" --include "external/ssms_event_cameras/RVT/RVT/5ykgl80y/*" \
  --include "_handoff/*"
sha256sum -c --ignore-missing --quiet _handoff/MANIFEST.sha256 && echo "all downloaded files verified"
```

### 4.3 Gen1 test split (needed for every test evaluation)
The local test split was the `test/` folder of RVT's public preprocessed Gen1 archive (the same archive the HF
train/val copy came from):
```bash
cd ~/thesis-ssm-event-cameras/data/gen1_raw
wget https://download.ifi.uzh.ch/rpg/RVT/datasets/preprocessed/gen1.tar
tar -xf gen1.tar --wildcards '*/test/*'          # check the folder name with: tar -tf gen1.tar | head
# result must be data/gen1_raw/gen1/test/<470 recordings>
```
**Check it is the same data:** the EventSSM test evaluation must give **test/AP = 0.4622**
(`bash code/event_ssm/scripts/stage7_test_eval_local.sh`, checkpoint `8zotrwjw` best, see
[`docs/handoff/CHECKPOINTS.md`](docs/handoff/CHECKPOINTS.md)). The S5-RVT reproduction must give 0.4772.

### 4.4 Rate-change (Stage-9) test sets, only if redoing the true-rate study
1. Download the raw Gen1 test archives `test_a.7z` and `test_b.7z` (~23 GB each) from Prophesee's Gen1 page:
   https://www.prophesee.ai/2020/01/24/prophesee-gen1-automotive-detection-dataset/ and put them in `data/`.
2. `bash code/event_ssm/scripts/stage9_prep_test.sh` (unpack, convert `.dat` → `.dat.h5`), then
   `bash code/event_ssm/scripts/stage9_render_truerate.sh` (2× and 10× sets, ~65 GB).
3. Check: the dt = 50 ms rebuild must give EventSSM test/AP = 0.4620 (see [`docs/patches/README.md`](docs/patches/README.md)).

This route also rebuilds the normal test split if the UZH server is gone for good: run the RVT preprocessor
(`external/ssms_event_cameras/RVT/scripts/genx/preprocess_dataset.py`, patched) with the standard 50 ms config.

### 4.5 Running things
Launchers are in `code/event_ssm/scripts/`. They find the repo from their own location, so any clone path works:

| Task | Command |
|---|---|
| EventSSM test eval | `bash code/event_ssm/scripts/stage7_test_eval_local.sh` |
| PureSSM test eval | `bash code/event_ssm/scripts/stage14_puressm_test_eval_local.sh` |
| SpikingSSM test eval | `bash code/event_ssm/scripts/stage21_spikingssm_test_eval_local.sh <ckpt>` (reads the arm from the checkpoint) |
| S5-RVT test eval | `bash code/event_ssm/scripts/stage8_baseline_eval_local.sh` |
| Train a spiking arm | `ARM=graded STAGES=2,3,4 BUDGET=100k bash code/event_ssm/scripts/stage20_full_local.sh` |
| Resume after an interruption | [`docs/runbooks/Stage20_resume_after_interrupt.md`](docs/runbooks/Stage20_resume_after_interrupt.md) |
| Speed/energy benchmark | `bash code/event_ssm/scripts/stage10_run_local.sh --smoke`, then without `--smoke` (needs an idle GPU; [checklist](code/event_ssm/scripts/STAGE10_RUN_CHECKLIST.md)) |

The recipe used for every own model: batch 4, bf16-mixed, OneCycle, 400k steps (≈ 27–30 h on one RTX 5090 / 5070 Ti),
4 data workers. Train inside `tmux`, so a closed SSH session does not kill the run. W&B runs offline unless you
`wandb login`.

## 5. The Hugging Face artifacts repo

`AngryGhostMan/thesis-ssm-event-cameras-artifacts` (private) holds every file the project needs that git does not.
Each file sits at its path **relative to this repo's root**, so `hf download … --local-dir <repo root>` puts it back
where the scripts expect it.

| Path in the HF repo | What |
|---|---|
| `checkpoints/` | published S5-RVT (`gen1_base.ckpt`) and RVT-B ConvLSTM (`rvt-b-gen1.ckpt`) checkpoints |
| `external/ssms_event_cameras/RVT/RVT/<run>/checkpoints/` | all 41 checkpoints trained on the workstation |
| `results/stage13_cloud/ckpts/`, `results/stage14_cloud/ckpts/` | PureSSM checkpoints trained on the rented RTX 5090 |
| `external/ssms_event_cameras/RVT/wandb/offline-run-*` | W&B offline logs of every local run (validation curves; `wandb sync <dir>` uploads one) |
| `external/ssms_event_cameras/RVT/outputs/`, `evaluation_history.txt` | Hydra output folders of the evaluations |
| `results/**` (`*.log`, `*.mp4`, `*.npy`, `*.pkl`, `bench_clip.pt`) | console logs, detection videos, ERF maps, bootstrap captures, the fixed benchmark input clip |
| `code/event_ssm/proofs/out/*.mp4` | event-stream proof videos |
| `thesis/references/` | PDFs of the cited papers (private: copyrighted) |
| `.claude/`, `.superpowers/`, `PLAN_FIXES_FOR_CLAUDE.md`, `_claude_home/memory/` | Claude Code settings, skills, plans and memory notes |
| `_handoff/MANIFEST.sha256`, `_handoff/CHECKPOINTS.md` | SHA-256 of every file in the repo; the checkpoint map |

It was made with `code/event_ssm/scripts/handoff/upload_artifacts_hf.sh` (`stage` → `upload` → `verify`; the verify
step compares every remote file with the local one by size and hash).

## 6. Before the old PC is sold (checklist)

- [x] `bash code/event_ssm/scripts/handoff/upload_artifacts_hf.sh verify` prints `OK`. Done 2026-12-17 14:04:
      3,329 files, 17.84 GB, private; every file compared with the local copy by hash (208 by LFS sha256,
      3,121 by git blob sha1).
- [x] Download recipe tested on the workstation 2026-12-17 (fresh folder): the §3 downloads (bootstrap captures,
      memory notes) arrive and pass `sha256sum -c --ignore-missing _handoff/MANIFEST.sha256`; repeated `--include`
      flags work; every §4.2 pattern matches files on the Hub (2 published + 7 trained checkpoint folders).
- [ ] `git status` is clean and `git log origin/main..HEAD` prints nothing (everything pushed).
- [ ] On the Mac: clone, download one checkpoint, and `sha256sum -c --ignore-missing _handoff/MANIFEST.sha256` passes.
- [ ] Anything personal outside this repo is copied off (this list only covers the project).
- [ ] Log out and revoke tokens: `hf auth logout`, `gh auth logout`, remove `~/.netrc` (W&B), `~/.git-credentials`
      and `~/.ssh/`. Revoke the tokens on huggingface.co, github.com and wandb.ai.
- [ ] Wipe the disk (reinstall the OS, or erase the drive).

## 7. Known gaps

- The Gen1 test split, the raw Prophesee test archives and the Stage-9 renders are not in our storage (§4.3–4.4).
- Four commits from 2026-06-06 (`4a310fa`, `cda67f6`, `7b016fd`, `3a93a61`) carry an AI co-author trailer.
  They were left as they are, because rewriting published history needs a force-push.
- `data/gen1_smoke/` and `data/gen1_subset10/` were folders of links into the local dataset. Rebuild them with
  `code/event_ssm/integration/make_smoke_dataset.py` and `make_train_subset.py` once the dataset is in place.
