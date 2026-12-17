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
| Gen1 test split (what every test eval reads) | **not backed up**: rebuilt from Prophesee's archives by one script (decision 2026-12-17); file hashes of the thesis copy in `docs/handoff/` | 20 GB | §4.3 |
| Raw Prophesee Gen1 test archives `test_a.7z`, `test_b.7z` | **not backed up**: Prophesee's Gen1 page (free form); SHA-256 in `docs/handoff/gen1_test_sources.sha256` | 41 GB | §4.3 |
| Stage-9 true-rate test sets (`data/gen1_stage9/`) | **not backed up**: rebuilt by script | 130 GB | §4.4 |
| S5-RVT / RVT reference code (`external/ssms_event_cameras/`) | upstream GitHub `uzh-rpg/ssms_event_cameras` at commit `7c871b5` + our patches in [`docs/patches/`](docs/patches/) | small | `setup_env_5090.sh` does it (§4.1) |
| PureSSM 400k training curves (the one online run, `honest-violet-3`) | Weights & Biases cloud, project `RVT` | – | wandb.ai (all other runs are offline runs inside the HF artifacts repo) |
| Python environment | [`env/`](env/): `requirements_5070ti_final_2026-12-17.txt` (final `pip freeze`), `events_signals_conda_export_2026-12-17.yml`, older locks | – | `setup_env_5090.sh` builds it |
| Knowledge graph `graphify-out/` | not kept (regenerated) | – | `graphify update .` |

Why the test data is not backed up: the free Hugging Face tier allows 100 GB of private storage and the train/val
dataset already uses ~78 GB (decision 2026-12-17). The UZH download server (`download.ifi.uzh.ch`) did not answer on
2026-12-17, so **the chosen route is to rebuild the test split from Prophesee's raw archives**
(`code/event_ssm/scripts/rebuild_gen1_test_from_prophesee.sh`, §4.3). The rebuild matches the thesis's test data to
within about 0.0002 AP; §4.3 lists exactly how it differs and which thesis numbers came from which copy. The
Prophesee download page was live on 2026-12-17 (behind a free sign-up form).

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
  (Python with numpy, pandas, matplotlib). Tested 2026-12-17 in a fresh clone: 11 of 12 run from git alone and
  give the committed PNGs unchanged. `fig_robustness.py` also reads the Stage-9 evaluation logs (in the HF repo):
  `hf download AngryGhostMan/thesis-ssm-event-cameras-artifacts --local-dir . --include "results/stage9/*" --include "results/stage9_rvt_lstm/*"`.
  The report itself builds from a fresh clone with no other files (text identical to the submitted PDF).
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

### 4.3 Gen1 test split (needed for every test evaluation): rebuild it from Prophesee's archives
**Decision (2026-12-17):** the test split is rebuilt from Prophesee's raw test archives. The UZH copy the thesis
numbers were measured on (the `test/` folder of RVT's preprocessed `gen1.tar`) was not backed up, and the UZH server
(`download.ifi.uzh.ch`) did not answer on 2026-12-17. Every test-eval launcher reads `data/gen1_raw/gen1/test/`.
The rebuild puts the data in `data/gen1_stage9/preproc/test/` and links it there.

1. **Download** `test_a.7z` and `test_b.7z` (~23 + ~20 GB; only the test archives are needed) from Prophesee's Gen1
   page, https://www.prophesee.ai/2020/01/24/prophesee-gen1-automotive-detection-dataset/ (button "Download":
   a free sign-up form, then download links). Put both files in `data/`. Prophesee also distributed the dataset
   as a torrent (`Gen1Prophesee.torrent`, see the Tonic library's `Gen1AutomotiveDetection` docs) if the form
   stops working.
2. **Rebuild** (CPU only, ~2–5 h, ~250 GB free disk at the peak; run in `tmux`; resumable):
   ```bash
   bash code/event_ssm/scripts/rebuild_gen1_test_from_prophesee.sh
   ```
   Steps: checks the archive hashes against [`docs/handoff/gen1_test_sources.sha256`](docs/handoff/gen1_test_sources.sha256)
   → extracts and converts `.dat` → `.dat.h5` (`stage9_prep_test.sh`) → checks the 470 label files against
   [`docs/handoff/gen1_test_prophesee_bbox.sha256`](docs/handoff/gen1_test_prophesee_bbox.sha256) → renders the
   standard representation (50 ms window and stride, 10 bins, RVT `preprocess_dataset.py` with
   `docs/patches/preprocess_full_stage9.patch`, which `setup_env_5090.sh` applies) → links
   `data/gen1_raw/gen1/test` → counts 469 recordings. Afterwards the `.dat` files (and the archives) can be deleted.
3. **Check:** `bash code/event_ssm/scripts/stage7_test_eval_local.sh` (EventSSM, checkpoint `8zotrwjw` best, see
   [`docs/handoff/CHECKPOINTS.md`](docs/handoff/CHECKPOINTS.md)) must give **test/AP = 0.4620**, and
   `stage8_baseline_eval_local.sh` (S5-RVT) **0.4769** (PureSSM: 0.4645). These numbers were measured on exactly
   this rebuild in July 2026 (Stage 9; `results/stage9/truerate_table.csv`).

**How the rebuild differs from the UZH copy** (measured: full test set in Stage 9, sample recordings compared
array by array on 2026-12-17). The cause is the version of RVT's preprocessor, not the data: the events and labels
are the same.
- 469 instead of 470 recordings: the preprocessor skips `17-04-11_15-13-23_122500000_182500000` on purpose
  (`dirs_to_ignore`: its only box, one car, is removed by the Gen1 label filter). The UZH copy keeps it.
- The frame grid starts one frame later and every window ends 1 µs earlier (99 999 µs instead of 100 000 µs):
  1191 instead of 1192 frames per 60-s recording. After the one-frame offset ≈ 99 % of the frames are identical
  (1177 of 1191 in the sample); the rest differ by the events that lie exactly on a window boundary.
- The first label frame of every recording is dropped (119 instead of 120 in the sample).
- `timestamps_us.npy` is 1-D (window end) instead of 2-D (start, end). Training and evaluation do not read it.
- Shifting the events by +1 µs does not remove the difference (tested): matching the UZH copy exactly would need
  changes to the preprocessor itself.
- **Net effect: about 0.0002 AP** (EventSSM 0.4620 rebuilt vs 0.4622 UZH; S5-RVT 0.4769 vs 0.4772).

**Which thesis numbers came from which test data:**
- **UZH copy:** every result in the accuracy chapter: `tab:accuracy` (S5-RVT 47.72, EventSSM 46.22, PureSSM 46.43,
  graded 46.24), per-size AP, bootstrap intervals, the 100k spiking ladder, threshold sweeps; also the ConvLSTM's
  normal-rate value (47.14) and the spiking models' normal-rate values used for their retention.
- **Rebuilt from Prophesee:** all 2× and 10× results (`tab:regime2`, the spiking rate-change figure), the
  window-length test (Appendix E, `tab:regime1`), and the normal-rate row of the rate-change tables for S5-RVT,
  EventSSM and PureSSM (47.69 / 46.20 / 46.45, measured on the July 2026 rebuild).

A rebuilt test split therefore reproduces the rate-change study exactly and the accuracy-chapter numbers to within
about 0.0002 AP. For a journal paper, either quote the accuracy numbers as measured on the UZH copy, or re-run the
1× evaluations on the rebuild and say so. The bootstrap intervals can be recomputed without any test data: the
captured predictions are in the HF artifacts repo (`results/stage21_bootstrap/captures/`).

**If the UZH server comes back,** the exact thesis data is the `test/` folder of
`https://download.ifi.uzh.ch/rpg/RVT/datasets/preprocessed/gen1.tar` (`tar -xf gen1.tar --wildcards '*/test/*'`).
[`docs/handoff/gen1_test_uzh.sha256`](docs/handoff/gen1_test_uzh.sha256) holds the SHA-256 of all 2350 files of the
copy used for the thesis: run `cd data/gen1_raw/gen1 && sha256sum -c --quiet ../../../docs/handoff/gen1_test_uzh.sha256`.
Then EventSSM must give 0.4622 and S5-RVT 0.4772.

### 4.4 Rate-change (Stage-9) test sets, only if redoing the rate-change study
After step 2 of §4.3 the raw `.dat.h5` files are in `data/gen1_stage9/raw/`. Then:
`bash code/event_ssm/scripts/stage9_render_truerate.sh` (true 2× and 10× sets, ~65 GB, into
`data/gen1_stage9/preproc_tr/`) and `bash code/event_ssm/scripts/stage9_truerate_sweep.sh` (the evaluations).
The window-length test (Appendix E) renders other windows with the configs in `docs/patches/extraction_configs/`
(see [`docs/patches/README.md`](docs/patches/README.md)).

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
| `external/ssms_event_cameras/{RVT/validation_logs,validation_logs,outputs}/`, `.../RVT/models/s5/` | Lightning `metrics.csv` of the evaluations, Hydra dirs, and an unused copy of the S5 code (not in upstream history) |
| `_desktop_copies/` | two draft builds of the report (12 and 19 Nov 2026) that were on the workstation's Desktop |
| `.claude/`, `.superpowers/`, `PLAN_FIXES_FOR_CLAUDE.md`, `_claude_home/memory/` | Claude Code settings, skills, plans and memory notes |
| `_handoff/MANIFEST.sha256`, `_handoff/CHECKPOINTS.md` | SHA-256 of every file in the repo; the checkpoint map |

It was made with `code/event_ssm/scripts/handoff/upload_artifacts_hf.sh` (`stage` → `upload` → `verify`; the verify
step compares every remote file with the local one by size and hash).

## 6. Before the old PC is sold (checklist)

- [x] `bash code/event_ssm/scripts/handoff/upload_artifacts_hf.sh verify` prints `OK`. Done 2026-12-17 14:04
      (3,329 files), again at 14:29 after the final audit added the leftovers: **3,425 files, 17.85 GB**, private;
      every file compared with the local copy by hash.
- [x] Final audit 2026-12-17: every git-ignored file outside `data/` is either on the Hub or a LaTeX build file
      (plus `checkpoints/gen1_base/archive/`, the unpacked inside of `gen1_base.ckpt`, checked identical); the
      changes inside `external/` are exactly `docs/patches/`; the report builds from a fresh clone; all figure
      scripts run (§3); the train/val dataset repo is private and complete (1,458 + 429 recordings); the test
      split has a tested rebuild route (§4.3).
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

- The Gen1 test split, the raw Prophesee test archives and the Stage-9 renders are not in our storage. §4.3 rebuilds
  them from Prophesee's archives; while the UZH server is down, Prophesee's sign-up form (or their torrent) is the
  only source of the test data.
- `rebuild_gen1_test_from_prophesee.sh` (written 2026-12-17) has not yet run end to end. Its parts have:
  `stage9_prep_test.sh` (extract + convert, all 470 recordings, 2026-11-10); the 50 ms rebuild (July 2026,
  EventSSM 0.4620); and the script's own render step on three sample recordings (2026-12-17: the skipped recording
  skipped, output compared with the UZH copy as described in §4.3). On first use, check the result with
  `stage7_test_eval_local.sh` (0.4620) before trusting it.
- Four commits from 2026-06-06 (`4a310fa`, `cda67f6`, `7b016fd`, `3a93a61`) carry an AI co-author trailer.
  They were left as they are, because rewriting published history needs a force-push.
- `data/gen1_smoke/` and `data/gen1_subset10/` were folders of links into the local dataset. Rebuild them with
  `code/event_ssm/integration/make_smoke_dataset.py` and `make_train_subset.py` once the dataset is in place.
