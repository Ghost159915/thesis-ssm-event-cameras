# Checkpoint map

Every model checkpoint of the project (48 files, ~9.6 GB). None is in git: all are in the private Hugging Face repo
`AngryGhostMan/thesis-ssm-event-cameras-artifacts` under the **same path** as below (see `HANDOFF.md`).
Model type and spiking arm were read from the weights themselves on 2026-12-17, not from the file names.
Check a download with `sha256sum -c --ignore-missing docs/handoff/checkpoints.sha256` from the repo root.

## The nine checkpoints behind the thesis results

These are the exact files listed in the checkpoint table of Appendix B of the submitted report (`tab:ckpts`); their SHA-256 prefixes match it.

| Model in the thesis | File | Step | SHA-256 (first 16) |
|---|---|---|---|
| S5-RVT | `checkpoints/gen1_base.ckpt` | 3750 | `58396f15b6c6081c` |
| ConvLSTM (RVT-B) | `checkpoints/rvt-b-gen1.ckpt` | 330000 | `24ca76af9fc417ec` |
| EventSSM 400k | `external/ssms_event_cameras/RVT/RVT/8zotrwjw/checkpoints/epoch=003-step=320000-val_AP=0.46.ckpt` | 320000 | `e94a36c2157bfea0` |
| PureSSM 400k | `results/stage14_cloud/ckpts/epoch=002-step=310000-val_AP=0.48.ckpt` | 310000 | `a07c108b430d288a` |
| SpikingSSM graded 400k | `external/ssms_event_cameras/RVT/RVT/a43jctgx/checkpoints/epoch=006-step=350000-val_AP=0.47.ckpt` | 350000 | `48002509ee12cbe6` |
| PureSSM 100k | `external/ssms_event_cameras/RVT/RVT/igk6myyb/checkpoints/last_epoch=002-step=100000.ckpt` | 100000 | `24c5a6083cb3df3a` |
| SpikingSSM analog 100k | `external/ssms_event_cameras/RVT/RVT/sx14rpo8/checkpoints/last_epoch=002-step=100000.ckpt` | 100000 | `76efec6fbf6ebf57` |
| SpikingSSM graded 100k | `external/ssms_event_cameras/RVT/RVT/rnak3sms/checkpoints/last_epoch=000-step=100000.ckpt` | 100000 | `44de83533cff07f7` |
| SpikingSSM spike 100k | `external/ssms_event_cameras/RVT/RVT/5ykgl80y/checkpoints/last_epoch=002-step=100000.ckpt` | 100000 | `dad067cda73f766a` |

The two published checkpoints were downloaded from UZH (`gen1_base.ckpt` from https://download.ifi.uzh.ch/rpg/CVPR24_Zubic/gen1_base.ckpt, `rvt-b-gen1.ckpt` from https://download.ifi.uzh.ch/rpg/RVT/checkpoints/gen1/rvt-b.ckpt). That server timed out on 2026-12-17, so the copies in the HF repo are the safe ones.

## All checkpoints

Lightning writes two files per run: the best one (`epoch=…-val_AP=….ckpt`) and `last_….ckpt`. Both hold the full training state, so either can resume a run. Run ids (`8zotrwjw`, …) are W&B run ids; the matching offline logs are in `external/ssms_event_cameras/RVT/wandb/offline-run-*-<id>/`.

| Run | What it is | Model read from weights | Step | val AP | File | MB |
|---|---|---|---|---|---|---|
| published | S5-RVT baseline, published by Zubić et al. (CVPR 2024) | S5-RVT (published) | 3750 |  | `gen1_base.ckpt` ★ | 209 |
| published | RVT-B ConvLSTM, published by Gehrig & Scaramuzza (CVPR 2023) | RVT-B ConvLSTM (published) | 330000 |  | `rvt-b-gen1.ckpt` ★ | 213 |
| 05zt0wjw | EventSSM smoke run, 2k | EventSSM | 2000 | 0.14 | `epoch=000-step=2000-val_AP=0.14.ckpt` | 220 |
| 05zt0wjw | EventSSM smoke run, 2k | EventSSM | 2000 |  | `last_epoch=000-step=2000.ckpt` | 220 |
| 3spxvoux | EventSSM 100k mid-run (Stage 7, June 2026) | EventSSM | 100000 | 0.44 | `epoch=001-step=100000-val_AP=0.44.ckpt` | 220 |
| 3spxvoux | EventSSM 100k mid-run (Stage 7, June 2026) | EventSSM | 100000 |  | `last_epoch=001-step=100000.ckpt` | 220 |
| 5d1y0skm | SpikingSSM graded 100k, first segment (0→40k, interrupted) | SpikingSSM graded_s234 | 40000 | 0.35 | `epoch=000-step=40000-val_AP=0.35.ckpt` | 188 |
| 5d1y0skm | SpikingSSM graded 100k, first segment (0→40k, interrupted) | SpikingSSM graded_s234 | 40000 |  | `last_epoch=000-step=40000.ckpt` | 188 |
| 5ykgl80y | SpikingSSM spike 100k ladder run | SpikingSSM spike_s234 | 100000 | 0.42 | `epoch=002-step=100000-val_AP=0.42.ckpt` | 188 |
| 5ykgl80y | SpikingSSM spike 100k ladder run | SpikingSSM spike_s234 | 100000 |  | `last_epoch=002-step=100000.ckpt` ★ | 188 |
| 8zotrwjw | EventSSM 400k full run (Stage 7, local 5070 Ti) | EventSSM | 320000 | 0.46 | `epoch=003-step=320000-val_AP=0.46.ckpt` ★ | 220 |
| 8zotrwjw | EventSSM 400k full run (Stage 7, local 5070 Ti) | EventSSM | 320000 |  | `last_epoch=003-step=320000.ckpt` | 220 |
| 94t9he3c | SpikingSSM graded 400k, segment 180k→348k (superseded by a43jctgx) | SpikingSSM graded_s234 | 340000 | 0.47 | `epoch=006-step=340000-val_AP=0.47.ckpt` | 188 |
| 94t9he3c | SpikingSSM graded 400k, segment 180k→348k (superseded by a43jctgx) | SpikingSSM graded_s234 | 340000 |  | `last_epoch=006-step=340000.ckpt` | 188 |
| 9nv28r8a | EventSSM smoke run, 2k | EventSSM | 2000 | 0.15 | `epoch=000-step=2000-val_AP=0.15.ckpt` | 220 |
| 9nv28r8a | EventSSM smoke run, 2k | EventSSM | 2000 |  | `last_epoch=000-step=2000.ckpt` | 220 |
| a43jctgx | SpikingSSM graded 400k, last segment 340k→400k (best 350k) | SpikingSSM graded_s234 | 350000 | 0.47 | `epoch=006-step=350000-val_AP=0.47.ckpt` ★ | 188 |
| a43jctgx | SpikingSSM graded 400k, last segment 340k→400k (best 350k) | SpikingSSM graded_s234 | 350000 |  | `last_epoch=006-step=350000.ckpt` | 188 |
| ax1lj36q | Stage-19 25k pilot, spike, stage 4 only | SpikingSSM spike_s4 | 25000 | 0.34 | `epoch=000-step=25000-val_AP=0.34.ckpt` | 188 |
| ax1lj36q | Stage-19 25k pilot, spike, stage 4 only | SpikingSSM spike_s4 | 25000 |  | `last_epoch=000-step=25000.ckpt` | 188 |
| f97atje0 | Stage-19 25k pilot, spike, stages 2-4 | SpikingSSM spike_s234 | 25000 | 0.31 | `epoch=000-step=25000-val_AP=0.31.ckpt` | 188 |
| f97atje0 | Stage-19 25k pilot, spike, stages 2-4 | SpikingSSM spike_s234 | 25000 |  | `last_epoch=000-step=25000.ckpt` | 188 |
| igk6myyb | PureSSM 100k anchor for the ladder | PureSSM | 100000 | 0.44 | `epoch=002-step=100000-val_AP=0.44.ckpt` | 188 |
| igk6myyb | PureSSM 100k anchor for the ladder | PureSSM | 100000 |  | `last_epoch=002-step=100000.ckpt` ★ | 188 |
| js9sthxu | Stage-19 25k pilot, graded, stage 4 only | SpikingSSM graded_s4 | 25000 | 0.34 | `epoch=000-step=25000-val_AP=0.34.ckpt` | 188 |
| js9sthxu | Stage-19 25k pilot, graded, stage 4 only | SpikingSSM graded_s4 | 25000 |  | `last_epoch=000-step=25000.ckpt` | 188 |
| r4mtxmic | Stage-19 25k pilot, graded, stages 2-4 | SpikingSSM graded_s234 | 25000 | 0.34 | `epoch=000-step=25000-val_AP=0.34.ckpt` | 188 |
| r4mtxmic | Stage-19 25k pilot, graded, stages 2-4 | SpikingSSM graded_s234 | 25000 |  | `last_epoch=000-step=25000.ckpt` | 188 |
| rnak3sms | SpikingSSM graded 100k ladder run, final segment (80k→100k) | SpikingSSM graded_s234 | 100000 | 0.42 | `epoch=000-step=100000-val_AP=0.42.ckpt` | 188 |
| rnak3sms | SpikingSSM graded 100k ladder run, final segment (80k→100k) | SpikingSSM graded_s234 | 100000 |  | `last_epoch=000-step=100000.ckpt` ★ | 188 |
| sx14rpo8 | SpikingSSM analog 100k ladder run, final segment (50k→100k) | SpikingSSM analog_s234 | 100000 | 0.44 | `epoch=002-step=100000-val_AP=0.44.ckpt` | 188 |
| sx14rpo8 | SpikingSSM analog 100k ladder run, final segment (50k→100k) | SpikingSSM analog_s234 | 100000 |  | `last_epoch=002-step=100000.ckpt` ★ | 188 |
| t5ig6wzs | Stage-19 25k pilot, analog, stages 2-4 | SpikingSSM analog_s234 | 25000 | 0.35 | `epoch=000-step=25000-val_AP=0.35.ckpt` | 188 |
| t5ig6wzs | Stage-19 25k pilot, analog, stages 2-4 | SpikingSSM analog_s234 | 25000 |  | `last_epoch=000-step=25000.ckpt` | 188 |
| uqhexctz | SpikingSSM graded 100k, second segment (40k→80k, interrupted) | SpikingSSM graded_s234 | 80000 | 0.42 | `epoch=000-step=80000-val_AP=0.42.ckpt` | 188 |
| uqhexctz | SpikingSSM graded 100k, second segment (40k→80k, interrupted) | SpikingSSM graded_s234 | 80000 |  | `last_epoch=000-step=80000.ckpt` | 188 |
| ww0gnssv | EventSSM short run, 20k (Stage 6) | EventSSM | 20000 | 0.33 | `epoch=000-step=20000-val_AP=0.33.ckpt` | 220 |
| ww0gnssv | EventSSM short run, 20k (Stage 6) | EventSSM | 20000 |  | `last_epoch=000-step=20000.ckpt` | 220 |
| x3nh6fb0 | SpikingSSM graded 400k, segment 0→180k (superseded) | SpikingSSM graded_s234 | 180000 | 0.46 | `epoch=003-step=180000-val_AP=0.46.ckpt` | 188 |
| x3nh6fb0 | SpikingSSM graded 400k, segment 0→180k (superseded) | SpikingSSM graded_s234 | 180000 |  | `last_epoch=003-step=180000.ckpt` | 188 |
| xj49ukqe | EventSSM smoke run, 2k | EventSSM | 2000 | 0.12 | `epoch=000-step=2000-val_AP=0.12.ckpt` | 220 |
| yeddueoq | SpikingSSM analog 100k, first segment (0→50k, interrupted) | SpikingSSM analog_s234 | 50000 | 0.38 | `epoch=001-step=50000-val_AP=0.38.ckpt` | 188 |
| yeddueoq | SpikingSSM analog 100k, first segment (0→50k, interrupted) | SpikingSSM analog_s234 | 50000 |  | `last_epoch=001-step=50000.ckpt` | 188 |
| stage13_cloud | PureSSM 25k cloud sanity run (Stage 13) | PureSSM | 25000 | 0.35 | `epoch=000-step=25000-val_AP=0.35.ckpt` | 188 |
| stage13_cloud | PureSSM 25k cloud sanity run (Stage 13) | PureSSM | 5000 | 0.15 | `epoch=000-step=5000-val_AP=0.15.ckpt` | 188 |
| stage13_cloud | PureSSM 25k cloud sanity run (Stage 13) | PureSSM | 25000 |  | `last_epoch=000-step=25000.ckpt` | 188 |
| stage14_cloud | PureSSM 400k full run (Stage 14, rented RTX 5090, W&B run honest-violet-3) | PureSSM | 310000 | 0.48 | `epoch=002-step=310000-val_AP=0.48.ckpt` ★ | 188 |
| stage14_cloud | PureSSM 400k full run (Stage 14, rented RTX 5090, W&B run honest-violet-3) | PureSSM | 310000 |  | `last_epoch=002-step=310000.ckpt` | 188 |

★ = one of the nine thesis checkpoints above. Full paths and SHA-256: `docs/handoff/checkpoints.sha256`.

Run histories of the interrupted runs: `docs/notes/Stage20_fullrun_notes.md` §3.2–3.6.
