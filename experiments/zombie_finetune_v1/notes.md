# Zombie detector fine-tune annotation — v1

Date: 2026-11-22

First Train/Val annotation batch for the Mob Radar YOLO26 Nano fine-tune.

```text
images:        40
positive:      27
negative:      13
boxes:         27
train:         32 (23 positive / 9 negative)
val:            8 (4 positive / 4 negative)
```

The split is by episode:

```text
train seeds: 2000, 2002, 2003, 2004, 2005, 2006, 3000, 3002
val seeds:   2001, 3001
```

Annotation was done in CVAT with one class (`0: zombie`). One duplicate auto box
on `seed_2005_step_00090` was removed; no tracks remain. All negative frames
were reviewed as true background frames.

YOLO label files are committed under `labels/train/` and `labels/val/`.
Images were copied to the GPU host for training.

## Fine-tune v1

A 20-epoch single-class fine-tune from `mob_radar_best.pt` completed. The
5-class Zombie head was remapped to the 1-class head (708/708 items
transferred). Fine-tuned `best.pt` SHA256:

```text
23cdd80a89e7a4d33e217dea315833212af1dbb80c66d294f50449b13eb82b37
```

Pilot audit (80 images, not an independent test): recall improved from 56.4%
to 82.1%, FPR remained 0%.

An independent CVAT task `test_40` (40 new images, two jobs, 7 prelabels) is
complete and frozen: 24 positive / 16 negative, 24 boxes. Test labels are under
`test_labels/`; SHA256 is recorded in `test_task.json`.

Independent test results:

```text
mAP50:        0.644 -> 0.809
mAP50-95:     0.347 -> 0.341
Frame Recall: 12.5% -> 75.0%
FPR:          0% -> 0%
Face recall:  15% -> 85%
Random edge-positive recall: 0% -> 25%
```

## Closed-loop smoke v1

2M VPT + fine-tuned detector, `configs/env/zombie_stage1.yaml`, seeds 8000–8004:

```text
1-episode plumbing: 100 steps, detection at step 13, no errors
5-episode smoke:    3/5 wins, 2/5 deaths, 0 timeouts
                    model_detection_episode_rate = 1.0
                    mean_first_detection_step = 23.4
                    search/align/combat = 25.1% / 11.5% / 63.4%
                    total_reacquisitions = 102
```

High reacquisition count still needs analysis before the formal gate.
Artifacts: `closed_loop_smoke/`.

See `docs/mob-radar-finetune-v1.md`, `docs/closed-loop-search-smoke-v1.md`, and
`docs/annotation-status.md`.
