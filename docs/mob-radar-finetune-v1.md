# Mob Radar Zombie Detector Fine-tune v1

Date: 2026-11-27  
Base weights: `mob_radar_best.pt` (YOLO26 Nano, 5 classes)  
Fine-tuned weights: `zombie_finetune_v1/training/finetune_20ep/weights/best.pt`  
Fine-tuned SHA256: `23cdd80a89e7a4d33e217dea315833212af1dbb80c66d294f50449b13eb82b37`

## Data

```text
Train/Val images: 40
Positive frames:  27
Negative frames:  13
Boxes:            27
Train:            32 (23 positive / 9 negative)
Val:               8 (4 positive / 4 negative)
```

Split by episode:

```text
Train: 2000, 2002, 2003, 2004, 2005, 2006, 3000, 3002
Val:   2001, 3001
```

One duplicate auto box (`seed_2005_step_00090`) was removed. The final labels
have no tracks and all negative files are empty.

## Training

```text
epochs:        20
imgsz:         320
batch:          8
seed:          42
device:        RTX 4090 D, CUDA 0
training time: 0.005 h
```

The 5-class checkpoint was transferred to a single-class `zombie` head:

```text
Remapped 1/1 cls head rows from pretrained weights by class name
Transferred 708/708 items
```

## Validation

On the 8-image Val split (only 4 ground-truth boxes):

| Metric | Value |
|---|---:|
| Precision | 0.972 |
| Recall | 0.500 |
| mAP50 | 0.495 |
| mAP50-95 | 0.371 |

The Val set is too small for a reliable final metric; these numbers are only a
sanity check and early-stopping signal.

## Pilot comparison on the previous 80-image audit

The previous zero-shot audit set was re-used for a **pilot comparison only**.
It is not the independent test set. The fine-tuned model was trained on 40
different frames, but some audit frames share source episodes with training.

| Model | TP | FN | FP | TN | Frame Recall | FPR |
|---|---:|---:|---:|---:|---:|---:|
| Original Mob Radar | 22 | 17 | 0 | 41 | 56.4% | 0.0% |
| Fine-tuned v1 | **32** | **7** | 0 | 41 | **82.1%** | 0.0% |

Per group:

| Model | Face Recall | Random Recall |
|---|---:|---:|
| Original | 62.5% | 28.6% |
| Fine-tuned | **84.4%** | **71.4%** |

This is a strong pilot signal, but **not a final independent-test result**.

## Fine-tuned misses on the pilot audit

The remaining 7 misses:

```text
extra_seed_2007_step_00180.png
seed_2002_step_00110.png
seed_2006_step_00300.png
seed_2007_step_00220.png
seed_2009_step_00110.png
extra_seed_3000_step_00170.png
extra_seed_3008_step_00030.png
```

They are mostly extreme close-up, sunset-lit, or very small/edge targets.

## Independent Test Task

A separate CVAT task was created with 40 new images from unseen episodes:

```text
Task: test_40
Task ID: 2796389
Images: 40
Jobs: 2
  Job 4772812: frame 0–19
  Job 4772813: frame 20–39
Prelabels: 7
Status: completed and frozen

Final composition: 24 positive / 16 negative, 24 boxes
Labels SHA256:
1deb727ce49b36bb11b3d809314ac869791bed67c192526a821b93bf69e063a7
```

The Face job contains 20/20 positive frames. The Random job contains 4/20
edge-visible Zombies; the other 16 frames are verified negatives. The test task
is deliberately separate from Train/Val.

## Independent Test Results

Both models were evaluated on the same frozen 40-image test set at `imgsz=320`.

| Metric | Original Mob Radar | Fine-tuned v1 |
|---|---:|---:|
| Precision | 0.802 | **0.947** |
| Recall (mAP box recall) | 0.506 | **0.792** |
| mAP50 | 0.644 | **0.809** |
| mAP50-95 | **0.347** | 0.341 |
| Image-level Frame Recall | 12.5% | **75.0%** |
| Image-level FPR | 0.0% | 0.0% |

Per-group image-level recall:

| Group | Original | Fine-tuned |
|---|---:|---:|
| Face | 15.0% (3/20) | **85.0% (17/20)** |
| Random edge positives | 0.0% (0/4) | 25.0% (1/4) |
| Random negatives FPR | 0.0% (0/16) | 0.0% (0/16) |

Fine-tuned misses:

```text
face:   seed_6000_step_00060
        seed_6002_step_00080
        seed_6002_step_00090
random: seed_7001_step_00030
        seed_7001_step_00040
        seed_7001_step_00060
```

The fine-tune clearly improves frame recall and mAP50, but mAP50-95 is
essentially unchanged/slightly lower, and edge-visible random positives remain
weak. The test set has only 16 negatives, so the 0% FPR estimate has a wide
confidence interval.

## Decision

The fine-tuned detector is a strong improvement over the zero-shot baseline for
the main Face distribution, but **not yet a final detector**:

- Face image recall is 85%.
- Random edge-positive recall is only 25%.
- mAP50 improves from 0.644 to 0.809.
- mAP50-95 remains at ~0.34.

The next decision should be based on whether the closed-loop search can tolerate
the remaining edge-positive misses. A small closed-loop smoke is reasonable, but
do not claim a full 360° performance improvement yet.

A 5-episode closed-loop smoke, a 20-seed triage, and a formal 3×50 evaluation
were subsequently run. The formal 3×50 gave 64.7% mean win (range 64–66%),
35.3% death, 0% timeout/stuck, 100% detection episode rate, and high
reacquisition churn (~13.45/episode). See `docs/closed-loop-stage1b-3x50.md`.
This meets the closed-loop Stage-1b ≥50% win-rate gate; the pure Flat PPO
random baseline remains 10%.

No VPT, HH1, HH2, or large 360° PPO evaluation was run in this fine-tune step.
