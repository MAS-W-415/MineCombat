# Zombie Detector Annotation Status

Date: 2026-11-22  
Branch: `main`  
Scope: CVAT annotation for the first zombie-detector fine-tuning batch.  
No VPT, HH1, HH2, or detector training was run in this step.

## Result

The first Train/Val annotation batch is complete.

| Item | Value |
|---|---:|
| Total annotated images | 40 |
| Positive frames | 27 |
| Negative frames | 13 |
| Bounding boxes | 27 |
| Train images | 32 |
| Train positive / negative | 23 / 9 |
| Val images | 8 |
| Val positive / negative | 4 / 4 |

Label format:

```text
0 center_x center_y width height
```

Only class `0: zombie` is used. Negative frames have empty `.txt` files.

## Episode split

The split is by Episode, never by individual image.

```text
Train seeds:
  2000, 2002, 2003, 2004, 2005, 2006, 3000, 3002

Val seeds:
  2001, 3001
```

The split was chosen after annotation to keep positive examples in both
partitions. It differs from the initial draft split because the actual positive
counts per episode were not known until annotation was complete.

## CVAT workflow

Two CVAT tasks were used:

```text
trainval_calibration_10      10 images, completed
trainval_remaining_30        30 images, completed
  Job A: frame 0–14
  Job B: frame 15–29
```

The 10-image calibration task was a personal-workspace pilot. The 30-image
batch was created in the `MineCombat` organization/project. Both tasks are
completed.

## QA performed

- Removed one duplicate auto box on `seed_2005_step_00090`; the manual box
  remains.
- No tracks remain in the final annotations.
- The six Face empty frames were reviewed and are true negatives:
  `seed_2001_step_00090`, `seed_2003_step_00210`,
  `seed_2003_step_00240`, `seed_2006_step_00090`,
  `seed_2006_step_00210`, `seed_2006_step_00240`.
- The Random empty frames were reviewed and are true negatives.
- All 40 images have exactly one label file; negative label files are empty.
- `data.yaml` uses one class, `0: zombie`.
- `split_manifest.json` records seed, step, split, and box count for every image.

## Dataset staging

The assembled dataset was staged locally as:

```text
/tmp/opencode/zombie_finetune_v1/dataset/
  images/train/
  images/val/
  labels/train/
  labels/val/
  data.yaml
  summary.json
  split_manifest.json
```

A portable local archive with images and labels is also available at:

```text
/home/mas/desktop/MineCombat_zombie_finetune_v1_trainval.zip
```

The YOLO label text files are committed under
`experiments/zombie_finetune_v1/labels/`; PNG images are not committed.
The images and labels still need to be copied to the GPU host or shared storage
before training.

## Fine-tune v1

The staged dataset was copied to the GPU host and used for a 20-epoch
single-class fine-tune from `mob_radar_best.pt`.

```text
fine-tuned checkpoint SHA256:
23cdd80a89e7a4d33e217dea315833212af1dbb80c66d294f50449b13eb82b37

validation (8 images, 4 boxes):
precision 0.972, recall 0.500, mAP50 0.495, mAP50-95 0.371

pilot audit (80 images):
original recall 56.4% -> fine-tuned 82.1%, FPR 0%
```

The 80-image audit is **not** the independent Test set. Details:
`docs/mob-radar-finetune-v1.md`.

## Independent Test task

A separate CVAT task was created for 40 new images from unseen episodes:

```text
Task: test_40
Task ID: 2796389
Jobs: 4772812 (frame 0–19), 4772813 (frame 20–39)
Images: 40
Prelabels: 7
Status: completed
```

Final Test composition after annotation:

```text
Positive: 24
Negative: 16
Boxes:    24
Tracks:   0
```

The Face job has 20/20 positive frames. The Random job has 4/20 frames with
edge-visible Zombies; the other 16 are verified negatives. The Test labels were
exported and frozen under `experiments/zombie_finetune_v1/test_labels/`.

Test label SHA256:

```text
1deb727ce49b36bb11b3d809314ac869791bed67c192526a821b93bf69e063a7
```

## Independent Test result

The frozen 40-image Test set was evaluated with both models:

| Metric | Original | Fine-tuned |
|---|---:|---:|
| Precision | 0.802 | **0.947** |
| mAP50 | 0.644 | **0.809** |
| mAP50-95 | **0.347** | 0.341 |
| Frame Recall | 12.5% | **75.0%** |
| FPR | 0.0% | 0.0% |

Per-group frame recall:

```text
Face:  15.0% -> 85.0%
Random edge positives: 0.0% -> 25.0%
```

The fine-tune improves detection substantially, but the remaining misses are
mostly edge-visible Random targets. The Test set has 16 negatives, so the FPR
confidence interval is wide.

## Not done yet

- No closed-loop search smoke has been run with the fine-tuned checkpoint.
- No 360° search performance evaluation has been run.
- The remaining random/edge misses may need additional data or a larger test
  set before a final detector decision.

## Next

1. Decide whether the 85% Face / 25% edge-positive result is acceptable for a
   small closed-loop smoke.
2. If acceptable, run a limited random-spawn smoke using the fine-tuned
   checkpoint.
3. Do not report a full 360° win-rate improvement yet.

See `docs/cvat-annotation-guide.md` for the annotation procedure and
`docs/m3-mob-radar-zeroshot.md` for the zero-shot baseline.
