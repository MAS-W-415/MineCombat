# Closed-loop Search Smoke v1

Date: 2026-12-19  
Branch: `feat/closed-loop-search` on the GPU host  
Config: `configs/env/zombie_stage1.yaml`  
Yaw sign: `1`  
Device: single RTX 4090 D, no Ray

## Purpose

Run the real closed-loop search stack with:

```text
2M Flat PPO checkpoint
+ fine-tuned Mob Radar zombie detector
+ ClosedLoopSearchController
+ VisualSearchPolicy
+ SearchTracePolicy
```

This is a small smoke test, not a Stage-1b performance gate.

## Inputs

```text
Combat checkpoint:
flat_2m_mixed_angle30_4090d/checkpoints/20/model.ckpt
SHA256 d961b9889f1a2424569bebcaa2633589e17aa6fc229c5e3b6283c0e2aa924f79

Detector checkpoint:
zombie_finetune_v1/training/finetune_20ep/weights/best.pt
SHA256 23cdd80a89e7a4d33e217dea315833212af1dbb80c66d294f50449b13eb82b37

Config: configs/env/zombie_stage1.yaml
imgsz: 320
yaw_sign: 1
```

## Run 1: Plumbing smoke

```text
Episodes: 1
Seed:     8000
Max steps: 100
```

Result:

```text
outcome: timeout (expected at 100-step plumbing limit)
model_detection_episode_rate: 1.0
mean_first_detection_step: 13
search_step_rate: 0.14
align_step_rate: 0.11
combat_step_rate: 0.75
total_reacquisitions: 13
```

No crash, OOM, or path/model error.

Artifacts:

```text
experiments/zombie_finetune_v1/closed_loop_smoke/plumbing_1ep/
```

## Run 2: 5-episode random 360° smoke

```text
Episodes: 5
Seeds:    8000–8004
Max steps: 600
```

### Aggregate

```text
win_rate: 0.60 (3/5)
death_rate: 0.40 (2/5)
timeout_rate: 0.0
stuck_rate: 0.0
model_detection_episode_rate: 1.0
mean_first_detection_step: 23.4
search_step_rate: 0.2513
align_step_rate: 0.1149
combat_step_rate: 0.6338
total_reacquisitions: 102 (mean 20.4 per episode)
```

### Per episode

| Seed | Outcome | Steps | First detection | First combat | Search | Align | Combat | Reacquisitions |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 8000 | success | 311 | 13 | 14 | 40 | 51 | 220 | 28 |
| 8001 | success | 337 | 28 | 28 | 74 | 37 | 226 | 24 |
| 8002 | death | 304 | 27 | 35 | 109 | 35 | 160 | 16 |
| 8003 | success | 269 | 28 | 36 | 100 | 27 | 142 | 10 |
| 8004 | death | 319 | 21 | 23 | 64 | 27 | 228 | 24 |

Artifacts:

```text
experiments/zombie_finetune_v1/closed_loop_smoke/random_5ep/
```

## Observations

1. Every episode detected the Zombie at least once.
2. All episodes entered `ALIGN` and `COMBAT`; no episode was stuck in
   `SEARCH`.
3. The smoke completed without OOM, traceback, Minecraft crash, or leftover
   engine process.
4. `reacquisitions` is high (102 total), meaning detection/state is still
   unstable across frames; this is the main thing to inspect before scaling.
5. All five episodes ended by combat/death, not timeout.
6. Three wins out of five is a positive engineering signal but is too small to
   compare against the 2M random baseline (10% at 3×50) or to claim Stage-1b.

## Decision

Proceed to a larger **triage** run (e.g. 20 seeds) before the formal 3×50 gate.
Inspect reacquisition behavior and whether the remaining edge-target misses
affect long episodes. Do not report a 360° win-rate improvement from this
5-episode smoke.

Follow-up: the 20-seed triage and formal 3×50 were completed; see
`docs/closed-loop-triage-20ep.md` and `docs/closed-loop-stage1b-3x50.md`.

No VPT/HH training was performed. No large 360° PPO evaluation was run.
