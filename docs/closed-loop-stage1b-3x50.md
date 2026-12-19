# Closed-loop Search Stage-1b 3×50 Evaluation

Date: 2026-12-19  
Config: `configs/env/zombie_stage1.yaml`  
Combat: 2M Flat PPO checkpoint  
Detector: fine-tuned Mob Radar `best.pt`  
Yaw sign: `1`  
Max steps: 600  
Device: single RTX 4090 D, no Ray

## Setup

Three independent evaluations were run, each with 50 seeds `0–49`:

```text
r1: seeds 0–49
r2: seeds 0–49
r3: seeds 0–49
```

Each episode uses the full closed-loop stack:

```text
2M Flat PPO
+ fine-tuned Mob Radar detector (imgsz=320)
+ ClosedLoopSearchController
+ VisualSearchPolicy
+ SearchTracePolicy
```

## Per-run results

| Run | Wins | Win rate | Death | Timeout | Stuck | Mean HP lost | TTK | Mean first detection | Search / Align / Combat | Reacq |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| r1 | 32/50 | 64% | 36% | 0% | 0% | 13.50 | 249.56 | 23.58 | 23.1% / 9.5% / 67.4% | 691 |
| r2 | 33/50 | 66% | 34% | 0% | 0% | 13.32 | 258.21 | 24.12 | 23.2% / 9.2% / 67.6% | 679 |
| r3 | 32/50 | 64% | 36% | 0% | 0% | 13.62 | 256.53 | 21.62 | 22.7% / 9.3% / 68.0% | 647 |
| **Mean** | **97/150** | **64.7%** | **35.3%** | **0%** | **0%** | **13.48** | **254.77** | **23.11** | **23.0% / 9.3% / 67.7%** | **672.3** |

## Aggregate ranges

```text
Win rate:             64.7% (range 64–66%)
Death rate:           35.3% (range 34–36%)
Timeout rate:          0%
Stuck rate:            0%
Detection episode rate: 100% in every run
Mean HP lost:          13.48 (range 13.32–13.62)
Mean HP lost on win:   11.01
Mean time-to-kill:     254.77 steps
Mean episode length:   266.73 steps
Mean reward:           5.214
Damage ratio:          1.269 (range 1.245–1.292)
Total reacquisitions:  672.3/run (about 13.45/episode)
```

## Comparison with the 2M random baseline

The 2M Flat PPO random 360° baseline (without closed-loop search) was:

```text
Win rate:  10% (3×50 range 6–14%)
Death rate: 56%
Mean HP lost: 14.93
```

The closed-loop system with the fine-tuned detector improves:

```text
Win rate:  10% -> 64.7%
Death rate: 56% -> 35.3%
HP lost:   14.93 -> 13.48
Timeout:   0% in all three runs
Detection episode rate: 100%
```

## Gate decision

Under the project Stage-1 gate requirement of **≥50% win rate over 3×50**:

> **Stage-1b closed-loop search gate is met** with the fine-tuned Mob Radar
> detector + 2M Flat PPO stack.

This does **not** mean pure Flat VPT + PPO solved random 360° search. The flat
PPO control remains at 10% random; the gain comes from the closed-loop detector
+ search controller wrapper.

## Caveats

- Reacquisition count remains high (mean about 13.45 per episode), indicating
  detection/state churn; it did not prevent the gate result but should be
  inspected before further scaling.
- This evaluation has trace/metric records but no video recordings.
- The 3×50 run uses one checkpoint and one fine-tuned detector; it is not a
  full ablation against all detector/search variants.
- Team should formally accept the Stage-1a/1b split and gate record before
  resuming HH1/HH2 behavior experiments.

## Artifacts

```text
experiments/zombie_finetune_v1/closed_loop_stage1b_3x50/
  summary.json
  r1/{metrics.json,search_summary.json,search_episodes.json,episodes.csv,run.log,config.yaml,policy.json}
  r2/...
  r3/...
```

Remote shared output:

```text
/eaas/default/groups/mine_/home/share/minecombat_results/zombie_finetune_v1/closed_loop_stage1b_3x50/
```
