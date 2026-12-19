# Closed-loop Search Triage 20 Episodes

Date: 2026-12-19  
Config: `configs/env/zombie_stage1.yaml`  
Combat: 2M Flat PPO checkpoint  
Detector: fine-tuned Mob Radar `best.pt`  
Seeds: 9000–9019  
Max steps: 600  
Device: single RTX 4090 D, no Ray

## Result

```text
Episodes: 20
Wins: 12 / 20 = 60%
Deaths: 8 / 20 = 40%
Timeouts: 0
Stuck: 0
Detection episode rate: 20 / 20 = 100%
Mean first detection step: 30.55
Search step rate: 26.84%
Align step rate: 10.01%
Combat step rate: 63.15%
Total reacquisitions: 241 (mean 12.05, range 4–21)
Mean HP lost: 13.65
Mean reward: 4.434
Damage ratio: 1.048
```

All 20 episodes detected the Zombie and entered ALIGN/COMBAT. There were 12
wins and 8 deaths; no episode timed out or got stuck.

## Per-episode summary

| Seed | Outcome | Steps | First detection | Combat | Search | Align | Reacq |
|---:|---|---:|---:|---:|---:|---:|---:|
| 9000 | success | 255 | 5 | 192 | 15 | 48 | 15 |
| 9001 | death | 296 | 21 | 114 | 149 | 33 | 14 |
| 9002 | death | 293 | 52 | 176 | 92 | 25 | 13 |
| 9003 | success | 263 | 27 | 178 | 67 | 18 | 17 |
| 9004 | success | 214 | 12 | 182 | 14 | 18 | 6 |
| 9005 | success | 308 | 36 | 202 | 66 | 40 | 15 |
| 9006 | death | 245 | 19 | 105 | 121 | 19 | 8 |
| 9007 | death | 189 | 21 | 84 | 88 | 17 | 16 |
| 9008 | success | 309 | 59 | 197 | 97 | 15 | 11 |
| 9009 | success | 229 | 52 | 156 | 57 | 16 | 10 |
| 9010 | success | 354 | 35 | 250 | 69 | 35 | 14 |
| 9011 | success | 289 | 23 | 215 | 57 | 17 | 9 |
| 9012 | death | 281 | 29 | 154 | 98 | 29 | 7 |
| 9013 | success | 248 | 12 | 181 | 28 | 39 | 21 |
| 9014 | death | 247 | 56 | 104 | 85 | 58 | 15 |
| 9015 | success | 269 | 24 | 231 | 25 | 13 | 4 |
| 9016 | success | 237 | 64 | 157 | 67 | 13 | 8 |
| 9017 | success | 277 | 28 | 188 | 65 | 24 | 11 |
| 9018 | death | 279 | 23 | 176 | 67 | 36 | 19 |
| 9019 | death | 242 | 13 | 120 | 102 | 20 | 8 |

## Interpretation

- The 60% win rate is not driven by one or two outlier seeds; wins are spread
  across the batch.
- Detection coverage is 100% in this small batch.
- No timeout/stuck episodes suggests the search state machine is not
  deadlocking.
- Reacquisition count is still substantial (mean 12 per episode), indicating
  detection/state flicker; this should be watched in the 3×50 gate.
- This is a triage result (20 seeds), not a Stage-1b gate claim.

## Next

The planned 3×50 independent evaluations were subsequently completed:
64.7% mean win (range 64–66%), 35.3% death, 0% timeout/stuck. See
`docs/closed-loop-stage1b-3x50.md`.

Artifacts:

```text
experiments/zombie_finetune_v1/closed_loop_triage_20ep/
```
