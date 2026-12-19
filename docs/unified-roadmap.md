# Unified Roadmap

Date: 2026-11-02  
Status: active  
See `docs/glossary.md` for the `M`, `RQ`, and `HH` naming rules.

## One line, not two

Flat PPO and the hierarchical harness are one research program with a control
condition and an extension:

```text
VPT 1x
  |
  v
Flat VPT + PPO                 RQ1 / control condition
  |
  v
Stage-1 gate: >=50% win rate
  |
  v
HH1 Conditioned VPT            extension, warm-started from flat PPO
  |
  v
HH2 High-Level PPO             extension, RQ3
  |
  v
Skeleton -> Creeper -> Ender Dragon
```

- **Flat PPO is the control.** It must remain independently executable.
- **HH1/HH2 are extensions.** They are not a second mainline.
- The harness is evaluated only after the flat policy passes the stage-1 gate.
- Both share one environment, reward core, evaluation protocol, and checkpoint
  lineage.

## Shared core

Both lines use:

| Component | Location |
|---|---|
| Environment config with base + overlay | `configs/env/*.yaml`, `minecombat.envs.zombie_arena.load_config` |
| Combat stats and reward deltas | `minecombat.envs.callbacks.combat_reward` |
| Evaluation runner and metrics | `minecombat.eval`, canonical CLI `scripts/eval.py` |
| Policy loading and warm-start | `minecombat.policies.vpt`, `minecombat.train.generators` |
| Ray/W&B launcher | `minecombat.train.ppo`, `minecombat.train.high_level` |
| Common training preflight | `docs/training-common.md` |

A change to the shared core must be validated against both entry points, even if
only one line currently runs experiments. `scripts/eval_baseline.py` and
`scripts/eval_conditioned.py` remain as compatibility wrappers around the
canonical `scripts/eval.py`.

## Checkpoint lineage

```text
VPT 1x
  -> flat PPO best checkpoint
  -> HH1 conditioned checkpoint (warm start)
  -> HH2 high-level checkpoint
```

Do not restart from VPT for every reward/curriculum experiment. Use
`--init-checkpoint` for flat PPO and the HH1 checkpoint loader for harness
training.

## Experiment protocol

- One experiment issue per run.
- One owner per run.
- One GPU queue: no simultaneous long runs on the local GPU.
- Fixed evaluation task and seeds; **3×50-seed runs for any claim**, 20-seed
  screens are triage only. Minecraft mob AI is not reset between episodes, so
  repeated runs of the same checkpoint differ by up to ~14 points.
- Report: metrics JSON, per-episode CSV, checkpoint path, git commit, notes.
- PRs link the experiment issue and include the result, not only the code.

## Current status

| Item | Status |
|---|---|
| M0 environment | complete |
| M1 zombie arena | complete |
| M2 baselines | complete |
| RQ1 flat PPO | in progress; 2M: 90% easy, 64% ±30°, 62% combined, 10% random |
| Stage-1 gate | Stage-1a visible combat passed; Stage-1b closed-loop search gate met (64.7% over 3×50) |
| Closed-loop search engineering | camera calibration and 9-step VisualSearchPolicy integration accepted; 560-frame search dataset delivered; detector fine-tune v1 complete |
| Mob Radar zero-shot detector | YOLO26 Nano loads and integrates; 56.4% frame recall, 0% false positives on 80-image audit; case B, fine-tune needed |
| Zombie detector annotation | first Train/Val batch complete: 40 images, 27 positives, 13 negatives; Train 32 / Val 8 by episode; Test task created |
| Mob Radar fine-tune v1 | 20 epochs; independent test mAP50 0.809 vs 0.644; frame recall 75.0% vs 12.5%; FPR 0% |
| Independent detector test | `test_40` frozen: 40 images, 24 positive / 16 negative; Face recall 85%, random edge-positive recall 25% |
| Closed-loop search smoke | 5-episode fine-tuned detector + 2M VPT smoke: 3/5 wins, 100% detection, 23.4 first-detection mean; not a gate |
| Closed-loop Stage-1b 3×50 | 2M VPT + fine-tuned detector: 64.7% win (range 64–66%), 35.3% death, 0% timeout/stuck; gate met |
| Showcase demo v1 | Local hardware-rendered native 60 FPS capture: 3 representative wins with visible kill/death animation (1920×1080, 26.8 s) delivered to shared `demo_v1`; official stats unchanged |
| HH1 conditioned VPT | 10k engineering validation; tactics weak, 0% win |
| HH2 high-level PPO | L1 and targeted L2 data flow validated; multi-update stability and L3 pending |
| RQ2/RQ3 | not started |

## Immediate next steps

1. Freeze the 2M checkpoint as the best **visible-combat** flat policy; do not
   continue the same ±30° curriculum expecting random to improve.
2. For **Stage-1b search**, scan-at-reset was tested and rejected (0% win,
   54% timeouts). Choose between an explicit auto-face/split-gate definition
   and a relative-direction observation for HH. Do not run more random PPO
   without one of these. The closed-loop engineering chain is now accepted and
   the 560-frame search dataset is delivered. A third-party Mob Radar zero-shot
   detector was tested (56.4% frame recall at 320, 0% false positives); it is
   usable only as a fine-tuning initialization. The first Train/Val annotation
   batch is complete (40 images: 27 positive, 13 negative; 32 train / 8 val by
   episode). Fine-tune v1 is complete; on the pilot audit set recall improved
   from 56.4% to 82.1% with 0% false positives, but this audit is not an
   independent test. `test_40` is annotated and frozen (40 images,
   24 positive / 16 negative). Independent test result: mAP50 improved from
   0.644 to 0.809, frame recall from 12.5% to 75.0%, FPR 0%; Face recall is 85%,
   but random edge-positive recall is only 25%. A 5-episode closed-loop smoke
   with 2M VPT + fine-tuned detector completed: 3/5 wins, 100% detection,
   mean first detection 23.4 steps, 102 total reacquisitions; no crash/timeout.
   A 20-seed triage then gave 12/20 wins, and the formal Stage-1b 3×50 gave
   64.7% mean win (range 64–66%), 35.3% death, 0% timeout/stuck. The closed-loop
   Stage-1b gate is met with the fine-tuned detector; pure Flat PPO random
   remains 10%. High reacquisition churn (~13.45/episode) should still be
   inspected.
3. With Stage-1b met, get team sign-off on the Stage-1a/1b split and gate
   record. Then decide whether to resume HH1/HH2 behavior experiments
   (initializing HH1 from the 2M visible-combat checkpoint) or continue the
   curriculum to skeleton/RQ2. Do not treat the flat PPO random baseline as
   solved by this result.
4. Keep 3×50 evaluation for all gate claims; 20-seed runs are triage only.

## Non-goals

- No separate reward, evaluation, or config copies per line.
- No new HH feature merge without a linked experiment issue and evaluation plan.
- No bare `H1`/`H2` labels; use `RQ` or `HH`.
