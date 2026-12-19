# MineCombat Closed-Loop Visual Search Demo v1

Status: **local native-60fps showcase video delivered (post-kill corrected)** —
not a new evaluation gate; official statistics remain the remote Stage-1b 3×50
report.

## Deliverable

Team shared directory:

```text
/eaas/default/groups/mine_/home/share/minecombat_results/demo_v1/
├── minecombat_closed_loop_demo_v1.mp4        1920×1080, 60 FPS, H.264, 26.83 s, 43 MB
├── minecombat_closed_loop_demo_v1_720p.mp4   1280×720, 60 FPS copy, 15 MB
├── poster.png
├── contact_sheet.jpg
├── metadata.json                             per-episode traces, post-kill evidence, hashes
├── README.md
├── SHA256SUMS.txt
└── raw/
    ├── seed_39_raw_60fps_640x360.mp4
    ├── seed_28_raw_60fps_640x360.mp4
    └── seed_6_raw_60fps_640x360.mp4
```

Main video SHA256:

```text
4e67d638f80344a862b62490cded15c5cc6b6744c47ce5b2b48e40bb6527bb9f
```

No video, model weights, or large images were committed to Git.

## Post-kill correction (why v1 was re-recorded)

The first cut of `demo_v1` showed the `TARGET ELIMINATED` badge over a
still-standing zombie: `evaluate()` breaks immediately when the success event is
registered, and Malmo/Minecraft only advances ticks/rendering while
`env.step()` is called, so the game froze before the death animation played.

The corrected recording keeps `x11grab` running and executes **45 extra no-op
steps** (`env.step(env.noop_action())`) after the official episode outcome is
already recorded. The video now visibly shows the real kill: the zombie turns
red, falls, disappears in white death smoke, and the `Monster Hunter`
advancement appears. The WIN badge appears only after the death animation has
started and explicitly shows `kill_entity(zombie) +1`.

Post-roll info logged during recording:

| Seed | kill_entity | combat_kills | Player HP after kill | time_since_death (first→last post step) |
|---:|---|---:|---:|---|
| 39 | `{"zombie": 1}` | 1.0 | 2 | 309 → 353 |
| 28 | `{"zombie": 1}` | 1.0 | 11 | 284 → 328 |
| 6 | `{"zombie": 1}` | 1.0 | 17 | 248 → 292 |

The win condition is `kill_entity["zombie"]` increasing by at least 1 while
player HP stays above 0 (`CombatEpisodeCallback`); it is not a damage threshold
or timeout. The post-roll steps are presentation-only and do not affect any
official evaluation metric.

## What the video contains

- Title card with the system identity:
  `2M VPT + Fine-tuned Mob Radar + Closed-loop Search Controller`.
- **3 representative successful episodes** played in real time at native 60 FPS,
  each including the visible zombie death animation:
  - Episode 1: Seed 39 — 252 steps
  - Episode 2: Seed 28 — 227 steps
  - Episode 3: Seed 6 — 191 steps
- Per-step overlays driven by the recorded trace:
  - live `SEARCH / ALIGN / COMBAT` mode and step counter;
  - green detector box with confidence;
  - bottom timeline of true per-step mode segments with a moving playhead;
  - `TARGET ELIMINATED / WIN` badge after the death animation starts, with
    `kill_entity(zombie) +1` confirmation.
- Result card with the official Stage-1b 3×50 metrics:
  win rate 64.7% (range 64–66%), death rate 35.3%, timeout 0%, detection
  episode rate 100%, mean first detection 23.11 steps, search/align/combat
  23.0% / 9.3% / 67.7%, reacquisitions ≈ 13.45/episode, mean HP lost 13.48,
  the win definition, and the explicit pure Flat PPO random baseline of 10%.

Local demo rerun details (not part of the official 3×50 statistics):

| Video | Seed | Local outcome | Steps | Search | Align | Combat | Detected | First det. | Reacq. | HP lost | HP after kill |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 39 | success | 252 | 51 | 41 | 160 | 183 | 9 | 11 | 18 | 2 |
| 2 | 28 | success | 227 | 50 | 12 | 165 | 129 | 10 | 32 | 9 | 11 |
| 3 | 6 | success | 191 | 9 | 6 | 176 | 166 | 5 | 10 | 3 | 17 |

Additional local attempts can die due to simulation timing nondeterminism and
were not included in the main showcase video.

## Why local recording was needed

The earlier remote 4090D diagnostic (`x11_diag5`) showed that the remote
Minecraft process renders through nested Xvfb + software OpenGL (llvmpipe).
After manually mapping the hidden Minecraft window, X11 capture produced only
about **10–14 real content updates/s** (MP4/TS container could be 60 FPS but
most frames were duplicates). That was worse than the native 20 Hz POV stream.

The local workstation has an NVIDIA RTX 4060 Laptop GPU with hardware OpenGL
on X11 `:0`. Recording there keeps the policy at its normal 20 Hz control
interface and captures the real game window with `ffmpeg x11grab` at 60 FPS:

```text
MineStudio mcprec-6.13.jar
  + .venv/bin/xvfb-run shim → Java runs on DISPLAY=:0 with NVIDIA OpenGL
  + XMapRaised window + ffmpeg x11grab 60 FPS into MPEG-TS
  + crop native 640×360 game viewport, nearest-neighbor 3× to 1920×1080
```

- Same engine jar SHA256 (`f31735a8…`), same 2M VPT checkpoint
  (`d961b988…`), same fine-tuned detector (`23cdd80a…`), same config and
  yaw sign `+1` as the Stage-1b evaluation.
- **No motion interpolation / frame insertion**: the 60 FPS video comes from
  real 60 FPS hardware-rendered game frames.
- Measured over the 3 displayed episodes, changed frames in the native
  640×360 gameplay region averaged ~53–57 updates/s at 60 FPS capture.
- Recording scripts and trace data were local temporary tooling; final
  artifacts and metadata are on shared storage.

## Integrity / limitations

- The official 64.7% result belongs to the **closed-loop system**
  (2M VPT + fine-tuned detector + search controller). Pure Flat PPO random
  remains **10% win**; do not attribute closed-loop gains to pure Flat PPO.
- Only representative successful episodes are shown. The 3×50 gate report
  includes deaths, reacquisitions and detector edge-recall limitations, and
  remains the source of record (`docs/closed-loop-stage1b-3x50.md`).
- Local hardware-rendered reruns are not bit-identical to remote
  software-rendered evaluation runs because simulation timing differs; a
  given seed can win on one host and die on another. Local demo outcomes are
  not added to the official 3×50 numbers.
- Step overlays come from the actual recorded `SearchTracePolicy` step trace
  and raw Ultralytics detections; video/step alignment was calibrated by
  matching logged detector boxes against candidate video frames with the same
  YOLO model.

## Related docs

- `docs/closed-loop-stage1b-3x50.md` — official Stage-1b gate and metrics
- `docs/closed-loop-search-smoke-v1.md`, `docs/closed-loop-triage-20ep.md` — smoke and 20-seed triage
- `docs/mob-radar-finetune-v1.md` — detector fine-tune and independent test
- `docs/unified-roadmap.md` — roadmap and next-step decisions
