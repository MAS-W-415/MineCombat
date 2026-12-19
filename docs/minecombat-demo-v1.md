# MineCombat Closed-Loop Visual Search Demo v1

Status: **local native-60fps showcase video delivered** (not a new evaluation
gate; official statistics remain the remote Stage-1b 3×50 report).

## Deliverable

Team shared directory:

```text
/eaas/default/groups/mine_/home/share/minecombat_results/demo_v1/
├── minecombat_closed_loop_demo_v1.mp4        1920×1080, 60 FPS, H.264, 25.48 s, 41 MB
├── minecombat_closed_loop_demo_v1_720p.mp4   1280×720, 60 FPS copy, 14 MB
├── poster.png
├── contact_sheet.jpg
├── metadata.json                             per-episode traces, fps stats, hashes
├── README.md
├── SHA256SUMS.txt
└── raw/
    ├── seed_39_raw_60fps_640x360.mp4
    ├── seed_28_raw_60fps_640x360.mp4
    └── seed_6_raw_60fps_640x360.mp4
```

Main video SHA256:

```text
ceb7cace69f0fb125cadf7a961711d832f03399bc85a5cee5d06eb55cb19dc0c
```

No video, model weights, or large images were committed to Git.

## What the video contains

- Title card with the system identity:
  `2M VPT + Fine-tuned Mob Radar + Closed-loop Search Controller`.
- **3 representative successful episodes** played in real time at native 60 FPS:
  - Episode 1: Seed 39 — 191 steps
  - Episode 2: Seed 28 — 218 steps
  - Episode 3: Seed 6 — 224 steps
- Per-step overlays driven by the recorded trace:
  - live `SEARCH / ALIGN / COMBAT` mode and step counter;
  - green detector box with confidence;
  - bottom timeline of true per-step mode segments with a moving playhead;
  - `TARGET ELIMINATED` badge after the success outcome is registered.
- Result card with the official Stage-1b 3×50 metrics:
  win rate 64.7% (range 64–66%), death rate 35.3%, timeout 0%, detection
  episode rate 100%, mean first detection 23.11 steps, search/align/combat
  23.0% / 9.3% / 67.7%, reacquisitions ≈ 13.45/episode, mean HP lost 13.48,
  and the explicit pure Flat PPO random baseline of 10%.

Local demo rerun details (not part of the official 3×50 statistics):

| Video | Seed | Local outcome | Steps | Search | Align | Combat | Detected | First det. | Reacq. | HP lost | Clip duration |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 39 | success | 191 | 13 | 14 | 164 | 162 | 9 | 10 | 12 | 4.30 s |
| 2 | 28 | success | 218 | 36 | 21 | 161 | 147 | 9 | 24 | 15 | 4.65 s |
| 3 | 6 | success | 224 | 40 | 10 | 174 | 171 | 5 | 9 | 9 | 5.13 s |

Additional local attempts that died (for example seeds 14, 21, 46) were not
included in the main showcase video.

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
  640×360 gameplay region averaged ~55–56 updates/s at 60 FPS capture.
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
