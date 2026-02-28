---
name: vtuber-benchmark-evolution
description: Benchmark VTuber face-tracking/render variants with consistent methodology and trend tracking as project complexity grows. Use when users ask to compare FPS/ms across baseline vs newer avatar stages, validate performance regressions, or establish repeatable benchmark runs with saved results.
---

# VTuber Benchmark Evolution

Benchmark variants under fixed camera/model conditions, then compare metrics stage-by-stage as features are added.

## Workflow
1. Run `scripts/benchmark_vtuber_variants.py` against the project repo with explicit variants.
2. Save JSON outputs for each run to a project `benchmarks/` folder.
3. Compare median FPS across runs before claiming a regression or improvement.
4. Add only one new feature per stage to keep attribution clear.

## Quick Start
```bash
python /home/ath/.codex/skills/vtuber-benchmark-evolution/scripts/benchmark_vtuber_variants.py \
  --repo /home/ath/Desktop/vtuber-from-scratch \
  --variants base,base_hud,step2_mouth \
  --frames 240 \
  --json-out /home/ath/Desktop/vtuber-from-scratch/benchmarks/run-001.json
```

## Variant Semantics
- `base`: wireframe draw only.
- `base_hud`: wireframe + counter/HUD text draw cost.
- `step2_mouth`: wireframe + one mouth overlay feature.

## Extend With Complexity
- Keep benchmark settings fixed (`--frames`, resolution, camera index).
- Add new variant modes in `scripts/benchmark_vtuber_variants.py` when new rendering stages are introduced.
- Preserve old variants so longitudinal comparisons stay valid.

## Resources
- Protocol details: `references/benchmark-protocol.md`
- Benchmark runner: `scripts/benchmark_vtuber_variants.py`
