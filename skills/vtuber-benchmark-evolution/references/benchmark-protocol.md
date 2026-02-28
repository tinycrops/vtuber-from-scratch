# Benchmark Protocol

Use this protocol when comparing variants as features are added.

## Fixed conditions
- Use the same machine and power mode.
- Use the same camera, resolution, and lighting.
- Close other heavy apps.
- Keep `frames_per_variant` constant for comparisons.

## Progression model
- Start with `base` as baseline.
- Add one feature per variant (for example: mouth, then blink, then brows).
- Keep every previous feature enabled when creating the next complexity stage.

## Required metrics
- FPS
- ms/frame
- frame count and elapsed seconds

## Decision rule
- Treat deltas under ~3% as noise unless repeated across multiple runs.
- Re-run at least 3 times when a change is surprising.
- Track median FPS for stage-to-stage comparison.

## Example command
```bash
python /home/ath/.codex/skills/vtuber-benchmark-evolution/scripts/benchmark_vtuber_variants.py \
  --repo /home/ath/Desktop/vtuber-from-scratch \
  --variants base,base_hud,step2_mouth \
  --frames 240 \
  --json-out /home/ath/Desktop/vtuber-from-scratch/benchmarks/run-001.json
```
