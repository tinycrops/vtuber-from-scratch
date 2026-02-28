# VTuber From Scratch

Current progression:
- Step 1: webcam + face wireframe overlay
- Step 2: same wireframe + real background, with one overlaid mouth feature

## Quick start

```bash
pip install -r requirements.txt
```

## Step 1: Wireframe

```bash
python base_wireframe.py
```

## Step 1b: Wireframe + counters

```bash
python base_wireframe_with_counters.py
```

## Step 2: Wireframe + one feature

```bash
python step2_avatar_mapper.py
```

Step 2 keeps the live webcam background and full wireframe, then overlays only one tracked facial feature (mouth).

## Step 4: Stable full avatar

```bash
python3 step4_stable_avatar.py
```

Step 4 keeps the full-avatar output but adds adaptive smoothing + short hold-on-loss tracking for less jitter while staying responsive.

## Step 5: Orbit avatar (Face Landmarker matrix pose)

```bash
python3 step5_orbit_avatar.py
```

Step 5 uses Face Landmarker `output_facial_transformation_matrixes` to drive a brand-new cyber-mask avatar style and exaggerates head movement to a 270-degree total yaw range.

Press `ESC` to quit any step.
