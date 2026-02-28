"""
Offline frame-rate benchmark using a pre-recorded clip.

Workflow:
    python3 record_benchmark_clip.py   # record once → benchmark_clip.avi
    python3 benchmark.py               # run any time, no webcam needed

Why clip-based?
  - Repeatable: same pixels every run → apples-to-apples comparison.
  - Fast to iterate: no need to sit in front of a webcam.
  - Fair: both pipelines see identical input at identical resolution.

Key differences from the live-camera benchmark:
  - No pyvirtualcam (vcam.send / vcam.sleep_until_next_frame removed).
    vcam.sleep_until_next_frame() was capping step2 at 30 fps regardless of
    true processing speed — that's intentional for live output, but noise for
    a speed benchmark.
  - step2 canvas is pre-allocated once; each frame just does canvas[:] = GREEN_BG
    instead of np.full(...) which malloc+memsets ~2.8 MB every frame.

Usage:
    python3 benchmark.py [path/to/clip.mp4]
"""
import math
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = Path(__file__).parent / "models" / "face_landmarker.task"
DEFAULT_CLIP = Path(__file__).parent / "benchmark_clip.avi"

GREEN_BG = (0, 255, 0)          # BGR, matches step2_avatar_mapper.py
MOUTH_LEFT, MOUTH_RIGHT, MOUTH_TOP, MOUTH_BOTTOM = 61, 291, 13, 14
TESSELATION = tuple(vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION)

WARMUP_FRAMES = 10   # discarded from timing
RUNS = 3             # repeat each pipeline this many times; report best


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def load_frames(clip_path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        sys.exit(f"Cannot open clip: {clip_path}")
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        sys.exit(f"Clip has no readable frames: {clip_path}")
    h, w = frames[0].shape[:2]
    print(f"Loaded {len(frames)} frames  ({w}x{h})  from {clip_path.name}")
    return frames


def to_mp_image(bgr: np.ndarray) -> mp.Image:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


# ---------------------------------------------------------------------------
# Pipeline A — base_wireframe_with_counters
#   Draws green wireframe directly onto the (copy of the) webcam frame.
# ---------------------------------------------------------------------------

def _draw_wireframe_green(frame: np.ndarray, face_landmarks) -> None:
    h, w = frame.shape[:2]
    for conn in TESSELATION:
        s = face_landmarks[conn.start]
        e = face_landmarks[conn.end]
        cv2.line(frame,
                 (int(s.x * w), int(s.y * h)),
                 (int(e.x * w), int(e.y * h)),
                 (0, 255, 0), 1, lineType=cv2.LINE_AA)


def bench_inference_only(landmarker, frames: list[np.ndarray]) -> float:
    """Return median inference time in ms for a single landmarker.detect() call."""
    # Warm up
    for frame in frames[:WARMUP_FRAMES]:
        landmarker.detect(to_mp_image(frame))

    times = []
    for frame in frames:
        img = to_mp_image(frame)
        t0 = time.perf_counter()
        landmarker.detect(img)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return times[len(times) // 2]  # median


def bench_base(landmarker, frames: list[np.ndarray]) -> float:
    """Return fps for the base_wireframe pipeline."""
    # Warm up (not timed)
    for frame in frames[:WARMUP_FRAMES]:
        landmarker.detect(to_mp_image(frame))

    best_fps = 0.0
    for _ in range(RUNS):
        t0 = time.perf_counter()
        for frame in frames:
            canvas = frame.copy()
            result = landmarker.detect(to_mp_image(frame))
            for face in result.face_landmarks:
                _draw_wireframe_green(canvas, face)
        elapsed = time.perf_counter() - t0
        best_fps = max(best_fps, len(frames) / elapsed)
    return best_fps


# ---------------------------------------------------------------------------
# Pipeline B — step2_avatar_mapper
#   Draws white wireframe on a pre-allocated green canvas.
#   No vcam.send(), no vcam.sleep_until_next_frame().
# ---------------------------------------------------------------------------

def _draw_wireframe_white(canvas: np.ndarray, face_landmarks) -> None:
    h, w = canvas.shape[:2]
    for conn in TESSELATION:
        s = face_landmarks[conn.start]
        e = face_landmarks[conn.end]
        cv2.line(canvas,
                 (int(s.x * w), int(s.y * h)),
                 (int(e.x * w), int(e.y * h)),
                 (255, 255, 255), 1, lineType=cv2.LINE_AA)



def _draw_mouth_feature(canvas: np.ndarray, face_landmarks, smoothed_open: float) -> None:
    """Exact port of step2_avatar_mapper.draw_mouth_feature."""
    h, w = canvas.shape[:2]
    lmk_l = face_landmarks[MOUTH_LEFT]
    lmk_r = face_landmarks[MOUTH_RIGHT]
    lmk_t = face_landmarks[MOUTH_TOP]
    lmk_b = face_landmarks[MOUTH_BOTTOM]

    lx, ly = lmk_l.x * w, lmk_l.y * h
    rx, ry = lmk_r.x * w, lmk_r.y * h
    tx, ty = lmk_t.x * w, lmk_t.y * h
    bx, by = lmk_b.x * w, lmk_b.y * h

    cx = int((lx + rx) * 0.5)
    cy = int((ty + by) * 0.5)

    mouth_width = math.hypot(rx - lx, ry - ly)
    if mouth_width < 2:
        return

    angle = math.degrees(math.atan2(ry - ly, rx - lx))
    half_w = max(10, int(mouth_width * 0.42))
    half_h = max(2, int(2 + smoothed_open * half_w * 0.55))

    cv2.ellipse(canvas, (cx, cy), (half_w, half_h), angle, 0, 360,
                (45, 30, 85), -1, lineType=cv2.LINE_AA)
    cv2.ellipse(canvas, (cx, cy), (half_w, half_h), angle, 0, 360,
                (255, 180, 205), 2, lineType=cv2.LINE_AA)

    if smoothed_open < 0.09:
        cv2.line(canvas, (cx - half_w + 2, cy), (cx + half_w - 2, cy),
                 (255, 200, 220), 2, lineType=cv2.LINE_AA)


def bench_step2(landmarker, frames: list[np.ndarray],
                draw_mouth: bool = False) -> float:
    """Return fps for the step2_avatar_mapper pipeline (no vcam, no sleep)."""
    h, w = frames[0].shape[:2]
    # Pre-build a green template once; np.copyto resets in ~0.03ms vs
    # ~1.7ms for canvas[:] = GREEN_BG (tuple broadcast is expensive).
    green_template = np.full((h, w, 3), GREEN_BG, dtype=np.uint8)
    canvas = np.empty((h, w, 3), dtype=np.uint8)

    # Warm up
    for frame in frames[:WARMUP_FRAMES]:
        landmarker.detect(to_mp_image(frame))

    best_fps = 0.0
    for _ in range(RUNS):
        smooth_open = 0.0
        t0 = time.perf_counter()
        for frame in frames:
            result = landmarker.detect(to_mp_image(frame))
            np.copyto(canvas, green_template)  # reset — same speed as frame.copy()
            if result.face_landmarks:
                face = result.face_landmarks[0]
                _draw_wireframe_white(canvas, face)
                if draw_mouth and result.face_blendshapes:
                    jaw_open = next(
                        bs.score for bs in result.face_blendshapes[0]
                        if bs.category_name == 'jawOpen'
                    )
                    smooth_open = 0.7 * smooth_open + 0.3 * jaw_open
                    _draw_mouth_feature(canvas, face, smooth_open)
        elapsed = time.perf_counter() - t0
        best_fps = max(best_fps, len(frames) / elapsed)
    return best_fps


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    clip_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CLIP
    if not clip_path.exists():
        sys.exit(
            f"Clip not found: {clip_path}\n"
            "Run  python3 record_benchmark_clip.py  first."
        )
    if not MODEL_PATH.exists():
        sys.exit(f"Model not found: {MODEL_PATH}\n"
                 "Run either source script once to auto-download it.")

    frames = load_frames(clip_path)

    options_plain = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
    )
    options_bs = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=True,
    )

    print(f"\nBenchmarking  ({WARMUP_FRAMES} warmup + {RUNS} timed runs each) …\n")

    with vision.FaceLandmarker.create_from_options(options_plain) as lm_plain, \
         vision.FaceLandmarker.create_from_options(options_bs) as lm_bs:
        infer_ms    = bench_inference_only(lm_plain, frames)
        infer_bs_ms = bench_inference_only(lm_bs, frames)
        base_fps    = bench_base(lm_plain, frames)
        step2_fps   = bench_step2(lm_plain, frames, draw_mouth=False)
        step2m_fps  = bench_step2(lm_bs,    frames, draw_mouth=True)

    ratio  = step2_fps  / base_fps if base_fps > 0 else 0.0
    ratiom = step2m_fps / base_fps if base_fps > 0 else 0.0

    print("=" * 62)
    print(f"  {'inference plain (median)':<40} {infer_ms:>6.1f} ms  ({1000/infer_ms:.0f} fps ceiling)")
    print(f"  {'inference + blendshapes (median)':<40} {infer_bs_ms:>6.1f} ms  ({1000/infer_bs_ms:.0f} fps ceiling)  +{infer_bs_ms-infer_ms:.1f} ms")
    print("-" * 62)
    print(f"  {'pipeline':<40} {'best fps':>8}")
    print("-" * 62)
    print(f"  {'base  (wireframe on webcam frame)':<40} {base_fps:>8.1f}")
    print(f"  {'step2 (white wire, green canvas)':<40} {step2_fps:>8.1f}  {ratio:.2f}x")
    print(f"  {'step2 (wire + mouth, blendshapes)':<40} {step2m_fps:>8.1f}  {ratiom:.2f}x")
    print("=" * 62)


if __name__ == "__main__":
    main()
