"""
step4_stable_avatar.py — Stability-focused avatar pipeline.

Improves over step3 by:
1) Using FaceLandmarker VIDEO mode (temporal tracking aware).
2) Applying adaptive landmark smoothing (less jitter when still, fast response when moving).
3) Applying blendshape smoothing and short hold-on-loss behaviour to avoid flicker.
"""
from types import SimpleNamespace
import math
import os
import time

import cv2
import mediapipe as mp
import numpy as np
import pyvirtualcam
from pyvirtualcam import PixelFormat
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from step3_full_avatar import (
    GREEN_BG,
    HEIGHT,
    NOSE_TIP,
    WIDTH,
    draw_avatar,
    draw_idle_avatar,
    ensure_model,
    open_first_camera,
)

VCAM_DEVICE = os.getenv("VCAM_DEVICE") or None
NO_VCAM = os.getenv("NO_VCAM", "").lower() in ("1", "true", "yes")

HOLD_LAST_FACE_SECONDS = 0.22
BASE_LANDMARK_ALPHA = 0.16
MAX_LANDMARK_ALPHA = 0.70
BLENDSHAPE_ALPHA = 0.30


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _landmarks_to_np(face_landmarks) -> np.ndarray:
    arr = np.empty((len(face_landmarks), 3), dtype=np.float32)
    for i, p in enumerate(face_landmarks):
        arr[i, 0] = p.x
        arr[i, 1] = p.y
        arr[i, 2] = p.z
    return arr


def _update_landmark_objs(objs, arr: np.ndarray) -> None:
    for i, p in enumerate(objs):
        p.x = float(arr[i, 0])
        p.y = float(arr[i, 1])
        p.z = float(arr[i, 2])


def _adaptive_landmark_alpha(prev_smooth: np.ndarray, raw: np.ndarray) -> float:
    # Nose movement (pixels) relative to inter-eye scale proxy gives dynamic response.
    nose_move = math.hypot(
        (raw[NOSE_TIP, 0] - prev_smooth[NOSE_TIP, 0]) * WIDTH,
        (raw[NOSE_TIP, 1] - prev_smooth[NOSE_TIP, 1]) * HEIGHT,
    )
    # Scale proxy from cheek-to-cheek distance.
    scale = math.hypot(
        (raw[454, 0] - raw[234, 0]) * WIDTH,
        (raw[454, 1] - raw[234, 1]) * HEIGHT,
    )
    norm = nose_move / max(scale, 1e-3)
    return _clamp(BASE_LANDMARK_ALPHA + norm * 1.3, BASE_LANDMARK_ALPHA, MAX_LANDMARK_ALPHA)


def main() -> None:
    model_path = ensure_model()
    cap = open_first_camera()

    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
    )

    green_template = np.full((HEIGHT, WIDTH, 3), GREEN_BG, dtype=np.uint8)
    canvas = green_template.copy()

    fps_ema = 0.0
    frame_ms_ema = 0.0
    last_tick = time.perf_counter()
    t0 = last_tick

    smoothed_landmarks = None
    landmark_objs = None
    smoothed_bs = {}
    last_face_time = 0.0
    smooth_open = 0.0
    face_alpha_dbg = BASE_LANDMARK_ALPHA

    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        vcam = None
        if not NO_VCAM:
            vcam = pyvirtualcam.Camera(
                width=WIDTH, height=HEIGHT, fps=30, device=VCAM_DEVICE, fmt=PixelFormat.BGR
            )
            print(f"Sending to virtual camera: {vcam.device}")
        else:
            print("NO_VCAM=1 set: virtual camera output disabled; showing local preview only.")

        while cap.isOpened():
            frame_start = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int((time.perf_counter() - t0) * 1000.0)
            result = landmarker.detect_for_video(mp_img, ts_ms)

            np.copyto(canvas, green_template)
            now = time.perf_counter()

            if result.face_landmarks and result.face_blendshapes:
                raw_lmk = _landmarks_to_np(result.face_landmarks[0])
                if smoothed_landmarks is None:
                    smoothed_landmarks = raw_lmk.copy()
                    landmark_objs = [
                        SimpleNamespace(x=float(p[0]), y=float(p[1]), z=float(p[2]))
                        for p in smoothed_landmarks
                    ]
                else:
                    face_alpha_dbg = _adaptive_landmark_alpha(smoothed_landmarks, raw_lmk)
                    smoothed_landmarks += (raw_lmk - smoothed_landmarks) * face_alpha_dbg
                    _update_landmark_objs(landmark_objs, smoothed_landmarks)

                raw_bs = {b.category_name: b.score for b in result.face_blendshapes[0]}
                for name, raw_score in raw_bs.items():
                    prev = smoothed_bs.get(name, raw_score)
                    smoothed_bs[name] = prev * (1.0 - BLENDSHAPE_ALPHA) + raw_score * BLENDSHAPE_ALPHA

                jaw_target = smoothed_bs.get("jawOpen", 0.0)
                jaw_alpha = _clamp(face_alpha_dbg + 0.22, 0.30, 0.90)
                smooth_open = smooth_open * (1.0 - jaw_alpha) + jaw_target * jaw_alpha

                bs_objs = [
                    SimpleNamespace(category_name="eyeBlinkLeft", score=smoothed_bs.get("eyeBlinkLeft", 0.0)),
                    SimpleNamespace(category_name="eyeBlinkRight", score=smoothed_bs.get("eyeBlinkRight", 0.0)),
                    SimpleNamespace(category_name="jawOpen", score=smoothed_bs.get("jawOpen", 0.0)),
                ]
                draw_avatar(canvas, landmark_objs, bs_objs, smooth_open, WIDTH, HEIGHT)
                last_face_time = now
            else:
                # Hold last valid face briefly to avoid single-frame drop flicker.
                if landmark_objs is not None and (now - last_face_time) <= HOLD_LAST_FACE_SECONDS:
                    smooth_open *= 0.95
                    bs_objs = [
                        SimpleNamespace(category_name="eyeBlinkLeft", score=smoothed_bs.get("eyeBlinkLeft", 0.0)),
                        SimpleNamespace(category_name="eyeBlinkRight", score=smoothed_bs.get("eyeBlinkRight", 0.0)),
                        SimpleNamespace(category_name="jawOpen", score=smoothed_bs.get("jawOpen", 0.0)),
                    ]
                    draw_avatar(canvas, landmark_objs, bs_objs, smooth_open, WIDTH, HEIGHT)
                else:
                    draw_idle_avatar(canvas)
                    cv2.putText(
                        canvas,
                        "NO FACE DETECTED",
                        (WIDTH // 2 - 210, HEIGHT // 2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.5,
                        (0, 0, 255),
                        3,
                        cv2.LINE_AA,
                    )

            dt = max(now - last_tick, 1e-6)
            last_tick = now
            fps_ema = 1.0 / dt if fps_ema == 0.0 else fps_ema * 0.9 + (1.0 / dt) * 0.1
            frame_ms = (now - frame_start) * 1000.0
            frame_ms_ema = frame_ms if frame_ms_ema == 0.0 else frame_ms_ema * 0.9 + frame_ms * 0.1

            cv2.putText(
                canvas,
                f"FPS {fps_ema:5.1f}  {frame_ms_ema:5.1f} ms  alpha {face_alpha_dbg:0.2f}",
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("VTuber Step 4 - Stable Avatar", canvas)
            if cv2.waitKey(1) & 0xFF == 27:
                break

            if vcam is not None:
                vcam.send(canvas)
                vcam.sleep_until_next_frame()

    if "vcam" in locals() and vcam is not None:
        vcam.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
