"""
step5_orbit_avatar.py - Face Landmarker driven avatar with exaggerated head orbit.

Design goals:
- Use MediaPipe Face Landmarker transform matrices for head pose.
- Map real pose to a stylized, exaggerated range (up to 270 degrees total yaw).
- Render a distinct avatar style (cyber mask), not the existing repo character style.
"""
from __future__ import annotations

import math
import os
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from step3_full_avatar import ensure_model, open_first_camera

try:
    import pyvirtualcam
    from pyvirtualcam import PixelFormat
except Exception:
    pyvirtualcam = None
    PixelFormat = None

WIDTH, HEIGHT = 1280, 720
GREEN_BG = (0, 255, 0)

VCAM_DEVICE = os.getenv("VCAM_DEVICE") or None
NO_VCAM = os.getenv("NO_VCAM", "").lower() in ("1", "true", "yes")

CENTER_X = WIDTH // 2
CENTER_Y = int(HEIGHT * 0.56)

SMOOTH_POSE = 0.26
SMOOTH_EXP = 0.22


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _bs_to_dict(blendshapes) -> dict[str, float]:
    return {b.category_name: b.score for b in blendshapes}


def _normalize_rotation(m4: np.ndarray) -> np.ndarray:
    r = m4[:3, :3].astype(np.float64)
    # Remove scale from each axis before extracting orientation.
    for i in range(3):
        n = np.linalg.norm(r[:, i])
        if n > 1e-8:
            r[:, i] /= n
    return r


def _pose_from_matrix(matrix_data) -> tuple[float, float, float]:
    m4 = np.array(matrix_data, dtype=np.float64).reshape(4, 4)
    r = _normalize_rotation(m4)

    forward = r @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    up = r @ np.array([0.0, 1.0, 0.0], dtype=np.float64)

    yaw = math.degrees(math.atan2(forward[0], max(1e-6, abs(forward[2]))))
    pitch = math.degrees(math.atan2(-forward[1], math.hypot(forward[0], forward[2])))
    roll = math.degrees(math.atan2(up[0], up[1]))
    return yaw, pitch, roll


def _draw_orbit_avatar(canvas: np.ndarray, yaw: float, pitch: float, roll: float, bs: dict[str, float]) -> None:
    jaw_open = bs.get("jawOpen", 0.0)
    blink_l = bs.get("eyeBlinkLeft", 0.0)
    blink_r = bs.get("eyeBlinkRight", 0.0)

    yaw_r = math.radians(yaw)
    # Base head dimensions and pseudo-3D compression.
    base_w = 280
    base_h = 340
    side_factor = 0.34 + 0.66 * abs(math.cos(yaw_r))
    head_w = int(base_w * side_factor)
    head_h = int(base_h * (0.95 + 0.20 * abs(math.sin(math.radians(pitch)))))

    cx = CENTER_X + int(math.sin(yaw_r) * 240)
    cy = CENTER_Y + int(math.sin(math.radians(pitch)) * 155)

    # Back silhouette when rotating beyond +/-90 degrees.
    facing_front = math.cos(yaw_r) >= 0.0

    head_layer = canvas.copy()

    # Outer shell (teal cyber helmet)
    cv2.ellipse(
        head_layer,
        (cx, cy),
        (max(head_w + 22, 40), max(head_h + 22, 60)),
        roll,
        0,
        360,
        (18, 45, 58),
        -1,
        cv2.LINE_AA,
    )

    # Main mask
    skin = (220, 232, 235) if facing_front else (94, 112, 120)
    cv2.ellipse(head_layer, (cx, cy), (max(head_w, 18), max(head_h, 30)), roll, 0, 360, skin, -1, cv2.LINE_AA)

    # Crest stripe to emphasize rotation.
    crest_w = max(8, int(head_w * 0.22))
    cv2.ellipse(
        head_layer,
        (cx, cy - int(head_h * 0.15)),
        (crest_w, max(16, int(head_h * 0.92))),
        roll,
        0,
        360,
        (36, 125, 145),
        -1,
        cv2.LINE_AA,
    )

    if facing_front:
        eye_y = cy - int(head_h * 0.20) + int(pitch * 0.7)
        eye_spread = int(head_w * 0.42)
        eye_w = max(10, int(head_w * 0.24))
        eye_h_l = max(2, int((1.0 - 0.9 * blink_l) * head_h * 0.10))
        eye_h_r = max(2, int((1.0 - 0.9 * blink_r) * head_h * 0.10))

        left_eye = (cx - eye_spread, eye_y)
        right_eye = (cx + eye_spread, eye_y)

        cv2.ellipse(head_layer, left_eye, (eye_w, eye_h_l), roll, 0, 360, (235, 255, 255), -1, cv2.LINE_AA)
        cv2.ellipse(head_layer, right_eye, (eye_w, eye_h_r), roll, 0, 360, (235, 255, 255), -1, cv2.LINE_AA)

        pupil_shift = int(math.sin(yaw_r) * eye_w * 0.55)
        cv2.circle(head_layer, (left_eye[0] + pupil_shift, left_eye[1]), max(3, int(eye_h_l * 0.65)), (30, 70, 88), -1, cv2.LINE_AA)
        cv2.circle(head_layer, (right_eye[0] + pupil_shift, right_eye[1]), max(3, int(eye_h_r * 0.65)), (30, 70, 88), -1, cv2.LINE_AA)

        mouth_y = cy + int(head_h * 0.35) + int(pitch * 0.9)
        mouth_w = max(12, int(head_w * 0.38))
        mouth_h = max(2, int(4 + jaw_open * head_h * 0.17))
        cv2.ellipse(head_layer, (cx, mouth_y), (mouth_w, mouth_h), roll, 0, 360, (48, 82, 94), -1, cv2.LINE_AA)
        cv2.ellipse(head_layer, (cx, mouth_y), (mouth_w, mouth_h), roll, 0, 360, (120, 200, 210), 2, cv2.LINE_AA)

    # Subtle directional rim light.
    rim_overlay = canvas.copy()
    rim_x = cx + int(math.sin(yaw_r) * head_w * 0.78)
    cv2.ellipse(
        rim_overlay,
        (rim_x, cy - int(head_h * 0.1)),
        (max(8, int(head_w * 0.22)), max(16, int(head_h * 0.78))),
        roll,
        0,
        360,
        (150, 255, 240),
        -1,
        cv2.LINE_AA,
    )
    cv2.addWeighted(rim_overlay, 0.12, head_layer, 0.88, 0, head_layer)

    # Draw onto canvas.
    np.copyto(canvas, head_layer)


def main() -> None:
    model_path = ensure_model()
    cap = open_first_camera()

    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )

    green_template = np.full((HEIGHT, WIDTH, 3), GREEN_BG, dtype=np.uint8)
    canvas = green_template.copy()

    smooth_yaw = 0.0
    smooth_pitch = 0.0
    smooth_roll = 0.0
    smooth_bs: dict[str, float] = {}

    fps_ema = 0.0
    frame_ms_ema = 0.0
    t0 = time.perf_counter()
    last_tick = t0

    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        vcam = None
        if not NO_VCAM and pyvirtualcam is not None:
            vcam = pyvirtualcam.Camera(width=WIDTH, height=HEIGHT, fps=30, device=VCAM_DEVICE, fmt=PixelFormat.BGR)
            print(f"Sending to virtual camera: {vcam.device}")
        elif not NO_VCAM and pyvirtualcam is None:
            print("pyvirtualcam not installed, running preview-only mode.")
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

            if (
                result.face_landmarks
                and result.face_blendshapes
                and result.facial_transformation_matrixes
            ):
                raw_yaw, raw_pitch, raw_roll = _pose_from_matrix(result.facial_transformation_matrixes[0])

                # Exaggerate tracked pose into an orbit range.
                target_yaw = _clamp(raw_yaw * 2.35, -135.0, 135.0)
                target_pitch = _clamp(raw_pitch * 2.2, -135.0, 135.0)
                target_roll = _clamp(raw_roll * 1.3, -60.0, 60.0)

                smooth_yaw += (target_yaw - smooth_yaw) * SMOOTH_POSE
                smooth_pitch += (target_pitch - smooth_pitch) * SMOOTH_POSE
                smooth_roll += (target_roll - smooth_roll) * SMOOTH_POSE

                raw_bs = _bs_to_dict(result.face_blendshapes[0])
                for k, v in raw_bs.items():
                    prev = smooth_bs.get(k, v)
                    smooth_bs[k] = prev + (v - prev) * SMOOTH_EXP

                _draw_orbit_avatar(canvas, smooth_yaw, smooth_pitch, smooth_roll, smooth_bs)
            else:
                # Idle forward-facing mask.
                _draw_orbit_avatar(canvas, 0.0, 0.0, 0.0, {"jawOpen": 0.0, "eyeBlinkLeft": 0.0, "eyeBlinkRight": 0.0})
                cv2.putText(
                    canvas,
                    "NO FACE DETECTED",
                    (WIDTH // 2 - 210, HEIGHT // 2),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.2,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

            now = time.perf_counter()
            dt = max(now - last_tick, 1e-6)
            last_tick = now

            instant_fps = 1.0 / dt
            fps_ema = instant_fps if fps_ema == 0.0 else fps_ema * 0.9 + instant_fps * 0.1

            frame_ms = (now - frame_start) * 1000.0
            frame_ms_ema = frame_ms if frame_ms_ema == 0.0 else frame_ms_ema * 0.9 + frame_ms * 0.1

            cv2.putText(
                canvas,
                f"FPS {fps_ema:5.1f}  {frame_ms_ema:5.1f} ms  yaw {smooth_yaw:6.1f}  pitch {smooth_pitch:6.1f}",
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("VTuber Step 5 - Orbit Avatar", canvas)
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
