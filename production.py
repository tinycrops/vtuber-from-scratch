"""
production.py — Production avatar pipeline.

Based on step4_stable_avatar.py with the independent local viewport removed.
This keeps the runtime focused on virtual camera output for better stability.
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
    AVATAR_X,
    AVATAR_Y,
    C_LIP,
    C_MOUTH,
    GREEN_BG,
    HEIGHT,
    L_EYE_IN,
    L_EYE_OUT,
    MOUTH_BOT,
    MOUTH_L,
    MOUTH_R,
    MOUTH_TOP,
    NOSE_TIP,
    R_EYE_IN,
    R_EYE_OUT,
    WIDTH,
    _draw_eye,
    draw_blush,
    draw_eyebrows,
    draw_face_oval,
    draw_hair_back,
    draw_hair_bangs,
    draw_idle_avatar,
    ensure_model,
    face_transform,
    get_bs,
    open_first_camera,
)

VCAM_DEVICE = os.getenv("VCAM_DEVICE") or None
NO_VCAM = os.getenv("NO_VCAM", "").lower() in ("1", "true", "yes")

HOLD_LAST_FACE_SECONDS = 0.22
BASE_LANDMARK_ALPHA = 0.16
MAX_LANDMARK_ALPHA = 0.70
BLENDSHAPE_ALPHA = 0.30
EYE_SENSITIVITY = 1.35
MOUTH_SENSITIVITY = 1.58
MOUTH_WIDTH_SCALE = 1.38
MOUTH_HEIGHT_SCALE = 1.50
MOUTH_MIN_WIDTH = 22
MOUTH_MIN_HEIGHT = 10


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


def _draw_eyes_production(canvas, lmk, blendshapes, sc, w, h, roll, dx, dy) -> None:
    eye_r = max(9, round(sc * 0.35))
    roll_deg = math.degrees(roll)
    blink_l = _clamp(get_bs(blendshapes, "eyeBlinkLeft") * EYE_SENSITIVITY, 0.0, 1.0)
    blink_r = _clamp(get_bs(blendshapes, "eyeBlinkRight") * EYE_SENSITIVITY, 0.0, 1.0)
    lx = round((lmk[L_EYE_OUT].x + lmk[L_EYE_IN].x) / 2 * w) + dx
    ly = round((lmk[L_EYE_OUT].y + lmk[L_EYE_IN].y) / 2 * h) + dy
    rx = round((lmk[R_EYE_OUT].x + lmk[R_EYE_IN].x) / 2 * w) + dx
    ry = round((lmk[R_EYE_OUT].y + lmk[R_EYE_IN].y) / 2 * h) + dy
    _draw_eye(canvas, lx, ly, eye_r, blink_l, roll_deg)
    _draw_eye(canvas, rx, ry, eye_r, blink_r, roll_deg)


def _draw_mouth_production(canvas, frame, lmk, smooth_open, w, h, dx, dy) -> None:
    src_lx = lmk[MOUTH_L].x * w
    src_ly = lmk[MOUTH_L].y * h
    src_rx = lmk[MOUTH_R].x * w
    src_ry = lmk[MOUTH_R].y * h
    src_tx = lmk[MOUTH_TOP].x * w
    src_ty = lmk[MOUTH_TOP].y * h
    src_bx = lmk[MOUTH_BOT].x * w
    src_by = lmk[MOUTH_BOT].y * h

    lx = src_lx + dx
    ly = src_ly + dy
    rx = src_rx + dx
    ry = src_ry + dy
    tx = src_tx + dx
    ty = src_ty + dy
    bx = src_bx + dx
    by = src_by + dy
    cx = round((lx + rx) * 0.5)
    cy = round((ty + by) * 0.5)
    mw = math.hypot(rx - lx, ry - ly)
    if mw < 2:
        return

    open_amount = _clamp(smooth_open * MOUTH_SENSITIVITY, 0.0, 1.25)
    angle = math.degrees(math.atan2(ry - ly, rx - lx))
    hw = max(MOUTH_MIN_WIDTH, round(mw * 0.52 * MOUTH_WIDTH_SCALE))
    hh = max(MOUTH_MIN_HEIGHT, round((4 + open_amount * hw * 0.62) * MOUTH_HEIGHT_SCALE))

    mouth_w = hw * 2
    mouth_h = hh * 2
    src_cx = (src_lx + src_rx) * 0.5
    src_cy = (src_ty + src_by) * 0.5
    pad_x = max(8, round(mouth_w * 0.18))
    pad_y = max(8, round(mouth_h * 0.28))
    x0 = max(0, round(src_cx - mouth_w * 0.5 - pad_x))
    x1 = min(w, round(src_cx + mouth_w * 0.5 + pad_x))
    y0 = max(0, round(src_cy - mouth_h * 0.5 - pad_y))
    y1 = min(h, round(src_cy + mouth_h * 0.5 + pad_y))
    if x1 <= x0 or y1 <= y0:
        return

    mouth_src = frame[y0:y1, x0:x1]
    if mouth_src.size == 0:
        return
    mouth_patch = cv2.resize(mouth_src, (mouth_w, mouth_h), interpolation=cv2.INTER_LINEAR)

    patch_x0 = cx - hw
    patch_y0 = cy - hh
    patch_x1 = patch_x0 + mouth_w
    patch_y1 = patch_y0 + mouth_h

    clip_x0 = max(0, patch_x0)
    clip_y0 = max(0, patch_y0)
    clip_x1 = min(w, patch_x1)
    clip_y1 = min(h, patch_y1)
    if clip_x1 <= clip_x0 or clip_y1 <= clip_y0:
        return

    src_x0 = clip_x0 - patch_x0
    src_y0 = clip_y0 - patch_y0
    src_x1 = src_x0 + (clip_x1 - clip_x0)
    src_y1 = src_y0 + (clip_y1 - clip_y0)
    mouth_patch = mouth_patch[src_y0:src_y1, src_x0:src_x1]

    mask = np.zeros((clip_y1 - clip_y0, clip_x1 - clip_x0), dtype=np.uint8)
    center = (mask.shape[1] // 2, mask.shape[0] // 2)
    axes = (max(1, mask.shape[1] // 2 - 1), max(1, mask.shape[0] // 2 - 1))
    cv2.ellipse(mask, center, axes, angle, 0, 360, 255, -1, cv2.LINE_AA)

    roi = canvas[clip_y0:clip_y1, clip_x0:clip_x1]
    cv2.copyTo(mouth_patch, mask, roi)
    cv2.ellipse(canvas, (cx, cy), (hw, hh), angle, 0, 360, C_LIP, 2, cv2.LINE_AA)


def _draw_avatar_production(canvas, frame, lmk, blendshapes, smooth_open, w, h) -> None:
    cx, cy, sc, roll = face_transform(lmk, w, h)
    sc = max(80, min(sc, 145))
    dx, dy = AVATAR_X - cx, AVATAR_Y - cy
    draw_hair_back(canvas, AVATAR_X, AVATAR_Y, sc, roll)
    draw_face_oval(canvas, AVATAR_X, AVATAR_Y, sc, roll)
    draw_blush(canvas, lmk, sc, w, h, dx, dy)
    _draw_eyes_production(canvas, lmk, blendshapes, sc, w, h, roll, dx, dy)
    draw_eyebrows(canvas, lmk, sc, w, h, dx, dy)
    _draw_mouth_production(canvas, frame, lmk, smooth_open, w, h, dx, dy)
    draw_hair_bangs(canvas, AVATAR_X, AVATAR_Y, sc, roll)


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

    t0 = time.perf_counter()

    smoothed_landmarks = None
    landmark_objs = None
    smoothed_bs = {}
    last_face_time = 0.0
    smooth_open = 0.0
    face_alpha = BASE_LANDMARK_ALPHA

    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        vcam = None
        if not NO_VCAM:
            vcam = pyvirtualcam.Camera(
                width=WIDTH, height=HEIGHT, fps=30, device=VCAM_DEVICE, fmt=PixelFormat.BGR
            )
            print(f"Sending to virtual camera: {vcam.device}")
        else:
            print("NO_VCAM=1 set: virtual camera output disabled.")

        while cap.isOpened():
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
                    face_alpha = _adaptive_landmark_alpha(smoothed_landmarks, raw_lmk)
                    smoothed_landmarks += (raw_lmk - smoothed_landmarks) * face_alpha
                    _update_landmark_objs(landmark_objs, smoothed_landmarks)

                raw_bs = {b.category_name: b.score for b in result.face_blendshapes[0]}
                for name, raw_score in raw_bs.items():
                    prev = smoothed_bs.get(name, raw_score)
                    smoothed_bs[name] = prev * (1.0 - BLENDSHAPE_ALPHA) + raw_score * BLENDSHAPE_ALPHA

                jaw_target = smoothed_bs.get("jawOpen", 0.0)
                jaw_alpha = _clamp(face_alpha + 0.22, 0.30, 0.90)
                smooth_open = smooth_open * (1.0 - jaw_alpha) + jaw_target * jaw_alpha

                bs_objs = [
                    SimpleNamespace(category_name="eyeBlinkLeft", score=smoothed_bs.get("eyeBlinkLeft", 0.0)),
                    SimpleNamespace(category_name="eyeBlinkRight", score=smoothed_bs.get("eyeBlinkRight", 0.0)),
                    SimpleNamespace(category_name="jawOpen", score=smoothed_bs.get("jawOpen", 0.0)),
                ]
                _draw_avatar_production(canvas, frame, landmark_objs, bs_objs, smooth_open, WIDTH, HEIGHT)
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
                    _draw_avatar_production(canvas, frame, landmark_objs, bs_objs, smooth_open, WIDTH, HEIGHT)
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

            if vcam is not None:
                vcam.send(canvas)
                vcam.sleep_until_next_frame()

    if "vcam" in locals() and vcam is not None:
        vcam.close()
    cap.release()


if __name__ == "__main__":
    main()
