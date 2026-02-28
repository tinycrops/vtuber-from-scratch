from pathlib import Path
from urllib.request import urlretrieve
import math
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pyvirtualcam
from pyvirtualcam import PixelFormat

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = Path(__file__).parent / "models" / "face_landmarker.task"

VCAM_DEVICE = "/dev/video14"
WIDTH, HEIGHT = 1280, 720
GREEN_BG = (0, 255, 0)  # BGR — OBS chroma-keys this out

MOUTH_LEFT = 61
MOUTH_RIGHT = 291
MOUTH_TOP = 13
MOUTH_BOTTOM = 14
TESSELATION_CONNECTIONS = tuple(vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION)


def ensure_model() -> Path:
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading model to {MODEL_PATH} ...")
        urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


def open_first_camera(max_index: int = 6) -> cv2.VideoCapture:
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok, _ = cap.read()
            if ok:
                print(f"Using camera index {idx}")
                return cap
        cap.release()
    raise RuntimeError("No working camera found. Check webcam permissions/device access.")


def draw_wireframe(canvas, face_landmarks) -> None:
    h, w = canvas.shape[:2]
    for connection in TESSELATION_CONNECTIONS:
        start = face_landmarks[connection.start]
        end = face_landmarks[connection.end]
        x1, y1 = int(start.x * w), int(start.y * h)
        x2, y2 = int(end.x * w), int(end.y * h)
        # White so it's visible against the green background.
        cv2.line(canvas, (x1, y1), (x2, y2), (255, 255, 255), 1, lineType=cv2.LINE_AA)



def draw_mouth_feature(canvas, face_landmarks, smoothed_open: float) -> None:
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


def main() -> None:
    model_path = ensure_model()
    cap = open_first_camera()

    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=True,
    )

    fps_ema = 0.0
    frame_ms_ema = 0.0
    smooth_open = 0.0
    last_tick = time.perf_counter()

    # Build a green template once; np.copyto resets in ~0.03ms vs
    # ~1.7ms for canvas[:] = GREEN_BG (tuple broadcast is slow).
    green_template = np.full((HEIGHT, WIDTH, 3), GREEN_BG, dtype=np.uint8)
    canvas = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)

    with vision.FaceLandmarker.create_from_options(options) as landmarker, \
         pyvirtualcam.Camera(width=WIDTH, height=HEIGHT, fps=30,
                             device=VCAM_DEVICE, fmt=PixelFormat.BGR) as vcam:

        print(f"Sending to virtual camera: {vcam.device}")

        while cap.isOpened():
            frame_start = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_image)

            # Green canvas — webcam feed stays private, only avatar goes to OBS.
            np.copyto(canvas, green_template)

            if result.face_landmarks:
                face = result.face_landmarks[0]
                draw_wireframe(canvas, face)
                if result.face_blendshapes:
                    jaw_open = next(
                        bs.score for bs in result.face_blendshapes[0]
                        if bs.category_name == 'jawOpen'
                    )
                    smooth_open = smooth_open * 0.7 + jaw_open * 0.3
                    draw_mouth_feature(canvas, face, smooth_open)

            now = time.perf_counter()
            dt = max(now - last_tick, 1e-6)
            last_tick = now

            instant_fps = 1.0 / dt
            fps_ema = instant_fps if fps_ema == 0.0 else fps_ema * 0.9 + instant_fps * 0.1

            frame_ms = (now - frame_start) * 1000.0
            frame_ms_ema = frame_ms if frame_ms_ema == 0.0 else frame_ms_ema * 0.9 + frame_ms * 0.1

            cv2.putText(canvas, f"FPS {fps_ema:5.1f}  frame {frame_ms_ema:5.1f} ms",
                        (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                        (255, 255, 255), 2, lineType=cv2.LINE_AA)

            vcam.send(canvas)
            vcam.sleep_until_next_frame()

            cv2.imshow("VTuber Step 2 - local preview", canvas)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
