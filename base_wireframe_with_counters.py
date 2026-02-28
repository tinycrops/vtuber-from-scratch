from pathlib import Path
from urllib.request import urlretrieve
import time

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = Path(__file__).parent / "models" / "face_landmarker.task"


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
            ok, _ = cap.read()
            if ok:
                print(f"Using camera index {idx}")
                return cap
        cap.release()
    raise RuntimeError("No working camera found. Check webcam permissions/device access.")


def draw_wireframe(frame, face_landmarks) -> None:
    h, w = frame.shape[:2]
    for connection in vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION:
        start = face_landmarks[connection.start]
        end = face_landmarks[connection.end]
        x1, y1 = int(start.x * w), int(start.y * h)
        x2, y2 = int(end.x * w), int(end.y * h)
        cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 1, lineType=cv2.LINE_AA)


def main() -> None:
    model_path = ensure_model()
    cap = open_first_camera()

    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
    )

    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        frame_count = 0
        fps_ema = 0.0
        frame_ms_ema = 0.0
        last_tick = time.perf_counter()

        while cap.isOpened():
            frame_start = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_image)

            for face in result.face_landmarks:
                draw_wireframe(frame, face)

            frame_count += 1
            now = time.perf_counter()
            dt = max(now - last_tick, 1e-6)
            last_tick = now

            instant_fps = 1.0 / dt
            fps_ema = instant_fps if fps_ema == 0.0 else fps_ema * 0.9 + instant_fps * 0.1

            frame_ms = (now - frame_start) * 1000.0
            frame_ms_ema = frame_ms if frame_ms_ema == 0.0 else frame_ms_ema * 0.9 + frame_ms * 0.1

            cv2.putText(
                frame,
                f"frame {frame_count}",
                (16, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (255, 255, 255),
                2,
                lineType=cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"FPS {fps_ema:5.1f}  frame {frame_ms_ema:5.1f} ms",
                (16, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (255, 255, 255),
                2,
                lineType=cv2.LINE_AA,
            )

            cv2.imshow("VTuber Base Layer - Wireframe", frame)
            if cv2.waitKey(1) & 0xFF == 27:  # ESC
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
