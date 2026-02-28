"""
Record a short webcam clip for offline benchmarking.
Usage: python3 record_benchmark_clip.py
Output: benchmark_clip.avi  (640x480, ~4 seconds, MJPG)
"""
import sys
import time
from pathlib import Path

import cv2

DURATION = 4.0
WIDTH, HEIGHT = 640, 480
OUTPUT = Path(__file__).parent / "benchmark_clip.avi"
WARMUP_SECS = 2.0   # show live preview for this long so sensor can stabilize


def open_camera() -> cv2.VideoCapture:
    for idx in range(6):
        cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, _ = cap.read()
        if ok:
            print(f"Camera index {idx}  ({WIDTH}x{HEIGHT})")
            return cap
        cap.release()
    sys.exit("No working camera found.")


def main() -> None:
    cap = open_camera()

    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    reported_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    writer = cv2.VideoWriter(str(OUTPUT), fourcc, reported_fps, (WIDTH, HEIGHT))
    if not writer.isOpened():
        cap.release()
        sys.exit(f"VideoWriter failed — check codec support.")

    # --- warm-up: display live feed until sensor exposure stabilises ---
    print(f"Warming up for {WARMUP_SECS:.0f}s  (get in position)…")
    warmup_end = time.perf_counter() + WARMUP_SECS
    while time.perf_counter() < warmup_end:
        ok, frame = cap.read()
        if not ok:
            continue
        frame = cv2.flip(frame, 1)
        remaining = warmup_end - time.perf_counter()
        cv2.putText(frame, f"Get ready…  starting in {remaining:.1f}s", (16, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2, cv2.LINE_AA)
        cv2.imshow("Recorder", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            cap.release()
            writer.release()
            cv2.destroyAllWindows()
            sys.exit("Cancelled.")

    # --- recording ---
    print(f"Recording {DURATION}s…  (ESC to stop early)")
    start = time.perf_counter()
    frames_written = 0

    while True:
        elapsed = time.perf_counter() - start
        if elapsed >= DURATION:
            break
        ok, frame = cap.read()
        if not ok:
            sys.exit("Camera read failed mid-recording.")
        frame = cv2.flip(frame, 1)
        writer.write(frame)
        frames_written += 1

        remaining = max(0.0, DURATION - elapsed)
        cv2.putText(frame, f"Recording  {remaining:.1f}s left", (16, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 220), 2, cv2.LINE_AA)
        cv2.imshow("Recorder", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    # Validate the file is readable before declaring success.
    verify = cv2.VideoCapture(str(OUTPUT))
    ok, _ = verify.read()
    verify.release()
    if not ok:
        sys.exit(f"ERROR: {OUTPUT} is not readable — recording failed.")

    size_kb = OUTPUT.stat().st_size // 1024
    print(f"OK  {frames_written} frames  {size_kb} KB  → {OUTPUT}")
    print("Ready:  python3 benchmark.py")


if __name__ == "__main__":
    main()
