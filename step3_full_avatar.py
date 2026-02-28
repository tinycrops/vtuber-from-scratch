"""
step3_full_avatar.py — Full 2D VTuber avatar over a green screen.

Character: anime-style, violet hair, amethyst eyes.
Animated features: jaw (open/close), eye blinks, eyebrows, blush, mouth.

Face tracking drives EXPRESSIONS only — avatar position is fixed to canvas
center (standard VTuber behaviour).  Expression features (eyes, brows, mouth)
are translated by the same offset so they stay inside the avatar face.
"""
from pathlib import Path
from urllib.request import urlretrieve
import math
import time
import re
import os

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

VCAM_DEVICE = os.getenv("VCAM_DEVICE") or None
NO_VCAM = os.getenv("NO_VCAM", "").lower() in ("1", "true", "yes")
WIDTH, HEIGHT = 1280, 720
GREEN_BG = (0, 255, 0)

# Fixed canvas position for the avatar (center + slightly down for hair room)
AVATAR_X = WIDTH  // 2
AVATAR_Y = round(HEIGHT * 0.54)   # 389 px — hair fits above, chin fits below

# ── landmark indices ──────────────────────────────────────────────────────────
L_EYE_OUT,  L_EYE_IN   = 33,  133
R_EYE_OUT,  R_EYE_IN   = 263, 362
L_BROW_IN,  L_BROW_OUT = 55,   70
R_BROW_IN,  R_BROW_OUT = 285, 300
NOSE_TIP = 1
CHIN     = 152
L_CHEEK, R_CHEEK     = 234, 454
MOUTH_L, MOUTH_R     = 61,  291
MOUTH_TOP, MOUTH_BOT = 13,  14

# ── colour palette (BGR) ──────────────────────────────────────────────────────
C_SKIN    = (210, 178, 218)   # warm lavender-pink skin
C_HAIR    = ( 58,  22, 145)   # deep indigo-violet hair
C_HAIR_HI = (105,  60, 195)   # hair highlight
C_SCLERA  = (248, 242, 255)   # eye white (faint lavender tint)
C_IRIS    = (190, 105, 185)   # violet iris outer
C_IRIS2   = (220, 140, 210)   # iris inner lighter ring
C_PUPIL   = ( 22,  10,  38)   # near-black pupil
C_BROW    = ( 48,  18, 115)   # dark eyebrow
C_LIP     = (255, 180, 205)   # lip pink
C_MOUTH   = ( 45,  30,  85)   # mouth interior
C_BLUSH   = (155, 115, 215)   # cheek blush


# ── model / camera ────────────────────────────────────────────────────────────

def ensure_model() -> Path:
    if not MODEL_PATH.exists():
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading model to {MODEL_PATH} …")
        urlretrieve(MODEL_URL, MODEL_PATH)
    return MODEL_PATH


def _video_device_nodes(max_index: int = 12) -> list[Path]:
    nodes = sorted(Path("/dev").glob("video*"), key=lambda p: int(re.sub(r"\D", "", p.name) or 10**9))
    return [p for p in nodes if p.name[5:].isdigit() and int(p.name[5:]) < max_index]


def _device_name(node: Path) -> str:
    name_file = Path("/sys/class/video4linux") / node.name / "name"
    try:
        return name_file.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def open_first_camera(max_index: int = 12) -> cv2.VideoCapture:
    nodes = _video_device_nodes(max_index=max_index)
    if not nodes:
        raise RuntimeError("No /dev/video* devices found.")

    def node_index(node: Path) -> int:
        return int(node.name[5:])

    def is_virtual(node: Path) -> bool:
        nm = _device_name(node).lower()
        return any(t in nm for t in ("loopback", "virtual", "dummy", "obs"))

    # Try physical cameras first, then fall back to any remaining node.
    ordered_nodes = [n for n in nodes if not is_virtual(n)] + [n for n in nodes if is_virtual(n)]

    for node in ordered_nodes:
        cap = cv2.VideoCapture(node_index(node))
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
                dev_name = _device_name(node) or "unknown"
                print(f"Using camera device {node} ({dev_name})")
                return cap
        cap.release()
    raise RuntimeError("No working camera found.")


# ── small helpers ─────────────────────────────────────────────────────────────

def get_bs(blendshapes, name: str) -> float:
    for b in blendshapes:
        if b.category_name == name:
            return b.score
    return 0.0


def _rot(dx, dy, cx, cy, c, s):
    """Rotate offset (dx, dy) around (cx, cy); c/s = cos/sin of roll."""
    return (round(cx + dx * c - dy * s),
            round(cy + dx * s + dy * c))


# ── face geometry ─────────────────────────────────────────────────────────────

def face_transform(lmk, w, h):
    """Return (cx, cy, scale, roll_rad) of the detected face in camera space.

    scale = inter-eye-outer distance (pixels) — sizing reference.
    cx/cy = face centre in camera space (NOT used for avatar position).
    """
    lx = lmk[L_EYE_OUT].x * w;  ly = lmk[L_EYE_OUT].y * h
    rx = lmk[R_EYE_OUT].x * w;  ry = lmk[R_EYE_OUT].y * h
    scale = math.hypot(rx - lx, ry - ly)
    roll  = math.atan2(ry - ly, rx - lx)
    ex, ey = (lx + rx) * 0.5, (ly + ry) * 0.5
    nx, ny = lmk[NOSE_TIP].x * w, lmk[NOSE_TIP].y * h
    cx = round(ex * 0.6 + nx * 0.4)
    cy = round(ey * 0.7 + ny * 0.3)
    return cx, cy, scale, roll


# ── drawing functions ─────────────────────────────────────────────────────────

def draw_hair_back(canvas, cx, cy, sc, roll):
    hw  = round(sc * 2.3)
    hh  = round(sc * 2.95)
    hcy = round(cy - sc * 0.08)
    deg = math.degrees(roll)
    cv2.ellipse(canvas, (cx, hcy), (hw, hh), deg, 0, 360, C_HAIR, -1, cv2.LINE_AA)
    # glossy highlight arc
    cv2.ellipse(canvas, (cx, hcy), (round(hw * 0.55), round(hh * 0.3)),
                deg - 30, 230, 310, C_HAIR_HI, round(sc * 0.12), cv2.LINE_AA)


def draw_face_oval(canvas, cx, cy, sc, roll):
    fw = round(sc * 1.92)
    fh = round(sc * 2.55)
    deg = math.degrees(roll)
    cv2.ellipse(canvas, (cx, cy), (fw, fh), deg, 0, 360, C_SKIN, -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (cx, cy), (fw, fh), deg, 20, 160, (178, 146, 188), 3, cv2.LINE_AA)


def draw_hair_bangs(canvas, cx, cy, sc, roll):
    c, s = math.cos(roll), math.sin(roll)
    def r(dx, dy): return _rot(dx, dy, cx, cy, c, s)

    cv2.fillPoly(canvas, [np.array([
        r(-sc * 0.35, -sc * 2.05), r(sc * 0.35, -sc * 2.05),
        r( sc * 0.18, -sc * 1.38), r(-sc * 0.18, -sc * 1.38),
    ], np.int32)], C_HAIR)

    cv2.fillPoly(canvas, [np.array([
        r(-sc * 1.70, -sc * 1.82), r(-sc * 0.42, -sc * 2.08),
        r(-sc * 0.38, -sc * 1.32), r(-sc * 1.52, -sc * 1.48),
    ], np.int32)], C_HAIR)

    cv2.fillPoly(canvas, [np.array([
        r(sc * 1.70, -sc * 1.82), r(sc * 0.42, -sc * 2.08),
        r(sc * 0.38, -sc * 1.32), r(sc * 1.52, -sc * 1.48),
    ], np.int32)], C_HAIR)


def _draw_eye(canvas, ex, ey, eye_r, blink, roll_deg):
    eye_h = max(1, round(eye_r * (1.0 - 0.93 * blink)))
    cv2.ellipse(canvas, (ex, ey), (eye_r, eye_h), roll_deg, 0, 360, C_SCLERA, -1, cv2.LINE_AA)
    if eye_h > 3:
        ir  = round(eye_r * 0.66)
        ih  = min(ir, eye_h - 1)
        cv2.ellipse(canvas, (ex, ey), (ir, ih), roll_deg, 0, 360, C_IRIS,  -1, cv2.LINE_AA)
        ir2 = round(ir * 0.55)
        ih2 = min(ir2, ih - 1)
        if ih2 > 1:
            cv2.ellipse(canvas, (ex, ey), (ir2, ih2), roll_deg, 0, 360, C_IRIS2, -1, cv2.LINE_AA)
        pr = min(max(3, round(ir * 0.48)), eye_h)
        cv2.circle(canvas, (ex, ey), pr, C_PUPIL, -1, cv2.LINE_AA)
        hx = ex + max(2, round(eye_r * 0.26))
        hy = ey - max(2, round(eye_h * 0.30))
        cv2.circle(canvas, (hx, hy), max(2, round(pr * 0.48)), (255, 255, 255), -1)
        hx2 = ex - max(1, round(eye_r * 0.14))
        hy2 = ey + max(1, round(eye_h * 0.18))
        cv2.circle(canvas, (hx2, hy2), max(1, round(pr * 0.26)), (210, 205, 230), -1)
    cv2.ellipse(canvas, (ex, ey), (eye_r + 1, eye_h + 1), roll_deg, 195, 345, C_BROW, 2, cv2.LINE_AA)


def draw_eyes(canvas, lmk, blendshapes, sc, w, h, roll, dx, dy):
    eye_r    = max(8, round(sc * 0.33))
    roll_deg = math.degrees(roll)
    blink_l  = get_bs(blendshapes, 'eyeBlinkLeft')
    blink_r  = get_bs(blendshapes, 'eyeBlinkRight')
    lx = round((lmk[L_EYE_OUT].x + lmk[L_EYE_IN].x) / 2 * w) + dx
    ly = round((lmk[L_EYE_OUT].y + lmk[L_EYE_IN].y) / 2 * h) + dy
    rx = round((lmk[R_EYE_OUT].x + lmk[R_EYE_IN].x) / 2 * w) + dx
    ry = round((lmk[R_EYE_OUT].y + lmk[R_EYE_IN].y) / 2 * h) + dy
    _draw_eye(canvas, lx, ly, eye_r, blink_l, roll_deg)
    _draw_eye(canvas, rx, ry, eye_r, blink_r, roll_deg)


def draw_eyebrows(canvas, lmk, sc, w, h, dx, dy):
    thick = max(3, round(sc * 0.068))
    lift  = round(sc * 0.05)
    li = (round(lmk[L_BROW_IN ].x * w) + dx, round(lmk[L_BROW_IN ].y * h) + dy - lift)
    lo = (round(lmk[L_BROW_OUT].x * w) + dx, round(lmk[L_BROW_OUT].y * h) + dy - lift)
    ri = (round(lmk[R_BROW_IN ].x * w) + dx, round(lmk[R_BROW_IN ].y * h) + dy - lift)
    ro = (round(lmk[R_BROW_OUT].x * w) + dx, round(lmk[R_BROW_OUT].y * h) + dy - lift)
    cv2.line(canvas, lo, li, C_BROW, thick, cv2.LINE_AA)
    cv2.line(canvas, ro, ri, C_BROW, thick, cv2.LINE_AA)


def draw_blush(canvas, lmk, sc, w, h, dx, dy):
    br  = max(6, round(sc * 0.33))
    lx  = round(lmk[L_CHEEK].x * w) + dx
    ly  = round(lmk[L_CHEEK].y * h) + dy - round(sc * 0.1)
    rx  = round(lmk[R_CHEEK].x * w) + dx
    ry  = round(lmk[R_CHEEK].y * h) + dy - round(sc * 0.1)
    overlay = canvas.copy()
    cv2.ellipse(overlay, (lx, ly), (br, round(br * 0.55)), 0, 0, 360, C_BLUSH, -1, cv2.LINE_AA)
    cv2.ellipse(overlay, (rx, ry), (br, round(br * 0.55)), 0, 0, 360, C_BLUSH, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.32, canvas, 0.68, 0, canvas)


def draw_mouth(canvas, lmk, smooth_open, w, h, dx, dy):
    lx = lmk[MOUTH_L  ].x * w + dx;  ly = lmk[MOUTH_L  ].y * h + dy
    rx = lmk[MOUTH_R  ].x * w + dx;  ry = lmk[MOUTH_R  ].y * h + dy
    tx = lmk[MOUTH_TOP].x * w + dx;  ty = lmk[MOUTH_TOP].y * h + dy
    bx = lmk[MOUTH_BOT].x * w + dx;  by = lmk[MOUTH_BOT].y * h + dy
    cx = round((lx + rx) * 0.5)
    cy = round((ty + by) * 0.5)
    mw = math.hypot(rx - lx, ry - ly)
    if mw < 2:
        return
    angle = math.degrees(math.atan2(ry - ly, rx - lx))
    hw = max(10, round(mw * 0.44))
    hh = max(2,  round(2 + smooth_open * hw * 0.55))
    cv2.ellipse(canvas, (cx, cy), (hw, hh), angle, 0, 360, C_MOUTH, -1, cv2.LINE_AA)
    cv2.ellipse(canvas, (cx, cy), (hw, hh), angle, 0, 360, C_LIP,    2, cv2.LINE_AA)
    if smooth_open < 0.08:
        cv2.line(canvas, (cx - hw + 2, cy), (cx + hw - 2, cy), (255, 200, 220), 2, cv2.LINE_AA)


def draw_idle_avatar(canvas):
    sc = 112
    cx, cy = AVATAR_X, AVATAR_Y
    draw_hair_back(canvas, cx, cy, sc, 0.0)
    draw_face_oval(canvas, cx, cy, sc, 0.0)

    eye_r = max(8, round(sc * 0.33))
    eye_y = cy - round(sc * 0.26)
    eye_dx = round(sc * 0.62)
    _draw_eye(canvas, cx - eye_dx, eye_y, eye_r, 0.0, 0.0)
    _draw_eye(canvas, cx + eye_dx, eye_y, eye_r, 0.0, 0.0)

    brow_y = eye_y - round(sc * 0.36)
    cv2.line(canvas, (cx - eye_dx - eye_r, brow_y), (cx - eye_dx + eye_r, brow_y), C_BROW, 4, cv2.LINE_AA)
    cv2.line(canvas, (cx + eye_dx - eye_r, brow_y), (cx + eye_dx + eye_r, brow_y), C_BROW, 4, cv2.LINE_AA)

    mouth_y = cy + round(sc * 0.38)
    cv2.line(canvas, (cx - round(sc * 0.26), mouth_y), (cx + round(sc * 0.26), mouth_y), C_LIP, 3, cv2.LINE_AA)
    draw_hair_bangs(canvas, cx, cy, sc, 0.0)


def draw_avatar(canvas, lmk, blendshapes, smooth_open, w, h):
    cx, cy, sc, roll = face_transform(lmk, w, h)

    # Clamp scale so the avatar stays within the canvas at both extremes
    sc = max(80, min(sc, 145))

    # Avatar is always drawn at the fixed canvas anchor.
    # dx/dy translate landmark-derived feature positions to match.
    ax, ay = AVATAR_X, AVATAR_Y
    dx, dy = ax - cx, ay - cy

    draw_hair_back(canvas, ax, ay, sc, roll)    # 1. hair behind face
    draw_face_oval(canvas, ax, ay, sc, roll)    # 2. skin oval
    draw_blush(canvas, lmk, sc, w, h, dx, dy)  # 3. cheek blush
    draw_eyes(canvas, lmk, blendshapes, sc, w, h, roll, dx, dy)  # 4. eyes
    draw_eyebrows(canvas, lmk, sc, w, h, dx, dy)                 # 5. brows
    draw_mouth(canvas, lmk, smooth_open, w, h, dx, dy)           # 6. mouth
    draw_hair_bangs(canvas, ax, ay, sc, roll)   # 7. bangs in front


# ── main loop ─────────────────────────────────────────────────────────────────

def main() -> None:
    model_path = ensure_model()
    cap = open_first_camera()

    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        output_face_blendshapes=True,
    )

    green_template = np.full((HEIGHT, WIDTH, 3), GREEN_BG, dtype=np.uint8)
    canvas = green_template.copy()

    fps_ema      = 0.0
    frame_ms_ema = 0.0
    smooth_open  = 0.0
    last_tick    = time.perf_counter()

    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        vcam = None
        if not NO_VCAM:
            vcam = pyvirtualcam.Camera(width=WIDTH, height=HEIGHT, fps=30,
                                       device=VCAM_DEVICE, fmt=PixelFormat.BGR)
            print(f"Sending to virtual camera: {vcam.device}")
        else:
            print("NO_VCAM=1 set: virtual camera output disabled; showing local preview only.")

        while cap.isOpened():
            frame_start = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                break

            frame  = cv2.flip(frame, 1)
            rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_img)

            np.copyto(canvas, green_template)

            if result.face_landmarks and result.face_blendshapes:
                lmk     = result.face_landmarks[0]
                bshapes = result.face_blendshapes[0]
                jaw_open    = get_bs(bshapes, 'jawOpen')
                smooth_open = smooth_open * 0.7 + jaw_open * 0.3
                draw_avatar(canvas, lmk, bshapes, smooth_open, WIDTH, HEIGHT)
            else:
                draw_idle_avatar(canvas)
                cv2.putText(canvas, "NO FACE DETECTED",
                            (WIDTH // 2 - 210, HEIGHT // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3, cv2.LINE_AA)

            now  = time.perf_counter()
            dt   = max(now - last_tick, 1e-6)
            last_tick = now
            fps_ema      = 1/dt if fps_ema == 0 else fps_ema * 0.9 + 0.1 / dt
            frame_ms     = (now - frame_start) * 1000
            frame_ms_ema = frame_ms if frame_ms_ema == 0 else frame_ms_ema * 0.9 + frame_ms * 0.1

            cv2.putText(canvas, f"FPS {fps_ema:5.1f}  {frame_ms_ema:5.1f} ms",
                        (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                        (255, 255, 255), 2, cv2.LINE_AA)

            cv2.imshow("VTuber Step 3 — Full Avatar", canvas)
            if cv2.waitKey(1) & 0xFF == 27:
                break

            if vcam is not None:
                vcam.send(canvas)
                vcam.sleep_until_next_frame()

    if 'vcam' in locals() and vcam is not None:
        vcam.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
