#!/usr/bin/env python3
"""Benchmark VTuber pipeline variants with consistent camera/model settings.

This script targets repos similar to vtuber-from-scratch and benchmarks three
common variants out of the box:
- base              -> wireframe only
- base_hud          -> wireframe + text overlay (counter-like overhead)
- step2_mouth       -> wireframe + mouth feature overlay

Results are printed as a table and optionally written to JSON.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


@dataclass
class VariantResult:
    name: str
    frames: int
    elapsed_sec: float
    fps: float
    frame_ms: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark VTuber variant render paths")
    parser.add_argument("--repo", type=Path, required=True, help="Project root (contains base_wireframe.py)")
    parser.add_argument(
        "--variants",
        default="base,base_hud,step2_mouth",
        help="Comma-separated variants: base,base_hud,step2_mouth",
    )
    parser.add_argument("--frames", type=int, default=240, help="Frames per variant")
    parser.add_argument("--warmup", type=int, default=30, help="Warmup frames before timing")
    parser.add_argument("--width", type=int, default=1280, help="Capture width")
    parser.add_argument("--height", type=int, default=720, help="Capture height")
    parser.add_argument("--camera-index", type=int, default=-1, help="Camera index, -1 = first working")
    parser.add_argument("--json-out", type=Path, help="Optional output path for JSON results")
    return parser.parse_args()


def open_camera(index: int, width: int, height: int):
    indices = [index] if index >= 0 else list(range(6))
    for idx in indices:
        cap = cv2.VideoCapture(idx)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        ok, _ = cap.read()
        if ok:
            return cap, idx
        cap.release()
    raise RuntimeError("No working camera found")


def load_modules(repo: Path):
    sys.path.insert(0, str(repo))
    base = importlib.import_module("base_wireframe")
    step2 = None
    try:
        step2 = importlib.import_module("step2_avatar_mapper")
    except ModuleNotFoundError:
        pass
    return base, step2


def build_landmarker(model_path: Path):
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
    )
    return vision.FaceLandmarker.create_from_options(options)


def run_variant(name: str, cap, landmarker, base_mod, step2_mod, frames: int) -> VariantResult:
    done = 0
    t0 = time.perf_counter()
    while done < frames:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(mp_image)

        if result.face_landmarks:
            face = result.face_landmarks[0]
            base_mod.draw_wireframe(frame, face)

            if name == "step2_mouth" and step2_mod is not None:
                raw_open = step2_mod.lip_open_ratio(face, frame.shape[1], frame.shape[0])
                step2_mod.draw_mouth_feature(frame, face, raw_open)

        if name == "base_hud":
            cv2.putText(frame, f"frame {done + 1}", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, lineType=cv2.LINE_AA)
            cv2.putText(frame, "FPS 00.0  frame 00.0 ms", (16, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, lineType=cv2.LINE_AA)

        done += 1

    elapsed = time.perf_counter() - t0
    fps = done / elapsed if elapsed > 0 else 0.0
    frame_ms = 1000.0 / fps if fps > 0 else math.inf
    return VariantResult(name=name, frames=done, elapsed_sec=elapsed, fps=fps, frame_ms=frame_ms)


def main() -> int:
    args = parse_args()
    variant_names = [v.strip() for v in args.variants.split(",") if v.strip()]
    supported = {"base", "base_hud", "step2_mouth"}
    unknown = [v for v in variant_names if v not in supported]
    if unknown:
        print(f"Unsupported variants: {', '.join(unknown)}")
        print("Supported: base, base_hud, step2_mouth")
        return 2

    repo = args.repo.resolve()
    if not (repo / "base_wireframe.py").exists():
        print(f"Missing base_wireframe.py in repo: {repo}")
        return 2

    base_mod, step2_mod = load_modules(repo)
    model_path = base_mod.ensure_model()

    cap, cam_idx = open_camera(args.camera_index, args.width, args.height)
    print(f"camera_index={cam_idx}")
    print(f"frames_per_variant={args.frames}")

    results: list[VariantResult] = []
    with build_landmarker(model_path) as landmarker:
        # Warmup on actual pipeline.
        warmed = 0
        while warmed < args.warmup:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            _ = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            warmed += 1

        for name in variant_names:
            result = run_variant(name, cap, landmarker, base_mod, step2_mod, args.frames)
            if result.frames == 0:
                print(f"Variant {name} captured zero frames")
                cap.release()
                return 3
            results.append(result)

    cap.release()

    print("\nname         fps      ms/frame   frames   elapsed(s)")
    print("-----------  -------  ---------  -------  ----------")
    for r in results:
        print(f"{r.name:<11}  {r.fps:7.2f}  {r.frame_ms:9.2f}  {r.frames:7d}  {r.elapsed_sec:10.2f}")

    payload = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "repo": str(repo),
        "camera_index": cam_idx,
        "width": args.width,
        "height": args.height,
        "warmup": args.warmup,
        "frames_per_variant": args.frames,
        "results": [asdict(r) for r in results],
    }

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
