"""
frame_sampler.py
Samples a video at 1 FPS and writes frames to disk as numbered JPEGs.
This is a pre-processing utility -- main_vision.py consumes the resulting
folder of frames.

Usage:
    python frame_sampler.py path/to/video.mp4 ./frames
"""

import sys
import os
import cv2


def sample_video(video_path: str, out_dir: str, fps: int = 1):
    os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_interval = max(1, round(native_fps / fps))

    frame_idx = 0
    saved_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % frame_interval == 0:
            out_path = os.path.join(out_dir, f"frame_{saved_idx:05d}.jpg")
            cv2.imwrite(out_path, frame)
            saved_idx += 1
        frame_idx += 1

    cap.release()
    print(f"Saved {saved_idx} frames (~{fps} fps) to {out_dir}")
    return saved_idx


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python frame_sampler.py <video_path> <out_dir> [fps]")
        sys.exit(1)
    video_path = sys.argv[1]
    out_dir = sys.argv[2]
    fps = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    sample_video(video_path, out_dir, fps)
