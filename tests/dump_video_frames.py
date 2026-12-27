#!/usr/bin/env python3
"""Writes the frames the Qwen3.8 input frontend takes from a video, at the video's own size, for
ananke/tools/qwen_export/capture_hf_oracle.py --video-frames: the oracle must see the pixels the frontend
decoded (colour conversion differs between decoders), not another decoder's.

    python3 tests/dump_video_frames.py VIDEO OUT.npz

Needs build/test_qwen3_5_video_decode (make test_qwen3_5_video_decode).
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / "ananke" / "tools" / "qwen35_export"))
import video_reference as reference  # noqa: E402

DECODER = ROOT / "build/test_qwen3_5_video_decode"


def main():
    video, output = Path(sys.argv[1]), Path(sys.argv[2])
    width, height, total, fps = subprocess.run([str(DECODER), "info", str(video)], check=True, capture_output=True,
                                               text=True).stdout.split()
    width, height, total, fps = int(width), int(height), int(total), float(fps)
    indices = reference.sample_indices(total, fps)
    with tempfile.TemporaryDirectory() as directory:
        raw = Path(directory) / "frames.rgb"
        subprocess.run([str(DECODER), "frames", str(video), str(height), str(width), str(raw), *map(str, indices)],
                       check=True)
        frames = np.fromfile(raw, np.uint8).reshape(len(indices), height, width, 3)
    np.savez_compressed(output, frames=frames, indices=indices, total_frames=total, fps=fps)
    print(f"{len(indices)} of {total} frames at {fps:.3f} fps, {width}x{height}: {output}")


if __name__ == "__main__":
    main()
