#!/usr/bin/env python3
"""Convert MediaPipe's face landmark (with iris) TFLite model to ONNX.

NOT run in CI and not downloaded automatically: run once by hand, then copy the
result to ~/.local/share/nv-broadcast/models/face_landmarks_with_iris.onnx.

    pip install tf2onnx tensorflow onnx
    python scripts/convert_face_mesh.py face_landmark_with_attention.tflite out.onnx

Output contract expected by nvb-video (crates/nvb-video/src/face.rs):
  input  : float32 [1,192,192,3] (NHWC) or [1,3,192,192], RGB in 0..1
  output : one tensor with 478*3 values (x, y, z in 192x192 crop pixels)
           one tensor with 1 value (face presence probability, already sigmoid)
"""
import sys


def main(src: str, dst: str) -> int:
    import onnx
    import tf2onnx

    model, _ = tf2onnx.convert.from_tflite(src, opset=15)
    onnx.save(model, dst)
    print(f"wrote {dst}; verify output shapes: 1434 landmarks + 1 score")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(__doc__)
        raise SystemExit(2)
    raise SystemExit(main(*sys.argv[1:]))
