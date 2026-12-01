#!/usr/bin/env python3
"""Convert the face landmark model inside MediaPipe's face_landmarker.task to ONNX.

Run once by hand (it needs the TensorFlow converter, which is not a runtime
dependency). With no arguments it reads and writes the Broadcast models folder:

    uv run --no-project --python 3.12 --with "tensorflow-cpu==2.16.*" --with "tf2onnx==1.16.1" --with "onnx==1.16.*" --with "numpy<2" python scripts/convert_face_mesh.py

Optional: python scripts/convert_face_mesh.py [face_landmarker.task] [out.onnx]

Output used by nvb-video (crates/nvb-video/src/face.rs):
  input  : float32 [1,256,256,3], RGB in 0..1
  outputs: 478*3 values (x, y, z in crop pixels), then a face-presence logit
"""
import os
import sys
import tempfile
import zipfile
from pathlib import Path

MEMBER = "face_landmarks_detector.tflite"


def models_dir() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(base) / "nv-broadcast" / "models"


def main(argv: list[str]) -> int:
    if len(argv) > 2 or any(a in ("-h", "--help") for a in argv):
        print(__doc__)
        return 2
    task = Path(argv[0]) if argv else models_dir() / "face_landmarker.task"
    out = Path(argv[1]) if len(argv) > 1 else models_dir() / "face_landmarks_with_iris.onnx"
    if not task.is_file():
        print(f"missing {task}; run: nvb-cli download-models --model face_landmarker")
        return 1

    import onnx
    import tf2onnx

    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(task) as archive:
        tflite = archive.extract(MEMBER, tmp)
        model, _ = tf2onnx.convert.from_tflite(tflite, opset=15)
    onnx.save(model, out)
    print(f"wrote {out}")
    for kind, values in (("input", model.graph.input), ("output", model.graph.output)):
        for v in values:
            shape = [d.dim_value for d in v.type.tensor_type.shape.dim]
            print(f"  {kind} {v.name}: {shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
