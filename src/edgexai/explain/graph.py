"""Expose the feature maps that feed the Detect head as extra ONNX graph outputs.

For YOLOv8/YOLO11 the three neck outputs P3/P4/P5 (strides 8/16/32) are the inputs of the
first conv of each ``cv2.<i>`` Detect branch. We read them straight off the graph so the
same code works for the FP32 model and the QDQ INT8 model:

* FP32: the tensor is the float output of the last C2f block.
* INT8: the tensor is the ``*_DequantizeLinear_Output`` that the quantised head actually
  consumes, i.e. the activation *after* INT8 rounding. That is exactly "what the INT8
  model sees" at that layer.

Output 0 of the modified model is untouched, so it is a drop-in replacement for detection.
"""

from __future__ import annotations

import re
from pathlib import Path

HEAD_PAT = re.compile(r"^/model\.(\d+)/cv2\.(\d)/cv2\.\2\.0/conv/Conv$")


def find_head_inputs(model) -> list[str]:
    """Tensor names feeding the Detect head at P3, P4, P5 (in that order)."""
    found: dict[int, str] = {}
    for n in model.graph.node:
        m = HEAD_PAT.match(n.name)
        if m:
            found[int(m.group(2))] = n.input[0]
    if len(found) < 3:
        sample = [n.name for n in model.graph.node if n.name.startswith("/model.")][-12:]
        raise RuntimeError(
            "Could not locate the Detect-head inputs (expected nodes like "
            f"'/model.22/cv2.0/cv2.0.0/conv/Conv'). Last model.* nodes: {sample}"
        )
    return [found[i] for i in sorted(found)]


def add_explain_outputs(src: str | Path, dst: str | Path) -> list[str]:
    """Write ``dst`` = ``src`` plus P3/P4/P5 activations as outputs 1..3. Returns the tensor names."""
    import onnx
    from onnx import TensorProto, helper

    m = onnx.load(str(src))
    names = find_head_inputs(m)
    existing = {o.name for o in m.graph.output}
    for t in names:
        if t not in existing:
            m.graph.output.append(helper.make_tensor_value_info(t, TensorProto.FLOAT, None))
    onnx.save(m, str(dst))
    return names


def explain_path(model_path: str | Path) -> Path:
    p = Path(model_path)
    return p.with_name(p.stem + ".explain.onnx")


def ensure_explain_model(model_path: str | Path) -> Path:
    """Create ``<name>.explain.onnx`` next to the model if it does not exist yet."""
    out = explain_path(model_path)
    if not out.exists():
        add_explain_outputs(model_path, out)
    return out


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Create <model>.explain.onnx next to each given model (needed by the API/demo).")
    ap.add_argument("models", nargs="+")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for m in a.models:
        out = explain_path(m)
        if out.exists() and not a.force:
            print(f"exists: {out}")
            continue
        names = add_explain_outputs(m, out)
        print(f"wrote {out}  (extra outputs: {names})")


if __name__ == "__main__":
    main()
