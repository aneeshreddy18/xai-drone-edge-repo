"""Static post-training INT8 quantisation (QDQ) of the FP32 ONNX detector.

    python -m edgexai.quantize --fp32 models/fp32.onnx --out models/int8.onnx \
        --calib-dir data/visdrone/images/train --n-calib 200

Choices worth knowing about
---------------------------
* QDQ format, per-channel INT8 weights, UINT8 activations (best-supported on x86 and ARM).
* Calibration images are letterboxed and normalised by the *same* functions used at
  inference time, so calibration statistics match deployment.
* ``--exclude decode`` (default) keeps the Detect head's final 1x1 convs **and the whole
  box-decode tail** (DFL, anchors, strides, the final Concat) in FP32. This is not optional
  polish: the exported graph ends in a Concat of box coordinates (0..640) and class scores
  (0..1). Quantised with one shared scale (~2.5), every class score rounds to 0 and the INT8
  model detects nothing. ``--exclude none`` reproduces that failure.
* Histogram calibration (percentile / entropy) is run in chunks so memory stays flat; ORT's
  stock implementation keeps every calibration image's activations in RAM at once.
* Ultralytics metadata (class names, imgsz, stride) is copied to the INT8 model so
  Ultralytics' own validator and our detector can load it unchanged.
"""

from __future__ import annotations

import argparse
import random
import re
import tempfile
from pathlib import Path

import cv2
import numpy as np


def _calib_files(calib_dir: str, n: int, seed: int) -> list[Path]:
    files = sorted(p for ext in ("*.jpg", "*.jpeg", "*.png") for p in Path(calib_dir).glob(ext))
    if not files:
        raise SystemExit(f"no images found in {calib_dir}")
    random.Random(seed).shuffle(files)
    return files[:n]


class LetterboxReader:
    """onnxruntime CalibrationDataReader using the project's own pre-processing."""

    def __init__(self, files: list[Path], input_name: str, size: tuple[int, int]):
        from .detector import letterbox, to_blob

        self.files, self.input_name, self.size = files, input_name, size
        self._lb, self._blob = letterbox, to_blob
        self._it = iter(self.files)

    def get_next(self):
        for f in self._it:
            img = cv2.imread(str(f))
            if img is None:
                continue
            lb, _ = self._lb(img, self.size)
            return {self.input_name: self._blob(lb)}
        return None

    def rewind(self):
        self._it = iter(self.files)


_BRANCH = re.compile(r"^/model\.\d+/(cv2|cv3)\.\d/(cv2|cv3)\.\d\.[01]/")


def head_exclusions(model, mode: str = "decode") -> list[str]:
    """Nodes to keep in FP32.

    decode: everything in the Detect module except the first two conv blocks of each branch
            (i.e. final 1x1 convs + DFL + decode + final Concat stay FP32).
    head:   the entire Detect module.
    """
    if mode == "none":
        return []
    idx = [int(m.group(1)) for n in model.graph.node if (m := re.match(r"^/model\.(\d+)/", n.name))]
    det = f"/model.{max(idx)}/"
    nodes = [n.name for n in model.graph.node if n.name.startswith(det)]
    if mode == "head":
        return nodes
    return [n for n in nodes if not _BRANCH.match(n)]


def _install_chunked_histogram_collect(chunk: int = 8) -> None:
    """Make ORT's Percentile/Entropy calibrators merge histograms every ``chunk`` images."""
    import onnxruntime.quantization.calibrate as cal

    if getattr(cal.HistogramCalibrater, "_edgexai_chunked", False):
        return

    def collect_data(self, data_reader):
        out_names = [o.name for o in self.infer_session.get_outputs()]
        in_names = {i.name for i in self.infer_session.get_inputs()}
        buf: list[list] = []

        def flush():
            merged: dict = {}
            for outs in buf:
                for name, v in zip(out_names, outs):
                    if name in self.tensors_to_calibrate:
                        merged.setdefault(name, []).append(v)
            if not self.collector:
                self.collector = cal.HistogramCollector(
                    method=self.method, symmetric=self.symmetric, num_bins=self.num_bins,
                    num_quantized_bins=self.num_quantized_bins, percentile=self.percentile, scenario=self.scenario,
                )  # fmt: skip
            self.collector.collect(merged)
            buf.clear()

        seen = 0
        while True:
            inputs = data_reader.get_next()
            if not inputs:
                break
            outs = self.infer_session.run(None, inputs)
            buf.append([o.copy() if n in in_names else o for n, o in zip(out_names, outs)])
            seen += 1
            if len(buf) >= chunk:
                flush()
        if seen == 0:
            raise ValueError("No calibration data was collected.")
        if buf:
            flush()
        self.clear_collected_data()

    cal.HistogramCalibrater.collect_data = collect_data
    cal.HistogramCalibrater._edgexai_chunked = True


def copy_metadata(src: str, dst: str) -> None:
    import onnx

    s, d = onnx.load(src, load_external_data=False), onnx.load(dst)
    del d.metadata_props[:]
    d.metadata_props.extend(s.metadata_props)
    onnx.save(d, dst)


def quantize(fp32: str, out: str, calib_dir: str, n_calib=200, method="percentile", exclude="decode", seed=0) -> Path:
    import onnx
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    meth = {
        "minmax": CalibrationMethod.MinMax,
        "entropy": CalibrationMethod.Entropy,
        "percentile": CalibrationMethod.Percentile,
    }[method]

    sess = ort.InferenceSession(fp32, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    size = (int(inp.shape[2]), int(inp.shape[3]))
    reader = LetterboxReader(_calib_files(calib_dir, n_calib, seed), inp.name, size)

    _install_chunked_histogram_collect()
    model = onnx.load(fp32, load_external_data=False)
    nodes_to_exclude = head_exclusions(model, exclude)

    out_p = Path(out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        pre = str(Path(td) / "pre.onnx")
        try:  # recommended by ORT; harmless if the graph is already clean
            quant_pre_process(fp32, pre, skip_symbolic_shape=True)
            src = pre
        except Exception as e:  # noqa: BLE001
            print(f"[quantize] quant_pre_process skipped: {e}")
            src = fp32
        quantize_static(
            src, str(out_p), reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            calibrate_method=meth,
            nodes_to_exclude=nodes_to_exclude,
            extra_options={"ActivationSymmetric": False, "WeightSymmetric": True},
        )  # fmt: skip
    copy_metadata(fp32, str(out_p))
    print(f"[quantize] {method} calibration on {n_calib} imgs, excluded {len(nodes_to_exclude)} nodes")
    return out_p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32", required=True)
    ap.add_argument("--out", default="models/int8.onnx")
    ap.add_argument("--calib-dir", required=True, help="folder of representative images (use the TRAIN split)")
    ap.add_argument("--n-calib", type=int, default=200)
    ap.add_argument("--method", choices=["minmax", "entropy", "percentile"], default="percentile")
    ap.add_argument("--exclude", choices=["none", "decode", "head"], default="decode")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    p = quantize(a.fp32, a.out, a.calib_dir, a.n_calib, a.method, a.exclude, a.seed)
    print(f"wrote {p} ({p.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
