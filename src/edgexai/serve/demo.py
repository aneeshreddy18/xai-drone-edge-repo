"""Gradio demo: FP32 and INT8 side by side with EigenCAM maps and an agreement score."""

from __future__ import annotations

import cv2
import numpy as np

from ..pipeline import map_agreement


def build_demo(get_engines):
    import gradio as gr

    def run(image_rgb, conf, show_map):
        if image_rgb is None:
            return None, None, "Upload an image."
        eng = get_engines()
        img = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        res = {k: e.run(img, conf=conf, explain=bool(show_map) and e.explain is not None) for k, e in eng.items()}
        panels = {k: cv2.cvtColor(r.overlay, cv2.COLOR_BGR2RGB) for k, r in res.items()}
        lines = []
        for k, r in res.items():
            t = r.timings_ms
            lines.append(f"**{k.upper()}**: {len(r.detections)} detections, {t['infer']:.1f} ms inference ({t['total']:.1f} ms total incl. pre/post/explain)")
        if show_map and all(r.cam is not None for r in res.values()) and len(res) == 2:
            a = map_agreement(res["fp32"].cam, res["int8"].cam)
            lines.append(f"**EigenCAM agreement FP32 vs INT8**: Spearman {a['spearman']:.3f}, top-5% IoU {a['iou5']:.3f}, top-20% IoU {a['iou20']:.3f}")
        return panels.get("fp32"), panels.get("int8"), "\n\n".join(lines)

    with gr.Blocks(title="Does INT8 change what a drone detector looks at?") as demo:
        gr.Markdown("# Does INT8 change what a drone detector looks at?\nUpload an aerial image. Left: FP32. Right: INT8. Heat = EigenCAM (where the network's feature maps respond most).")
        with gr.Row():
            inp = gr.Image(type="numpy", label="Aerial image")
            with gr.Column():
                conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05, label="Confidence threshold")
                show = gr.Checkbox(value=True, label="Show EigenCAM explanation")
                btn = gr.Button("Run", variant="primary")
        with gr.Row():
            o1 = gr.Image(label="FP32")
            o2 = gr.Image(label="INT8")
        txt = gr.Markdown()
        btn.click(run, [inp, conf, show], [o1, o2, txt])
    return demo
