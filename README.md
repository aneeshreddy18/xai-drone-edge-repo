# Explainable drone object detector on the edge

**Does quantising a model change what it looks at?**

Everyone reports that INT8 is smaller, faster and loses a little accuracy. Almost nobody checks whether the
model's *reasoning* changed. This project fine-tunes YOLOv8n on [VisDrone](https://github.com/VisDrone/VisDrone-Dataset),
exports it to ONNX, quantises it to INT8, runs both on a CPU, and compares the **explanation maps** of the two models
with overlap metrics and a deletion test, each against a control that says how much movement counts as "no change".

```
VisDrone ──► fine-tune YOLOv8n ──► ONNX FP32 ──► INT8 (static PTQ, QDQ)
 (MLflow)         .pt                 │               │
                                      └──── same explainers ────┐
                                            EigenCAM  D-RISE    ▼
                                      FP32 map  vs  INT8 map  →  overlap · deletion test · controls
                                                      │
                              FastAPI + Gradio demo (onnxruntime only) ──► Docker
```

## Quick start

| Goal | Command |
|---|---|
| Everything on a GPU | open `notebooks/colab_pipeline.ipynb` in Colab (T4) |
| Locally | `make install && make data train export quantize bench compare` |
| Check the code path in 1–2 min, no GPU | `make smoke` (tiny slice, 1 epoch: numbers are meaningless) |
| Unit tests | `make test` |
| Demo | `make serve` → API on `:8000`, UI at `/demo` |
| Docker | `make docker && docker run --rm -p 8000:8000 drone-xai-edge` |
| Fill the results table below | `python -m edgexai.report --readme README.md` |

Training defaults: 2000 train images, 40 epochs, 640 px (a Colab T4 should take roughly 30–60 min; that is an estimate, not measured here). `make data TRAIN_N=0` uses all 6,471.

## Method

**Model.** YOLOv8n, fine-tuned from COCO weights on a VisDrone subset; baseline mAP is logged to MLflow
(`make mlflow-ui`). Export is static-shape (batch 1, 640 px) so the FP32 and INT8 graphs are structurally identical.

**Quantisation.** ONNX Runtime static post-training quantisation: QDQ format, per-channel INT8 weights, UINT8 activations,
percentile calibration on 200 *train* images (never val), pre-/post-processing shared with inference.

> **Trap this repo avoids.** An exported YOLOv8 graph ends in a `Concat` of box coordinates (0 to 640) and class scores (0 to 1).
> Quantised with one shared scale (about 2.5), every class score rounds to zero and **the INT8 model detects nothing**.
> `--exclude decode` (default) keeps the Detect head's final convs and the whole decode tail in FP32; `--exclude none` reproduces the failure.
> On a COCO-pretrained YOLOv8n checked against VisDrone images, "exclude none" gave 0 detections for MinMax, percentile and entropy calibration alike,
> while `decode` kept about 0.9 F1 against FP32 detections (24 images, so treat it as a sanity check). The backbone, the neck and the first two conv blocks of every head branch stay INT8.

**Explainers.** INT8 ONNX graphs have no gradients, so true Grad-CAM cannot run on them. Both explainers below are
gradient-free and run identically on FP32 and INT8, so any difference between the maps comes from the model, not from the explainer.

| | EigenCAM | D-RISE |
|---|---|---|
| Scope | image-level | per detection |
| How | first principal component of the three feature maps feeding the Detect head (for INT8: the *dequantised* tensor the quantised head actually consumes) | randomly mask the input N times, score `IoU(pred, target) × class score`, average the masks by that score |
| Cost | one forward pass | N forward passes (shared by all targets in the image) |
| Used for | the live demo and a cheap global view | the faithfulness claims (per-detection) |

> **EigenCAM is not target-specific.** It shows where the network's features respond, not what drives one particular detection.
> In the 20-image run its deletion AUC (0.93 to 0.95) was no better than a random map's (0.89), its peak was inside the target for only 7 to 8% of detections,
> and its own noise control was unstable (Spearman about 0 between FP32 and FP32 on a slightly noisy input). So EigenCAM is shown as a cheap global view, **its rows
> in the results are not evidence either way**, and every claim about *faithfulness* rests on D-RISE.

**Which detections are explained.** FP32 detections above the confidence threshold that INT8 *also* makes (same class, IoU ≥ 0.5),
so "different reasoning" is not confounded with "different output". The share of FP32 detections INT8 missed is reported next to the results.

**Metrics**

* *Agreement* between two maps: Spearman rank correlation (whole image and a window around the target), IoU of the top-5% pixels, IoU of the top-20% pixels in the target window.
* *Deletion test*: remove the most salient pixels, in multiples (0.5× to 16×) of the target's own area, and track the model's score for that target. Lower AUC = the map found what the model needs. **Every map is evaluated on both models**, so "does the FP32 map still explain the INT8 model?" is measured directly. A random map is the reference.
* *Localisation*: pointing game (is the peak inside the box?) and energy enrichment in the box (1 = chance).

**Controls (these are what make the numbers readable).** A similarity of 0.9 means nothing without knowing what 0.9 is *worth*.

* D-RISE is Monte-Carlo, so two regimes are reported:
  *same masks* for FP32 and INT8 (sensitive to model change; control = FP32 vs FP32 on an input with σ≈2.5/255 noise, same masks) and
  *different masks* (control = FP32 vs FP32 with another seed, the explainer's own noise floor).
  Mixing them is a trap: maps that share masks agree far more than maps that do not, so each needs its own control.
  (The first version of this code did exactly that, and its smoke test exposed it.)
* EigenCAM is deterministic: control = FP32 vs FP32 on the noisy input.
* Confidence intervals bootstrap over **images** (detections inside one image are not independent); p-values are paired Wilcoxon on per-image means.

**Reading the table.** *INT8 / control ≈ 1*: quantisation moves the map no more than the control does. *< 1*: the maps shifted more than the control, so look at the figures. For deletion, if the FP32 map is about as good on the INT8 model as the INT8 map is on its own model, the two models rely on the same pixels.

## Results

<!-- RESULTS:START -->
### Accuracy, size and speed

| Model | Size (MB) | mAP50 | mAP50-95 | e2e ms @1T | e2e ms @2T |
|---|---|---|---|---|---|
| FP32 | 12.78 | 0.253 | 0.141 | 100.5 (10 FPS) | 101.9 (10 FPS) |
| INT8 | 3.69 | 0.233 | 0.128 | 99.8 (10 FPS) | 100.5 (10 FPS) |

INT8 detection F1 against FP32 detections: **0.849** (tp 1049, fn 232, fp 141).


_Measured with ONNX Runtime 1.32.0 on 2 CPU cores, 50 images, 100 timed runs, input 640px. e2e = letterbox + inference + NMS._

### Does INT8 change what the model looks at?

**Coverage:** 20 images, 97 explained detections. INT8 also found 84% of the 740 FP32 detections above the confidence threshold.

### Do the explanation maps agree? (higher = more similar; mean [95% CI, bootstrap over images])

| Explainer / metric | INT8 vs FP32 | Control | INT8 / control | p (paired Wilcoxon) |
|---|---|---|---|---|
| D-RISE, same masks / spearman | 0.993 [0.989, 0.996] | 0.998 [0.997, 0.998] | 0.99 | 0.000 |
| D-RISE, same masks / spearman_local | 0.993 [0.989, 0.996] | 0.998 [0.998, 0.999] | 1.00 | 0.000 |
| D-RISE, same masks / iou5 | 0.877 [0.859, 0.893] | 0.927 [0.916, 0.937] | 0.95 | 0.000 |
| D-RISE, same masks / iou20_local | 0.929 [0.914, 0.942] | 0.958 [0.951, 0.965] | 0.97 | 0.000 |
| D-RISE, different masks / spearman | 0.062 [0.044, 0.078] | 0.061 [0.043, 0.078] | 1.01 | 0.409 |
| D-RISE, different masks / spearman_local | 0.401 [0.340, 0.465] | 0.400 [0.339, 0.465] | 1.00 | 0.522 |
| D-RISE, different masks / iou5 | 0.136 [0.124, 0.150] | 0.135 [0.122, 0.149] | 1.01 | 0.143 |
| D-RISE, different masks / iou20_local | 0.460 [0.412, 0.508] | 0.458 [0.409, 0.507] | 1.00 | 0.070 |
| EigenCAM / spearman | 0.705 [0.449, 0.901] | -0.025 [-0.412, 0.361] | -27.79 | 0.006 |
| EigenCAM / spearman_local | 0.713 [0.490, 0.893] | 0.090 [-0.249, 0.426] | 7.90 | 0.000 |
| EigenCAM / iou5 | 0.611 [0.480, 0.726] | 0.335 [0.158, 0.510] | 1.82 | 0.002 |
| EigenCAM / iou20_local | 0.666 [0.541, 0.777] | 0.361 [0.185, 0.540] | 1.85 | 0.001 |

Controls: D-RISE same masks = FP32 vs FP32 on a slightly noisy input (same masks); D-RISE different masks = FP32 vs FP32 re-explained with a new seed; EigenCAM = FP32 vs FP32 on a noisy input. A ratio near 1 means INT8 moves the map no more than the control does.

### Deletion AUC (lower = the map better identifies what the model needs)

| Map | evaluated on FP32 | evaluated on INT8 |
|---|---|---|
| drise_fp32 | 0.243 [0.202, 0.291] | 0.247 [0.207, 0.291] |
| drise_int8 | 0.228 [0.196, 0.262] | 0.218 [0.191, 0.247] |
| eigen_fp32 | 0.947 [0.912, 0.974] | 0.953 [0.916, 0.982] |
| eigen_int8 | 0.929 [0.886, 0.963] | 0.931 [0.884, 0.970] |
| random | 0.887 [0.846, 0.919] | 0.886 [0.841, 0.921] |

### Localisation

| Map | pointing game (peak inside box) | energy enrichment in box (1 = chance) |
|---|---|---|
| drise_fp32 | 0.856 [0.763, 0.938] | 1.208 [1.181, 1.235] |
| drise_int8 | 0.876 [0.790, 0.950] | 1.216 [1.190, 1.242] |
| eigen_fp32 | 0.072 [0.030, 0.117] | 2.103 [1.341, 2.934] |
| eigen_int8 | 0.082 [0.040, 0.130] | 2.799 [1.911, 3.762] |

Sanity: explain-graph vs plain-graph max |output diff| FP32 = 0.00e+00, INT8 = 0.00e+00.


_D-RISE: 300 masks/pass, grid 24, p1 0.5; EigenCAM levels [0]; input-noise control sigma 0.01; seed 0._

### Examples

![0000001_08414_d_0000013_t0_car](docs/figures/0000001_08414_d_0000013_t0_car.png)

![0000024_00500_d_0000013_t0_pedestrian](docs/figures/0000024_00500_d_0000013_t0_pedestrian.png)

![0000069_01109_d_0000004_t0_pedestrian](docs/figures/0000069_01109_d_0000004_t0_pedestrian.png)

![0000001_08414_d_0000013_eigencam](docs/figures/0000001_08414_d_0000013_eigencam.png)

<!-- RESULTS:END -->

*Figure panels, left to right: target box; D-RISE for FP32; D-RISE for INT8 with the same masks; their difference; FP32 on a slightly noisy input (same masks); that difference (the control); FP32 with new masks. Heat is shown above the image's median saliency; difference panels use a fixed 0 to 0.5 scale.*

## Conclusion

**Setup.** YOLOv8n fine-tuned for 40 epochs on 2,000 VisDrone images at 640 px (PyTorch val mAP50 0.262, mAP50-95 0.143; ONNX FP32 0.253 / 0.141 on the 548-image val split; training curves in `docs/training/`).
INT8 is static percentile PTQ calibrated on 200 train images. The comparison uses 20 val images and 97 detections, with D-RISE at 300 masks per pass.

**Does INT8 change what the model looks at? Barely.**

1. **Where it looks is essentially unchanged.** With shared masks the FP32 and INT8 maps have rank correlation 0.993 and 0.929 overlap in the top 20% of the target window. With different masks, INT8-vs-FP32 agreement
   equals FP32-vs-FP32 agreement (ratio 1.00, p = 0.07 to 0.52): the difference is below the explainer's own noise floor. The FP32 map explains the INT8 model as well as it explains FP32 (deletion AUC 0.247 vs 0.243; random map 0.89).
2. **There is a small, detectable shift at the finest scale.** The overlap of the sharpest 5% of pixels is 0.877 for INT8-vs-FP32 against 0.927 for the input-noise control (p < 0.001). INT8 perturbs the model slightly more than faint
   input noise (sigma about 2.5/255) does. The control level is a reference, not a threshold. The shift did not depend on object size (Spearman -0.05 between box area and top-5% overlap, p = 0.65; a post-hoc check).
3. **If anything, INT8's maps are marginally more faithful.** Deleting their top pixels hurts detections slightly more than deleting FP32's (AUC 0.218 vs 0.247 on the INT8 model, p = 0.004; 0.228 vs 0.243 on FP32, p = 0.053; paired Wilcoxon on per-image means).
   This was tested after seeing the data with no multiple-comparison correction, so treat it as a hypothesis.
4. **The visible cost of quantisation is in the outputs, not the attention.** INT8 found 84% of FP32's detections above 0.3 confidence, lost 2.0 mAP50 points (0.253 to 0.233) and 1.3 mAP50-95 points, and had F1 0.85 against FP32 detections.
   Its benefit here was size: 12.78 MB to 3.69 MB. It was **not** faster on the Colab CPU used (about 100 ms per image for both); I did not check that CPU's integer-instruction support, so re-time on your target device.

In short: accuracy numbers and explanation maps tell a consistent story. Quantisation cost a little accuracy and left the evidence the model uses largely intact, with a small shift in the sharpest peaks.

## Serving

`edgexai.serve.api` (FastAPI) loads both models with ONNX Runtime only (no torch in the image).

```
GET  /health  /info
POST /detect?model=int8|fp32&conf=0.25&explain=true&image=true     multipart file → boxes, timings, optional EigenCAM overlay (base64 PNG)
POST /compare                                                       both models + EigenCAM agreement (Spearman, top-k IoU)
GET  /demo                                                          Gradio: FP32 vs INT8 side by side with maps
```

```bash
make download-models   # fetch the trained ONNX models from the GitHub Release (no training or GPU needed)
make serve             # API on :8000, demo at http://localhost:8000/demo
curl -F file=@drone.jpg "localhost:8000/detect?model=int8&explain=true"
```

If you trained your own models instead, run `make serve-models` once first. It builds `fp32.explain.onnx` and `int8.explain.onnx` (the same models with P3/P4/P5 as extra outputs).

Env: `FP32_MODEL`, `INT8_MODEL`, `ORT_THREADS`, `ENABLE_DEMO=0` to disable the UI.

## Repo layout

```
src/edgexai/  data.py train.py export.py quantize.py benchmark.py compare.py report.py
              detector.py (ONNX runtime wrapper, shared by everything)  pipeline.py  viz.py
              explain/{graph,eigencam,drise,metrics}.py   serve/{api,demo}.py
tests/        test_core.py (fast, no models)   test_models.py (needs ONNX files, see docstring)
notebooks/    colab_pipeline.ipynb
```

## Limitations

* **One model, one dataset, one quantisation recipe.** The result applies to YOLOv8n on VisDrone with percentile PTQ. QAT, other calibration sets and other architectures may differ. 20 images × 5 detections is a pilot, not a benchmark; raise `--n-images`.
* **Explanation maps are evidence, not ground truth.** EigenCAM shows where a layer responds, not what drives a particular detection. D-RISE is causal but noisy and uses grey-patch masking, which can push images out of distribution; that affects FP32 and INT8 alike but is a real caveat on absolute deletion AUCs.
* **Mostly cars.** 82 of the 97 explained detections are cars, 11 pedestrians and 4 other classes. The result is really about cars; rarer classes would need more images.
* **Confident detections only.** Targets are each image's top-5 matched detections (confidence above 0.3), which are the easy cases, and the 16% of detections INT8 lost are not explained at all. The comparison says nothing about how INT8 looks at the objects it fails on.
* **One run.** One training run, one calibration set and one seed. The post-hoc tests above were chosen after seeing the data.
* **Selection effect.** Only detections both models make are compared. If quantisation breaks detections outright, those cases are counted as missed (reported), not as "different reasoning".
* **Small objects.** At 640 px, VisDrone's tiny objects are hard for a nano model; absolute mAP will be low. The comparison is relative (FP32 vs INT8), but the pointing-game results for a few-pixel target are coarse.
* **Latency is hardware-specific.** INT8 only pays off with fast integer kernels (VNNI / dot-product); on some CPUs it is no faster than FP32. Measure on your target device; Colab CPUs are a poor proxy for an edge board.
* **Licences.** VisDrone is for academic use; Ultralytics code is AGPL-3.0. Check both before redistributing models or services.

## How this was verified

* **CPU sandbox:** the 16 unit tests; the integration tests (explain-graph equivalence, INT8 detects, all API endpoints); `make smoke` end to end; the API plus Gradio UI inside a clean virtualenv with only `requirements-serve.txt` (no torch / ultralytics / onnx, i.e. the container's dependency set).
* **Colab (GPU for training, CPU for everything else):** the full pipeline on real VisDrone data. The tables and figures above come from that run (`results/`).
* **Not done:** `docker build` (no Docker daemon was available), timing on an edge device, and repeats over other seeds, calibration sets or models.
