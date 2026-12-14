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
