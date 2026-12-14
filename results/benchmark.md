| Model | Size (MB) | mAP50 | mAP50-95 | e2e ms @1T | e2e ms @2T |
|---|---|---|---|---|---|
| FP32 | 12.78 | 0.253 | 0.141 | 100.5 (10 FPS) | 101.9 (10 FPS) |
| INT8 | 3.69 | 0.233 | 0.128 | 99.8 (10 FPS) | 100.5 (10 FPS) |

INT8 detection F1 against FP32 detections: **0.849** (tp 1049, fn 232, fp 141).
