# Explainable drone object detector on the edge. Run `make help`.
PY        ?= python
DATA      ?= data/visdrone
TRAIN_N   ?= 2000
EPOCHS    ?= 40
IMGSZ     ?= 640
BATCH     ?= 16
NAME      ?= visdrone_yolov8n
WEIGHTS   ?= models/best.pt
FP32      ?= models/fp32.onnx
INT8      ?= models/int8.onnx
N_CALIB   ?= 200
CALIB     ?= percentile
N_IMAGES  ?= 20
N_MASKS   ?= 300

.PHONY: help download-models install test data train export quantize bench compare report serve-models serve docker mlflow-ui smoke clean

help:
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/' | column -t -s "$$(printf '\t')"

install: ## editable install with training + serving extras
	pip install -e ".[train,serve,dev]"

test: ## fast unit tests
	$(PY) -m pytest tests/test_core.py -q

data: ## download VisDrone and build a train subset + full val split
	$(PY) -m edgexai.data --root $(DATA) --train-n $(TRAIN_N)

train: ## fine-tune YOLOv8n, log to MLflow
	$(PY) -m edgexai.train --data $(DATA)/visdrone.yaml --epochs $(EPOCHS) --imgsz $(IMGSZ) --batch $(BATCH) --name $(NAME) --save-best $(WEIGHTS)

export: ## .pt -> FP32 ONNX
	$(PY) -m edgexai.export --weights $(WEIGHTS) --out $(FP32) --imgsz $(IMGSZ)

quantize: ## FP32 ONNX -> INT8 (static, QDQ)
	$(PY) -m edgexai.quantize --fp32 $(FP32) --out $(INT8) --calib-dir $(DATA)/images/train --n-calib $(N_CALIB) --method $(CALIB)

bench: ## size / latency / mAP / fidelity, FP32 vs INT8
	$(PY) -m edgexai.benchmark --fp32 $(FP32) --int8 $(INT8) --data $(DATA)/visdrone.yaml --mlflow --out results/benchmark.json

compare: ## the research question: FP32 vs INT8 explanation maps (slow: ~2-3 min per image on 2 CPU cores)
	$(PY) -m edgexai.compare --fp32 $(FP32) --int8 $(INT8) --images $(DATA)/images/val --n-images $(N_IMAGES) --n-masks $(N_MASKS) --out results/compare

download-models: ## fetch the four ONNX models from the GitHub Release (no training needed)
	python scripts/download_models.py

serve-models: ## build the *.explain.onnx variants the API/demo need
	$(PY) -m edgexai.explain.graph $(FP32) $(INT8)

serve: ## API on :8000, Gradio demo at /demo
	FP32_MODEL=$(FP32) INT8_MODEL=$(INT8) uvicorn edgexai.serve.api:app --host 0.0.0.0 --port 8000

docker: ## CPU-only runtime image (needs models/fp32*.onnx and models/int8*.onnx)
	docker build -t drone-xai-edge .

mlflow-ui:
	mlflow ui --backend-store-uri sqlite:///mlflow.db

# Whole pipeline on a tiny VisDrone slice (1 epoch, 320px). Numbers are meaningless; it proves the code path.
smoke:
	$(PY) -m edgexai.data --root data/smoke --smoke --train-n 48 --val-n 24
	$(PY) -m edgexai.train --data data/smoke/visdrone.yaml --epochs 1 --imgsz 320 --batch 8 --device cpu --workers 0 --name smoke --save-best models/smoke_best.pt
	$(PY) -m edgexai.export --weights models/smoke_best.pt --out models/smoke_fp32.onnx --imgsz 320
	$(PY) -m edgexai.quantize --fp32 models/smoke_fp32.onnx --out models/smoke_int8.onnx --calib-dir data/smoke/images/train --n-calib 32
	$(PY) -m edgexai.benchmark --fp32 models/smoke_fp32.onnx --int8 models/smoke_int8.onnx --data data/smoke/visdrone.yaml --n-images 16 --runs 20 --threads 1 --max-val-images 24 --out results/smoke/benchmark.json
	$(PY) -m edgexai.compare --fp32 models/smoke_fp32.onnx --int8 models/smoke_int8.onnx --images data/smoke/images/val --n-images 4 --n-masks 20 --conf 0.05 --out results/smoke/compare --n-vis 1

clean:
	rm -rf runs mlruns mlflow.db results/smoke data/smoke
