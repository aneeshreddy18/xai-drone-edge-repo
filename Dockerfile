# CPU-only runtime image for the FP32 + INT8 detector with EigenCAM explanations.
# Build:  make serve-models && docker build -t drone-xai-edge .
# Run:    docker run --rm -p 8000:8000 drone-xai-edge      # API on :8000, UI at /demo
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 GRADIO_ANALYTICS_ENABLED=False ORT_THREADS=0 \
    FP32_MODEL=/app/models/fp32.onnx INT8_MODEL=/app/models/int8.onnx

# libgl/glib are not needed: we use opencv-python-headless
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-deps .

# the four files are produced by `make export quantize serve-models`
COPY models/fp32.onnx models/fp32.explain.onnx models/int8.onnx models/int8.explain.onnx ./models/

RUN useradd -m app && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "edgexai.serve.api:app", "--host", "0.0.0.0", "--port", "8000"]
