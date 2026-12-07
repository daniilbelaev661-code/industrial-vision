# x86-64 desktop container with CUDA-capable ONNX Runtime.
# This Dockerfile is NOT for Lichee Pi 4A; use Dockerfile.lichee there.
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-tk libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN conda install -y tk && conda clean -afy

WORKDIR /app
COPY requirements.txt /app/requirements.txt
# CUDA PyTorch comes from the base image. Use CUDA-enabled ONNX Runtime for inference.
RUN grep -vE '^(torch|torchvision|onnxruntime)([<>=!~].*)?$' requirements.txt > /tmp/requirements-container.txt \
    && pip install --no-cache-dir -r /tmp/requirements-container.txt \
    && pip install --no-cache-dir 'onnxruntime-gpu>=1.20,<2'

COPY . /app
RUN mkdir -p /app/logs /app/events
ENV DISPLAY=:0
CMD ["python", "scripts/gui_app.py"]
