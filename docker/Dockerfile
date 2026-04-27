FROM pytorch/pytorch:2.3.0-cuda12.1-cudnn8-devel

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

ENV HF_HOME=/app/hf_cache
ENV HF_HUB_CACHE=/app/hf_cache/hub
ENV PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

COPY . .

# Usage:
#   docker build -t lora-train -f docker/Dockerfile .
#   docker run --gpus all \
#     -v ~/.cache/huggingface:/app/hf_cache \
#     -v $(pwd)/outputs:/app/outputs \
#     -e HF_TOKEN=hf_... \
#     lora-train python src/train.py
CMD ["python", "src/train.py"]
