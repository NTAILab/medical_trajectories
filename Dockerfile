FROM python:3.12-slim-bookworm

# No system CUDA toolkit needed: the pinned torch wheel ships the CUDA 12.8
# runtime, cuDNN, NCCL and its own libgomp. The driver is injected by the
# NVIDIA Container Toolkit at run time.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/workspace \
    MPLBACKEND=Agg \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

WORKDIR /workspace

COPY requirements.txt requirements-dev.txt ./
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt -r requirements-dev.txt

COPY . .

CMD ["python", "run_benchmark.py", "--mode", "smoke"]
