# Vocula speech synthesis service. Built by docker-compose.yml; the build context is the root of
# the repository: docker build -f serve/Dockerfile .
# One Dockerfile for CPU and GPU: only the torch wheels differ (TORCH_INDEX_URL).
FROM python:3.12-slim

# ffmpeg — mp3/opus/aac/flac; gcc — torch.compile kernel compilation (Triton on GPU, C++ on CPU)
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg gcc g++ libc6-dev \
    && rm -rf /var/lib/apt/lists/*

# CPU: https://download.pytorch.org/whl/cpu (a much smaller image); GPU: .../whl/cu132 (~10 GB)
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG TORCH_VERSION=2.15.0
RUN pip install --no-cache-dir "torch==${TORCH_VERSION}" --index-url "${TORCH_INDEX_URL}"

WORKDIR /app
# The package with the service (extra "serve": fastapi, uvicorn); torch is already installed.
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY vocula vocula
RUN pip install --no-cache-dir ".[serve]" && rm -rf build vocula.egg-info
# Language data (dictionaries, accent model) is not in the package: fetch it at build time so the
# container works offline. A private data repository needs a token: the build secret hf_token
# (docker-compose.yml takes it from HF_TOKEN).
ENV VOCULA_DATA_DIR=/opt/vocula-data
# an ordinary user; /cache is a volume, a new one takes the owner of this directory
RUN useradd --uid 1000 --create-home vocula \
    && install -d -o vocula -g vocula /cache /opt/vocula-data
USER vocula
RUN --mount=type=secret,id=hf_token,uid=1000 \
    HF_TOKEN="$(cat /run/secrets/hf_token 2>/dev/null)" vocula-download

ENV PYTHONUNBUFFERED=1 \
    PYTORCH_NVML_BASED_CUDA_CHECK=1 \
    MODEL_PATH=/weights/base \
    ADAPTER_PATH=/weights/adapter \
    HOST=0.0.0.0 \
    PORT=8000
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=900s --retries=3 \
    CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/health', timeout=4)"
CMD ["vocula-serve"]
