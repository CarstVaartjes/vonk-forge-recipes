FROM docker.io/nvidia/cuda:13.0.3-devel-ubuntu24.04@sha256:2396393dc8a031a6faf810894ec8e40c8d80e2a1177cfda0c2bf81acac9aa240

LABEL org.opencontainers.image.source="https://github.com/castlenthesky/breeze-tts-server" \
      org.opencontainers.image.revision="09dee0942c2e4adf690a071505f69e8ef06b18c3" \
      org.opencontainers.image.licenses="Apache-2.0"

# castlenthesky's Dockerfile on the CUDA 13.0.3 devel image it names (pinned by its arm64 digest): torch 2.9.1 from
# the cu130 index, the packages frozen from the creator's reference server in requirements.lock (installed without
# resolving), and BreezeBlue's inference code at the commit the creator pins (the yggdrasil overlay checks its files'
# hashes and falls back to upstream's loop if they differ). The creator clones that commit with git; here its archive
# is downloaded and its SHA-256 checked. flash-attention is skipped, as in the creator's image. We add the Vonk
# launcher, which maps the platform's flags and OpenAI's JSON speech request onto the creator's server, and the
# runtime user.
ARG BREEZE_COMMIT=58ec70ce5fa4cc361bdebf77ec40d1365da00ab2
ARG BREEZE_ARCHIVE_SHA256=c44b88798eb151ddd88ab78cbe8b77a81e3bd0065c2bd8a0b2243e0dfbcd1d66

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:$PATH

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-dev ffmpeg libsndfile1 ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv $VIRTUAL_ENV && pip install --upgrade pip

# torch first, from the cu130 index (it brings its own nvidia-* and triton wheels).
RUN pip install torch==2.9.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu130

# Everything else, exactly as frozen from the reference server, without resolving.
COPY requirements.lock /opt/requirements.lock
RUN pip install --no-deps -r /opt/requirements.lock

RUN mkdir -p /opt/breeze-tts \
    && curl --fail --silent --show-error --location --retry 5 --output /tmp/breeze-tts.tar.gz \
        "https://codeload.github.com/breezeblue-ai/breeze-tts/tar.gz/${BREEZE_COMMIT}" \
    && echo "${BREEZE_ARCHIVE_SHA256}  /tmp/breeze-tts.tar.gz" | sha256sum --check --strict - \
    && tar --extract --gzip --file /tmp/breeze-tts.tar.gz --directory /opt/breeze-tts --strip-components=1 \
    && rm /tmp/breeze-tts.tar.gz

ENV TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas \
    TORCH_CUDA_ARCH_LIST="12.1+PTX" \
    HF_HUB_OFFLINE=1 \
    PYTHONPATH=/opt/vonk/source:/opt/breeze-tts

COPY NOTICE breeze_tags.json yggdrasil_breeze_api.py yggdrasil_breeze_fast.py serve.py /opt/vonk/source/

# Build-time smoke (no GPU, no weights): the packages and BreezeBlue's inference package import, and our files compile.
RUN python -c "import torch, torchaudio, fastapi, uvicorn, soundfile, multipart; import breeze_infer" \
    && python -m py_compile /opt/vonk/source/yggdrasil_breeze_api.py /opt/vonk/source/yggdrasil_breeze_fast.py /opt/vonk/source/serve.py \
    && install --directory --mode=0755 /opt/vonk/bin \
    && printf '%s\n' '#!/bin/sh' 'exec python /opt/vonk/source/serve.py "$@"' > /opt/vonk/bin/pytorch-server \
    && chmod 0755 /opt/vonk/bin/pytorch-server \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && ! find /opt/venv /opt/breeze-tts /opt/vonk ! -perm -o+r -print | grep .

USER 10001:10001
ENTRYPOINT []
CMD []
