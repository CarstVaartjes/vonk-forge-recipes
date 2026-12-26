FROM nvcr.io/nvidia/cuda:13.4.1-runtime-ubuntu24.04@sha256:2eaf346843c93ae617a718818f4a804e2c46c0d97a85392212ec5b310ee57962

# tu95's OpenJev for Qwen4-35B-A3B: the PyTorch server the creator measured on one DGX Spark. The repository's C++ engine is
# built for sm_110a (DRIVE and Jetson Thor) only and does not run on a Spark.
LABEL org.opencontainers.image.source="https://github.com/tu95/openjev-qwen4" \
      org.opencontainers.image.revision="7c4da9a554d8188f0416f5293a23e9f7b4bac98e" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"

ARG OPENJEV_COMMIT=7c4da9a554d8188f0416f5293a23e9f7b4bac98e
ARG OPENJEV_ARCHIVE_SHA256=51e5073c3a4877fad53b80af22f4632c3435a76c570efe29d3af21ed2fcd73b3
ARG OPENJEV_ADAPTER_SHA256=45c6423c1979f46aa52d55e202ddb5904fb0b7a0ff54e02531e67264e631b632

ENV DEBIAN_FRONTEND=noninteractive \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.lock /tmp/requirements.lock
# build-essential and python3-dev: Triton compiles its kernels at first use.
RUN apt-get update \
    && apt-get install --no-install-recommends --yes \
        build-essential \
        python3-dev \
        ca-certificates \
        curl \
        python3 \
        python3-pip \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m pip install --break-system-packages --no-cache-dir \
        --require-hashes \
        --extra-index-url https://download.pytorch.org/whl/cu130 \
        --requirement /tmp/requirements.lock \
    && rm /tmp/requirements.lock

# The trained OpenJev adapter is published only as the asset of the repository's release.
RUN curl -fsSL --retry 5 "https://codeload.github.com/tu95/openjev-qwen4/tar.gz/${OPENJEV_COMMIT}" -o /tmp/openjev.tar.gz \
    && echo "${OPENJEV_ARCHIVE_SHA256}  /tmp/openjev.tar.gz" | sha256sum -c - \
    && mkdir -p /opt/openjev \
    && tar -xzf /tmp/openjev.tar.gz --strip-components=1 --no-same-owner -C /opt/openjev \
    && rm /tmp/openjev.tar.gz \
    && curl -fsSL --retry 5 https://github.com/tu95/openjev-qwen4/releases/download/v0.1.0/qwen4_openjev_final.safetensors -o /opt/openjev/qwen4_openjev_final.safetensors \
    && echo "${OPENJEV_ADAPTER_SHA256}  /opt/openjev/qwen4_openjev_final.safetensors" | sha256sum -c - \
    && chmod -R a+rX /opt/openjev

COPY openjev_front.py systemone_relay.py decision_response.py /opt/vonk/source/
# The imports of the checkpoint's own tokenizer, then the server's own.
RUN python3 -c "import tiktoken, xgrammar; from transformers.tokenization_utils import PreTrainedTokenizer; from transformers.convert_slow_tokenizer import bytes_to_unicode" \
    && python3 /opt/openjev/python/openjev_server.py --help > /dev/null \
    && python3 /opt/vonk/source/openjev_front.py --help > /dev/null \
    && install --directory --mode=0755 /opt/vonk/bin \
    && printf '%s\n' '#!/bin/sh' 'exec python3 /opt/vonk/source/openjev_front.py "$@"' > /opt/vonk/bin/pytorch-server \
    && chmod 0755 /opt/vonk/bin/pytorch-server \
    && useradd --uid 10001 --create-home --shell /usr/sbin/nologin vonk

USER 10001:10001
ENTRYPOINT []
