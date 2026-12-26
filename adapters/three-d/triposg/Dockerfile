FROM nvcr.io/nvidia/cuda:13.4.1-devel-ubuntu24.04@sha256:d44d6dc249c2c8330d0b380c595a514f0e86137fcc717fe7a4389a25720ade37

LABEL org.opencontainers.image.source="https://github.com/VAST-AI-Research/TripoSG" \
      org.opencontainers.image.revision="a2fce33522cebc080247ad35ab811aeeedc19581" \
      org.opencontainers.image.licenses="MIT" \
      io.vonk.adapter="triposg"

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update \
    && apt-get install --no-install-recommends --yes \
        build-essential ca-certificates curl python3 python3-dev python3-pip \
    && rm -rf /var/lib/apt/lists/* \
    && curl --fail --location --retry 5 \
        https://github.com/VAST-AI-Research/TripoSG/archive/a2fce33522cebc080247ad35ab811aeeedc19581.tar.gz \
        --output /tmp/triposg.tar.gz \
    && echo "c95f3e0da80a759f0bc72da983535b51f6e0056be7b0e6373486b22beb0e16d7  /tmp/triposg.tar.gz" | sha256sum --check --strict \
    && mkdir -p /opt/triposg \
    && tar --extract --gzip --file /tmp/triposg.tar.gz --strip-components=1 --directory /opt/triposg \
    && rm /tmp/triposg.tar.gz \
    && python3 -m pip install --break-system-packages --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cu132 \
        torch==2.14.0 torchvision==0.29.0 \
    && python3 -m pip install --break-system-packages --no-cache-dir \
        diffusers==0.40.0 transformers==5.17.0 einops==0.8.2 \
        huggingface-hub==1.33.0 opencv-python-headless==5.0.0.93 \
        trimesh==5.1.0 omegaconf==2.3.1 scikit-image==0.26.0 \
        peft==0.21.0 jaxtyping==0.3.11 typeguard==4.6.0 \
        pillow==12.3.0 safetensors==0.8.0 accelerate==1.15.0 \
    && PYTHONPATH=/opt/triposg python3 -c 'from triposg.pipelines.pipeline_triposg import TripoSGPipeline' \
    && install --directory --mode=0755 /opt/vonk/bin /opt/vonk/source \
    && useradd --uid 10001 --create-home --shell /usr/sbin/nologin vonk

COPY run.py /opt/vonk/source/run.py
COPY glb_validation.py /opt/vonk/source/glb_validation.py

RUN printf '%s\n' '#!/bin/sh' 'exec python3 /opt/vonk/source/run.py "$@"' > /opt/vonk/bin/pytorch-pipeline \
    && chmod 0755 /opt/vonk/bin/pytorch-pipeline /opt/vonk/source/run.py \
    && chown -R 10001:10001 /opt/vonk

USER 10001:10001
WORKDIR /opt/triposg
ENTRYPOINT []
