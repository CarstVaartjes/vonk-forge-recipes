FROM nvcr.io/nvidia/cuda:13.4.1-devel-ubuntu24.04@sha256:d44d6dc249c2c8330d0b380c595a514f0e86137fcc717fe7a4389a25720ade37

LABEL org.opencontainers.image.source="https://github.com/3DTopia/MaterialAnything" \
      org.opencontainers.image.revision="be3d6b32a195f968540abc2ee106dc02d4b07479" \
      org.opencontainers.image.licenses="MIT" \
      io.vonk.adapter="material-anything" \
      io.vonk.agent-protocol.wheel-sha256="9db7484767d0eaec9a0c20a6f18c1c995570c5588ffed8bee3da4a70022cc625"

ENV DEBIAN_FRONTEND=noninteractive \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1 \
    FORCE_CUDA=1 \
    TORCH_CUDA_ARCH_LIST=12.1

COPY requirements.lock requirements-sdist.txt /tmp/
COPY vonk_agent_protocol-4.1.0-py3-none-any.whl /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl

# --ignore-installed: the lock pins wheel, which Debian's python3-wheel owns.
# pytorch3d is compiled against sm_121 and verified with cuobjdump so a missing GB10 kernel fails at build time.
RUN apt-get update \
    && apt-get install --no-install-recommends --yes \
        build-essential \
        ca-certificates \
        curl \
        git \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        ninja-build \
        python3 \
        python3-dev \
        python3-pip \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m pip install --break-system-packages --no-cache-dir \
        --ignore-installed --require-hashes \
        --extra-index-url https://download.pytorch.org/whl/cu132 \
        --requirement /tmp/requirements.lock \
    && python3 -m pip install --break-system-packages --no-cache-dir \
        --no-deps --no-build-isolation --require-hashes \
        --requirement /tmp/requirements-sdist.txt \
    && printf '%s  %s\n' 9db7484767d0eaec9a0c20a6f18c1c995570c5588ffed8bee3da4a70022cc625 \
        /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl | sha256sum --check --strict \
    && python3 -m pip install --break-system-packages --no-cache-dir --no-index --no-deps \
        /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl \
    && python3 -m pip install --break-system-packages --no-cache-dir --no-deps --no-build-isolation \
        "pytorch3d @ git+https://github.com/facebookresearch/pytorch3d.git@fdaf9bd6fed7977e4c2056e7c77c640781e58fcd" \
    && cuobjdump --list-elf "$(python3 -c 'import torch, pytorch3d._C as c; print(c.__file__)')" | grep --quiet sm_121 \
    && rm /tmp/requirements.lock /tmp/requirements-sdist.txt /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl

# Fetch pinned upstream Material Anything source; extract only lib/, models/ (minus vendored diffusers
# and ControlNet), and pipelines/. Weights are mounted by the recipe as pure safetensors.
RUN curl --fail --location --retry 5 \
        https://codeload.github.com/3DTopia/MaterialAnything/tar.gz/be3d6b32a195f968540abc2ee106dc02d4b07479 \
        --output /tmp/material-anything.tar.gz \
    && echo "d8603c0b13053db118875376d1e82e9794ab27e078ee490c5b33e2b7f2b1809c  /tmp/material-anything.tar.gz" | sha256sum --check --strict \
    && install --directory --mode=0755 /opt/material-anything \
    && tar --extract --gzip --file /tmp/material-anything.tar.gz --strip-components=1 \
        --directory /opt/material-anything \
        --exclude='MaterialAnything-be3d6b32a195f968540abc2ee106dc02d4b07479/models/diffusers' \
        --exclude='MaterialAnything-be3d6b32a195f968540abc2ee106dc02d4b07479/models/ControlNet' \
        --wildcards \
        '*/lib/*' '*/models/*' '*/pipelines/*' \
    && rm /tmp/material-anything.tar.gz

COPY prepare_upstream.py /tmp/prepare_upstream.py
RUN python3 /tmp/prepare_upstream.py \
    && rm /tmp/prepare_upstream.py

COPY run.py worker.py export_pbr_glb.py glb_validation.py /opt/vonk/source/
COPY build_smoke.py /tmp/build_smoke.py

RUN cd /opt/vonk/source \
    && PYTHONPATH=/opt/vonk/source:/opt/material-anything python3 /tmp/build_smoke.py \
    && rm /tmp/build_smoke.py \
    && install --directory --mode=0755 /opt/vonk/bin /inputs /outputs \
    && printf '%s\n' '#!/bin/sh' 'exec python3 /opt/vonk/source/run.py "$@"' > /opt/vonk/bin/pytorch-pipeline \
    && chmod 0755 /opt/vonk/bin/pytorch-pipeline \
    && useradd --uid 10001 --create-home --shell /usr/sbin/nologin vonk \
    && chown -R 10001:10001 /outputs

USER 10001:10001
ENTRYPOINT []
