FROM nvcr.io/nvidia/cuda:13.4.1-runtime-ubuntu24.04@sha256:2eaf346843c93ae617a718818f4a804e2c46c0d97a85392212ec5b310ee57962

LABEL org.opencontainers.image.source="https://github.com/Isabella98Liu/RigAnything" \
      org.opencontainers.image.revision="d03cdb21dd134fa81df6b0947522469db3f78bd2" \
      org.opencontainers.image.licenses="LicenseRef-Adobe-Research-License" \
      io.vonk.adapter="riganything" \
      io.vonk.agent-protocol.wheel-sha256="9db7484767d0eaec9a0c20a6f18c1c995570c5588ffed8bee3da4a70022cc625"

ENV DEBIAN_FRONTEND=noninteractive \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1

COPY requirements.lock /tmp/requirements.lock
COPY vonk_agent_protocol-4.1.0-py3-none-any.whl /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl
# build-essential and python3-dev: Triton JIT needs a compiler and Python.h in every
# CUDA runtime image that pip-installs torch (tests/recipes/test_job_runtime_toolchain.py).
# RigAnything's model/ package is pure PyTorch; nothing compiles CUDA kernels.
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
        --ignore-installed --require-hashes \
        --extra-index-url https://download.pytorch.org/whl/cu130 \
        --requirement /tmp/requirements.lock \
    && printf '%s  %s\n' 9db7484767d0eaec9a0c20a6f18c1c995570c5588ffed8bee3da4a70022cc625 \
        /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl | sha256sum --check --strict \
    && python3 -m pip install --break-system-packages --no-cache-dir --no-index --no-deps \
        /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl \
    && rm /tmp/requirements.lock /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl

RUN curl --fail --location --retry 5 \
        https://codeload.github.com/Isabella98Liu/RigAnything/tar.gz/d03cdb21dd134fa81df6b0947522469db3f78bd2 \
        --output /tmp/riganything.tar.gz \
    && echo "6714c2f5e7416b3076e2b28dfc346fb93f759043142bcd393f157024d44372b0  /tmp/riganything.tar.gz" | sha256sum --check --strict \
    && mkdir /tmp/riganything-source \
    && tar --extract --gzip --file /tmp/riganything.tar.gz --strip-components=1 --directory /tmp/riganything-source \
    && install --directory --mode=0755 /opt/riganything \
    && cp -r /tmp/riganything-source/model /tmp/riganything-source/config.yaml /tmp/riganything-source/LICENSE.md /opt/riganything/ \
    && rm -rf /tmp/riganything.tar.gz /tmp/riganything-source

COPY LICENSE /opt/vonk/source/LICENSE
COPY run.py glb_validation.py /opt/vonk/source/

# Build-time import smoke (no GPU, no weights).
RUN PYTHONPATH=/opt/riganything python3 -c "from model.ar_rig_diffusion import RigARDiffusion; from model.utils_ar_transformer import CustomCausalAttention; import trimesh, pygltflib, scipy, yaml, easydict; from vonk_agent_protocol.job_inputs import RecipeJobInputManifest" \
    && install --directory --mode=0755 /opt/vonk/bin /inputs /outputs \
    && printf '%s\n' '#!/bin/sh' 'exec python3 /opt/vonk/source/run.py "$@"' > /opt/vonk/bin/pytorch-pipeline \
    && chmod 0755 /opt/vonk/bin/pytorch-pipeline \
    && useradd --uid 10001 --create-home --shell /usr/sbin/nologin vonk \
    && chown 10001:10001 /outputs

USER 10001:10001
ENTRYPOINT []
