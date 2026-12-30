FROM nvcr.io/nvidia/cuda:13.4.1-runtime-ubuntu24.04@sha256:2eaf346843c93ae617a718818f4a804e2c46c0d97a85392212ec5b310ee57962

LABEL org.opencontainers.image.source="https://github.com/buaacyw/MeshAnythingV2" \
      org.opencontainers.image.revision="461d3b6ed750ab3443281b2e4a0e30e8ee98097e" \
      org.opencontainers.image.licenses="LicenseRef-S-Lab-1.0" \
      io.vonk.adapter="meshanything-v2" \
      io.vonk.agent-protocol.wheel-sha256="9db7484767d0eaec9a0c20a6f18c1c995570c5588ffed8bee3da4a70022cc625"

# PYTHONPATH is a platform-owned name, so run.py gives the creator's source to the worker itself.
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1

COPY requirements.lock /tmp/requirements.lock
COPY vonk_agent_protocol-4.1.0-py3-none-any.whl /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl
# build-essential and python3-dev: Triton JIT needs a compiler and Python.h in every
# CUDA runtime image that pip-installs torch (tests/recipes/test_job_runtime_toolchain.py).
# Nothing here compiles CUDA, so the runtime base is enough.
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
    && printf '%s  %s\n' 9db7484767d0eaec9a0c20a6f18c1c995570c5588ffed8bee3da4a70022cc625 \
        /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl | sha256sum --check --strict \
    && python3 -m pip install --break-system-packages --no-cache-dir --no-index --no-deps \
        /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl \
    && rm /tmp/requirements.lock /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl

# The creator's source at the pinned commit (only the MeshAnything package and LICENSE.txt;
# demo assets, training code and examples are omitted). The weights are mounted by the recipe.
RUN curl --fail --location --retry 5 \
        https://codeload.github.com/buaacyw/MeshAnythingV2/tar.gz/461d3b6ed750ab3443281b2e4a0e30e8ee98097e \
        --output /tmp/meshanything-v2.tar.gz \
    && echo "2ace17f4cc490eca9f3208711db403b5f0c975a9f7ba69e7de36ad28c9eb2cb1  /tmp/meshanything-v2.tar.gz" | sha256sum --check --strict \
    && mkdir /tmp/meshanything-v2-source \
    && tar --extract --gzip --file /tmp/meshanything-v2.tar.gz --strip-components=1 --directory /tmp/meshanything-v2-source \
    && install --directory --mode=0755 /opt/meshanything-v2 \
    && cp -r /tmp/meshanything-v2-source/MeshAnything /tmp/meshanything-v2-source/LICENSE.txt /opt/meshanything-v2/ \
    && rm -rf /tmp/meshanything-v2.tar.gz /tmp/meshanything-v2-source

# Patch ShapeOPT for eager attention and local config.json loading; fails build if upstream moves.
COPY prepare_upstream.py /tmp/prepare_upstream.py
RUN python3 /tmp/prepare_upstream.py /opt/meshanything-v2 && rm /tmp/prepare_upstream.py

COPY run.py worker.py glb_validation.py /opt/vonk/source/

# Build-time import smoke (no GPU, no weights).
RUN PYTHONPATH=/opt/meshanything-v2 python3 -c "import MeshAnything.miche.michelangelo.models.tsal.asl_pl_module; from MeshAnything.models.meshanything_v2 import MeshAnythingV2; from MeshAnything.models.shape_opt import ShapeOPTConfig; from safetensors.torch import load_model; from vonk_agent_protocol.job_inputs import RecipeJobInputManifest" \
    && install --directory --mode=0755 /opt/vonk/bin /inputs /outputs \
    && printf '%s\n' '#!/bin/sh' 'exec python3 /opt/vonk/source/run.py "$@"' > /opt/vonk/bin/pytorch-pipeline \
    && chmod 0755 /opt/vonk/bin/pytorch-pipeline \
    && useradd --uid 10001 --create-home --shell /usr/sbin/nologin vonk \
    && chown 10001:10001 /outputs

USER 10001:10001
ENTRYPOINT []
