FROM nvcr.io/nvidia/cuda:13.4.1-runtime-ubuntu24.04@sha256:2eaf346843c93ae617a718818f4a804e2c46c0d97a85392212ec5b310ee57962

LABEL org.opencontainers.image.source="https://github.com/OpenMotionLab/MotionGPT3" \
      org.opencontainers.image.revision="cf5bab7daa568ce472e7201cc2bf8b83d8c1b732" \
      org.opencontainers.image.licenses="MIT AND NOASSERTION" \
      io.vonk.adapter="motiongpt3" \
      io.vonk.agent-protocol.wheel-sha256="9db7484767d0eaec9a0c20a6f18c1c995570c5588ffed8bee3da4a70022cc625"

# PYTHONPATH is a platform-owned name, so run.py puts /opt/vonk/motiongpt3 on the worker's path itself.
ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1

COPY requirements.lock /tmp/requirements.lock
COPY vonk_agent_protocol-4.1.0-py3-none-any.whl /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl
# build-essential and python3-dev: Triton JIT needs a compiler and Python.h in every
# CUDA runtime image that pip-installs torch (tests/recipes/test_job_runtime_toolchain.py).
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

# The creator's source at the pinned commit; only the motGPT and mot_code packages are copied.
# Weights, HumanML3D statistics and the converted MoT-GPT2 backbone are mounted by the recipe.
RUN curl --fail --location --retry 5 \
        https://codeload.github.com/OpenMotionLab/MotionGPT3/tar.gz/cf5bab7daa568ce472e7201cc2bf8b83d8c1b732 \
        --output /tmp/motiongpt3.tar.gz \
    && echo "d620b193350330fc47b9a13a5db8494fbf3f49f342be5909ee75b013595ae7b3  /tmp/motiongpt3.tar.gz" | sha256sum --check --strict \
    && mkdir /tmp/motiongpt3-source \
    && tar --extract --gzip --file /tmp/motiongpt3.tar.gz --strip-components=1 --directory /tmp/motiongpt3-source \
    && install --directory --mode=0755 /opt/vonk/motiongpt3 \
    && cp -r /tmp/motiongpt3-source/motGPT /tmp/motiongpt3-source/mot_code /opt/vonk/motiongpt3/ \
    && rm -rf /tmp/motiongpt3.tar.gz /tmp/motiongpt3-source

COPY run.py worker.py export_bvh.py /opt/vonk/source/

# Build-time import smoke (no GPU, no weights): the creator's model, diffusion and HumanML3D
# modules import cleanly alongside the protocol model.
RUN PYTHONPATH=/opt/vonk/motiongpt3 python3 -c "import motGPT.archs.mld_vae, motGPT.archs.motgpt_lm, motGPT.diffusion.diffloss, motGPT.data.humanml.scripts.motion_process, mot_code.mot_example_gpt2_sepattn; from vonk_agent_protocol.job_inputs import RecipeJobInputManifest" \
    && install --directory --mode=0755 /opt/vonk/bin /inputs /outputs \
    && printf '%s\n' '#!/bin/sh' 'exec python3 /opt/vonk/source/run.py "$@"' > /opt/vonk/bin/pytorch-pipeline \
    && chmod 0755 /opt/vonk/bin/pytorch-pipeline \
    && useradd --uid 10001 --create-home --shell /usr/sbin/nologin vonk \
    && chown 10001:10001 /outputs

USER 10001:10001
ENTRYPOINT []
