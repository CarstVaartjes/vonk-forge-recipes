FROM nvcr.io/nvidia/cuda:13.4.1-runtime-ubuntu24.04@sha256:2eaf346843c93ae617a718818f4a804e2c46c0d97a85392212ec5b310ee57962

LABEL org.opencontainers.image.source="https://github.com/nv-tlabs/PartField" \
      org.opencontainers.image.revision="373025dbd283bb44cc4a6dc78c99994dbc91de32" \
      org.opencontainers.image.licenses="LicenseRef-NVIDIA-License" \
      io.vonk.adapter="partfield" \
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

# The creator's source at the pinned commit (only the partfield package and LICENSE;
# demo assets, clustering/open3d scripts and environment.yml are omitted).
RUN curl --fail --location --retry 5 \
        https://codeload.github.com/nv-tlabs/PartField/tar.gz/373025dbd283bb44cc4a6dc78c99994dbc91de32 \
        --output /tmp/partfield.tar.gz \
    && echo "3a256f96df5172ed181077c83497a40e207890a5a957a94221ad455d7c047de2  /tmp/partfield.tar.gz" | sha256sum --check --strict \
    && mkdir /tmp/partfield-source \
    && tar --extract --gzip --file /tmp/partfield.tar.gz --strip-components=1 --directory /tmp/partfield-source \
    && install --directory --mode=0755 /opt/partfield \
    && cp -r /tmp/partfield-source/partfield /tmp/partfield-source/LICENSE /opt/partfield/ \
    && rm -rf /tmp/partfield.tar.gz /tmp/partfield-source

# Patch encoder_pc.py for pure-PyTorch scatter_mean and drop unused dnnlib_util import.
COPY prepare_upstream.py /tmp/prepare_upstream.py
RUN python3 /tmp/prepare_upstream.py /opt/partfield && rm /tmp/prepare_upstream.py

COPY run.py worker.py glb_validation.py /opt/vonk/source/

# Build-time import and weights_only CfgNode unpickling smoke (no GPU, no weights).
RUN PYTHONPATH=/opt/partfield:/opt/vonk/source python3 -c "import io, torch, worker; from yacs.config import CfgNode; from partfield.model.model_utils import VanillaMLP; from partfield.model.PVCNN.encoder_pc import TriPlanePC2Encoder, sample_triplane_feat; from partfield.model.triplane import TriplaneTransformer; from sklearn.cluster import AgglomerativeClustering, KMeans; from vonk_agent_protocol.job_inputs import RecipeJobInputManifest; buf = io.BytesIO(); torch.save({'state_dict': {'w': torch.zeros(1)}, 'cfg': CfgNode({'a': 1, 'nested': CfgNode({'b': 2, 'c': [3, 4]})})}, buf); buf.seek(0); ctx = torch.serialization.safe_globals(worker.CHECKPOINT_GLOBALS); ctx.__enter__(); out = torch.load(buf, map_location='cpu', weights_only=True); ctx.__exit__(None, None, None); assert dict(out['cfg']) == {'a': 1, 'nested': {'b': 2, 'c': [3, 4]}}" \
    && install --directory --mode=0755 /opt/vonk/bin /inputs /outputs \
    && printf '%s\n' '#!/bin/sh' 'exec python3 /opt/vonk/source/run.py "$@"' > /opt/vonk/bin/pytorch-pipeline \
    && chmod 0755 /opt/vonk/bin/pytorch-pipeline \
    && useradd --uid 10001 --create-home --shell /usr/sbin/nologin vonk \
    && chown 10001:10001 /outputs

USER 10001:10001
ENTRYPOINT []
