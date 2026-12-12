FROM nvcr.io/nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6

LABEL org.opencontainers.image.source="https://github.com/ACE-Music/ACE-Music-V1-Flash" \
      org.opencontainers.image.revision="dfce24a0d9d371cdaca65fc4b2b7ffcbaea9f43b" \
      org.opencontainers.image.licenses="Apache-2.0" \
      io.vonk.adapter="ace-music-v1-flash-vllm" \
      io.vonk.agent-protocol.wheel-sha256="9db7484767d0eaec9a0c20a6f18c1c995570c5588ffed8bee3da4a70022cc625"

# The creator's NVIDIA Linux environment, as its own setup builds it (src/crates/acemusic/src/runtime.rs):
# uv 0.13.12 (the version runtime.rs pins), a uv-managed CPython 3.13, and `uv sync --frozen --no-dev` with
# the pytorch and vllm extras from the creator's uv.lock at this commit. That lock resolves Linux aarch64
# from PyPI: torch 2.14.0 on the CUDA 13.0 wheels, vLLM 0.34.0, flash-linear-attention 0.6.0, and uv checks
# every wheel against the lock's hashes. The one change: the acemusic package itself is not built (that
# would fetch an unpinned setuptools); a .pth file puts the pinned source tree on the path instead.
# A devel base: Triton, TorchInductor and FlashInfer compile kernels at run time and need a host compiler,
# and cuobjdump runs the sm_121 scan below. CUDA 13.0 matches the cu130 wheels.
ARG UV_VERSION=0.13.12
ARG UV_SHA256=33566e9a9736a658745e843cae59e9d749c46b370ec1a96394a1bbae4cfc64bc
ARG ACEMUSIC_COMMIT=dfce24a0d9d371cdaca65fc4b2b7ffcbaea9f43b
ARG ACEMUSIC_ARCHIVE_SHA256=b80ec00494c0e79ea329cc91b7231f9230011065b330e178c8fe920b12c9ab50

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1

RUN apt-get update \
    && apt-get install --no-install-recommends --yes \
        build-essential \
        ca-certificates \
        curl \
        libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

RUN curl --fail --silent --show-error --location --retry 5 --output /tmp/uv.tgz \
        "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-aarch64-unknown-linux-gnu.tar.gz" \
    && echo "${UV_SHA256}  /tmp/uv.tgz" | sha256sum --check --strict - \
    && tar --extract --gzip --file /tmp/uv.tgz --directory /usr/local/bin --strip-components=1 \
    && rm /tmp/uv.tgz \
    && curl --fail --silent --show-error --location --retry 5 --output /tmp/acemusic.tar.gz \
        "https://codeload.github.com/ACE-Music/ACE-Music-V1-Flash/tar.gz/${ACEMUSIC_COMMIT}" \
    && echo "${ACEMUSIC_ARCHIVE_SHA256}  /tmp/acemusic.tar.gz" | sha256sum --check --strict - \
    && install --directory --mode=0755 /opt/acemusic \
    && tar --extract --gzip --file /tmp/acemusic.tar.gz --directory /opt/acemusic --strip-components=1 \
    && rm /tmp/acemusic.tar.gz

WORKDIR /opt/acemusic
RUN export UV_PYTHON_INSTALL_DIR=/opt/uv-python UV_PYTHON_DOWNLOADS=automatic UV_NO_CACHE=1 \
        UV_PROJECT_ENVIRONMENT=/opt/acemusic/.venv \
    && uv sync --python 3.13 --managed-python --no-dev --frozen --extra pytorch --extra vllm --no-install-project \
    && echo /opt/acemusic > "$(/opt/acemusic/.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/acemusic-source.pth"

COPY vonk_agent_protocol-4.1.0-py3-none-any.whl /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl
RUN printf '%s  %s\n' 9db7484767d0eaec9a0c20a6f18c1c995570c5588ffed8bee3da4a70022cc625 \
        /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl | sha256sum --check --strict - \
    && UV_NO_CACHE=1 uv pip install --python /opt/acemusic/.venv/bin/python --no-index --no-deps \
        /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl \
    && rm /tmp/vonk_agent_protocol-4.1.0-py3-none-any.whl

# Build-time sm_121 kernel scan (scan-sm121.py): vLLM's compiled ops from the locked environment (the 0.34.0
# aarch64 wheel's _C and _moe_C stable-libtorch modules) must carry a loadable image. Not covered: torch's, FlashInfer's and flash-linear-attention's own wheels, and the Triton,
# TorchInductor and FlashInfer kernels that compile at run time.
COPY scan-sm121.py /opt/scan-sm121.py
RUN set -eux; \
    SP="$(/opt/acemusic/.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"; \
    PATH="$PATH:/usr/local/cuda/bin" /opt/acemusic/.venv/bin/python /opt/scan-sm121.py \
        --require "$SP/vllm/_C_stable_libtorch.abi3.so" --require "$SP/vllm/_moe_C_stable_libtorch.abi3.so"; \
    rm /opt/scan-sm121.py

COPY NOTICE /opt/vonk/source/NOTICE
COPY job.py /opt/vonk/source/job.py

# Build-time import smoke (no GPU, no weights): the modules the creator's own setup checks
# (runtime.rs validate_python), the creator's command line, and the protocol model the job reads.
RUN /opt/acemusic/.venv/bin/python -c "import acemusic.engine, acemusic.generate, numpy, scipy, soundfile, transformers, importlib.util; missing = [n for n in ('torch', 'vllm', 'fla') if importlib.util.find_spec(n) is None]; assert not missing, missing; from vonk_agent_protocol.job_inputs import RecipeJobInputManifest" \
    && install --directory --mode=0755 /opt/vonk/bin /inputs /outputs \
    && printf '%s\n' '#!/bin/sh' 'exec /opt/acemusic/.venv/bin/python /opt/vonk/source/job.py "$@"' > /opt/vonk/bin/pytorch-pipeline \
    && chmod 0755 /opt/vonk/bin/pytorch-pipeline \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && chown 10001:10001 /outputs

ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache/xdg \
    XDG_CONFIG_HOME=/outputs/cache/config \
    XDG_DATA_HOME=/outputs/cache/data \
    HF_HOME=/outputs/cache/huggingface \
    TRITON_CACHE_DIR=/outputs/cache/triton \
    TORCH_HOME=/outputs/cache/torch \
    TORCHINDUCTOR_CACHE_DIR=/outputs/cache/torchinductor \
    CUDA_CACHE_PATH=/outputs/cache/cuda \
    VLLM_CACHE_ROOT=/outputs/cache/vllm \
    FLASHINFER_WORKSPACE_BASE=/outputs/cache/flashinfer
WORKDIR /tmp
USER 10001:10001
ENTRYPOINT []
