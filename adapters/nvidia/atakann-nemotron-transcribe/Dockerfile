FROM docker.io/nvidia/cuda@sha256:933d999bafbc7afa344e0e600fec13a6c3c0a191225fcd65db22185679b1476f

LABEL org.opencontainers.image.source="https://github.com/atakann/dgx-spark-recipes" \
      org.opencontainers.image.revision="01bddf1598726a643d8c211c0c75883372fd5214" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"

# atakann's images/nemotron-transcribe: Nemotron 3.5 Transcribe on vLLM with the NeMo Speech plugin, set up
# the way the model card says (uv sync --locked from NeMo Speech's own uv.lock), on the CUDA 12.9 devel base
# the kit pins by digest. The kit creates a Python 3.13 venv; uv sync recreates it on NeMo Speech's pinned
# Python 3.12 (.python-version), so the image runs 3.12, as the kit's does. uv 0.13.1 is the kit's
# digest-checked release. The kit fetches NeMo Speech at 2ed70aba with git; this image takes the same commit
# as a digest-checked codeload archive.
# No weights inside. We add the Vonk launcher, the writable cache paths and the runtime user.
ARG UV_VERSION=0.13.1
ARG UV_SHA256=9041c73c99fdc5892cf128140beb354eca9231d502068cc36e6cb53a8e59ad14
ARG NEMO_SHA=2ed70aba1104df1940af0d6a0b811d3e255f3053
ARG NEMO_ARCHIVE_SHA256=858ae95ea87f8d26a8f5b485d7b55c406c51bc918b612e2105ffc210119ac79a

RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates curl ffmpeg \
    && rm -rf /var/lib/apt/lists/*
RUN curl -sfL -o /tmp/uv.tgz \
      https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-aarch64-unknown-linux-gnu.tar.gz \
    && echo "${UV_SHA256}  /tmp/uv.tgz" | sha256sum -c - \
    && tar -xzf /tmp/uv.tgz -C /usr/local/bin --strip-components=1 && rm /tmp/uv.tgz

WORKDIR /opt/nemo-speech
RUN curl -fsSL -o /tmp/nemo-speech.tar.gz "https://codeload.github.com/NVIDIA-NeMo/Speech/tar.gz/${NEMO_SHA}" \
    && echo "${NEMO_ARCHIVE_SHA256}  /tmp/nemo-speech.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/nemo-speech.tar.gz -C /opt/nemo-speech --strip-components=1 \
    && rm /tmp/nemo-speech.tar.gz
# uv's managed Pythons (that 3.12 included) go to /opt/uv-python for every uv command of the step, not root's
# 0700 home where the kit (running as root) keeps them: the venv's python links there and the runtime user must
# reach it.
# av and opencv-python-headless at the kit's versions, from requirements.lock with --require-hashes (generated
# from requirements.in by the command in its header); NeMo Speech itself builds with the locked setuptools.
COPY requirements.lock /opt/vonk/build/requirements.lock
RUN export UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    && uv venv --python 3.13 .venv \
    && UV_PROJECT_ENVIRONMENT=/opt/nemo-speech/.venv uv sync --extra asr --extra vllm --locked --no-install-project \
    && uv pip install --python .venv/bin/python --no-deps --no-build-isolation -e . \
    && uv pip install --python .venv/bin/python --require-hashes --no-deps -r /opt/vonk/build/requirements.lock \
    && rm -rf /opt/vonk/build

ENV PATH=/opt/nemo-speech/.venv/bin:$PATH \
    VLLM_PLUGINS=nemo_speechlm \
    VLLM_MAX_AUDIO_DECODE_DURATION_S=3600 \
    VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=180 \
    VLLM_USE_V2_MODEL_RUNNER=0

# Build-time sm_121 kernel scan (scan-sm121.py): vLLM's compiled ops from the locked environment must carry a
# loadable image. Not covered: torch's, FlashInfer's and the Mamba kernels' own wheels, and kernels that compile
# at run time.
COPY scan-sm121.py /opt/scan-sm121.py
RUN set -eux; \
    SP="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"; \
    python /opt/scan-sm121.py --require "$(ls "$SP"/vllm/_C*.abi3.so)" --require "$(ls "$SP"/vllm/_moe_C*.abi3.so)"; \
    rm /opt/scan-sm121.py

COPY --chmod=0755 vllm /opt/vonk/bin/vllm
RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --owner=10001 --group=10001 /outputs /outputs/cache
ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache/xdg \
    XDG_CONFIG_HOME=/outputs/cache/config \
    HF_HOME=/outputs/cache/huggingface \
    TRITON_CACHE_DIR=/outputs/cache/triton \
    TORCH_HOME=/outputs/cache/torch \
    TORCH_EXTENSIONS_DIR=/outputs/cache/torch_extensions \
    TORCHINDUCTOR_CACHE_DIR=/outputs/cache/torchinductor \
    CUDA_CACHE_PATH=/outputs/cache/cuda \
    VLLM_CACHE_ROOT=/outputs/cache/vllm \
    FLASHINFER_WORKSPACE_BASE=/outputs/cache/flashinfer
WORKDIR /tmp
USER 10001:10001
ENTRYPOINT []
