FROM docker.io/vllm/vllm-openai@sha256:1ee85ca80e0fc110017d79ea2081a0cbef9a208a05d7f22724801bcf6a956620

# atakann's images/vllm-bolt: the vLLM nightly 77154ca (NVIDIA's pin for Nemotron 3.5 Bolt), pinned by the
# linux/arm64 manifest of the index digest the kit's Dockerfile names, plus the b12x 1.5.1 kernels from PyPI
# and NVIDIA's "download-kernels" step at build time so the server starts offline, as the kit builds it. In
# FlashInfer 0.7.0.post1 that step pip-installs flashinfer-cubin and the flashinfer-jit-cache wheel with all its
# per-architecture providers from flashinfer.ai; here the same ten wheels come from a hash lock (kernels.lock),
# and the build fails unless the image's FlashInfer is 0.7.0.post1. We add the Vonk launcher, the writable cache paths (HF_MODULES_CACHE for the model's remote code) and the runtime user. b12x
# comes from a hash lock without its dependencies, which vLLM's own stack is expected to provide (the import check
# fails the build if one b12x imports is missing).
LABEL org.opencontainers.image.source="https://github.com/atakann/dgx-spark-recipes" \
      org.opencontainers.image.revision="01bddf1598726a643d8c211c0c75883372fd5214" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"

COPY requirements.lock /tmp/requirements.lock
RUN pip install --no-cache-dir --no-deps --require-hashes -r /tmp/requirements.lock \
    && python3 -c "import b12x" \
    && rm /tmp/requirements.lock
COPY kernels.lock /tmp/kernels.lock
RUN python3 -c "import flashinfer; assert flashinfer.__version__ == '0.7.0.post1', flashinfer.__version__" \
    && pip install --no-cache-dir --no-deps --require-hashes --index-url https://flashinfer.ai/whl/cu130 \
        --extra-index-url https://flashinfer.ai/whl -r /tmp/kernels.lock \
    && rm /tmp/kernels.lock
ENV VLLM_USE_V2_MODEL_RUNNER=1 MAX_JOBS=4

RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --mode=0755 /opt/vonk/bin \
    && install --directory --owner=10001 --group=10001 /outputs /outputs/cache \
    && printf '%s\n' '#!/bin/sh' 'set -eu' 'mkdir -p "$HOME" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$HF_HOME" "$HF_MODULES_CACHE" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH" "$UV_CACHE_DIR"' 'exec vllm "$@"' > /opt/vonk/bin/vllm \
    && chmod 0755 /opt/vonk/bin/vllm

ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache/xdg \
    XDG_CONFIG_HOME=/outputs/cache/config \
    HF_HOME=/outputs/cache/huggingface \
    HF_MODULES_CACHE=/outputs/cache/hf_modules \
    VLLM_CACHE_ROOT=/outputs/cache/vllm \
    TRITON_CACHE_DIR=/outputs/cache/triton \
    TORCH_HOME=/outputs/cache/torch \
    TORCH_EXTENSIONS_DIR=/outputs/cache/torch_extensions \
    TORCHINDUCTOR_CACHE_DIR=/outputs/cache/torchinductor \
    CUDA_CACHE_PATH=/outputs/cache/cuda \
    UV_CACHE_DIR=/outputs/cache/uv

WORKDIR /tmp
COPY LICENSE /opt/vonk/LICENSE.dgx-spark-recipes
USER 10001:10001
ENTRYPOINT []
