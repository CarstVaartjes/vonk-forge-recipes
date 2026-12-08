FROM nvcr.io/nvidia/vllm@sha256:d661e4dc3972b9a3529f195fc404831e9e140863875b57a4e9013fac575f2ec9

# NVIDIA local-ai-inference-recipes v0.71: this tier runs the image the kit measured (its performance.yaml
# runtime_revision), pinned by the linux/arm64 manifest; only the licence, the Vonk launcher and the runtime user are added.
# The launcher sources the image's /etc/shinit_v2 (CUDA forward compat), as the kit's bash shell does; see vllm-wrapper.
LABEL org.opencontainers.image.source="https://github.com/NVIDIA/local-ai-inference-recipes" \
      org.opencontainers.image.revision="acef2a320c22eb3e1b530e5315253c0dc8932d25"
COPY LICENSE /opt/vonk/LICENSE.upstream
COPY --chmod=0755 vllm-wrapper /opt/vonk/bin/vllm
RUN python3 -c "import vllm" \
    && test -f /etc/shinit_v2 && test -x /usr/local/bin/cudaCheck && test -e /usr/local/cuda/compat/lib.real/libcuda.so.1 \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
