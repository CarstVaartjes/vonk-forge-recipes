FROM vllm/vllm-openai@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67

# bonellisystems' 4x DGX Spark Qwen4-35B-A3B kit (17b8c7b0) publishes a vLLM TP=4 reference tier
# (scripts/start_4x_vllm_tp4_roce.sh): the day-0 image vllm/vllm-openai:qwen4 run as it is, Ray-free native multi-node
# (--distributed-executor-backend mp). We pin that image's linux/arm64 manifest by digest (index sha256:63a160da...).
# The kit patches nothing and declares no licence (the image's vLLM is Apache-2.0). We add the Controller placement
# wrapper at the platform's launcher path, the peer watch it execs through, the writable cache paths and the runtime
# user.
LABEL org.opencontainers.image.source="https://github.com/bonellisystems/Qwen4-35B-A3B-4x-DGX-Spark" \
      org.opencontainers.image.revision="17b8c7b0f4ac79833fe87f3cac4eda87f34ee590" \
            io.vonk.vllm.build-commit="f247de72ba79b767ef778ec3b8ae042f77f56c13"

COPY --chmod=0755 vllm-wrapper.py /opt/vonk/bin/vllm
COPY peer_watch.py /opt/vonk/bin/peer_watch.py

RUN command -v vllm >/dev/null \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --owner=10001 --group=10001 /outputs /outputs/cache

ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache/xdg \
    XDG_CONFIG_HOME=/outputs/cache/config \
    HF_HOME=/outputs/cache/huggingface \
    VLLM_CACHE_ROOT=/outputs/cache/vllm \
    TRITON_CACHE_DIR=/outputs/cache/triton \
    FLASHINFER_WORKSPACE_BASE=/outputs/cache/flashinfer \
    TORCH_HOME=/outputs/cache/torch \
    TORCH_EXTENSIONS_DIR=/outputs/cache/torch_extensions \
    TORCHINDUCTOR_CACHE_DIR=/outputs/cache/torchinductor \
    CUDA_CACHE_PATH=/outputs/cache/cuda

WORKDIR /tmp
USER 10001:10001
ENTRYPOINT []
