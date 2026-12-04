FROM docker.io/eugr/spark-vllm-b12x@sha256:19ab778dd57f019c44caf5df91a671cf688923d1ca9fa8ce92be0c9acb46d215

LABEL org.opencontainers.image.source="https://github.com/MiaAI-Lab/Ornith-1.5-35B-A3B-DGX-Spark" \
      org.opencontainers.image.revision="9fd7fe7896230550fad1c773e85ad765292cfde5" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

# The base follows eugr's published :latest, as upstream start.sh names it.
# Upstream start.sh also bind-mounts two patched files over the standalone
# b12x package (patches/, kept as vendored upstream). That package is gone:
# b12x now ships inside FlashInfer (flashinfer/experimental/b12x), which no
# longer has the metadata_row bug and runs W4A16 route packing on a
# caller-owned, prewarmed workspace. The overlays would land on a path
# nothing imports, so the image carries none.
RUN install --directory --mode=0755 /opt/vonk/bin \
    && ln -s "$(command -v vllm)" /opt/vonk/bin/vllm \
    && test -x /opt/vonk/bin/vllm \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --owner 10001 --group 10001 /state /outputs /outputs/cache /outputs/cache/triton

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 \
    VLLM_ENGINE_READY_TIMEOUT_S=3600 \
    HOME=/state \
    XDG_CACHE_HOME=/outputs/cache \
    TRITON_CACHE_DIR=/outputs/cache/triton \
    FLASHINFER_WORKSPACE_BASE=/outputs/cache \
    TORCH_EXTENSIONS_DIR=/outputs/cache/torch-extensions

WORKDIR /state
USER 10001:10001
ENTRYPOINT []
