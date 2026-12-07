FROM docker.io/eugr/spark-vllm-b12x@sha256:03a956544e9f9b4b7ba91690469fbe7848bdbef29a7d2e0f5788368467bb3595

# atakann's vllm-flash-next image: eugr's community vLLM b12x image that NVIDIA's model card names for
# DGX Spark (nightly-20261015, vLLM 8244d1c4), pinned by the linux/arm64 digest the kit's Dockerfile
# names, with the kit's environment copied as it is. The kit sets HOME=/cache so the compile caches
# persist; here they go to the writable /outputs/cache. We add the Controller rendezvous launcher with
# its peer watchdog and the runtime user.
LABEL org.opencontainers.image.source="https://github.com/atakann/dgx-spark-recipes" \
      org.opencontainers.image.revision="01bddf1598726a643d8c211c0c75883372fd5214" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"

ENV VLLM_PLE_TABLE_MEMORY=disk B12X_DISK_BACKEND=io_uring CUTE_DSL_ARCH=sm_121a \
    SAFETENSORS_FAST_GPU=1 VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_SSM_CONV_STATE_LAYOUT=DS \
    VLLM_USE_AOT_COMPILE=1 VLLM_USE_MEGA_AOT_ARTIFACT=1 VLLM_USE_V2_MODEL_RUNNER=1 \
    B12X_POLICY_MODE=auto VLLM_MXFP8_LM_HEAD=1 VLLM_B12X_MOE_FP4_LAYER_MAX_INPUT_SCALE=w13 \
    VLLM_B12X_MOE_FP4_FORCE_A16=1 B12X_W4A16_A4_PREFILL=1

COPY --chmod=0755 vllm-wrapper.py /opt/vonk/bin/vllm
COPY peer_watch.py /opt/vonk/bin/peer_watch.py

RUN test -x /opt/vonk/bin/vllm \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --owner 10001 --group 10001 /state /outputs /outputs/cache

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HOME=/state \
    XDG_CACHE_HOME=/outputs/cache \
    VLLM_CACHE_ROOT=/outputs/cache/vllm \
    TRITON_CACHE_DIR=/outputs/cache/triton \
    TORCH_EXTENSIONS_DIR=/outputs/cache/torch_extensions \
    FLASHINFER_WORKSPACE_BASE=/outputs/cache

WORKDIR /state
COPY LICENSE /opt/vonk/LICENSE.dgx-spark-recipes
USER 10001:10001
ENTRYPOINT []
