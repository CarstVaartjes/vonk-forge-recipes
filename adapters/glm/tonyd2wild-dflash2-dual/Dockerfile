# tonyd2wild's published image of his GLM-5.3-Flash NVFP4 DFlash2 two-Spark kit (d061f26a, no licence file): vLLM glm53
# day-0 image with the kit's v1-v9 SM121 patch stack and the DFlash2 overlay, tag sm121-v11-dflash2. The kit's previous-recipe
# launcher (launch-glm53-vllm-tp2-dflash2.sh, CURRENT.md) runs exactly this tag; this recipe runs that image, pinned by digest,
# and does not rebuild it from the kit's sources. This layer adds what that launcher mounts at run time (the kit's SM121 indexer
# patch, which the kit says the engine dies without past ~24K context, and the #18 prefix-cache repair for the drafter group,
# applied to the image's coordinator as the kit's patch script does), the kit's multimodal chat template, the Controller
# placement wrapper at the platform's launcher path, and the non-root user. Base: the linux/arm64 image
# ghcr.io/tonyd2wild/vllm-glm53-flash, by digest.
FROM ghcr.io/tonyd2wild/vllm-glm53-flash:sm121-v11-dflash2@sha256:4def0ef644cb2e9814136dcffd5e385e21bc594f48f3b292234051904abe85a6

LABEL org.opencontainers.image.source="https://github.com/tonyd2wild/GLM-5.3-Flash-NVFP4-DFlash2-2x-DGX-Spark" \
      org.opencontainers.image.revision="d061f26ad3ec5c3c04f64aad7516dbe62a8aa6af" \
      ai.vonkforge.runtime-interface="v1"

# The kit bind-mounts this file over vLLM's kpool indexer (-v $HOME/patches/sparse_attn_indexer_kpool.py:...:ro).
COPY sparse_attn_indexer_kpool_sm121.py /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/sparse_attn_indexer_kpool.py
COPY --chmod=0755 vllm-wrapper.py /opt/vonk/bin/vllm
COPY peer_watch.py /opt/vonk/bin/peer_watch.py
COPY verify-runtime.py /opt/vonk/verify-runtime.py
COPY chat_template_mm.jinja /opt/vonk/templates/glm53-chat-template-mm.jinja

# The published v11 tag still carries the zero-hit coordinator; the kit patches it with this exact script (the script fails
# the build on any anchor mismatch) and bind-mounts the result.
COPY patch_prefix_cache_draft_group.py /tmp/patch_prefix_cache_draft_group.py
RUN python3 /tmp/patch_prefix_cache_draft_group.py && rm /tmp/patch_prefix_cache_draft_group.py

RUN chmod 0644 /usr/local/lib/python3.12/dist-packages/vllm/model_executor/layers/sparse_attn_indexer_kpool.py \
    && python3 /opt/vonk/verify-runtime.py \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --mode=0755 /inputs \
    && install --directory --owner 10001 --group 10001 /state /outputs /outputs/cache /outputs/cache/triton

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1 \
    VLLM_ENGINE_READY_TIMEOUT_S=3600 \
    TORCH_CUDA_ARCH_LIST=12.1a \
    FLASHINFER_CUDA_ARCH_LIST=12.1a \
    FLASHINFER_DISABLE_VERSION_CHECK=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    HOME=/state \
    XDG_CACHE_HOME=/outputs/cache \
    VLLM_CACHE_ROOT=/outputs/cache \
    TRITON_CACHE_DIR=/outputs/cache/triton

WORKDIR /state
USER 10001:10001
ENTRYPOINT []
