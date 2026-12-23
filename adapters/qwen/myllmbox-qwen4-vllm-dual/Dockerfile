FROM myllmbox/qwen4-35b-a3b-cluster-vllm@sha256:dc9056a94b1902f7fe1e030758cf8cdc8a7910fa8d642ff7ac4bc7006563149c

# myllmbox's qwen4-35B-A3B-cluster-recipe (v1.4) runs its own public image myllmbox/qwen4-35b-a3b-cluster-vllm:v1.4
# (recipe.yaml, server.image) on two Sparks: the one-box v1.4 image (vLLM main f247de72, vllm/vllm-openai:qwen4, with the
# creator's Qwen4/GB10 patches: DFlash2 drafting support and tuning, NVFP4 KV cache, tuned kernels, the mbx loader and
# prefill/decode optimizations) plus the creator's two-box cluster patches and tuning (b12x's one-shot RoCE all-reduce,
# dual-rail NCCL), compiled into the image and not published. We pin that image's linux/arm64 manifest
# (kit-lock.json). The creator's run.sh starts `vllm serve` with --nnodes 2 and --headless on the worker; the
# Controller renders that launch, and the wrapper binds its rendezvous and execs vLLM through the peer watchdog. We add
# the Vonk launcher, the writable cache paths, the runtime user and the shared media download step.
LABEL org.opencontainers.image.source="https://github.com/myllmbox/qwen4-35B-A3B-cluster-recipe" \
      org.opencontainers.image.revision="47226362e4250c309534d15d540412a166102fd6" \
      io.vonk.vllm.build-commit="f247de72ba79b767ef778ec3b8ae042f77f56c13"

COPY --chmod=0755 vllm-wrapper.py /opt/vonk/bin/vllm
COPY peer_watch.py /opt/vonk/bin/peer_watch.py

COPY cap-vllm-media.py /tmp/cap-vllm-media.py
RUN python3 /tmp/cap-vllm-media.py && rm /tmp/cap-vllm-media.py

RUN { test -x /usr/local/bin/vllm || test -x /usr/bin/vllm; } \
    && test -x /opt/vonk/bin/vllm \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --owner 10001 --group 10001 /state /outputs /outputs/cache

# The creator's run.sh mounts a per-box ./cache at /cache for these; they live under the platform's writable volume.
ENV HOME=/state \
    XDG_CACHE_HOME=/outputs/cache \
    VLLM_CACHE_ROOT=/outputs/cache/vllm \
    TRITON_CACHE_DIR=/outputs/cache/triton \
    FLASHINFER_WORKSPACE_BASE=/outputs/cache/flashinfer-workspace \
    TORCH_EXTENSIONS_DIR=/outputs/cache/torch_extensions \
    VLLM_NO_USAGE_STATS=1

WORKDIR /state
USER 10001:10001
ENTRYPOINT []
