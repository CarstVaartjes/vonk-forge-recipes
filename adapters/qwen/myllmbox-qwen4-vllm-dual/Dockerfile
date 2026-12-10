FROM myllmbox/qwen4-35b-a3b-cluster-vllm@sha256:732539217e244bad7829faee8316187c5e810d5011252fd6f92c609ade58d2ee

# myllmbox's qwen4-35B-A3B-cluster-recipe (v1.1) runs its own public image myllmbox/qwen4-35b-a3b-cluster-vllm:v1.1
# (recipe.yaml, server.image) on two Sparks: the one-box image (vLLM main f247de72, vllm/vllm-openai:qwen4, with the
# creator's DFlash2 taps, NVFP4 KV cache for SM121, dynamic draft depth, GB10 GEMM plans and fused hyper-connection
# kernel) plus b12x's one-shot RoCE all-reduce and dual-rail NCCL. We pin that image's linux/arm64 manifest
# (kit-lock.json) and patch nothing. The creator's run.sh starts `vllm serve` with --nnodes 2 and --headless on the
# worker; the Controller renders that launch, and the wrapper binds its rendezvous and execs vLLM through the peer
# watchdog. We add the Vonk launcher, the writable cache paths and the runtime user.
LABEL org.opencontainers.image.source="https://github.com/myllmbox/qwen4-35B-A3B-cluster-recipe" \
      org.opencontainers.image.revision="36b398597e618ada9a1e3edcd75c44746a585bff" \
      io.vonk.vllm.build-commit="f247de72ba79b767ef778ec3b8ae042f77f56c13"

COPY --chmod=0755 vllm-wrapper.py /opt/vonk/bin/vllm
COPY peer_watch.py /opt/vonk/bin/peer_watch.py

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
