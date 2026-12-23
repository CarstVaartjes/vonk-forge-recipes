FROM myllmbox/muse-glimmer-15-30b-nvfp4-cluster-vllm@sha256:271b90ec81962ca63840c1c16f9e19c73bbc5c46d33b0afd49e246d050399692

# myllmbox's Muse-Glimmer-1.5-30B-NVFP4-cluster-recipe runs its own public image (recipe.yaml, server.image) on two Sparks:
# the creator's one-Spark image (a vLLM nightly with the creator's GB10 and DFlash-2 patches) plus b12x's one-shot RoCE
# all-reduce for tensor parallelism over two, compiled into the image and not published. We pin that image's linux/arm64
# manifest (kit-lock.json). The creator's run.sh starts `vllm serve` with --nnodes 2 and --headless on the worker; the
# Controller renders that launch, and the wrapper binds its rendezvous and execs vLLM through the peer watchdog. We add the
# Vonk launcher, the writable cache paths, the runtime user, the shared media download step and the checkpoint's chat
# template with one changed line: enable_thinking or thinking false renders reasoning effort low.
LABEL org.opencontainers.image.source="https://github.com/myllmbox/Muse-Glimmer-1.5-30B-NVFP4-cluster-recipe" \
      org.opencontainers.image.revision="c8f8c829c88107702156ffe8ea97bd9299a188dd" \
      io.vonk.vllm.build-commit="5abeebdb5b181f4c625f00d58ae0cabb58c179d0"

COPY --chmod=0755 vllm-wrapper.py /opt/vonk/bin/vllm
COPY peer_watch.py /opt/vonk/bin/peer_watch.py
COPY --chmod=0644 vonk-muse-glimmer-1-5-chat-template.jinja /opt/vonk/muse-glimmer-1-5-chat-template.jinja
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
