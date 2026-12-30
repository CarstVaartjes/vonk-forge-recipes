FROM myllmbox/hy41-flash-nvfp4-cluster-vllm@sha256:398e8608a2bc064644a7f5cc6959e9210b0bff94cfc1645727883ec2ebd3d10d

# myllmbox's Hy4.1-flash-NVFP4-cluster-recipe (v1.1) runs its own public image
# myllmbox/hy41-flash-nvfp4-cluster-vllm:v1.1 (recipe.yaml, server.image) on two Sparks:
# the one-box v1.1 image (vLLM 0.1.dev28226+gfb3ddf7fb.d20261222, torch 2.14 + CUDA 13.0,
# with the creator's GB10/Engram/dense-layer/depth/drafter tuning) plus two-box cluster
# patches (TP=2, cold-load slice fix), compiled into the image and not published. We pin that
# image's manifest digest (kit-lock.json). The creator's run.sh starts `vllm serve` with
# --nnodes 2 and --headless on the worker; the Controller renders that launch, and the shared
# wrapper binds its rendezvous and execs vLLM through the peer watchdog. We add the Vonk
# launcher, writable cache paths, the runtime user and the shared media download step.
LABEL org.opencontainers.image.source="https://github.com/myllmbox/Hy4.1-flash-NVFP4-cluster-recipe" \
      org.opencontainers.image.revision="2c5060dfcacc6d5b2cece64cbd47b3dc0f6b300a" \
      io.vonk.vllm.build-commit="fb3ddf7fb5a34122772300a0d3d3c1cddb921491"

COPY --chmod=0755 vllm-wrapper.py /opt/vonk/bin/vllm
COPY peer_watch.py /opt/vonk/bin/peer_watch.py

COPY cap-vllm-media.py /tmp/cap-vllm-media.py
RUN python3 /tmp/cap-vllm-media.py && rm /tmp/cap-vllm-media.py

RUN { test -x /usr/local/bin/vllm || test -x /usr/bin/vllm; } \
    && test -x /opt/vonk/bin/vllm \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --owner 10001 --group 10001 /state /outputs /outputs/cache

ENV XDG_CONFIG_HOME=/outputs/cache/config \
    HF_HOME=/outputs/cache/huggingface \
    VLLM_CACHE_ROOT=/outputs/cache/vllm \
    TRITON_CACHE_DIR=/outputs/cache/triton \
    FLASHINFER_WORKSPACE_BASE=/outputs/cache/flashinfer-workspace \
    TORCH_HOME=/outputs/cache/torch \
    TORCH_EXTENSIONS_DIR=/outputs/cache/torch_extensions \
    TORCHINDUCTOR_CACHE_DIR=/outputs/cache/torchinductor \
    CUDA_CACHE_PATH=/outputs/cache/cuda \
    VLLM_NO_USAGE_STATS=1

WORKDIR /state
USER 10001:10001
ENTRYPOINT []
