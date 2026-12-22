FROM vllm/vllm-openai@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67

# Blackwellboy's qwen4-be-spark-tp2 kit serves its Qwen4 35B-A3B BE NVFP4 weights on two Sparks with the vLLM image
# vllm/vllm-openai:qwen4 and claidler's two-Spark launcher (setup.sh: IMAGE and CLAIDLER_COMMIT, both in kit-lock.json).
# We pin that image's linux/arm64 manifest. claidler's start.sh bind-mounts nine changed vLLM and FlashInfer files over
# the image's own (DFlash2 support, GB10 kernels, the RoCE all-reduce); overlay/ holds them byte for byte and this image
# copies them to the same places. The launch itself (arguments, environment) is in the recipe; the Controller renders
# the ranks, and the wrapper binds the rendezvous and execs vLLM through the peer watchdog.
LABEL org.opencontainers.image.source="https://github.com/Blackwellboy/qwen4-be-spark-tp2" \
      org.opencontainers.image.revision="90b852af4ebdd9e6c617c103465db09b805171fe" \
      org.opencontainers.image.licenses="Apache-2.0" \
      io.vonk.vllm.build-commit="f247de72ba79b767ef778ec3b8ae042f77f56c13" \
      io.vonk.overlay.source="https://github.com/claidler/qwen4-35b-a3b-dgx-spark" \
      io.vonk.overlay.revision="6459eeb9c5158ebae3b9ed49bdc88afd7a53054a"

COPY overlay/ /tmp/overlay/
RUN set -eu; \
    cd /tmp/overlay; \
    sha256sum -c SHA256SUMS; \
    site=/usr/local/lib/python3.14/dist-packages; \
    put() { test -d "$(dirname "$site/$2")"; install --mode=0644 "$1" "$site/$2"; }; \
    put config.py vllm/model_executor/models/config.py; \
    put model.py vllm/models/qwen4_exp/nvidia/model.py; \
    put low_latency_gemm.py vllm/models/qwen4_exp/nvidia/low_latency_gemm.py; \
    put dflash_utils.py vllm/v1/worker/gpu/spec_decode/dflash/utils.py; \
    put b12x_roce_all_reduce.py vllm/distributed/device_communicators/b12x_roce_all_reduce.py; \
    put cuda_communicator.py vllm/distributed/device_communicators/cuda_communicator.py; \
    put parallel_state.py vllm/distributed/parallel_state.py; \
    put cake_jit.py flashinfer/experimental/cake_qsa_nvfp4/cake_jit.py; \
    put cake_build.json flashinfer/experimental/cake_qsa_nvfp4/build.json; \
    python3 -m py_compile ./*.py; \
    rm -rf /tmp/overlay

COPY --chmod=0755 vllm-wrapper.py /opt/vonk/bin/vllm
COPY peer_watch.py /opt/vonk/bin/peer_watch.py
RUN { test -x /usr/local/bin/vllm || test -x /usr/bin/vllm; } \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --owner=10001 --group=10001 /outputs /outputs/cache
COPY cap-vllm-media.py /tmp/cap-vllm-media.py
RUN python3 /tmp/cap-vllm-media.py && rm /tmp/cap-vllm-media.py

# start.sh keeps the Triton, FlashInfer, vLLM and RoCE caches in host folders; they live under the writable volume here.
ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    VLLM_CACHE_ROOT=/outputs/cache/vllm \
    TRITON_CACHE_DIR=/outputs/cache/triton \
    FLASHINFER_WORKSPACE_BASE=/outputs/cache/flashinfer \
    TORCH_EXTENSIONS_DIR=/outputs/cache/torch_extensions

WORKDIR /tmp
USER 10001:10001
ENTRYPOINT []
