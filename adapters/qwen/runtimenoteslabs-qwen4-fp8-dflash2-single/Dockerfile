FROM vllm/vllm-openai@sha256:d835af2c76ac370346ada7d8e8e61152fbf0a401b03f7732be3039fb49951d67

# runtimenoteslabs/home-ai-lab vllm/qwen4-35b-a3b.sh (dflash2 profile) runs vLLM's qwen4 image (IMAGE=, index digest
# sha256:63a160da...; kit-lock.json pins its linux/arm64 manifest) with overlay files bind-mounted over the image's own files
# and checked by SHA-256. The creator's vllm/qwen4-overlay/build-qwen4-overlay.sh builds them with docker on a workstation;
# here the same builders run at image build, in place, on the image's stock files (each builder refuses any other input), the
# outputs are checked against the same pinned SHA-256 values and written over the stock files, and the creator's
# vllm/overlay/build_pico12.py compiles the two pico12 extensions inside the image (no GPU needed) from knapcio's
# inkling_pico12 sources (also vendored, at the commit the creator pins) into /opt/ailab-q4-pico12, where the serve reads them.
LABEL org.opencontainers.image.source="https://github.com/runtimenoteslabs/home-ai-lab" \
      org.opencontainers.image.revision="37cef23cec188b7febd9c3240bb8312f58a41405" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"

ARG VL=/usr/local/lib/python3.14/dist-packages/vllm
COPY vllm/qwen4-overlay /tmp/ov/qwen4-overlay
COPY vllm/overlay/build_pico12.py /tmp/ov/build_pico12.py
COPY overlay/inkling_pico12 /tmp/ov/src

RUN set -e; T=/tmp/ov/out; Q=/tmp/ov/qwen4-overlay; N=$VL/models/qwen4_exp/nvidia; W=$VL/v1/worker/gpu; mkdir -p $T /opt/ailab-q4 /opt/ailab-q4-pico12 \
 && python3 -I $Q/make_q4_llgemm_pico.py $N/low_latency_gemm.py $T/low_latency_gemm.pico.py \
 && python3 -I $Q/make_q4_dflash.py $N/model.py $T/model.py \
 && python3 -I $Q/make_q4_allowlist.py $VL/model_executor/models/config.py $T/config.py \
 && python3 -I $Q/make_q4_dflash_head.py $W/spec_decode/dflash/config.py $T/dflash_config.py $W/spec_decode/dflash/utils.py $T/dflash_utils.py \
 && python3 -I $Q/make_q4_b_policy_runner.py $W/model_runner.py $T/model_runner.py \
 && printf '%s\n' \
    "3ef62449eca90449c4c9e00e444d89f372516bc65d1df9bb7ae9f5afa37e51d7  $T/low_latency_gemm.pico.py" \
    "7bead81bf6e2a3bdad7e46270cee6ac563b5d340a51332366c33a7122b9494aa  $Q/plans-qf3.json" \
    "e22680f986b6913c9b1db2ed07605ae18425ce68baeca090ca57ce8a03820888  $Q/ailab_q4_pico12.py" \
    "8b1e63c54a40b79726a3ab497cd2139b708ce4cd83a99a60ba61dbb6f7f5c78e  $T/model.py" \
    "4027183a20c4dc79e950e68c76b21294180eb54378a577574c9e69a791c72466  $T/config.py" \
    "cb51bc4764e51bc42dc5f4e92c4ef78dc6708d82af2f3f325ca90c616cefc620  $T/dflash_config.py" \
    "4a48ce4ba70d9d6ff2d16da2f3c699b55eb4c1837f2a320bff34cf827559ccbf  $T/dflash_utils.py" \
    "3893f9e73cc7f6601f8ae052d8cb69c63a0e131998baa99648de69477219162d  $T/model_runner.py" | sha256sum -c - \
 && cp $T/low_latency_gemm.pico.py $N/low_latency_gemm.py \
 && cp $Q/ailab_q4_pico12.py $N/ailab_q4_pico12.py \
 && cp $T/model.py $N/model.py \
 && cp $T/config.py $VL/model_executor/models/config.py \
 && cp $T/dflash_config.py $W/spec_decode/dflash/config.py \
 && cp $T/dflash_utils.py $W/spec_decode/dflash/utils.py \
 && cp $T/model_runner.py $W/model_runner.py \
 && cp $Q/plans-qf3.json /opt/ailab-q4/plans.json \
 && HOME=/tmp python3 /tmp/ov/build_pico12.py /tmp/ov/src /tmp/ov/build /opt/ailab-q4-pico12 \
 && chmod -R a+rX /opt/ailab-q4 /opt/ailab-q4-pico12 \
 && rm -rf /tmp/ov

RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --mode=0755 /opt/vonk/bin \
    && install --directory --owner=10001 --group=10001 /outputs /outputs/cache \
    && printf '%s\n' '#!/bin/sh' 'set -eu' 'mkdir -p "$HOME" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$HF_HOME" "$VLLM_CACHE_ROOT" "$TRITON_CACHE_DIR" "$TORCH_HOME" "$TORCH_EXTENSIONS_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH" "$UV_CACHE_DIR"' 'exec vllm "$@"' > /opt/vonk/bin/vllm \
    && chmod 0755 /opt/vonk/bin/vllm

ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache/xdg \
    XDG_CONFIG_HOME=/outputs/cache/config \
    HF_HOME=/outputs/cache/huggingface \
    VLLM_CACHE_ROOT=/outputs/cache/vllm \
    TRITON_CACHE_DIR=/outputs/cache/triton \
    TORCH_HOME=/outputs/cache/torch \
    TORCH_EXTENSIONS_DIR=/outputs/cache/torch_extensions \
    TORCHINDUCTOR_CACHE_DIR=/outputs/cache/torchinductor \
    CUDA_CACHE_PATH=/outputs/cache/cuda \
    UV_CACHE_DIR=/outputs/cache/uv

WORKDIR /tmp
USER 10001:10001
ENTRYPOINT []
