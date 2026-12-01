FROM vllm/vllm-openai@sha256:970ed99c193651b8507e4caa21baa1af6ef5fa05e74eaaa52ececfa263d9d53e

# tonyd2wild's Ling 3.2 Air kit runs the vLLM nightly vllm/vllm-openai:nightly-eff4de9be3c901c6ad12cb651de64e4b10ced219
# (IMAGE= in launch_fp8.sh); we pin that image by digest. The kit's recommended FP8 KV launch mounts two patched
# vLLM files over site-packages; here the same two patches (fp8kv/*.patch, vendored from the kit) are applied once at
# build time, each file checked by sha256 before and after, and baked into the image. We add the Vonk launcher and
# the runtime user.
LABEL org.opencontainers.image.source="https://github.com/tonyd2wild/Ling-3.2-air-NVFP4-DGX-Spark" \
      org.opencontainers.image.revision="d2548801e02c3bfb337a35a9fd9b0d16d71df3f2" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"

COPY fp8kv/triton_decode_attention.patch fp8kv/extensible_kv_cache.patch /opt/vonk/fp8kv/
COPY apply-patches.py /opt/vonk/apply-patches.py
COPY --chmod=0755 vllm /opt/vonk/bin/vllm
COPY verify-runtime.py /opt/vonk/verify-runtime.py

RUN python3 /opt/vonk/apply-patches.py \
    && python3 /opt/vonk/verify-runtime.py \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi

USER 10001:10001
ENTRYPOINT []
