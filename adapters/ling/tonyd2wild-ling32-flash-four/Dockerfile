FROM vllm/vllm-openai@sha256:970ed99c193651b8507e4caa21baa1af6ef5fa05e74eaaa52ececfa263d9d53e

# tonyd2wild's Ling 3.2 Flash four-Spark kit runs the vLLM nightly vllm/vllm-openai:nightly-eff4de9be3c901c6ad12cb651de64e4b10ced219
# (IMAGE= in launch-tp4.sh); we pin that image by digest. The kit's launcher mounts three patched vLLM files over
# site-packages (patches/prepare.sh builds them: the NVFP4 routed-expert mapping in fp8.py, the GB10 FP8 KV MLA decode
# fix and the torch allocator growth cap); here the same three patches (patches/*.patch, vendored from the kit) are
# applied once at build time, each file checked by sha256 before and after, and baked into the image. We add the Vonk
# launcher, its peer watchdog and the runtime user.
LABEL org.opencontainers.image.source="https://github.com/tonyd2wild/Ling-3.2-flash-NVFP4-4x-DGX-Spark" \
      org.opencontainers.image.revision="c61526ef7de3b311770968befc9b29a4e17a69bb" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0"

COPY patches/fp8_nvfp4a16.patch patches/triton_decode_attention.patch patches/extensible_kv_cache.patch /opt/vonk/patches/
COPY apply-patches.py /opt/vonk/apply-patches.py
COPY --chmod=0755 vllm-wrapper /opt/vonk/bin/vllm
COPY peer_watch.py /opt/vonk/bin/peer_watch.py
COPY verify-runtime.py /opt/vonk/verify-runtime.py

RUN python3 /opt/vonk/apply-patches.py \
    && python3 /opt/vonk/verify-runtime.py \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi

USER 10001:10001
ENTRYPOINT []
