FROM docker.io/lmsysorg/sglang@sha256:ee7b5f2e97a68a122f172f26bbb6bc76f7f3e505999f302059364fd4d44eefaf

LABEL org.opencontainers.image.source="https://github.com/sojufx/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe" \
      org.opencontainers.image.revision="2b4040ac2a0350c902c62c04aca0ff794a99e11d" \
      org.opencontainers.image.licenses="Apache-2.0" \
      ai.vonkforge.runtime-interface="v1"

# sojufx's start.sh runs SGLang's Qwen4 day-0 image (lmsysorg/sglang, pinned by its linux/arm64 digest) unchanged,
# except that every start first runs scripts/sglang_image_fix.py, which drops the literal "<image>" text alias from the
# image's Qwen VL processor (it breaks the next real image turn of an agent chat that ever contained "<image>").
# The fix is idempotent and edits a file of the image, so we apply it once at build time, as root, and check that it
# took. We add the Vonk launcher and the runtime user.
COPY scripts/sglang_image_fix.py /opt/vonk/build/sglang_image_fix.py
RUN python3 -I /opt/vonk/build/sglang_image_fix.py \
    && rm -rf /opt/vonk/build
COPY --chmod=0755 sglang-serve /opt/vonk/bin/sglang-serve
RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /state --no-create-home --shell /usr/sbin/nologin vonk; fi \
    && install --directory --owner 10001 --group 10001 /state /outputs /outputs/cache

USER 10001:10001
ENTRYPOINT []
