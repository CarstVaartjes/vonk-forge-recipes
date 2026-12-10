# Nosia AI nosia-qwen4-spark (dilolabs/nosia-qwen4-spark, MIT) at 5e370fc9: Qwen4-35B-A3B-FP8 with RadixArk's DFlash2 drafter on one
# DGX Spark, served by TensorFold's native CUDA engine (v1.2.7) plus the kit's patches 0001-0023 and the Nosia v4 Marlin DFlash2 proposal
# kernel. The creator publishes this image (README: `docker pull ghcr.io/nosia-ai/qwen4-tensorfold:v4`; the tag names the image whose
# local ID the launcher checks), so the recipe runs it by digest and adds only the Controller launcher wrapper, the licence texts and
# the non-root user. The image carries the engine in /opt/tensorfold (kernels embedded, libtfgrammar, libjpeg-turbo, libwebp and PDFium).
FROM ghcr.io/nosia-ai/qwen4-tensorfold@sha256:d55976fe3b7268a8d0bf2290f6bcf4e9cef51e787bb4da64f4d4106ac4db8b1d

LABEL org.opencontainers.image.source="https://github.com/dilolabs/nosia-qwen4-spark" \
      org.opencontainers.image.revision="5e370fc9666974744b707bba8b4423c5cd1458c0" \
      org.opencontainers.image.licenses="MIT" \
      ai.vonkforge.runtime-interface="v1"

COPY licenses /opt/vonk/licenses
COPY --chmod=0755 tensorfold-serve /opt/vonk/bin/tensorfold-serve
RUN test -x /opt/tensorfold/native/bin/tensorfold-native \
    && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# The engine writes its measured costs under $HOME/.cache/tensorfold and the driver its compute cache, both under the platform's
# writable /outputs/cache (the creator's launcher binds /cache for the same files).
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    CUDA_CACHE_PATH=/outputs/cache/cuda \
    TMPDIR=/outputs/cache/tmp
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
