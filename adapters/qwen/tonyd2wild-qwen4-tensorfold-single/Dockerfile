# tonyd2wild's Qwen4-35B-A3B-DGX-Spark kit at d7c3e1bf (MIT): its default tier, launch/tensorfold.sh PROFILE=lossless, serves
# RadixArk's NVFP4 checkpoint with the DFlash2 drafter on TensorFold's native CUDA engine (Apache-2.0). The kit does not ship
# the engine: it builds keys' recipe (drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark), and measured the lossless tier on
# that recipe's first version, upstream TensorFold c05d9ff3 (tensorfold-native 1.3.8) plus its four patches, built with
# -Dflashnext-shape=a3b. This image installs keys' v1.0 release, the prebuilt server built from exactly that
# source and those flags, checked against the SHA-256 keys' v1.0 oneshot.sh pins. The archive ships the server binary only
# (no lib/, so no libtfgrammar: structured output and forced tool calls answer HTTP 400). The binary links only libc; the
# NVIDIA driver (R580 or newer) supplies libcuda.so.1 and the base the CUDA 13 libraries it opens.
# This layer adds the Controller launcher wrapper at the platform's path, the archive's licence texts and the non-root user.
FROM nvcr.io/nvidia/pytorch:26.07-py3@sha256:7531d90bcbe0e43e1f7363029c7e145ce90eebeb494a7b4695fdba0329d7c3c3

LABEL org.opencontainers.image.source="https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark" \
      org.opencontainers.image.revision="d7c3e1bf7fcf55a54570e03f47ed7ad4f0d4e986" \
      org.opencontainers.image.licenses="MIT AND Apache-2.0" \
      ai.vonkforge.runtime-interface="v1"

RUN curl -fsSL -o /tmp/tf-qwen4.tar.gz https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark/releases/download/v1.0/tf-qwen4-35b-a3b-dgx-spark-linux-aarch64-v1.0.tar.gz \
    && echo "1a13b94c660580882ad1bbce8398350305fdddc3f5745b1b8606be751654ba7e  /tmp/tf-qwen4.tar.gz" | sha256sum -c - \
    && mkdir /opt/tensorfold \
    && tar -xzf /tmp/tf-qwen4.tar.gz -C /opt/tensorfold --strip-components=1 \
    && rm /tmp/tf-qwen4.tar.gz \
    && if ldd /opt/tensorfold/bin/tensorfold-native | grep "not found"; then exit 1; fi \
    && /opt/tensorfold/bin/tensorfold-native --version | grep -q "1.3.8" \
    && mkdir -p /opt/vonk/licenses \
    && cp -a /opt/tensorfold/LICENSE /opt/tensorfold/NOTICE /opt/tensorfold/THIRD_PARTY_NOTICES.md /opt/tensorfold/LICENSES /opt/vonk/licenses/

COPY --chmod=0755 tensorfold-serve /opt/vonk/bin/tensorfold-serve
RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# The engine writes its measured verify costs under $HOME/.cache/tensorfold and the driver its compute cache, both under the
# platform's writable /outputs/cache; the launcher builds the kit's serve folder of links under $TMPDIR.
ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    CUDA_CACHE_PATH=/outputs/cache/cuda \
    TMPDIR=/outputs/cache/tmp
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
