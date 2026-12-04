# drowzeys (keys) keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark at 439809da (Apache-2.0): Qwen4-35B-A3B NVFP4 with RadixArk's DFlash2
# drafter on one DGX Spark, served by TensorFold's native CUDA engine (Apache-2.0) at upstream commit c05d9ff3 (tensorfold-native 1.3.8)
# plus the creator's four patches (the a3b Flash Next shape, the MTP head's fused BF16 experts, DFlash2 on Flash Next).
# The creator's documented path (README "Quick start", oneshot.sh) installs the prebuilt server from the repository's v1.0 release,
# built from that source with -Dflashnext-shape=a3b; this recipe installs that same archive, checked against the SHA-256 oneshot.sh pins
# (BUNDLE_SHA256) and the binary against the SHA-256 the release notes and the archive's SHA256SUMS.txt list. The patches are not
# re-applied here: they are the archive's build input, not this image's. The archive ships the server binary only (no lib/, so no
# libtfgrammar: structured output and forced tool calls answer HTTP 400, as on the creator's machine). The binary links only libc;
# the NVIDIA driver (R580 or newer) supplies libcuda.so.1 and the base the CUDA 13 libraries it opens.
# This layer adds the Controller launcher wrapper at the platform's path, the licence texts and the non-root user.
FROM nvcr.io/nvidia/pytorch:26.07-py3@sha256:7531d90bcbe0e43e1f7363029c7e145ce90eebeb494a7b4695fdba0329d7c3c3

LABEL org.opencontainers.image.source="https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark" \
      org.opencontainers.image.revision="439809daba9d35e59a5f90e7071336007293f994" \
      org.opencontainers.image.licenses="Apache-2.0" \
      ai.vonkforge.runtime-interface="v1"

RUN curl -fsSL -o /tmp/tf-qwen4.tar.gz https://github.com/drowzeys/keys-TF-Qwen4-35B-NVFP4-DFlash2-DGX-Spark/releases/download/v1.0/tf-qwen4-35b-a3b-dgx-spark-linux-aarch64-v1.0.tar.gz \
    && echo "1a13b94c660580882ad1bbce8398350305fdddc3f5745b1b8606be751654ba7e  /tmp/tf-qwen4.tar.gz" | sha256sum -c - \
    && mkdir /opt/tensorfold \
    && tar -xzf /tmp/tf-qwen4.tar.gz -C /opt/tensorfold --strip-components=1 \
    && rm /tmp/tf-qwen4.tar.gz \
    && cd /opt/tensorfold && sha256sum -c SHA256SUMS.txt \
    && echo "9c3754779b3d3b254afeb908b5e7da4da146d35c42ec11ec7081eb289ad6d895  /opt/tensorfold/bin/tensorfold-native" | sha256sum -c - \
    && if ldd /opt/tensorfold/bin/tensorfold-native | grep "not found"; then exit 1; fi \
    && /opt/tensorfold/bin/tensorfold-native --version | grep -q "1.3.8"

COPY LICENSE NOTICE NOTICE-TensorFold THIRD_PARTY_NOTICES.md /opt/vonk/licenses/
COPY --chmod=0755 tensorfold-serve /opt/vonk/bin/tensorfold-serve
RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

# The engine writes its measured verify costs under $HOME/.cache/tensorfold and the driver its compute cache, both under the
# platform's writable /outputs/cache; the launcher builds the creator's serve folder of links under $TMPDIR.
ENV HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    CUDA_CACHE_PATH=/outputs/cache/cuda \
    TMPDIR=/outputs/cache/tmp
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
