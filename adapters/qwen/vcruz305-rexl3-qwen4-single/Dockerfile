# REXL3/REXL3 v0.1.6 (AGPL-3.0-only, commit 1e9a390d13a331532966f54b563ee381bec0f27c):
# prebuilt verified linux-aarch64 sm_121 rexl3-serve binary, as vcruz305/Qwen4-35B-A3B-SAGE-REXL3-recipe
# (folder dgx-spark) installs it via scripts/setup.sh. The binary is downloaded from the pinned
# GitHub release asset, checked by SHA-256, verified with --version against the pinned commit and
# sm_121 (with a stub libcuda.so.1 so no GPU is needed during build), and scanned with scan-sm121.py.
# The final stage runs on CUDA 13.0.2 runtime (ubuntu24.04) and checks ldd for missing shared
# libraries, behind the shared /opt/vonk/bin/rexl3-serve launcher (ulimit -n 65536, then exec).
ARG REXL3_RELEASE_TAG=v0.1.6
ARG REXL3_COMMIT=1e9a390d13a331532966f54b563ee381bec0f27c
ARG REXL3_CUDA_ARCH=sm_121
ARG REXL3_BIN_ASSET=rexl3-serve-0.1.6-1e9a390d-linux-aarch64-sm121
ARG REXL3_BIN_SHA256=c569d99a85238bd715e0a5b5a994a018aa17e61400f55ba06a6b93286cd06a0e

FROM docker.io/nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6 AS fetch
ARG REXL3_RELEASE_TAG
ARG REXL3_COMMIT
ARG REXL3_CUDA_ARCH
ARG REXL3_BIN_ASSET
ARG REXL3_BIN_SHA256
RUN apt-get update \
    && apt-get install --no-install-recommends --yes ca-certificates curl python3 \
    && rm -rf /var/lib/apt/lists/*
RUN test "$(uname -m)" = aarch64 \
    && curl -fsSL --retry 3 "https://github.com/REXL3/REXL3/releases/download/${REXL3_RELEASE_TAG}/${REXL3_BIN_ASSET}" \
        -o /tmp/rexl3-serve \
    && echo "${REXL3_BIN_SHA256}  /tmp/rexl3-serve" | sha256sum -c - \
    && chmod 0755 /tmp/rexl3-serve \
    && mkdir -p /stubs && ln -s /usr/local/cuda/lib64/stubs/libcuda.so /stubs/libcuda.so.1 \
    && ver=$(LD_LIBRARY_PATH=/stubs CUDA_VISIBLE_DEVICES=-1 /tmp/rexl3-serve --version 2>&1) \
        || { echo "rexl3-serve --version failed: $ver" >&2; exit 1; } \
    && echo "$ver" \
    && printf '%s\n' "$ver" | grep -qF -- "$(printf '%s' "${REXL3_COMMIT}" | cut -c1-8)" \
        || { echo "version does not report commit ${REXL3_COMMIT}" >&2; exit 1; } \
    && printf '%s\n' "$ver" | grep -Eq "cuda_arch[[:space:]]+${REXL3_CUDA_ARCH}([[:space:]]|\$)" \
        || { echo "version does not report cuda_arch ${REXL3_CUDA_ARCH}" >&2; exit 1; } \
    && if printf '%s\n' "$ver" | grep -Eq 'nvcc[[:space:]]+none|kernel_hash[[:space:]]+none'; then \
        echo "binary is a CPU-only stub" >&2; exit 1; fi
COPY scan-sm121.py /opt/vonk-build/scan-sm121.py
RUN python3 /opt/vonk-build/scan-sm121.py --require /tmp/rexl3-serve

FROM docker.io/nvidia/cuda:13.0.2-runtime-ubuntu24.04@sha256:bbfc230dfd4c3bb2eadacdc22cb7e2ea3453e93bb3ee40e241357eb0bcd5c6a6
ARG REXL3_COMMIT
LABEL org.opencontainers.image.title="REXL3 rexl3-serve for Qwen4-35B-A3B" \
      org.opencontainers.image.source="https://github.com/vcruz305/Qwen4-35B-A3B-SAGE-REXL3-recipe" \
      org.opencontainers.image.revision="c753387631433ebe86751fd3b6d6a4cfd05502b7" \
      org.opencontainers.image.licenses="AGPL-3.0-only" \
      io.vonk.rexl3.source="https://github.com/REXL3/REXL3" \
      io.vonk.rexl3.revision="${REXL3_COMMIT}" \
      ai.vonkforge.runtime-interface="v1"
COPY --from=fetch /tmp/rexl3-serve /opt/vonk/libexec/rexl3-serve
RUN ! ldd /opt/vonk/libexec/rexl3-serve | grep "not found" | grep -v -e libcuda.so -e libnvidia
COPY --chmod=0755 rexl3-serve /opt/vonk/bin/rexl3-serve
RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
