# REXL3/REXL3 (AGPL-3.0-only) v0.1.5: rexl3-serve, a Rust and CUDA engine that serves EXL3 and SAGE-REXL3 packs with its own
# OpenAI-compatible server, here for vcruz305's DeepSeek-V4.1-Flash-1214 SAGE REXL3 2.84 bpw pack split across two DGX Sparks (GB10,
# sm_121). The creator's kit (vcruz305/DeepSeek-V4.1-Flash-1214-SAGE-REXL3-recipe, folder 2x-dgx-spark) installs the engine's prebuilt
# release binary with scripts/setup.sh; this installs the same asset, pinned by its sha256, with the checks of the one-Spark adapter
# (vcruz305-rexl3-1214-single, whose header explains the release's commit and why the kit's source build is not carried), and adds the
# two libraries the engine opens at run time in a two-rank group: NCCL (libnccl.so.2) and the RDMA verbs (libibverbs.so.1).
# The kit declares the engine commit in 2x-dgx-spark/scripts/env.sh (REXL3_COMMIT, a git-ref in kit-lock.json); these ARGs and the two
# digests are moved by hand with the lock.
# Source: https://github.com/REXL3/REXL3/releases/tag/v0.1.5
ARG REXL3_RELEASE_TAG=v0.1.5
ARG REXL3_COMMIT=5b710c61554ea4a65ba798a32e3405a12ce3a9c1
ARG REXL3_BINARY_SHA256=438ecd8692cec6884531afb6dcad00d0eb8a37810b3434ee687cad945bad2b5d
ARG REXL3_SOURCE_SHA256=78e81b2165ef59b038e0505b099d177b422b8a57f7232ea6b4d9c2ab50f1d56f
ARG REXL3_CUDA_ARCH=sm_121

# The CUDA devel base holds the CUDA libraries the binary links and the stub libcuda its version check needs.
FROM docker.io/nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6 AS release
ARG REXL3_RELEASE_TAG
ARG REXL3_COMMIT
ARG REXL3_BINARY_SHA256
ARG REXL3_SOURCE_SHA256
ARG REXL3_CUDA_ARCH
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl python3 \
    && rm -rf /var/lib/apt/lists/*
RUN test "$(uname -m)" = aarch64 \
    && mkdir /src /out \
    && curl -fsSL --retry 3 -o /out/rexl3-serve \
        "https://github.com/REXL3/REXL3/releases/download/${REXL3_RELEASE_TAG}/rexl3-serve-${REXL3_RELEASE_TAG#v}-$(printf '%.8s' "${REXL3_COMMIT}")-linux-aarch64-sm121" \
    && echo "${REXL3_BINARY_SHA256}  /out/rexl3-serve" | sha256sum -c - \
    && chmod 0755 /out/rexl3-serve \
    && curl -fsSL --retry 3 -o /tmp/rexl3-source.tar.gz \
        "https://github.com/REXL3/REXL3/releases/download/${REXL3_RELEASE_TAG}/rexl3-engine-source-${REXL3_RELEASE_TAG#v}-$(printf '%.8s' "${REXL3_COMMIT}").tar.gz" \
    && echo "${REXL3_SOURCE_SHA256}  /tmp/rexl3-source.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/rexl3-source.tar.gz -C /src LICENSE NOTICE THIRD_PARTY_NOTICES.md .rexl3_commit \
    && test "$(cat /src/.rexl3_commit)" = "${REXL3_COMMIT}" \
    && rm /tmp/rexl3-source.tar.gz
# The binary reports its commit and CUDA arch without a GPU (a stub libcuda.so.1 satisfies the loader), as the kit's verify_runtime
# checks: the commit's first eight characters, cuda_arch, and a real nvcc and kernel hash (not a CPU-only stub).
RUN set -eu; \
    mkdir /stubs && ln -s /usr/local/cuda/lib64/stubs/libcuda.so /stubs/libcuda.so.1; \
    ver=$(LD_LIBRARY_PATH=/stubs CUDA_VISIBLE_DEVICES=-1 /out/rexl3-serve --version 2>&1) \
        || { echo "rexl3-serve --version failed: $ver" >&2; exit 1; }; \
    echo "$ver"; \
    printf '%s\n' "$ver" | grep -qF -- "$(printf '%.8s' "${REXL3_COMMIT}")" || { echo "version does not report commit ${REXL3_COMMIT}" >&2; exit 1; }; \
    printf '%s\n' "$ver" | grep -Eq "cuda_arch[[:space:]]+${REXL3_CUDA_ARCH}([[:space:]]|\$)" || { echo "version does not report cuda_arch ${REXL3_CUDA_ARCH}" >&2; exit 1; }; \
    if printf '%s\n' "$ver" | grep -Eq 'nvcc[[:space:]]+none|kernel_hash[[:space:]]+none'; then echo "binary is a CPU-only stub" >&2; exit 1; fi
COPY scan-sm121.py /opt/vonk-build/scan-sm121.py
RUN python3 /opt/vonk-build/scan-sm121.py --require /out/rexl3-serve
# The CUDA libraries the binary links (cudart, cuBLAS, cuBLASLt and whatever they need), dereferenced from the devel image.
RUN mkdir /libs \
    && ldd /out/rexl3-serve | awk '$3 ~ "^/usr/local/cuda" {print $3}' | sort -u | xargs cp -L -t /libs/

FROM docker.io/nvidia/cuda:13.0.2-base-ubuntu24.04@sha256:2ab6381d970b211fb93853796dc6707eb8a72575a375c422b17cf4d8b2641701
LABEL org.opencontainers.image.title="REXL3 rexl3-serve for DeepSeek-V4.1-Flash-1214 SAGE REXL3 on two DGX Sparks" \
      org.opencontainers.image.source="https://github.com/vcruz305/DeepSeek-V4.1-Flash-1214-SAGE-REXL3-recipe" \
      org.opencontainers.image.revision="c03c45fb9b008ee2e8105eaa5155320e91827129" \
      org.opencontainers.image.licenses="AGPL-3.0-only" \
      io.vonk.rexl3.source="https://github.com/REXL3/REXL3/releases/tag/v0.1.5" \
      io.vonk.rexl3.revision="5b710c61554ea4a65ba798a32e3405a12ce3a9c1" \
      ai.vonkforge.runtime-interface="v1"
# The kit installs no NCCL; this is the version the engine's own two-Spark DeepSeek profile locks (dependencies.lock.json of its
# release). ibverbs-providers carries the mlx5 provider.
# The engine loads both libraries by name while it starts, which ldd cannot see, so the build checks that the loader finds them.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libnccl2=2.30.7-1+cuda13.3 libibverbs1 ibverbs-providers \
    && rm -rf /var/lib/apt/lists/* \
    && ldconfig \
    && ldconfig -p | grep -q 'libnccl\.so\.2 ' \
    && ldconfig -p | grep -q 'libibverbs\.so\.1 '
COPY --from=release /libs/ /usr/local/cuda/targets/sbsa-linux/lib/
COPY --from=release /src/LICENSE /src/NOTICE /src/THIRD_PARTY_NOTICES.md /usr/share/doc/rexl3/
COPY --from=release /out/rexl3-serve /opt/vonk/libexec/rexl3-serve
RUN ! ldd /opt/vonk/libexec/rexl3-serve | grep "not found" | grep -v -e libcuda.so -e libnvidia
COPY --chmod=0755 rexl3-serve /opt/vonk/bin/rexl3-serve
RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
