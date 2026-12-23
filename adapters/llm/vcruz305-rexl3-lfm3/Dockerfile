# REXL3/REXL3 (AGPL-3.0-only, the creator's branch engine/lfm3-family, upstream pull request #250, not merged): rexl3-serve, a Rust and
# CUDA engine that serves EXL3 and SAGE-REXL3 packs with its own OpenAI-compatible server, here for vcruz305's LFM3 1.7B pack and its
# DFlash-2 draft on one DGX Spark (GB10, sm_121). The creator's kit (vcruz305/TWOMODELS-ONESPARK-Muse-Glimmer-1.5-and-LFM3-REXL3)
# runs this server beside a Muse Glimmer 1.5 server; bin/setup.sh builds each from its own branch. This builds the LFM3 one the same
# way: the CUDA 13.0 toolchain, Rust 1.89.0, REXL3_CUDA_ARCH=sm_121 and `cargo build --release --locked --bin rexl3-serve`, then
# installs the binary under /opt/vonk/libexec behind the launcher /opt/vonk/bin/rexl3-serve (it raises the open-file limit, then exec).
# Differences from the kit's build: the source is the commit's codeload archive checked by sha256 (it has no .git, so REXL3_COMMIT
# stamps the binary, as setup.sh does), and RUSTFLAGS names target-cpu=generic where the source's .cargo/config.toml says native: the
# image is built on a host that is not the Spark that runs it, and the engine's arithmetic does not depend on the CPU target.
# The build asserts that `rexl3-serve --version` reports the commit and sm_121, as setup.sh does, and scans the binary's device code
# for an image a GB10 loads (scan-sm121.py).
# The kit follows the branch head (LFM3_REXL3_BRANCH in bin/env.sh); kit-lock.json locks its commit, and this ARG and the archive digest
# are moved by hand with the lock.
# Source: https://github.com/REXL3/REXL3/tree/b212188476e69c6c75d4996a48e2bdea8dd23d9b
ARG REXL3_COMMIT=b212188476e69c6c75d4996a48e2bdea8dd23d9b
ARG REXL3_ARCHIVE_SHA256=33b620b62cc66db942ecabd5b8810b9706bdce424adeac21cbfb96b67740882b
ARG REXL3_CUDA_ARCH=sm_121

# The CUDA devel base fetches and unpacks the archive (the rust slim base has no curl).
FROM docker.io/nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6 AS source
ARG REXL3_COMMIT
ARG REXL3_ARCHIVE_SHA256
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
RUN mkdir /src \
    && curl -fsSL --retry 3 -o /tmp/rexl3.tar.gz "https://codeload.github.com/REXL3/REXL3/tar.gz/${REXL3_COMMIT}" \
    && echo "${REXL3_ARCHIVE_SHA256}  /tmp/rexl3.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/rexl3.tar.gz -C /src --strip-components=1 \
    && rm /tmp/rexl3.tar.gz

# Only the toolchain of this image is used: rust-toolchain.toml pins 1.89.0, and the compiler is called directly, not through rustup.
FROM docker.io/library/rust:1.89.0-slim-bookworm@sha256:d7fc7de78bb8c1469933aeecbf801314d30d7d6e9f0578bba4cfa285bfa37fe6 AS rust
RUN test "$(uname -m)" = aarch64

FROM docker.io/nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6 AS build
ARG REXL3_COMMIT
ARG REXL3_CUDA_ARCH
# A C toolchain for the linker and the C parts of the dependencies, and python3 for the source's .cargo/rustc-remap (its rustc wrapper).
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential ca-certificates python3 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=rust /usr/local/rustup/toolchains/1.89.0-aarch64-unknown-linux-gnu/ /opt/rust/
COPY --from=source /src/ /build/
WORKDIR /build
ENV PATH="/opt/rust/bin:${PATH}" CARGO_HOME=/cargo CUDA_HOME=/usr/local/cuda \
    REXL3_COMMIT=${REXL3_COMMIT} REXL3_CUDA_ARCH=${REXL3_CUDA_ARCH} RUSTFLAGS="-C target-cpu=generic"
RUN cargo build --release --locked --bin rexl3-serve
# The binary reports its commit and CUDA arch without a GPU (a stub libcuda.so.1 satisfies the loader); the check refuses a build stamped
# with another commit (an export's .rexl3_commit) or arch, or without nvcc and kernels.
RUN set -eu; \
    mkdir /stubs && ln -s /usr/local/cuda/lib64/stubs/libcuda.so /stubs/libcuda.so.1; \
    ver=$(LD_LIBRARY_PATH=/stubs CUDA_VISIBLE_DEVICES=-1 /build/target/release/rexl3-serve --version 2>&1) \
        || { echo "rexl3-serve --version failed: $ver" >&2; exit 1; }; \
    echo "$ver"; \
    printf '%s\n' "$ver" | grep -qF -- "${REXL3_COMMIT}" || { echo "version does not report commit ${REXL3_COMMIT}" >&2; exit 1; }; \
    printf '%s\n' "$ver" | grep -Eq "cuda_arch[[:space:]]+${REXL3_CUDA_ARCH}([[:space:]]|\$)" || { echo "version does not report cuda_arch ${REXL3_CUDA_ARCH}" >&2; exit 1; }; \
    if printf '%s\n' "$ver" | grep -Eq 'nvcc[[:space:]]+none|kernel_hash[[:space:]]+none'; then echo "binary is a CPU-only stub" >&2; exit 1; fi
COPY scan-sm121.py /opt/vonk-build/scan-sm121.py
RUN python3 /opt/vonk-build/scan-sm121.py --require /build/target/release/rexl3-serve
# The CUDA libraries the binary links (cudart, cuBLAS, cuBLASLt and whatever they need), dereferenced from the devel image.
RUN mkdir /libs \
    && ldd /build/target/release/rexl3-serve | awk '$3 ~ "^/usr/local/cuda" {print $3}' | sort -u | xargs cp -L -t /libs/

FROM docker.io/nvidia/cuda:13.0.2-base-ubuntu24.04@sha256:2ab6381d970b211fb93853796dc6707eb8a72575a375c422b17cf4d8b2641701
LABEL org.opencontainers.image.title="REXL3 rexl3-serve for LFM3" \
      org.opencontainers.image.source="https://github.com/vcruz305/TWOMODELS-ONESPARK-Muse-Glimmer-1.5-and-LFM3-REXL3" \
      org.opencontainers.image.revision="2f71220590cfd9db6489440bfaca28783fdad6c5" \
      org.opencontainers.image.licenses="AGPL-3.0-only" \
      io.vonk.rexl3.source="https://github.com/REXL3/REXL3" \
      io.vonk.rexl3.revision="b212188476e69c6c75d4996a48e2bdea8dd23d9b" \
      ai.vonkforge.runtime-interface="v1"
COPY --from=build /libs/ /usr/local/cuda/targets/sbsa-linux/lib/
COPY --from=source /src/LICENSE /src/NOTICE /src/THIRD_PARTY_NOTICES.md /usr/share/doc/rexl3/
COPY --from=build /build/target/release/rexl3-serve /opt/vonk/libexec/rexl3-serve
RUN ! ldd /opt/vonk/libexec/rexl3-serve | grep "not found" | grep -v -e libcuda.so -e libnvidia
COPY --chmod=0755 rexl3-serve /opt/vonk/bin/rexl3-serve
RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
