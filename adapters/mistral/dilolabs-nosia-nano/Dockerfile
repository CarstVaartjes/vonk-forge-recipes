# dilolabs/nosia-nano 8.0.0 (Apache-2.0, commit e7fe803f): a Rust and CUDA inference engine for Mistral's NemoChonk Nano
# 95B-A7B Preview on one DGX Spark (GB10, sm_121a only), serving the OpenAI-compatible API itself. The creator publishes no
# image or release, so this builds the pinned commit exactly as the creator's own Dockerfile does: its three
# digest-pinned bases (rust:1.100.0-slim-bookworm, nvidia/cuda 13.0.2 devel and base on ubuntu24.04), `cargo fetch --locked`
# online in the rust stage and `cargo build --frozen --release --features long-context` offline (PROFILE=512k, the profile
# the creator's Docker default tunes: four sessions, 524,288 positions each; the creator labels its 1M paged-context build
# unqualified, so it is not carried). The creator's cpu-tests stage is skipped: it only runs the creator's unit tests.
# Only the source arrives differently: the commit's codeload archive, checked by sha256, replaces the creator's build
# context. The runtime stage is the creator's (cuBLAS and cuBLASLt copied next to the base's CUDA runtime, the engine binary,
# the licence texts, NANO_MODE=fp4 and CUDA_CACHE_DISABLE=1) plus socat and the Controller launcher (nosia-serve). The
# creator's NANO_BIND and NANO_API_KEY_FILE defaults are not carried: the launcher binds the engine to loopback with no key
# and puts socat on the platform's address.
# Source: https://github.com/dilolabs/nosia-nano/tree/e7fe803f7941d5ddaea3ee2111966246361661fe
ARG NOSIA_COMMIT=e7fe803f7941d5ddaea3ee2111966246361661fe
ARG NOSIA_ARCHIVE_SHA256=70ac22c55173a67dc36b6c3df0d802eb587ead826422dd44488ea8721fdb5791

# The CUDA devel base only fetches and unpacks the archive (the rust slim base has no curl).
FROM docker.io/nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6 AS source
ARG NOSIA_COMMIT
ARG NOSIA_ARCHIVE_SHA256
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
RUN mkdir /src \
    && curl -fsSL --retry 3 -o /tmp/nosia-nano.tar.gz "https://codeload.github.com/dilolabs/nosia-nano/tar.gz/${NOSIA_COMMIT}" \
    && echo "${NOSIA_ARCHIVE_SHA256}  /tmp/nosia-nano.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/nosia-nano.tar.gz -C /src --strip-components=1 \
    && rm /tmp/nosia-nano.tar.gz

FROM docker.io/library/rust:1.100.0-slim-bookworm@sha256:bb875b0f8ce726053e259034848c471840e96bfe591fd52556178ae9a05e6126 AS rust
WORKDIR /build
COPY --from=source /src/Cargo.toml /src/Cargo.lock ./
RUN test "$(uname -m)" = aarch64 && mkdir src && touch src/main.rs && cargo fetch --locked

FROM docker.io/nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6 AS build
WORKDIR /build
# Dereference the SONAME links; the base image already supplies libcudart.
RUN mkdir /libs && cp -L /usr/local/cuda/lib64/libcublas.so.13 /usr/local/cuda/lib64/libcublasLt.so.13 /libs/
COPY --from=rust /usr/local/rustup/toolchains/1.100.0-aarch64-unknown-linux-gnu/ /opt/rust/
COPY --from=rust /usr/local/cargo/registry/ /cargo/registry/
ENV PATH="/opt/rust/bin:${PATH}" CARGO_HOME=/cargo CUDA_HOME=/usr/local/cuda
COPY --from=source /src/Cargo.toml /src/Cargo.lock /src/build.rs ./
COPY --from=source /src/cuda/engine.cu /src/cuda/*.cuh cuda/
COPY --from=source /src/src/*.rs src/
ARG PROFILE=512k
RUN --network=none case "$PROFILE" in \
      270k) set -- ;; \
      512k) set -- --features long-context ;; \
      1m-experimental) set -- --features paged-context ;; \
      *) echo 'PROFILE must be 270k, 512k or 1m-experimental' >&2; exit 1 ;; \
    esac && cargo build --frozen --release "$@"

FROM docker.io/nvidia/cuda:13.0.2-base-ubuntu24.04@sha256:2ab6381d970b211fb93853796dc6707eb8a72575a375c422b17cf4d8b2641701
ARG PROFILE=512k
LABEL org.opencontainers.image.title="Nosia Nano ${PROFILE}" \
      org.opencontainers.image.version="8.0.0" \
      org.opencontainers.image.source="https://github.com/dilolabs/nosia-nano" \
      org.opencontainers.image.revision="e7fe803f7941d5ddaea3ee2111966246361661fe" \
      org.opencontainers.image.licenses="Apache-2.0" \
      ai.vonkforge.runtime-interface="v1"
# socat forwards the platform's address to the engine's loopback listener (nosia-serve).
RUN apt-get update \
    && apt-get install -y --no-install-recommends socat \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /libs/ /usr/local/cuda/targets/sbsa-linux/lib/
COPY --from=build /usr/share/doc/libcublas-13-0/copyright /usr/share/doc/libcublas-13-0/
COPY --from=build /opt/rust/share/doc/rust/COPYRIGHT-library.html /usr/share/doc/nosia-nano/
COPY --from=source /src/LICENSE /src/NOTICE /src/THIRD_PARTY_NOTICES.md /src/MODEL-LICENSE.md /src/model.sha256 /usr/share/doc/nosia-nano/
COPY --from=build /build/target/release/nosia-nano /usr/local/bin/nosia-nano
RUN ! ldd /usr/local/bin/nosia-nano | grep "not found" | grep -v -e libcuda.so -e libnvidia
COPY --chmod=0755 nosia-serve /opt/vonk/bin/nosia-serve
RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then \
         useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
ENV NANO_MODE=fp4 CUDA_CACHE_DISABLE=1
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
