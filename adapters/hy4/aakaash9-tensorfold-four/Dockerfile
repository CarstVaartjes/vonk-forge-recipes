# aakaash9's Hy4.1-Flash-NVFP4-4x-DGX-Spark kit for four DGX Sparks (Apache-2.0): TensorFold's native server at the revision build.sh
# names (server) with the Hy4.1 loader changes of its second revision (base to adapter) applied, checked against the Git tree build.sh
# expects, and compiled with Zig 0.17.0 for the Spark (-Dgpu=spark). The creator publishes no image: prepare.sh builds the engine on the
# first Spark and runs it on the host. This file is that build. The kit compiles for the CPU it runs on; a hosted arm64 runner is not a
# Spark, so the same target is named with -Dcpu=cortex_a725.
# Two parts of the kit describe its cabling, a switchless ring, and are not built: the NCCL library patched to skip NCCL's tree
# connections, and the NFS relay that lets four Sparks read one copy of the checkpoint. The platform's Sparks share a switched fabric and
# each holds its own copy, so the image carries NVIDIA's released NCCL 2.30.7, the version the kit patches.
# On top: the launcher the other multi-Spark TensorFold adapters use, tensorfold-loopback with socat (this engine serves without an API
# key only on a local address) and the non-root user.
FROM nvcr.io/nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6 AS build
ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl git xz-utils python3 \
 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL --retry 3 -o /tmp/zig.tar.xz https://ziglang.org/download/0.17.0/zig-aarch64-linux-0.17.0.tar.xz \
 && echo "9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8  /tmp/zig.tar.xz" | sha256sum -c - \
 && mkdir -p /opt/zig \
 && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 \
 && rm /tmp/zig.tar.xz \
 && ln -s /opt/zig/zig /usr/local/bin/zig \
 && test "$(zig version)" = 0.17.0
# build.sh, step for step: the server revision, the loader's diff on top, then the tree it expects.
WORKDIR /src/tensorfold
RUN git init -q . \
 && git fetch -q --no-tags --depth=1 https://github.com/ashhart/TensorFold.git \
      f0845cb0fccc2133661d7e343f176f14b081a1e9 9d6481f8eb406efef073ec85ccbd3f3829db7cbf 9c2b80c2c1ad71be7a79b59b122cf73df44c746e \
 && git checkout -q --detach f0845cb0fccc2133661d7e343f176f14b081a1e9 \
 && git diff --binary 9d6481f8eb406efef073ec85ccbd3f3829db7cbf 9c2b80c2c1ad71be7a79b59b122cf73df44c746e > /tmp/hy41-loader.diff \
 && git apply --index /tmp/hy41-loader.diff \
 && test "$(git write-tree)" = 4c5e93b29120309af6b9e30737f5f7f44b9b834a \
 && rm /tmp/hy41-loader.diff
RUN zig build -Dgpu=spark -Dcpu=cortex_a725 -Dnvcc=/usr/local/cuda/bin/nvcc -j6 --summary failures \
 && install -D -m 0755 zig-out/native/bin/tensorfold-native /opt/tensorfold/bin/tensorfold-native \
 && mkdir -p /opt/tensorfold/licenses \
 && cp -r LICENSE NOTICE LICENSES THIRD_PARTY_NOTICES.md /opt/tensorfold/licenses/
# Build-time sm_121 kernel scan (scan-sm121.py, docs/recipe-authoring.md) of the server. This build has no `fatbins` step that would
# install the embedded kernel images for a --require scan; it checks itself that each one holds exactly the Spark's profile.
COPY scan-sm121.py /opt/scan-sm121.py
RUN python3 /opt/scan-sm121.py /opt/tensorfold/bin/tensorfold-native

FROM docker.io/nvidia/cuda:13.0.0-base-ubuntu24.04@sha256:6e43a6b02e5f16e4a715953be8b29c40acbe84aed11a61357ef0fc899967fbd9
LABEL org.opencontainers.image.source="https://github.com/aakaash9/Hy4.1-Flash-NVFP4-4x-DGX-Spark" \
      org.opencontainers.image.revision="9e8982250ae977bd912fb1496c3b9f0a0dc51e91" \
      org.opencontainers.image.licenses="Apache-2.0" \
      ai.vonkforge.runtime-interface="v1"
ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8
RUN apt-get update \
 && apt-get install -y --no-install-recommends libcublas-13-0=13.1.1.3-1 libnccl2=2.30.7-1+cuda13.3 libibverbs1 ibverbs-providers python3 socat \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/tensorfold/ /opt/tensorfold/
RUN ! ldd /opt/tensorfold/bin/tensorfold-native | grep "not found" | grep -v -e libcuda.so -e libnvidia
COPY --chmod=0755 tensorfold-serve tensorfold-loopback /opt/vonk/bin/
RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
 && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

ENV HF_HUB_OFFLINE=1 \
    HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    TMPDIR=/outputs/cache/tmp
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
