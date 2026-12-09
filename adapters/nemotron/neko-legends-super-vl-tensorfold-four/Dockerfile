# neko-legends/tensorfold-4x-sparks (c93c01ca8c8716428004a80648b6329d15ddfb8c, a fork of jayleaton/deepseek-v41-tensorfold-spark)
# lane "Nemotron 3.5 Super VL 120B-A12B (NVFP4)" on four DGX Sparks, TP=4 over a switched RoCE fabric.
# https://github.com/neko-legends/tensorfold-4x-sparks/blob/c93c01ca8c8716428004a80648b6329d15ddfb8c/engine/zig-nemotron/tools/nemotron/swap/nemotron-window.sh
# The creator publishes no image and runs no container: README "How to run Nemotron" builds engine/zig-nemotron (vendored TensorFold
# v1.0.11 plus the creator's Super VL and TP-4 port, NEMOTRON-PORT-LOG.md) on a Spark with Zig 0.17.0 and its CUDA nvcc
# (`zig build native -Dnvcc=/usr/local/cuda/bin/nvcc -Dtarget=aarch64-linux-gnu`: the default optimize `fast`, the default -Dsm 121,
# the CUDA kernels embedded in the binary) and starts one `tensorfold-native serve` a Spark with nemotron-window.sh's environment.
# This file is that build, from the fork's archive at the pinned commit. The creator's host CUDA version is not stated (WINDOW.md:
# built on spark4), so the CUDA 13.3.1 devel stage is the one of adapters/glm/mia-derisked-tensorfold, the other four-Spark
# TensorFold Zig RoCE engine; the `fatbins` step of the same build is added only for the build-time sm_121 kernel scan. The final
# stage is the CUDA runtime with libnccl.so.2 (the engine's TF_NCCL_LIB default; the creator points it at a copy taken out of its
# DeepSeek image) and the rdma-core verbs providers the RoCE all-gather dlopens, plus the Controller placement wrapper, the
# licence texts (the fork's LICENSE and NOTICE; the engine's own in /opt/tensorfold/LICENSES) and the non-root user.
# Structured output: the creator's served TP-4 server answered json_schema strict requests (results/rebench-nemotron-tp4-20261015/
# qbench-json.json), which needs libtfgrammar; the build adds the engine's `grammar` step from the xgrammar release it pins
# (zig/build/grammar.zig: v0.2.8), as adapters/glm/mia-derisked-tensorfold does.
FROM nvcr.io/nvidia/cuda:13.3.1-devel-ubuntu24.04@sha256:afc92f9727f96346f2912934f11e5a43aa0581aca4a826bd5c8fd4ab6b152bcc AS build
ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl git xz-utils python3 \
 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL --retry 3 -o /tmp/zig.tar.xz https://ziglang.org/download/0.17.0/zig-aarch64-linux-0.17.0.tar.xz \
 && echo "9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8  /tmp/zig.tar.xz" | sha256sum -c - \
 && mkdir -p /opt/zig \
 && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 \
 && rm /tmp/zig.tar.xz \
 && test "$(/opt/zig/zig version)" = 0.17.0
RUN git clone -q --depth 1 --branch v0.2.8 --recurse-submodules https://github.com/mlc-ai/xgrammar.git /src/xgrammar \
 && test "$(git -C /src/xgrammar rev-parse HEAD)" = 97787376faee5ed8466cfad57c99855e4ce2f6aa \
 && test "$(git -C /src/xgrammar describe --tags --exact-match)" = v0.2.8
WORKDIR /src/tensorfold
RUN curl -fsSL --retry 3 -o /tmp/fork.tar.gz https://codeload.github.com/neko-legends/tensorfold-4x-sparks/tar.gz/c93c01ca8c8716428004a80648b6329d15ddfb8c \
 && echo "9e15b3235a4f56b568fe804ae6a364cc5953f2a30fee6df71ba792da9c2c071d  /tmp/fork.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/fork.tar.gz --strip-components=3 -C /src/tensorfold \
      tensorfold-4x-sparks-c93c01ca8c8716428004a80648b6329d15ddfb8c/engine/zig-nemotron \
 && rm /tmp/fork.tar.gz \
 && test "$(cat .zig-version)" = 0.17.0
# `zig build grammar` installs libtfgrammar.so into <prefix>/lib on Linux; the server loads it from its own ../lib
# (zig/src/core/lanes/grammar.zig), so it moves beside the native server's bin.
RUN ZIG_GLOBAL_CACHE_DIR=/tmp/zig-cache /opt/zig/zig build native grammar fatbins --prefix /opt/tensorfold \
      -Dnvcc=/usr/local/cuda/bin/nvcc -Dtarget=aarch64-linux-gnu -Dxgrammar=/src/xgrammar \
 && /opt/tensorfold/native/bin/tensorfold-native --version \
 && mkdir -p /opt/tensorfold/native/lib \
 && mv /opt/tensorfold/lib/libtfgrammar.so /opt/tensorfold/native/lib/libtfgrammar.so \
 && rmdir /opt/tensorfold/lib \
 && rm -rf /tmp/zig-cache
# Build-time sm_121 kernel scan (scan-sm121.py, docs/recipe-authoring.md): the creator's build is not published, so every kernel image
# the engine embeds (the `fatbins` install of this same build) and the server must carry code a GB10 can load. The fatbin directory is
# removed afterwards: the engine embeds those images. Not covered: the TP mailbox kernel, which the build embeds from its own nvcc run.
COPY scan-sm121.py /opt/scan-sm121.py
RUN ls /opt/tensorfold/fatbin/*.fatbin >/dev/null \
 && python3 /opt/scan-sm121.py $(for f in /opt/tensorfold/fatbin/*.fatbin; do echo --require $f; done) \
      /opt/tensorfold/native/bin/tensorfold-native \
 && rm -rf /opt/tensorfold/fatbin \
 && mkdir -p /opt/tensorfold/LICENSES/tensorfold \
 && cp -r LICENSE NOTICE THIRD_PARTY_NOTICES.md LICENSES /opt/tensorfold/LICENSES/tensorfold/ \
 && cp /src/xgrammar/LICENSE /opt/tensorfold/LICENSES/xgrammar-Apache-2.0.txt \
 && cp /src/xgrammar/NOTICE /opt/tensorfold/LICENSES/xgrammar-NOTICE.txt \
 && cp /src/xgrammar/3rdparty/dlpack/LICENSE /opt/tensorfold/LICENSES/dlpack-Apache-2.0.txt

FROM nvcr.io/nvidia/cuda:13.3.1-runtime-ubuntu24.04@sha256:585155539dd4ff2ab653ee59d812aae81a9406a5804596d516c06e3a5719eb26
ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8
LABEL org.opencontainers.image.source="https://github.com/neko-legends/tensorfold-4x-sparks" \
      org.opencontainers.image.revision="c93c01ca8c8716428004a80648b6329d15ddfb8c" \
      org.opencontainers.image.licenses="Apache-2.0 AND MIT" \
      ai.vonkforge.runtime-interface="v1"
RUN apt-get update \
 && apt-get install -y --no-install-recommends libibverbs1 ibverbs-providers rdma-core \
 && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/tensorfold/ /opt/tensorfold/
RUN test -n "$(find /usr/lib /lib -name 'libnccl.so.2*' | head -1)" \
 && ln -s /opt/tensorfold/native/bin/tensorfold-native /usr/local/bin/tensorfold-native \
 && ! ldd /opt/tensorfold/native/bin/tensorfold-native | grep "not found" \
 && test -f /opt/tensorfold/native/lib/libtfgrammar.so \
 && ! ldd /opt/tensorfold/native/lib/libtfgrammar.so | grep "not found" \
 && tensorfold-native --version \
 && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
 && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
COPY LICENSE NOTICE /opt/vonk/licenses/
COPY --chmod=0755 tensorfold-serve /opt/vonk/bin/tensorfold-serve
ENV HF_HUB_OFFLINE=1 HOME=/outputs/cache/home XDG_CACHE_HOME=/outputs/cache CUDA_CACHE_PATH=/outputs/cache/cuda TMPDIR=/outputs/cache/tmp
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
