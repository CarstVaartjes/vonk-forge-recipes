# MiaAI-Lab's Qwen4-35B-FP8-DGX-Spark kit (MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark, commit 9d5ad0d9, Apache-2.0): TensorFold's native
# Zig/CUDA server (engine 1.3.8, the kit's own TensorFold/ tree, Flash Next shape) for Qwen/Qwen4-35B-A3B-FP8 (and, as the same
# recipe family's second lane, Blackfrost-AI/Cyber-Frost-35B-FP8) on one DGX Spark, with the DFlash2 drafter and the opt-in
# Looped-Qwen4 adapter. The creator publishes no image (scripts/rebuild.sh builds tensorfold:source locally from
# TensorFold/Dockerfile.source), so this is that Dockerfile, stage for stage, with the Controller's static source policy applied:
# digest-pinned bases (CUDA 13.0.2, the creator's), the kit fetched as its codeload archive and checked by sha256, literal https
# hosts, the libjpeg-turbo, libwebp and Zig tarballs checked here, and the xgrammar commit verified as the creator does.
# Added to it: `-Dcpu=baseline` (the kit builds on the Spark that runs it, this image on a hosted arm64 runner that must run on
# a GB10), the `fatbins` install and a build-time sm_121 kernel scan (the creator's image is not published), and an `ldd` gate.
# The creator's runtime stage installs libcublas and libnccl2 from the CUDA apt repository onto a `base` image; the CUDA
# `runtime` image of the same release already carries both, which the `ldd` gate checks.
# Thin layer on top: the Controller launcher wrapper, the licence texts and the non-root user.
ARG KIT_COMMIT=9d5ad0d9143afea23876a37e557eddc2b4670fc4
ARG KIT_ARCHIVE_SHA256=277253bfcbe4b4ea1f407a69d19ea76c5943457a4e7c4764455cceafdeaa423a

FROM nvcr.io/nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:5dc1bca23d05bd37b011be68ec470c03b403a5da07ec3a86e41af9470e9d0cc6 AS build
ARG KIT_COMMIT
ARG KIT_ARCHIVE_SHA256
ENV DEBIAN_FRONTEND=noninteractive LC_ALL=C.UTF-8
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl xz-utils git build-essential cmake ninja-build python3 \
 && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL --retry 3 -o /tmp/zig.tar.xz https://ziglang.org/download/0.17.0/zig-aarch64-linux-0.17.0.tar.xz \
 && echo "9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8  /tmp/zig.tar.xz" | sha256sum -c - \
 && mkdir -p /opt/zig \
 && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 \
 && rm /tmp/zig.tar.xz \
 && ln -s /opt/zig/zig /usr/local/bin/zig \
 && test "$(zig version)" = 0.17.0

# Vision decoders: --vision refuses JPEG and WebP input unless it finds exactly libjpeg-turbo 3.1.4.1 and libwebp 1.6.0.
WORKDIR /build
RUN curl -fsSL --retry 3 -o jpeg.tar.gz https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/3.1.4.1/libjpeg-turbo-3.1.4.1.tar.gz \
 && echo "ecae8008e2cc9ade2f2c1bb9d5e6d4fb73e7c433866a056bd82980741571a022  jpeg.tar.gz" | sha256sum -c - \
 && mkdir jpeg && tar -xzf jpeg.tar.gz -C jpeg --strip-components=1 \
 && cmake -S jpeg -B jpeg/out -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/vision-libs -DCMAKE_INSTALL_LIBDIR=lib \
      -DENABLE_STATIC=OFF -DWITH_TURBOJPEG=ON \
 && cmake --build jpeg/out --target install \
 && install -D -m 0644 jpeg/LICENSE.md /opt/vision-libs/LICENSES/libjpeg-turbo-LICENSE.md
RUN curl -fsSL --retry 3 -o webp.tar.gz https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-1.6.0.tar.gz \
 && echo "e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564  webp.tar.gz" | sha256sum -c - \
 && mkdir webp && tar -xzf webp.tar.gz -C webp --strip-components=1 \
 && cmake -S webp -B webp/out -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/vision-libs -DCMAKE_INSTALL_LIBDIR=lib \
      -DBUILD_SHARED_LIBS=ON -DWEBP_BUILD_ANIM_UTILS=OFF -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF \
      -DWEBP_BUILD_GIF2WEBP=OFF -DWEBP_BUILD_IMG2WEBP=OFF -DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF \
      -DWEBP_BUILD_WEBPMUX=OFF -DWEBP_BUILD_EXTRAS=OFF \
 && cmake --build webp/out --target install \
 && install -D -m 0644 webp/COPYING /opt/vision-libs/LICENSES/libwebp-COPYING \
 && rm -rf /build

# The kit, by its commit and the sha256 of its codeload archive; its TensorFold/ directory is the engine's source tree.
RUN curl -fsSL --retry 3 -o /tmp/kit.tar.gz "https://codeload.github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark/tar.gz/${KIT_COMMIT}" \
 && echo "${KIT_ARCHIVE_SHA256}  /tmp/kit.tar.gz" | sha256sum -c - \
 && mkdir -p /opt/kit \
 && tar -xzf /tmp/kit.tar.gz -C /opt/kit --strip-components=1 \
 && rm /tmp/kit.tar.gz \
 && test -f /opt/kit/start.sh \
 && test "$(cat /opt/kit/TensorFold/.zig-version)" = 0.17.0
WORKDIR /opt/kit/TensorFold
RUN zig build native fatbins --prefix /opt/tensorfold --summary failures \
      -Doptimize=fast -Dcpu=baseline -Dnvcc=/usr/local/cuda/bin/nvcc \
 && /opt/tensorfold/native/bin/tensorfold-native --version
# libtfgrammar.so (structured output, required and named tool calls) from the pinned xgrammar release.
RUN git clone -q --depth 1 --branch v0.2.8 --recurse-submodules --shallow-submodules https://github.com/mlc-ai/xgrammar /opt/xgrammar \
 && test "$(git -C /opt/xgrammar rev-parse HEAD)" = 97787376faee5ed8466cfad57c99855e4ce2f6aa \
 && zig build grammar -Dxgrammar=/opt/xgrammar -Doptimize=ReleaseFast -Dcpu=baseline --prefix /opt/tensorfold -j"$(nproc)" \
 && test -s /opt/tensorfold/native/lib/libtfgrammar.so
# Build-time sm_121 kernel scan (scan-sm121.py, docs/recipe-authoring.md): every kernel image the engine embeds (the `fatbins`
# install of this same build) and the server and its libraries must carry code a GB10 can load. The fatbin directory is
# removed afterwards: the engine embeds those images. Not covered: a runtime JIT of kernels the binaries do not embed.
COPY scan-sm121.py /opt/scan-sm121.py
RUN ls /opt/tensorfold/fatbin/*.fatbin >/dev/null \
 && python3 /opt/scan-sm121.py $(for f in /opt/tensorfold/fatbin/*.fatbin; do echo --require $f; done) \
      /opt/tensorfold/native/bin/tensorfold-native \
 && rm -rf /opt/tensorfold/fatbin
RUN mkdir -p /opt/licenses/tensorfold /opt/licenses/xgrammar \
 && cp -r LICENSE NOTICE THIRD_PARTY_NOTICES.md LICENSES /opt/licenses/tensorfold/ \
 && cp /opt/xgrammar/LICENSE /opt/licenses/xgrammar/LICENSE \
 && cp /opt/xgrammar/NOTICE /opt/licenses/xgrammar/NOTICE \
 && cp /opt/xgrammar/3rdparty/dlpack/LICENSE /opt/licenses/xgrammar/dlpack-LICENSE \
 && cp -r /opt/vision-libs/LICENSES /opt/licenses/codecs

FROM nvcr.io/nvidia/cuda:13.0.2-runtime-ubuntu24.04@sha256:bbfc230dfd4c3bb2eadacdc22cb7e2ea3453e93bb3ee40e241357eb0bcd5c6a6
ARG KIT_COMMIT
ARG KIT_ARCHIVE_SHA256
LABEL org.opencontainers.image.source="https://github.com/MiaAI-Lab/Qwen4-35B-FP8-DGX-Spark" \
      org.opencontainers.image.revision="${KIT_COMMIT}" \
      org.opencontainers.image.licenses="Apache-2.0" \
      io.vonk.source-archive-sha256="${KIT_ARCHIVE_SHA256}" \
      ai.vonkforge.runtime-interface="v1"
COPY --from=build /opt/tensorfold /opt/tensorfold
COPY --from=build /opt/vision-libs /opt/vision-libs
COPY --from=build /opt/licenses /opt/vonk/licenses
COPY LICENSE NOTICE /opt/vonk/licenses/
# libcuda comes from the host driver; any other library the build linked must be here.
RUN ! ldd /opt/tensorfold/native/bin/tensorfold-native /opt/tensorfold/native/lib/*.so /opt/vision-libs/lib/*.so* | grep "not found" | grep -v -e libcuda.so -e libnvidia \
 && ln -s /opt/tensorfold/native/bin/tensorfold-native /usr/local/bin/tensorfold-native \
 && tensorfold-native --version \
 && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
 && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
COPY --chmod=0755 tensorfold-serve /opt/vonk/bin/tensorfold-serve
ENV LD_LIBRARY_PATH=/opt/vision-libs/lib \
    TENSORFOLD_LIBTURBOJPEG=/opt/vision-libs/lib/libturbojpeg.so.0 \
    TENSORFOLD_LIBWEBP=/opt/vision-libs/lib/libwebpdecoder.so.3 \
    HF_HUB_OFFLINE=1 HOME=/outputs/cache/home XDG_CACHE_HOME=/outputs/cache TMPDIR=/outputs/cache/tmp
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
