# ajensenwaud's glmspark-5.4-3dgx kit: GLM-5.4 FITQ 2.0 (2.20 bpw) on three DGX Sparks with TensorFold, DFlash2,
# xgrammar, and vision/video (BSD-3-Clause; patches Apache-2.0; FFmpeg LGPL-2.1+):
# https://github.com/ajensenwaud/glmspark-5.4-3dgx/tree/e12917657eb8d2722b09d586fdd20f8de3ac7a0e
# The creator publishes no image. docker/Dockerfile.base builds Zig 0.17.0 and the exact libjpeg-turbo 3.1.4.1 and
# libwebp 1.6.0 decoders on Mia's GLM-5.3 TensorFold image (CUDA 13.3, nvcc 13.3.73, NCCL 2.30.7); docker/Dockerfile
# applies patches-zig/*.patch to TensorFold at TF_COMMIT (checked against TF_TREE), builds tensorfold-native,
# tp_mailbox.fatbin, libtfgrammar.so (xgrammar v0.2.8), and libtfvideo.so (static decode-only FFmpeg).
# On top: socat for tensorfold-loopback (TensorFold 1.5.0 refuses an unkeyed non-loopback listener), the Controller
# placement wrapper, the licence texts, and the non-root user.
FROM ghcr.io/miaai-lab/glm-5.3-flash-exl3-2x-dgx-sparks-tensorfold@sha256:14f15591eae5d6a540f09218d3852068962fe5381371bbfefe0e9194cd834529 AS codecs
WORKDIR /src
RUN curl -fsSL --retry 3 -o jpeg.tar.gz https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/3.1.4.1/libjpeg-turbo-3.1.4.1.tar.gz \
 && curl -fsSL --retry 3 -o webp.tar.gz https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-1.6.0.tar.gz \
 && printf '%s  jpeg.tar.gz\n%s  webp.tar.gz\n' ecae8008e2cc9ade2f2c1bb9d5e6d4fb73e7c433866a056bd82980741571a022 e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564 | sha256sum -c - \
 && tar -xzf jpeg.tar.gz && tar -xzf webp.tar.gz \
 && cmake -S libjpeg-turbo-3.1.4.1 -B jpeg -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/codecs \
      -DCMAKE_INSTALL_LIBDIR=lib -DENABLE_STATIC=OFF -DWITH_TOOLS=OFF -DWITH_TESTS=OFF \
 && cmake --build jpeg -j"$(nproc)" && cmake --install jpeg \
 && cmake -S libwebp-1.6.0 -B webp -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/codecs \
      -DCMAKE_INSTALL_LIBDIR=lib -DBUILD_SHARED_LIBS=ON -DWEBP_BUILD_ANIM_UTILS=OFF -DWEBP_BUILD_CWEBP=OFF \
      -DWEBP_BUILD_DWEBP=OFF -DWEBP_BUILD_GIF2WEBP=OFF -DWEBP_BUILD_IMG2WEBP=OFF -DWEBP_BUILD_VWEBP=OFF \
      -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_LIBWEBPMUX=OFF -DWEBP_BUILD_WEBPMUX=OFF -DWEBP_BUILD_EXTRAS=OFF \
 && cmake --build webp -j"$(nproc)" && cmake --install webp \
 && mkdir -p /out/lib /out/share/doc/libjpeg-turbo /out/share/doc/libwebp \
 && cp -a /opt/codecs/lib/libturbojpeg.so.* /opt/codecs/lib/libwebpdecoder.so.* /out/lib/ \
 && cp libjpeg-turbo-3.1.4.1/LICENSE.md libjpeg-turbo-3.1.4.1/README.ijg /out/share/doc/libjpeg-turbo/ \
 && cp libwebp-1.6.0/COPYING libwebp-1.6.0/PATENTS /out/share/doc/libwebp/ \
 && grep -aq "libjpeg-turbo version 3.1.4.1 " /out/lib/libturbojpeg.so.0 \
 && test -e /out/lib/libwebpdecoder.so.3

FROM ghcr.io/miaai-lab/glm-5.3-flash-exl3-2x-dgx-sparks-tensorfold@sha256:14f15591eae5d6a540f09218d3852068962fe5381371bbfefe0e9194cd834529 AS build
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ARG XGRAMMAR_TAG=v0.2.8
RUN curl -fsSL --retry 3 -o /tmp/zig.tar.xz https://ziglang.org/download/0.17.0/zig-aarch64-linux-0.17.0.tar.xz \
 && echo "9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8  /tmp/zig.tar.xz" | sha256sum -c - \
 && mkdir -p /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm /tmp/zig.tar.xz \
 && test "$(/opt/zig/zig version)" = 0.17.0
COPY kit-lock.json /opt/vonk-build/kit-lock.json
RUN set -- $(python3 -c 'import json; d = json.load(open("/opt/vonk-build/kit-lock.json")); k, e = d["kit"], d["dependencies"]["engine"]; print(k["repo"], k["commit"], e["repo"], e["commit"])') \
 && fetch() { git init -q "$1" && git -C "$1" fetch -q --depth 1 --no-tags "https://github.com/$2.git" "$3" \
      && git -C "$1" checkout -q --detach FETCH_HEAD && test "$(git -C "$1" rev-parse HEAD)" = "$3"; } \
 && fetch /kit "$1" "$2" && fetch /tensorfold "$3" "$4"
RUN cd /tensorfold \
 && for p in /kit/patches-zig/*.patch; do git apply --index --whitespace=nowarn "$p" || { echo "$p does not apply" >&2; exit 1; }; done \
 && tree=$(sed -n 's/^TF_TREE="\${TF_TREE:-\([0-9a-f]\{40\}\)}"/\1/p' /kit/scripts/config.sh) && test -n "$tree" \
 && test "$(git write-tree)" = "$tree" \
 && test "$(/opt/zig/zig version)" = "$(cat .zig-version)"
ENV ZIG_GLOBAL_CACHE_DIR=/tmp/zig-cache
RUN cd /tensorfold && NVCC=$(command -v nvcc) \
 && /opt/zig/zig build fatbins native -j6 -Doptimize=ReleaseFast -Dsm=121 -Dnvcc="$NVCC" --prefix /opt/tensorfold --summary failures \
 && mkdir -p /opt/tensorfold/lib && cd zig/src/fabric/tp \
 && "$NVCC" -fatbin -O3 -std=c++17 -gencode=arch=compute_121,code=sm_121 -o /opt/tensorfold/lib/tp_mailbox.fatbin mailbox.cu \
 && rm -rf /tensorfold/.zig-cache
RUN git -c advice.detachedHead=false clone -q --depth 1 --branch "$XGRAMMAR_TAG" --recurse-submodules --shallow-submodules \
      https://github.com/mlc-ai/xgrammar /opt/xgrammar \
 && cd /tensorfold && /opt/zig/zig build grammar -j6 -Dxgrammar=/opt/xgrammar --prefix /opt/tensorfold --summary failures \
 && test -s /opt/tensorfold/native/lib/libtfgrammar.so && rm -rf /opt/xgrammar /tensorfold/.zig-cache
RUN cd /tensorfold && tools/zig/build_ffmpeg.sh /opt/ffmpeg >/dev/null \
 && ff=$(sed -n 's/^version=//p' /tensorfold/tools/zig/build_ffmpeg.sh) && test -n "$ff" \
 && /opt/zig/zig build video -j6 -Dffmpeg=/opt/ffmpeg -Doptimize=ReleaseFast -Dsm=121 -Dnvcc="$(command -v nvcc)" \
      --prefix /opt/tensorfold --summary failures \
 && test -s /opt/tensorfold/native/lib/libtfvideo.so \
 && mkdir -p /opt/tensorfold/share/doc/tensorfold /opt/tensorfold/licenses/ffmpeg \
 && for f in LICENSE NOTICE LICENSES THIRD_PARTY_NOTICES.md; do if [ -e "$f" ]; then cp -a "$f" /opt/tensorfold/share/doc/tensorfold/ || exit 1; fi; done \
 && cp "/opt/ffmpeg/src/ffmpeg-$ff/COPYING.LGPLv2.1" "/opt/ffmpeg/src/ffmpeg-$ff/LICENSE.md" /opt/tensorfold/licenses/ffmpeg/ \
 && rm -rf /opt/ffmpeg /tensorfold/.zig-cache /tmp/zig-cache
# Build-time sm_121 kernel scan (scan-sm121.py, docs/recipe-authoring.md). Covered: every embedded fatbin (except the
# Volta-only prefill_attention_volta and qmm_volta, which declare min_sm = max_sm = 70), tp_mailbox.fatbin, and the
# native binary and shared libraries.
COPY scan-sm121.py /opt/scan-sm121.py
RUN ls /opt/tensorfold/fatbin/*.fatbin >/dev/null \
 && python3 /opt/scan-sm121.py --require /opt/tensorfold/lib/tp_mailbox.fatbin \
      $(for f in /opt/tensorfold/fatbin/*.fatbin; do case "$(basename "$f")" in prefill_attention_volta.fatbin|qmm_volta.fatbin) ;; *) echo --require "$f" ;; esac; done) \
      $(find /opt/tensorfold/native -type f \( -name '*.so*' -o -name tensorfold-native \))

FROM ghcr.io/miaai-lab/glm-5.3-flash-exl3-2x-dgx-sparks-tensorfold@sha256:14f15591eae5d6a540f09218d3852068962fe5381371bbfefe0e9194cd834529
LABEL org.opencontainers.image.source="https://github.com/ajensenwaud/glmspark-5.4-3dgx" \
      org.opencontainers.image.revision="e12917657eb8d2722b09d586fdd20f8de3ac7a0e" \
      org.opencontainers.image.licenses="BSD-3-Clause AND Apache-2.0 AND LGPL-2.1-or-later" \
      ai.vonkforge.runtime-interface="v1"
RUN apt-get update && apt-get install -y --no-install-recommends socat && rm -rf /var/lib/apt/lists/*
COPY --from=codecs /out/ /usr/local/
COPY --from=build /opt/tensorfold /opt/tensorfold
COPY licenses /opt/vonk/licenses
COPY --chmod=0755 tensorfold-serve tensorfold-loopback /opt/vonk/bin/
RUN ldconfig && ldconfig -p | grep -E 'libturbojpeg\.so\.0 |libwebpdecoder\.so\.3 ' \
 && ln -s /opt/tensorfold/native/bin/tensorfold-native /usr/local/bin/tensorfold-native \
 && ! ldd /opt/tensorfold/native/bin/tensorfold-native /opt/tensorfold/native/lib/libtfgrammar.so /opt/tensorfold/native/lib/libtfvideo.so | grep -v -E 'libcuda|libnvidia' | grep "not found" \
 && if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
 && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    CUDA_CACHE_PATH=/outputs/cache/cuda \
    TORCH_EXTENSIONS_DIR=/outputs/cache/torch_extensions \
    TRITON_CACHE_DIR=/outputs/cache/triton \
    TMPDIR=/outputs/cache/tmp
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
