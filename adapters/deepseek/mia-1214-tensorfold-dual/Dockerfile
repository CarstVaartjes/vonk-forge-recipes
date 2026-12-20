# MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks (Apache-2.0): upstream TensorFold (ashhart, Apache-2.0) with the kit's
# patches-upstream 0001 to 0118 (117 files), for DeepSeek-V4.1-Flash-1214 (EXL3 mul1) on two DGX Sparks (sm_121).
# The kit publishes no image (its scripts/config.sh names no GHCR_IMAGE; scripts/prepare.sh builds zig/Dockerfile on the host), so
# this is that build: zig/Dockerfile's steps in its order, on the kit's BASE_IMAGE (NVIDIA PyTorch 26.07, which ships CUDA 13, nvcc,
# NCCL, libibverbs, PyTorch and Triton), with every pin read from kit-lock.json (written by tools/recipes-cli kit-pins lock from the
# kit's scripts/config.sh): the kit, TensorFold at TF_REF with the kit's patches applied in order, and the build-only reference trees
# scripts/generate_assets.sh fetches at prepare time (TensorFold at REF_TF_REV with three reference patches, and the Triton AOT and
# RoPE generator scripts), here baked into the image. Each fetch is checked by commit. The kit's scripts/config.sh and tools/vision
# are copied from the fetched kit, so the launcher sources the creator's own settings and the sidecar is the creator's own file.
# Then the thin Controller layer: the launcher, its start gate, the licence texts and the non-root user.
FROM nvcr.io/nvidia/pytorch:26.07-py3@sha256:7531d90bcbe0e43e1f7363029c7e145ce90eebeb494a7b4695fdba0329d7c3c3

LABEL org.opencontainers.image.source="https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks" \
      org.opencontainers.image.revision="f8a363081c04248f061b7432c17afa0036156c00" \
      org.opencontainers.image.licenses="Apache-2.0" \
      ai.vonkforge.runtime-interface="v1"

# zig/Dockerfile: build tools, RDMA providers and ffmpeg for the vision sidecar's video frames; PyAV from the hash lock (the creator
# runs an unpinned `pip install av`).
RUN apt-get update && apt-get install -y --no-install-recommends \
      cmake make libibverbs1 ibverbs-providers rdma-core ffmpeg \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.lock /tmp/requirements.lock
RUN PIP_CONSTRAINT= python3 -m pip install --no-cache-dir --no-deps --require-hashes -r /tmp/requirements.lock \
    && python3 -c 'import av' \
    && rm /tmp/requirements.lock

# zig/Dockerfile's ZIG_VERSION and ZIG_SHA256 (its first mirror is left out; ziglang.org is its second source).
RUN curl -fsSL --retry 3 -o /tmp/zig.tar.xz https://ziglang.org/download/0.17.0/zig-aarch64-linux-0.17.0.tar.xz \
    && echo "9e8d11661d4ae3bd57702a3832781e23ad151dde5798e16a5ccd503f65234ff8  /tmp/zig.tar.xz" | sha256sum -c - \
    && mkdir -p /opt/zig && tar -xJf /tmp/zig.tar.xz -C /opt/zig --strip-components=1 && rm /tmp/zig.tar.xz \
    && test "$(/opt/zig/zig version)" = 0.17.0

# The kit, TensorFold and the reference trees' sources by the commits in kit-lock.json, each checked by commit after the fetch.
COPY kit-lock.json /opt/vonk-build/kit-lock.json
RUN set -- $(python3 -c 'import json; d = json.load(open("/opt/vonk-build/kit-lock.json")); k = d["kit"]; e = d["dependencies"]; print(k["repo"], k["commit"], *(v for n in ("engine", "ref_tensorfold", "ref_tools", "ref_patches") for v in (e[n]["repo"], e[n]["commit"])))') \
    && fetch() { git init -q "$1" && git -C "$1" fetch -q --depth 1 "https://github.com/$2.git" "$3" \
         && git -C "$1" checkout -q --detach FETCH_HEAD && test "$(git -C "$1" rev-parse HEAD)" = "$3"; } \
    && fetch /kit "$1" "$2" && fetch /tensorfold "$3" "$4" \
    && fetch /reference/tensorfold "$5" "$6" && fetch /reference/tools "$7" "$8" && fetch /reference/patches "$9" "${10}"

# zig/Dockerfile: the kit's patches in file name order, each checked before it is applied.
RUN cd /tensorfold \
    && for p in /kit/zig/patches-upstream/*.patch; do [ -e "$p" ] || continue; echo "applying $p"; git apply --check "$p" && git apply "$p" || exit 1; done

# zig/Dockerfile: tp_mailbox.fatbin, then dsv41-serve (tensorfold-dsv41 and tf-dsv41), dsv41-assets and dsv41-engram-pack.
RUN cd /tensorfold \
    && mkdir -p /opt/tensorfold/share /opt/tensorfold/lib /opt/tensorfold/share/doc/tensorfold \
    && /usr/local/cuda/bin/nvcc -fatbin -O3 -std=c++17 -gencode=arch=compute_121,code=sm_121 \
         -o /opt/tensorfold/share/tp_mailbox.fatbin zig/src/fabric/tp/mailbox.cu \
    && /opt/zig/zig build dsv41-serve \
         -Dnvcc=/usr/local/cuda/bin/nvcc -Ddsv41-nvcc=/usr/local/cuda/bin/nvcc \
         -Dtp-fatbin=/opt/tensorfold/share/tp_mailbox.fatbin -Dsm=121 \
         -Doptimize=ReleaseFast --prefix /opt/tensorfold -j4 \
    && /opt/zig/zig build dsv41-assets dsv41-engram-pack -Doptimize=ReleaseFast --prefix /opt/tensorfold -j4 \
    && test -x /opt/tensorfold/bin/tensorfold-dsv41 \
    && test -x /opt/tensorfold/bin/tf-dsv41 \
    && test -x /opt/tensorfold/bin/tf-dsv41-token-map \
    && test -x /opt/tensorfold/bin/tf-dsv41-assets \
    && test -x /opt/tensorfold/bin/tf-dsv41-engram-pack

# zig/Dockerfile: libtfgrammar.so from xgrammar v0.2.8 (structured output and required tool calls), checked by commit.
RUN git clone -q --depth 1 --branch v0.2.8 --recurse-submodules --shallow-submodules https://github.com/mlc-ai/xgrammar /deps/xgrammar \
    && test "$(git -C /deps/xgrammar rev-parse HEAD)" = 97787376faee5ed8466cfad57c99855e4ce2f6aa \
    && cd /tensorfold \
    && /opt/zig/zig build grammar -Dxgrammar=/deps/xgrammar -Doptimize=ReleaseFast --prefix /grammar -j4 \
    && cp /grammar/native/lib/libtfgrammar.so /opt/tensorfold/lib/ \
    && for f in LICENSE NOTICE THIRD_PARTY_NOTICES.md LICENSES; do \
         if [ -e "/tensorfold/$f" ]; then cp -a "/tensorfold/$f" /opt/tensorfold/share/doc/tensorfold/ || exit 1; fi; done \
    && rm -rf /tensorfold /deps /grammar /root/.cache/zig

# zig/Dockerfile: TurboJPEG 3.1.4.1 and libwebp 1.6.0 for native JPEG and WebP inputs, each by its sha256.
RUN mkdir -p /codecs && cd /codecs \
    && curl -fsSL --retry 3 -o jpeg.tar.gz https://github.com/libjpeg-turbo/libjpeg-turbo/releases/download/3.1.4.1/libjpeg-turbo-3.1.4.1.tar.gz \
    && echo "ecae8008e2cc9ade2f2c1bb9d5e6d4fb73e7c433866a056bd82980741571a022  jpeg.tar.gz" | sha256sum -c - && tar -xzf jpeg.tar.gz \
    && cmake -S libjpeg-turbo-3.1.4.1 -B jpeg-build -DCMAKE_BUILD_TYPE=Release \
         -DCMAKE_INSTALL_PREFIX=/codecs/jpeg-turbo -DCMAKE_INSTALL_LIBDIR=lib -DENABLE_STATIC=OFF \
    && cmake --build jpeg-build -j4 --target install \
    && curl -fsSL --retry 3 -o webp.tar.gz https://storage.googleapis.com/downloads.webmproject.org/releases/webp/libwebp-1.6.0.tar.gz \
    && echo "e4ab7009bf0629fd11982d4c2aa83964cf244cffba7347ecd39019a9e38c4564  webp.tar.gz" | sha256sum -c - && tar -xzf webp.tar.gz \
    && cmake -S libwebp-1.6.0 -B webp-build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
         -DCMAKE_INSTALL_PREFIX=/codecs/webp -DCMAKE_INSTALL_LIBDIR=lib -DWEBP_BUILD_ANIM_UTILS=OFF \
         -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF -DWEBP_BUILD_GIF2WEBP=OFF -DWEBP_BUILD_IMG2WEBP=OFF \
         -DWEBP_BUILD_VWEBP=OFF -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_WEBPMUX=OFF -DWEBP_BUILD_EXTRAS=OFF \
    && cmake --build webp-build -j4 --target install \
    && cp -P /codecs/jpeg-turbo/lib/libturbojpeg.so.0* /codecs/webp/lib/libwebpdecoder.so.3* /opt/tensorfold/lib/ \
    && rm -rf /codecs

# scripts/generate_assets.sh's reference trees, built here once instead of fetched at prepare time: TensorFold at REF_TF_REV with the
# three reference patches (0001-spark-stack-060, 0002-deepseek-v41-family, 0003-dsv41-literal-added-tokens), and the Triton AOT and
# RoPE generator scripts (engine/zig/tools/zig at REF_RECIPE_REV).
RUN mkdir -p /opt/vonk/reference/tools \
    && for p in 0001-spark-stack-060.patch 0002-deepseek-v41-family.patch 0003-dsv41-literal-added-tokens.patch; do \
         git -C /reference/tensorfold apply --whitespace=nowarn "/reference/patches/patches/$p" || exit 1; done \
    && cp -r /reference/tensorfold/src /opt/vonk/reference/src \
    && cp -r /reference/tools/engine/zig/tools/zig/. /opt/vonk/reference/tools/ \
    && test -f /opt/vonk/reference/src/tensorfold/families/deepseek_v41/cuda/rope.py \
    && test -f /opt/vonk/reference/tools/triton_fill.py \
    && test -f /opt/vonk/reference/tools/dsv41_rope_tables.py \
    && test -f /opt/vonk/reference/tools/dsv41_triton_options.json \
    && rm -rf /reference

# The creator's settings (scripts/config.sh, sourced by the launcher) and its vision sidecar (tools/vision), from the fetched kit.
RUN mkdir -p /opt/vonk/kit/scripts /opt/vonk/kit/tools \
    && cp /kit/scripts/config.sh /opt/vonk/kit/scripts/config.sh \
    && cp -r /kit/tools/vision /opt/vonk/kit/tools/vision \
    && test -f /opt/vonk/kit/tools/vision/vision_encoder.py \
    && test -f /opt/vonk/kit/tools/vision/video_frames.py \
    && rm -rf /kit

# Build-time sm_121 kernel scan (scan-sm121.py; rules in docs/recipe-authoring.md). Covered: tp_mailbox.fatbin, the one kernel
# image installed as a file (required to carry a loadable image), and the install's executables and shared libraries. Not covered:
# the engine's other kernels, which the Zig build embeds from the same nvcc with -Dsm=121 and cuobjdump does not list.
COPY scan-sm121.py /opt/vonk-build/scan-sm121.py
RUN python3 /opt/vonk-build/scan-sm121.py --require /opt/tensorfold/share/tp_mailbox.fatbin \
      $(find /opt/tensorfold/lib /opt/tensorfold/bin -type f)

# libcuda comes from the host driver at run time.
RUN ! ldd /opt/tensorfold/bin/tensorfold-dsv41 /opt/tensorfold/bin/tf-dsv41 /opt/tensorfold/bin/tf-dsv41-token-map \
          /opt/tensorfold/bin/tf-dsv41-assets /opt/tensorfold/bin/tf-dsv41-engram-pack /opt/tensorfold/lib/libtfgrammar.so \
       | grep "not found" | grep -v -e libcuda.so -e libnvidia

COPY licenses /opt/vonk/licenses
COPY --chmod=0755 start_gate.py /opt/vonk/bin/start_gate.py
COPY --chmod=0755 tensorfold-serve /opt/vonk/bin/tensorfold-serve
RUN if ! getent group 10001 >/dev/null; then groupadd --gid 10001 vonk; fi \
    && if ! getent passwd 10001 >/dev/null; then useradd --uid 10001 --gid 10001 --home-dir /outputs/cache/home --no-create-home --shell /usr/sbin/nologin vonk; fi

ENV PATH=/opt/tensorfold/bin:${PATH} \
    LD_LIBRARY_PATH=/opt/tensorfold/lib:${LD_LIBRARY_PATH} \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    HOME=/outputs/cache/home \
    XDG_CACHE_HOME=/outputs/cache \
    CUDA_CACHE_PATH=/outputs/cache/cuda \
    TRITON_CACHE_DIR=/outputs/cache/triton \
    TMPDIR=/outputs/cache/tmp \
    PYTHONPYCACHEPREFIX=/outputs/cache/pycache
WORKDIR /opt/vonk
USER 10001:10001
ENTRYPOINT []
